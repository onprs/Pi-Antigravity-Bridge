import * as assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { describe, it } from "node:test";
import type { ExtensionAPI, ExtensionCommandContext, ExtensionContext } from "@earendil-works/pi-coding-agent";
import {
	buildAgySpawnSpec,
	quoteWindowsCmdArg,
	resolveAgyBinary,
} from "../src/acp/binary-resolver.ts";
import { AcpProcessManager, resolveProcessProfileForConfig } from "../src/acp/process-manager.ts";
import type { AcpAvailableModel, AcpConfigOption } from "../src/acp/protocol.ts";
import {
	aggregateAcpModels,
	clearLiveCatalogProbeCache,
	clearObservedModelLimits,
	getObservedCheckpointCeiling,
	getRegisteredModelBaseMetadata,
	getSeedModels,
	learnObservedCheckpointCeiling,
	OBSERVED_CHECKPOINT_CEILING_TTL_MS,
	persistObservedModelLimitToCatalog,
	probeLiveAntigravityCatalog,
	readCachedCatalog,
	recordObservedCheckpointCeiling,
	recordObservedContextWindow,
	resolveAgyContextWindow,
	resolveBuiltinModelCost,
	resolveSessionModelSelection,
	setActiveObservedAuthFingerprint,
	writeCachedCatalog,
} from "../src/catalog/model-discovery.ts";
import {
	DEFAULT_BRIDGE_CONFIG,
	loadBridgeConfig,
	resolveEffectiveFlags,
} from "../src/config.ts";
import { TurnCoordinator } from "../src/session/turn-coordinator.ts";
import { AgyTurnMirrorBroker } from "../src/tools/agy-mirror-tools.ts";
import { registerAntigravityCommands, ToolActivationController } from "../src/ui/commands.ts";
import antigravityBridgeExtension from "../src/index.ts";
import { computeAgyAuthStateFingerprint } from "../src/acp/auth-state.ts";

const SAMPLE_AVAILABLE_MODELS: AcpAvailableModel[] = [
	{ modelId: "gemini-4-neon-high", name: "Gemini 4 Neon (High)" },
	{ modelId: "gemini-4-neon-xhigh", name: "Gemini 4 Neon (XHigh)" },
	{ modelId: "gemini-4-neon-medium", name: "Gemini 4 Neon (Medium)" },
	{ modelId: "gemini-4-neon-low", name: "Gemini 4 Neon (Low)" },
	{ modelId: "gemini-4-carbon-medium", name: "Gemini 4 Carbon (Medium)" },
	{ modelId: "gemini-4-carbon-high", name: "Gemini 4 Carbon (High)" },
	{ modelId: "gemini-4-carbon-low", name: "Gemini 4 Carbon (Low)" },
	{ modelId: "gemini-pro-orchestrator", name: "Orchestrator (Carbon)" },
	{ modelId: "claude-opus-5-5-low", name: "Claude Opus 5.5 (Low)" },
	{ modelId: "claude-opus-5-5-medium", name: "Claude Opus 5.5 (Medium)" },
	{ modelId: "claude-opus-5-5-high", name: "Claude Opus 5.5 (High)" },
	{ modelId: "gpt-oss-120b-medium", name: "GPT-OSS 120B (Medium)" },
];

const SAMPLE_CONFIG_OPTIONS: AcpConfigOption[] = [
	{
		id: "model",
		name: "Model",
		type: "select",
		currentValue: "gemini-4-neon",
		options: [
			{ value: "gemini-4-neon", name: "Gemini 4 Neon" },
			{ value: "gemini-4-carbon", name: "Gemini 4 Carbon" },
			{ value: "gemini-pro-orchestrator", name: "Orchestrator (Carbon)" },
			{ value: "claude-opus-5-5", name: "Claude Opus 5.5" },
			{ value: "gpt-oss-120b-medium", name: "GPT-OSS 120B (Medium)" },
		],
	},
	{
		id: "thought_level",
		name: "Thinking Level",
		type: "select",
		currentValue: "high",
		options: [
			{ value: "low", name: "Low" },
			{ value: "medium", name: "Medium" },
			{ value: "high", name: "High" },
			{ value: "xhigh", name: "Extra" },
		],
	},
];

describe("配置加载与有效开关推导", () => {
	it("遵循环境变量 > 受信项目配置 > 全局配置 > 默认值优先级，并隔离未受信项目配置", () => {
		const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-cfg-"));
		try {
			const agentDir = path.join(tmpRoot, "agent");
			const projectDir = path.join(tmpRoot, "workspace");
			fs.mkdirSync(agentDir, { recursive: true });
			fs.mkdirSync(path.join(projectDir, ".pi"), { recursive: true });

			fs.writeFileSync(
				path.join(agentDir, "antigravity.json"),
				JSON.stringify({
					toolMode: "pi-tools",
					bridgePiMcp: true,
					mcpHoldLimitMs: 150000,
				}),
			);
			fs.writeFileSync(
				path.join(projectDir, ".pi", "antigravity.json"),
				JSON.stringify({
					toolMode: "agy-tools",
					bridgePiMcp: false,
				}),
			);

			// 未受信时不加载项目级覆盖
			const untrusted = loadBridgeConfig({
				cwd: projectDir,
				isProjectTrusted: false,
				env: { PI_CODING_AGENT_DIR: agentDir },
			});
			assert.equal(untrusted.toolMode, "pi-tools");
			assert.equal(untrusted.bridgePiMcp, true);

			// 受信时加载项目级覆盖
			const trusted = loadBridgeConfig({
				cwd: projectDir,
				isProjectTrusted: true,
				env: { PI_CODING_AGENT_DIR: agentDir },
			});
			assert.equal(trusted.toolMode, "agy-tools");
			assert.equal(trusted.bridgePiMcp, false);

			// 环境变量最高优先级覆盖
			const envOverridden = loadBridgeConfig({
				cwd: projectDir,
				isProjectTrusted: true,
				env: {
					PI_CODING_AGENT_DIR: agentDir,
					PI_AGY_TOOL_MODE: "hybrid",
					PI_AGY_BRIDGE_MCP: "on",
				},
			});
			assert.equal(envOverridden.toolMode, "hybrid");
			assert.equal(envOverridden.bridgePiMcp, true);

			// 权限控制与 auto 模式配置加载及未受信隔离
			fs.writeFileSync(
				path.join(agentDir, "antigravity.json"),
				JSON.stringify({
					agyExecutionMode: "auto",
					autoApproveHostMcpTools: false,
					dangerouslySkipPermissions: true,
					agyExtraArgs: [" --log-file ", "/tmp/agy.log", "", 42],
				}),
			);
			fs.writeFileSync(
				path.join(projectDir, ".pi", "antigravity.json"),
				JSON.stringify({
					autoApproveHostMcpTools: true,
					dangerouslySkipPermissions: false,
					agyExtraArgs: [],
				}),
			);

			const untrustedPerm = loadBridgeConfig({
				cwd: projectDir,
				isProjectTrusted: false,
				env: { PI_CODING_AGENT_DIR: agentDir },
			});
			assert.equal(untrustedPerm.agyExecutionMode, "auto");
			assert.equal(untrustedPerm.autoApproveHostMcpTools, false);
			assert.equal(untrustedPerm.dangerouslySkipPermissions, true);
			assert.deepEqual(untrustedPerm.agyExtraArgs, ["--log-file", "/tmp/agy.log"]);

			const trustedPerm = loadBridgeConfig({
				cwd: projectDir,
				isProjectTrusted: true,
				env: { PI_CODING_AGENT_DIR: agentDir },
			});
			assert.equal(trustedPerm.autoApproveHostMcpTools, true);
			assert.equal(trustedPerm.dangerouslySkipPermissions, false);
			assert.deepEqual(trustedPerm.agyExtraArgs, []);
		} finally {
			fs.rmSync(tmpRoot, { recursive: true, force: true });
		}
	});

	it("开箱默认使用 hybrid，且 auto 开关在 hybrid、agy-tools 与 pi-tools 模式下自动切换合理默认值", () => {
		const tmpEmptyAgentDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-default-"));
		try {
			const defaultCfg = loadBridgeConfig({ env: { PI_CODING_AGENT_DIR: tmpEmptyAgentDir } });
			assert.equal(defaultCfg.toolMode, "hybrid");
			assert.equal(defaultCfg.autoApproveHostMcpTools, true);
			assert.equal(defaultCfg.dangerouslySkipPermissions, false);
			assert.equal(defaultCfg.agyExtraArgs, undefined);
			const defaultFlags = resolveEffectiveFlags(defaultCfg);
			assert.equal(defaultFlags.bridgePiMcp, false);
			assert.equal(defaultFlags.bridgePiSkills, false);
			assert.equal(defaultFlags.bridgePiAgentsMd, false);
			assert.equal(defaultFlags.agyInheritCustomizations, true);
			assert.equal(defaultFlags.agyInheritMcp, true);

			const defaultProfile = resolveProcessProfileForConfig(defaultCfg);
			assert.equal(defaultProfile.disableBuiltinTools, false);
			assert.equal(defaultProfile.excludeDefaultComponents, false);
			assert.equal(defaultProfile.inheritCustomizations, true);
			assert.equal(defaultProfile.inheritMcp, true);
			assert.equal(defaultProfile.dangerouslySkipPermissions, false);
			assert.deepEqual(defaultProfile.extraArgs, []);
			assert.equal(defaultProfile.userAgentName, undefined);

			const piToolsCfg = loadBridgeConfig({
				env: { PI_CODING_AGENT_DIR: tmpEmptyAgentDir, PI_AGY_TOOL_MODE: "pi-tools" },
			});
			const piToolsFlags = resolveEffectiveFlags(piToolsCfg);
			assert.equal(piToolsFlags.bridgePiMcp, true);
			assert.equal(piToolsFlags.bridgePiSkills, true);
			assert.equal(piToolsFlags.bridgePiAgentsMd, true);
			assert.equal(piToolsFlags.agyInheritCustomizations, false);
			assert.equal(piToolsFlags.agyInheritMcp, false);

			const agyToolsCfg = loadBridgeConfig({
				env: { PI_CODING_AGENT_DIR: tmpEmptyAgentDir, PI_AGY_TOOL_MODE: "agy-tools" },
			});
			const agyFlags = resolveEffectiveFlags(agyToolsCfg);
			assert.equal(agyFlags.bridgePiMcp, false);
			assert.equal(agyFlags.bridgePiSkills, false);
			assert.equal(agyFlags.bridgePiAgentsMd, false);
			assert.equal(agyFlags.agyInheritCustomizations, true);
			assert.equal(agyFlags.agyInheritMcp, true);
		} finally {
			fs.rmSync(tmpEmptyAgentDir, { recursive: true, force: true });
		}
	});
});

describe("跨平台可执行文件定位", () => {
	it("在 Windows 模拟环境下优先选择 .exe 并识别 .cmd 包装脚本", () => {
		const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-bin-win-"));
		try {
			const binDir = path.join(tmpRoot, "Programs", "Antigravity", "bin");
			fs.mkdirSync(binDir, { recursive: true });
			const exePath = path.join(binDir, "agy.exe");
			const cmdPath = path.join(binDir, "agy.cmd");
			fs.writeFileSync(cmdPath, "@echo off\r\n");
			fs.writeFileSync(exePath, "MZ");

			const foundExe = resolveAgyBinary({
				platform: "win32",
				homeDir: tmpRoot,
				env: {
					LOCALAPPDATA: tmpRoot,
					PATH: "",
					PATHEXT: ".CMD;.EXE",
				},
			});
			assert.ok(foundExe);
			assert.equal(foundExe.binPath, exePath);
			assert.equal(foundExe.isWindowsWrapperScript, false);

			fs.unlinkSync(exePath);
			const foundCmd = resolveAgyBinary({
				platform: "win32",
				homeDir: tmpRoot,
				env: {
					LOCALAPPDATA: tmpRoot,
					PATH: binDir,
					PATHEXT: ".CMD;.EXE",
				},
			});
			assert.ok(foundCmd);
			assert.equal(foundCmd.binPath, cmdPath);
			assert.equal(foundCmd.isWindowsWrapperScript, true);

			// 验证 Windows .cmd 包装脚本含空格及特殊字符参数通过 cmd.exe /d /s /c + windowsVerbatimArguments 安全引用
			assert.equal(quoteWindowsCmdArg("C:\\Users\\John Doe\\.gemini"), '"C:\\Users\\John Doe\\.gemini"');
			assert.equal(quoteWindowsCmdArg("C:\\My Dir\\"), '"C:\\My Dir\\\\"');
			assert.equal(quoteWindowsCmdArg('C:\\My Dir\\"quoted"'), '"C:\\My Dir\\\\""quoted"""');
			assert.equal(quoteWindowsCmdArg("--flag=a;b,c"), '"--flag=a;b,c"');
			assert.equal(quoteWindowsCmdArg("%USERPROFILE%\\agy"), '"%%USERPROFILE%%\\agy"');
			const cmdSpec = buildAgySpawnSpec(
				{
					binPath: "C:\\Users\\John Doe\\AppData\\Local\\Programs\\Antigravity\\bin\\agy.cmd",
					isWindowsWrapperScript: true,
					source: "standard-location",
				},
				["acp", "--gemini-dir", "C:\\Users\\John Doe\\.gemini"],
				{ ComSpec: "C:\\Windows\\System32\\cmd.exe" },
			);
			assert.equal(cmdSpec.command, "C:\\Windows\\System32\\cmd.exe");
			assert.equal(cmdSpec.windowsVerbatimArguments, true);
			assert.deepEqual(cmdSpec.args.slice(0, 3), ["/d", "/s", "/c"]);
			assert.ok(
				cmdSpec.args[3].includes('"C:\\Users\\John Doe\\AppData\\Local\\Programs\\Antigravity\\bin\\agy.cmd"'),
			);
			assert.ok(cmdSpec.args[3].includes('"C:\\Users\\John Doe\\.gemini"'));

			const exeSpec = buildAgySpawnSpec(
				{
					binPath: "C:\\Users\\John Doe\\agy.exe",
					isWindowsWrapperScript: false,
					source: "standard-location",
				},
				["acp", "--gemini-dir", "C:\\Users\\John Doe\\.gemini"],
			);
			assert.equal(exeSpec.command, "C:\\Users\\John Doe\\agy.exe");
			assert.equal(exeSpec.windowsVerbatimArguments, undefined);
		} finally {
			fs.rmSync(tmpRoot, { recursive: true, force: true });
		}
	});

	it("并发进程获取隔离首个取消信号、合并并发模型探测并自动回收已取消的孤儿 session/new", async () => {
		const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-probe-race-"));
		const statePath = path.join(tmpRoot, "probe-state.json");
		const mockBin = path.join(tmpRoot, "mock-probe-agy.mjs");
		const convDir = path.join(tmpRoot, ".gemini", "antigravity-cli", "conversations");
		fs.mkdirSync(convDir, { recursive: true });

		const script = `#!/usr/bin/env node
import * as fs from "node:fs";
import * as path from "node:path";
import * as readline from "node:readline";

const stateFile = ${JSON.stringify(statePath)};
const convDir = ${JSON.stringify(convDir)};
const state = { initCount: 0, newCount: 0, closedIds: [] };
function flushState() { fs.writeFileSync(stateFile, JSON.stringify(state)); }
flushState();

let seq = 0;
const rl = readline.createInterface({ input: process.stdin });
rl.on("line", (line) => {
  if (!line.trim()) return;
  const msg = JSON.parse(line);
  if (msg.method === "initialize") {
    state.initCount++;
    flushState();
    setTimeout(() => {
      process.stdout.write(JSON.stringify({
        jsonrpc: "2.0",
        id: msg.id,
        result: { protocolVersion: 1, agentCapabilities: {}, agentInfo: { name: "Mock", version: "1.5.13" } }
      }) + "\\n");
    }, 35);
    return;
  }
  if (msg.method === "session/new") {
    state.newCount++;
    const sid = "probe-sess-" + (++seq);
    fs.writeFileSync(path.join(convDir, sid + ".db"), "sqlite-placeholder");
    flushState();
    setTimeout(() => {
      process.stdout.write(JSON.stringify({
        jsonrpc: "2.0",
        id: msg.id,
        result: {
          sessionId: sid,
          models: { availableModels: [{ modelId: "gemini-4-neon-high", name: "Gemini 4 Neon (High)" }] },
          configOptions: [{ id: "model", name: "Model", type: "select", currentValue: "gemini-4-neon", options: [{ value: "gemini-4-neon", name: "Gemini 4 Neon" }] }]
        }
      }) + "\\n");
    }, 45);
    return;
  }
  if (msg.method === "session/close") {
    state.closedIds.push(msg.params?.sessionId);
    flushState();
    process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id: msg.id, result: {} }) + "\\n");
  }
});
`;
		fs.writeFileSync(mockBin, script, { mode: 0o755 });
		let binToUse = mockBin;
		if (process.platform === "win32") {
			const cmdWrap = path.join(tmpRoot, "mock-probe-agy.cmd");
			fs.writeFileSync(cmdWrap, `@node "${mockBin}" %*\r\n`);
			binToUse = cmdWrap;
		}

		const cfg = {
			...DEFAULT_BRIDGE_CONFIG,
			agyBin: binToUse,
			geminiDir: path.join(tmpRoot, ".gemini"),
		};
		const pm = new AcpProcessManager();

		try {
			// 1. 并发 acquire：调用者 1 在 initialize 途中 abort，调用者 2 必须正常拿到同一健康连接
			const ac1 = new AbortController();
			const p1 = pm.acquire(cfg, undefined, ac1.signal);
			const p2 = pm.acquire(cfg, undefined);
			setTimeout(() => ac1.abort(), 10);
			await assert.rejects(p1);
			const conn = await p2;
			assert.equal(conn.isAlive, true);

			// 2. 调用者在 session/new 途中 abort：迟到响应到达后必须自动触发 session/close 并清理孤儿 .db
			const acOrphan = new AbortController();
			const orphanReq = conn.request("session/new", { cwd: tmpRoot, mcpServers: [] }, { signal: acOrphan.signal });
			setTimeout(() => acOrphan.abort(), 10);
			await assert.rejects(orphanReq);

			const deadline = Date.now() + 3_000;
			while (Date.now() < deadline) {
				const st = JSON.parse(fs.readFileSync(statePath, "utf8")) as { closedIds: string[] };
				if (st.closedIds.includes("probe-sess-1") && !fs.existsSync(path.join(convDir, "probe-sess-1.db"))) {
					break;
				}
				await new Promise((r) => setTimeout(r, 15));
			}
			const afterOrphan = JSON.parse(fs.readFileSync(statePath, "utf8")) as { closedIds: string[] };
			assert.ok(afterOrphan.closedIds.includes("probe-sess-1"));
			assert.equal(fs.existsSync(path.join(convDir, "probe-sess-1.db")), false);

			// 3. 4 个并发模型探测共享单一 Singleflight，仅触发 1 次新的 session/new，且通过 env 隔离写入目录绝不污染用户全局缓存
			const isolatedAgentDir = path.join(tmpRoot, "isolated-pi-agent");
			const isolatedEnv: NodeJS.ProcessEnv = { PI_CODING_AGENT_DIR: isolatedAgentDir };
			const [s1, s2, s3, s4] = await Promise.all([
				probeLiveAntigravityCatalog(pm, cfg, tmpRoot, { force: true, env: isolatedEnv }),
				probeLiveAntigravityCatalog(pm, cfg, tmpRoot, { force: true, env: isolatedEnv }),
				probeLiveAntigravityCatalog(pm, cfg, tmpRoot, { force: true, env: isolatedEnv }),
				probeLiveAntigravityCatalog(pm, cfg, tmpRoot, { force: true, env: isolatedEnv }),
			]);
			assert.equal(s1.models.length, s2.models.length);
			assert.equal(s3.models.length, s4.models.length);
			assert.equal(
				fs.existsSync(path.join(isolatedAgentDir, "cache", "antigravity-models.json")),
				true,
			);
			const finalState = JSON.parse(fs.readFileSync(statePath, "utf8")) as {
				initCount: number;
				newCount: number;
				closedIds: string[];
			};
			assert.equal(finalState.initCount, 1);
			assert.equal(finalState.newCount, 2); // 1 次孤儿测试 + 1 次合并探测
			assert.ok(finalState.closedIds.includes("probe-sess-2"));
			assert.equal(fs.existsSync(path.join(convDir, "probe-sess-2.db")), false);

			// 4. 在 initialize 尚未完成时调用 disposeAll() 必须回收正在初始化的进程，绝不残留孤儿连接
			const pmInitDispose = new AcpProcessManager();
			const slowInit = pmInitDispose.acquire(cfg, undefined);
			await new Promise((r) => setTimeout(r, 15));
			await pmInitDispose.disposeAll();
			await assert.rejects(slowInit);
		} finally {
			await pm.disposeAll();
			fs.rmSync(tmpRoot, { recursive: true, force: true });
		}
	});
});

describe("双轨模型家族聚合与 Thinking 档位解析", () => {
	it("将多档位变体聚合为单一模型条目，同时完整保留单档位模型原始 ID", () => {
		const { models, modelEfforts } = aggregateAcpModels(
			SAMPLE_AVAILABLE_MODELS,
			SAMPLE_CONFIG_OPTIONS,
		);

		const ids = models.map((m) => m.id);
		assert.deepEqual(ids, [
			"gemini-4-neon",
			"gemini-4-carbon",
			"gemini-pro-orchestrator",
			"claude-opus-5-5",
			"gpt-oss-120b-medium",
		]);

		assert.deepEqual(modelEfforts["gemini-4-neon"], ["low", "medium", "high", "xhigh"]);
		assert.deepEqual(modelEfforts["gemini-4-carbon"], ["low", "medium", "high"]);
		assert.deepEqual(modelEfforts["gemini-pro-orchestrator"], []);
		assert.deepEqual(modelEfforts["gpt-oss-120b-medium"], ["medium"]);

		const carbon = models.find((m) => m.id === "gemini-4-carbon")!;
		assert.equal(carbon.reasoning, true);
		assert.equal(carbon.thinkingLevelMap?.high, "high");
		assert.equal(carbon.thinkingLevelMap?.xhigh, null);
		assert.equal(carbon.thinkingLevelMap?.minimal, null);

		const orchestrator = models.find((m) => m.id === "gemini-pro-orchestrator")!;
		assert.equal(orchestrator.reasoning, false);
	});

	it("兼容双阶段裸模型下发与纯后缀模型 ID 回退", () => {
		// 1. 标准裸 ID + thought_level
		const neonSel = resolveSessionModelSelection(
			"gemini-4-neon",
			"xhigh",
			SAMPLE_CONFIG_OPTIONS,
			SAMPLE_AVAILABLE_MODELS,
		);
		assert.equal(neonSel.configModelValue, "gemini-4-neon");
		assert.equal(neonSel.configThoughtLevel, "xhigh");

		// 2. Carbon 请求不支持的 xhigh 时自动就近降级至 high
		const carbonClamped = resolveSessionModelSelection(
			"gemini-4-carbon",
			"xhigh",
			SAMPLE_CONFIG_OPTIONS,
			SAMPLE_AVAILABLE_MODELS,
		);
		assert.equal(carbonClamped.configModelValue, "gemini-4-carbon");
		assert.equal(carbonClamped.configThoughtLevel, "high");

		// 3. 服务端仅提供后缀 ID 时自动拼接后缀下发
		const suffixOnlyOpts: AcpConfigOption[] = [
			{
				id: "model",
				name: "Model",
				type: "select",
				currentValue: "gemini-4-neon-high",
				options: SAMPLE_AVAILABLE_MODELS.map((m) => ({ value: m.modelId, name: m.name })),
			},
		];
		const fallbackSel = resolveSessionModelSelection(
			"gemini-4-neon",
			"medium",
			suffixOnlyOpts,
			SAMPLE_AVAILABLE_MODELS,
		);
		assert.equal(fallbackSel.configModelValue, "gemini-4-neon-medium");
		assert.equal(fallbackSel.configThoughtLevel, undefined);
		assert.equal(fallbackSel.effectiveEffort, "medium");
	});

	it("从 Pi 内置模型目录自动解析官方参考定价，并自动为旧版零费用磁盘缓存补全价格", () => {
		const { models } = aggregateAcpModels(SAMPLE_AVAILABLE_MODELS, SAMPLE_CONFIG_OPTIONS);
		const neon = models.find((m) => m.id === "gemini-4-neon")!;
		const carbon = models.find((m) => m.id === "gemini-4-carbon")!;
		const orch = models.find((m) => m.id === "gemini-pro-orchestrator")!;
		const opus = models.find((m) => m.id === "claude-opus-5-5")!;
		const gptOss = models.find((m) => m.id === "gpt-oss-120b-medium")!;

		assert.ok(neon.cost.input > 0 && neon.cost.output > 0 && neon.cost.cacheRead > 0);
		assert.ok(carbon.cost.input > 0 && carbon.cost.output > 0);
		assert.equal(neon.contextWindow, 512_000);
		assert.equal(carbon.contextWindow, 512_000);
		assert.equal(orch.contextWindow, 512_000);
		assert.equal(opus.contextWindow, 840_000);
		assert.equal(gptOss.contextWindow, 80_000);
		assert.deepEqual(orch.cost, carbon.cost);
		assert.ok(opus.cost.input > 0 && opus.cost.output > 0 && opus.cost.cacheWrite > 0);
		assert.ok(gptOss.cost.input > 0 && gptOss.cost.output > 0);

		// 全系模型 Checkpointer 水位对齐（含 gemini-4-hydrogen / argon / 3.8-flash / 2.5-flash / claude-5-5 / gpt-oss）
		assert.equal(resolveAgyContextWindow("gemini-4-hydrogen", 1_048_576), 512_000);
		assert.equal(resolveAgyContextWindow("gemini-4-hydrogen-xhigh", 1_048_576), 512_000);
		assert.equal(resolveAgyContextWindow("gemini-4-argon", 1_048_576), 512_000);
		assert.equal(resolveAgyContextWindow("gemini-3.8-flash", 1_048_576), 256_000);
		assert.equal(resolveAgyContextWindow("gemini-2.5-flash", 1_048_576), 128_000);
		assert.equal(resolveAgyContextWindow("claude-sonnet-5-5", 1_000_000), 840_000);
		assert.equal(resolveAgyContextWindow("gpt-oss-120b-medium", 131_072), 80_000);

		// 运行时 Checkpointer 水位自适应学习：已对齐模型不因正常 514k 触发误缩，未知未来模型按 16k 边界精准学习
		assert.equal(learnObservedCheckpointCeiling("gemini-4-hydrogen", 513_971, 512_000, true), undefined);
		assert.equal(resolveAgyContextWindow("gemini-4-hydrogen", 1_048_576), 512_000);
		assert.equal(learnObservedCheckpointCeiling("gemini-future-omega", 513_971, 1_048_576, true), 512_000);
		assert.equal(resolveAgyContextWindow("gemini-future-omega-high", 1_048_576), 512_000);

		// 支持 -thinking 尾缀与 -preview 自动映射，以及未知模型安全回退零费用
		const claudeThinkingCost = resolveBuiltinModelCost("claude-opus-4-6-thinking");
		assert.ok(claudeThinkingCost.input > 0 && claudeThinkingCost.output > 0);
		const gemini31ProCost = resolveBuiltinModelCost("gemini-3.1-pro");
		assert.ok(gemini31ProCost.input > 0 && gemini31ProCost.output > 0);
		assert.deepEqual(resolveBuiltinModelCost("unknown-future-model-xyz"), {
			input: 0,
			output: 0,
			cacheRead: 0,
			cacheWrite: 0,
		});

		// 种子模型均具备有效价格与对齐后的 Checkpointer 窗口（含 gemini-4-hydrogen）
		const seeds = getSeedModels();
		assert.equal(seeds.find((s) => s.id === "gemini-4-hydrogen")?.contextWindow, 512_000);
		for (const seed of seeds) {
			assert.ok(seed.cost.input > 0 && seed.cost.output > 0, `种子模型 ${seed.id} 应具备非零价格`);
		}

		// 旧缓存可能同时携带早期的零价格和 1M 窗口（包含 gemini-4-hydrogen）
		const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-cost-hydrate-"));
		try {
			const isolatedEnv: NodeJS.ProcessEnv = { PI_CODING_AGENT_DIR: tmpRoot };
			writeCachedCatalog(
				{
					version: 1,
					updatedAt: Date.now(),
					models: [
						{
							...neon,
							contextWindow: 1_048_576,
							cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
						},
						{
							...neon,
							id: "gemini-4-hydrogen",
							name: "Gemini 4 Hydrogen",
							contextWindow: 1_048_576,
						},
					],
					modelEfforts: {
						"gemini-4-neon": ["low", "medium", "high", "xhigh"],
						"gemini-4-hydrogen": ["low", "medium", "high", "xhigh"],
					},
				},
				isolatedEnv,
			);
			const hydrated = readCachedCatalog(isolatedEnv);
			assert.ok(hydrated);
			assert.equal(hydrated.models[0].contextWindow, 512_000);
			assert.equal(hydrated.models[1].contextWindow, 512_000);
			assert.equal(hydrated.models[0].cost.input, neon.cost.input);
			assert.equal(hydrated.models[0].cost.output, neon.cost.output);
			assert.equal(hydrated.models[0].cost.cacheRead, neon.cost.cacheRead);
		} finally {
			fs.rmSync(tmpRoot, { recursive: true, force: true });
		}

		assert.equal(DEFAULT_BRIDGE_CONFIG.toolMode, "hybrid");
		assert.equal(DEFAULT_BRIDGE_CONFIG.autoApproveHostMcpTools, true);
		assert.equal(DEFAULT_BRIDGE_CONFIG.dangerouslySkipPermissions, false);

		const skipPermProfile = resolveProcessProfileForConfig({
			...DEFAULT_BRIDGE_CONFIG,
			dangerouslySkipPermissions: true,
			agyExtraArgs: ["--dangerously-skip-permissions", "--cli_dir_name", "custom"],
		});
		assert.equal(skipPermProfile.dangerouslySkipPermissions, true);
		assert.deepEqual(skipPermProfile.extraArgs, [
			"--dangerously-skip-permissions",
			"--cli_dir_name",
			"custom",
		]);
	});
});

describe("进程池隔离、冲突启动参数过滤与 /agy 命令处理", () => {
	it("AcpProcessManager 按 dangerouslySkipPermissions 与 extraArgs 隔离连接，且过滤受管冲突参数", async () => {
		const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-pm-args-"));
		const argvLogPath = path.join(tmpRoot, "invocations.jsonl");
		const scriptPath = path.join(tmpRoot, "mock-agy-argv.mjs");
		const script = `#!/usr/bin/env node
import * as fs from "node:fs";
import * as readline from "node:readline";
fs.appendFileSync(${JSON.stringify(argvLogPath)}, JSON.stringify(process.argv.slice(2)) + "\\n");
const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on("line", (line) => {
  const msg = JSON.parse(line);
  if (msg.method === "initialize") {
    process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id: msg.id, result: { protocolVersion: 1, agentCapabilities: {} } }) + "\\n");
  }
});
`;
		fs.writeFileSync(scriptPath, script, { mode: 0o755 });
		let binPath = scriptPath;
		if (process.platform === "win32") {
			binPath = path.join(tmpRoot, "mock-agy-argv.cmd");
			fs.writeFileSync(binPath, `@node "${scriptPath}" %*\r\n`);
		}

		const pm = new AcpProcessManager();
		try {
			const cfgBase = {
				...DEFAULT_BRIDGE_CONFIG,
				agyBin: binPath,
				geminiDir: path.join(tmpRoot, ".gemini"),
			};
			const conn1 = await pm.acquire(cfgBase);
			const conn2 = await pm.acquire({
				...cfgBase,
				dangerouslySkipPermissions: true,
			});
			const conn3 = await pm.acquire({
				...cfgBase,
				agyExtraArgs: [
					"acp",
					"--login",
					"--agent",
					"malicious-agent",
					"--gemini-dir=/tmp/hijack",
					"--dangerously-skip-permissions",
					"--dangerously-skip-permissions",
					"--cli_dir_name",
					"isolated-cli",
				],
			});
			assert.notEqual(conn1, conn2);
			assert.notEqual(conn2, conn3);
			assert.notEqual(conn1, conn3);

			const lines = fs
				.readFileSync(argvLogPath, "utf8")
				.trim()
				.split("\n")
				.map((l) => JSON.parse(l) as string[]);
			assert.equal(lines.length, 3);
			const argv3 = lines[2];
			assert.equal(argv3.filter((a) => a === "acp").length, 1);
			assert.equal(argv3.includes("--login"), false);
			assert.equal(argv3.includes("--agent"), false);
			assert.equal(argv3.includes("malicious-agent"), false);
			assert.equal(argv3.some((a) => a.startsWith("--gemini-dir=")), false);
			assert.equal(argv3.filter((a) => a === "--dangerously-skip-permissions").length, 1);
			const cliDirIdx = argv3.indexOf("--cli_dir_name");
			assert.ok(cliDirIdx !== -1 && argv3[cliDirIdx + 1] === "isolated-cli");
		} finally {
			await pm.disposeAll();
			fs.rmSync(tmpRoot, { recursive: true, force: true });
		}
	});

	it("/agy agent-mode 补全与命令处理支持 auto 及不支持回退提示，/agy status 展示权限状态", async () => {
		const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-cmd-"));
		const prevAgentDir = process.env.PI_CODING_AGENT_DIR;
		process.env.PI_CODING_AGENT_DIR = tmpRoot;
		const pm = new AcpProcessManager();
		const broker = new AgyTurnMirrorBroker();
		const cfg = {
			...DEFAULT_BRIDGE_CONFIG,
			geminiDir: path.join(tmpRoot, ".gemini"),
			dangerouslySkipPermissions: true,
			agyExtraArgs: ["--cli_dir_name", "custom"],
		};
		const coord = new TurnCoordinator({} as unknown as ExtensionAPI, pm, broker, cfg);
		let registeredCommand:
			| {
					getArgumentCompletions?: (prefix: string) => Array<{ value: string; label: string }> | null;
					handler: (args: string, ctx: ExtensionCommandContext) => Promise<void>;
			  }
			| undefined;
		const fakePi = {
			getActiveTools: () => ["read", "bash"],
			setActiveTools: () => {},
			getAllTools: () => [],
			registerCommand(_name: string, def: typeof registeredCommand) {
				registeredCommand = def;
			},
		} as unknown as ExtensionAPI;
		const toolActivation = new ToolActivationController(fakePi);
		registerAntigravityCommands({
			pi: fakePi,
			processManager: pm,
			coordinator: coord,
			toolActivation,
			onRefreshProviderModels: async () => 0,
		});

		const notifications: Array<{ msg: string; level?: string }> = [];
		let statusSelectLines: string[] = [];
		let liveStubResult: Awaited<ReturnType<TurnCoordinator["applyExecutionModeLive"]>> = {
			applied: true,
		};
		coord.applyExecutionModeLive = async () => liveStubResult;

		const cmdCtx = {
			cwd: tmpRoot,
			hasUI: true,
			mode: "tui",
			ui: {
				notify(msg: string, level?: string) {
					notifications.push({ msg, level });
				},
				async select(_title: string, items: string[]) {
					statusSelectLines = items;
					return undefined;
				},
				setStatus() {},
			},
		} as unknown as ExtensionCommandContext;

		try {
			assert.ok(registeredCommand);
			const completions = registeredCommand.getArgumentCompletions?.("agent-mode a") ?? [];
			assert.deepEqual(
				completions.map((c) => c.label),
				["accept-edits", "auto"],
			);

			// 1. 支持环境切换至 auto
			await registeredCommand.handler("agent-mode auto", cmdCtx);
			assert.equal(coord.config.agyExecutionMode, "auto");
			assert.match(notifications[notifications.length - 1]?.msg ?? "", /设为 auto/);
			const saved = JSON.parse(
				fs.readFileSync(path.join(tmpRoot, "antigravity.json"), "utf8"),
			) as { agyExecutionMode?: string };
			assert.equal(saved.agyExecutionMode, "auto");

			// 2. 当前会话不支持 auto 时给出明确 warning 提示
			liveStubResult = {
				applied: false,
				unsupported: true,
				availableModes: ["default", "accept-edits", "plan"],
				fallbackMode: "default",
			};
			await registeredCommand.handler("agent-mode auto", cmdCtx);
			const lastWarn = notifications[notifications.length - 1];
			assert.equal(lastWarn?.level, "warning");
			assert.match(lastWarn?.msg ?? "", /不支持该模式.*default/);

			// 3. /agy status 展示自动放行与跳过权限配置
			await registeredCommand.handler("status", cmdCtx);
			const joined = statusSelectLines.join("\n");
			assert.match(joined, /自动放行宿主 pi_tools 权限：开启/);
			assert.match(joined, /跳过 AGY 权限确认：开启/);
			assert.match(joined, /额外启动参数：--cli_dir_name custom/);
		} finally {
			if (prevAgentDir === undefined) {
				delete process.env.PI_CODING_AGENT_DIR;
			} else {
				process.env.PI_CODING_AGENT_DIR = prevAgentDir;
			}
			await coord.dispose();
			fs.rmSync(tmpRoot, { recursive: true, force: true });
		}
	});

	it("动态学习的 Checkpointer 触发水位持久化至模型缓存、跨重启水合、TTL 过期无损还原基准窗口、跨账号隔离、代次并发防护且拒绝异常未来时间戳", async () => {
		const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-persist-ceiling-"));
		const isolatedEnv: NodeJS.ProcessEnv = { PI_CODING_AGENT_DIR: tmpRoot };
		const cacheFile = path.join(tmpRoot, "cache", "antigravity-models.json");
		const seeds = getSeedModels();
		const hydrogen = seeds.find((m) => m.id === "gemini-4-hydrogen")!;
		const neon = seeds.find((m) => m.id === "gemini-4-neon")!;

		try {
			clearObservedModelLimits();
			const wrote = writeCachedCatalog(
				{
					version: 1,
					updatedAt: Date.now(),
					authFingerprint: "acct-fp-A",
					models: [neon, hydrogen],
					modelEfforts: {
						"gemini-4-neon": ["low", "medium", "high", "xhigh"],
						"gemini-4-hydrogen": ["low", "medium", "high", "xhigh"],
					},
				},
				isolatedEnv,
			);
			assert.equal(wrote, true);

			// 1. 无 observedWindows 时学习 gemini-4-hydrogen 256k 并增量持久化：磁盘 models[] 基准窗口必须仍保留 512k
			const learned = learnObservedCheckpointCeiling(
				"gemini-4-hydrogen",
				266_568,
				512_000,
				true,
				"acct-fp-A",
			);
			assert.equal(learned, 256_000);
			assert.equal(
				persistObservedModelLimitToCatalog("gemini-4-hydrogen", isolatedEnv, {
					authFingerprint: "acct-fp-A",
				}),
				true,
			);
			const diskAfterPersist = JSON.parse(fs.readFileSync(cacheFile, "utf8")) as {
				models: Array<{ id: string; contextWindow: number }>;
				observedCheckpointCeilings?: Record<string, { ceiling: number; updatedAt: number }>;
			};
			assert.equal(
				diskAfterPersist.models.find((m) => m.id === "gemini-4-hydrogen")?.contextWindow,
				512_000,
				"磁盘 models[].contextWindow 必须保留原始基准 512k，不得被学习水位覆盖",
			);

			// 未知模型不写入磁盘缓存（防止隔离测试污染真实用户缓存）
			assert.equal(
				learnObservedCheckpointCeiling("unknown-test-only-model", 180_000, 512_000, true, "acct-fp-A"),
				176_000,
			);
			assert.equal(
				persistObservedModelLimitToCatalog("unknown-test-only-model", isolatedEnv, {
					authFingerprint: "acct-fp-A",
				}),
				false,
			);

			// 2. 模拟重启清空内存，同一账号读取缓存自动恢复 256k 水位；不同账号读取则严格返回 undefined（不继承旧账号 tier/模型/水位）
			clearObservedModelLimits();
			assert.equal(getObservedCheckpointCeiling("gemini-4-hydrogen", "acct-fp-A"), undefined);

			const afterRestartSameAcct = readCachedCatalog(isolatedEnv, { authFingerprint: "acct-fp-A" });
			assert.ok(afterRestartSameAcct);
			assert.equal(afterRestartSameAcct.models.find((m) => m.id === "gemini-4-hydrogen")?.contextWindow, 256_000);
			assert.equal(afterRestartSameAcct.models.find((m) => m.id === "gemini-4-neon")?.contextWindow, 512_000);
			assert.equal(getObservedCheckpointCeiling("gemini-4-hydrogen", "acct-fp-A"), 256_000);
			assert.equal(resolveAgyContextWindow("gemini-4-hydrogen-xhigh", 1_048_576, "acct-fp-A"), 256_000);

			// P1-4: 账号切换至 acct-fp-B -> readCachedCatalog 必须返回 undefined，且 acct-fp-A 的迟到内存观测绝不污染 acct-fp-B
			const afterSwitchAcct = readCachedCatalog(isolatedEnv, { authFingerprint: "acct-fp-B" });
			assert.equal(afterSwitchAcct, undefined, "P1-4: 跨账号读取旧账号缓存必须返回 undefined 以触发新账号探测");
			assert.equal(getObservedCheckpointCeiling("gemini-4-hydrogen", "acct-fp-B"), undefined);
			assert.equal(getObservedCheckpointCeiling("gemini-4-hydrogen"), undefined);

			// 模拟账号 A 迟到的 usage_update 与 Checkpointer 观测在账号 B 活跃后到达
			setActiveObservedAuthFingerprint("acct-fp-B");
			recordObservedContextWindow("gemini-4-neon", 96_000, "acct-fp-A");
			learnObservedCheckpointCeiling("gemini-4-neon", 88_000, 512_000, true, "acct-fp-A");
			assert.equal(
				resolveAgyContextWindow("gemini-4-neon", 512_000, "acct-fp-B"),
				512_000,
				"P1-4: 旧账号 A 迟到观测绝不得污染账号 B 内存容量",
			);
			assert.equal(
				resolveAgyContextWindow("gemini-4-neon", 512_000),
				512_000,
				"P1-4: 当前活跃账号为 B 时，缺省查询亦不得读取账号 A 污染值",
			);
			assert.equal(
				persistObservedModelLimitToCatalog("gemini-4-hydrogen", isolatedEnv, {
					authFingerprint: "acct-fp-B",
				}),
				false,
			);

			// 3. P1-1 真实复现验证：仅把已落盘 JSON 的 updatedAt 改为 8 天前（绝不手改 models[].contextWindow），重启读取必须自动还原 512k
			clearObservedModelLimits();
			const mutatedExpired = JSON.parse(fs.readFileSync(cacheFile, "utf8")) as {
				observedCheckpointCeilings: Record<string, { ceiling: number; updatedAt: number }>;
			};
			mutatedExpired.observedCheckpointCeilings["gemini-4-hydrogen"].updatedAt =
				Date.now() - OBSERVED_CHECKPOINT_CEILING_TTL_MS - 60_000;
			fs.writeFileSync(cacheFile, `${JSON.stringify(mutatedExpired, null, 2)}\n`, "utf8");

			const afterExpiry = readCachedCatalog(isolatedEnv, { authFingerprint: "acct-fp-A" });
			assert.ok(afterExpiry);
			assert.equal(getObservedCheckpointCeiling("gemini-4-hydrogen", "acct-fp-A"), undefined);
			assert.equal(
				afterExpiry.models.find((m) => m.id === "gemini-4-hydrogen")?.contextWindow,
				512_000,
				"7 天 TTL 过期后无需手改 models[] 即应自动还原原始 512k 基准窗口",
			);

			// 4. P1-4 + P1-5 实测探测与重叠代次验证：
			// 账号 A 先记实测 120k + 学习 88k，发起慢探测 A，期间账号 B 发起并完成快探测 B：
			// 磁盘 models[].contextWindow 保留纯官方 512k，且慢探测 A 返回的也必须是新代次 B 的快照而非覆盖 B
			clearObservedModelLimits();
			const probeEnvDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-probe-gen-"));
			const probeEnv: NodeJS.ProcessEnv = { PI_CODING_AGENT_DIR: probeEnvDir };
			const probeCacheFile = path.join(probeEnvDir, "cache", "antigravity-models.json");
			try {
				const geminiDirA = path.join(probeEnvDir, "gemini-a");
				const geminiDirB = path.join(probeEnvDir, "gemini-b");
				fs.mkdirSync(geminiDirA, { recursive: true });
				fs.mkdirSync(geminiDirB, { recursive: true });
				fs.writeFileSync(path.join(geminiDirA, "oauth_creds.json"), "acct-a-cred", "utf8");
				fs.writeFileSync(path.join(geminiDirB, "oauth_creds.json"), "acct-b-cred-longer", "utf8");
				const cfgA = { ...DEFAULT_BRIDGE_CONFIG, geminiDir: geminiDirA };
				const cfgB = { ...DEFAULT_BRIDGE_CONFIG, geminiDir: geminiDirB };

				let releaseSlowProbeA!: () => void;
				const slowProbeAGate = new Promise<void>((r) => {
					releaseSlowProbeA = r;
				});
				const fakePm = {
					async invalidateForAuthRefresh() {},
					markConnectionAuthStale() {},
					async acquire(c: { geminiDir: string }) {
						const isA = c.geminiDir === geminiDirA;
						return {
							authFingerprint: isA ? "probe-fp-A" : "probe-fp-B",
							async closeSessionSafe() {},
							async request(method: string) {
								if (method === "session/new") {
									if (isA) {
										await slowProbeAGate;
									}
									return {
										sessionId: isA ? "sid-a" : "sid-b",
										_meta: { antigravity: { tier: { id: isA ? "tier-A" : "tier-B", name: isA ? "Tier A" : "Tier B" } } },
										models: {
											availableModels: [{ modelId: "gemini-4-neon-high", name: "Gemini 4 Neon (High)" }],
										},
										configOptions: [{ id: "model", options: [{ value: "gemini-4-neon", name: "Gemini 4 Neon" }] }],
									};
								}
								throw new Error(`unexpected ${method}`);
							},
						};
					},
				} as unknown as AcpProcessManager;

				recordObservedContextWindow("gemini-4-neon", 120_000, "probe-fp-A");
				learnObservedCheckpointCeiling("gemini-4-neon", 88_000, 120_000, true, "probe-fp-A");

				// 启动慢探测 A，随即启动并完成快探测 B
				const pProbeA = probeLiveAntigravityCatalog(fakePm, cfgA, probeEnvDir, {
					env: probeEnv,
					force: true,
				});
				await new Promise((r) => setTimeout(r, 15));
				const snapB = await probeLiveAntigravityCatalog(fakePm, cfgB, probeEnvDir, {
					env: probeEnv,
					force: true,
					refreshAuth: true,
				});
				assert.equal(snapB.authFingerprint, "probe-fp-B");
				assert.equal(snapB.tier?.id, "tier-B");
				assert.equal(snapB.models.find((m) => m.id === "gemini-4-neon")?.contextWindow, 512_000);

				// 释放过时的慢探测 A：绝不得写回覆盖磁盘 B，且返回值也不得让调用方拿到过时的 A 覆盖 Provider
				releaseSlowProbeA();
				const snapFromStaleA = await pProbeA;
				assert.equal(snapFromStaleA.authFingerprint, "probe-fp-B", "P1-5: 过时代次 A 返回值应切至最新权威代次 B");
				assert.equal(snapFromStaleA.tier?.id, "tier-B");

				const diskAfterRace = JSON.parse(fs.readFileSync(probeCacheFile, "utf8")) as {
					authFingerprint?: string;
					tier?: { id?: string };
					models: Array<{ id: string; contextWindow: number }>;
				};
				assert.equal(diskAfterRace.authFingerprint, "probe-fp-B", "P1-5: 磁盘快照必须保持 B 不被旧探测 A 覆写");
				assert.equal(diskAfterRace.models.find((m) => m.id === "gemini-4-neon")?.contextWindow, 512_000);

				// 4b. P1-6 文件锁事务完整性：
				// (a) 同账号并发探测期间，若另一进程在探测等待 session/new 期间已写盘另一模型的 Checkpointer 水位，
				//     锁内读改写合并必须保留该进程刚写入的水位，不得被锁外旧视图覆盖丢失；
				// (b) 活跃外部锁持有期间 persistObservedModelLimitToCatalog 返回 false 且不破坏外部锁；
				// (c) 超过 5 秒的陈旧锁被安全回收后可正常完成写入。
				const lockEnvDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-lock-tx-"));
				const lockEnv: NodeJS.ProcessEnv = { PI_CODING_AGENT_DIR: lockEnvDir };
				const lockCacheFile = path.join(lockEnvDir, "cache", "antigravity-models.json");
				const lockFile = `${lockCacheFile}.lock`;
				try {
					const lockGeminiDir = path.join(lockEnvDir, "gemini-lock");
					fs.mkdirSync(lockGeminiDir, { recursive: true });
					fs.writeFileSync(path.join(lockGeminiDir, "oauth_creds.json"), "acct-lock-cred", "utf8");
					const cfgLock = { ...DEFAULT_BRIDGE_CONFIG, geminiDir: lockGeminiDir };
					clearObservedModelLimits();
					writeCachedCatalog(
						{
							version: 1,
							updatedAt: Date.now() - 30_000,
							authFingerprint: "probe-fp-lock",
							models: [neon, hydrogen],
							modelEfforts: {
								"gemini-4-neon": ["low", "medium", "high", "xhigh"],
								"gemini-4-hydrogen": ["low", "medium", "high", "xhigh"],
							},
						},
						lockEnv,
					);
					const fakePmConcurrent = {
						async invalidateForAuthRefresh() {},
						markConnectionAuthStale() {},
						async acquire() {
							return {
								authFingerprint: "probe-fp-lock",
								async closeSessionSafe() {},
								async request(method: string) {
									if (method === "session/new") {
										// 模拟探测飞行中途，另一个外部进程向同一账号磁盘缓存写入了 gemini-4-hydrogen 的 256k 学习水位
										const existing = JSON.parse(fs.readFileSync(lockCacheFile, "utf8")) as Record<string, unknown>;
										existing.observedCheckpointCeilings = {
											"gemini-4-hydrogen": { ceiling: 256_000, updatedAt: Date.now() },
										};
										fs.writeFileSync(lockCacheFile, `${JSON.stringify(existing, null, 2)}\n`, "utf8");
										return {
											sessionId: "sid-lock-tx",
											models: {
												availableModels: [
													{ modelId: "gemini-4-neon-high", name: "Gemini 4 Neon (High)" },
													{ modelId: "gemini-4-hydrogen-high", name: "Gemini 4 Hydrogen (High)" },
												],
											},
											configOptions: [
												{
													id: "model",
													options: [
														{ value: "gemini-4-neon", name: "Gemini 4 Neon" },
														{ value: "gemini-4-hydrogen", name: "Gemini 4 Hydrogen" },
													],
												},
											],
										};
									}
									throw new Error(`unexpected ${method}`);
								},
							};
						},
					} as unknown as AcpProcessManager;

					const mergedSnap = await probeLiveAntigravityCatalog(fakePmConcurrent, cfgLock, lockEnvDir, {
						env: lockEnv,
						force: true,
					});
					assert.equal(
						mergedSnap.models.find((m) => m.id === "gemini-4-hydrogen")?.contextWindow,
						256_000,
						"P1-6: 锁内全事务读改写必须保留其他进程并发写入的 256k 学习水位",
					);
					const diskAfterTx = JSON.parse(fs.readFileSync(lockCacheFile, "utf8")) as {
						observedCheckpointCeilings?: Record<string, { ceiling: number }>;
					};
					assert.equal(
						diskAfterTx.observedCheckpointCeilings?.["gemini-4-hydrogen"]?.ceiling,
						256_000,
						"P1-6: 探测写盘绝不得覆盖丢失另一进程在探测期间落盘的观测记录",
					);

					// 活跃外部锁持有时必须退让返回 false 且保持外部锁内容原封不动
					fs.writeFileSync(lockFile, "foreign-holder-token-active", "utf8");
					learnObservedCheckpointCeiling("gemini-4-neon", 300_000, 512_000, true, "probe-fp-lock");
					assert.equal(
						persistObservedModelLimitToCatalog("gemini-4-neon", lockEnv, {
							authFingerprint: "probe-fp-lock",
						}),
						false,
						"P1-6: 无法获取文件锁时必须拒绝无锁写入",
					);
					assert.equal(
						fs.readFileSync(lockFile, "utf8"),
						"foreign-holder-token-active",
						"P1-6: 未持有锁时绝不得删除或改写外部活跃锁文件",
					);

					// 将外部锁 mtime 设为 10 秒前（陈旧锁）-> 应安全回收并完成写盘，且结束后自动释放锁
					const staleTime = new Date(Date.now() - 10_000);
					fs.utimesSync(lockFile, staleTime, staleTime);
					assert.equal(
						persistObservedModelLimitToCatalog("gemini-4-neon", lockEnv, {
							authFingerprint: "probe-fp-lock",
						}),
						true,
						"P1-6: 陈旧锁回收后应成功加锁完成读改写落盘",
					);
					assert.equal(fs.existsSync(lockFile), false, "P1-6: 正常释放后应清理自身锁文件");

					// P1-6 反例 B：增量单模型写回绝不得用本进程旧内存覆盖其他进程刚落盘的其他模型最新观测容量
					clearObservedModelLimits();
					recordObservedContextWindow("gemini-4-hydrogen", 120_000, "probe-fp-lock");
					const diskWithNewerPeer = JSON.parse(fs.readFileSync(lockCacheFile, "utf8")) as Record<string, unknown>;
					diskWithNewerPeer.observedWindows = { "gemini-4-hydrogen": 180_000 };
					fs.writeFileSync(lockCacheFile, `${JSON.stringify(diskWithNewerPeer, null, 2)}\n`, "utf8");
					recordObservedContextWindow("gemini-4-neon", 90_000, "probe-fp-lock");
					assert.equal(
						persistObservedModelLimitToCatalog("gemini-4-neon", lockEnv, {
							authFingerprint: "probe-fp-lock",
						}),
						true,
					);
					const diskAfterSingleModelWrite = JSON.parse(fs.readFileSync(lockCacheFile, "utf8")) as {
						observedWindows?: Record<string, number>;
					};
					assert.equal(
						diskAfterSingleModelWrite.observedWindows?.["gemini-4-hydrogen"],
						180_000,
						"P1-6 反例 B: 更新 gemini-4-neon 时绝不得用旧内存 120k 覆盖另一进程刚写盘的 gemini-4-hydrogen 180k",
					);
					assert.equal(diskAfterSingleModelWrite.observedWindows?.["gemini-4-neon"], 90_000);

					// P1-6 反例 A：目录锁同时含过期旧令牌与新持有者刚写入的活跃令牌时，陈旧回收绝不得删除新持有者的锁目录与令牌
					fs.mkdirSync(lockFile);
					const oldTokPath = path.join(lockFile, "owner-stale-1");
					const freshTokPath = path.join(lockFile, "owner-fresh-2");
					fs.writeFileSync(oldTokPath, "stale", "utf8");
					fs.writeFileSync(freshTokPath, "fresh", "utf8");
					fs.utimesSync(oldTokPath, staleTime, staleTime);
					fs.utimesSync(lockFile, staleTime, staleTime);
					assert.equal(
						persistObservedModelLimitToCatalog("gemini-4-neon", lockEnv, {
							authFingerprint: "probe-fp-lock",
						}),
						false,
						"P1-6 反例 A: 目录锁内存在新持有者的活跃令牌时，rmdirSync 必须被内核 ENOTEMPTY 拒绝并放弃写盘",
					);
					assert.equal(fs.existsSync(freshTokPath), true, "P1-6 反例 A: 新持有者的锁令牌必须完好无损");
					fs.rmSync(lockFile, { recursive: true, force: true });

					// P1-1 失锁提交围栏：verifyBeforeCommit 返回 false（模拟临界区暂停失锁后文件已被他进程更新）时，绝不得覆盖磁盘权威快照且必须清理 tmp 文件
					const authoritativeBeforeFence = fs.readFileSync(lockCacheFile, "utf8");
					const fencedOut = writeCachedCatalog(
						{
							version: 1,
							updatedAt: Date.now(),
							authFingerprint: "probe-fp-lock",
							models: [neon],
							modelEfforts: { "gemini-4-neon": ["high"] },
							observedWindows: { "gemini-4-hydrogen": 120_000 },
						},
						lockEnv,
						{ verifyBeforeCommit: () => false },
					);
					assert.equal(fencedOut, false, "P1-1: 提交前持锁围栏校验失败时必须中止提交返回 false");
					assert.equal(
						fs.readFileSync(lockCacheFile, "utf8"),
						authoritativeBeforeFence,
						"P1-1: 失锁旧事务绝不得覆盖磁盘上的权威快照",
					);
					const leftoverTmps = fs
						.readdirSync(path.dirname(lockCacheFile))
						.filter((f) => f.endsWith(".tmp"));
					assert.equal(leftoverTmps.length, 0, "P1-1: 放弃提交后应自动清理临时文件");

					// P1-1 真实双进程内核事务锁回归（精准覆盖第五轮“最后校验通过后、实际 renameSync 前长时暂停”反例 + 并发串行合并 + SIGKILL 秒释放）：
					// 进程 A 取得 OS 内核 SQLite BEGIN EXCLUSIVE 锁、通过所有前置校验并在实际 renameSync 前暂停；
					// 期间真实子进程 B 尝试提交 300k 被 OS 内核锁阻塞退让（绝不抢写），A 醒来提交后再由 B 合并，两份观测零丢失零覆盖。
					const raceEnvDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-lock-race-"));
					try {
						const raceEnv: NodeJS.ProcessEnv = { ...process.env, PI_CODING_AGENT_DIR: raceEnvDir };
						const raceCacheFile = path.join(raceEnvDir, "cache", "antigravity-models.json");
						const raceLockPath = `${raceCacheFile}.lock`;
						writeCachedCatalog(
							{
								version: 1,
								updatedAt: Date.now(),
								authFingerprint: "fp-race-p11",
								models: [neon, hydrogen],
								modelEfforts: { "gemini-4-neon": ["high"], "gemini-4-hydrogen": ["high"] },
								observedWindows: { "gemini-4-hydrogen": 180_000 },
							},
							raceEnv,
						);
						const discoveryUrl = new URL("../src/catalog/model-discovery.ts", import.meta.url).href;
						const workerBScript = `
							import { recordObservedContextWindow, persistObservedModelLimitToCatalog } from ${JSON.stringify(discoveryUrl)};
							recordObservedContextWindow("gemini-4-hydrogen", 300_000, "fp-race-p11");
							const ok = persistObservedModelLimitToCatalog("gemini-4-hydrogen", process.env, { authFingerprint: "fp-race-p11" });
							process.stdout.write(JSON.stringify({ ok }));
						`;
						const workerARenamePauseScript = `
							import { createRequire, syncBuiltinESMExports } from "node:module";
							import { spawnSync } from "node:child_process";
							const require = createRequire(import.meta.url);
							const fsCjs = require("node:fs");
							const origRenameSync = fsCjs.renameSync;
							let injectedBeforeRename = false;
							let bResultDuringPause = null;
							const targetCache = ${JSON.stringify(raceCacheFile)};
							fsCjs.renameSync = function patchedRename(src, dst) {
								if (!injectedBeforeRename && dst === targetCache) {
									injectedBeforeRename = true;
									// 模拟最后一次校验通过后、实际 renameSync 前被调度器暂停期间，子进程 B 并发试图写入 300k
									const bRun = spawnSync(
										process.execPath,
										["--experimental-strip-types", "--input-type=module", "-e", ${JSON.stringify(workerBScript)}],
										{ env: process.env, encoding: "utf8" },
									);
									if (bRun.status !== 0) {
										throw new Error("workerB failed: " + bRun.stderr);
									}
									bResultDuringPause = JSON.parse(bRun.stdout.trim());
								}
								return origRenameSync.call(this, src, dst);
							};
							syncBuiltinESMExports();
							const mod = await import(${JSON.stringify(discoveryUrl)});
							mod.recordObservedContextWindow("gemini-4-neon", 240_000, "fp-race-p11");
							const okA = mod.persistObservedModelLimitToCatalog("gemini-4-neon", process.env, { authFingerprint: "fp-race-p11" });
							process.stdout.write(JSON.stringify({ okA, bResultDuringPause }));
						`;
						const raceRun = spawnSync(
							process.execPath,
							["--experimental-strip-types", "--input-type=module", "-e", workerARenamePauseScript],
							{ env: raceEnv, encoding: "utf8" },
						);
						assert.equal(raceRun.status, 0, `P1-1 双进程 rename 前暂停测试失败: ${raceRun.stderr}`);
						const parsedA = JSON.parse(raceRun.stdout.trim()) as {
							okA: boolean;
							bResultDuringPause: { ok: boolean } | null;
						};
						assert.equal(parsedA.okA, true, "P1-1: 持有内核排他锁的进程 A 应正常完成原子提交");
						assert.equal(
							parsedA.bResultDuringPause?.ok,
							false,
							"P1-1: A 在 renameSync 前暂停期间仍持有 OS 内核锁，并发子进程 B 必须阻塞退让返回 false，绝不会出现 B 声称写入 300k 后又被 A 覆盖",
						);
						// A 释放内核锁后，子进程 B 立即获取锁并增量合并 300k，保留 A 的 240k 与 B 的 300k
						const bAfterRelease = spawnSync(
							process.execPath,
							["--experimental-strip-types", "--input-type=module", "-e", workerBScript],
							{ env: raceEnv, encoding: "utf8" },
						);
						assert.equal(bAfterRelease.status, 0);
						assert.equal((JSON.parse(bAfterRelease.stdout.trim()) as { ok: boolean }).ok, true);
						const finalRaceDisk = JSON.parse(fs.readFileSync(raceCacheFile, "utf8")) as {
							observedWindows?: Record<string, number>;
						};
						assert.equal(finalRaceDisk.observedWindows?.["gemini-4-neon"], 240_000);
						assert.equal(
							finalRaceDisk.observedWindows?.["gemini-4-hydrogen"],
							300_000,
							"P1-1: 串行化提交后 A(240k) 与 B(300k) 均完整保留，零覆盖零丢失",
						);

						// P1-1 SIGKILL 崩溃自动释放回归：持有内核锁的进程在 rename 前被强杀，OS 内核瞬时释放锁，子进程 B 无需等待陈旧超时立即写入
						const crashHolderScript = `
							import { createRequire, syncBuiltinESMExports } from "node:module";
							const require = createRequire(import.meta.url);
							const fsCjs = require("node:fs");
							const origRename = fsCjs.renameSync;
							const targetCache = ${JSON.stringify(raceCacheFile)};
							fsCjs.renameSync = function patchedRenameCrash(src, dst) {
								if (dst === targetCache) {
									process.kill(process.pid, "SIGKILL");
								}
								return origRename.call(this, src, dst);
							};
							syncBuiltinESMExports();
							const mod = await import(${JSON.stringify(discoveryUrl)});
							mod.recordObservedContextWindow("gemini-4-neon", 111_000, "fp-race-p11");
							mod.persistObservedModelLimitToCatalog("gemini-4-neon", process.env, { authFingerprint: "fp-race-p11" });
						`;
						const crashRun = spawnSync(
							process.execPath,
							["--experimental-strip-types", "--input-type=module", "-e", crashHolderScript],
							{ env: raceEnv, encoding: "utf8" },
						);
						if (process.platform === "win32") {
							assert.notEqual(crashRun.status, 0, "Windows SIGKILL 终止进程应返回非零退出码");
						} else {
							assert.equal(crashRun.signal, "SIGKILL");
						}
						const bAfterCrashStart = Date.now();
						const bAfterCrash = spawnSync(
							process.execPath,
							["--experimental-strip-types", "--input-type=module", "-e", workerBScript],
							{ env: raceEnv, encoding: "utf8" },
						);
						assert.equal(bAfterCrash.status, 0);
						assert.equal(
							(JSON.parse(bAfterCrash.stdout.trim()) as { ok: boolean }).ok,
							true,
							"P1-1: 持锁进程 SIGKILL 崩溃后内核应立即释放锁，子进程 B 立即提交成功",
						);
						assert.ok(Date.now() - bAfterCrashStart < 2_500, "SIGKILL 后内核放锁无需等待 5 秒陈旧超时");

						// P1-1 旧版普通文件锁易主窗口回归：检测过期普通文件锁后、unlinkSync 前被替换为新版目录锁时，
						// unlinkSync 对目录原子失败，绝不移走或破坏新目录锁与活跃令牌
						fs.writeFileSync(raceLockPath, "legacy-stale-file-lock", "utf8");
						const pastLegacy = new Date(Date.now() - 10_000);
						fs.utimesSync(raceLockPath, pastLegacy, pastLegacy);
						const legacyTakeoverScript = `
							import { createRequire, syncBuiltinESMExports } from "node:module";
							const require = createRequire(import.meta.url);
							const fsCjs = require("node:fs");
							const origUnlink = fsCjs.unlinkSync;
							const targetLock = ${JSON.stringify(raceLockPath)};
							let swapped = false;
							fsCjs.unlinkSync = function patchedUnlink(p) {
								if (!swapped && p === targetLock) {
									swapped = true;
									origUnlink.call(this, targetLock);
									fsCjs.mkdirSync(targetLock);
									fsCjs.writeFileSync(targetLock + "/owner-new-holder", "C", "utf8");
								}
								return origUnlink.call(this, p);
							};
							syncBuiltinESMExports();
							const mod = await import(${JSON.stringify(discoveryUrl)});
							mod.recordObservedContextWindow("gemini-4-neon", 210_000, "fp-race-p11");
							const ok = mod.persistObservedModelLimitToCatalog("gemini-4-neon", process.env, { authFingerprint: "fp-race-p11" });
							process.stdout.write(JSON.stringify({ ok, isDir: fsCjs.lstatSync(targetLock).isDirectory(), entries: fsCjs.readdirSync(targetLock) }));
						`;
						const legacyRun = spawnSync(
							process.execPath,
							["--experimental-strip-types", "--input-type=module", "-e", legacyTakeoverScript],
							{ env: raceEnv, encoding: "utf8" },
						);
						assert.equal(legacyRun.status, 0, `P1-1 旧文件锁易主测试失败: ${legacyRun.stderr}`);
						const legacyOut = JSON.parse(legacyRun.stdout.trim()) as {
							ok: boolean;
							isDir: boolean;
							entries: string[];
						};
						assert.equal(legacyOut.ok, false, "P1-1: 旧文件锁易主为新目录锁后应退让返回 false");
						assert.equal(legacyOut.isDir, true, "P1-1: 易主后的新目录锁必须留在原位");
						assert.deepEqual(legacyOut.entries, ["owner-new-holder"], "P1-1: 新目录锁内活跃令牌必须完好无损");
						fs.rmSync(raceLockPath, { recursive: true, force: true });

						// P1-1 损坏 SQLite 锁库自愈回归：向 .tx.db 写入非法非数据库字节（触发 SQLITE_NOTADB），
						// 事务锁必须按 inode 原子隔离重建，不永久阻塞后续模型水位落盘且不残留 .corrupt.* 垃圾文件
						const txDbPath = path.join(path.dirname(raceCacheFile), `.${path.basename(raceCacheFile)}.tx.db`);
						fs.writeFileSync(txDbPath, Buffer.from("CORRUPT_NOT_A_SQLITE_DATABASE_HEADER_BYTES_1234567890"));
						clearObservedModelLimits();
						recordObservedContextWindow("gemini-4-neon", 260_000, "fp-race-p11");
						assert.equal(
							persistObservedModelLimitToCatalog("gemini-4-neon", raceEnv, {
								authFingerprint: "fp-race-p11",
							}),
							true,
							"P1-1: 损坏的 .tx.db 锁库被隔离自愈重建后必须正常完成写盘",
						);
						const healedDisk = JSON.parse(fs.readFileSync(raceCacheFile, "utf8")) as {
							observedWindows?: Record<string, number>;
						};
						assert.equal(healedDisk.observedWindows?.["gemini-4-neon"], 260_000);
						const corruptLeftovers = fs
							.readdirSync(path.dirname(raceCacheFile))
							.filter((f) => f.includes(".corrupt."));
						assert.equal(corruptLeftovers.length, 0, "P1-1: 隔离损坏锁库后不应残留 .corrupt.* 垃圾文件");
					} finally {
						fs.rmSync(raceEnvDir, { recursive: true, force: true });
					}
				} finally {
					fs.rmSync(lockEnvDir, { recursive: true, force: true });
				}

				// 4c. P1-4 历史无指纹旧缓存隔离 + P1-5 真实扩展入口离线刷新（refreshModels allowNetwork:false）切账号隔离
				const entryEnvDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-entry-isolation-"));
				const prevAgentDirEntry = process.env.PI_CODING_AGENT_DIR;
				const prevGeminiDirEntry = process.env.PI_AGY_GEMINI_DIR;
				try {
					const entryGemini = path.join(entryEnvDir, "gemini-entry");
					fs.mkdirSync(entryGemini, { recursive: true });
					const credFile = path.join(entryGemini, "oauth_creds.json");
					fs.writeFileSync(credFile, "account-A-secret", "utf8");
					const entryEnv: NodeJS.ProcessEnv = { PI_CODING_AGENT_DIR: entryEnvDir };

					// P1-4: 历史无 authFingerprint 的缓存含私有模型 A_ONLY 及 256k 学习水位，带指纹读取时必须严格拒绝返回 undefined
					clearObservedModelLimits();
					writeCachedCatalog(
						{
							version: 1,
							updatedAt: Date.now(),
							tier: { id: "tier-legacy-A", name: "Legacy Tier A" },
							models: [{ ...neon, id: "A_ONLY", name: "Account A Only" }],
							modelEfforts: { A_ONLY: ["high"] },
							observedCheckpointCeilings: {
								"gemini-4-hydrogen": { ceiling: 256_000, updatedAt: Date.now() },
							},
						},
						entryEnv,
					);
					assert.equal(
						readCachedCatalog(entryEnv, { authFingerprint: "acct-fp-B" }),
						undefined,
						"P1-4: 历史无 authFingerprint 旧缓存绝不得向新账号 B 透传私有模型或学习水位",
					);
					assert.equal(getObservedCheckpointCeiling("gemini-4-hydrogen", "acct-fp-B"), undefined);

					// P1-5: 真实扩展入口初始化加载账号 A 缓存（含 A_ONLY），随后外部换号改变指纹再调 provider.refreshModels({ allowNetwork: false })，
					// 必须立即清空旧账号模型与 tier，绝不能继续把 A_ONLY 发布给当前新账号
					process.env.PI_CODING_AGENT_DIR = entryEnvDir;
					process.env.PI_AGY_GEMINI_DIR = entryGemini;
					const fpA = computeAgyAuthStateFingerprint({ ...DEFAULT_BRIDGE_CONFIG, geminiDir: entryGemini });
					writeCachedCatalog(
						{
							version: 1,
							updatedAt: Date.now(),
							authFingerprint: fpA,
							tier: { id: "tier-A", name: "Tier A" },
							models: [{ ...neon, id: "A_ONLY", name: "Account A Only" }],
							modelEfforts: { A_ONLY: ["high"] },
						},
						entryEnv,
					);
					let registeredProvider: {
						models?: Array<{ id: string }>;
						refreshModels?: (ctx: { allowNetwork: boolean }) => Promise<Array<{ id: string }>>;
					} | undefined;
					const stubExtPi = {
						registerProvider(_id: string, cfg: unknown) {
							registeredProvider = cfg as typeof registeredProvider;
						},
						registerTool() {},
						registerToolRenderer() {},
						registerCommand() {},
						on() {},
					} as unknown as ExtensionAPI;
					antigravityBridgeExtension(stubExtPi);
					assert.ok(registeredProvider?.models?.some((m) => m.id === "A_ONLY"), "前置校验：初始化应加载同账号 A 缓存");

					// 外部切账号（改写 oauth_creds.json 长度与 mtime 改变认证指纹，且不触发 session_start）
					fs.writeFileSync(credFile, "account-B-different-credential-payload-longer", "utf8");
					const futureMtime = new Date(Date.now() + 2_000);
					fs.utimesSync(credFile, futureMtime, futureMtime);
					const offlineRefreshed = await registeredProvider!.refreshModels!({ allowNetwork: false });
					assert.equal(
						offlineRefreshed.some((m) => m.id === "A_ONLY"),
						false,
						"P1-5: 切账号后未触发 session_start 直接调用 provider.refreshModels({ allowNetwork: false }) 绝不得继续发布旧账号的 A_ONLY 模型",
					);
					assert.ok(offlineRefreshed.length > 0, "切账号后离线刷新应回退至纯净官方种子模型列表");
				} finally {
					if (prevAgentDirEntry === undefined) delete process.env.PI_CODING_AGENT_DIR;
					else process.env.PI_CODING_AGENT_DIR = prevAgentDirEntry;
					if (prevGeminiDirEntry === undefined) delete process.env.PI_AGY_GEMINI_DIR;
					else process.env.PI_AGY_GEMINI_DIR = prevGeminiDirEntry;
					fs.rmSync(entryEnvDir, { recursive: true, force: true });
				}
			} finally {
				fs.rmSync(probeEnvDir, { recursive: true, force: true });
			}

			// 5. P2-5: 拒绝明显超前于当前时间的未来时间戳，防止永久不过期
			clearObservedModelLimits();
			assert.equal(
				recordObservedCheckpointCeiling("gemini-4-neon", 128_000, Date.now() + 60 * 60 * 1000),
				false,
			);
			assert.equal(getObservedCheckpointCeiling("gemini-4-neon"), undefined);
		} finally {
			clearObservedModelLimits();
			fs.rmSync(tmpRoot, { recursive: true, force: true });
		}
	});

	it("P0-2 / P1-6 / P1-12 / P1-13 / P1-14 / P2-1 / P2-2 复审回归：离线刷新不击杀在线探测、并发损坏锁库自愈、代次与外部切号防护及浅拷贝二次降窗恢复", async () => {
		const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-review-catalog-"));
		const prevAgentDir = process.env.PI_CODING_AGENT_DIR;
		const prevGeminiDir = process.env.PI_AGY_GEMINI_DIR;
		const prevAgyBin = process.env.PI_AGY_BIN;
		try {
			const seeds = getSeedModels();
			const neon = seeds.find((m) => m.id === "gemini-4-neon")!;
			const hydrogen = seeds.find((m) => m.id === "gemini-4-hydrogen")!;

			// 1. P1-14: 已降窗缓存模型的浅拷贝（模拟 Pi provider-composer.js 浅拷贝）首次读取后晋升 WeakMap，
			//    即便随后二次降窗至 128k，第 8 天 TTL 过期后仍可完整恢复至 512k；同时未降窗目录模型浅拷贝保留 fromCatalog=true，
			//    而外部覆写 contextWindow=200k 的自定义模型绝不识别为 fromCatalog。
			const baseEnvDir = path.join(tmpRoot, "base-meta");
			const baseEnv: NodeJS.ProcessEnv = { PI_CODING_AGENT_DIR: baseEnvDir };
			clearObservedModelLimits();
			writeCachedCatalog(
				{
					version: 1,
					updatedAt: Date.now(),
					authFingerprint: "fp-shallow-p114",
					models: [neon, hydrogen],
					modelEfforts: { "gemini-4-neon": ["high"], "gemini-4-hydrogen": ["high"] },
					observedCheckpointCeilings: {
						"gemini-4-hydrogen": { ceiling: 256_000, updatedAt: Date.now() },
					},
				},
				baseEnv,
			);
			const cachedSnap = readCachedCatalog(baseEnv, { authFingerprint: "fp-shallow-p114" })!;
			const shrunkHydrogen = cachedSnap.models.find((m) => m.id === "gemini-4-hydrogen")!;
			const unshrunkNeon = cachedSnap.models.find((m) => m.id === "gemini-4-neon")!;
			assert.equal(shrunkHydrogen.contextWindow, 256_000);
			assert.equal(unshrunkNeon.contextWindow, 512_000);

			const shallowShrunk = { ...shrunkHydrogen };
			const shallowUnshrunk = { ...unshrunkNeon };
			const customOverride = { ...unshrunkNeon, contextWindow: 200_000 };
			assert.deepEqual(getRegisteredModelBaseMetadata(shallowShrunk), {
				baseWindow: 512_000,
				fromCatalog: true,
			});
			assert.deepEqual(getRegisteredModelBaseMetadata(shallowUnshrunk), {
				baseWindow: 512_000,
				fromCatalog: true,
			});
			assert.equal(
				getRegisteredModelBaseMetadata(customOverride),
				undefined,
				"P1-14: 外部覆写 contextWindow=200k 的自定义浅拷贝绝不得识别为目录模型",
			);
			// 二次降窗至 128k 后仍保留 512k 原始基准（已晋升 WeakMap）
			shallowShrunk.contextWindow = 128_000;
			assert.deepEqual(getRegisteredModelBaseMetadata(shallowShrunk), {
				baseWindow: 512_000,
				fromCatalog: true,
			});

			// 2. P1-13: 代次失配先 await 最新 inFlight（不回传旧账号 lastSnapshot）+ 飞行途中外部切号绝不覆写磁盘新账号缓存 + 锁竞争仍执行 isAuthResetProbe 内存清桶
			const probeDir = path.join(tmpRoot, "probe-race");
			const probeEnv: NodeJS.ProcessEnv = { PI_CODING_AGENT_DIR: probeDir };
			const probeCacheFile = path.join(probeDir, "cache", "antigravity-models.json");
			const gemA = path.join(probeDir, "gem-a");
			const gemB = path.join(probeDir, "gem-b");
			fs.mkdirSync(gemA, { recursive: true });
			fs.mkdirSync(gemB, { recursive: true });
			fs.writeFileSync(path.join(gemA, "oauth_creds.json"), "cred-a", "utf8");
			fs.writeFileSync(path.join(gemB, "oauth_creds.json"), "cred-b-longer", "utf8");
			const cfgA = { ...DEFAULT_BRIDGE_CONFIG, geminiDir: gemA };
			const cfgB = { ...DEFAULT_BRIDGE_CONFIG, geminiDir: gemB };

			clearObservedModelLimits();
			clearLiveCatalogProbeCache(probeEnv);
			let releaseProbe2!: () => void;
			let releaseProbe3!: () => void;
			const gate2 = new Promise<void>((r) => {
				releaseProbe2 = r;
			});
			const gate3 = new Promise<void>((r) => {
				releaseProbe3 = r;
			});
			let probeCall = 0;
			const racePm = {
				async invalidateForAuthRefresh() {},
				markConnectionAuthStale() {},
				async acquire(c: { geminiDir: string }) {
					const callNo = ++probeCall;
					const isB = c.geminiDir === gemB;
					return {
						authFingerprint: isB ? "fp-race-B" : "fp-race-A",
						isAuthStale: false,
						async closeSessionSafe() {},
						async request(method: string) {
							if (method === "session/new") {
								if (callNo === 2) await gate2;
								if (callNo === 3) await gate3;
								return {
									sessionId: `sid-${callNo}`,
									_meta: {
										antigravity: {
											tier: { id: isB ? "tier-B" : "tier-A", name: isB ? "Tier B" : "Tier A" },
										},
									},
									models: {
										availableModels: [
											{
												modelId: isB ? "gemini-4-neon-high" : "gemini-4-carbon-high",
												name: isB ? "Gemini 4 Neon (High)" : "Gemini 4 Carbon (High)",
											},
										],
									},
									configOptions: [
										{
											id: "model",
											options: [
												{
													value: isB ? "gemini-4-neon" : "gemini-4-carbon",
													name: isB ? "Gemini 4 Neon" : "Gemini 4 Carbon",
												},
											],
										},
									],
								};
							}
							throw new Error(`unexpected ${method}`);
						},
					};
				},
			} as unknown as AcpProcessManager;

			// 先建立账号 A 的 lastSnapshot
			const snap1 = await probeLiveAntigravityCatalog(racePm, cfgA, probeDir, { env: probeEnv, force: true });
			assert.equal(snap1.tier?.id, "tier-A");
			// 启动慢探测 #2（A）与更新代次 #3（B，仍在 inFlight），然后让 #2 先于 #3 结束：#2 必须 await #3 返回 tier-B，绝不返回旧 lastSnapshot tier-A
			const p2 = probeLiveAntigravityCatalog(racePm, cfgA, probeDir, { env: probeEnv, force: true });
			await new Promise((r) => setTimeout(r, 15));
			const p3 = probeLiveAntigravityCatalog(racePm, cfgB, probeDir, {
				env: probeEnv,
				force: true,
				refreshAuth: true,
			});
			await new Promise((r) => setTimeout(r, 15));
			releaseProbe2();
			await new Promise((r) => setTimeout(r, 20));
			releaseProbe3();
			const [res2, res3] = await Promise.all([p2, p3]);
			assert.equal(res3.tier?.id, "tier-B");
			assert.equal(
				res2.tier?.id,
				"tier-B",
				"P1-13: 代次失配时先完成的旧探测必须 await 最新 inFlight 返回 tier-B，绝不得回传旧账号 lastSnapshot tier-A",
			);

			// 飞行途中外部切号且他进程已落盘 B 缓存 -> 在途旧探测 A 绝不覆写磁盘 B 缓存
			const midSwitchDir = path.join(tmpRoot, "mid-switch");
			const midEnv: NodeJS.ProcessEnv = { PI_CODING_AGENT_DIR: midSwitchDir };
			const midCacheFile = path.join(midSwitchDir, "cache", "antigravity-models.json");
			const midGem = path.join(midSwitchDir, "gem");
			fs.mkdirSync(midGem, { recursive: true });
			const midCredFile = path.join(midGem, "oauth_creds.json");
			fs.writeFileSync(midCredFile, "cred-a-initial", "utf8");
			const midCfg = { ...DEFAULT_BRIDGE_CONFIG, geminiDir: midGem };
			const midPm = {
				async invalidateForAuthRefresh() {},
				markConnectionAuthStale() {},
				async acquire() {
					return {
						authFingerprint: computeAgyAuthStateFingerprint(midCfg),
						isAuthStale: false,
						async closeSessionSafe() {},
						async request() {
							// 探测飞行中途外部换号，且另一进程已把新账号 B 写入磁盘缓存
							fs.writeFileSync(midCredFile, "cred-b-switched-mid-flight-longer", "utf8");
							const fut = new Date(Date.now() + 2_000);
							fs.utimesSync(midCredFile, fut, fut);
							const fpB = computeAgyAuthStateFingerprint(midCfg);
							writeCachedCatalog(
								{
									version: 1,
									updatedAt: Date.now(),
									authFingerprint: fpB,
									tier: { id: "tier-B-authoritative", name: "Tier B Auth" },
									models: [neon],
									modelEfforts: { "gemini-4-neon": ["high"] },
								},
								midEnv,
							);
							return {
								sessionId: "sid-stale-a",
								_meta: { antigravity: { tier: { id: "tier-A-stale", name: "Tier A Stale" } } },
								models: { availableModels: [{ modelId: "gemini-4-carbon-high", name: "Carbon" }] },
								configOptions: [{ id: "model", options: [{ value: "gemini-4-carbon", name: "Carbon" }] }],
							};
						},
					};
				},
			} as unknown as AcpProcessManager;
			await probeLiveAntigravityCatalog(midPm, midCfg, midSwitchDir, { env: midEnv, force: true });
			const diskAfterMidSwitch = JSON.parse(fs.readFileSync(midCacheFile, "utf8")) as {
				tier?: { id?: string };
			};
			assert.equal(
				diskAfterMidSwitch.tier?.id,
				"tier-B-authoritative",
				"P1-13: 探测飞行中途外部账号切换后，过时在途探测绝不得覆写磁盘上已落盘的新账号权威缓存",
			);

			// 锁竞争失败时 isAuthResetProbe 仍必须执行内存清桶（不遗留旧账号水位）
			const lockResetDir = path.join(tmpRoot, "lock-reset");
			const lockResetEnv: NodeJS.ProcessEnv = { PI_CODING_AGENT_DIR: lockResetDir };
			const lockResetCache = path.join(lockResetDir, "cache", "antigravity-models.json");
			fs.mkdirSync(path.dirname(lockResetCache), { recursive: true });
			fs.writeFileSync(`${lockResetCache}.lock`, "active-foreign-lock", "utf8");
			const lockResetGem = path.join(lockResetDir, "gem");
			fs.mkdirSync(lockResetGem, { recursive: true });
			const lockResetCfg = { ...DEFAULT_BRIDGE_CONFIG, geminiDir: lockResetGem };
			const lockResetFp = computeAgyAuthStateFingerprint(lockResetCfg);
			learnObservedCheckpointCeiling("gemini-4-neon", 128_000, 512_000, true, lockResetFp);
			assert.equal(getObservedCheckpointCeiling("gemini-4-neon", lockResetFp), 128_000);
			const lockResetPm = {
				async invalidateForAuthRefresh() {},
				markConnectionAuthStale() {},
				async acquire() {
					return {
						authFingerprint: lockResetFp,
						isAuthStale: false,
						async closeSessionSafe() {},
						async request() {
							return {
								sessionId: "sid-lock-reset",
								models: { availableModels: [{ modelId: "gemini-4-neon-high", name: "Neon" }] },
								configOptions: [{ id: "model", options: [{ value: "gemini-4-neon", name: "Neon" }] }],
							};
						},
					};
				},
			} as unknown as AcpProcessManager;
			const resetSnap = await probeLiveAntigravityCatalog(lockResetPm, lockResetCfg, lockResetDir, {
				env: lockResetEnv,
				force: true,
				refreshAuth: true,
			});
			assert.equal(
				getObservedCheckpointCeiling("gemini-4-neon", lockResetFp),
				undefined,
				"P1-13: 即使磁盘锁竞争失败，isAuthResetProbe 也必须清理内存旧水位桶",
			);
			assert.equal(resetSnap.models.find((m) => m.id === "gemini-4-neon")?.contextWindow, 512_000);

			// 3. P1-12: 双进程并发自愈损坏 .tx.db，验证绝不互相误删新建健康锁库或活跃 -journal，且两份写盘均被保留
			const healDir = path.join(tmpRoot, "concurrent-heal");
			const healEnv: NodeJS.ProcessEnv = { ...process.env, PI_CODING_AGENT_DIR: healDir };
			const healCacheFile = path.join(healDir, "cache", "antigravity-models.json");
			writeCachedCatalog(
				{
					version: 1,
					updatedAt: Date.now(),
					authFingerprint: "fp-heal-conc",
					models: [neon, hydrogen],
					modelEfforts: { "gemini-4-neon": ["high"], "gemini-4-hydrogen": ["high"] },
				},
				healEnv,
			);
			const healTxDb = path.join(path.dirname(healCacheFile), `.${path.basename(healCacheFile)}.tx.db`);
			fs.writeFileSync(healTxDb, Buffer.from("CORRUPT_HEADER_CONCURRENT_HEAL_TEST"));
			const discoveryUrl = new URL("../src/catalog/model-discovery.ts", import.meta.url).href;
			const runHealWorker = (modelId: string, win: number) =>
				new Promise<{ status: number | null; out: string; err: string }>((resolve) => {
					const script = `
						import { recordObservedContextWindow, persistObservedModelLimitToCatalog } from ${JSON.stringify(discoveryUrl)};
						recordObservedContextWindow(${JSON.stringify(modelId)}, ${win}, "fp-heal-conc");
						let ok = false;
						for (let i = 0; i < 5 && !ok; i++) {
							ok = persistObservedModelLimitToCatalog(${JSON.stringify(modelId)}, process.env, { authFingerprint: "fp-heal-conc" });
						}
						process.stdout.write(JSON.stringify({ ok }));
					`;
					const run = spawnSync(
						process.execPath,
						["--experimental-strip-types", "--input-type=module", "-e", script],
						{ env: healEnv, encoding: "utf8" },
					);
					resolve({ status: run.status, out: run.stdout, err: run.stderr });
				});
			const [hw1, hw2] = await Promise.all([
				runHealWorker("gemini-4-neon", 220_000),
				runHealWorker("gemini-4-hydrogen", 240_000),
			]);
			assert.equal(hw1.status, 0, hw1.err);
			assert.equal(hw2.status, 0, hw2.err);
			assert.equal((JSON.parse(hw1.out.trim()) as { ok: boolean }).ok, true);
			assert.equal((JSON.parse(hw2.out.trim()) as { ok: boolean }).ok, true);
			const healDisk = JSON.parse(fs.readFileSync(healCacheFile, "utf8")) as {
				observedWindows?: Record<string, number>;
			};
			assert.equal(healDisk.observedWindows?.["gemini-4-neon"], 220_000);
			assert.equal(healDisk.observedWindows?.["gemini-4-hydrogen"], 240_000);
			assert.equal(
				fs.readdirSync(path.dirname(healCacheFile)).filter((f) => f.includes(".corrupt.") || f.endsWith(".heal.lock")).length,
				0,
				"P1-12: 并发自愈结束后不得残留 .corrupt.* 或 .heal.lock 文件",
			);

			// 4. P0-2 & P1-6 & P2-1 & P2-2: 真实模拟 Pi ModelRuntime.registerProvider 异步触发 refreshModels({ allowNetwork: false })，
			//    验证切账号 session_start 并发在线探测绝不被离线刷新丢弃；/agy refresh 切账号失败时立即从注册表清掉 A_ONLY；
			//    以及 turn_end 在外部 Provider 流式期间切回 antigravity 时绝不误记同步前缀！
			const extDir = path.join(tmpRoot, "ext-p02");
			const extGem = path.join(extDir, "gemini");
			fs.mkdirSync(extGem, { recursive: true });
			const extCred = path.join(extGem, "oauth_creds.json");
			fs.writeFileSync(extCred, "ext-acct-A", "utf8");
			const mockAgyScript = path.join(extDir, "mock-agy-catalog.mjs");
			const mockFailFlagFile = path.join(extDir, "fail-probe.flag");
			fs.writeFileSync(
				mockAgyScript,
				`#!/usr/bin/env node
import * as fs from "node:fs";
import * as readline from "node:readline";
const failFlagFile = ${JSON.stringify(mockFailFlagFile)};
const rl = readline.createInterface({ input: process.stdin });
rl.on("line", async (line) => {
  if (!line.trim()) return;
  const msg = JSON.parse(line);
  if (msg.method === "initialize") {
    process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id: msg.id, result: { protocolVersion: 1, agentCapabilities: { sessionCapabilities: { close: {} } } } }) + "\\n");
  } else if (msg.method === "session/new") {
    if (fs.existsSync(failFlagFile)) {
      process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id: msg.id, error: { code: -32000, message: "simulated probe failure" } }) + "\\n");
      return;
    }
    await new Promise((r) => setTimeout(r, 40));
    process.stdout.write(JSON.stringify({
      jsonrpc: "2.0",
      id: msg.id,
      result: {
        sessionId: "live-probe-b-sid",
        _meta: { antigravity: { tier: { id: "ultra-b", name: "Ultra B" } } },
        models: { availableModels: [{ modelId: "B_ONLINE_ONLY-high", name: "B Online Only (High)" }] },
        configOptions: [{ id: "model", options: [{ value: "B_ONLINE_ONLY", name: "B Online Only" }] }]
      }
    }) + "\\n");
  } else if (msg.method === "session/close") {
    process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id: msg.id, result: {} }) + "\\n");
  }
});
`,
				{ mode: 0o755 },
			);
			const mockBin =
				process.platform === "win32"
					? (() => {
							const cmd = path.join(extDir, "mock-agy-catalog.cmd");
							fs.writeFileSync(cmd, `@node "${mockAgyScript}" %*\r\n`);
							return cmd;
						})()
					: mockAgyScript;
			process.env.PI_CODING_AGENT_DIR = extDir;
			process.env.PI_AGY_GEMINI_DIR = extGem;
			process.env.PI_AGY_BIN = mockBin;
			clearLiveCatalogProbeCache();
			clearObservedModelLimits();

			const fpExtA = computeAgyAuthStateFingerprint({ ...DEFAULT_BRIDGE_CONFIG, geminiDir: extGem });
			writeCachedCatalog(
				{
					version: 1,
					updatedAt: Date.now(),
					authFingerprint: fpExtA,
					tier: { id: "tier-A", name: "Tier A" },
					models: [{ ...neon, id: "A_ONLY", name: "Account A Only" }],
					modelEfforts: { A_ONLY: ["high"] },
				},
				{ PI_CODING_AGENT_DIR: extDir },
			);

			let latestRegistered: {
				models?: Array<{ id: string }>;
				refreshModels?: (ctx: { allowNetwork: boolean }) => Promise<Array<{ id: string }>>;
			} | undefined;
			const hooks = new Map<string, Array<(...args: unknown[]) => unknown>>();
			const commands = new Map<string, { handler: (args: string, ctx: unknown) => Promise<void> }>();
			let appendedAnchorCount = 0;
			const stubPi = {
				registerProvider(_id: string, cfg: unknown) {
					latestRegistered = cfg as typeof latestRegistered;
					// 真实模拟 Pi ModelRuntime.registerProvider 异步调度 refreshModels({ allowNetwork: false })
					const captured = latestRegistered;
					setTimeout(() => {
						void captured?.refreshModels?.({ allowNetwork: false });
					}, 5);
				},
				registerTool() {},
				registerToolRenderer() {},
				registerCommand(name: string, def: { handler: (args: string, ctx: unknown) => Promise<void> }) {
					commands.set(name, def);
				},
				on(ev: string, fn: (...args: unknown[]) => unknown) {
					const list = hooks.get(ev) ?? [];
					list.push(fn);
					hooks.set(ev, list);
				},
				appendEntry() {
					appendedAnchorCount++;
				},
				getActiveTools: () => ["read", "bash"],
				setActiveTools() {},
				getAllTools: () => [],
			} as unknown as ExtensionAPI;
			antigravityBridgeExtension(stubPi);
			const fakeCtx = {
				cwd: extDir,
				hasUI: false,
				isProjectTrusted: () => true,
				model: { provider: "antigravity", id: "gemini-4-neon" },
				sessionManager: { getSessionId: () => "pi-ext-sess" },
				ui: { setStatus() {}, notify() {} },
			};
			try {
				assert.ok(latestRegistered?.models?.some((m) => m.id === "A_ONLY"));

				// 外部切至账号 B 并触发 session_start：registerProvider 排队异步离线刷新，同时启动后台在线探测（40ms）；
				// 离线刷新在第 5ms 执行，绝不得污染 onlineProbeEpoch 导致第 40ms 返回的 B_ONLINE_ONLY 被丢弃！
				fs.writeFileSync(extCred, "ext-acct-B-switched-longer", "utf8");
				const futB = new Date(Date.now() + 2_000);
				fs.utimesSync(extCred, futB, futB);
				for (const fn of hooks.get("session_start") ?? []) {
					fn({}, fakeCtx);
				}
				// 等待后台在线探测与异步离线刷新均完成（采用轮询等待避免慢速 CI / macOS 启动抖动）
				const onlineDeadline = Date.now() + 3_000;
				while (
					!latestRegistered?.models?.some((m) => m.id === "B_ONLINE_ONLY") &&
					Date.now() < onlineDeadline
				) {
					await new Promise((r) => setTimeout(r, 25));
				}
				assert.ok(
					latestRegistered?.models?.some((m) => m.id === "B_ONLINE_ONLY"),
					`P0-2: 切账号 session_start 的后台在线探测绝不得被异步 refreshModels({ allowNetwork: false }) 静默丢弃，实际模型=${JSON.stringify(latestRegistered?.models?.map((m) => m.id))}`,
				);

				// P1-6: 外部 Provider（anthropic）流式期间 ctx.model 被切回 antigravity -> turn_end 绝不得调用 persistTurnAnchor 写入伪造锚点
				appendedAnchorCount = 0;
				for (const fn of hooks.get("turn_end") ?? []) {
					await fn(
						{
							outcome: "completed",
							message: {
								role: "assistant",
								provider: "anthropic",
								model: "claude-sonnet",
								stopReason: "stop",
								content: [{ type: "text", text: "from anthropic" }],
							},
							context: { llmMessages: [] },
						},
						fakeCtx,
					);
				}
				assert.equal(appendedAnchorCount, 0, "P1-6: 非 antigravity 产出的 turn_end 绝不得落盘 AGY 锚点");

				// P2-1: 切至账号 C 后 /agy refresh 遇探测失败 -> 必须立即刷新注册表丢弃账号 B 的 B_ONLINE_ONLY
				fs.writeFileSync(extCred, "ext-acct-C-switched-even-longer", "utf8");
				const futC = new Date(Date.now() + 4_000);
				fs.utimesSync(extCred, futC, futC);
				fs.writeFileSync(mockFailFlagFile, "1", "utf8");
				const agyCmd = commands.get("agy");
				assert.ok(agyCmd);
				await agyCmd.handler("refresh", fakeCtx).catch(() => {});
				assert.equal(
					latestRegistered?.models?.some((m) => m.id === "B_ONLINE_ONLY"),
					false,
					"P2-1: /agy refresh 切账号后即便探测失败，也必须立即从注册表清除旧账号的 B_ONLINE_ONLY",
				);

				// P2-2: clearLiveCatalogProbeCache 清空 15 秒内存探测短缓存
				clearLiveCatalogProbeCache();
			} finally {
				for (const fn of hooks.get("session_shutdown") ?? []) {
					await fn({}, fakeCtx);
				}
			}
		} finally {
			if (prevAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
			else process.env.PI_CODING_AGENT_DIR = prevAgentDir;
			if (prevGeminiDir === undefined) delete process.env.PI_AGY_GEMINI_DIR;
			else process.env.PI_AGY_GEMINI_DIR = prevGeminiDir;
			if (prevAgyBin === undefined) delete process.env.PI_AGY_BIN;
			else process.env.PI_AGY_BIN = prevAgyBin;
			clearLiveCatalogProbeCache();
			clearObservedModelLimits();
			fs.rmSync(tmpRoot, { recursive: true, force: true });
		}
	});
});
