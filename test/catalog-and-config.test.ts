import * as assert from "node:assert/strict";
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
	getSeedModels,
	learnObservedCheckpointCeiling,
	probeLiveAntigravityCatalog,
	readCachedCatalog,
	resolveAgyContextWindow,
	resolveBuiltinModelCost,
	resolveSessionModelSelection,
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
});
