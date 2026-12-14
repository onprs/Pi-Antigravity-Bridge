import * as assert from "node:assert/strict";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { DatabaseSync } from "node:sqlite";
import { describe, it } from "node:test";
import {
	normalizeContext,
	type AssistantMessage,
	type AssistantMessageEvent,
	type ToolCall,
	type ToolResultMessage,
	type UserMessage,
} from "@earendil-works/pi-ai";
import type { SessionEntry } from "@earendil-works/pi-coding-agent";
import { DEFAULT_BRIDGE_CONFIG, type BridgeConfig } from "../src/config.ts";
import {
	AGY_SESSION_ANCHOR_CUSTOM_TYPE,
	appendPreloadedTurnsToSqliteConversation,
	captureSqliteCheckpoint,
	cloneTemplateSqliteConversationWithPreload,
	createPreloadedSqliteConversation,
	findBranchAnchorForHistory,
	findLatestBackendCheckpointForHistory,
	forkSqliteConversationAtCheckpoint,
	hasValidAgentMetadataBlob,
	parseCheckpointStepSummary,
	parseGenMetadataUpstreamRequest,
	parseStepMetadataGenerationUsage,
	parseStepPayloadPlannedToolCount,
	readCurrentMaxSqliteCheckpointStepIdx,
	readCurrentMaxSqliteGenIdx,
	readCurrentMaxSqliteStepIdx,
	readLatestSqliteCheckpointStep,
	readSqliteCheckpointSummaryAtStep,
	readSqliteUpstreamRequestsSince,
	readSqliteGenerationUsagesSince,
	waitForSqliteToolStepsSettled,
} from "../src/session/checkpoint-sync.ts";
import {
	buildFreshReplayPlan,
	buildFreshReplayPromptBlocks,
	buildPromptBlocksPreloadPlan,
	computeTranscriptDigest,
	estimateStepTokens,
	exceedsSafeSingleStepBudget,
	extractAuxiliaryTaskInstructions,
	inspectTrafficOptProjectionState,
	isAuxiliarySingleTurnRequest,
	measurePromptBlocksSize,
	SAFE_SINGLE_STEP_MAX_BYTES,
	SAFE_SINGLE_STEP_MAX_TOKENS,
	splitTextToSafeChunks,
} from "../src/session/reconcile.ts";
import {
	convertAcpUsageToPiUsage,
	QuotaSoftErrorFilter,
	StepStreamWriter,
} from "../src/stream/event-mapper.ts";

describe("流式行尾缓冲、429 软错误拦截与 Usage 转换", () => {
	it("零延迟放行正常文本并精确拦截跨块分片的 429 RESOURCE_EXHAUSTED 行", () => {
		const filter = new QuotaSoftErrorFilter();

		const r1 = filter.push("Hello world!\nNormal line ");
		assert.equal(r1.safeText, "Hello world!\nNormal line ");
		assert.equal(r1.quotaError, undefined);

		const r2 = filter.push("\n⚠ API error (attempt 1");
		assert.equal(r2.safeText, "\n");
		assert.equal(r2.quotaError, undefined);

		const r3 = filter.push("): RESOURCE_EXHAUSTED (code 429) try again\nIgnored tail");
		assert.equal(r3.safeText, "");
		assert.ok(r3.quotaError?.includes("RESOURCE_EXHAUSTED"));

		// 验证 agy 1.5.13 直接无 attempt 前缀的真实 429 行格式
		const directFilter = new QuotaSoftErrorFilter();
		const d1 = directFilter.push("\n⚠ RESOURCE_EXHAUSTED (code 429): Resource has been exhausted (e.g. check quota).\n");
		assert.equal(d1.safeText, "\n");
		assert.ok(d1.quotaError?.includes("RESOURCE_EXHAUSTED (code 429)"));

		// 验证模型正文中正常引用或代码块讨论 429 报错样本时不会误判拦截
		const quoteFilter = new QuotaSoftErrorFilter();
		const q1 = quoteFilter.push("常见报错如下：\n```\n⚠ RESOURCE_EXHAUSTED (code 429): sample\n```\nRESOURCE_EXHAUSTED (code 429): discussed inline\n");
		assert.equal(q1.quotaError, undefined);
		assert.ok(q1.safeText.includes("discussed inline"));

		// 验证跨 chunk 切分的行内 ⚠ 示例及跨 chunk 切分的 ``` 代码块围栏均不会误判
		const splitFilter = new QuotaSoftErrorFilter();
		const s1 = splitFilter.push("Inline example: ");
		const s2 = splitFilter.push("⚠ RESOURCE_EXHAUSTED (code 429): not at line start\n``");
		const s3 = splitFilter.push("`text\n⚠ RESOURCE_EXHAUSTED (code 429): inside split fence\n``");
		const s4 = splitFilter.push("`\nStill alive!\n");
		assert.equal(s1.quotaError, undefined);
		assert.equal(s2.quotaError, undefined);
		assert.equal(s3.quotaError, undefined);
		assert.equal(s4.quotaError, undefined);
		assert.ok((s1.safeText + s2.safeText + s3.safeText + s4.safeText).includes("Still alive!"));
	});

	it("StepStreamWriter 支持两阶段工具调用流式采样、代码块平衡与分步 Usage 写入", async () => {
		const mockModel = {
			id: "gemini-4-neon",
			name: "Gemini 4 Neon",
			api: "antigravity-acp",
			provider: "antigravity",
			baseUrl: "acp://antigravity-cli",
			reasoning: true,
			input: ["text", "image"] as ("text" | "image")[],
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
			contextWindow: 512000,
			maxTokens: 65536,
		};

		const writer = new StepStreamWriter(mockModel, {
			responseId: "sess-abc",
			providerThinkingLevel: "high",
		});

		writer.appendThinkingDelta("Let me check ");
		writer.appendThinkingDelta("the file.");
		writer.appendTextDelta("Reading now.");
		await writer.appendToolCallStreaming(
			{ id: "call_1", name: "read", arguments: { path: "a.ts" } },
			3,
		);
		writer.finishWithToolUse();

		const events: AssistantMessageEvent[] = [];
		for await (const ev of writer.stream) {
			if ("partial" in ev) {
				for (const block of ev.partial.content) {
					if (block.type === "toolCall") {
						assert.equal(block.id, "call_1");
						assert.deepEqual(block.arguments, { path: "a.ts" });
					}
				}
			}
			events.push(ev);
		}

		assert.deepEqual(
			events.map((e) => e.type),
			[
				"start",
				"thinking_start",
				"thinking_delta",
				"thinking_delta",
				"thinking_end",
				"text_start",
				"text_delta",
				"text_end",
				"toolcall_start",
				"toolcall_delta",
				"toolcall_delta",
				"toolcall_end",
				"done",
			],
		);
		const toolDeltas = events
			.filter((e): e is Extract<AssistantMessageEvent, { type: "toolcall_delta" }> => e.type === "toolcall_delta")
			.map((e) => e.delta)
			.join("");
		assert.equal(toolDeltas, JSON.stringify({ path: "a.ts" }));
		assert.ok(writer.estimatedOutputTokens > 0);
		assert.equal(writer.message.stopReason, "toolUse");
		assert.equal(writer.message.usage.totalTokens, 0);

		const finalUsage = convertAcpUsageToPiUsage({
			inputTokens: 1200,
			outputTokens: 350,
			cachedReadTokens: 800,
			thoughtTokens: 150,
		});
		assert.equal(finalUsage.input, 1200);
		assert.equal(finalUsage.output, 350);
		assert.equal(finalUsage.cacheRead, 800);
		assert.equal(finalUsage.reasoning, 150);
		assert.equal(finalUsage.totalTokens, 2350);

		// 验证带真实定价的模型在 finishWithToolUse 与 finishTurn 时自动计算 usage.cost
		const pricedModel = {
			...mockModel,
			cost: { input: 3, output: 15, cacheRead: 0.15, cacheWrite: 0 },
		};
		const pricedWriter = new StepStreamWriter(pricedModel);
		pricedWriter.appendTextDelta("Costed reply");
		pricedWriter.finishTurn("end_turn", {
			inputTokens: 1_000_000,
			outputTokens: 100_000,
			cachedReadTokens: 2_000_000,
		});
		assert.ok(Math.abs(pricedWriter.message.usage.cost.input - 3) < 1e-6);
		assert.ok(Math.abs(pricedWriter.message.usage.cost.output - 1.5) < 1e-6);
		assert.ok(Math.abs(pricedWriter.message.usage.cost.cacheRead - 0.3) < 1e-6);
		assert.ok(Math.abs(pricedWriter.message.usage.cost.total - 4.8) < 1e-6);
	});
});

describe("会话摘要、历史重放与 SQLite 只读快照分叉", () => {
	it("识别辅助摘要请求并在 FreshReplay 中保留历史多模态图片块", () => {
		const auxCtx = normalizeContext({
			systemPrompt: "You are a context summarization assistant. Do not continue the conversation.",
			messages: [
				{
					role: "user",
					content: "Please summarize the conversation above for compaction.",
					timestamp: 1,
				},
			],
			tools: [],
		});
		assert.equal(isAuxiliarySingleTurnRequest(auxCtx, undefined, false), true);
		assert.ok(extractAuxiliaryTaskInstructions(auxCtx)?.includes("summarization assistant"));

		// 用户以 --no-tools 首轮正常提问“总结 README”绝不能误判为一次性辅助请求
		const normalNoToolsCtx = normalizeContext({
			messages: [
				{
					role: "user",
					content: "Please summarize this README file and list its features.",
					timestamp: 1,
				},
			],
			tools: [],
		});
		assert.equal(isAuxiliarySingleTurnRequest(normalNoToolsCtx, undefined, false), false);

		const u1: UserMessage = {
			role: "user",
			content: [
				{ type: "text", text: "Look at this screenshot" },
				{ type: "image", data: "aW1n", mimeType: "image/png" },
			],
			timestamp: 100,
		};
		const a1: AssistantMessage = {
			role: "assistant",
			content: [{ type: "text", text: "I see a login button." }],
			api: "openai-responses",
			provider: "openai",
			model: "gpt-5",
			usage: convertAcpUsageToPiUsage(),
			stopReason: "stop",
			timestamp: 200,
		};
		const u2: UserMessage = {
			role: "user",
			content: "Now change its color.",
			timestamp: 300,
		};

		// 时间戳改变、context 阶段归档工具输出或重压缩历史图片均不影响会话结构摘要一致性
		const trRaw = {
			role: "toolResult" as const,
			toolCallId: "call_big_1",
			toolName: "read",
			content: [{ type: "text" as const, text: "x".repeat(50_000) }],
			isError: false,
			timestamp: 250,
		};
		const trArchived = {
			...trRaw,
			content: [{ type: "text" as const, text: "[已归档 ctx://tool/call_big_1]" }],
		};
		const u1Recompressed: UserMessage = {
			...u1,
			content: [
				{ type: "text", text: "Look at this screenshot" },
				{ type: "image", data: "cmVjb21wcmVzc2Vk", mimeType: "image/png" },
			],
		};
		const d1 = computeTranscriptDigest([u1, a1, trRaw]);
		const d2 = computeTranscriptDigest([
			{ ...u1Recompressed, timestamp: 9999 },
			{ ...a1, timestamp: 8888 },
			trArchived,
		]);
		assert.equal(d1, d2);
		assert.notEqual(
			d1,
			computeTranscriptDigest([u1, a1, { ...trRaw, isError: true }]),
		);

		const replayBlocks = buildFreshReplayPromptBlocks([u1, a1, u2]);
		assert.ok(replayBlocks.some((b) => b.type === "image" && b.data === "aW1n"));
		assert.ok(
			replayBlocks.some((b) => b.type === "text" && b.text.includes("<conversation-checkpoint>")),
		);

		// 验证 FreshReplay 字节预算保护：裁剪早期超长历史，但 100% 完整保留最近消息与末尾最新用户提问
		const hugeHistory: (UserMessage | AssistantMessage)[] = [];
		for (let i = 0; i < 30; i++) {
			hugeHistory.push({
				role: "user",
				content: `Turn ${i}: ${"H".repeat(2_000)}`,
				timestamp: i * 2 + 1,
			});
			hugeHistory.push({
				...a1,
				content: [{ type: "text", text: `Reply ${i}: ${"R".repeat(2_000)}` }],
				timestamp: i * 2 + 2,
			});
		}
		const finalPrompt: UserMessage = {
			role: "user",
			content: "CRITICAL_FINAL_USER_QUESTION_MUST_NEVER_BE_TRUNCATED",
			timestamp: 99999,
		};
		const budgetedBlocks = buildFreshReplayPromptBlocks([...hugeHistory, finalPrompt], 18_000);
		const joinedBudgetText = budgetedBlocks
			.filter((b): b is { type: "text"; text: string } => b.type === "text")
			.map((b) => b.text)
			.join("\n");
		assert.ok(joinedBudgetText.includes("earlier historical messages were omitted"));
		assert.ok(!joinedBudgetText.includes("Turn 0:"));
		assert.ok(joinedBudgetText.includes("Reply 29:"));
		const tailBlock = budgetedBlocks[budgetedBlocks.length - 1];
		assert.equal(tailBlock.type, "text");
		if (tailBlock.type === "text") {
			assert.equal(tailBlock.text, "CRITICAL_FINAL_USER_QUESTION_MUST_NEVER_BE_TRUNCATED");
		}
	});

	it("利用 node:sqlite VACUUM INTO 安全分叉截断会话数据库且原库保持只读不变", async () => {
		const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-sqlite-"));
		try {
			const convDir = path.join(tmpRoot, ".gemini", "antigravity-cli", "conversations");
			fs.mkdirSync(convDir, { recursive: true });

			const cfg: BridgeConfig = {
				...DEFAULT_BRIDGE_CONFIG,
				geminiDir: path.join(tmpRoot, ".gemini"),
				appDataDirName: "antigravity-cli",
				enableSqliteFork: true,
			};

			const origSessionId = "11111111-2222-3333-4444-555555555555";
			const origDbPath = path.join(convDir, `${origSessionId}.db`);

			// 构建模拟真实 AGY 表结构的会话库（先写入第 1 轮共 2 个 step）
			const initDb = new DatabaseSync(origDbPath);
			initDb.exec(`
				CREATE TABLE trajectory_meta (trajectory_id text, cascade_id text, trajectory_type integer, source integer, PRIMARY KEY (trajectory_id));
				CREATE TABLE steps (idx integer, step_type integer NOT NULL DEFAULT 0, status integer NOT NULL DEFAULT 0, step_payload blob, metadata blob, PRIMARY KEY (idx));
				CREATE TABLE gen_metadata (idx integer, data blob, size integer NOT NULL DEFAULT 0, PRIMARY KEY (idx));
				CREATE TABLE executor_metadata (idx integer, data blob, PRIMARY KEY (idx));
				CREATE TABLE parent_references (idx integer, data blob, PRIMARY KEY (idx));
				CREATE TABLE battle_mode_infos (idx integer, data blob, PRIMARY KEY (idx));
			`);
			initDb
				.prepare("INSERT INTO trajectory_meta VALUES (?, ?, 1, 1)")
				.run(origSessionId, origSessionId);
			initDb
				.prepare("INSERT INTO steps (idx, step_type, status, step_payload) VALUES (0, 1, 2, X'0102'), (1, 2, 2, X'030405')")
				.run();
			initDb.prepare("INSERT INTO gen_metadata VALUES (0, X'AA', 2)").run();
			initDb.prepare("INSERT INTO executor_metadata VALUES (0, X'BB')").run();
			initDb.prepare("INSERT INTO parent_references VALUES (0, X'CC'), (1, X'DD')").run();
			initDb.close();

			// 在第 1 轮结束点采集检查点
			const cpTurn1 = await captureSqliteCheckpoint(cfg, origSessionId);
			assert.ok(cpTurn1);
			assert.equal(cpTurn1.steps, 2);

			// 模拟会话继续推进到了第 2 轮（新增 idx=2, 3，并在 idx=3 写入真实编码的 step_type=15 metadata）
			const encodeVarint = (n: number): number[] => {
				const out: number[] = [];
				let v = n;
				while (v >= 0x80) {
					out.push((v & 0x7f) | 0x80);
					v = Math.floor(v / 128);
				}
				out.push(v);
				return out;
			};
			const innerUsageBytes = Buffer.from([
				(2 << 3) | 0, ...encodeVarint(3353), // field 2: inputTokens = 3353
				(3 << 3) | 0, ...encodeVarint(445),  // field 3: outputTokens = 445
				(5 << 3) | 0, ...encodeVarint(10441), // field 5: cacheReadTokens = 10441
				(9 << 3) | 0, ...encodeVarint(255),  // field 9: thoughtTokens = 255
				(10 << 3) | 0, ...encodeVarint(190), // field 10: responseTokens = 190
			]);
			const stepMetaBlob = Buffer.from([
				(9 << 3) | 2, ...encodeVarint(innerUsageBytes.length), ...innerUsageBytes,
			]);
			const directParsed = parseStepMetadataGenerationUsage(stepMetaBlob, 3);
			assert.deepEqual(directParsed, {
				stepIdx: 3,
				inputTokens: 3353,
				outputTokens: 445,
				cacheWriteTokens: 0,
				cacheReadTokens: 10441,
				thoughtTokens: 255,
			});

			const appendDb = new DatabaseSync(origDbPath);
			// 构造包含 3 个 ToolCall (field 20 -> 3x field 7) 的 PlannerResponse payload
			const toolEntry = Buffer.from([(7 << 3) | 2, 2, 0x08, 0x01]);
			const plannerInner = Buffer.concat([toolEntry, toolEntry, toolEntry]);
			const stepPayload3Tools = Buffer.from([
				...encodeVarint((20 << 3) | 2),
				...encodeVarint(plannerInner.length),
				...plannerInner,
			]);
			assert.equal(parseStepPayloadPlannedToolCount(stepPayload3Tools), 3);

			appendDb
				.prepare("INSERT INTO steps (idx, step_type, status, step_payload, metadata) VALUES (2, 14, 2, X'06', NULL), (3, 15, 2, ?, ?)")
				.run(stepPayload3Tools, stepMetaBlob);
			appendDb.prepare("INSERT INTO gen_metadata VALUES (1, X'EE', 2)").run();
			appendDb.prepare("INSERT INTO parent_references VALUES (2, X'FF'), (3, X'11')").run();
			appendDb.close();

			const gensSince1 = await readSqliteGenerationUsagesSince(cfg, origSessionId, 1);
			assert.equal(gensSince1.length, 1);
			assert.equal(gensSince1[0].inputTokens, 3353);
			assert.equal(gensSince1[0].cacheReadTokens, 10441);
			assert.equal(gensSince1[0].outputTokens, 445);
			assert.equal(gensSince1[0].thoughtTokens, 255);
			assert.equal(gensSince1[0].plannedToolCalls, 3);

			// 从第 1 轮检查点执行快照分叉
			const forkedId = await forkSqliteConversationAtCheckpoint(cfg, origSessionId, cpTurn1);
			assert.ok(forkedId);
			assert.notEqual(forkedId, origSessionId);

			// 验证原库仍完整保留 4 条 step，新分叉库精确截断为 2 条 step 且更新了 trajectory_id
			const checkOrig = new DatabaseSync(origDbPath, { readOnly: true });
			const origCount = (checkOrig.prepare("SELECT COUNT(*) AS c FROM steps").get() as { c: number }).c;
			checkOrig.close();
			assert.equal(origCount, 4);

			const forkedDbPath = path.join(convDir, `${forkedId}.db`);
			const checkFork = new DatabaseSync(forkedDbPath, { readOnly: true });
			const forkCount = (checkFork.prepare("SELECT COUNT(*) AS c FROM steps").get() as { c: number }).c;
			const forkMeta = checkFork
				.prepare("SELECT trajectory_id FROM trajectory_meta")
				.get() as { trajectory_id: string };
			checkFork.close();
			assert.equal(forkCount, 2);
			assert.equal(forkMeta.trajectory_id, forkedId);

			// 验证分支锚点查找逻辑
			const m1: UserMessage = { role: "user", content: "turn1", timestamp: 1 };
			const m2: UserMessage = { role: "user", content: "turn2-edited", timestamp: 2 };
			const entries: SessionEntry[] = [
				{
					type: "custom",
					id: "e1",
					parentId: null,
					timestamp: "2026-11-21T00:00:00Z",
					customType: AGY_SESSION_ANCHOR_CUSTOM_TYPE,
					data: {
						version: 1,
						agySessionId: origSessionId,
						toolMode: "pi-tools",
						transcriptDigest: computeTranscriptDigest([m1]),
						messageCount: 1,
						mountDigest: "mount-1",
						toolsDigest: "tools-1",
						dbCheckpoint: cpTurn1,
					},
				},
			];

			const exactHit = findBranchAnchorForHistory({
				branchEntries: entries,
				priorMessages: [m1],
				toolMode: "pi-tools",
				mountDigest: "mount-1",
				config: cfg,
			});
			assert.equal(exactHit.kind, "exact");

			const forkHit = findBranchAnchorForHistory({
				branchEntries: entries,
				priorMessages: [m1, m2],
				toolMode: "pi-tools",
				mountDigest: "mount-1",
				config: cfg,
			});
			assert.equal(forkHit.kind, "forkable");

			// 验证 /agy sessions 刚导入的原始锚点（importedRaw: true）可跨空 mountDigest 直接命中 exact 恢复
			const importedEntries: SessionEntry[] = [
				{
					type: "custom",
					id: "e2",
					parentId: null,
					timestamp: "2026-11-21T00:00:00Z",
					customType: AGY_SESSION_ANCHOR_CUSTOM_TYPE,
					data: {
						version: 1,
						agySessionId: origSessionId,
						toolMode: "pi-tools",
						transcriptDigest: computeTranscriptDigest([m1]),
						messageCount: 1,
						mountDigest: "",
						toolsDigest: "",
						importedRaw: true,
					},
				},
			];
			const importedHit = findBranchAnchorForHistory({
				branchEntries: importedEntries,
				priorMessages: [m1],
				toolMode: "pi-tools",
				mountDigest: "new-live-mount-digest",
				config: cfg,
			});
			assert.equal(importedHit.kind, "exact");
		} finally {
			fs.rmSync(tmpRoot, { recursive: true, force: true });
		}
	});

	it("适配 pi-traffic-optimization：图片压缩与归档占位符保持结构摘要恒定、精准统计投影指纹且重放不裁切 ctx:// 句柄", () => {
		const hash64 = "a".repeat(64);
		const imgHash64 = "b".repeat(64);

		const rawUserPng: UserMessage = {
			role: "user",
			content: [
				{ type: "text", text: "看看这张截图" },
				{ type: "image", data: "RAW_PNG_DATA", mimeType: "image/png" },
			],
			timestamp: 1,
		};
		const compressedUserWebp: UserMessage = {
			role: "user",
			content: [
				{ type: "text", text: "看看这张截图" },
				{ type: "image", data: "SMALL_WEBP_DATA", mimeType: "image/webp" },
			],
			timestamp: 1,
		};
		const projectedUserImg: UserMessage = {
			role: "user",
			content: [
				{ type: "text", text: "看看这张截图" },
				{
					type: "text",
					text: `[已归档图片 ctx://image/${imgHash64}] 1920x1080 image/webp optimized_bytes=12345 source=user；context_recall({id:"ctx://image/${imgHash64}"}) 可重新查看。`,
				},
			],
			timestamp: 1,
		};

		// 原始 PNG、WebP 压缩图与归档占位符在结构摘要上必须 100% 恒定，确保 turn_end 锚点跨重启与开关切换精准命中
		const digestRaw = computeTranscriptDigest([rawUserPng]);
		assert.equal(computeTranscriptDigest([compressedUserWebp]), digestRaw);
		assert.equal(computeTranscriptDigest([projectedUserImg]), digestRaw);

		const longPlaceholder = `[已归档 ctx://tool/${hash64}]\n${JSON.stringify({
			tool: "read",
			call: "call-1",
			preview: "x".repeat(5000),
		})}\n这是历史结果。精确取回：context_recall({id:"ctx://tool/${hash64}"})；query/offset/limit 可局部取回。`;

		const assistantStep: AssistantMessage = {
			role: "assistant",
			content: [{ type: "toolCall", id: "call-1", name: "read", arguments: { path: "big.ts" } }],
			api: "antigravity-acp",
			provider: "antigravity",
			model: "gemini-4-neon",
			usage: {
				input: 100,
				output: 20,
				cacheRead: 0,
				cacheWrite: 0,
				totalTokens: 120,
				cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
			},
			stopReason: "toolUse",
			timestamp: 2,
		};
		const projectedToolRes = {
			role: "toolResult" as const,
			toolCallId: "call-1",
			toolName: "read",
			content: [{ type: "text" as const, text: longPlaceholder }],
			isError: false,
			timestamp: 3,
		};
		const followUser: UserMessage = { role: "user", content: "继续分析", timestamp: 4 };

		const projState = inspectTrafficOptProjectionState([
			projectedUserImg,
			assistantStep,
			projectedToolRes,
			followUser,
		]);
		assert.equal(projState.archivedCount, 2);
		assert.ok(projState.projectionDigest.length === 64);

		// FreshReplay 必须完整保留超长 ctx:// 归档占位符末尾的 context_recall 指引，绝不截断破坏句柄
		const replayBlocks = buildFreshReplayPromptBlocks([
			projectedUserImg,
			assistantStep,
			projectedToolRes,
			followUser,
		]);
		const mergedReplayText = replayBlocks
			.filter((b): b is { type: "text"; text: string } => b.type === "text")
			.map((b) => b.text)
			.join("\n");
		assert.ok(mergedReplayText.includes(`context_recall({id:"ctx://tool/${hash64}"})`));
		assert.ok(!mergedReplayText.includes("[tool output truncated in replay]"));
	});

	it("buildFreshReplayPlan 与 buildPromptBlocksPreloadPlan 在单步内零开销直发，超限时生成严守双阈值的多步预注入与安全降级", () => {
		const baseAssistant: AssistantMessage = {
			role: "assistant",
			content: [{ type: "text", text: "ok" }],
			api: "antigravity-acp",
			provider: "antigravity",
			model: "gemini-4-neon",
			usage: {
				input: 10,
				output: 5,
				cacheRead: 0,
				cacheWrite: 0,
				totalTokens: 15,
				cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
			},
			stopReason: "stop",
			timestamp: 1,
		};

		// 1. 短历史 + 工作区上下文可在单步安全预算内装下 -> preloadedTurns 为空
		const shortPlan = buildFreshReplayPlan({
			visibleMessages: [
				{ role: "user", content: "第一句", timestamp: 1 },
				baseAssistant,
				{ role: "user", content: "第二句", timestamp: 2 },
			],
			workspaceContextBlock: "<workspace_context>short</workspace_context>",
		});
		assert.equal(shortPlan.preloadedTurns.length, 0);
		assert.equal(shortPlan.omittedMessageCount, 0);
		assert.ok(
			shortPlan.finalPromptBlocks.some(
				(b) => b.type === "text" && b.text.includes("<workspace_context>short</workspace_context>"),
			),
		);

		// 2. 超长中英代码混合历史 + 32KB workspaceContextBlock -> 多步预注入零丢失 + 单步降级严守双阈值且保住末尾提问
		const bigWorkspace = `<workspace_context>\n${"规则描述与技能清单 ".repeat(1_200)}\n</workspace_context>`;
		const longMessages: (UserMessage | AssistantMessage)[] = [];
		for (let i = 0; i < 40; i++) {
			longMessages.push({
				role: "user",
				content: `TURN_${i}_SECRET_${i * 7}: ${"代码片段 { key: 12345, val: '中文测试' } ".repeat(90)}`,
				timestamp: i * 2 + 1,
			});
			longMessages.push({
				...baseAssistant,
				content: [
					{
						type: "text",
						text: `REPLY_${i}: ${"分析结果与调用说明 alpha beta gamma 9876543210 ".repeat(85)}`,
					},
				],
				timestamp: i * 2 + 2,
			});
		}
		const criticalTail: UserMessage = {
			role: "user",
			content: "FINAL_TAIL_QUESTION_MUST_SURVIVE_BOTH_PATHS_9999",
			timestamp: 99999,
		};

		const bigPlan = buildFreshReplayPlan({
			visibleMessages: [...longMessages, criticalTail],
			workspaceContextBlock: bigWorkspace,
			maxContextWindowTokens: 1_000_000,
		});
		assert.ok(bigPlan.preloadedTurns.length >= 2, `应拆分为多步预注入，实际=${bigPlan.preloadedTurns.length}`);
		assert.equal(bigPlan.omittedMessageCount, 0, "1M 窗口下应完整保留全部 80 条历史零省略");

		// 验证每一条预注入 USER_INPUT 步与最终 prompt 均严格低于单步安全红线
		for (const turn of bigPlan.preloadedTurns) {
			assert.ok(
				Buffer.byteLength(turn.userText, "utf8") <= SAFE_SINGLE_STEP_MAX_BYTES,
				"预注入步字节数超标",
			);
			assert.ok(
				estimateStepTokens(turn.userText) <= SAFE_SINGLE_STEP_MAX_TOKENS,
				"预注入步估算 token 超标",
			);
			assert.ok(turn.assistantAckText.length > 0);
		}
		assert.equal(exceedsSafeSingleStepBudget(bigPlan.finalPromptBlocks), false);
		const allPreloadedText = bigPlan.preloadedTurns.map((t) => t.userText).join("\n");
		assert.ok(allPreloadedText.includes("<workspace_context>"), "首步应包含 workspace_context");
		assert.ok(allPreloadedText.includes("TURN_0_SECRET_0"), "最早一轮历史必须完整保留");
		assert.ok(allPreloadedText.includes("TURN_39_SECRET_273"), "最近历史必须完整保留");
		const finalText = bigPlan.finalPromptBlocks
			.filter((b): b is { type: "text"; text: string } => b.type === "text")
			.map((b) => b.text)
			.join("\n");
		assert.ok(finalText.includes("FINAL_TAIL_QUESTION_MUST_SURVIVE_BOTH_PATHS_9999"));
		assert.ok(!finalText.includes("<workspace_context>"), "workspace_context 不应重复发送");

		// 验证无 SQLite 单步降级块也严格低于双阈值，且完整保留末尾提问
		const fallbackMeasured = measurePromptBlocksSize(bigPlan.singleStepFallbackBlocks);
		assert.ok(fallbackMeasured.bytes <= SAFE_SINGLE_STEP_MAX_BYTES);
		assert.ok(fallbackMeasured.tokens <= SAFE_SINGLE_STEP_MAX_TOKENS);
		const fallbackText = bigPlan.singleStepFallbackBlocks
			.filter((b): b is { type: "text"; text: string } => b.type === "text")
			.map((b) => b.text)
			.join("\n");
		assert.ok(fallbackText.includes("FINAL_TAIL_QUESTION_MUST_SURVIVE_BOTH_PATHS_9999"));

		// 3. 超长单条文本切片不撕裂 UTF-16 代理对，且 buildPromptBlocksPreloadPlan 保留末尾指令与图片块
		const emojiLog = `HEAD_MARKER\n${"日志🔥🚀代码 0123456789\n".repeat(4_500)}TAIL_MARKER_8888`;
		const chunks = splitTextToSafeChunks(emojiLog, 20_000, 12_000);
		assert.ok(chunks.length >= 4);
		assert.equal(chunks.join(""), emojiLog, "切片拼接必须 100% 无损还原原文");
		for (const c of chunks) {
			assert.ok(Buffer.byteLength(c, "utf8") <= 20_000);
			assert.ok(estimateStepTokens(c) <= 12_000);
			// 不允许末尾悬挂高代理项或开头悬挂低代理项
			const first = c.charCodeAt(0);
			const last = c.charCodeAt(c.length - 1);
			assert.ok(!(first >= 0xdc00 && first <= 0xdfff), "切片开头出现残缺低代理项");
			assert.ok(!(last >= 0xd800 && last <= 0xdbff), "切片末尾出现残缺高代理项");
		}

		const singleBlockPlan = buildPromptBlocksPreloadPlan([
			{ type: "text", text: emojiLog },
			{ type: "image", data: "BASE64IMG", mimeType: "image/png" },
		]);
		assert.ok(singleBlockPlan.preloadedTurns.length >= 1);
		assert.ok(singleBlockPlan.finalPromptBlocks.some((b) => b.type === "image" && b.data === "BASE64IMG"));
		assert.equal(exceedsSafeSingleStepBudget(singleBlockPlan.finalPromptBlocks), false);
		assert.equal(exceedsSafeSingleStepBudget(singleBlockPlan.singleStepFallbackBlocks), false);
		const fallbackSingleText = singleBlockPlan.singleStepFallbackBlocks
			.filter((b): b is { type: "text"; text: string } => b.type === "text")
			.map((b) => b.text)
			.join("\n");
		assert.ok(fallbackSingleText.includes("HEAD_MARKER"));
		assert.ok(fallbackSingleText.includes("TAIL_MARKER_8888"));
	});

	for (const { repeats, preloads } of [
		{ repeats: 200, preloads: false },
		{ repeats: 4_000, preloads: true },
	]) {
		it(`保留预期${preloads ? "多步" : "单步"}回放中的长工具结果、完整参数和历史思考`, () => {
			const outputSide = "命令输出 🚀 line-0123456789\n".repeat(repeats);
			const output = `${outputSide}工具输出中间内容\n${outputSide}`;
			const argSide = "待编辑内容 📝\n".repeat(350);
			const args = {
				path: "example.txt",
				oldText: `${argSide}参数中间内容\n${argSide}`,
				newText: "更新",
			};
			const messages: Array<UserMessage | AssistantMessage | ToolResultMessage> = [
				{ role: "user", content: "检查并更新文件", timestamp: 1 },
				{
					role: "assistant",
					api: "antigravity-acp",
					provider: "antigravity",
					model: "gemini-4-neon",
					content: [
						{ type: "thinking", thinking: "先核对原文再修改", thinkingSignature: "PRIVATE_SIGNATURE" },
						{ type: "thinking", thinking: "REDACTED_VALUE", redacted: true },
						{ type: "toolCall", id: "c1", name: "edit", arguments: args },
					],
					usage: {
						input: 0,
						output: 0,
						cacheRead: 0,
						cacheWrite: 0,
						totalTokens: 0,
						cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
					},
					stopReason: "toolUse",
					timestamp: 2,
				},
				{
					role: "toolResult",
					toolCallId: "c1",
					toolName: "edit",
					content: [{ type: "text", text: output }],
					isError: false,
					timestamp: 3,
				},
				{ role: "user", content: "核对本次修改的结果", timestamp: 4 },
			];
			const plan = buildFreshReplayPlan({ visibleMessages: messages, maxContextWindowTokens: 1_000_000 });
			assert.equal(plan.preloadedTurns.length > 0, preloads);
			assert.equal(plan.omittedMessageCount, 0);
			const joinCheckpoints = (turns: typeof plan.preloadedTurns) => turns.map(({ userText }) => {
				assert.ok(!exceedsSafeSingleStepBudget([{ type: "text", text: userText }]));
				return userText.replace(/^<conversation-checkpoint part="\d+\/\d+">\n|\n<\/conversation-checkpoint>$/g, "");
			}).join("");
			const finalText = plan.finalPromptBlocks.map((block) => block.type === "text" ? block.text : "").join("\n");
			const replayedText = preloads ? joinCheckpoints(plan.preloadedTurns) : finalText;
			assert.ok(replayedText.includes(output), "工具结果应完整保留");
			assert.ok(replayedText.includes(JSON.stringify(args)), "工具调用参数应完整保留");
			assert.doesNotMatch(replayedText, /<\/?(?:tool_call|tool_result)\b/, "历史重放不得包含 XML 工具调用/结果标签");
			assert.match(replayedText, /<thinking>\n先核对原文再修改\n<\/thinking>/);
			assert.doesNotMatch(replayedText, /PRIVATE_SIGNATURE|REDACTED_VALUE/);
			assert.match(finalText, /核对本次修改的结果$/);
			assert.ok(!exceedsSafeSingleStepBudget(plan.finalPromptBlocks));
			assert.ok(!exceedsSafeSingleStepBudget(plan.singleStepFallbackBlocks));

			if (preloads) {
				const maxTotalHistoryBytes = 26_000;
				const maxTotalHistoryTokens = 10_000;
				const limited = buildFreshReplayPlan({ visibleMessages: messages, maxTotalHistoryBytes, maxTotalHistoryTokens });
				assert.equal(limited.omittedMessageCount, 2);
				const limitedReplay = joinCheckpoints(limited.preloadedTurns);
				assert.match(limitedReplay, /2 earlier historical messages were omitted/);
				const keptResult = /\[Historical tool output:[\s\S]*\[End historical tool output\]/.exec(limitedReplay)?.[0];
				assert.ok(keptResult);
				assert.match(keptResult, /history entry truncated to stay within model context budget/);
				assert.ok(Buffer.byteLength(keptResult, "utf8") < maxTotalHistoryBytes);
				assert.ok(estimateStepTokens(keptResult) < maxTotalHistoryTokens);
				assert.deepEqual(limited.finalPromptBlocks, plan.finalPromptBlocks);
			}
		});
	}

	it("createPreloadedSqliteConversation 与 appendPreloadedTurnsToSqliteConversation 写入合规库结构且不污染统计水位", async () => {
		const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-preload-db-"));
		const cfg: BridgeConfig = {
			...DEFAULT_BRIDGE_CONFIG,
			geminiDir: path.join(tmpRoot, ".gemini"),
			enableSqliteFork: true,
		};

		try {
			const seededId = await createPreloadedSqliteConversation(cfg, [
				{ userText: "PART_1_CONTENT_你好", assistantAckText: "Ack 1" },
				{ userText: "PART_2_CONTENT_世界", assistantAckText: "Ack 2" },
			]);
			assert.ok(seededId);

			const dbPath = path.join(cfg.geminiDir, "antigravity-cli", "conversations", `${seededId}.db`);
			assert.ok(fs.existsSync(dbPath));

			const db = new DatabaseSync(dbPath, { readOnly: true });
			const uv = db.prepare("PRAGMA user_version").get() as { user_version: number };
			assert.equal(uv.user_version, 1);

			const meta = db.prepare("SELECT * FROM trajectory_meta").get() as {
				trajectory_id: string;
				cascade_id: string;
				trajectory_type: number;
				source: number;
			};
			assert.equal(meta.trajectory_id, seededId);
			assert.equal(meta.cascade_id, seededId);
			assert.equal(meta.trajectory_type, 4);
			assert.equal(meta.source, 17);

			const rows = db
				.prepare("SELECT idx, step_type, status, metadata, step_payload FROM steps ORDER BY idx ASC")
				.all() as Array<{
				idx: number;
				step_type: number;
				status: number;
				metadata: Uint8Array | null;
				step_payload: Uint8Array;
			}>;
			assert.equal(rows.length, 4);
			assert.deepEqual(
				rows.map((r) => [r.idx, r.step_type, r.status, r.metadata]),
				[
					[0, 14, 3, null],
					[1, 15, 3, null],
					[2, 14, 3, null],
					[3, 15, 3, null],
				],
			);
			assert.ok(Buffer.from(rows[0].step_payload).includes("PART_1_CONTENT_你好"));
			assert.ok(Buffer.from(rows[3].step_payload).includes("Ack 2"));
			db.close();

			// 水位读取与真实 token 统计不被预注入步污染
			assert.equal(await readCurrentMaxSqliteStepIdx(cfg, seededId), 3);
			assert.deepEqual(await readSqliteGenerationUsagesSince(cfg, seededId, -1), []);

			// 模拟分叉尾部停在 USER_INPUT（step_type=14），追加时应自动补一条 PLANNER_RESPONSE 保持严格交替
			const dbEdit = new DatabaseSync(dbPath);
			dbEdit.prepare("DELETE FROM steps WHERE idx = 3").run();
			dbEdit.close();

			const appended = await appendPreloadedTurnsToSqliteConversation(cfg, seededId, [
				{ userText: "APPENDED_PART_3", assistantAckText: "Ack 3" },
			]);
			assert.equal(appended, true);

			const dbCheck = new DatabaseSync(dbPath, { readOnly: true });
			const afterRows = dbCheck
				.prepare("SELECT idx, step_type FROM steps ORDER BY idx ASC")
				.all() as Array<{ idx: number; step_type: number }>;
			dbCheck.close();
			assert.deepEqual(
				afterRows.map((r) => [r.idx, r.step_type]),
				[
					[0, 14],
					[1, 15],
					[2, 14],
					[3, 15],
					[4, 14],
					[5, 15],
				],
			);
		} finally {
			fs.rmSync(tmpRoot, { recursive: true, force: true });
		}
	});

	it("cloneTemplateSqliteConversationWithPreload 完整保留模板 trajectory_metadata_blob 中的 pi-bridge 规格并同步替换 UUID，模板缺失元数据时拒绝生成裸库", async () => {
		const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-template-preload-"));
		try {
			const cfg: BridgeConfig = {
				...DEFAULT_BRIDGE_CONFIG,
				geminiDir: path.join(tmpRoot, ".gemini"),
				enableSqliteFork: true,
			};
			const convDir = path.join(cfg.geminiDir, "antigravity-cli", "conversations");
			fs.mkdirSync(convDir, { recursive: true });

			// 1. 构造含 trajectory_metadata_blob（带 pi-bridge 与模板 UUID）的官方模板会话库
			const templateId = "11111111-2222-4333-8444-555555555555";
			const origTrajId = "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee";
			const templateDbPath = path.join(convDir, `${templateId}.db`);
			const tmplDb = new DatabaseSync(templateDbPath);
			tmplDb.exec(`
				PRAGMA user_version = 1;
				CREATE TABLE trajectory_meta (trajectory_id text PRIMARY KEY, cascade_id text, trajectory_type integer, source integer);
				CREATE TABLE steps (idx integer PRIMARY KEY, step_type integer NOT NULL DEFAULT 0, status integer NOT NULL DEFAULT 0, has_subtrajectory numeric NOT NULL DEFAULT false, metadata blob, error_details blob, permissions blob, task_details blob, render_info blob, step_payload blob, step_format integer NOT NULL DEFAULT 0);
				CREATE TABLE gen_metadata (idx integer PRIMARY KEY, data blob, size integer NOT NULL DEFAULT 0);
				CREATE TABLE executor_metadata (idx integer PRIMARY KEY, data blob);
				CREATE TABLE parent_references (idx integer PRIMARY KEY, data blob);
				CREATE TABLE trajectory_metadata_blob (id text PRIMARY KEY DEFAULT "main", data blob);
				CREATE TABLE battle_mode_infos (idx integer PRIMARY KEY, data blob);
			`);
			tmplDb
				.prepare("INSERT INTO trajectory_meta VALUES (?, ?, 4, 17)")
				.run(origTrajId, templateId);
			const fakeBlob = Buffer.from(
				`header\x00pi-bridge\x00Tool execution bridge agent for Pi\x00${templateId}\x00${origTrajId}\x00footer`,
				"utf8",
			);
			tmplDb.prepare("INSERT INTO trajectory_metadata_blob VALUES ('main', ?)").run(fakeBlob);
			tmplDb.close();

			const clonedId = await cloneTemplateSqliteConversationWithPreload(cfg, templateId, [
				{ userText: "CLONED_HISTORY_1", assistantAckText: "Ack 1" },
				{ userText: "CLONED_HISTORY_2", assistantAckText: "Ack 2" },
			]);
			assert.ok(clonedId && clonedId !== templateId);

			const clonedDb = new DatabaseSync(path.join(convDir, `${clonedId}.db`), { readOnly: true });
			const meta = clonedDb.prepare("SELECT * FROM trajectory_meta").get() as {
				trajectory_id: string;
				cascade_id: string;
			};
			assert.equal(meta.trajectory_id, clonedId);
			assert.equal(meta.cascade_id, clonedId);

			const blobRow = clonedDb
				.prepare("SELECT data FROM trajectory_metadata_blob WHERE id = 'main'")
				.get() as { data: Uint8Array };
			const blobText = Buffer.from(blobRow.data).toString("utf8");
			assert.equal(blobRow.data.length, fakeBlob.length, "UUID 替换必须保持原位等长以防破坏 Protobuf 编码");
			assert.ok(blobText.includes("pi-bridge"), "克隆库必须完整保留 pi-bridge Agent 规格");
			assert.ok(blobText.includes(clonedId), "克隆库元数据中的旧 UUID 应同步替换为新会话 UUID");
			assert.ok(!blobText.includes(templateId), "克隆库元数据中不应残留模板 UUID");
			assert.ok(!blobText.includes(origTrajId), "克隆库元数据中不应残留旧 trajectory_id");

			const stepRows = clonedDb
				.prepare("SELECT idx, step_type FROM steps ORDER BY idx ASC")
				.all() as Array<{ idx: number; step_type: number }>;
			clonedDb.close();
			assert.deepEqual(
				stepRows.map((r) => [r.idx, r.step_type]),
				[
					[0, 14],
					[1, 15],
					[2, 14],
					[3, 15],
				],
			);

			// 2. 模板库缺少 trajectory_metadata_blob 时，必须拒绝克隆返回 undefined，绝不生成失去 pi-bridge 约束的裸库
			const bareId = "99999999-8888-4777-8666-555555555555";
			const bareDb = new DatabaseSync(path.join(convDir, `${bareId}.db`));
			bareDb.exec(`
				CREATE TABLE trajectory_meta (trajectory_id text PRIMARY KEY, cascade_id text, trajectory_type integer, source integer);
				CREATE TABLE steps (idx integer PRIMARY KEY, step_type integer, status integer, step_payload blob);
				CREATE TABLE gen_metadata (idx integer PRIMARY KEY, data blob);
				CREATE TABLE executor_metadata (idx integer PRIMARY KEY, data blob);
				CREATE TABLE parent_references (idx integer PRIMARY KEY, data blob);
				CREATE TABLE trajectory_metadata_blob (id text PRIMARY KEY, data blob);
			`);
			bareDb.close();

			const rejected = await cloneTemplateSqliteConversationWithPreload(cfg, bareId, [
				{ userText: "SHOULD_REJECT", assistantAckText: "Ack" },
			]);
			assert.equal(rejected, undefined);

			// 3. 历史恢复自愈校验：克隆库应通过 pi-bridge 校验，空元数据裸库应被识别为无效以便自动重建
			assert.equal(await hasValidAgentMetadataBlob(cfg, clonedId, "pi-bridge"), true);
			assert.equal(await hasValidAgentMetadataBlob(cfg, bareId, "pi-bridge"), false);
		} finally {
			fs.rmSync(tmpRoot, { recursive: true, force: true });
		}
	});

	it("重放截断保留单图归档 ctx://image/ 句柄、多图短文本不被误裁且预注入历史图片携带来源标签", () => {
		const imagePlaceholder =
			"[已归档图片 ctx://image/0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef]";
		const longToolMsg: ToolResultMessage = {
			role: "toolResult",
			toolCallId: "call_img_mixed",
			toolName: "read",
			content: [
				{
					type: "text",
					text: `${"前面超长正文 ".repeat(600)}\n${imagePlaceholder}\n${"后面超长正文 ".repeat(600)}`,
				},
			],
			isError: false,
			timestamp: 10,
		};
		const replayBlocks = buildFreshReplayPromptBlocks([
			{ role: "user", content: "读取结果", timestamp: 1 },
			longToolMsg,
			{ role: "user", content: "继续分析", timestamp: 20 },
		]);
		const toolBlock = replayBlocks.find(
			(b) => b.type === "text" && b.text.includes('id="call_img_mixed"'),
		);
		assert.ok(toolBlock && toolBlock.type === "text");
		assert.ok(
			toolBlock.text.includes(imagePlaceholder),
			"超长正文截断时必须完整保留 ctx://image/ 归档句柄",
		);

		// 45 张图片 + 2000 字节短文本：超限源自图片数量而非文本过长，不应无故切分或截断短文本
		const manyImages = Array.from({ length: 45 }, () => ({
			type: "image" as const,
			data: "AAAA",
			mimeType: "image/png",
		}));
		const shortQuestion = `SHORT_QUESTION_KEEP_INTACT ${"说明文字 ".repeat(150)}`;
		const multiImgPlan = buildPromptBlocksPreloadPlan([
			{ type: "text", text: shortQuestion },
			...manyImages,
		]);
		assert.equal(multiImgPlan.preloadedTurns.length, 0);
		assert.ok(
			multiImgPlan.finalPromptBlocks.some(
				(b) => b.type === "text" && b.text === shortQuestion,
			),
			"大量图片场景下短文本必须完整保留不被裁切",
		);

		// SQLite 多步预注入中保留的近期历史工具图片应附带非 XML 历史工具来源标签以保留工具归属
		const dummyAssistant: AssistantMessage = {
			role: "assistant",
			api: "antigravity-acp",
			provider: "antigravity",
			model: "gemini-4-neon",
			content: [{ type: "text", text: `长回答 ${"中文文本段 ".repeat(3_500)}` }],
			usage: {
				input: 10,
				output: 10,
				cacheRead: 0,
				cacheWrite: 0,
				totalTokens: 20,
				cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
			},
			stopReason: "stop",
			timestamp: 1,
		};
		const longHistoryMsgs: Array<UserMessage | AssistantMessage | ToolResultMessage> = [];
		for (let i = 0; i < 16; i++) {
			longHistoryMsgs.push({
				role: "user",
				content: `长提问 ${i} ${"上下文内容 alpha beta ".repeat(500)}`,
				timestamp: i * 2 + 1,
			});
			longHistoryMsgs.push({ ...dummyAssistant, timestamp: i * 2 + 2 });
		}
		longHistoryMsgs.push(
			{
				role: "toolResult",
				toolCallId: "agy_mcp_snap_1",
				toolName: "read",
				content: [
					{ type: "text", text: "截图已读" },
					{ type: "image", data: "BBBB", mimeType: "image/png" },
				],
				isError: false,
				timestamp: 100,
			},
			{ role: "user", content: "结合上面的截图回答", timestamp: 101 },
		);
		const preloadWithHistoryImage = buildFreshReplayPlan({
			visibleMessages: longHistoryMsgs,
			maxContextWindowTokens: 1_000_000,
		});
		assert.ok(preloadWithHistoryImage.preloadedTurns.length > 0);
		const imgIdx = preloadWithHistoryImage.finalPromptBlocks.findIndex(
			(b) => b.type === "image" && b.data === "BBBB",
		);
		assert.ok(imgIdx > 0, "多步预注入末片应附带近期历史图片");
		const prevBlock = preloadWithHistoryImage.finalPromptBlocks[imgIdx - 1];
		assert.ok(
			prevBlock.type === "text" &&
				prevBlock.text.includes('[Historical tool image: tool="read", id="agy_mcp_snap_1", status="ok"]'),
			"历史保留的工具图片前应附带非 XML 的历史工具来源标签",
		);
		assert.ok(
			prevBlock.type === "text" && !prevBlock.text.includes("<tool_result"),
			"历史保留的工具图片标签不得使用 XML <tool_result>",
		);
	});

	it("轮次中途压缩后重放（末尾为 toolResult 或 assistant）：不生成 XML 工具标签、不重复末条工具结果且不误报 MCP 超时", () => {
		const mkAssistant = (calls: Array<{ id: string; name: string; arguments: ToolCall["arguments"] }>, ts: number, text = ""): AssistantMessage => ({
			role: "assistant",
			api: "antigravity-acp",
			provider: "antigravity",
			model: "gemini-4-neon",
			content: [
				...(text ? [{ type: "text" as const, text }] : []),
				...calls.map((c) => ({ type: "toolCall" as const, ...c })),
			],
			usage: convertAcpUsageToPiUsage(),
			stopReason: "toolUse",
			timestamp: ts,
		});

		// 1. 单步场景：末尾并发双 toolResult（含 1 条文本 + 1 条纯图结果），不应重复进 historySlice，且全部保留在 finalPromptBlocks
		const singleStepMidTurn: Array<UserMessage | AssistantMessage | ToolResultMessage> = [
			{ role: "user", content: "The conversation history before this point was compacted into the following summary:\n<summary>UI redesign</summary>", timestamp: 1 },
			mkAssistant([{ id: "call_hist_1", name: "agy_read", arguments: { path: "a.svg", lines: [1, 200] } }], 2, "先读旧稿"),
			{ role: "toolResult", toolCallId: "call_hist_1", toolName: "agy_read", content: [{ type: "text", text: "HIST_SVG_CONTENT_1" }], isError: false, timestamp: 3 },
			mkAssistant([
				{ id: "call_tail_1", name: "agy_edit", arguments: { path: "05-replay-page.svg" } },
				{ id: "call_tail_2", name: "agy_read", arguments: { path: "preview.png" } },
			], 4, "已重写新版布局"),
			{ role: "toolResult", toolCallId: "call_tail_1", toolName: "agy_edit", content: [{ type: "text", text: "TAIL_EDIT_OK_UNIQUE" }], isError: false, timestamp: 5 },
			{ role: "toolResult", toolCallId: "call_tail_2", toolName: "agy_read", content: [{ type: "image", data: "IMG_TAIL_B64", mimeType: "image/png" }], isError: false, timestamp: 6 },
		];

		const singlePlan = buildFreshReplayPlan({ visibleMessages: singleStepMidTurn });
		assert.equal(singlePlan.preloadedTurns.length, 0);
		const singleTexts = singlePlan.finalPromptBlocks
			.filter((b): b is { type: "text"; text: string } => b.type === "text")
			.map((b) => b.text);
		const singleJoined = singleTexts.join("\n");
		assert.doesNotMatch(singleJoined, /<\/?(?:tool_call|tool_result)\b/, "单步重放不得出现 <tool_call> 或 <tool_result> XML 标签");
		assert.doesNotMatch(singleJoined, /after the MCP hold timeout/i, "单步重放不得误报 MCP hold timeout");
		assert.equal(
			singleJoined.split("TAIL_EDIT_OK_UNIQUE").length - 1,
			1,
			"末尾 toolResult 只能出现一次，不得在历史检查点与末尾续接块中重复",
		);
		assert.ok(singleJoined.includes('tool="agy_read", id="call_hist_1"'), "历史工具调用应以非 XML 格式保留");
		assert.ok(singleJoined.includes('tool="agy_edit", id="call_tail_1", status="ok"'), "末尾第 1 条工具结果应保留");
		assert.ok(singleJoined.includes('[Historical tool image: tool="agy_read", id="call_tail_2", status="ok"]'), "末尾纯图工具结果应保留非 XML 来源标签");
		assert.ok(singlePlan.finalPromptBlocks.some((b) => b.type === "image" && b.data === "IMG_TAIL_B64"), "末尾工具结果中的图片应直传");
		assert.match(singleJoined, /native structured tool-calling interface/i, "应显式约束走原生结构化工具调用");

		// 同步核对单步直出辅助函数 buildFreshReplayPromptBlocks 具备相同保障
		const directBlocks = buildFreshReplayPromptBlocks(singleStepMidTurn);
		const directJoined = directBlocks
			.filter((b): b is { type: "text"; text: string } => b.type === "text")
			.map((b) => b.text)
			.join("\n");
		assert.doesNotMatch(directJoined, /<\/?(?:tool_call|tool_result)\b/);
		assert.doesNotMatch(directJoined, /after the MCP hold timeout/i);
		assert.equal(directJoined.split("TAIL_EDIT_OK_UNIQUE").length - 1, 1);

		// 2. 多步 SQLite 预注入场景（精确复现压缩保留数十轮工具历史且停在 toolResult）：
		const multiStepMidTurn: Array<UserMessage | AssistantMessage | ToolResultMessage> = [
			{ role: "user", content: "Compaction summary: redesign replay page", timestamp: 1 },
		];
		for (let i = 0; i < 36; i++) {
			multiStepMidTurn.push(
				mkAssistant([{ id: `call_hist_${i}`, name: "agy_read", arguments: { path: `file_${i}.svg`, range: [1, 400] } }], i * 2 + 2),
				{
					role: "toolResult",
					toolCallId: `call_hist_${i}`,
					toolName: "agy_read",
					content: [{ type: "text", text: `HIST_BODY_${i}: ${"svg layout content 1234567890 ".repeat(110)}` }],
					isError: false,
					timestamp: i * 2 + 3,
				},
			);
		}
		multiStepMidTurn.push(
			mkAssistant([{ id: "call_final_edit", name: "agy_edit", arguments: { path: "05-replay-page.svg" } }], 200, "准备写入重放页"),
			{
				role: "toolResult",
				toolCallId: "call_final_edit",
				toolName: "agy_edit",
				content: [{ type: "text", text: "FINAL_TAIL_TOOL_RESULT_MARKER_42" }],
				isError: false,
				timestamp: 201,
			},
		);

		const multiPlan = buildFreshReplayPlan({
			visibleMessages: multiStepMidTurn,
			maxContextWindowTokens: 1_000_000,
		});
		assert.ok(multiPlan.preloadedTurns.length >= 2, `应触发多步 SQLite 预注入，实际=${multiPlan.preloadedTurns.length}`);
		const allPreloadedUserText = multiPlan.preloadedTurns.map((t) => t.userText).join("\n");
		const allPreloadedAckText = multiPlan.preloadedTurns.map((t) => t.assistantAckText).join("\n");
		const multiFinalText = multiPlan.finalPromptBlocks
			.filter((b): b is { type: "text"; text: string } => b.type === "text")
			.map((b) => b.text)
			.join("\n");
		const multiFallbackText = multiPlan.singleStepFallbackBlocks
			.filter((b): b is { type: "text"; text: string } => b.type === "text")
			.map((b) => b.text)
			.join("\n");

		for (const [label, txt] of [
			["preloadedTurns", allPreloadedUserText],
			["finalPromptBlocks", multiFinalText],
			["singleStepFallbackBlocks", multiFallbackText],
		] as const) {
			assert.doesNotMatch(txt, /<\/?(?:tool_call|tool_result)\b/, `${label} 不得包含 XML 工具调用/结果标签`);
			assert.doesNotMatch(txt, /after the MCP hold timeout/i, `${label} 不得误报 MCP hold timeout`);
		}
		assert.ok(
			!allPreloadedUserText.includes("FINAL_TAIL_TOOL_RESULT_MARKER_42"),
			"末尾 toolResult 不得被重复预注入进 preloadedTurns",
		);
		assert.equal(
			multiFinalText.split("FINAL_TAIL_TOOL_RESULT_MARKER_42").length - 1,
			1,
			"末尾 toolResult 应在 finalPromptBlocks 中精确出现 1 次",
		);
		assert.match(allPreloadedUserText, /read-only transcript of prior history/i, "预注入首片应显式声明只读历史记录");
		assert.match(allPreloadedAckText, /native structured tool calls/i, "预注入末轮确认应声明原生工具调用");
		assert.match(multiFinalText, /native structured tool-calling interface/i, "末尾续接提示应声明原生工具调用");

		// 3. 末尾为 assistant 消息时：不重复 assistant，且通过续接提示推进
		const trailingAssistantPlan = buildFreshReplayPlan({
			visibleMessages: [
				{ role: "user", content: "先分析问题", timestamp: 1 },
				{
					role: "assistant",
					api: "antigravity-acp",
					provider: "antigravity",
					model: "gemini-4-neon",
					content: [{ type: "text", text: "ASSISTANT_TAIL_ONCE_ONLY" }],
					usage: convertAcpUsageToPiUsage(),
					stopReason: "stop",
					timestamp: 2,
				},
			],
		});
		const trailingAssistantJoined = trailingAssistantPlan.finalPromptBlocks
			.filter((b): b is { type: "text"; text: string } => b.type === "text")
			.map((b) => b.text)
			.join("\n");
		assert.equal(trailingAssistantJoined.split("ASSISTANT_TAIL_ONCE_ONLY").length - 1, 1);
		assert.match(trailingAssistantJoined, /Please continue\./);
		assert.match(trailingAssistantJoined, /native structured tool-calling interface/i);

		// 4. toolResult 后紧跟 steering user：toolResult 应留在历史区段，steering user 独享 activeTail
		const steeringPlan = buildFreshReplayPlan({
			visibleMessages: [
				{ role: "user", content: "初始问题", timestamp: 1 },
				mkAssistant([{ id: "call_st_1", name: "agy_read", arguments: { path: "s.ts" } }], 2),
				{ role: "toolResult", toolCallId: "call_st_1", toolName: "agy_read", content: [{ type: "text", text: "STEERING_TOOL_OUT" }], isError: false, timestamp: 3 },
				{ role: "user", content: "STEERING_USER_OVERRIDE", timestamp: 4 },
			],
		});
		const steeringJoined = steeringPlan.finalPromptBlocks
			.filter((b): b is { type: "text"; text: string } => b.type === "text")
			.map((b) => b.text)
			.join("\n");
		assert.doesNotMatch(steeringJoined, /<\/?(?:tool_call|tool_result)\b/);
		assert.equal(steeringJoined.split("STEERING_TOOL_OUT").length - 1, 1);
		assert.ok(steeringJoined.trimEnd().endsWith("STEERING_USER_OVERRIDE"));

		// 5. 带 priorSummary 且末尾停在 toolResult：摘要进检查点、末尾 toolResult 仅出现一次且不误报 MCP 超时
		const priorSummaryTailPlan = buildFreshReplayPlan({
			visibleMessages: [
				mkAssistant([{ id: "call_ps_1", name: "agy_edit", arguments: { path: "p.ts" } }], 10),
				{ role: "toolResult", toolCallId: "call_ps_1", toolName: "agy_edit", content: [{ type: "text", text: "PRIOR_SUMMARY_TAIL_OK" }], isError: false, timestamp: 11 },
			],
			priorSummary: { text: "PRIOR_COMPACT_SUMMARY_BODY", coveredMessageCount: 12 },
		});
		const priorSummaryJoined = priorSummaryTailPlan.finalPromptBlocks
			.filter((b): b is { type: "text"; text: string } => b.type === "text")
			.map((b) => b.text)
			.join("\n");
		assert.ok(priorSummaryJoined.includes("PRIOR_COMPACT_SUMMARY_BODY"));
		assert.equal(priorSummaryJoined.split("PRIOR_SUMMARY_TAIL_OK").length - 1, 1);
		assert.doesNotMatch(priorSummaryJoined, /<\/?(?:tool_call|tool_result)\b|after the MCP hold timeout/i);

		// 6. 空序列与纯 toolResult 序列（含空内容与错误态）
		const emptyPlan = buildFreshReplayPlan({ visibleMessages: [] });
		assert.equal(emptyPlan.preloadedTurns.length, 0);
		assert.equal(emptyPlan.finalPromptBlocks[0]?.type, "text");
		assert.equal(buildFreshReplayPromptBlocks([])[0]?.type, "text");

		const pureToolResults: ToolResultMessage[] = [
			{ role: "toolResult", toolCallId: "call_empty_ok", toolName: "agy_tool", content: [], isError: false, timestamp: 20 },
			{ role: "toolResult", toolCallId: "call_err_1", toolName: "agy_bash", content: [{ type: "text", text: "exit code 1" }], isError: true, timestamp: 21 },
		];
		const pureTrPlan = buildFreshReplayPlan({ visibleMessages: pureToolResults });
		const pureTrJoined = pureTrPlan.finalPromptBlocks
			.filter((b): b is { type: "text"; text: string } => b.type === "text")
			.map((b) => b.text)
			.join("\n");
		assert.ok(pureTrJoined.includes('tool="agy_tool", id="call_empty_ok", status="ok"'));
		assert.ok(pureTrJoined.includes('tool="agy_bash", id="call_err_1", status="error"'));
		assert.doesNotMatch(pureTrJoined, /<\/?(?:tool_call|tool_result)\b|after the MCP hold timeout/i);

		// 7. 末尾超大 150KB toolResult：buildFreshReplayPlan 自动走多步预注入且单步降级与 buildFreshReplayPromptBlocks 均严守 110KB / 42k 安全上限
		const hugeTailText = `HUGE_HEAD\n${"超长工具输出行 0123456789 alpha beta\n".repeat(4_200)}HUGE_TAIL`;
		const hugeTailMsgs: Array<UserMessage | AssistantMessage | ToolResultMessage> = [
			{ role: "user", content: "执行大输出命令", timestamp: 1 },
			mkAssistant([{ id: "call_huge_1", name: "agy_bash", arguments: { command: "cat big.log" } }], 2),
			{ role: "toolResult", toolCallId: "call_huge_1", toolName: "agy_bash", content: [{ type: "text", text: hugeTailText }], isError: false, timestamp: 3 },
		];
		const hugeTailPlan = buildFreshReplayPlan({ visibleMessages: hugeTailMsgs, maxContextWindowTokens: 1_000_000 });
		assert.ok(hugeTailPlan.preloadedTurns.length >= 2, "超大末尾 toolResult 应触发多步分片预注入");
		assert.equal(exceedsSafeSingleStepBudget(hugeTailPlan.finalPromptBlocks), false);
		assert.equal(exceedsSafeSingleStepBudget(hugeTailPlan.singleStepFallbackBlocks), false);
		const hugeDirectBlocks = buildFreshReplayPromptBlocks(hugeTailMsgs);
		const hugeDirectMeasured = measurePromptBlocksSize(hugeDirectBlocks);
		assert.ok(
			hugeDirectMeasured.bytes <= SAFE_SINGLE_STEP_MAX_BYTES && hugeDirectMeasured.tokens <= SAFE_SINGLE_STEP_MAX_TOKENS,
			`buildFreshReplayPromptBlocks 对 150KB 末尾 toolResult 必须守住单步安全上限，实际 bytes=${hugeDirectMeasured.bytes}, tokens=${hugeDirectMeasured.tokens}`,
		);
		const hugeDirectJoined = hugeDirectBlocks
			.filter((b): b is { type: "text"; text: string } => b.type === "text")
			.map((b) => b.text)
			.join("\n");
		assert.ok(hugeDirectJoined.includes("HUGE_HEAD") && hugeDirectJoined.includes("HUGE_TAIL"));
		assert.doesNotMatch(hugeDirectJoined, /<\/?(?:tool_call|tool_result)\b|after the MCP hold timeout/i);
	});

	it("parseGenMetadataUpstreamRequest 与只读 SQLite 读取精确还原上游全量请求分类、图片哈希与工具声明并排除末尾本轮输出", async () => {
		const encVarint = (val: bigint | number): Buffer => {
			let v = typeof val === "bigint" ? val : BigInt(val);
			if (v < 0n) v = BigInt.asUintN(64, v);
			const out: number[] = [];
			while (v >= 0x80n) {
				out.push(Number((v & 0x7fn) | 0x80n));
				v >>= 7n;
			}
			out.push(Number(v));
			return Buffer.from(out);
		};
		const pbVarint = (field: number, val: bigint | number): Buffer =>
			Buffer.concat([encVarint((field << 3) | 0), encVarint(val)]);
		const pbBytes = (field: number, data: Buffer | string): Buffer => {
			const buf = typeof data === "string" ? Buffer.from(data, "utf8") : data;
			return Buffer.concat([encVarint((field << 3) | 2), encVarint(buf.length), buf]);
		};

		const fakeWebp = Buffer.from("RIFF____WEBPVP8_DEMO_IMAGE_PAYLOAD_BYTES");
		const fakeSig = Buffer.alloc(48, 0xab);

		// 构造完整 ChatRequest protobuf（覆盖 agy-tools 原生系统提示、user_rules、workspace_context、工具调用与签名、延迟多模态图片、工具声明、64位负数 varint、末尾本轮输出）
		const userMsg0 = Buffer.concat([
			pbVarint(2, 1),
			pbBytes(
				3,
				"<USER_REQUEST>\n<workspace_context>\n<cwd>/repo</cwd>\n</workspace_context>\n请查看文件\n</USER_REQUEST>",
			),
		]);
		const assistantHistMsg = Buffer.concat([
			pbVarint(2, 2),
			pbBytes(3, "正在读取图片"),
			pbBytes(11, "Need to read image first"),
			pbBytes(
				6,
				Buffer.concat([
					pbBytes(1, "call_101"),
					pbBytes(2, "mcp_pi_tools_read"),
					pbBytes(3, '{"path":"demo.png"}'),
					pbBytes(7, fakeSig),
				]),
			),
		]);
		const toolResultMsg = Buffer.concat([
			pbVarint(2, 4),
			pbBytes(7, "call_101"),
			pbBytes(3, "Read image file [image/png]\n[1 image(s) (>10KB) delivered via follow-up]"),
		]);
		const multimodalImgMsg = Buffer.concat([
			pbVarint(2, 1),
			pbBytes(
				3,
				'<USER_REQUEST>\n<tool_result id="agy_mcp_1" tool="read" status="ok">\n[Attached 1 image]\n</tool_result>\nPlease inspect the attached tool result image(s) above and continue.\n</USER_REQUEST>',
			),
			pbBytes(19, Buffer.concat([pbBytes(1, "image/webp"), pbBytes(2, fakeWebp)])),
		]);
		// 末尾 role=2 是 agy 在本轮生成结束后追加的输出（不应计入本轮上传字节）
		const trailingGeneratedOutput = Buffer.concat([
			pbVarint(2, 2),
			pbBytes(3, "这是本轮刚生成的最终回复，绝不能算进本轮上传！"),
			pbBytes(20, Buffer.alloc(120, 0xcd)),
		]);
		const toolDef = Buffer.concat([
			pbBytes(1, "mcp_pi_tools_read"),
			pbBytes(2, "Read file contents"),
			pbBytes(3, '{"type":"object","properties":{"path":{"type":"string"}}}'),
		]);
		const userRules = Buffer.concat([pbBytes(1, "user_rules"), pbBytes(2, "<user_rules>规则</user_rules>")]);
		const metaWithNegVarint = Buffer.concat([pbVarint(2, -1n), pbBytes(10, "Tools index")]);

		const chatReq = Buffer.concat([
			pbBytes(1, "<identity>Native system prompt</identity>"),
			pbBytes(16, userRules),
			pbBytes(9, metaWithNegVarint),
			pbBytes(8, toolDef),
			pbBytes(2, userMsg0),
			pbBytes(2, assistantHistMsg),
			pbBytes(2, toolResultMsg),
			pbBytes(2, multimodalImgMsg),
			pbBytes(2, trailingGeneratedOutput),
		]);
		const fullGenData = pbBytes(1, chatReq);

		const snap = parseGenMetadataUpstreamRequest(fullGenData, 5);
		assert.ok(snap, "完整 gen_metadata 应成功解析");
		assert.equal(snap.genIdx, 5);
		assert.ok(snap.system_bytes > 0, "应计入原生 system prompt、user_rules 与 workspace_context");
		assert.ok(snap.user_text_bytes > 0);
		assert.ok(snap.assistant_text_bytes > 0);
		assert.ok(snap.tool_call_bytes > 0);
		assert.ok(snap.tool_result_bytes > 0);
		assert.ok(snap.tool_schema_bytes > 0);
		assert.equal(snap.opaque_reasoning_bytes, Math.ceil(fakeSig.length / 3) * 4, "仅计入历史思考签名，排除末尾本轮输出签名");
		assert.equal(snap.image_count, 1);
		assert.equal(snap.image_decoded_bytes, fakeWebp.length);
		assert.equal(snap.image_payload_bytes, Math.ceil(fakeWebp.length / 3) * 4);
		assert.equal(snap.images[0].mime_type, "image/webp");
		assert.equal(snap.images[0].tool_name, "read");
		assert.equal(snap.images[0].source_type, "toolResult/read image");
		assert.equal(
			snap.total_payload_bytes,
			snap.system_bytes +
				snap.user_text_bytes +
				snap.assistant_text_bytes +
				snap.tool_call_bytes +
				snap.tool_result_bytes +
				snap.image_payload_bytes +
				snap.tool_schema_bytes +
				snap.other_bytes,
			"全部分项之和必须与 total_payload_bytes 严格守恒",
		);

		// 已被 agy 裁剪的旧代次摘要（无 field 2 消息体）应返回 undefined
		const strippedGenData = pbBytes(1, Buffer.concat([pbBytes(19, "gemini-4-neon")]));
		assert.equal(parseGenMetadataUpstreamRequest(strippedGenData, 4), undefined);

		// 逐条读取有效请求，裁剪过的记录只推进水位，不复制其他代次补数。
		const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-gen-upstream-"));
		try {
			const cfg: BridgeConfig = {
				...DEFAULT_BRIDGE_CONFIG,
				geminiDir: path.join(tmpRoot, ".gemini"),
			};
			const convDir = path.join(cfg.geminiDir, cfg.appDataDirName, "conversations");
			fs.mkdirSync(convDir, { recursive: true });
			const sid = "11112222-3333-4444-5555-666677778888";
			const db = new DatabaseSync(path.join(convDir, `${sid}.db`));
			db.exec("CREATE TABLE gen_metadata (idx integer PRIMARY KEY, data blob);");
			const insert = db.prepare("INSERT INTO gen_metadata (idx, data) VALUES (?, ?)");
			insert.run(0, strippedGenData);
			insert.run(1, fullGenData);
			insert.run(2, pbBytes(1, pbBytes(2, Buffer.concat([pbVarint(2, 1), pbBytes(3, "不同请求")]))));
			insert.run(3, strippedGenData);
			db.close();

			assert.equal(await readCurrentMaxSqliteGenIdx(cfg, sid), 3);
			const res = await readSqliteUpstreamRequestsSince(cfg, sid, 0, []);
			assert.equal(res.maxGenIdx, 3);
			assert.deepEqual(res.snapshots.map((entry) => entry.genIdx), [1, 2]);
			assert.equal(res.snapshots[0].total_payload_bytes, snap.total_payload_bytes);
			assert.equal(res.snapshots[1].user_text_bytes, Buffer.byteLength("不同请求"));
			assert.deepEqual(await readSqliteUpstreamRequestsSince(cfg, sid, 3, []), { maxGenIdx: 3, snapshots: [] });
		} finally {
			fs.rmSync(tmpRoot, { recursive: true, force: true });
		}

		// 验证非 XML 新历史重放格式（[Historical tool call / output / image]）在 gen_metadata 解析下同样精确归类并守恒
		// 同步覆盖：正文行内包含 `[End historical tool output]` 字面量不提前截断、空 id="" 仍计入 tool_call_bytes、未闭合多 `]` 不触发回溯放大
		const inlineMarkerBody = [
			'line 1: return `[Historical tool output: tool="${t}"]\\n${body}\\n[End historical tool output]`;',
			"line 2: TAIL_PAYLOAD_AFTER_INLINE_MARKER_" + "x".repeat(800),
		].join("\n");
		const replayMsg = Buffer.concat([
			pbVarint(2, 1),
			pbBytes(
				3,
				[
					"<USER_REQUEST>",
					'<conversation-checkpoint part="1/1">',
					'<assistant model="gemini-4-neon">',
					"先读文件",
					'[Historical tool call: tool="agy_read", id="call_h1", args={"path":"a.svg","lines":[1,200]}]',
					'[Historical tool call: tool="agy_tool", id="", args={"emptyId":true}]',
					"</assistant>",
					'[Historical tool output: tool="agy_read", id="call_h1", status="ok"]',
					inlineMarkerBody,
					"[End historical tool output]",
					"</conversation-checkpoint>",
					'[Historical tool image: tool="read", id="call_img_1", status="ok"]',
					"</USER_REQUEST>",
				].join("\n"),
			),
			pbBytes(19, Buffer.concat([pbBytes(1, "image/webp"), pbBytes(2, fakeWebp)])),
		]);
		const replayGenData = pbBytes(1, Buffer.concat([pbBytes(1, "<identity>sys</identity>"), pbBytes(2, replayMsg)]));
		const replaySnap = parseGenMetadataUpstreamRequest(replayGenData, 6);
		assert.ok(replaySnap, "非 XML 历史重放格式的 gen_metadata 应成功解析");
		assert.ok(replaySnap.tool_call_bytes > 0, "应将 [Historical tool call: ...] 归入 tool_call_bytes");
		assert.ok(replaySnap.tool_result_bytes > 0, "应将 [Historical tool output / image] 归入 tool_result_bytes");
		assert.ok(replaySnap.assistant_text_bytes > 0, "应保留历史助手正文到 assistant_text_bytes");
		assert.equal(replaySnap.image_count, 1);
		assert.equal(replaySnap.images[0].tool_name, "read");
		assert.equal(replaySnap.images[0].source_type, "toolResult/read image");
		const agyReadResult = replaySnap.results.find((r) => r.tool_name === "agy_read");
		assert.ok(
			agyReadResult && agyReadResult.text_bytes >= Buffer.byteLength(inlineMarkerBody, "utf8"),
			`正文中行内出现 [End historical tool output] 不得提前截断，实际 text_bytes=${agyReadResult?.text_bytes}`,
		);
		assert.equal(
			replaySnap.total_payload_bytes,
			replaySnap.system_bytes +
				replaySnap.user_text_bytes +
				replaySnap.assistant_text_bytes +
				replaySnap.tool_call_bytes +
				replaySnap.tool_result_bytes +
				replaySnap.image_payload_bytes +
				replaySnap.tool_schema_bytes +
				replaySnap.other_bytes,
			"非 XML 历史重放分项之和必须与 total_payload_bytes 严格守恒",
		);

		// 验证空 id="" 的单条调用也能准确归入 tool_call_bytes，且未闭合多 `]` 不产生显著回溯耗时
		const emptyIdOnlyMsg = Buffer.concat([
			pbVarint(2, 1),
			pbBytes(
				3,
				'<USER_REQUEST>\n<assistant model="gemini-4-neon">\n[Historical tool call: tool="agy_tool", id="", args={"k":1}]\n</assistant>\n</USER_REQUEST>',
			),
		]);
		const emptyIdSnap = parseGenMetadataUpstreamRequest(pbBytes(1, pbBytes(2, emptyIdOnlyMsg)), 7);
		assert.ok(emptyIdSnap && emptyIdSnap.tool_call_bytes > 0, '空 id="" 仍应计入 tool_call_bytes');

		const unclosedStress = `${"[Historical tool output: " + "]".repeat(200) + "\n"}`.repeat(30) + "a".repeat(80_000);
		const stressData = pbBytes(1, pbBytes(2, Buffer.concat([pbVarint(2, 1), pbBytes(3, `<USER_REQUEST>\n${unclosedStress}\n</USER_REQUEST>`)])));
		const tStart = performance.now();
		const stressSnap = parseGenMetadataUpstreamRequest(stressData, 8);
		const elapsedMs = performance.now() - tStart;
		assert.ok(stressSnap, "未闭合压力载荷应正常解析");
		assert.ok(elapsedMs < 50, `未闭合头部含大量 ] 时不得出现明显回溯放大，实际=${elapsedMs.toFixed(2)}ms`);
	});

	it("剥离非 429 瞬时流重试告警行、过滤失败重试步生成记账并等待 status=2 运行中工具步骤落盘", async () => {
		// 1. QuotaSoftErrorFilter：剥离非 429 瞬时流中断重试行，保留代码块内示例，正常拦截 429
		const filter = new QuotaSoftErrorFilter();
		const p1 = filter.push("第一段正常输出\n⚠ API error (attempt 1): stream reading error: ");
		assert.equal(p1.safeText, "第一段正常输出\n");
		assert.equal(p1.quotaError, undefined);
		const p2 = filter.push("unexpected EOF\n重试恢复后的第二段正文\n");
		assert.equal(p2.safeText, "重试恢复后的第二段正文\n");
		assert.equal(p2.quotaError, undefined);

		const fenceFilter = new QuotaSoftErrorFilter();
		const fp = fenceFilter.push("```\n⚠ API error (attempt 1): stream reading error: unexpected EOF\n```\n");
		assert.ok(fp.safeText.includes("unexpected EOF"), "代码块中的告警示例文本应完整保留");

		// 2. readSqliteGenerationUsagesSince 排除 status=6/7/8 失败或未完结步 & waitForSqliteToolStepsSettled 等待 status=2
		const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-status2-settled-"));
		try {
			const cfg: BridgeConfig = {
				...DEFAULT_BRIDGE_CONFIG,
				geminiDir: path.join(tmpRoot, ".gemini"),
			};
			const convDir = path.join(cfg.geminiDir, cfg.appDataDirName, "conversations");
			fs.mkdirSync(convDir, { recursive: true });
			const sid = "22223333-4444-5555-6666-777788889999";
			const dbPath = path.join(convDir, `${sid}.db`);
			const db = new DatabaseSync(dbPath);
			db.exec(
				"CREATE TABLE steps (idx integer PRIMARY KEY, step_type integer NOT NULL, status integer NOT NULL, step_payload blob, metadata blob);",
			);

			const encodeVarint = (n: number): number[] => {
				const out: number[] = [];
				let v = n;
				while (v >= 0x80) {
					out.push((v & 0x7f) | 0x80);
					v = Math.floor(v / 128);
				}
				out.push(v);
				return out;
			};
			const makeMeta = (inp: number, outp: number) => {
				const inner = Buffer.from([
					...encodeVarint((2 << 3) | 0),
					...encodeVarint(inp),
					...encodeVarint((3 << 3) | 0),
					...encodeVarint(outp),
				]);
				return Buffer.from([...encodeVarint((9 << 3) | 2), ...encodeVarint(inner.length), ...inner]);
			};

			// idx=1: 失败的首次尝试 (status=7 ERROR)，idx=2: 重试成功的生成 (status=3 DONE)，idx=3: 运行中的 MCP 工具 (status=2 RUNNING)
			db.prepare("INSERT INTO steps VALUES (1, 15, 7, NULL, ?)").run(makeMeta(999, 10));
			db.prepare("INSERT INTO steps VALUES (2, 15, 3, NULL, ?)").run(makeMeta(1200, 85));
			db.prepare("INSERT INTO steps VALUES (3, 132, 2, X'01', NULL)").run();
			db.close();

			const gens = await readSqliteGenerationUsagesSince(cfg, sid, 0);
			assert.equal(gens.length, 1, "应排除 status=7 的失败重试生成步");
			assert.equal(gens[0].stepIdx, 2);
			assert.equal(gens[0].inputTokens, 1200);
			assert.equal(gens[0].outputTokens, 85);

			// 在 55ms 后将 idx=3 的工具步骤状态由 2 (RUNNING) 更新为 3 (DONE)，验证 waitForSqliteToolStepsSettled 会等待该翻转完成
			const t0 = Date.now();
			const flipTimer = setTimeout(() => {
				const writerDb = new DatabaseSync(dbPath);
				writerDb.prepare("UPDATE steps SET status = 3 WHERE idx = 3").run();
				writerDb.close();
			}, 55);
			try {
				await waitForSqliteToolStepsSettled(cfg, sid, 300);
				const elapsed = Date.now() - t0;
				assert.ok(elapsed >= 45, `应等待 status=2 工具步骤变为终态后再返回 (elapsed=${elapsed}ms)`);
			} finally {
				clearTimeout(flipTimer);
			}
		} finally {
			fs.rmSync(tmpRoot, { recursive: true, force: true });
		}
	});

	it("解析只读 SQLite step_type=23 CHECKPOINT 摘要与触发水位、匹配分支边界并支持 priorSummary 与小窗口预算约束", async () => {
		const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-ckpt23-unit-"));
		try {
			const cfg: BridgeConfig = {
				...DEFAULT_BRIDGE_CONFIG,
				geminiDir: path.join(tmpRoot, ".gemini"),
			};
			const convDir = path.join(cfg.geminiDir, cfg.appDataDirName, "conversations");
			fs.mkdirSync(convDir, { recursive: true });
			const sid = "33334444-5555-6666-7777-888899990000";
			const dbPath = path.join(convDir, `${sid}.db`);
			const db = new DatabaseSync(dbPath);
			db.exec(
				"CREATE TABLE steps (idx integer PRIMARY KEY, step_type integer NOT NULL, status integer NOT NULL, step_payload blob, metadata blob);",
			);

			const encodeVarint = (n: number): number[] => {
				const out: number[] = [];
				let v = n;
				while (v >= 0x80) {
					out.push((v & 0x7f) | 0x80);
					v = Math.floor(v / 128);
				}
				out.push(v);
				return out;
			};
			const makeCkptPayload = (summaryText: string) => {
				const textBuf = Buffer.from(summaryText, "utf8");
				const f5 = Buffer.concat([
					Buffer.from([...encodeVarint((5 << 3) | 2), ...encodeVarint(textBuf.length)]),
					textBuf,
				]);
				return Buffer.concat([
					Buffer.from([...encodeVarint((30 << 3) | 2), ...encodeVarint(f5.length)]),
					f5,
				]);
			};
			const makeUsageMeta = (inp: number, cacheRead: number, outp: number) => {
				const inner = Buffer.from([
					...encodeVarint((2 << 3) | 0),
					...encodeVarint(inp),
					...encodeVarint((3 << 3) | 0),
					...encodeVarint(outp),
					...encodeVarint((5 << 3) | 0),
					...encodeVarint(cacheRead),
				]);
				return Buffer.from([...encodeVarint((9 << 3) | 2), ...encodeVarint(inner.length), ...inner]);
			};

			const summaryText = "<summary>\nRESUMING MY OWN TASK: finished root cause investigation.\n</summary>";
			assert.equal(parseCheckpointStepSummary(makeCkptPayload(summaryText)), summaryText);

			// idx=10: 成功完成的 CHECKPOINT (status=3)，触发水位 514,000；idx=12: 失败的 CHECKPOINT (status=5) 必须被忽略
			db.prepare("INSERT INTO steps VALUES (10, 23, 3, ?, ?)").run(
				makeCkptPayload(summaryText),
				makeUsageMeta(5_170, 508_830, 5_700),
			);
			db.prepare("INSERT INTO steps VALUES (12, 23, 5, ?, ?)").run(
				makeCkptPayload("FAILED_CHECKPOINT_SHOULD_IGNORE"),
				makeUsageMeta(1_000, 1_000, 100),
			);
			db.close();

			assert.equal(await readCurrentMaxSqliteCheckpointStepIdx(cfg, sid), 10);
			const latest = await readLatestSqliteCheckpointStep(cfg, sid, -1);
			assert.ok(latest);
			assert.equal(latest.stepIdx, 10);
			assert.equal(latest.summary, summaryText);
			assert.equal(latest.triggerPromptTokens, 514_000);
			assert.equal(await readLatestSqliteCheckpointStep(cfg, sid, 10), undefined);
			assert.equal(await readSqliteCheckpointSummaryAtStep(cfg, sid, 10), summaryText);
			assert.equal(await readSqliteCheckpointSummaryAtStep(cfg, sid, 12), undefined);

			// 验证分支锚点查找跨 mountDigest / toolMode 依然可以命中有效 backendCheckpoint
			const u1: UserMessage = { role: "user", content: "old msg 1", timestamp: 1 };
			const a1: AssistantMessage = {
				role: "assistant",
				content: [{ type: "text", text: "old reply 1" }],
				api: "antigravity-acp",
				provider: "antigravity",
				model: "gemini-4-hydrogen",
				usage: convertAcpUsageToPiUsage(),
				stopReason: "stop",
				timestamp: 2,
			};
			const u2: UserMessage = { role: "user", content: "post checkpoint msg", timestamp: 3 };
			const branchEntries: SessionEntry[] = [
				{
					type: "custom",
					id: "c1",
					parentId: null,
					timestamp: "2026-12-06T00:00:00Z",
					customType: AGY_SESSION_ANCHOR_CUSTOM_TYPE,
					data: {
						version: 1,
						agySessionId: sid,
						toolMode: "agy-tools",
						transcriptDigest: computeTranscriptDigest([u1, a1]),
						messageCount: 2,
						mountDigest: "old-mount-digest",
						toolsDigest: "",
						backendCheckpoint: {
							stepIdx: 10,
							messageCount: 2,
							transcriptDigest: computeTranscriptDigest([u1, a1]),
						},
					},
				},
			];
			const foundCkpt = findLatestBackendCheckpointForHistory({
				branchEntries,
				priorMessages: [u1, a1, u2],
				config: cfg,
			});
			assert.ok(foundCkpt);
			assert.equal(foundCkpt.agySessionId, sid);
			assert.equal(foundCkpt.checkpoint.stepIdx, 10);
			assert.equal(foundCkpt.checkpoint.messageCount, 2);

			// 验证 priorSummary 注入（即使仅剩末尾新用户消息也进入 <conversation-checkpoint>）
			const summaryOnlyPlan = buildFreshReplayPlan({
				visibleMessages: [u2],
				priorSummary: { text: summaryText, coveredMessageCount: 2 },
				maxContextWindowTokens: 512_000,
			});
			assert.equal(summaryOnlyPlan.preloadedTurns.length, 0);
			const summaryOnlyJoined = summaryOnlyPlan.finalPromptBlocks
				.map((b) => (b.type === "text" ? b.text : ""))
				.join("\n");
			assert.ok(summaryOnlyJoined.includes("RESUMING MY OWN TASK"));
			assert.ok(summaryOnlyJoined.includes("post checkpoint msg"));

			// 验证小窗口模型（如 gpt-oss-120b-medium 80k）与显式 maxTotalHistoryTokens 双向严守预算，不再虚抬至 200k*60%=120k
			const mediumHistory: (UserMessage | AssistantMessage)[] = [];
			for (let i = 0; i < 30; i++) {
				mediumHistory.push({
					role: "user",
					content: `SMALL_WIN_TURN_${i}: ${"a1b2c3d4 ".repeat(400)}`,
					timestamp: i * 2 + 1,
				});
				mediumHistory.push({
					...a1,
					content: [{ type: "text", text: `SMALL_WIN_REPLY_${i}: ${"x9y8z7w6 ".repeat(400)}` }],
					timestamp: i * 2 + 2,
				});
			}
			const smallWinPlan = buildFreshReplayPlan({
				visibleMessages: [...mediumHistory, { role: "user", content: "TAIL_Q", timestamp: 999 }],
				maxContextWindowTokens: 80_000,
			});
			const smallWinPreloadTokens = smallWinPlan.preloadedTurns.reduce(
				(sum, t) => sum + estimateStepTokens(t.userText),
				0,
			);
			assert.ok(
				smallWinPreloadTokens <= 54_000,
				`80k 模型多步预注入历史应严守 ~48k 预算内，实际估算=${smallWinPreloadTokens}`,
			);
			assert.ok(smallWinPlan.omittedMessageCount > 0, "超出 80k 窗口 60% 预算的早期历史必须省略");

			const tightForkPlan = buildFreshReplayPlan({
				visibleMessages: [...mediumHistory.slice(-10), { role: "user", content: "FORK_TAIL", timestamp: 999 }],
				maxContextWindowTokens: 512_000,
				maxTotalHistoryTokens: 10_000,
			});
			assert.equal(tightForkPlan.preloadedTurns.length, 0, "显式 10k 预算在单步容量内无需 SQLite 预注入");
			const tightMeasured = measurePromptBlocksSize(tightForkPlan.finalPromptBlocks);
			assert.ok(tightMeasured.tokens <= 12_000, `单步分支应严格遵守显式 maxTotalHistoryTokens，实际=${tightMeasured.tokens}`);
		} finally {
			fs.rmSync(tmpRoot, { recursive: true, force: true });
		}
	});
});
