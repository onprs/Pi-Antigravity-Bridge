import * as crypto from "node:crypto";
import * as fs from "node:fs";
import * as path from "node:path";
import type {
	AssistantMessage,
	ImageContent,
	ToolResultMessage,
	UserMessage,
} from "@earendil-works/pi-ai";
import type { CustomEntry, SessionEntry } from "@earendil-works/pi-coding-agent";
import {
	type BridgeConfig,
	type ToolMode,
	resolveAgyConversationsDir,
} from "../config.ts";
import {
	computeStrictCompactionDigest,
	computeTranscriptDigest,
	type PreloadedSqliteTurn,
} from "./reconcile.ts";

export const AGY_SESSION_ANCHOR_CUSTOM_TYPE = "antigravity-acp-state";

export interface SqliteDbCheckpoint {
	steps: number;
	generations: number;
	executions: number;
	fingerprint: string;
}

export interface BackendCheckpointAnchor {
	/** 本地 SQLite `steps` 表中该次 `step_type = 23` CHECKPOINT 步的 `idx` */
	stepIdx: number;
	/** 该次 Checkpointer 触发时已总结覆盖的 Pi 可见消息数量（即 `[0, messageCount)`） */
	messageCount: number;
	/** `[0, messageCount)` 前缀消息的结构摘要，用于跨分支与重启校验 */
	transcriptDigest: string;
	/** 可选：`[0, messageCount)` 前缀消息的严格全内容摘要（含工具正文、图片哈希与会话身份，供破坏性压缩边界校验） */
	strictDigest?: string;
	/** 可选：该检查点是否已经完整通过前序连续性与步落盘正向证明，可供破坏性自动压缩与路径 3 重建截断历史前缀（P0-A） */
	provenForAutoCompact?: boolean;
}

export interface VerifiedStepBoundaryAnchor {
	/** SQLite 中已严格验证落盘的已完成生成步索引 */
	maxStepIdx: number;
	/** 该步号严格证明覆盖的 Pi 可见消息前缀数量 */
	messageCount: number;
	/** 对应前缀的标准内容摘要 */
	transcriptDigest: string;
	/** 对应前缀的严格全内容摘要（含工具正文、图片哈希与会话归属） */
	strictDigest: string;
}

export interface AgySessionAnchor {
	version: 1;
	/** 关联的 AGY ACP 会话 UUID */
	agySessionId: string;
	/** 创建该锚点时的工具主控模式 */
	toolMode: ToolMode;
	/** 模型可见对话消息序列的 SHA-256 摘要 */
	transcriptDigest: string;
	/** 模型可见消息总数 */
	messageCount: number;
	/** 原生挂载插件（AGENTS.md / Skills）状态 SHA-256 摘要 */
	mountDigest: string;
	/** 暴露给宿主的 MCP 工具表指纹 */
	toolsDigest: string;
	/** 是否为通过 `/agy sessions` 刚导入尚未经历首轮请求对齐的原始会话锚点 */
	importedRaw?: boolean;
	/** 可选：该 AGY 会话实际承载的 `pi-traffic-optimization` 归档投影指纹 */
	projectionDigest?: string;
	/** 可选：该 AGY 会话实际承载的 `pi-traffic-optimization` 归档占位符总数 */
	projectedCount?: number;
	/** 可选：该锚点落盘时后端已使用的上下文 token 水位（供恢复时评估是否因归档投影重建及扣减分叉预算） */
	usedTokens?: number;
	/** 可选：后端 AGY 原生 Checkpointer 最近一次触发边界（供被迫重建时复用摘要，防止倒灌压缩前旧历史） */
	backendCheckpoint?: BackendCheckpointAnchor;
	/** 可选：已严格证明落盘到 SQLite 的真实历史覆盖边界（与已同步消息数严格分离，恢复时绝不臆造覆盖证明） */
	verifiedStepBoundary?: VerifiedStepBoundaryAnchor;
	/** 可选：已通过 `session_before_compact` 同步落盘至 Pi 的最近一次后端 Checkpointer `stepIdx`，跨重启防重复复用旧摘要 */
	lastSyncedToPiCheckpointStepIdx?: number;
	/** 可选的本地 SQLite 会话数据库检查点水位 */
	dbCheckpoint?: SqliteDbCheckpoint;
}

export type AnchorMatchResult =
	| {
			kind: "exact";
			anchor: AgySessionAnchor;
	  }
	| {
			kind: "forkable";
			anchor: AgySessionAnchor;
	  }
	| {
			kind: "none";
	  };

export function hasLocalConversationDb(config: BridgeConfig, agySessionId: string): boolean {
	if (!agySessionId) return false;
	const dbPath = path.join(resolveAgyConversationsDir(config), `${agySessionId}.db`);
	return fs.existsSync(dbPath);
}

/**
 * 沿当前会话树分支（`sessionManager.getBranch()`）回溯匹配最优历史锚点。
 *
 * `priorMessages` 为本轮新增用户输入之前的历史可见消息序列：
 * - 若某个锚点的 `messageCount === priorMessages.length` 且摘要、工具模式与系统提示词一致，可直接走 `session/resume`；
 * - 若锚点命中更早的 `priorMessages.slice(0, k)` 前缀且具备 `dbCheckpoint`，可尝试只读 SQLite 快照分叉恢复。
 */
export function findBranchAnchorForHistory(options: {
	branchEntries: readonly SessionEntry[];
	priorMessages: readonly (UserMessage | AssistantMessage | ToolResultMessage)[];
	toolMode: ToolMode;
	mountDigest: string;
	config: BridgeConfig;
}): AnchorMatchResult {
	const { branchEntries, priorMessages, toolMode, mountDigest, config } = options;
	if (branchEntries.length === 0) {
		return { kind: "none" };
	}

	const fullPriorDigest = computeTranscriptDigest(priorMessages);
	let bestForkCandidate: AgySessionAnchor | undefined;

	// 从分支叶子向根节点逆序查找最近的合法锚点
	for (let i = branchEntries.length - 1; i >= 0; i--) {
		const entry = branchEntries[i];
		if (entry.type !== "custom") continue;
		const custom = entry as CustomEntry<AgySessionAnchor>;
		if (custom.customType !== AGY_SESSION_ANCHOR_CUSTOM_TYPE || !custom.data) continue;

		const anchor = custom.data;
		if (anchor.version !== 1 || !anchor.agySessionId) continue;
		if (anchor.toolMode !== toolMode) continue;
		if (!anchor.importedRaw && anchor.mountDigest !== mountDigest) continue;
		if (!hasLocalConversationDb(config, anchor.agySessionId)) continue;

		if (
			anchor.messageCount === priorMessages.length &&
			anchor.transcriptDigest === fullPriorDigest
		) {
			return { kind: "exact", anchor };
		}

		if (
			!bestForkCandidate &&
			config.enableSqliteFork &&
			anchor.dbCheckpoint &&
			anchor.messageCount > 0 &&
			anchor.messageCount < priorMessages.length
		) {
			const sliceDigest = computeTranscriptDigest(priorMessages.slice(0, anchor.messageCount));
			if (sliceDigest === anchor.transcriptDigest) {
				bestForkCandidate = anchor;
			}
		}
	}

	if (bestForkCandidate) {
		return { kind: "forkable", anchor: bestForkCandidate };
	}

	return { kind: "none" };
}

/**
 * 沿会话分支查找最近一条已落盘且前缀与当前 `priorMessages` 完全匹配的后端 Checkpointer 边界。
 * 跨 `mountDigest` / `toolMode` 变更同样有效（摘要仅依赖历史对话语义），供重建会话时复用原生压缩摘要，避免倒灌旧历史。
 */
export function findLatestBackendCheckpointForHistory(options: {
	branchEntries: readonly SessionEntry[];
	priorMessages: readonly (UserMessage | AssistantMessage | ToolResultMessage)[];
	config: BridgeConfig;
}): { agySessionId: string; checkpoint: BackendCheckpointAnchor } | undefined {
	const { branchEntries, priorMessages, config } = options;
	if (branchEntries.length === 0 || priorMessages.length === 0) {
		return undefined;
	}

	let best: { agySessionId: string; checkpoint: BackendCheckpointAnchor } | undefined;

	for (let i = branchEntries.length - 1; i >= 0; i--) {
		const entry = branchEntries[i];
		if (entry.type !== "custom") continue;
		const custom = entry as CustomEntry<AgySessionAnchor>;
		if (custom.customType !== AGY_SESSION_ANCHOR_CUSTOM_TYPE || !custom.data) continue;

		const anchor = custom.data;
		const ckpt = anchor.backendCheckpoint;
		if (anchor.version !== 1 || !anchor.agySessionId || !ckpt) continue;
		if (ckpt.stepIdx < 0 || ckpt.messageCount <= 0 || ckpt.messageCount > priorMessages.length) {
			continue;
		}
		if (best && ckpt.messageCount <= best.checkpoint.messageCount) {
			continue;
		}
		if (!hasLocalConversationDb(config, anchor.agySessionId)) continue;
		// P0-2 / P0-A：路径 3 重建会截断丢弃 [0, messageCount) 历史前缀，必须同时具备严格全内容摘要与
		// `provenForAutoCompact === true` 正向覆盖证明；缺失任一项或为 false 的锚点一律保守跳过改走常规重放。
		if (!ckpt.strictDigest || ckpt.provenForAutoCompact !== true) continue;

		const prefixSlice = priorMessages.slice(0, ckpt.messageCount);
		const sliceDigest = computeTranscriptDigest(prefixSlice);
		if (
			sliceDigest === ckpt.transcriptDigest &&
			computeStrictCompactionDigest(prefixSlice) === ckpt.strictDigest
		) {
			best = { agySessionId: anchor.agySessionId, checkpoint: ckpt };
		}
	}

	return best;
}

type NodeSqliteModule = typeof import("node:sqlite");
let cachedSqliteMod: NodeSqliteModule | null | undefined;

export async function loadNodeSqlite(): Promise<NodeSqliteModule | undefined> {
	if (cachedSqliteMod !== undefined) {
		return cachedSqliteMod ?? undefined;
	}
	try {
		cachedSqliteMod = await import("node:sqlite");
		return cachedSqliteMod;
	} catch {
		cachedSqliteMod = null;
		return undefined;
	}
}

/** 打开 SQLite 连接并设置 `busy_timeout`，缓解 Windows WAL 并发读写下的瞬时 `SQLITE_BUSY` 锁冲突 */
function openSqliteWithTimeout(
	sqlite: NodeSqliteModule,
	dbPath: string,
	readOnly: boolean,
	busyTimeoutMs = 1_500,
): import("node:sqlite").DatabaseSync {
	const db = readOnly
		? new sqlite.DatabaseSync(dbPath, { readOnly: true })
		: new sqlite.DatabaseSync(dbPath);
	try {
		db.exec(`PRAGMA busy_timeout = ${Math.max(0, Math.floor(busyTimeoutMs))}`);
	} catch {
		// 忽略只读连接或特殊环境下 PRAGMA 不可用异常
	}
	return db;
}

const REQUIRED_TABLES = [
	"trajectory_meta",
	"steps",
	"gen_metadata",
	"executor_metadata",
	"parent_references",
] as const;

function computeStepsPrefixFingerprint(
	db: import("node:sqlite").DatabaseSync,
	limitSteps: number,
): string {
	const rows = db
		.prepare(
			"SELECT idx, step_type, status, COALESCE(length(step_payload), 0) AS plen FROM steps WHERE idx < ? ORDER BY idx ASC",
		)
		.all(limitSteps) as Array<{ idx: number; step_type: number; status: number; plen: number }>;

	const hash = crypto.createHash("sha256");
	for (const row of rows) {
		hash.update(`${row.idx}:${row.step_type}:${row.status}:${row.plen};`);
	}
	return hash.digest("hex").slice(0, 32);
}

function verifyRequiredTables(db: import("node:sqlite").DatabaseSync): boolean {
	const rows = db
		.prepare("SELECT name FROM sqlite_master WHERE type = 'table'")
		.all() as Array<{ name: string }>;
	const names = new Set(rows.map((r) => r.name));
	return REQUIRED_TABLES.every((req) => names.has(req));
}

/** 新会话返回成功时，只读检查已落地的轨迹库是否缺少必需表。 */
export async function hasIncompleteSqliteConversationSchema(
	config: BridgeConfig,
	agySessionId: string,
): Promise<boolean> {
	if (!hasLocalConversationDb(config, agySessionId)) return false;
	const sqlite = await loadNodeSqlite();
	if (!sqlite) return false;
	const dbPath = path.join(resolveAgyConversationsDir(config), `${agySessionId}.db`);
	let db: import("node:sqlite").DatabaseSync | undefined;
	try {
		db = openSqliteWithTimeout(sqlite, dbPath, true, 0);
		return !verifyRequiredTables(db);
	} catch {
		return false;
	} finally {
		db?.close();
	}
}

export interface SqliteGenerationUsage {
	stepIdx: number;
	inputTokens: number;
	outputTokens: number;
	cacheWriteTokens: number;
	cacheReadTokens: number;
	thoughtTokens?: number;
	/** 该次 `PLANNER_RESPONSE` 内含的工具调用总数（用于多工具分步执行时的精确守恒分摊） */
	plannedToolCalls?: number;
}

export interface SqlitePostCheckpointStepsSummary {
	/** 检查点之后存在的 `USER_INPUT`（`step_type = 14`）步数 */
	userInputs: number;
	/** 检查点之后存在的 `PLANNER_RESPONSE`（`step_type = 15`）步数 */
	plannerResponses: number;
	/** 检查点之后存在的原生工具执行（`step_type = 132`）步数 */
	toolSteps: number;
	/** 检查点之后存在的其他非检查点步骤数 */
	otherSteps: number;
	/** 检查点之后的总步数 */
	totalSteps: number;
}

export interface ExpectedUserInputItem {
	/** 规范化后的完整用户文本片段列表（空数组表示纯图片输入） */
	textParts: readonly string[];
	/** 本条用户消息附带图片的 SHA-256 十六进制哈希列表 */
	imageHashes: readonly string[];
}

export interface ExpectedToolResultItem {
	/** 工具调用唯一 ID */
	toolCallId: string;
	/** 可选：预期工具名称（供 `agy_mcp_*` 在 `step_type = 132` 回退时核验 `mcp_pi_tools_<toolName>` 归属） */
	toolName?: string;
	/** 规范化后的完整工具结果正文（用于精确全等匹配，杜绝占位符与子串绕过） */
	fullText?: string;
	/** 可选：工具结果内全部图片原始解码字节的 SHA-256 十六进制哈希列表（保持多重集频次） */
	imageHashes?: readonly string[];
}

export interface ExpectedStepInputEvidence {
	/** 本步相比前置已同步前缀全部新增的用户消息（按发送顺序完整列出） */
	userMessages: readonly ExpectedUserInputItem[];
	/** 本步相比前置已同步前缀全部新增的工具结果消息（按发送顺序完整列出） */
	toolResults: readonly ExpectedToolResultItem[];
	/** 本步新增切片中是否出现意外消息角色（如未预期 assistant），出现时保守拒绝路径 B */
	hasUnexpectedRoles: boolean;
}

export interface SqliteCheckpointStepInfo {
	stepIdx: number;
	summary?: string;
	/** 该次 Checkpointer 压缩调用本身的提示词总量（input + cacheRead + cacheWrite），反映实际触发水位 */
	triggerPromptTokens?: number;
	/** 该检查点步之前已落盘的最大非-CHECKPOINT 步索引（不存在时为 `-1`），用于正向证明本步输入已在该检查点前落盘 */
	latestNonCheckpointStepBeforeIdx?: number;
	/** 该检查点步之后在 SQLite 中已落盘的步骤分布，用于证明该检查点之后是否已发生新一轮对话 */
	stepsAfterCheckpoint?: SqlitePostCheckpointStepsSummary;
}

export interface SqliteCheckpointStepStatusInfo extends SqliteCheckpointStepInfo {
	/** 该步是否已完成（`status === 3`） */
	completed: boolean;
	/** 该步是否仍在后端执行中（`status === 1 || status === 2`） */
	inProgress: boolean;
	/** 本地数据库存在但本次读取因锁冲突/IO 异常失败（状态不确定，绝不能误判为“无新检查点”） */
	readError?: boolean;
}

export interface SqliteNativeToolResult {
	text?: string;
	images?: ImageContent[];
}

export interface SqliteUpstreamImageSnapshot {
	image_hash: string;
	mime_type: string;
	decoded_bytes: number;
	base64_bytes: number;
	image_payload_bytes: number;
	source_type: string;
	tool_name: string;
}

export interface SqliteUpstreamToolResultSnapshot {
	tool_name: string;
	text_bytes: number;
	image_bytes: number;
}

/**
 * 从 `agy` 本地只读 SQLite `gen_metadata` 最新代次还原的完整上游发包分类统计。
 * 反映 `agy` 实际向远端模型接口发送的全量上下文（含历史消息、工具声明、内联图片与不透明思考签名）。
 */
export interface SqliteUpstreamRequestSnapshot {
	genIdx: number;
	total_payload_bytes: number;
	json_payload_bytes: number;
	system_bytes: number;
	user_text_bytes: number;
	assistant_text_bytes: number;
	tool_call_bytes: number;
	tool_result_bytes: number;
	image_payload_bytes: number;
	image_decoded_bytes: number;
	tool_schema_bytes: number;
	opaque_reasoning_bytes: number;
	other_bytes: number;
	text_content_utf8_bytes: number;
	image_count: number;
	images: SqliteUpstreamImageSnapshot[];
	results: SqliteUpstreamToolResultSnapshot[];
}

export interface SqliteUpstreamQueryResult {
	snapshots: SqliteUpstreamRequestSnapshot[];
	maxGenIdx: number;
}

function readProtobufVarint(buf: Uint8Array, offset: number): [number, number] | undefined {
	let result = 0;
	let shift = 0;
	let pos = offset;
	while (pos < buf.length) {
		const byte = buf[pos++];
		result += (byte & 0x7f) * 2 ** shift;
		if ((byte & 0x80) === 0) {
			return [result, pos];
		}
		shift += 7;
		if (shift > 53) return undefined;
	}
	return undefined;
}

/**
 * 解析 AGY `steps.metadata`（`step_type = 15` 即 `PLANNER_RESPONSE`）字段 9 中的上游 API 真实单步 Token 明细。
 * 体积仅约 390 字节，在 Gemini 与 Claude 模型上均统一编码：
 * - field 2: uncached inputTokens
 * - field 3: total outputTokens（含思考，等于 field 9 + field 10）
 * - field 4: cachedWriteTokens（可选）
 * - field 5: cachedReadTokens（可选）
 * - field 9: thoughtTokens（思考 Token，可选）
 * - field 10: responseTokens（正文与工具调用 Token，可选）
 */
export function parseStepMetadataGenerationUsage(
	metadata: Uint8Array,
	stepIdx: number,
): SqliteGenerationUsage | undefined {
	let pos = 0;
	while (pos < metadata.length) {
		const tagRes = readProtobufVarint(metadata, pos);
		if (!tagRes) return undefined;
		const [tag, nextPos] = tagRes;
		pos = nextPos;
		const fieldNo = Math.floor(tag / 8);
		const wireType = tag & 7;
		if (fieldNo <= 0) return undefined;

		if (wireType === 0) {
			const valRes = readProtobufVarint(metadata, pos);
			if (!valRes) return undefined;
			pos = valRes[1];
		} else if (wireType === 2) {
			const lenRes = readProtobufVarint(metadata, pos);
			if (!lenRes) return undefined;
			const [len, subStart] = lenRes;
			const subEnd = subStart + len;
			if (subEnd > metadata.length) return undefined;
			if (fieldNo === 9) {
				const sub = metadata.subarray(subStart, subEnd);
				let k = 0;
				const fields = new Map<number, number>();
				while (k < sub.length) {
					const innerTag = readProtobufVarint(sub, k);
					if (!innerTag) break;
					k = innerTag[1];
					const innerFn = Math.floor(innerTag[0] / 8);
					const innerWt = innerTag[0] & 7;
					if (innerWt === 0) {
						const v = readProtobufVarint(sub, k);
						if (!v) break;
						k = v[1];
						fields.set(innerFn, v[0]);
					} else if (innerWt === 2) {
						const l = readProtobufVarint(sub, k);
						if (!l || l[1] + l[0] > sub.length) break;
						k = l[1] + l[0];
					} else if (innerWt === 5) {
						k += 4;
					} else if (innerWt === 1) {
						k += 8;
					} else {
						break;
					}
				}
				const inputTokens = fields.get(2) ?? 0;
				const rawOutput = fields.get(3) ?? 0;
				const cacheWriteTokens = fields.get(4) ?? 0;
				const cacheReadTokens = fields.get(5) ?? 0;
				const thoughtTokens = fields.get(9);
				if (inputTokens + rawOutput + cacheWriteTokens + cacheReadTokens > 0) {
					return {
						stepIdx,
						inputTokens,
						outputTokens:
							thoughtTokens !== undefined ? Math.max(rawOutput, thoughtTokens) : rawOutput,
						cacheWriteTokens,
						cacheReadTokens,
						thoughtTokens,
					};
				}
			}
			pos = subEnd;
		} else if (wireType === 5) {
			pos += 4;
		} else if (wireType === 1) {
			pos += 8;
		} else {
			return undefined;
		}
	}
	return undefined;
}

/**
 * 解析 `steps.step_payload`（`step_type = 15`）字段 20（`PlannerResponse`）中子字段 7（`repeated ToolCall`）的数量。
 * 在 Gemini 与 Claude 模型上均统一编码，用于在单次生成拆出多个顺序工具步时按整数守恒分摊 Token，避免后续子步出现 0 提示词导致 UI 缓存命中率消失。
 */
export function parseStepPayloadPlannedToolCount(stepPayload: Uint8Array): number {
	let pos = 0;
	while (pos < stepPayload.length) {
		const tagRes = readProtobufVarint(stepPayload, pos);
		if (!tagRes) return 0;
		pos = tagRes[1];
		const fieldNo = Math.floor(tagRes[0] / 8);
		const wireType = tagRes[0] & 7;
		if (fieldNo <= 0) return 0;

		if (wireType === 0) {
			const v = readProtobufVarint(stepPayload, pos);
			if (!v) return 0;
			pos = v[1];
		} else if (wireType === 2) {
			const lenRes = readProtobufVarint(stepPayload, pos);
			if (!lenRes) return 0;
			const [len, subStart] = lenRes;
			const subEnd = subStart + len;
			if (subEnd > stepPayload.length) return 0;
			if (fieldNo === 20) {
				const sub = stepPayload.subarray(subStart, subEnd);
				let k = 0;
				let count = 0;
				while (k < sub.length) {
					const innerTag = readProtobufVarint(sub, k);
					if (!innerTag) break;
					k = innerTag[1];
					const innerFn = Math.floor(innerTag[0] / 8);
					const innerWt = innerTag[0] & 7;
					if (innerWt === 0) {
						const v = readProtobufVarint(sub, k);
						if (!v) break;
						k = v[1];
					} else if (innerWt === 2) {
						const l = readProtobufVarint(sub, k);
						if (!l || l[1] + l[0] > sub.length) break;
						if (innerFn === 7) {
							count++;
						}
						k = l[1] + l[0];
					} else if (innerWt === 5) {
						k += 4;
					} else if (innerWt === 1) {
						k += 8;
					} else {
						break;
					}
				}
				return count;
			}
			pos = subEnd;
		} else if (wireType === 5) {
			pos += 4;
		} else if (wireType === 1) {
			pos += 8;
		} else {
			return 0;
		}
	}
	return 0;
}

/** 读取指定会话当前 `steps` 表的最大 `idx`（新建会话尚无记录时返回 `-1`），用于在 `session/resume` 时定位起始水位 */
export async function readCurrentMaxSqliteStepIdx(
	config: BridgeConfig,
	agySessionId: string,
): Promise<number> {
	if (!agySessionId) return -1;
	const dbPath = path.join(resolveAgyConversationsDir(config), `${agySessionId}.db`);
	if (!fs.existsSync(dbPath)) return -1;
	const sqlite = await loadNodeSqlite();
	if (!sqlite) return -1;

	let db: import("node:sqlite").DatabaseSync | undefined;
	try {
		db = openSqliteWithTimeout(sqlite, dbPath, true);
		const row = db
			.prepare("SELECT COALESCE(MAX(idx), -1) AS maxIdx FROM steps")
			.get() as { maxIdx: number } | undefined;
		return typeof row?.maxIdx === "number" ? row.maxIdx : -1;
	} catch {
		return -1;
	} finally {
		try {
			db?.close();
		} catch {
			// 忽略
		}
	}
}

/**
 * 以只读方式读取指定水位之后新产生的全部 `PLANNER_RESPONSE`（`step_type = 15`）逐次生成统计。
 * 若本地库不存在或跨版本字段变化则返回空数组，由调用方平滑回退至 ACP 窗口统计。
 */
export async function readSqliteGenerationUsagesSince(
	config: BridgeConfig,
	agySessionId: string,
	afterStepIdx: number,
): Promise<SqliteGenerationUsage[]> {
	if (!agySessionId) return [];
	const dbPath = path.join(resolveAgyConversationsDir(config), `${agySessionId}.db`);
	if (!fs.existsSync(dbPath)) return [];
	const sqlite = await loadNodeSqlite();
	if (!sqlite) return [];

	let db: import("node:sqlite").DatabaseSync | undefined;
	try {
		db = openSqliteWithTimeout(sqlite, dbPath, true);
		const rows = db
			.prepare(
				"SELECT idx, metadata, step_payload FROM steps WHERE step_type = 15 AND status NOT IN (4, 5, 6, 7, 8, 12) AND idx > ? AND metadata IS NOT NULL ORDER BY idx ASC",
			)
			.all(afterStepIdx) as Array<{
			idx: number;
			metadata: Uint8Array;
			step_payload?: Uint8Array | null;
		}>;

		const parsed: SqliteGenerationUsage[] = [];
		for (const row of rows) {
			if (row.metadata && row.metadata.byteLength > 0) {
				const u = parseStepMetadataGenerationUsage(row.metadata, row.idx);
				if (u) {
					if (row.step_payload && row.step_payload.byteLength > 0) {
						const toolCount = parseStepPayloadPlannedToolCount(row.step_payload);
						if (toolCount > 0) {
							u.plannedToolCalls = toolCount;
						}
					}
					parsed.push(u);
				}
			}
		}
		return parsed;
	} catch {
		return [];
	} finally {
		try {
			db?.close();
		} catch {
			// 忽略
		}
	}
}

/**
 * 在末步 `prompt_done` 到达时带短退避重试读取最新 SQLite `PLANNER_RESPONSE` 统计，
 * 兜底应对 `agy` WAL 异步落盘略晚于 JSON-RPC 回包的边界竞态。
 */
export async function readSqliteGenerationUsagesSinceWithRetry(
	config: BridgeConfig,
	agySessionId: string,
	afterStepIdx: number,
	retryDelaysMs: readonly number[] = [25, 50],
): Promise<SqliteGenerationUsage[]> {
	const first = await readSqliteGenerationUsagesSince(config, agySessionId, afterStepIdx);
	if (first.length > 0 || !hasLocalConversationDb(config, agySessionId)) {
		return first;
	}
	for (const delay of retryDelaysMs) {
		await new Promise((r) => setTimeout(r, delay));
		const next = await readSqliteGenerationUsagesSince(config, agySessionId, afterStepIdx);
		if (next.length > 0) {
			return next;
		}
	}
	return [];
}

/**
 * 解析 AGY `steps.step_payload`（`step_type = 23` 即 `CHECKPOINT`）中嵌套的原生压缩摘要文本。
 * 结构：`CortexStep.field 30 (CortexStepCheckpoint)` -> `field 5 (summary)`。
 */
export function parseCheckpointStepSummary(stepPayload: Uint8Array): string | undefined {
	if (!stepPayload || stepPayload.byteLength === 0) return undefined;
	const topFields = parseRawProtobufFields(stepPayload);
	const ckptField = topFields.find((f) => f.field === 30 && f.sub && f.sub.byteLength > 0);
	if (!ckptField?.sub) return undefined;
	const ckptInner = parseRawProtobufFields(ckptField.sub);
	const summaryField = ckptInner.find((f) => f.field === 5 && f.sub && f.sub.byteLength > 0);
	if (!summaryField?.sub) return undefined;
	const text = utf8Decoder.decode(summaryField.sub).trim();
	return text.length > 0 ? text : undefined;
}

/** 读取指定会话当前已落盘的最大 `step_type = 23`（CHECKPOINT）步索引，不存在时返回 `-1` */
export async function readCurrentMaxSqliteCheckpointStepIdx(
	config: BridgeConfig,
	agySessionId: string,
): Promise<number> {
	if (!agySessionId) return -1;
	const dbPath = path.join(resolveAgyConversationsDir(config), `${agySessionId}.db`);
	if (!fs.existsSync(dbPath)) return -1;
	const sqlite = await loadNodeSqlite();
	if (!sqlite) return -1;

	let db: import("node:sqlite").DatabaseSync | undefined;
	try {
		db = openSqliteWithTimeout(sqlite, dbPath, true, 300);
		const row = db
			.prepare(
				"SELECT COALESCE(MAX(idx), -1) AS maxIdx FROM steps WHERE step_type = 23 AND status = 3",
			)
			.get() as { maxIdx: number } | undefined;
		return typeof row?.maxIdx === "number" ? row.maxIdx : -1;
	} catch {
		return -1;
	} finally {
		try {
			db?.close();
		} catch {
			// 忽略
		}
	}
}

/**
 * 核验指定会话在严格区间 `(afterStepIdx, upperExclusiveStepIdx)` 内是否存在已完成的 `USER_INPUT`（`step_type = 14, status = 3`）步。
 * 供路径 2/3 重建会话首轮重放落盘后校验回复归属并建立新基线边界（P1-1）。
 */
export async function hasPersistedReplayUserStepBetween(
	config: BridgeConfig,
	agySessionId: string,
	afterStepIdx: number,
	upperExclusiveStepIdx: number,
): Promise<boolean> {
	if (!agySessionId || upperExclusiveStepIdx <= afterStepIdx + 1) return false;
	const dbPath = path.join(resolveAgyConversationsDir(config), `${agySessionId}.db`);
	if (!fs.existsSync(dbPath)) return false;
	const sqlite = await loadNodeSqlite();
	if (!sqlite) return false;

	let db: import("node:sqlite").DatabaseSync | undefined;
	try {
		db = openSqliteWithTimeout(sqlite, dbPath, true, 300);
		const row = db
			.prepare(
				`SELECT 1 AS ok FROM steps
				WHERE idx > ? AND idx < ? AND step_type = 14 AND status = 3
					AND step_payload IS NOT NULL AND length(step_payload) > 0
				LIMIT 1`,
			)
			.get(afterStepIdx, upperExclusiveStepIdx) as { ok?: number } | undefined;
		return row?.ok === 1;
	} catch {
		return false;
	} finally {
		try {
			db?.close();
		} catch {
			// 忽略
		}
	}
}

/** 读取指定会话当前已落盘的最大已完成 `PLANNER_RESPONSE`（`step_type = 15, status = 3`）步索引，不存在时返回 `-1` */
export async function readCurrentMaxSqlitePlannerStepIdx(
	config: BridgeConfig,
	agySessionId: string,
): Promise<number> {
	if (!agySessionId) return -1;
	const dbPath = path.join(resolveAgyConversationsDir(config), `${agySessionId}.db`);
	if (!fs.existsSync(dbPath)) return -1;
	const sqlite = await loadNodeSqlite();
	if (!sqlite) return -1;

	let db: import("node:sqlite").DatabaseSync | undefined;
	try {
		db = openSqliteWithTimeout(sqlite, dbPath, true, 300);
		const row = db
			.prepare(
				"SELECT COALESCE(MAX(idx), -1) AS maxIdx FROM steps WHERE step_type = 15 AND status = 3",
			)
			.get() as { maxIdx: number } | undefined;
		return typeof row?.maxIdx === "number" ? row.maxIdx : -1;
	} catch {
		return -1;
	} finally {
		try {
			db?.close();
		} catch {
			// 忽略
		}
	}
}

function normalizeStepVerificationText(raw: string): string {
	return raw.replace(/\r\n/g, "\n").trim();
}

function stripOptionalLeadingWorkspaceContext(text: string): string {
	const normalized = normalizeStepVerificationText(text);
	const stripped = normalized.replace(/^<workspace_context>[\s\S]*?<\/workspace_context>\s*/, "");
	return stripped.trim();
}

export interface ParsedUserInputStepPayload {
	/** 规范化后的独立候选全文列表（`f19.f2` 与拼接的 `f19.f3[].f1` 分开保存，不重复拼接） */
	candidateTexts: string[];
	/** `f19.f9[].f2` 图片原始字节的 SHA-256 十六进制哈希列表（保持多重集频次） */
	imageHashes: string[];
}

/**
 * 解析 AGY `USER_INPUT`（`step_type = 14`）Protobuf 载荷中的完整用户输入文本与媒体图片 SHA-256 哈希。
 * 结构：`CortexStep.field 19 (userInput)` -> `field 2 (user_response)`、`repeated field 3 (items -> field 1 text)`、
 * `repeated field 9 (media -> field 1 mimeType, field 2 rawBytes)`。
 */
export function parseUserInputStepPayload(
	stepPayload: Uint8Array,
): ParsedUserInputStepPayload | undefined {
	if (!stepPayload || stepPayload.byteLength === 0) return undefined;
	if (stepPayload.byteLength > MAX_SQLITE_NATIVE_TOOL_ROW_PAYLOAD_BYTES) return undefined;
	const topFields = parseRawProtobufFields(stepPayload);
	const f19 = topFields.find((f) => f.field === 19 && f.sub && f.sub.byteLength > 0);
	if (!f19?.sub) return undefined;
	const userFields = parseRawProtobufFields(f19.sub);
	const candidateTexts: string[] = [];
	const itemTexts: string[] = [];
	const imageHashes: string[] = [];

	for (const uf of userFields) {
		if (uf.field === 2 && uf.sub && uf.sub.byteLength > 0) {
			const txt = normalizeStepVerificationText(utf8Decoder.decode(uf.sub));
			if (txt) candidateTexts.push(txt);
		} else if (uf.field === 3 && uf.sub && uf.sub.byteLength > 0) {
			const itemFields = parseRawProtobufFields(uf.sub);
			for (const itf of itemFields) {
				if (itf.field === 1 && itf.sub && itf.sub.byteLength > 0) {
					const txt = normalizeStepVerificationText(utf8Decoder.decode(itf.sub));
					if (txt) itemTexts.push(txt);
				}
			}
		} else if (uf.field === 9 && uf.sub && uf.sub.byteLength > 0) {
			const mediaFields = parseRawProtobufFields(uf.sub);
			const dataField = mediaFields.find((m) => m.field === 2 && m.sub && m.sub.byteLength > 0);
			if (dataField?.sub) {
				imageHashes.push(crypto.createHash("sha256").update(dataField.sub).digest("hex"));
			}
		}
	}
	if (itemTexts.length > 0) {
		for (const sep of ["\n", "\n\n", ""]) {
			const joined = itemTexts.join(sep);
			if (joined && !candidateTexts.includes(joined)) {
				candidateTexts.push(joined);
			}
		}
	}
	return { candidateTexts, imageHashes };
}

/** 兼容旧导出：从 `step_type = 14` 提取主用户输入全文 */
export function parseUserInputStepText(stepPayload: Uint8Array): string | undefined {
	const parsed = parseUserInputStepPayload(stepPayload);
	return parsed?.candidateTexts[0];
}

export interface ParsedPlannerResponseStepPayload {
	/** `f20.f1` (`response`) 与 `f20.f8` (`modified_response`) 规范化候选回复正文 */
	responseTexts: string[];
	/** `f20.f7` (`repeated ToolCall`) 解析出的结构化工具调用数量 */
	toolCallCount: number;
	/** 是否包含工具调用载荷（仅由 `f20.f7` 决定，绝不将 `f20.f3` 纯 thinking 误判为工具调用） */
	hasToolOrPlanPayload: boolean;
	/** `f20.f7[].f1` 内含结构化工具调用 ID 列表，供精确归属校验 */
	toolCallIds: string[];
	/** `f20.f7[].f2` 内含结构化工具调用名称列表，供 `agy_mcp_*` 工具名校验 */
	toolCallNames: string[];
}

/**
 * 解析 AGY `PLANNER_RESPONSE`（`step_type = 15`）Protobuf 载荷，核验该生成步与本轮助手回复的归属关系（P0-1）：
 * 真实结构：`CortexStep.field 20 (plannerResponse)` -> `field 1 (response)`、`field 3 (thinking)`、
 * `repeated field 7 (ToolCall -> field 1 id, field 2 name, field 3 argsJson)`、`field 8 (modified_response)`。
 */
export function parsePlannerResponseStepPayload(
	stepPayload: Uint8Array,
): ParsedPlannerResponseStepPayload | undefined {
	if (!stepPayload || stepPayload.byteLength === 0) return undefined;
	if (stepPayload.byteLength > MAX_SQLITE_NATIVE_TOOL_ROW_PAYLOAD_BYTES) return undefined;
	const topFields = parseRawProtobufFields(stepPayload);
	const f20 = topFields.find((f) => f.field === 20 && f.sub && f.sub.byteLength > 0);
	if (!f20?.sub) return undefined;
	const plannerFields = parseRawProtobufFields(f20.sub);
	const responseTexts: string[] = [];
	const toolCallIds: string[] = [];
	const toolCallNames: string[] = [];
	let toolCallCount = 0;
	for (const pf of plannerFields) {
		if ((pf.field === 1 || pf.field === 8) && pf.sub && pf.sub.byteLength > 0) {
			const txt = normalizeStepVerificationText(utf8Decoder.decode(pf.sub));
			if (txt && !responseTexts.includes(txt)) {
				responseTexts.push(txt);
			}
		} else if (pf.field === 7 && pf.sub && pf.sub.byteLength > 0) {
			toolCallCount++;
			const tcInner = parseRawProtobufFields(pf.sub);
			const idField = tcInner.find((f) => f.field === 1 && f.sub && f.sub.byteLength > 0);
			if (idField?.sub) {
				const idStr = utf8Decoder.decode(idField.sub).trim();
				if (idStr && /^[A-Za-z0-9_.:-]+$/.test(idStr)) {
					toolCallIds.push(idStr);
				}
			}
			const nameField = tcInner.find((f) => f.field === 2 && f.sub && f.sub.byteLength > 0);
			if (nameField?.sub) {
				const nameStr = utf8Decoder.decode(nameField.sub).trim();
				if (nameStr && /^[A-Za-z0-9_.:/-]+$/.test(nameStr)) {
					toolCallNames.push(nameStr);
				}
			}
		}
		// 注：pf.field === 3 为纯 thinking 文本，严禁按子 message 解析或置为工具调用标记
	}
	return {
		responseTexts,
		toolCallCount,
		hasToolOrPlanPayload: toolCallCount > 0,
		toolCallIds,
		toolCallNames,
	};
}

function multisetContainsAll(
	available: readonly string[],
	required: readonly string[],
): boolean {
	if (required.length === 0) return true;
	const counts = new Map<string, number>();
	for (const item of available) {
		counts.set(item, (counts.get(item) ?? 0) + 1);
	}
	for (const req of required) {
		const remain = counts.get(req) ?? 0;
		if (remain <= 0) return false;
		counts.set(req, remain - 1);
	}
	return true;
}

function consumeMultisetExact(
	available: string[],
	required: readonly string[],
): boolean {
	if (required.length === 0) return true;
	if (!multisetContainsAll(available, required)) {
		return false;
	}
	for (const req of required) {
		const idx = available.indexOf(req);
		if (idx >= 0) {
			available.splice(idx, 1);
		}
	}
	return true;
}

interface ParsedXmlToolResultBlock {
	id: string;
	body: string;
	used: boolean;
}

const TOOL_RESULT_XML_OPEN_TAG_REGEX = /^<tool_result\b([^>]*)>/;
const TOOL_RESULT_XML_CLOSE_TAG = "</tool_result>";
const TOOL_RESULT_XML_ID_ATTR_REGEX = /(?:^|\s)id=(?:"([^"]*)"|'([^']*)')/;
const DEFERRED_IMAGE_NOTE_SUFFIX_REGEX =
	/\n\[Attached \d+ image\(s\) from tool "[^"]+" below\]$/;
const DEFERRED_PURE_IMAGE_BODY_REGEX =
	/^\[Attached \d+ image\(s\) from tool "[^"]+" delivered via multimodal prompt\]$/;
const DEFERRED_TRAILING_CONTINUE_NOTE_REGEX =
	/\s*(?:Please inspect the attached tool result image\(s\) above and continue\.|Please continue using the tool output\(s\) above\.)$/;

/**
 * 严格顶层解析 Bridge 发出的 `<tool_result id="...">BODY</tool_result>` 延迟/剥离投递块（P1-7）：
 * - 仅允许剥离可选前置 `<workspace_context>` 与尾随续接提示句后，整段文本恰好由若干连续顶层 `<tool_result>...</tool_result>` 组成；
 * - 拒绝含散落上下文文本、未配对标签或正文内嵌 `</tool_result><tool_result ...>` 伪造块的步（返回 `[]`）。
 */
function extractToolResultXmlBlocks(text: string): ParsedXmlToolResultBlock[] {
	const cleaned = stripOptionalLeadingWorkspaceContext(text)
		.replace(DEFERRED_TRAILING_CONTINUE_NOTE_REGEX, "")
		.trim();
	if (!cleaned.startsWith("<tool_result") || !cleaned.endsWith(TOOL_RESULT_XML_CLOSE_TAG)) {
		return [];
	}

	const blocks: ParsedXmlToolResultBlock[] = [];
	let pos = 0;
	while (pos < cleaned.length) {
		while (pos < cleaned.length && /\s/.test(cleaned[pos])) {
			pos++;
		}
		if (pos >= cleaned.length) break;
		const openMatch = TOOL_RESULT_XML_OPEN_TAG_REGEX.exec(cleaned.slice(pos));
		if (!openMatch) {
			return [];
		}
		const attrs = openMatch[1] ?? "";
		const idMatch = TOOL_RESULT_XML_ID_ATTR_REGEX.exec(attrs);
		const id = (idMatch?.[1] ?? idMatch?.[2] ?? "").trim();
		if (!id) {
			return [];
		}
		const bodyStart = pos + openMatch[0].length;
		const closeIdx = cleaned.indexOf(TOOL_RESULT_XML_CLOSE_TAG, bodyStart);
		if (closeIdx === -1) {
			return [];
		}
		const rawBody = cleaned.slice(bodyStart, closeIdx);
		// 若正文内部包含嵌套开标签，保守判定存在标签歧义/伪造风险，拒绝整步解析
		if (/<tool_result\b/i.test(rawBody)) {
			return [];
		}
		blocks.push({
			id,
			body: normalizeStepVerificationText(rawBody),
			used: false,
		});
		pos = closeIdx + TOOL_RESULT_XML_CLOSE_TAG.length;
	}
	return blocks;
}

function matchesExpectedUserTextExactly(
	parsed: ParsedUserInputStepPayload,
	expectedTextParts: readonly string[],
): boolean {
	const cleanedParts = expectedTextParts
		.map((p) => normalizeStepVerificationText(p))
		.filter((p) => p.length > 0);
	if (cleanedParts.length === 0) {
		// 纯图片消息：不得放行带无关文本的步（除非剥离 workspace_context 后为空）
		return parsed.candidateTexts.every((t) => stripOptionalLeadingWorkspaceContext(t).length === 0);
	}
	const expectedCandidates = new Set<string>([
		cleanedParts.join("\n"),
		cleanedParts.join("\n\n"),
		cleanedParts.join(""),
	]);
	for (const rawCand of parsed.candidateTexts) {
		const norm = normalizeStepVerificationText(rawCand);
		const stripped = stripOptionalLeadingWorkspaceContext(rawCand);
		if (expectedCandidates.has(norm) || expectedCandidates.has(stripped)) {
			return true;
		}
	}
	return false;
}

function matchesSingleUserInputStep(
	parsed: ParsedUserInputStepPayload,
	expectedTextParts: readonly string[],
	expectedImageHashes: readonly string[],
): boolean {
	if (!multisetContainsAll(parsed.imageHashes, expectedImageHashes)) {
		return false;
	}
	if (expectedImageHashes.length > 0 && expectedTextParts.length === 0) {
		return matchesExpectedUserTextExactly(parsed, []);
	}
	return matchesExpectedUserTextExactly(parsed, expectedTextParts);
}

const MAX_INPUT_EVIDENCE_SCAN_TOTAL_BYTES = 4 * 1024 * 1024;
const MAX_INPUT_EVIDENCE_CANDIDATES = 24;

/**
 * 核验指定 `step_type = 15`（`PLANNER_RESPONSE`）已完成步是否真实归属于本轮 `assistantMessage`（P0-1）：
 * - 同一只读事务快照 + SQL 载荷长度上限约束读取；
 * - 拒绝空载荷或缺失 `f20` 的步；
 * - 若助手消息包含非空文本正文，SQLite `f20.f1` / `f20.f8` 必须与之规范化全等（若同时含工具调用，亦须存在有效工具/规划负载）；
 * - 若助手消息为纯工具调用（`toolCall` 无文本），`f20` 必须包含有效工具/规划负载且不含无关回复文本，并在解析出原生 `toolCallIds` 时校验归属。
 */
export async function verifyPlannerStepMatchesAssistant(
	config: BridgeConfig,
	agySessionId: string,
	plannerStepIdx: number,
	assistantMessage: AssistantMessage | undefined,
): Promise<boolean> {
	if (!agySessionId || plannerStepIdx < 0 || !assistantMessage || assistantMessage.role !== "assistant") {
		return false;
	}
	const dbPath = path.join(resolveAgyConversationsDir(config), `${agySessionId}.db`);
	if (!fs.existsSync(dbPath)) return false;
	const sqlite = await loadNodeSqlite();
	if (!sqlite) return false;

	const expectedText = normalizeStepVerificationText(
		assistantMessage.content
			.filter((b): b is { type: "text"; text: string } => b.type === "text")
			.map((b) => b.text)
			.join("\n"),
	);
	const toolCallBlocks = assistantMessage.content.filter(
		(b): b is Extract<typeof b, { type: "toolCall" }> => b.type === "toolCall",
	);
	const hasToolCalls = toolCallBlocks.length > 0;
	const expectedNativeToolCallIds = toolCallBlocks
		.map((b) => b.id.trim())
		.filter((id) => id.length > 0 && !id.startsWith("agy_mcp_"));
	const expectedMcpToolNames = toolCallBlocks
		.filter((b) => b.id.trim().startsWith("agy_mcp_"))
		.map((b) => b.name.trim())
		.filter((n) => n.length > 0);

	let db: import("node:sqlite").DatabaseSync | undefined;
	let inReadTx = false;
	try {
		db = openSqliteWithTimeout(sqlite, dbPath, true, 300);
		db.exec("BEGIN DEFERRED");
		inReadTx = true;
		const row = db
			.prepare(
				`SELECT step_payload FROM steps
				WHERE idx = ? AND step_type = 15 AND status = 3
					AND step_payload IS NOT NULL AND length(step_payload) > 0 AND length(step_payload) <= ?`,
			)
			.get(plannerStepIdx, MAX_SQLITE_NATIVE_TOOL_ROW_PAYLOAD_BYTES) as
			| { step_payload?: Uint8Array | null }
			| undefined;
		if (!row?.step_payload || row.step_payload.byteLength === 0) {
			return false;
		}
		const parsed = parsePlannerResponseStepPayload(row.step_payload);
		if (!parsed) return false;
		if (hasToolCalls) {
			if (parsed.toolCallCount < toolCallBlocks.length) {
				return false;
			}
			// 原生工具调用强制逐一校验 f20.f7[].f1 toolCallId，绝不因 SQLite 未解出 ID 而跳过（P0-1）
			if (
				expectedNativeToolCallIds.length > 0 &&
				!expectedNativeToolCallIds.every((id) => parsed.toolCallIds.includes(id))
			) {
				return false;
			}
			// 宿主 MCP 工具（agy_mcp_*）在 SQLite 含工具名时核验 mcp_pi_tools_<name> 多重集归属
			if (expectedMcpToolNames.length > 0 && parsed.toolCallNames.length > 0) {
				const parsedMcpNormalizedNames = parsed.toolCallNames
					.filter((n) => n.startsWith("mcp_pi_tools_"))
					.map((n) => n.slice("mcp_pi_tools_".length));
				if (!multisetContainsAll(parsedMcpNormalizedNames, expectedMcpToolNames)) {
					return false;
				}
			}
		}
		if (expectedText.length > 0) {
			if (!parsed.responseTexts.some((t) => t === expectedText)) {
				return false;
			}
			if (hasToolCalls && !parsed.hasToolOrPlanPayload) {
				return false;
			}
			return true;
		}
		if (hasToolCalls) {
			return parsed.hasToolOrPlanPayload && parsed.responseTexts.length === 0;
		}
		return false;
	} catch {
		return false;
	} finally {
		if (db && inReadTx) {
			try {
				db.exec("ROLLBACK");
			} catch {
				// 忽略
			}
		}
		try {
			db?.close();
		} catch {
			// 忽略
		}
	}
}

/**
 * 在严格区间 `(afterStepIdx, upperExclusiveStepIdx)` 内以单一只读事务快照正向核验本步**全部**新增输入消息均已真实落盘且完整内容/哈希/ID 匹配（P0-1 / P0-2 / P1-B）：
 * - 用户消息：绝不截断、绝不用 `includes()`，要求全部新增用户消息的完整规范化正文精确相等且全部图片 SHA-256 多重集完全匹配；
 * - 工具结果：
 *   1. 对 `step_type = 132` 与 `step_type = 14` XML `<tool_result>` 全部执行严格一对一消费扣减（杜绝多条同文 `agy_mcp_*` 复用单行）；
 *   2. `step_type = 132` 精确 ID 匹配同样强制校验规范化正文与图片 SHA-256 全等（杜绝延迟占位符冒充完整输出）；
 *   3. `step_type = 14` 工具结果仅接受严格解析的 `<tool_result id="...">BODY</tool_result>` 块精确比对 `id` 与内部 `BODY`（杜绝 `"ok"` 误命中 `status="ok"` 与尾部篡改）；
 *   4. 强制校验 `ToolResultMessage` 中全部图片字节 SHA-256，纯图片工具结果绝不对零图片 SQLite 行返回 `true`；
 * - 任何缺失、不完整、内容篡改、图片缺失、超预算或意外角色均保守返回 `false`。
 */
export async function verifyStepInputPersistedBeforeCheckpoint(
	config: BridgeConfig,
	agySessionId: string,
	afterStepIdx: number,
	upperExclusiveStepIdx: number,
	expected: ExpectedStepInputEvidence | undefined,
): Promise<boolean> {
	if (
		!agySessionId ||
		!expected ||
		expected.hasUnexpectedRoles ||
		(expected.userMessages.length === 0 && expected.toolResults.length === 0) ||
		upperExclusiveStepIdx <= afterStepIdx + 1
	) {
		return false;
	}
	const dbPath = path.join(resolveAgyConversationsDir(config), `${agySessionId}.db`);
	if (!fs.existsSync(dbPath)) return false;
	const sqlite = await loadNodeSqlite();
	if (!sqlite) return false;

	let db: import("node:sqlite").DatabaseSync | undefined;
	let inReadTx = false;
	try {
		db = openSqliteWithTimeout(sqlite, dbPath, true, 300);
		db.exec("BEGIN DEFERRED");
		inReadTx = true;

		const cands = db
			.prepare(
				`SELECT idx, step_type, length(step_payload) AS payload_len
				FROM steps
				WHERE idx > ? AND idx < ? AND step_type IN (14, 132) AND status = 3
					AND step_payload IS NOT NULL AND length(step_payload) > 0 AND length(step_payload) <= ?
				ORDER BY idx ASC
				LIMIT ?`,
			)
			.all(
				afterStepIdx,
				upperExclusiveStepIdx,
				MAX_SQLITE_NATIVE_TOOL_ROW_PAYLOAD_BYTES,
				MAX_INPUT_EVIDENCE_CANDIDATES,
			) as Array<{ idx: number; step_type: number; payload_len: number }>;
		if (cands.length === 0) {
			return false;
		}

		const selectPayloadBounded = db.prepare(
			"SELECT step_payload FROM steps WHERE idx = ? AND length(step_payload) <= ?",
		);
		let scannedBytes = 0;
		const parsedUserSteps: Array<ParsedUserInputStepPayload & { consumedByUserStage: boolean }> = [];
		const parsedToolSteps: Array<{
			toolCallId: string;
			toolName?: string;
			text?: string;
			imageHashes: string[];
			used: boolean;
		}> = [];

		for (const cand of cands) {
			const remaining = MAX_INPUT_EVIDENCE_SCAN_TOTAL_BYTES - scannedBytes;
			if (cand.payload_len > remaining || remaining <= 0) {
				break;
			}
			const row = selectPayloadBounded.get(cand.idx, remaining) as
				| { step_payload?: Uint8Array | null }
				| undefined;
			if (!row?.step_payload || row.step_payload.byteLength === 0) continue;
			scannedBytes += Math.max(cand.payload_len, row.step_payload.byteLength);
			if (cand.step_type === 14) {
				const parsedUser = parseUserInputStepPayload(row.step_payload);
				if (parsedUser) {
					parsedUserSteps.push({ ...parsedUser, consumedByUserStage: false });
				}
			} else if (cand.step_type === 132) {
				const parsedTool = parseNativeToolStepResult(row.step_payload);
				if (parsedTool) {
					const imageHashes = (parsedTool.images ?? []).map((img) =>
						crypto.createHash("sha256").update(Buffer.from(img.data, "base64")).digest("hex"),
					);
					parsedToolSteps.push({
						toolCallId: parsedTool.toolCallId,
						toolName: parsedTool.toolName,
						text: parsedTool.text,
						imageHashes,
						used: false,
					});
				}
			}
		}

		// 1. 若本步含新增用户消息，必须完整证明全部新增用户消息的正文与图片哈希全部精确落盘，并消费对应步防阶段 2 重复计数（P1-7）
		if (expected.userMessages.length > 0) {
			if (parsedUserSteps.length === 0) {
				return false;
			}
			const combinedTextParts = expected.userMessages.flatMap((u) => u.textParts);
			const combinedImageHashes = expected.userMessages.flatMap((u) => u.imageHashes);
			const matchedCombinedStep = parsedUserSteps.find((step) =>
				matchesSingleUserInputStep(step, combinedTextParts, combinedImageHashes),
			);
			if (matchedCombinedStep) {
				matchedCombinedStep.consumedByUserStage = true;
			} else {
				let matchedAsSequence = false;
				const matchedSeqSteps: Array<(typeof parsedUserSteps)[number]> = [];
				if (
					expected.userMessages.length > 1 &&
					parsedUserSteps.length >= expected.userMessages.length
				) {
					let cursor = 0;
					for (const step of parsedUserSteps) {
						const target = expected.userMessages[cursor];
						if (target && matchesSingleUserInputStep(step, target.textParts, target.imageHashes)) {
							matchedSeqSteps.push(step);
							cursor++;
							if (cursor === expected.userMessages.length) {
								matchedAsSequence = true;
								break;
							}
						}
					}
				}
				if (!matchedAsSequence) {
					return false;
				}
				for (const step of matchedSeqSteps) {
					step.consumedByUserStage = true;
				}
			}
		}

		// 2. 若本步含新增工具结果，两趟严格匹配（先精确 ID 再 MCP 归属回退）并校验图片多重集精确相等（P1-7 / P1-8）
		if (expected.toolResults.length > 0) {
			// 仅扫描未被阶段 1 用户消息消费的 step_type=14 步，彻底杜绝普通用户步与单张图片在两阶段被重复计入
			const userStepXmlStates = parsedUserSteps
				.filter((us) => !us.consumedByUserStage)
				.map((us) => {
					let xmlBlocks: ParsedXmlToolResultBlock[] = [];
					for (const candText of us.candidateTexts) {
						const extracted = extractToolResultXmlBlocks(candText);
						if (extracted.length > 0) {
							xmlBlocks = extracted;
							break;
						}
					}
					return {
						xmlBlocks,
						remainingImageHashes: [...us.imageHashes],
					};
				});

			const matchesToolStepPayload = (
				ts: (typeof parsedToolSteps)[number],
				normExpectedText: string,
				expectedImages: readonly string[],
				idExactMatch: boolean,
			): boolean => {
				// 单工具步要求图片多重集精确相等（杜绝纯图片步冒充空结果或缺失/多余图片漏检，P1-8）
				if (
					ts.imageHashes.length !== expectedImages.length ||
					!multisetContainsAll(ts.imageHashes, expectedImages)
				) {
					return false;
				}
				const normStepText = ts.text !== undefined ? normalizeStepVerificationText(ts.text) : "";
				if (normExpectedText.length > 0) {
					return normStepText === normExpectedText;
				}
				if (expectedImages.length > 0) {
					return normStepText.length === 0;
				}
				return idExactMatch && normStepText.length === 0;
			};

			const matchedFlags = expected.toolResults.map(() => false);

			// Pass 1：优先匹配全部精确 toolCallId 的 step_type = 132，杜绝 agy_mcp_* 回退贪心抢占原生工具步（P1-8）
			for (let idx = 0; idx < expected.toolResults.length; idx++) {
				const item = expected.toolResults[idx];
				const id = item.toolCallId.trim();
				if (!id) continue;
				const normExpectedText = item.fullText ? normalizeStepVerificationText(item.fullText) : "";
				const expectedImages = item.imageHashes ?? [];
				for (const ts of parsedToolSteps) {
					if (ts.used || ts.toolCallId !== id) continue;
					if (!matchesToolStepPayload(ts, normExpectedText, expectedImages, true)) {
						continue;
					}
					ts.used = true;
					matchedFlags[idx] = true;
					break;
				}
			}

			// Pass 2：剩余未匹配项按规则尝试 agy_mcp_*（必须为 mcp_pi_tools_* 工具名匹配）或 step_type = 14 顶层 XML 块
			for (let idx = 0; idx < expected.toolResults.length; idx++) {
				if (matchedFlags[idx]) continue;
				const item = expected.toolResults[idx];
				const id = item.toolCallId.trim();
				const expectedToolName = item.toolName?.trim() || "";
				const normExpectedText = item.fullText ? normalizeStepVerificationText(item.fullText) : "";
				const expectedImages = item.imageHashes ?? [];
				let matched = false;

				if (id.startsWith("agy_mcp_") && (normExpectedText.length > 0 || expectedImages.length > 0)) {
					for (const ts of parsedToolSteps) {
						if (ts.used) continue;
						// 严格验证该 step_type=132 真实归属宿主 mcp_pi_tools_*，绝不允许 AGY 原生工具步冒充（P1-8）
						if (!ts.toolName || !ts.toolName.startsWith("mcp_pi_tools_")) {
							continue;
						}
						if (
							expectedToolName &&
							ts.toolName.slice("mcp_pi_tools_".length) !== expectedToolName
						) {
							continue;
						}
						if (!matchesToolStepPayload(ts, normExpectedText, expectedImages, false)) {
							continue;
						}
						ts.used = true;
						matched = true;
						break;
					}
				}

				if (!matched && id.length > 0) {
					outerXml: for (const usState of userStepXmlStates) {
						if (!multisetContainsAll(usState.remainingImageHashes, expectedImages)) {
							continue;
						}
						for (const block of usState.xmlBlocks) {
							if (block.used || block.id !== id) continue;
							if (normExpectedText.length > 0) {
								const effectiveBody =
									expectedImages.length > 0
										? block.body.replace(DEFERRED_IMAGE_NOTE_SUFFIX_REGEX, "").trim()
										: block.body;
								if (effectiveBody !== normExpectedText) {
									continue;
								}
							} else if (expectedImages.length > 0) {
								if (
									block.body.length > 0 &&
									!DEFERRED_PURE_IMAGE_BODY_REGEX.test(block.body)
								) {
									continue;
								}
							} else if (block.body.length > 0) {
								continue;
							}
							if (!consumeMultisetExact(usState.remainingImageHashes, expectedImages)) {
								continue;
							}
							block.used = true;
							matched = true;
							break outerXml;
						}
					}
				}

				if (!matched) {
					return false;
				}
			}
		}

		return true;
	} catch {
		return false;
	} finally {
		if (db && inReadTx) {
			try {
				db.exec("ROLLBACK");
			} catch {
				// 忽略
			}
		}
		try {
			db?.close();
		} catch {
			// 忽略
		}
	}
}

/** 读取指定会话当前已落盘的最大非-CHECKPOINT（`step_type != 23`）步索引，不存在时返回 `-1` */
export async function readCurrentMaxSqliteNonCheckpointStepIdx(
	config: BridgeConfig,
	agySessionId: string,
): Promise<number> {
	if (!agySessionId) return -1;
	const dbPath = path.join(resolveAgyConversationsDir(config), `${agySessionId}.db`);
	if (!fs.existsSync(dbPath)) return -1;
	const sqlite = await loadNodeSqlite();
	if (!sqlite) return -1;

	let db: import("node:sqlite").DatabaseSync | undefined;
	try {
		db = openSqliteWithTimeout(sqlite, dbPath, true, 300);
		const row = db
			.prepare("SELECT COALESCE(MAX(idx), -1) AS maxIdx FROM steps WHERE step_type != 23")
			.get() as { maxIdx: number } | undefined;
		return typeof row?.maxIdx === "number" ? row.maxIdx : -1;
	} catch {
		return -1;
	} finally {
		try {
			db?.close();
		} catch {
			// 忽略
		}
	}
}

function readLatestNonCheckpointStepBefore(
	db: import("node:sqlite").DatabaseSync,
	checkpointStepIdx: number,
): number {
	const row = db
		.prepare("SELECT COALESCE(MAX(idx), -1) AS maxIdx FROM steps WHERE idx < ? AND step_type != 23")
		.get(checkpointStepIdx) as { maxIdx?: number } | undefined;
	return typeof row?.maxIdx === "number" ? row.maxIdx : -1;
}

function readStepsAfterCheckpoint(
	db: import("node:sqlite").DatabaseSync,
	checkpointStepIdx: number,
): SqlitePostCheckpointStepsSummary {
	const rows = db
		.prepare("SELECT step_type FROM steps WHERE idx > ? ORDER BY idx ASC")
		.all(checkpointStepIdx) as Array<{ step_type?: number }>;
	let userInputs = 0;
	let plannerResponses = 0;
	let toolSteps = 0;
	let otherSteps = 0;
	for (const r of rows) {
		const st = r.step_type;
		if (st === 14) {
			userInputs++;
		} else if (st === 15) {
			plannerResponses++;
		} else if (st === 132) {
			toolSteps++;
		} else if (st !== 23) {
			otherSteps++;
		}
	}
	return {
		userInputs,
		plannerResponses,
		toolSteps,
		otherSteps,
		totalSteps: rows.length,
	};
}

const MAX_SQLITE_CHECKPOINT_PAYLOAD_BYTES = 16 * 1024 * 1024;
const MAX_SQLITE_STEP_METADATA_BYTES = 4 * 1024 * 1024;

/**
 * 以只读单快照事务读取指定水位之后最新完成的 AGY 原生 `CHECKPOINT`（`step_type = 23`）步及其摘要文本与触发水位（P1-9）。
 */
export async function readLatestSqliteCheckpointStep(
	config: BridgeConfig,
	agySessionId: string,
	afterStepIdx = -1,
): Promise<SqliteCheckpointStepInfo | undefined> {
	if (!agySessionId) return undefined;
	const dbPath = path.join(resolveAgyConversationsDir(config), `${agySessionId}.db`);
	if (!fs.existsSync(dbPath)) return undefined;
	const sqlite = await loadNodeSqlite();
	if (!sqlite) return undefined;

	let db: import("node:sqlite").DatabaseSync | undefined;
	let inReadTx = false;
	try {
		db = openSqliteWithTimeout(sqlite, dbPath, true, 300);
		db.exec("BEGIN DEFERRED");
		inReadTx = true;
		const row = db
			.prepare(
				`SELECT idx,
					CASE WHEN length(step_payload) <= ? THEN step_payload ELSE NULL END AS step_payload,
					CASE WHEN length(metadata) <= ? THEN metadata ELSE NULL END AS metadata
				FROM steps
				WHERE step_type = 23 AND status = 3 AND idx > ?
				ORDER BY idx DESC
				LIMIT 1`,
			)
			.get(
				MAX_SQLITE_CHECKPOINT_PAYLOAD_BYTES,
				MAX_SQLITE_STEP_METADATA_BYTES,
				afterStepIdx,
			) as
			| { idx: number; step_payload?: Uint8Array | null; metadata?: Uint8Array | null }
			| undefined;
		if (!row || typeof row.idx !== "number") {
			return undefined;
		}
		const summary =
			row.step_payload && row.step_payload.byteLength > 0
				? parseCheckpointStepSummary(row.step_payload)
				: undefined;
		const metaUsage =
			row.metadata && row.metadata.byteLength > 0
				? parseStepMetadataGenerationUsage(row.metadata, row.idx)
				: undefined;
		const promptSum = metaUsage
			? metaUsage.inputTokens + metaUsage.cacheReadTokens + metaUsage.cacheWriteTokens
			: 0;
		const latestNonCheckpointStepBeforeIdx = readLatestNonCheckpointStepBefore(db, row.idx);
		const stepsAfterCheckpoint = readStepsAfterCheckpoint(db, row.idx);
		return {
			stepIdx: row.idx,
			summary,
			...(promptSum > 0 ? { triggerPromptTokens: promptSum } : {}),
			latestNonCheckpointStepBeforeIdx,
			stepsAfterCheckpoint,
		};
	} catch {
		return undefined;
	} finally {
		if (db && inReadTx) {
			try {
				db.exec("ROLLBACK");
			} catch {
				// 忽略
			}
		}
		try {
			db?.close();
		} catch {
			// 忽略
		}
	}
}

/**
 * 以只读单快照事务探测指定水位之后最新的有效 AGY 原生 `CHECKPOINT`（`step_type = 23, status IN (1, 2, 3)`）步状态。
 * 忽略失败/取消死步（`status = 4/5`），防止其遮蔽此前已完成的原生压缩或阻断旧检查点作废（P1-9）。
 */
export async function readLatestSqliteCheckpointStepStatus(
	config: BridgeConfig,
	agySessionId: string,
	afterStepIdx = -1,
): Promise<SqliteCheckpointStepStatusInfo | undefined> {
	if (!agySessionId) return undefined;
	const dbPath = path.join(resolveAgyConversationsDir(config), `${agySessionId}.db`);
	if (!fs.existsSync(dbPath)) return undefined;
	const sqlite = await loadNodeSqlite();
	if (!sqlite) return undefined;

	let db: import("node:sqlite").DatabaseSync | undefined;
	let inReadTx = false;
	try {
		db = openSqliteWithTimeout(sqlite, dbPath, true, 300);
		db.exec("BEGIN DEFERRED");
		inReadTx = true;
		const row = db
			.prepare(
				`SELECT idx, status,
					CASE WHEN length(step_payload) <= ? THEN step_payload ELSE NULL END AS step_payload,
					CASE WHEN length(metadata) <= ? THEN metadata ELSE NULL END AS metadata
				FROM steps
				WHERE step_type = 23 AND status IN (1, 2, 3) AND idx > ?
				ORDER BY idx DESC
				LIMIT 1`,
			)
			.get(
				MAX_SQLITE_CHECKPOINT_PAYLOAD_BYTES,
				MAX_SQLITE_STEP_METADATA_BYTES,
				afterStepIdx,
			) as
			| {
					idx: number;
					status: number;
					step_payload?: Uint8Array | null;
					metadata?: Uint8Array | null;
			  }
			| undefined;
		if (!row || typeof row.idx !== "number") {
			return undefined;
		}
		const completed = row.status === 3;
		const inProgress = row.status === 1 || row.status === 2;
		const summary =
			completed && row.step_payload && row.step_payload.byteLength > 0
				? parseCheckpointStepSummary(row.step_payload)
				: undefined;
		const metaUsage =
			completed && row.metadata && row.metadata.byteLength > 0
				? parseStepMetadataGenerationUsage(row.metadata, row.idx)
				: undefined;
		const promptSum = metaUsage
			? metaUsage.inputTokens + metaUsage.cacheReadTokens + metaUsage.cacheWriteTokens
			: 0;
		const latestNonCheckpointStepBeforeIdx = readLatestNonCheckpointStepBefore(db, row.idx);
		const stepsAfterCheckpoint = readStepsAfterCheckpoint(db, row.idx);
		return {
			stepIdx: row.idx,
			completed,
			inProgress,
			summary,
			...(promptSum > 0 ? { triggerPromptTokens: promptSum } : {}),
			latestNonCheckpointStepBeforeIdx,
			stepsAfterCheckpoint,
		};
	} catch {
		return {
			stepIdx: -1,
			completed: false,
			inProgress: false,
			readError: true,
		};
	} finally {
		if (db && inReadTx) {
			try {
				db.exec("ROLLBACK");
			} catch {
				// 忽略
			}
		}
		try {
			db?.close();
		} catch {
			// 忽略
		}
	}
}

const MAX_SQLITE_NATIVE_TOOL_TEXT_BYTES = 64_000;
const MAX_SQLITE_NATIVE_TOOL_SINGLE_IMAGE_BYTES = 1_500_000;
const MAX_SQLITE_NATIVE_TOOL_TOTAL_IMAGE_BYTES = 3_000_000;
const MAX_SQLITE_NATIVE_TOOL_IMAGES = 4;
const MAX_SQLITE_NATIVE_TOOL_SCAN_STEPS = 80;
const MAX_SQLITE_NATIVE_TOOL_ROW_PAYLOAD_BYTES = 16 * 1024 * 1024;
const MAX_SQLITE_NATIVE_TOOL_SCAN_TOTAL_BYTES = 24 * 1024 * 1024;
const VALID_IMAGE_MIME_REGEX = /^image\/[a-z0-9.+-]+$/i;

function utf8LeadByteLength(byte: number): number {
	if (byte < 0x80) return 1;
	if ((byte & 0xe0) === 0xc0) return 2;
	if ((byte & 0xf0) === 0xe0) return 3;
	if ((byte & 0xf8) === 0xf0) return 4;
	return 1;
}

/** 严格按 UTF-8 码点边界截取前缀，绝不产出 `` 替换字符且结果严格 `<= maxBytes` */
function sliceUtf8PrefixBytesSafe(bytes: Uint8Array, maxBytes: number): string {
	if (maxBytes <= 0 || bytes.byteLength === 0) return "";
	if (bytes.byteLength <= maxBytes) {
		return Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength).toString("utf8");
	}
	let i = maxBytes - 1;
	while (i > 0 && (bytes[i] & 0xc0) === 0x80) {
		i--;
	}
	const leadLen = utf8LeadByteLength(bytes[i]);
	const end = i + leadLen <= maxBytes ? i + leadLen : i;
	return Buffer.from(bytes.buffer, bytes.byteOffset, end).toString("utf8");
}

/** 严格按 UTF-8 码点边界截取后缀，绝不产出 `` 替换字符且结果严格 `<= maxBytes` */
function sliceUtf8SuffixBytesSafe(bytes: Uint8Array, maxBytes: number): string {
	if (maxBytes <= 0 || bytes.byteLength === 0) return "";
	if (bytes.byteLength <= maxBytes) {
		return Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength).toString("utf8");
	}
	let start = bytes.byteLength - maxBytes;
	while (start < bytes.byteLength && (bytes[start] & 0xc0) === 0x80) {
		start++;
	}
	return Buffer.from(bytes.buffer, bytes.byteOffset + start, bytes.byteLength - start).toString("utf8");
}

/** 对已知合法 UTF-8 字节缓冲区按码点边界执行头尾有界截断，严格保证输出 UTF-8 字节数 `<= maxBytes` */
function truncateValidUtf8BytesBounded(
	validUtf8Bytes: Uint8Array,
	maxBytes: number,
	reportedTotalBytes: number,
): string {
	const marker = `\n...[native tool output truncated; total ${reportedTotalBytes} bytes]...\n`;
	const markerBytes = Buffer.byteLength(marker, "utf8");
	const budget = Math.max(0, maxBytes - markerBytes);
	if (budget < 16) {
		return sliceUtf8PrefixBytesSafe(validUtf8Bytes, maxBytes);
	}
	const headBudget = Math.floor(budget * 0.65);
	const tailBudget = budget - headBudget;
	const head = sliceUtf8PrefixBytesSafe(validUtf8Bytes, headBudget);
	const tail = sliceUtf8SuffixBytesSafe(validUtf8Bytes, tailBudget).trimEnd();
	return `${head}${marker}${tail}`;
}

/** 在 UTF-8 解码前直接按字节边界执行头尾截断，并在非法字节替换为 U+FFFD 膨胀时做二次有界收口，严格保证任何输入均 `<= maxBytes` */
function decodeNativeToolTextBytesBounded(rawBytes: Uint8Array, maxBytes: number): string {
	const totalBytes = rawBytes.byteLength;
	let decoded: string;
	if (totalBytes <= maxBytes) {
		decoded = utf8Decoder.decode(rawBytes).trimEnd();
	} else {
		decoded = truncateValidUtf8BytesBounded(rawBytes, maxBytes, totalBytes);
	}
	// 防御异常/损坏非合法 UTF-8 字节经替换字符 U+FFFD（3 字节）膨胀突破 maxBytes 上限
	if (Buffer.byteLength(decoded, "utf8") > maxBytes) {
		const normalizedBytes = Buffer.from(decoded, "utf8");
		decoded = truncateValidUtf8BytesBounded(normalizedBytes, maxBytes, totalBytes);
	}
	return decoded;
}

/**
 * 解析 AGY 本地 SQLite `steps.step_payload`（`step_type = 132` 原生通用工具步）中的工具调用 ID、文本输出与内联图片。
 * 结构：
 * - `CortexStep.field 5 (metadata)` -> `field 4 (toolCall)` -> `field 1 (toolCallId)`
 * - `CortexStep.field 140 (genericToolCall)` -> `field 2 (result)` -> `field 1 (text)` / `repeated field 4 (media: f1=mimeType, f2=bytes)`
 */
export function parseNativeToolStepResult(
	stepPayload: Uint8Array,
	expectedToolCallId?: string,
): { toolCallId: string; toolName?: string; text?: string; images?: ImageContent[] } | undefined {
	if (!stepPayload || stepPayload.byteLength === 0) return undefined;
	if (stepPayload.byteLength > MAX_SQLITE_NATIVE_TOOL_ROW_PAYLOAD_BYTES) return undefined;
	const topFields = parseRawProtobufFields(stepPayload);

	let toolCallId = "";
	let toolName: string | undefined;
	const metaField = topFields.find((f) => f.field === 5 && f.sub && f.sub.byteLength > 0);
	if (metaField?.sub) {
		const metaFields = parseRawProtobufFields(metaField.sub);
		const toolCallField = metaFields.find((f) => f.field === 4 && f.sub && f.sub.byteLength > 0);
		if (toolCallField?.sub) {
			const tcFields = parseRawProtobufFields(toolCallField.sub);
			const idField = tcFields.find((f) => f.field === 1 && f.sub && f.sub.byteLength > 0);
			if (idField?.sub) {
				toolCallId = utf8Decoder.decode(idField.sub).trim();
			}
			const nameField = tcFields.find((f) => f.field === 2 && f.sub && f.sub.byteLength > 0);
			if (nameField?.sub) {
				const decodedName = utf8Decoder.decode(nameField.sub).trim();
				if (decodedName) {
					toolName = decodedName;
				}
			}
		}
	}
	if (!toolCallId) return undefined;
	if (expectedToolCallId !== undefined && toolCallId !== expectedToolCallId) {
		return undefined;
	}

	const genericField = topFields.find((f) => f.field === 140 && f.sub && f.sub.byteLength > 0);
	if (!genericField?.sub) {
		return { toolCallId, ...(toolName ? { toolName } : {}) };
	}
	const genericInner = parseRawProtobufFields(genericField.sub);
	const resultField = genericInner.find((f) => f.field === 2 && f.sub && f.sub.byteLength > 0);
	if (!resultField?.sub) {
		return { toolCallId, ...(toolName ? { toolName } : {}) };
	}

	const resultFields = parseRawProtobufFields(resultField.sub);
	let text: string | undefined;
	const images: ImageContent[] = [];
	let totalImageDecodedBytes = 0;

	for (const rf of resultFields) {
		if (rf.field === 1 && rf.sub && rf.sub.byteLength > 0 && text === undefined) {
			const bounded = decodeNativeToolTextBytesBounded(rf.sub, MAX_SQLITE_NATIVE_TOOL_TEXT_BYTES);
			if (bounded.trim().length > 0) {
				text = bounded;
			}
		} else if (
			rf.field === 4 &&
			rf.sub &&
			rf.sub.byteLength > 0 &&
			images.length < MAX_SQLITE_NATIVE_TOOL_IMAGES
		) {
			const mediaFields = parseRawProtobufFields(rf.sub);
			const mimeField = mediaFields.find((m) => m.field === 1 && m.sub && m.sub.byteLength > 0);
			const dataField = mediaFields.find((m) => m.field === 2 && m.sub && m.sub.byteLength > 0);
			const rawBytes = dataField?.sub?.byteLength ?? 0;
			if (
				mimeField?.sub &&
				dataField?.sub &&
				rawBytes > 0 &&
				rawBytes <= MAX_SQLITE_NATIVE_TOOL_SINGLE_IMAGE_BYTES &&
				totalImageDecodedBytes + rawBytes <= MAX_SQLITE_NATIVE_TOOL_TOTAL_IMAGE_BYTES
			) {
				const mimeType = utf8Decoder.decode(mimeField.sub).trim();
				if (VALID_IMAGE_MIME_REGEX.test(mimeType)) {
					images.push({
						type: "image",
						mimeType,
						data: Buffer.from(dataField.sub).toString("base64"),
					});
					totalImageDecodedBytes += rawBytes;
				}
			}
		}
	}

	return {
		toolCallId,
		...(toolName ? { toolName } : {}),
		...(text !== undefined ? { text } : {}),
		...(images.length > 0 ? { images } : {}),
	};
}

/**
 * 按 `toolCallId` 从本地只读 SQLite 会话库补全 ACP 未回传的原生工具文本输出与图片（例如 `search_web`、`manage_task`、`read_file` 图片）。
 * 先按索引窗口和载荷字节上限筛出候选行，再逐条精确比对 protobuf 中的 `toolCallId`（杜绝 `call_1` 与 `call_10` 子串误命中漏查），
 * 并支持 `AbortSignal` 立即中断，失败时返回 `undefined` 不阻塞主流程。
 */
export async function readSqliteNativeToolResultByCallId(
	config: BridgeConfig,
	agySessionId: string,
	toolCallId: string,
	retryDelaysMsOrOptions?:
		| readonly number[]
		| { retryDelaysMs?: readonly number[]; signal?: AbortSignal },
): Promise<SqliteNativeToolResult | undefined> {
	const opts: { retryDelaysMs?: readonly number[]; signal?: AbortSignal } = Array.isArray(
		retryDelaysMsOrOptions,
	)
		? { retryDelaysMs: retryDelaysMsOrOptions }
		: ((retryDelaysMsOrOptions as
				| { retryDelaysMs?: readonly number[]; signal?: AbortSignal }
				| undefined) ?? {});
	const retryDelaysMs = opts.retryDelaysMs ?? [30];
	const signal = opts.signal;

	if (!agySessionId || !toolCallId || signal?.aborted) return undefined;
	const dbPath = path.join(resolveAgyConversationsDir(config), `${agySessionId}.db`);
	if (!fs.existsSync(dbPath)) return undefined;
	const sqlite = await loadNodeSqlite();
	if (!sqlite || signal?.aborted) return undefined;

	// 跨全部重试轮次共享累计读取字节预算与已检索引集合，避免重试倍增 I/O 预算且消除固定子串候选上限造成的漏查
	let totalScannedBytes = 0;
	const checkedCandidateIdxs = new Set<number>();

	const queryOnce = (): { found?: SqliteNativeToolResult; terminalEmpty?: boolean; budgetExhausted?: boolean } => {
		let db: import("node:sqlite").DatabaseSync | undefined;
		let inReadTx = false;
		try {
			db = openSqliteWithTimeout(sqlite, dbPath, true, 300);
			// 单一只读事务快照（BEGIN DEFERRED）：确保阶段 1 元数据与阶段 2 载荷读取看到同一一致性快照，
			// 并结合 SQL 硬剩余预算长度约束，杜绝并发写膨胀突破 24 MiB 扫描硬上限（P1-2）。
			db.exec("BEGIN DEFERRED");
			inReadTx = true;
			const candidates = db
				.prepare(
					`SELECT idx, payload_len FROM (
						SELECT idx, step_type, status, length(step_payload) AS payload_len
						FROM steps
						ORDER BY idx DESC
						LIMIT ?
					)
					WHERE step_type = 132
						AND status = 3
						AND payload_len IS NOT NULL
						AND payload_len > 0
						AND payload_len <= ?
					ORDER BY idx DESC`,
				)
				.all(
					MAX_SQLITE_NATIVE_TOOL_SCAN_STEPS,
					MAX_SQLITE_NATIVE_TOOL_ROW_PAYLOAD_BYTES,
				) as Array<{ idx: number; payload_len: number }>;

			if (candidates.length === 0) {
				return {};
			}

			const selectPayload = db.prepare(
				"SELECT step_payload FROM steps WHERE idx = ? AND length(step_payload) <= ?",
			);
			for (const cand of candidates) {
				if (signal?.aborted) return {};
				if (checkedCandidateIdxs.has(cand.idx)) {
					continue;
				}
				const remainingBytes = MAX_SQLITE_NATIVE_TOOL_SCAN_TOTAL_BYTES - totalScannedBytes;
				if (cand.payload_len > remainingBytes || remainingBytes <= 0) {
					return { budgetExhausted: true };
				}
				const row = selectPayload.get(cand.idx, remainingBytes) as
					| { step_payload?: Uint8Array | null }
					| undefined;
				if (!row?.step_payload || row.step_payload.byteLength === 0) {
					if (cand.payload_len > 0) {
						return { budgetExhausted: true };
					}
					checkedCandidateIdxs.add(cand.idx);
					continue;
				}
				checkedCandidateIdxs.add(cand.idx);
				totalScannedBytes += Math.max(cand.payload_len, row.step_payload.byteLength);
				const parsed = parseNativeToolStepResult(row.step_payload, toolCallId);
				if (parsed && parsed.toolCallId === toolCallId) {
					if (parsed.text !== undefined || (parsed.images && parsed.images.length > 0)) {
						return {
							found: {
								...(parsed.text !== undefined ? { text: parsed.text } : {}),
								...(parsed.images && parsed.images.length > 0 ? { images: parsed.images } : {}),
							},
						};
					}
					// 已精确命中对应工具步但无文本/图片，直接结束搜索不再重试
					return { terminalEmpty: true };
				}
			}
			return {};
		} catch {
			return {};
		} finally {
			if (db && inReadTx) {
				try {
					db.exec("ROLLBACK");
				} catch {
					// 忽略
				}
			}
			try {
				db?.close();
			} catch {
				// 忽略
			}
		}
	};

	const first = queryOnce();
	if (first.found || first.terminalEmpty || first.budgetExhausted || signal?.aborted) {
		return first.found;
	}
	for (const delay of retryDelaysMs) {
		await sleepWithAbort(delay, signal);
		if (signal?.aborted) return undefined;
		const next = queryOnce();
		if (next.found || next.terminalEmpty || next.budgetExhausted) {
			return next.found;
		}
	}
	return undefined;
}

/** 按精确 `stepIdx` 从历史 SQLite 会话库只读提取对应 `CHECKPOINT`（`step_type = 23`）摘要文本 */
export async function readSqliteCheckpointSummaryAtStep(
	config: BridgeConfig,
	agySessionId: string,
	stepIdx: number,
): Promise<string | undefined> {
	if (!agySessionId || stepIdx < 0) return undefined;
	const dbPath = path.join(resolveAgyConversationsDir(config), `${agySessionId}.db`);
	if (!fs.existsSync(dbPath)) return undefined;
	const sqlite = await loadNodeSqlite();
	if (!sqlite) return undefined;

	let db: import("node:sqlite").DatabaseSync | undefined;
	try {
		db = openSqliteWithTimeout(sqlite, dbPath, true, 500);
		const row = db
			.prepare(
				"SELECT step_payload FROM steps WHERE idx = ? AND step_type = 23 AND status = 3 AND length(step_payload) <= ? LIMIT 1",
			)
			.get(stepIdx, MAX_SQLITE_CHECKPOINT_PAYLOAD_BYTES) as
			| { step_payload?: Uint8Array | null }
			| undefined;
		if (!row?.step_payload || row.step_payload.byteLength === 0) {
			return undefined;
		}
		return parseCheckpointStepSummary(row.step_payload);
	} catch {
		return undefined;
	} finally {
		try {
			db?.close();
		} catch {
			// 忽略
		}
	}
}

interface RawProtobufField {
	field: number;
	wire: number;
	val?: number;
	sub?: Uint8Array;
}

/** 支持完整 64 位（含负数 10 字节）varint 解析，防止 `ChatRequest` 中负整型枚举或偏移量截断扫描 */
function readProtobufVarint64(buf: Uint8Array, offset: number): [bigint, number] | undefined {
	let result = 0n;
	let shift = 0n;
	let pos = offset;
	while (pos < buf.length && shift <= 63n) {
		const byte = buf[pos++];
		result |= BigInt(byte & 0x7f) << shift;
		if ((byte & 0x80) === 0) {
			return [result, pos];
		}
		shift += 7n;
	}
	return undefined;
}

function parseRawProtobufFields(buf: Uint8Array): RawProtobufField[] {
	const fields: RawProtobufField[] = [];
	let pos = 0;
	while (pos < buf.length) {
		const tagRes = readProtobufVarint64(buf, pos);
		if (!tagRes) break;
		const [tagBig, afterTag] = tagRes;
		pos = afterTag;
		const field = Number(tagBig >> 3n);
		const wire = Number(tagBig & 7n);
		if (field <= 0) break;

		if (wire === 0) {
			const valRes = readProtobufVarint64(buf, pos);
			if (!valRes) break;
			pos = valRes[1];
			fields.push({ field, wire, val: Number(valRes[0]) });
		} else if (wire === 2) {
			const lenRes = readProtobufVarint64(buf, pos);
			if (!lenRes) break;
			const len = Number(lenRes[0]);
			const start = lenRes[1];
			if (!Number.isSafeInteger(len) || len < 0 || start + len > buf.length) break;
			fields.push({ field, wire, sub: buf.subarray(start, start + len) });
			pos = start + len;
		} else if (wire === 1) {
			if (pos + 8 > buf.length) break;
			fields.push({ field, wire });
			pos += 8;
		} else if (wire === 5) {
			if (pos + 4 > buf.length) break;
			fields.push({ field, wire });
			pos += 4;
		} else {
			break;
		}
	}
	return fields;
}

const utf8Decoder = new TextDecoder("utf-8", { fatal: false });

function encodedJsonStringBytes(text: string): number {
	return Buffer.byteLength(JSON.stringify(text), "utf8") - 2;
}

function isReadLikeToolName(name: string): boolean {
	return name === "read" || name === "agy_read";
}

function stripHostMcpPrefix(rawName: string): string {
	return rawName.replace(/^mcp_pi_tools_/, "");
}

const IMAGE_HASH_CACHE_MAX = 128;
const imageSha256Cache = new Map<string, string>();

function computeCachedImageSha256(rawSub: Uint8Array): string {
	const len = rawSub.byteLength;
	if (len < 4_096) {
		return crypto.createHash("sha256").update(rawSub).digest("hex");
	}
	const mid = Math.floor(len / 2);
	const headHex = Buffer.from(rawSub.subarray(0, 48)).toString("hex");
	const midHex = Buffer.from(rawSub.subarray(mid - 24, mid + 24)).toString("hex");
	const tailHex = Buffer.from(rawSub.subarray(len - 48, len)).toString("hex");
	const cacheKey = `${len}:${headHex}:${midHex}:${tailHex}`;
	const cached = imageSha256Cache.get(cacheKey);
	if (cached !== undefined) {
		imageSha256Cache.delete(cacheKey);
		imageSha256Cache.set(cacheKey, cached);
		return cached;
	}
	const computed = crypto.createHash("sha256").update(rawSub).digest("hex");
	if (imageSha256Cache.size >= IMAGE_HASH_CACHE_MAX) {
		const oldest = imageSha256Cache.keys().next().value;
		if (oldest !== undefined) {
			imageSha256Cache.delete(oldest);
		}
	}
	imageSha256Cache.set(cacheKey, computed);
	return computed;
}

/**
 * 解析 AGY 本地 SQLite `gen_metadata.data`（最新代次 `field 1` 即完整 `ChatRequest` protobuf），
 * 还原发往上游云端 `streamGenerateContent` 的全量 JSON 请求体积与内容分类（支持 `pi-tools` / `agy-tools` / `hybrid` 及 Gemini/Claude 全模型）。
 * 若该条记录已被 `agy` 裁剪为仅剩摘要元数据（无 `field 2` 消息体），返回 `undefined`。
 */
export function parseGenMetadataUpstreamRequest(
	data: Uint8Array,
	genIdx: number,
): SqliteUpstreamRequestSnapshot | undefined {
	if (!data || data.byteLength === 0) return undefined;
	const topFields = parseRawProtobufFields(data);
	const chatReqField = topFields.find((f) => f.field === 1 && f.sub && f.sub.byteLength > 0);
	if (!chatReqField?.sub) return undefined;

	const reqFields = parseRawProtobufFields(chatReqField.sub);
	const hasMessages = reqFields.some((f) => f.field === 2 && f.sub && f.sub.byteLength > 0);
	if (!hasMessages) return undefined;

	let system_bytes = 0;
	let user_text_bytes = 0;
	let assistant_text_bytes = 0;
	let tool_call_bytes = 0;
	let tool_result_bytes = 0;
	let image_payload_bytes = 0;
	let image_decoded_bytes = 0;
	let tool_schema_bytes = 0;
	let opaque_reasoning_bytes = 0;
	// 顶层 CCPA JSON 外壳（model/project/requestId/generationConfig 等基础字段）
	let other_bytes = 256;
	let text_content_utf8_bytes = 0;

	const callIdToTool = new Map<string, string>();
	const images: SqliteUpstreamImageSnapshot[] = [];
	const toolResultTotals = new Map<string, SqliteUpstreamToolResultSnapshot>();

	const recordToolResultBytes = (
		toolName: string,
		textDelta: number,
		imageDelta: number,
	): SqliteUpstreamToolResultSnapshot => {
		const normalized = toolName || "unknown";
		let entry = toolResultTotals.get(normalized);
		if (!entry) {
			entry = { tool_name: normalized, text_bytes: 0, image_bytes: 0 };
			toolResultTotals.set(normalized, entry);
		}
		entry.text_bytes += textDelta;
		entry.image_bytes += imageDelta;
		return entry;
	};

	const analyzeEmbeddedAssistantText = (chunk: string): void => {
		const callRe =
			/(?:<tool_call\b[^>]*>[\s\S]*?<\/tool_call>|(?<=^|\n)\[Historical tool call: tool="[^"]*", id="[^"]*", args=[^\r\n]*\](?=\r?\n|$))/g;
		let cursor = 0;
		let match: RegExpExecArray | null;
		while ((match = callRe.exec(chunk)) !== null) {
			if (match.index > cursor) {
				const seg = chunk.slice(cursor, match.index);
				assistant_text_bytes += encodedJsonStringBytes(seg);
				text_content_utf8_bytes += Buffer.byteLength(seg, "utf8");
			}
			const callChunk = match[0];
			tool_call_bytes += encodedJsonStringBytes(callChunk);
			text_content_utf8_bytes += Buffer.byteLength(callChunk, "utf8");
			cursor = match.index + callChunk.length;
		}
		if (cursor < chunk.length) {
			const tail = chunk.slice(cursor);
			assistant_text_bytes += encodedJsonStringBytes(tail);
			text_content_utf8_bytes += Buffer.byteLength(tail, "utf8");
		}
	};

	const analyzeEmbeddedUserText = (text: string): string => {
		const unwrapped = text
			.replace(/^\s*<USER_REQUEST>\s*/i, "")
			.replace(/\s*<\/USER_REQUEST>[\s\S]*$/i, "");
		const totalEncoded = encodedJsonStringBytes(text);
		const unwrappedEncoded = encodedJsonStringBytes(unwrapped);
		if (totalEncoded > unwrappedEncoded) {
			other_bytes += totalEncoded - unwrappedEncoded;
		}

		const blockRe =
			/(<(?:workspace_context|task_instructions)>[\s\S]*?<\/(?:workspace_context|task_instructions)>)|(<tool_result\b([^>]*)>[\s\S]*?<\/tool_result>|(?<=^|\n)\[Historical tool output: ([^\r\n\]]*)\]\r?\n(?:[\s\S]*?\r?\n)?\[End historical tool output\](?=\r?\n|$)|(?<=^|\n)\[Historical tool image: ([^\r\n\]]*)\](?=\r?\n|$))|(<assistant\b[^>]*>[\s\S]*?<\/assistant>)/g;
		let cursor = 0;
		let match: RegExpExecArray | null;
		let trailingTool = "";

		while ((match = blockRe.exec(unwrapped)) !== null) {
			if (match.index > cursor) {
				const gap = unwrapped.slice(cursor, match.index);
				user_text_bytes += encodedJsonStringBytes(gap);
				text_content_utf8_bytes += Buffer.byteLength(gap, "utf8");
				if (gap.trim().length > 0) trailingTool = "";
			}
			const chunk = match[0];
			if (match[1] !== undefined) {
				system_bytes += encodedJsonStringBytes(chunk);
				text_content_utf8_bytes += Buffer.byteLength(chunk, "utf8");
				trailingTool = "";
			} else if (match[2] !== undefined) {
				const attrs = match[3] ?? match[4] ?? match[5] ?? "";
				const nameMatch = /\btool="([^"]+)"/.exec(attrs);
				trailingTool = nameMatch?.[1] ?? "unknown";
				const enc = encodedJsonStringBytes(chunk);
				tool_result_bytes += enc;
				text_content_utf8_bytes += Buffer.byteLength(chunk, "utf8");
				recordToolResultBytes(trailingTool, enc, 0);
			} else {
				analyzeEmbeddedAssistantText(chunk);
				trailingTool = "";
			}
			cursor = match.index + chunk.length;
		}

		if (cursor < unwrapped.length) {
			const tail = unwrapped.slice(cursor);
			user_text_bytes += encodedJsonStringBytes(tail);
			text_content_utf8_bytes += Buffer.byteLength(tail, "utf8");
			if (
				tail.trim().length > 0 &&
				!/Please (?:inspect the attached tool result|continue using the tool output)/i.test(tail)
			) {
				trailingTool = "";
			}
		}
		return trailingTool;
	};

	let lastMessageFieldIdx = -1;
	for (let i = reqFields.length - 1; i >= 0; i--) {
		if (reqFields[i].field === 2 && reqFields[i].sub && reqFields[i].sub!.byteLength > 0) {
			lastMessageFieldIdx = i;
			break;
		}
	}

	for (let fieldIdx = 0; fieldIdx < reqFields.length; fieldIdx++) {
		const field = reqFields[fieldIdx];
		if (field.field === 1 && field.sub && field.sub.byteLength > 0) {
			// agy-tools / hybrid 模式下的原生系统提示词（如 <identity>...）
			const sysText = utf8Decoder.decode(field.sub);
			system_bytes += encodedJsonStringBytes(sysText);
			text_content_utf8_bytes += field.sub.byteLength;
			other_bytes += 36;
		} else if (field.field === 16 && field.sub && field.sub.byteLength > 0) {
			// 挂载的附加系统规则块（如 user_rules），提取子字段中的文本计入 system_bytes
			const ruleFields = parseRawProtobufFields(field.sub);
			for (const rf of ruleFields) {
				if (rf.sub && rf.sub.byteLength > 0) {
					const ruleText = utf8Decoder.decode(rf.sub);
					system_bytes += encodedJsonStringBytes(ruleText);
					text_content_utf8_bytes += rf.sub.byteLength;
				}
			}
			other_bytes += 24;
		} else if (field.field === 8 && field.sub && field.sub.byteLength > 0) {
			// ChatToolDefinition: f1=name, f2=description, f3=parametersSchemaJson
			const tf = parseRawProtobufFields(field.sub);
			const nameSub = tf.find((t) => t.field === 1)?.sub;
			const descSub = tf.find((t) => t.field === 2)?.sub;
			const schemaSub = tf.find((t) => t.field === 3)?.sub;
			const name = nameSub ? utf8Decoder.decode(nameSub) : "";
			const description = descSub ? utf8Decoder.decode(descSub) : "";
			const schemaBytes = schemaSub ? schemaSub.byteLength : 2;
			tool_schema_bytes +=
				Buffer.byteLength(JSON.stringify({ name, description }), "utf8") + schemaBytes + 18;
		} else if (field.field === 2 && field.sub && field.sub.byteLength > 0) {
			// ChatMessagePrompt
			const msgFields = parseRawProtobufFields(field.sub);
			const role = msgFields.find((m) => m.field === 2)?.val;
			// agy 在生成结束落盘 gen_metadata 时会将本轮刚产出的 assistant 输出追加为末尾 role=2 消息，
			// 该条消息尚未作为本轮输入发往云端（将在下一轮作为历史输入上传），须从本轮上传统计中排除。
			if (fieldIdx === lastMessageFieldIdx && role === 2) {
				continue;
			}
			other_bytes += 32;
			const callIdSub = msgFields.find((m) => m.field === 7)?.sub;
			const roleToolCallId = callIdSub ? utf8Decoder.decode(callIdSub) : "";
			let trailingTool = "";

			for (const mf of msgFields) {
				if (mf.field === 3 && mf.sub && mf.sub.byteLength > 0) {
					const text = utf8Decoder.decode(mf.sub);
					other_bytes += 12;
					if (role === 1) {
						trailingTool = analyzeEmbeddedUserText(text);
					} else if (role === 2) {
						assistant_text_bytes += encodedJsonStringBytes(text);
						text_content_utf8_bytes += mf.sub.byteLength;
					} else if (role === 4) {
						const enc = encodedJsonStringBytes(text);
						tool_result_bytes += enc;
						text_content_utf8_bytes += mf.sub.byteLength;
						const toolName = callIdToTool.get(roleToolCallId) ?? "unknown";
						recordToolResultBytes(toolName, enc, 0);
					} else {
						system_bytes += encodedJsonStringBytes(text);
						text_content_utf8_bytes += mf.sub.byteLength;
					}
				} else if (mf.field === 6 && mf.sub && mf.sub.byteLength > 0) {
					// ToolCall: f1=callId, f2=name, f3=argsJson, f7=thoughtSignature
					const tcf = parseRawProtobufFields(mf.sub);
					const tcIdSub = tcf.find((t) => t.field === 1)?.sub;
					const tcNameSub = tcf.find((t) => t.field === 2)?.sub;
					const tcArgsSub = tcf.find((t) => t.field === 3)?.sub;
					const tcSigSub = tcf.find((t) => t.field === 7)?.sub;
					const tcId = tcIdSub ? utf8Decoder.decode(tcIdSub) : "";
					const rawName = tcNameSub ? utf8Decoder.decode(tcNameSub) : "";
					const cleanName = stripHostMcpPrefix(rawName);
					if (tcId) callIdToTool.set(tcId, cleanName);
					const argsBytes = tcArgsSub ? tcArgsSub.byteLength : 2;
					tool_call_bytes +=
						Buffer.byteLength(JSON.stringify({ id: tcId, name: rawName }), "utf8") +
						argsBytes +
						12;
					other_bytes += 24;
					if (tcSigSub && tcSigSub.byteLength > 0) {
						const sigB64 = Math.ceil(tcSigSub.byteLength / 3) * 4;
						opaque_reasoning_bytes += sigB64;
						other_bytes += sigB64 + 24;
					}
				} else if (mf.field === 11 && mf.sub && mf.sub.byteLength > 0) {
					const thinkingText = utf8Decoder.decode(mf.sub);
					assistant_text_bytes += encodedJsonStringBytes(thinkingText);
					text_content_utf8_bytes += mf.sub.byteLength;
					other_bytes += 26;
				} else if (mf.field === 19 && mf.sub && mf.sub.byteLength > 0) {
					// Media: f1=mimeType, f2=rawImageBytes
					const mediaFields = parseRawProtobufFields(mf.sub);
					const mimeSub = mediaFields.find((m) => m.field === 1)?.sub;
					const rawSub = mediaFields.find((m) => m.field === 2)?.sub;
					const mimeType = mimeSub ? utf8Decoder.decode(mimeSub) : "";
					if (rawSub && rawSub.byteLength > 0 && mimeType.startsWith("image/")) {
						const decodedBytes = rawSub.byteLength;
						const base64Bytes = Math.ceil(decodedBytes / 3) * 4;
						const imageHash = computeCachedImageSha256(rawSub);
						let toolName = "";
						let sourceType = "user image";
						if (role === 4) {
							toolName = callIdToTool.get(roleToolCallId) ?? "unknown";
							sourceType = isReadLikeToolName(toolName)
								? "toolResult/read image"
								: "toolResult/other";
							recordToolResultBytes(toolName, 0, base64Bytes);
						} else if (role === 1 && trailingTool) {
							toolName = trailingTool;
							sourceType = isReadLikeToolName(toolName)
								? "toolResult/read image"
								: "toolResult/other";
							recordToolResultBytes(toolName, 0, base64Bytes);
						}
						image_payload_bytes += base64Bytes;
						image_decoded_bytes += decodedBytes;
						other_bytes += 48 + Buffer.byteLength(mimeType, "utf8");
						images.push({
							image_hash: imageHash,
							mime_type: mimeType,
							decoded_bytes: decodedBytes,
							base64_bytes: base64Bytes,
							image_payload_bytes: base64Bytes,
							source_type: sourceType,
							tool_name: toolName,
						});
					}
				} else if (mf.field === 20 && mf.sub && mf.sub.byteLength > 0) {
					const sigB64 = Math.ceil(mf.sub.byteLength / 3) * 4;
					opaque_reasoning_bytes += sigB64;
					other_bytes += sigB64 + 24;
				}
			}
		}
	}

	const total_payload_bytes =
		system_bytes +
		user_text_bytes +
		assistant_text_bytes +
		tool_call_bytes +
		tool_result_bytes +
		image_payload_bytes +
		tool_schema_bytes +
		other_bytes;

	const results = Array.from(toolResultTotals.values())
		.sort((a, b) => b.text_bytes + b.image_bytes - (a.text_bytes + a.image_bytes))
		.slice(0, 32);

	return {
		genIdx,
		total_payload_bytes,
		json_payload_bytes: total_payload_bytes,
		system_bytes,
		user_text_bytes,
		assistant_text_bytes,
		tool_call_bytes,
		tool_result_bytes,
		image_payload_bytes,
		image_decoded_bytes,
		tool_schema_bytes,
		opaque_reasoning_bytes,
		other_bytes,
		text_content_utf8_bytes,
		image_count: images.length,
		images,
		results,
	};
}

/** 读取指定会话当前 `gen_metadata` 表的最大 `idx`（新建会话尚无记录时返回 `-1`） */
export async function readCurrentMaxSqliteGenIdx(
	config: BridgeConfig,
	agySessionId: string,
): Promise<number> {
	if (!agySessionId) return -1;
	const dbPath = path.join(resolveAgyConversationsDir(config), `${agySessionId}.db`);
	if (!fs.existsSync(dbPath)) return -1;
	const sqlite = await loadNodeSqlite();
	if (!sqlite) return -1;

	let db: import("node:sqlite").DatabaseSync | undefined;
	try {
		db = openSqliteWithTimeout(sqlite, dbPath, true);
		const row = db
			.prepare("SELECT COALESCE(MAX(idx), -1) AS maxIdx FROM gen_metadata")
			.get() as { maxIdx: number } | undefined;
		return typeof row?.maxIdx === "number" ? row.maxIdx : -1;
	} catch {
		return -1;
	} finally {
		try {
			db?.close();
		} catch {
			// 忽略
		}
	}
}

/** 以只读方式按代次提取上游请求快照，WAL 尚未落盘时短暂重试。 */
export async function readSqliteUpstreamRequestsSince(
	config: BridgeConfig,
	agySessionId: string,
	afterGenIdx: number,
	retryDelaysMs: readonly number[] = [20, 40],
): Promise<SqliteUpstreamQueryResult> {
	const empty: SqliteUpstreamQueryResult = { maxGenIdx: afterGenIdx, snapshots: [] };
	if (!agySessionId) return empty;
	const dbPath = path.join(resolveAgyConversationsDir(config), `${agySessionId}.db`);
	if (!fs.existsSync(dbPath)) return empty;
	const sqlite = await loadNodeSqlite();
	if (!sqlite) return empty;

	const probeOnce = (): SqliteUpstreamQueryResult => {
		let db: import("node:sqlite").DatabaseSync | undefined;
		try {
			db = openSqliteWithTimeout(sqlite, dbPath, true, 100);
			// 先读取索引，再逐条解析，避免同时加载多条可能含有大图的请求。
			const rows = db.prepare("SELECT idx FROM gen_metadata WHERE idx > ? ORDER BY idx").all(afterGenIdx) as { idx: number }[];
			const selectData = db.prepare("SELECT data FROM gen_metadata WHERE idx = ?");
			const snapshots: SqliteUpstreamRequestSnapshot[] = [];
			for (const { idx } of rows) {
				const row = selectData.get(idx) as { data?: Uint8Array | null } | undefined;
				const snapshot = row?.data?.length ? parseGenMetadataUpstreamRequest(row.data, idx) : undefined;
				if (snapshot) snapshots.push(snapshot);
			}
			return { snapshots, maxGenIdx: rows.at(-1)?.idx ?? afterGenIdx };
		} catch {
			return empty;
		} finally {
			try {
				db?.close();
			} catch {
				// 忽略
			}
		}
	};

	const first = probeOnce();
	if (first.maxGenIdx > afterGenIdx) return first;
	for (const delay of retryDelaysMs) {
		await new Promise((r) => setTimeout(r, delay));
		const next = probeOnce();
		if (next.maxGenIdx > afterGenIdx) return next;
	}
	return empty;
}

function sleepWithAbort(ms: number, signal?: AbortSignal): Promise<void> {
	if (signal?.aborted) return Promise.resolve();
	return new Promise<void>((resolve) => {
		const timer = setTimeout(() => {
			signal?.removeEventListener("abort", onAbort);
			resolve();
		}, ms);
		const onAbort = () => {
			clearTimeout(timer);
			resolve();
		};
		signal?.addEventListener("abort", onAbort, { once: true });
	});
}

/**
 * 在工具边界切入用户转向消息（`steer`）前，等待刚结算的 loopback HTTP 工具结果落盘为非进行中状态（`status != 1`），
 * 确保随后的 `session/cancel` 不会误冲掉已完成工具的持久化输出。
 */
export async function waitForSqliteToolStepsSettled(
	config: BridgeConfig,
	agySessionId: string,
	maxWaitMs = 160,
	signal?: AbortSignal,
): Promise<void> {
	if (signal?.aborted) return;
	const dbPath = agySessionId
		? path.join(resolveAgyConversationsDir(config), `${agySessionId}.db`)
		: "";
	if (!dbPath || !fs.existsSync(dbPath)) {
		await sleepWithAbort(25, signal);
		return;
	}
	const sqlite = await loadNodeSqlite();
	if (!sqlite) {
		await sleepWithAbort(25, signal);
		return;
	}

	await sleepWithAbort(20, signal);
	if (signal?.aborted) return;
	const deadline = Date.now() + Math.max(20, maxWaitMs - 20);
	while (Date.now() < deadline && !signal?.aborted) {
		let hasRunningTool = false;
		let db: import("node:sqlite").DatabaseSync | undefined;
		try {
			db = openSqliteWithTimeout(sqlite, dbPath, true, 200);
			const busy = db
				.prepare(
					"SELECT 1 AS busy FROM steps WHERE step_type != 15 AND step_type != 14 AND status IN (1, 2, 8, 9, 11) LIMIT 1",
				)
				.get() as { busy?: number } | undefined;
			hasRunningTool = busy?.busy === 1;
		} catch {
			hasRunningTool = false;
		} finally {
			try {
				db?.close();
			} catch {
				// 忽略
			}
		}
		if (!hasRunningTool) {
			return;
		}
		await sleepWithAbort(15, signal);
	}
}

function readSqliteWatermarks(db: import("node:sqlite").DatabaseSync): Omit<SqliteDbCheckpoint, "fingerprint"> {
	return db.prepare(`SELECT
		(SELECT COALESCE(MAX(idx) + 1, 0) FROM steps) AS steps,
		(SELECT COALESCE(MAX(idx) + 1, 0) FROM gen_metadata) AS generations,
		(SELECT COALESCE(MAX(idx) + 1, 0) FROM executor_metadata) AS executions
	`).get() as Omit<SqliteDbCheckpoint, "fingerprint">;
}

/**
 * 以只读模式采集 AGY 会话 SQLite 数据库的当前高水位检查点。
 * 遇到文件不存在、WAL 锁冲突或跨版本表结构差异时静默返回 `undefined`。
 */
export async function captureSqliteCheckpoint(
	config: BridgeConfig,
	agySessionId: string,
): Promise<SqliteDbCheckpoint | undefined> {
	if (!agySessionId) return undefined;
	const dbPath = path.join(resolveAgyConversationsDir(config), `${agySessionId}.db`);
	if (!fs.existsSync(dbPath)) {
		return undefined;
	}

	const sqlite = await loadNodeSqlite();
	if (!sqlite) return undefined;

	let db: import("node:sqlite").DatabaseSync | undefined;
	try {
		db = openSqliteWithTimeout(sqlite, dbPath, true);
		if (!verifyRequiredTables(db)) {
			return undefined;
		}

		// 水位和步骤指纹取自同一个 WAL 读快照。
		db.exec("BEGIN");
		const watermarks = readSqliteWatermarks(db);
		if (watermarks.steps <= 0) return undefined;
		return { ...watermarks, fingerprint: computeStepsPrefixFingerprint(db, watermarks.steps) };
	} catch {
		return undefined;
	} finally {
		try {
			db?.close();
		} catch {
			// 忽略关闭异常
		}
	}
}

/**
 * 基于 `VACUUM INTO` 只读副本导出与水位截断，从历史锚点分叉出全新的 AGY 会话数据库文件。
 * 严格遵循只读原库原则；若校验不通过或出现任何文件锁异常，立即清理临时副本并返回 `undefined` 以便调用方无感降级至 `FreshReplay`。
 */
export async function forkSqliteConversationAtCheckpoint(
	config: BridgeConfig,
	sourceSessionId: string,
	checkpoint: SqliteDbCheckpoint,
): Promise<string | undefined> {
	if (!config.enableSqliteFork) {
		return undefined;
	}
	const convDir = resolveAgyConversationsDir(config);
	const sourceDbPath = path.join(convDir, `${sourceSessionId}.db`);
	if (!fs.existsSync(sourceDbPath)) {
		return undefined;
	}

	const sqlite = await loadNodeSqlite();
	if (!sqlite) return undefined;

	const forkedSessionId = crypto.randomUUID();
	const targetDbPath = path.join(convDir, `${forkedSessionId}.db`);
	const escapedTarget = targetDbPath.replace(/'/g, "''");

	let srcDb: import("node:sqlite").DatabaseSync | undefined;
	try {
		srcDb = openSqliteWithTimeout(sqlite, sourceDbPath, true);
		if (!verifyRequiredTables(srcDb)) {
			return undefined;
		}
		srcDb.exec(`VACUUM INTO '${escapedTarget}'`);
	} catch {
		cleanupDbFilesSafe(targetDbPath);
		return undefined;
	} finally {
		try {
			srcDb?.close();
		} catch {
			// 忽略
		}
	}

	let origTrajectoryId: string | undefined;
	let dstDb: import("node:sqlite").DatabaseSync | undefined;
	try {
		dstDb = openSqliteWithTimeout(sqlite, targetDbPath, false);
		// 在副本上校验检查点，原库可以在复制期间继续接收写入。
		const watermarks = readSqliteWatermarks(dstDb);
		if (
			watermarks.steps < checkpoint.steps ||
			watermarks.generations < checkpoint.generations ||
			watermarks.executions < checkpoint.executions ||
			computeStepsPrefixFingerprint(dstDb, checkpoint.steps) !== checkpoint.fingerprint
		) {
			throw new Error("SQLite 会话副本与历史检查点不匹配");
		}
		const origMeta = dstDb
			.prepare("SELECT trajectory_id FROM trajectory_meta LIMIT 1")
			.get() as { trajectory_id?: string } | undefined;
		origTrajectoryId = origMeta?.trajectory_id;
		dstDb.exec("BEGIN IMMEDIATE");
		dstDb.prepare("DELETE FROM steps WHERE idx >= ?").run(checkpoint.steps);
		dstDb.prepare("DELETE FROM parent_references WHERE idx >= ?").run(checkpoint.steps);
		const hasBattleTable = dstDb
			.prepare("SELECT 1 AS ok FROM sqlite_master WHERE type = 'table' AND name = 'battle_mode_infos'")
			.get();
		if (hasBattleTable) {
			dstDb.prepare("DELETE FROM battle_mode_infos WHERE idx >= ?").run(checkpoint.steps);
		}
		dstDb.prepare("DELETE FROM gen_metadata WHERE idx >= ?").run(checkpoint.generations);
		dstDb.prepare("DELETE FROM executor_metadata WHERE idx >= ?").run(checkpoint.executions);
		dstDb
			.prepare("UPDATE trajectory_meta SET trajectory_id = ?, cascade_id = ?")
			.run(forkedSessionId, forkedSessionId);
		rewriteMetadataBlobUuids(dstDb, [sourceSessionId, origTrajectoryId], forkedSessionId);
		dstDb.exec("COMMIT");
		return forkedSessionId;
	} catch {
		try {
			dstDb?.close();
		} catch {
			// 忽略关闭异常
		}
		dstDb = undefined;
		cleanupDbFilesSafe(targetDbPath);
		return undefined;
	} finally {
		try {
			dstDb?.close();
		} catch {
			// 忽略关闭异常
		}
	}
}

const CORTEX_STEP_TYPE_USER_INPUT = 14;
const CORTEX_STEP_TYPE_PLANNER_RESPONSE = 15;
const CORTEX_STEP_STATUS_DONE = 3;
const CORTEX_TRAJECTORY_TYPE_INTERACTIVE_CASCADE = 4;
const CORTEX_TRAJECTORY_SOURCE_CLI = 17;

function encodeProtobufVarint(value: number | bigint): Buffer {
	let v = typeof value === "bigint" ? value : BigInt(value);
	const out: number[] = [];
	while (v >= 0x80n) {
		out.push(Number((v & 0x7fn) | 0x80n));
		v >>= 7n;
	}
	out.push(Number(v));
	return Buffer.from(out);
}

function encodeProtobufVarintField(fieldNo: number, value: number | bigint): Buffer {
	return Buffer.concat([encodeProtobufVarint((fieldNo << 3) | 0), encodeProtobufVarint(value)]);
}

function encodeProtobufBytesField(fieldNo: number, payload: Buffer | string): Buffer {
	const buf = Buffer.isBuffer(payload) ? payload : Buffer.from(payload, "utf8");
	return Buffer.concat([
		encodeProtobufVarint((fieldNo << 3) | 2),
		encodeProtobufVarint(buf.length),
		buf,
	]);
}

/** 构造 AGY `CortexStep`（`USER_INPUT`）最小标准 Protobuf 载荷（支持可选内联图片媒体 `f19.f9`） */
export function encodeUserInputStepPayload(
	text: string,
	images?: readonly { mimeType: string; bytes: Buffer | Uint8Array }[],
): Buffer {
	// CortexStepUserInput: field 2 = user_response, field 3 = items (TextOrScopeItem { field 1 = text }), field 9 = media { field 1 = mime, field 2 = data }
	const innerParts: Buffer[] = [];
	if (text.length > 0) {
		const textItem = encodeProtobufBytesField(1, text);
		innerParts.push(encodeProtobufBytesField(2, text), encodeProtobufBytesField(3, textItem));
	}
	if (images && images.length > 0) {
		for (const img of images) {
			const media = Buffer.concat([
				encodeProtobufBytesField(1, img.mimeType),
				encodeProtobufBytesField(2, Buffer.from(img.bytes)),
			]);
			innerParts.push(encodeProtobufBytesField(9, media));
		}
	}
	const userInput = Buffer.concat(innerParts);
	return Buffer.concat([
		encodeProtobufVarintField(1, CORTEX_STEP_TYPE_USER_INPUT),
		encodeProtobufVarintField(4, CORTEX_STEP_STATUS_DONE),
		encodeProtobufBytesField(19, userInput),
	]);
}

/** 构造 AGY `CortexStep`（`PLANNER_RESPONSE`）最小标准 Protobuf 载荷（`f20.f3 = thinking`、`f20.f7 = repeated ToolCall`） */
export function encodePlannerResponseStepPayload(
	text: string,
	options?: { toolCallId?: string; toolName?: string; thinking?: string },
): Buffer {
	// CortexStepPlannerResponse: field 1 = response, field 3 = thinking, field 7 = repeated ToolCall, field 8 = modified_response
	const innerParts: Buffer[] = [];
	if (text.length > 0) {
		innerParts.push(encodeProtobufBytesField(1, text), encodeProtobufBytesField(8, text));
	}
	if (options?.thinking && options.thinking.length > 0) {
		innerParts.push(encodeProtobufBytesField(3, options.thinking));
	}
	if (options?.toolCallId || options?.toolName) {
		const tcParts: Buffer[] = [];
		if (options.toolCallId) {
			tcParts.push(encodeProtobufBytesField(1, options.toolCallId));
		}
		if (options.toolName) {
			tcParts.push(encodeProtobufBytesField(2, options.toolName));
		}
		innerParts.push(encodeProtobufBytesField(7, Buffer.concat(tcParts)));
	}
	const plannerResponse = Buffer.concat(innerParts);
	return Buffer.concat([
		encodeProtobufVarintField(1, CORTEX_STEP_TYPE_PLANNER_RESPONSE),
		encodeProtobufVarintField(4, CORTEX_STEP_STATUS_DONE),
		encodeProtobufBytesField(20, plannerResponse),
	]);
}

/**
 * 校验已有本地会话库是否携带有效的 `trajectory_metadata_blob`（以及 `pi-tools` 模式下必需的 `pi-bridge` 标识）。
 * 用于在恢复或分叉历史锚点前自动识别并隔离旧版无元数据裸库，避免 `session/resume` 回退启用 Antigravity 原生内置工具。
 */
export async function hasValidAgentMetadataBlob(
	config: BridgeConfig,
	agySessionId: string,
	requiredAgentSubstring?: string,
): Promise<boolean> {
	if (!agySessionId) return true;
	const dbPath = path.join(resolveAgyConversationsDir(config), `${agySessionId}.db`);
	if (!fs.existsSync(dbPath)) {
		return true;
	}
	const sqlite = await loadNodeSqlite();
	if (!sqlite) return true;

	let db: import("node:sqlite").DatabaseSync | undefined;
	try {
		db = openSqliteWithTimeout(sqlite, dbPath, true, 500);
		const hasBlobTable = db
			.prepare(
				"SELECT 1 AS ok FROM sqlite_master WHERE type = 'table' AND name = 'trajectory_metadata_blob'",
			)
			.get();
		if (!hasBlobTable) {
			return true;
		}
		const rows = db
			.prepare("SELECT data FROM trajectory_metadata_blob WHERE data IS NOT NULL AND length(data) > 0")
			.all() as Array<{ data: Uint8Array }>;
		if (rows.length === 0) {
			return false;
		}
		if (requiredAgentSubstring) {
			return rows.some((row) =>
				Buffer.from(row.data).toString("utf8").includes(requiredAgentSubstring),
			);
		}
		return true;
	} catch {
		return true;
	} finally {
		try {
			db?.close();
		} catch {
			// 忽略
		}
	}
}

/**
 * 在克隆出的 `.db` 的 `trajectory_metadata_blob` 中将旧 UUID 等长替换为新 UUID。
 * 仅对长度完全相等的 ASCII UUID 执行原位字节替换，不破坏 Protobuf 长度前缀编码。
 */
function rewriteMetadataBlobUuids(
	db: import("node:sqlite").DatabaseSync,
	oldIds: readonly (string | undefined)[],
	newId: string,
): void {
	const hasBlobTable = db
		.prepare(
			"SELECT 1 AS ok FROM sqlite_master WHERE type = 'table' AND name = 'trajectory_metadata_blob'",
		)
		.get();
	if (!hasBlobTable) return;

	const targets = Array.from(
		new Set(
			oldIds.filter(
				(id): id is string =>
					typeof id === "string" && id.length === newId.length && id !== newId,
			),
		),
	);
	if (targets.length === 0) return;

	const newBytes = Buffer.from(newId, "ascii");
	const rows = db
		.prepare("SELECT id, data FROM trajectory_metadata_blob WHERE data IS NOT NULL")
		.all() as Array<{ id: string; data: Uint8Array }>;
	const updateStmt = db.prepare("UPDATE trajectory_metadata_blob SET data = ? WHERE id = ?");

	for (const row of rows) {
		const buf = Buffer.from(row.data);
		let changed = false;
		for (const oldId of targets) {
			const oldBytes = Buffer.from(oldId, "ascii");
			let offset = 0;
			while ((offset = buf.indexOf(oldBytes, offset)) !== -1) {
				newBytes.copy(buf, offset);
				offset += newBytes.length;
				changed = true;
			}
		}
		if (changed) {
			updateStmt.run(buf, row.id);
		}
	}
}

/**
 * 基于刚刚由官方 `agy session/new` 创建的空白模板会话数据库，通过只读 `VACUUM INTO` 克隆出全新 UUID 的
 * 会话库并写入多步预注入 `(USER_INPUT, PLANNER_RESPONSE)` 历史分片。
 *
 * 与从零建表不同，该方法完整保留 `agy` 原生写入 `trajectory_metadata_blob` 的 `CustomAgentSpec`
 * （如 `pi-tools` 模式下的 `pi-bridge` 禁用内置工具与默认组件规格、挂载插件、工作区 URI 与权限策略），
 * 防止 `session/resume` 找不到 Agent 元数据时回退启用 Antigravity 原生内置工具与工作流。
 */
export async function cloneTemplateSqliteConversationWithPreload(
	config: BridgeConfig,
	templateSessionId: string,
	turns: readonly PreloadedSqliteTurn[],
	options?: { signal?: AbortSignal },
): Promise<string | undefined> {
	if (!config.enableSqliteFork || !templateSessionId || turns.length === 0) {
		return undefined;
	}
	const sqlite = await loadNodeSqlite();
	if (!sqlite) return undefined;

	const convDir = resolveAgyConversationsDir(config);
	const templateDbPath = path.join(convDir, `${templateSessionId}.db`);

	// 等待刚刚关闭的模板会话完成 SQLite/WAL 落盘（最长 1200ms，快速轮询并响应取消信号）
	const deadline = Date.now() + 1_200;
	let templateReady = false;
	while (!options?.signal?.aborted) {
		if (fs.existsSync(templateDbPath)) {
			let probeDb: import("node:sqlite").DatabaseSync | undefined;
			try {
				probeDb = openSqliteWithTimeout(sqlite, templateDbPath, true, 300);
				if (verifyRequiredTables(probeDb)) {
					const hasBlobTable = probeDb
						.prepare(
							"SELECT 1 AS ok FROM sqlite_master WHERE type = 'table' AND name = 'trajectory_metadata_blob'",
						)
						.get();
					if (hasBlobTable) {
						const blobRow = probeDb
							.prepare(
								"SELECT count(*) AS c FROM trajectory_metadata_blob WHERE data IS NOT NULL AND length(data) > 0",
							)
							.get() as { c?: number } | undefined;
						if (Number(blobRow?.c ?? 0) > 0) {
							templateReady = true;
							break;
						}
					}
				}
			} catch {
				// 模板仍在 WAL 刷盘中，短等后重试
			} finally {
				try {
					probeDb?.close();
				} catch {
					// 忽略
				}
			}
		}
		if (Date.now() >= deadline) {
			break;
		}
		await sleepWithAbort(20, options?.signal);
	}

	if (!templateReady || options?.signal?.aborted) {
		return undefined;
	}

	const clonedSessionId = crypto.randomUUID();
	const targetDbPath = path.join(convDir, `${clonedSessionId}.db`);
	const escapedTarget = targetDbPath.replace(/'/g, "''");

	let srcDb: import("node:sqlite").DatabaseSync | undefined;
	try {
		srcDb = openSqliteWithTimeout(sqlite, templateDbPath, true);
		srcDb.exec(`VACUUM INTO '${escapedTarget}'`);
	} catch {
		cleanupDbFilesSafe(targetDbPath);
		return undefined;
	} finally {
		try {
			srcDb?.close();
		} catch {
			// 忽略
		}
	}

	let dstDb: import("node:sqlite").DatabaseSync | undefined;
	try {
		dstDb = openSqliteWithTimeout(sqlite, targetDbPath, false);
		const origMeta = dstDb
			.prepare("SELECT trajectory_id FROM trajectory_meta LIMIT 1")
			.get() as { trajectory_id?: string } | undefined;

		dstDb.exec("BEGIN IMMEDIATE");
		dstDb.prepare("DELETE FROM steps").run();
		dstDb.prepare("DELETE FROM parent_references").run();
		const hasBattleTable = dstDb
			.prepare("SELECT 1 AS ok FROM sqlite_master WHERE type = 'table' AND name = 'battle_mode_infos'")
			.get();
		if (hasBattleTable) {
			dstDb.prepare("DELETE FROM battle_mode_infos").run();
		}
		dstDb.prepare("DELETE FROM gen_metadata").run();
		dstDb.prepare("DELETE FROM executor_metadata").run();
		dstDb
			.prepare("UPDATE trajectory_meta SET trajectory_id = ?, cascade_id = ?")
			.run(clonedSessionId, clonedSessionId);
		rewriteMetadataBlobUuids(
			dstDb,
			[templateSessionId, origMeta?.trajectory_id],
			clonedSessionId,
		);

		const insertStep = dstDb.prepare(
			"INSERT INTO steps (idx, step_type, status, has_subtrajectory, step_payload, step_format) VALUES (?, ?, ?, 0, ?, 0)",
		);
		let idx = 0;
		for (const turn of turns) {
			insertStep.run(
				idx++,
				CORTEX_STEP_TYPE_USER_INPUT,
				CORTEX_STEP_STATUS_DONE,
				encodeUserInputStepPayload(turn.userText),
			);
			insertStep.run(
				idx++,
				CORTEX_STEP_TYPE_PLANNER_RESPONSE,
				CORTEX_STEP_STATUS_DONE,
				encodePlannerResponseStepPayload(turn.assistantAckText),
			);
		}
		dstDb.exec("COMMIT");
		return clonedSessionId;
	} catch {
		try {
			dstDb?.exec("ROLLBACK");
		} catch {
			// 忽略
		}
		try {
			dstDb?.close();
		} catch {
			// 忽略
		}
		dstDb = undefined;
		cleanupDbFilesSafe(targetDbPath);
		return undefined;
	} finally {
		try {
			dstDb?.close();
		} catch {
			// 忽略
		}
	}
}

/**
 * 新建一个独立 UUID 的 AGY 本地 SQLite 会话数据库，并将超长历史的多个安全分片以
 * `(USER_INPUT, PLANNER_RESPONSE)` 交替步预注入 `steps` 表（底层最小建库实现；生产路径请优先使用
 * `cloneTemplateSqliteConversationWithPreload` 以保留 `agy` 原生 `trajectory_metadata_blob` Agent 规格）。
 */
export async function createPreloadedSqliteConversation(
	config: BridgeConfig,
	turns: readonly PreloadedSqliteTurn[],
): Promise<string | undefined> {
	if (!config.enableSqliteFork || turns.length === 0) {
		return undefined;
	}

	const sqlite = await loadNodeSqlite();
	if (!sqlite) return undefined;

	const convDir = resolveAgyConversationsDir(config);
	try {
		fs.mkdirSync(convDir, { recursive: true });
	} catch {
		return undefined;
	}

	const sessionId = crypto.randomUUID();
	const dbPath = path.join(convDir, `${sessionId}.db`);

	let db: import("node:sqlite").DatabaseSync | undefined;
	try {
		db = openSqliteWithTimeout(sqlite, dbPath, false);
		db.exec(`
			PRAGMA user_version = 1;
			CREATE TABLE trajectory_meta (
				trajectory_id text,
				cascade_id text,
				trajectory_type integer,
				source integer,
				PRIMARY KEY (trajectory_id)
			);
			CREATE TABLE steps (
				idx integer,
				step_type integer NOT NULL DEFAULT 0,
				status integer NOT NULL DEFAULT 0,
				has_subtrajectory numeric NOT NULL DEFAULT false,
				metadata blob,
				error_details blob,
				permissions blob,
				task_details blob,
				render_info blob,
				step_payload blob,
				step_format integer NOT NULL DEFAULT 0,
				PRIMARY KEY (idx)
			);
			CREATE INDEX idx_steps_status ON steps(status);
			CREATE INDEX idx_steps_step_type ON steps(step_type);
			CREATE TABLE gen_metadata (
				idx integer,
				data blob,
				size integer NOT NULL DEFAULT 0,
				PRIMARY KEY (idx)
			);
			CREATE TABLE executor_metadata (
				idx integer,
				data blob,
				PRIMARY KEY (idx)
			);
			CREATE TABLE parent_references (
				idx integer,
				data blob,
				PRIMARY KEY (idx)
			);
			CREATE TABLE trajectory_metadata_blob (
				id text DEFAULT "main",
				data blob,
				PRIMARY KEY (id)
			);
			CREATE TABLE battle_mode_infos (
				idx integer,
				data blob,
				PRIMARY KEY (idx)
			);
		`);

		db.exec("BEGIN IMMEDIATE");
		db.prepare(
			"INSERT INTO trajectory_meta (trajectory_id, cascade_id, trajectory_type, source) VALUES (?, ?, ?, ?)",
		).run(
			sessionId,
			sessionId,
			CORTEX_TRAJECTORY_TYPE_INTERACTIVE_CASCADE,
			CORTEX_TRAJECTORY_SOURCE_CLI,
		);

		const insertStep = db.prepare(
			"INSERT INTO steps (idx, step_type, status, has_subtrajectory, step_payload, step_format) VALUES (?, ?, ?, 0, ?, 0)",
		);
		let idx = 0;
		for (const turn of turns) {
			insertStep.run(
				idx++,
				CORTEX_STEP_TYPE_USER_INPUT,
				CORTEX_STEP_STATUS_DONE,
				encodeUserInputStepPayload(turn.userText),
			);
			insertStep.run(
				idx++,
				CORTEX_STEP_TYPE_PLANNER_RESPONSE,
				CORTEX_STEP_STATUS_DONE,
				encodePlannerResponseStepPayload(turn.assistantAckText),
			);
		}
		db.exec("COMMIT");
		return sessionId;
	} catch {
		try {
			db?.exec("ROLLBACK");
		} catch {
			// 忽略
		}
		try {
			db?.close();
		} catch {
			// 忽略
		}
		db = undefined;
		cleanupDbFilesSafe(dbPath);
		return undefined;
	} finally {
		try {
			db?.close();
		} catch {
			// 忽略
		}
	}
}

/**
 * 向刚通过 `forkSqliteConversationAtCheckpoint` 克隆出的新分叉 `.db` 末尾追加预注入分片步。
 * 仅用于尚未被 `agy` 打开的新分叉副本，严禁对正在运行的原库直接调用。
 */
export async function appendPreloadedTurnsToSqliteConversation(
	config: BridgeConfig,
	forkedSessionId: string,
	turns: readonly PreloadedSqliteTurn[],
): Promise<boolean> {
	if (!config.enableSqliteFork || !forkedSessionId || turns.length === 0) {
		return false;
	}
	const dbPath = path.join(resolveAgyConversationsDir(config), `${forkedSessionId}.db`);
	if (!fs.existsSync(dbPath)) {
		return false;
	}
	const sqlite = await loadNodeSqlite();
	if (!sqlite) return false;

	let db: import("node:sqlite").DatabaseSync | undefined;
	try {
		db = openSqliteWithTimeout(sqlite, dbPath, false);
		if (!verifyRequiredTables(db)) {
			return false;
		}
		const lastRow = db
			.prepare("SELECT idx, step_type FROM steps ORDER BY idx DESC LIMIT 1")
			.get() as { idx?: number; step_type?: number } | undefined;
		let nextIdx = typeof lastRow?.idx === "number" ? lastRow.idx + 1 : 0;

		db.exec("BEGIN IMMEDIATE");
		const insertStep = db.prepare(
			"INSERT INTO steps (idx, step_type, status, has_subtrajectory, step_payload, step_format) VALUES (?, ?, ?, 0, ?, 0)",
		);
		// 若原分叉尾部停在 USER_INPUT，先补一条中性 PLANNER_RESPONSE 保持严格交替角色合法性
		if (lastRow?.step_type === CORTEX_STEP_TYPE_USER_INPUT) {
			insertStep.run(
				nextIdx++,
				CORTEX_STEP_TYPE_PLANNER_RESPONSE,
				CORTEX_STEP_STATUS_DONE,
				encodePlannerResponseStepPayload("Continuing session context."),
			);
		}
		for (const turn of turns) {
			insertStep.run(
				nextIdx++,
				CORTEX_STEP_TYPE_USER_INPUT,
				CORTEX_STEP_STATUS_DONE,
				encodeUserInputStepPayload(turn.userText),
			);
			insertStep.run(
				nextIdx++,
				CORTEX_STEP_TYPE_PLANNER_RESPONSE,
				CORTEX_STEP_STATUS_DONE,
				encodePlannerResponseStepPayload(turn.assistantAckText),
			);
		}
		db.exec("COMMIT");
		return true;
	} catch {
		try {
			db?.exec("ROLLBACK");
		} catch {
			// 忽略
		}
		return false;
	} finally {
		try {
			db?.close();
		} catch {
			// 忽略
		}
	}
}

function cleanupDbFilesSafe(baseDbPath: string): void {
	for (const ext of ["", "-wal", "-shm", "-journal"]) {
		try {
			const candidate = `${baseDbPath}${ext}`;
			if (fs.existsSync(candidate)) {
				fs.unlinkSync(candidate);
			}
		} catch {
			// 忽略
		}
	}
}
