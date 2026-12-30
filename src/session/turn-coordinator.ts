import * as crypto from "node:crypto";
import * as fs from "node:fs";
import {
	getCurrentTools,
	type Api,
	type AssistantMessage,
	type AssistantMessageEventStream,
	type ImageContent,
	type Message,
	type Model,
	type SimpleStreamOptions,
	type TextContent,
	type Tool,
	type ToolResultMessage,
	type TranscriptContext,
	type Usage,
	type UserMessage,
} from "@earendil-works/pi-ai";
import {
	convertToLlm,
	type ExtensionAPI,
	type ExtensionContext,
	type SessionBeforeCompactEvent,
	type SessionBeforeCompactResult,
	type SessionCompactEvent,
} from "@earendil-works/pi-coding-agent";
import {
	computeAgyAuthStateFingerprint,
	isQuotaErrorMessage,
	isQuotaOrAuthError,
} from "../acp/auth-state.ts";
import {
	AcpRpcError,
	BRIDGE_AGENT_NAME,
	type AcpClientConnection,
	type AcpProcessManager,
} from "../acp/process-manager.ts";
import type {
	AcpAvailableModel,
	AcpConfigOption,
	AcpElicitationCreateParams,
	AcpMcpServerSpec,
	AcpPermissionOption,
	AcpPromptBlock,
	AcpPromptResponse,
	AcpPromptUsage,
	AcpRequestPermissionParams,
	AcpSessionNewResult,
	AcpSessionResumeResult,
	AcpSessionUpdateNotification,
	AcpSessionUpdatePayload,
	AcpSetConfigOptionResult,
	AcpTierInfo,
} from "../acp/protocol.ts";
import {
	ANTIGRAVITY_PROVIDER_ID,
	getObservedContextWindow,
	getRegisteredModelBaseMetadata,
	isVirtualModelSelection,
	learnObservedCheckpointCeiling,
	normalizeReportedContextWindow,
	persistObservedModelLimitToCatalog,
	recordObservedContextWindow,
	removeEmptyProbeSessionFiles,
	resolveAgyContextWindow,
	resolveSessionModelSelection,
	setActiveObservedAuthFingerprint,
} from "../catalog/model-discovery.ts";
import {
	type BridgeConfig,
	resolveEffectiveFlags,
	type ToolMode,
} from "../config.ts";
import {
	LocalHttpMcpBridge,
	MCP_SERVER_NAME,
	type ParkedToolCall,
	toExposedMcpToolName,
} from "../mcp/http-mcp-bridge.ts";
import {
	computeToolsFingerprint,
	filterToolsForHostMcpBridge,
	loadDirectPiMcpServerSpecs,
} from "../mcp/pi-mcp-forwarder.ts";
import {
	convertAcpUsageToPiUsage,
	createZeroUsage,
	StepStreamWriter,
} from "../stream/event-mapper.ts";
import type { AgyTurnMirrorBroker, DetachedMirrorCall } from "../tools/agy-mirror-tools.ts";
import {
	BACKGROUND_TASKS_WIDGET_KEY,
	formatBackgroundTaskFinishedNotice,
	formatBackgroundTaskWidgetLines,
	formatDetachedAgentMessageNotice,
} from "../ui/background-tasks.ts";
import {
	updateAntigravityStatusBar,
	type RuntimeTelemetrySnapshot,
} from "../ui/status-bar.ts";
import {
	AGY_SESSION_ANCHOR_CUSTOM_TYPE,
	type AgySessionAnchor,
	type BackendCheckpointAnchor,
	type ExpectedStepInputEvidence,
	type SqlitePostCheckpointStepsSummary,
	type SqliteUpstreamRequestSnapshot,
	type VerifiedStepBoundaryAnchor,
	appendPreloadedTurnsToSqliteConversation,
	captureSqliteCheckpoint,
	cloneTemplateSqliteConversationWithPreload,
	findBranchAnchorForHistory,
	findLatestBackendCheckpointForHistory,
	forkSqliteConversationAtCheckpoint,
	hasIncompleteSqliteConversationSchema,
	hasLocalConversationDb,
	hasPersistedReplayUserStepBetween,
	hasValidAgentMetadataBlob,
	readCurrentMaxSqliteCheckpointStepIdx,
	readCurrentMaxSqliteGenIdx,
	readCurrentMaxSqlitePlannerStepIdx,
	readCurrentMaxSqliteStepIdx,
	readLatestSqliteCheckpointStep,
	readLatestSqliteCheckpointStepStatus,
	readSqliteCheckpointSummaryAtStep,
	readSqliteNativeToolResultByCallId,
	readSqliteUpstreamRequestsSince,
	readSqliteGenerationUsagesSince,
	readSqliteGenerationUsagesSinceWithRetry,
	verifyPlannerStepMatchesAssistant,
	verifyStepInputPersistedBeforeCheckpoint,
	waitForSqliteToolStepsSettled,
} from "./checkpoint-sync.ts";
import {
	AgyBackgroundTaskTracker,
	type BackgroundTaskRecord,
	lookupBackgroundTaskDetails,
	readTaskLogLastLine,
} from "./background-tasks.ts";
import { prepareCustomizationMount } from "./customization-mounter.ts";
import {
	buildDetachedToolResultBlocks,
	buildFreshReplayPlan,
	buildPromptBlocksPreloadPlan,
	buildReplayContinuationToolResultBlocks,
	computeStrictCompactionDigest,
	computeTranscriptDigest,
	convertUserMessagesToPromptBlocks,
	estimateReplayHistoryTokens,
	estimateStepTokens,
	exceedsSafeSingleStepBudget,
	extractAuxiliaryTaskInstructions,
	extractVisibleMessages,
	inspectTrafficOptProjectionState,
	isAuxiliarySingleTurnRequest,
	measurePromptBlocksSize,
	type PreloadedSqliteTurn,
	type TrafficOptProjectionState,
} from "./reconcile.ts";

type PumpQueueItem =
	| { kind: "acp_update"; update: AcpSessionUpdatePayload }
	| { kind: "mcp_parked"; call: ParkedToolCall }
	| { kind: "prompt_done"; response: AcpPromptResponse }
	| { kind: "prompt_error"; error: unknown };

/** 异步 FIFO 事件队列，驱动单个原生 ACP Turn 跨多个 Pi `streamSimple` 步无缝流转 */
class AsyncEventQueue<T> {
	private readonly items: T[] = [];
	private readonly resolvers: Array<(item: T) => void> = [];

	push(item: T): void {
		const waiter = this.resolvers.shift();
		if (waiter) {
			waiter(item);
		} else {
			this.items.push(item);
		}
	}

	shift(signal?: AbortSignal): Promise<T> {
		const next = this.items.shift();
		if (next !== undefined) {
			return Promise.resolve(next);
		}
		if (signal?.aborted) {
			return Promise.reject(signal.reason ?? new Error("Aborted"));
		}

		return new Promise<T>((resolve, reject) => {
			const wrapped = (val: T) => {
				cleanup?.();
				resolve(val);
			};
			let cleanup: (() => void) | undefined;
			if (signal) {
				const onAbort = () => {
					const idx = this.resolvers.indexOf(wrapped);
					if (idx !== -1) this.resolvers.splice(idx, 1);
					reject(signal.reason ?? new Error("Aborted"));
				};
				signal.addEventListener("abort", onAbort, { once: true });
				cleanup = () => signal.removeEventListener("abort", onAbort);
			}
			this.resolvers.push(wrapped);
		});
	}

	peek(): T | undefined {
		return this.items[0];
	}

	some(predicate: (item: T) => boolean): boolean {
		return this.items.some(predicate);
	}

	drainAll(): T[] {
		return this.items.splice(0, this.items.length);
	}
}

/**
 * `agy acp` 内部在 `mcpToolCall.callTool` 中将 `McpToolConfig.MaxOutputBytes` 硬编码为 10,240 字节：
 * - 解码后超过该阈值的宿主 MCP 返回图片会被丢弃内联像素；
 * - 超过该阈值的宿主 MCP 返回文本会被掐头去尾截断并转存至外部临时文件，导致大文件读取与结构化输出往返翻倍。
 * 留出安全余量：大于 9,600 字节的图片或大于 9,200 UTF-8 字节的文本在同批工具结算后自动切入同一热会话 `session/prompt` 完整投递。
 */
const AGY_MCP_INLINE_IMAGE_SAFE_BYTES = 9_600;
const AGY_MCP_INLINE_TEXT_SAFE_BYTES = 9_200;
const MAX_AUTO_CONTINUED_TURN_REQUESTS = 3;

interface DeferredMcpToolPayload {
	toolCallId: string;
	toolName: string;
	isError: boolean;
	texts: string[];
	images: ImageContent[];
}

function getDecodedBase64Bytes(data: string): number {
	return Buffer.byteLength(data, "base64");
}

function buildDeferredMcpOutputPromptBlocks(
	payloads: readonly DeferredMcpToolPayload[],
	includeContinueNote: boolean,
): AcpPromptBlock[] {
	const blocks: AcpPromptBlock[] = [];
	let hasAnyText = false;
	let hasAnyImages = false;
	for (const item of payloads) {
		const status = item.isError ? "error" : "ok";
		if (item.texts.length > 0) {
			hasAnyText = true;
			const body = item.texts.join("\n");
			const imageNote =
				item.images.length > 0
					? `\n[Attached ${item.images.length} image(s) from tool "${item.toolName}" below]`
					: "";
			blocks.push({
				type: "text",
				text: `<tool_result id="${item.toolCallId}" tool="${item.toolName}" status="${status}">\n${body}${imageNote}\n</tool_result>`,
			});
		} else if (item.images.length > 0) {
			blocks.push({
				type: "text",
				text: `<tool_result id="${item.toolCallId}" tool="${item.toolName}" status="${status}">\n[Attached ${item.images.length} image(s) from tool "${item.toolName}" delivered via multimodal prompt]\n</tool_result>`,
			});
		}
		for (const img of item.images) {
			hasAnyImages = true;
			blocks.push({
				type: "image",
				data: img.data,
				mimeType: img.mimeType,
			});
		}
	}
	if (includeContinueNote && blocks.length > 0) {
		blocks.push({
			type: "text",
			text:
				hasAnyImages && !hasAnyText
					? "Please inspect the attached tool result image(s) above and continue."
					: "Please continue using the tool output(s) above.",
		});
	}
	return blocks;
}

interface ActiveTurnPump {
	readonly queue: AsyncEventQueue<PumpQueueItem>;
	finished: boolean;
	cancelledByHoldTimeout: boolean;
	permissionDeclined?: string;
	/** 本轮前序中间 `toolUse` 步已经记账的输出 Token 累计数 */
	accountedOutputTokens: number;
	/** 本轮已完成的中间 `toolUse` 推理步计数 */
	intermediateStepCount: number;
	/** 最近一次完成中间步记账时的实时窗口水位，用于拦截同一次模型生成拆出多个工具调用时的重复记账 */
	lastAccountedWindowUsed?: number;
	/** 本轮是否已从本地 SQLite `steps.metadata` 读取到精确逐次生成统计 */
	hasSqliteGenTelemetry: boolean;
	/** 已收到 ACP 前置 `tool_call` 宣告但 HTTP MCP `POST /mcp` 仍在途的并发调用计数 */
	pendingAnnouncedMcpCount: number;
	/** 已向 Pi 推理流发出的宿主 MCP `callId` 集合，防止误结算仍在队列中待消费的后续工具请求 */
	readonly emittedMcpCallIds: Set<string>;
	/** 本轮宿主 MCP 工具返回中因超过 `agy` 10KB 内联上限而延迟到工具边界同会话 `session/prompt` 投递的完整文本与图片 */
	readonly deferredMcpOutputs: DeferredMcpToolPayload[];
	/** 单次连续工具循环触及 `max_turn_requests` 后已自动无感续接的次数 */
	autoContinuedTurnCount: number;
	/** 本步是否已向观测扩展通告 `x-acp-upstream-pending: 1` 等待上游全量快照 */
	awaitingUpstreamTelemetry: boolean;
	/** 本步进入时的归档投影是否与后端会话一致（透传给 `acp-upstream` 响应头） */
	lastStepProjectionSynced: boolean;
	/** 本步刚完成的中间步骤是否复用了同一次生成的工具切片池（未向云端发起新请求） */
	lastStepUsedSlicePool: boolean;
	/** 本轮实际从本地 SQLite 观测到的最新已落盘生成步索引（绝不复用陈旧的 `ledger.lastConsumedStepIdx`） */
	confirmedSqliteStepIdx?: number;
	/** 本轮经前序连续性、当步完整输入与回复归属四重证据确认的可登记边界步号 */
	verifiedStepBoundaryIdx?: number;
	/** 若本步为延迟大输出切入、剥离工具补发或失败前缀重发，失败/中断时保留切入前已确认前缀（P1-2） */
	failedFallbackPrefix?: SyncedPrefixMarker;
}

interface PendingGenSlicePool {
	remainingSlices: number;
	input: number;
	cacheRead: number;
	cacheWrite: number;
	output: number;
	windowTotal: number;
}

interface LiveBackendCheckpointState extends BackendCheckpointAnchor {
	agySessionId: string;
	summary?: string;
	/** 是否已通过时间线/当轮严格边界证明可用于破坏性 Pi 自动压缩拦截 */
	provenForAutoCompact?: boolean;
	/** 是否为当前最新推理步通过路径 B 新探测到的原生检查点（供同轮 session_before_compact 避免与提前水位推进自冲突，P2-4） */
	detectedInCurrentStep?: boolean;
}

interface VerifiedStepBoundary {
	maxStepIdx: number;
	messageCount: number;
	transcriptDigest: string;
	strictDigest: string;
}

interface StepExecutionContext {
	preStepMaxStepIdx: number;
	preTurnSyncedCount: number;
	/** 是否为路径 2/3 重建会话的首轮历史重放步（仅用于首轮回复落盘后建立新会话基线，P1-1） */
	isInitialReplayStep?: boolean;
	inputMessageCount: number;
	inputTranscriptDigest: string;
	inputStrictDigest: string;
	inputEvidence: ExpectedStepInputEvidence;
}

interface SyncedPrefixMarker {
	messageCount: number;
	transcriptDigest: string;
	strictDigest?: string;
	/** 若前缀末尾为工具调用步，记录其 toolCallId 集合供中断后精确校验后续工具结果归属 */
	lastAssistantToolCallIds?: readonly string[];
}

interface IncrementalContinuationMatch {
	blocks: AcpPromptBlock[];
	matchedPrefixCount: number;
	resumedFromFailedPrefix: boolean;
}

interface ManagedSessionLedger {
	piSessionKey: string;
	agySessionId: string;
	conn: AcpClientConnection;
	/** 该会话绑定到的所属宿主 UI 上下文（用于严格核验权限确认回退路由归属，防止跨会话越界弹窗 P0-3） */
	uiContext?: ExtensionContext;
	cwd: string;
	isProjectTrusted: boolean;
	additionalDirectories: string[];
	useHttpMcp: boolean;
	mcpToken?: string;
	hostMcpTools: Tool[];
	toolsDigest: string;
	mountDigest: string;
	processProfileDigest: string;
	toolMode: ToolMode;
	configOptions: AcpConfigOption[];
	availableModels: AcpAvailableModel[];
	availableModeIds: Set<string>;
	appliedModelValue?: string;
	appliedThoughtLevel?: string;
	appliedExecMode?: string;
	effectiveExecMode?: string;
	/** 最近一次在此会话上执行请求的 Pi 模型 ID（防止切换模型后旧会话迟到 usage_update 污染新模型窗口） */
	lastSelectedModelId?: string;
	/** 本次随 SQLite 多步预注入一起写入、尚未在下一条 `session/prompt` 的 `onPayload` 中通告的分片列表 */
	pendingPreloadedTurns?: readonly PreloadedSqliteTurn[];
	/** 有历史待首条提示重放，完成前不能按热会话续接。 */
	initialReplayPending: boolean;
	syncedMessageCount: number;
	syncedTranscriptDigest: string;
	/** 已同步前缀的严格全内容摘要（含工具正文、图片哈希与 assistant 会话归属，供破坏性压缩完整性校验） */
	syncedStrictDigest: string;
	/** 已落盘 SQLite step 水位与 Pi 消息前缀之间的可信单调边界历史，用于严格证明原生 Checkpointer 实际覆盖下界 */
	verifiedStepBoundaries: VerifiedStepBoundary[];
	/** 最近一次在后端发起或续接推理步前的 SQLite 水位与输入消息边界快照 */
	lastStepContext?: StepExecutionContext;
	/** 当前 AGY 会话实际承载的 `pi-traffic-optimization` 归档投影指纹与计数 */
	syncedProjectionDigest: string;
	syncedProjectedCount: number;
	/** 最近一次后端 Checkpointer 之后活跃区段内已同步的归档投影计数（用于避免压缩前旧归档触发无效反膨胀重建） */
	syncedPostCheckpointProjectedCount: number;
	usedTokens?: number;
	/** 本段压缩周期内观测到的峰值上下文占用（用于无 metadata 时的 Checkpointer 触发水位兜底推断） */
	peakUsedTokens?: number;
	windowSize?: number;
	/** 当前会话已进入后端 Prompt Cache 的前缀 Token 水位（供无本地库回退路径估算缓存命中率） */
	cachedPrefixTokens: number;
	/** 最近一次观测到的有效非零缓存命中比例 */
	lastObservedCacheRatio?: number;
	/** 本地 SQLite `steps` 表已消费至的最大 `idx`（仅对大于该水位的 `step_type=15` 新生成记账） */
	lastConsumedStepIdx: number;
	/** 本地 SQLite `steps` 表已观测至的最大 `step_type=23`（CHECKPOINT）步索引 */
	lastObservedCheckpointStepIdx: number;
	/** 本地 SQLite `gen_metadata` 表已上报上游流量快照的最大 `idx`（防顺序工具切片重复计费） */
	lastReportedUpstreamGenIdx: number;
	/** 单次模型生成内含多个顺序工具调用时的整数守恒分摊池（消除后续子步 0 提示词造成的缓存命中率闪烁） */
	pendingGenSlicePool?: PendingGenSlicePool;
	/** 是否正处于工具边界 steer/reload 切入收口窗口，期间拒绝新冲入的同批后续 MCP 调用 */
	steeringCutInPending?: boolean;
	tier?: AcpTierInfo;
	backendCompactedRecently?: boolean;
	/** 当前会话最新观测到的后端原生 Checkpointer 边界及摘要缓存 */
	backendCheckpoint?: LiveBackendCheckpointState;
	/** 已通过 `session_before_compact` 同步到 Pi 侧的最近一次后端 Checkpointer `stepIdx`，防重复复用旧摘要 */
	lastSyncedToPiCheckpointStepIdx?: number;
	/** 正在等待同轮 `session_compact` 确认的后端原生压缩同步标记（含本轮唯一令牌，确认后保留热会话而不拆毁重建） */
	pendingNativeCompactionSync?: {
		token: string;
		agySessionId: string;
		stepIdx: number;
		summary: string;
	};
	/** 工具循环中途完成原生压缩同步后标记待最终收口重对齐，确保结束/取消/异常路径均以新投影边界为准 */
	pendingPostCompactRealignment?: boolean;
	parkedCalls: Map<string, ParkedToolCall>;
	detachedCallIds: Set<string>;
	/** 记录已确认为宿主 MCP 宣告的 ACP `toolCallId`，防止省略 `title` 的 `tool_call_update` 在 hybrid 下串扰 */
	hostMcpAnnouncementIds: Set<string>;
	/** 记录非宿主调用，防止省略服务器字段的权限请求误放行或后续更新被当作宿主公告吞掉 */
	nonHostToolCallIds: Set<string>;
	activePump?: ActiveTurnPump;
	/** 当前会话在后端仍在途的 `session/prompt` RPC Promise（严禁在它结算前重叠发送下一条 `session/prompt`） */
	inFlightPrompt?: Promise<void>;
	/** 创建或上次热重载该会话时对应的外部认证元数据指纹（仅 stat 元数据，不读取凭据） */
	authFingerprint: string;
	/** 是否曾遭遇配额耗尽、认证失效或显式登录/刷新，下一空闲轮次需自动轮换进程并重新加载账号 */
	authReloadPending?: boolean;
	/** 当前多步工具循环中已由后端推进并同步的中间前缀（工具执行期间按 Esc 中断时自动提升为 `failedTurnSyncedPrefix`） */
	inTurnSyncedPrefix?: SyncedPrefixMarker;
	/** 最近一次中断或出错轮次前后端已落盘同步的 Pi 可见消息前缀，供下条消息在同一热会话或切账号重载后无损续接 */
	failedTurnSyncedPrefix?: SyncedPrefixMarker;
}

const DEFAULT_SESSION_KEY = "__default_pi_session__";

function normalizeToolMatchToken(name: string): string {
	return name.toLowerCase().replace(/[^a-z0-9]/g, "");
}

function firstNonEmptyString(...values: unknown[]): string | undefined {
	for (const value of values) {
		if (typeof value !== "string") continue;
		const trimmed = value.trim();
		if (trimmed) return trimmed;
	}
	return undefined;
}

function resolveServerName(...values: unknown[]): string | undefined {
	let hostServer: string | undefined;
	for (const value of values) {
		if (typeof value !== "string") continue;
		const trimmed = value.trim();
		if (!trimmed) continue;
		if (trimmed !== MCP_SERVER_NAME) {
			// 任一非空服务器别名指向外部服务器时优先返回，防止冲突别名绕过校验。
			return trimmed;
		}
		hostServer = trimmed;
	}
	return hostServer;
}

interface CallMcpToolInfo {
	serverName?: string;
	explicitToolName?: string;
	toolName?: string;
}

function toolInputRecord(value: unknown): Record<string, unknown> {
	return value && typeof value === "object" && !Array.isArray(value)
		? (value as Record<string, unknown>)
		: {};
}

function extractCallMcpToolInfo(rawInput: unknown, args?: unknown): CallMcpToolInfo {
	const raw = toolInputRecord(rawInput);
	const fallback = toolInputRecord(args);
	const explicitToolName = firstNonEmptyString(
		raw.tool_name, raw.toolName, raw.ToolName,
		fallback.tool_name, fallback.toolName, fallback.ToolName,
	);
	const genericName = firstNonEmptyString(raw.name, raw.Name, fallback.name, fallback.Name);
	return {
		serverName: resolveServerName(
			raw.server_name, raw.serverName, raw.ServerName,
			fallback.server_name, fallback.serverName, fallback.ServerName,
		),
		explicitToolName,
		toolName: explicitToolName ?? genericName,
	};
}

function hostMcpInputToolName(
	info: CallMcpToolInfo,
	allowGenericNameForPrefix: boolean,
): string | undefined {
	// 只有未指定服务器时，才可用明确的宿主前缀代替服务器身份；
	// 缺省外层 `name` 时仅接受显式 `tool_name`/`toolName`/`ToolName`，防止普通业务参数 `name`/`Name` 冒充。
	if (info.serverName !== undefined) {
		return info.serverName === MCP_SERVER_NAME ? info.toolName : undefined;
	}
	const candidate = allowGenericNameForPrefix ? info.toolName : info.explicitToolName;
	return candidate?.toLowerCase().startsWith("mcp_pi_tools_") ? candidate : undefined;
}

function hasNativeAgyCommandOrFileInput(rawInput: unknown, args?: unknown): boolean {
	return [rawInput, args].some((input) => {
		const rec = toolInputRecord(input);
		return (
			"CommandLine" in rec ||
			"TargetFile" in rec ||
			"AbsolutePath" in rec ||
			"CodeMarkdown" in rec ||
			"TargetContent" in rec
		);
	});
}

function isTerminalToolStatus(status: string | undefined): boolean {
	return status === "completed" || status === "failed" || status === "cancelled" || status === "canceled";
}

function pickAutoApprovePermissionOption(
	options: readonly AcpPermissionOption[],
): AcpPermissionOption | undefined {
	return (
		options.find((opt) => opt.kind === "allow_once") ??
		options.find((opt) => opt.kind === "allow_always") ??
		options.find(
			(opt) =>
				opt.kind !== "reject_once" &&
				opt.kind !== "reject_always" &&
				/^(allow|allow[-_]?once|allow[-_]?always|approve)$/i.test(opt.optionId),
		)
	);
}

function computeLaunchProfileDigest(config: BridgeConfig): string {
	return JSON.stringify([
		config.toolMode,
		config.agyCustomAgent ?? "",
		config.processPerSession,
		config.sandbox,
		config.dangerouslySkipPermissions,
		config.agyExtraArgs ?? [],
		config.agyBin ?? "",
		config.geminiDir,
		config.appDataDirName,
	]);
}

function mergeConfigOptionsById(
	existing: readonly AcpConfigOption[],
	incoming: readonly AcpConfigOption[],
): AcpConfigOption[] {
	const merged = new Map<string, AcpConfigOption>();
	for (const opt of existing) {
		merged.set(opt.id, opt);
	}
	for (const opt of incoming) {
		merged.set(opt.id, opt);
	}
	return Array.from(merged.values());
}

function extractModeMetadata(
	configOptions: readonly AcpConfigOption[] | undefined,
	modes: AcpSessionNewResult["modes"] | undefined,
): { availableModeIds: Set<string>; currentModeId?: string } {
	const availableModeIds = new Set<string>();
	for (const mode of modes?.availableModes ?? []) {
		if (typeof mode?.id === "string" && mode.id.trim().length > 0) {
			availableModeIds.add(mode.id.trim());
		}
	}
	const modeOpt = configOptions?.find((opt) => opt.id === "mode");
	for (const choice of modeOpt?.options ?? []) {
		if (typeof choice?.value === "string" && choice.value.trim().length > 0) {
			availableModeIds.add(choice.value.trim());
		}
	}
	const currentModeId =
		(typeof modeOpt?.currentValue === "string" && modeOpt.currentValue.trim().length > 0
			? modeOpt.currentValue.trim()
			: undefined) ??
		(typeof modes?.currentModeId === "string" && modes.currentModeId.trim().length > 0
			? modes.currentModeId.trim()
			: undefined);
	return { availableModeIds, currentModeId };
}

/**
 * 判断是否应因 `pi-traffic-optimization` 归档投影状态变更而按需重建瘦身后的 AGY 会话：
 * - 非 GC 轮次（投影指纹一致或无新归档）严格返回 `false`，零打扰热缓存；
 * - 发生批量 GC 归档（新增归档 >= 4 项，或已用窗口 >= 32k 且有新增归档）时返回 `true`，让 AGY 真实释放旧工具输出与旧图片上下文；
 * - 用户关闭 `/traffic-opt` 恢复完整上下文（原会话承载归档占位符且现已全部恢复原文）时返回 `true`，重建完整上下文。
 */
function shouldRebuildForProjectionSync(
	syncedDigest: string,
	syncedCount: number,
	current: TrafficOptProjectionState,
	usedTokens?: number,
): boolean {
	if (current.projectionDigest === syncedDigest) {
		return false;
	}
	const delta = current.archivedCount - syncedCount;
	if (delta > 0) {
		if (delta >= 4) return true;
		if (typeof usedTokens === "number" && usedTokens >= 32_000) return true;
		return false;
	}
	if (syncedCount > 0 && current.archivedCount < syncedCount) {
		return true;
	}
	return false;
}

/**
 * 结合后端原生 Checkpointer 边界判断是否需要因 `pi-traffic-optimization` 归档投影重建：
 * - 若后端已对 `[0, ckpt.messageCount)` 完成压缩，仅检查压缩之后的活跃区段是否发生显著新增归档或优化关闭还原；
 *   绝不因已压缩进摘要的旧历史被归档而拆毁热会话导致反膨胀或击穿热缓存。
 */
function shouldRebuildLedgerForProjectionSync(
	ledger: ManagedSessionLedger,
	visibleMessages: readonly (UserMessage | AssistantMessage | ToolResultMessage)[],
	matchedPrefixCount: number,
): boolean {
	const prefix = visibleMessages.slice(0, matchedPrefixCount);
	const ckpt = ledger.backendCheckpoint;
	if (
		ckpt &&
		ckpt.messageCount > 0 &&
		ckpt.messageCount <= matchedPrefixCount &&
		computeTranscriptDigest(prefix.slice(0, ckpt.messageCount)) === ckpt.transcriptDigest
	) {
		const postCkpt = inspectTrafficOptProjectionState(prefix.slice(ckpt.messageCount));
		const deltaPost = postCkpt.archivedCount - ledger.syncedPostCheckpointProjectedCount;
		if (deltaPost > 0) {
			if (deltaPost >= 4) return true;
			if (typeof ledger.usedTokens === "number" && ledger.usedTokens >= 64_000) return true;
			return false;
		}
		if (
			ledger.syncedPostCheckpointProjectedCount > 0 &&
			postCkpt.archivedCount < ledger.syncedPostCheckpointProjectedCount
		) {
			return true;
		}
		return false;
	}
	const prefixProjection = inspectTrafficOptProjectionState(prefix);
	return shouldRebuildForProjectionSync(
		ledger.syncedProjectionDigest,
		ledger.syncedProjectedCount,
		prefixProjection,
		ledger.usedTokens,
	);
}

function shouldRebuildAnchorForProjectionSync(
	anchor: AgySessionAnchor,
	prefixMessages: readonly (UserMessage | AssistantMessage | ToolResultMessage)[],
	prefixProjection: TrafficOptProjectionState,
): boolean {
	const baseStale = shouldRebuildForProjectionSync(
		anchor.projectionDigest ?? "",
		anchor.projectedCount ?? 0,
		prefixProjection,
		anchor.usedTokens,
	);
	if (!baseStale) {
		return false;
	}
	const ckpt = anchor.backendCheckpoint;
	if (
		ckpt &&
		ckpt.messageCount > 0 &&
		ckpt.messageCount <= prefixMessages.length &&
		prefixProjection.archivedCount >= (anchor.projectedCount ?? 0) &&
		computeTranscriptDigest(prefixMessages.slice(0, ckpt.messageCount)) === ckpt.transcriptDigest
	) {
		const postCkpt = inspectTrafficOptProjectionState(prefixMessages.slice(ckpt.messageCount));
		if (postCkpt.archivedCount === 0) {
			return false;
		}
	}
	return true;
}

interface NativeCompactionDetailsMarker {
	token: string;
	agySessionId: string;
	stepIdx: number;
}

function extractNativeCompactionMarker(details: unknown): NativeCompactionDetailsMarker | undefined {
	if (!details || typeof details !== "object" || Array.isArray(details)) {
		return undefined;
	}
	const rec = (details as Record<string, unknown>).antigravityNativeCheckpoint;
	if (!rec || typeof rec !== "object" || Array.isArray(rec)) {
		return undefined;
	}
	const marker = rec as Record<string, unknown>;
	if (
		typeof marker.token === "string" &&
		marker.token.length > 0 &&
		typeof marker.agySessionId === "string" &&
		marker.agySessionId.length > 0 &&
		typeof marker.stepIdx === "number" &&
		Number.isFinite(marker.stepIdx)
	) {
		return {
			token: marker.token,
			agySessionId: marker.agySessionId,
			stepIdx: marker.stepIdx,
		};
	}
	return undefined;
}

function findMaxSyncedNativeCheckpointStepIdxInBranch(
	branchEntries: readonly { type?: string; details?: unknown }[],
	agySessionId: string,
): number | undefined {
	let maxStep: number | undefined;
	for (const entry of branchEntries) {
		if (entry?.type !== "compaction") continue;
		const marker = extractNativeCompactionMarker(entry.details);
		if (marker && marker.agySessionId === agySessionId) {
			maxStep = maxStep === undefined ? marker.stepIdx : Math.max(maxStep, marker.stepIdx);
		}
	}
	return maxStep;
}

const CANCELLED_TOOL_RESULT_TEXTS = new Set([
	"aborted",
	"aborted by user",
	"cancelled",
	"canceled",
	"operation aborted",
	"execution aborted",
	"tool execution aborted",
	"tool execution cancelled",
	"tool execution canceled",
	"request aborted",
	"request aborted by user",
	"turn cancelled.",
	"turn cancelled",
	"session closed",
	"(tool call skipped)",
	"skipped due to queued user message.",
	"skipped due to queued user message",
]);

function isCancelledOrAbortedToolResult(msg: ToolResultMessage): boolean {
	if (!msg.isError) return false;
	const text = msg.content
		.filter((c): c is TextContent => c.type === "text")
		.map((c) => c.text.trim().toLowerCase())
		.filter(Boolean)
		.join(" ");
	if (!text) return false;
	return CANCELLED_TOOL_RESULT_TEXTS.has(text);
}

export interface TurnCoordinatorOptions {
	/** 是否将运行期观测到的模型容量与 Checkpointer 触发水位持久化至本地模型缓存（生产入口开启，测试默认关闭避免污染用户目录） */
	persistObservedLimits?: boolean;
	/** 可选缓存目录环境变量覆盖（用于测试隔离模型缓存写盘路径） */
	catalogEnv?: NodeJS.ProcessEnv;
}

/**
 * 双模会话与流式推理总协调器。
 * 统一调度模式 B（`pi-tools`）、模式 A（`agy-tools`）与混合模式（`hybrid`）。
 */
export class TurnCoordinator {
	private readonly pi: ExtensionAPI;
	private readonly processManager: AcpProcessManager;
	private readonly mirrorBroker: AgyTurnMirrorBroker;
	private readonly persistObservedLimits: boolean;
	private readonly catalogEnv?: NodeJS.ProcessEnv;
	/** 记录首次观测到的模型对象基准容量，供 7 天 TTL 学习水位过期后原地自动恢复基准窗口 */
	private readonly initialModelBaseWindows = new WeakMap<Model<Api>, number>();
	private readonly ledgers = new Map<string, ManagedSessionLedger>();
	private readonly ledgersByAgyId = new Map<string, ManagedSessionLedger>();
	private readonly auxUpdateListeners = new Map<
		string,
		(update: AcpSessionUpdatePayload) => void
	>();
	private readonly httpMcpBridge: LocalHttpMcpBridge;
	private readonly backgroundTasks = new AgyBackgroundTaskTracker();
	private readonly detachedAgentMessages = new Map<
		string,
		{ text: string; timer?: ReturnType<typeof setTimeout> }
	>();
	private backgroundWidgetTimer?: ReturnType<typeof setInterval>;
	private backgroundWidgetShown = false;
	private currentConfig: BridgeConfig;
	private activeContext?: ExtensionContext;
	private latestTier?: AcpTierInfo;

	constructor(
		pi: ExtensionAPI,
		processManager: AcpProcessManager,
		mirrorBroker: AgyTurnMirrorBroker,
		initialConfig: BridgeConfig,
		options?: TurnCoordinatorOptions,
	) {
		this.pi = pi;
		this.processManager = processManager;
		this.mirrorBroker = mirrorBroker;
		this.persistObservedLimits = Boolean(options?.persistObservedLimits);
		this.catalogEnv = options?.catalogEnv;
		this.currentConfig = initialConfig;
		setActiveObservedAuthFingerprint(computeAgyAuthStateFingerprint(initialConfig));
		this.httpMcpBridge = new LocalHttpMcpBridge(initialConfig.mcpHoldLimitMs);
		this.mirrorBroker.setDetachedCallListener((agySessionId, calls) =>
			this.handleDetachedMirrorCalls(agySessionId, calls),
		);
		this.mirrorBroker.setToolResultBackfill(async ({ agySessionId, toolCallId, signal }) =>
			readSqliteNativeToolResultByCallId(this.currentConfig, agySessionId, toolCallId, { signal }),
		);
		this.mirrorBroker.setUiContextOwnershipChecker((ctx, agySessionId) => {
			const ledger = this.ledgersByAgyId.get(agySessionId);
			if (!ledger) return false;
			const explicitPiSid = ctx.sessionManager?.getSessionId?.();
			if (explicitPiSid) {
				if (explicitPiSid !== ledger.piSessionKey) {
					return false;
				}
				const byPi = this.ledgers.get(explicitPiSid);
				if (byPi && byPi.agySessionId !== agySessionId) {
					return false;
				}
			}
			return ledger.uiContext === ctx;
		});

		this.processManager.setHandlers({
			onSessionUpdate: (notification) => this.handleSessionUpdate(notification),
			onRequestPermission: (params) => this.handlePermissionRequest(params),
			onElicitationCreate: (params) => this.handleElicitationRequest(params),
		});
	}

	private persistObservedLimitIfEnabled(modelId: string, authFingerprint?: string): void {
		if (!this.persistObservedLimits) {
			return;
		}
		persistObservedModelLimitToCatalog(modelId, this.catalogEnv ?? process.env, {
			authFingerprint: authFingerprint ?? computeAgyAuthStateFingerprint(this.currentConfig),
		});
	}

	private isContextMatchingPiSession(
		ctx: ExtensionContext | undefined,
		piSessionKey: string,
	): boolean {
		if (!ctx) return false;
		const explicitPiSid = ctx.sessionManager?.getSessionId?.();
		return !explicitPiSid || explicitPiSid === piSessionKey;
	}

	/** 依据模型未降窗原始基准容量与当前账号未过期的观测/学习水位刷新 `model.contextWindow`（TTL 过期后自动恢复） */
	private refreshModelContextWindow(
		model: Model<Api>,
		authFingerprint?: string,
		reportedCapacity?: number,
	): void {
		const effectiveAuthFp = authFingerprint ?? computeAgyAuthStateFingerprint(this.currentConfig);
		// 仅使用精确登记或随浅拷贝传播的明确来源元数据（WeakMap / Symbol），
		// 非目录来源的自定义低窗口模型（如 200k）绝不因 observedCap/usage_update.size 被抬高（P1-14 / P2-2）。
		const baseMeta = getRegisteredModelBaseMetadata(model);
		let originalBase = baseMeta?.baseWindow ?? this.initialModelBaseWindows.get(model);
		if (originalBase === undefined) {
			originalBase = model.contextWindow;
			this.initialModelBaseWindows.set(model, originalBase);
		}
		const observedCap =
			normalizeReportedContextWindow(reportedCapacity) ??
			getObservedContextWindow(model.id, effectiveAuthFp);
		const baseCapacity = baseMeta?.fromCatalog
			? (observedCap ?? originalBase)
			: observedCap !== undefined
				? Math.min(originalBase, observedCap)
				: originalBase;
		model.contextWindow = resolveAgyContextWindow(model.id, baseCapacity, effectiveAuthFp);
	}

	private recordVerifiedStepBoundary(
		ledger: ManagedSessionLedger,
		maxStepIdx: number,
		messages: readonly (UserMessage | AssistantMessage | ToolResultMessage)[],
	): void {
		if (maxStepIdx < 0 || messages.length === 0) return;
		// 严禁把未推进的旧 SQLite 步号（<= 本步前置水位 或 <= 已有最大边界步号）绑定给新增消息，
		// 彻底杜绝 WAL 延迟或无新增生成时陈旧消费水位伪造检查点覆盖证明（P0-1）。
		if (ledger.lastStepContext && maxStepIdx <= ledger.lastStepContext.preStepMaxStepIdx) {
			return;
		}
		const last = ledger.verifiedStepBoundaries[ledger.verifiedStepBoundaries.length - 1];
		if (last && maxStepIdx <= last.maxStepIdx) {
			return;
		}
		const transcriptDigest = computeTranscriptDigest(messages);
		const strictDigest = computeStrictCompactionDigest(messages);
		ledger.verifiedStepBoundaries.push({
			maxStepIdx,
			messageCount: messages.length,
			transcriptDigest,
			strictDigest,
		});
		if (ledger.verifiedStepBoundaries.length > 64) {
			ledger.verifiedStepBoundaries.splice(0, ledger.verifiedStepBoundaries.length - 64);
		}
	}

	private isPriorHistoryContinuityProven(
		ledger: ManagedSessionLedger,
		stepCtx: StepExecutionContext | undefined,
		visibleMessages: readonly (UserMessage | AssistantMessage | ToolResultMessage)[],
	): boolean {
		if (!stepCtx) return false;
		if (stepCtx.preTurnSyncedCount === 0) return true;
		if (stepCtx.preStepMaxStepIdx < 0) return false;
		return ledger.verifiedStepBoundaries.some(
			(b) =>
				b.maxStepIdx >= 0 &&
				b.maxStepIdx <= stepCtx.preStepMaxStepIdx &&
				b.messageCount >= stepCtx.preTurnSyncedCount &&
				b.messageCount <= visibleMessages.length &&
				computeStrictCompactionDigest(visibleMessages.slice(0, b.messageCount)) === b.strictDigest,
		);
	}

	/**
	 * 以四重正向证据核验是否可将 `(plannerStepIdx, fullMessages)` 登记为新的已落盘历史边界（P0-1）：
	 * 1. 单调步号推进（`plannerStepIdx > preStepMaxStepIdx` 且 `> last.maxStepIdx`）；
	 * 2. 前序历史连续性（若本步前已有同步历史，必须已有严格覆盖至 `preTurnSyncedCount` 的边界）；
	 * 3. 本步全部新增输入消息在 `(preStepMaxStepIdx, plannerStepIdx)` 内完整精确落盘；
	 * 4. `plannerStepIdx` 处的 `step_type = 15` 载荷真实归属于 `fullMessages` 末尾的 `assistant` 回复。
	 */
	private async verifyTurnStepBoundaryEvidence(
		ledger: ManagedSessionLedger,
		plannerStepIdx: number,
		fullMessages: readonly (UserMessage | AssistantMessage | ToolResultMessage)[],
	): Promise<boolean> {
		const stepCtx = ledger.lastStepContext;
		if (plannerStepIdx < 0 || fullMessages.length === 0 || !stepCtx) {
			return false;
		}
		if (plannerStepIdx <= stepCtx.preStepMaxStepIdx) {
			return false;
		}
		const last = ledger.verifiedStepBoundaries[ledger.verifiedStepBoundaries.length - 1];
		if (last && plannerStepIdx <= last.maxStepIdx) {
			return false;
		}
		// 严格精确 +1 长度校验：杜绝本轮期间异步插队的未送达消息被漏检并纳入边界（P0-3）
		if (
			stepCtx.inputMessageCount <= 0 ||
			fullMessages.length !== stepCtx.inputMessageCount + 1 ||
			computeStrictCompactionDigest(fullMessages.slice(0, stepCtx.inputMessageCount)) !==
				stepCtx.inputStrictDigest
		) {
			return false;
		}
		const tail = fullMessages[fullMessages.length - 1];
		if (!tail || tail.role !== "assistant") {
			return false;
		}
		if (stepCtx.isInitialReplayStep) {
			// 路径 2/3 新建或分叉会话的首轮重放步：确认重放 USER_INPUT 已落盘且本步 PLANNER_RESPONSE 精确归属于 tail，建立新会话基线（P1-1）
			const replayUserPersisted = await hasPersistedReplayUserStepBetween(
				this.currentConfig,
				ledger.agySessionId,
				stepCtx.preStepMaxStepIdx,
				plannerStepIdx,
			);
			if (!replayUserPersisted) {
				return false;
			}
			return verifyPlannerStepMatchesAssistant(
				this.currentConfig,
				ledger.agySessionId,
				plannerStepIdx,
				tail,
			);
		}
		if (!this.isPriorHistoryContinuityProven(ledger, stepCtx, fullMessages)) {
			return false;
		}
		const inputOk = await verifyStepInputPersistedBeforeCheckpoint(
			this.currentConfig,
			ledger.agySessionId,
			stepCtx.preStepMaxStepIdx,
			plannerStepIdx,
			stepCtx.inputEvidence,
		);
		if (!inputOk) {
			return false;
		}
		return verifyPlannerStepMatchesAssistant(
			this.currentConfig,
			ledger.agySessionId,
			plannerStepIdx,
			tail,
		);
	}

	private extractStepInputEvidence(
		messages: readonly (UserMessage | AssistantMessage | ToolResultMessage)[],
		preTurnSyncedCount: number,
	): ExpectedStepInputEvidence {
		const startIdx = Math.max(0, Math.min(preTurnSyncedCount, messages.length));
		const delta = messages.slice(startIdx);
		const userMessages: Array<{ textParts: string[]; imageHashes: string[] }> = [];
		const toolResults: Array<{
			toolCallId: string;
			toolName?: string;
			fullText?: string;
			imageHashes?: string[];
		}> = [];
		let hasUnexpectedRoles = false;

		for (const msg of delta) {
			if (msg.role === "user") {
				const textParts: string[] = [];
				const imageHashes: string[] = [];
				if (typeof msg.content === "string") {
					const trimmed = msg.content.replace(/\r\n/g, "\n").trim();
					if (trimmed) textParts.push(trimmed);
				} else if (Array.isArray(msg.content)) {
					for (const part of msg.content) {
						if (part.type === "text") {
							const trimmed = part.text.replace(/\r\n/g, "\n").trim();
							if (trimmed) textParts.push(trimmed);
						} else if (part.type === "image" && typeof part.data === "string" && part.data.length > 0) {
							imageHashes.push(
								crypto
									.createHash("sha256")
									.update(Buffer.from(part.data, "base64"))
									.digest("hex"),
							);
						}
					}
				}
				userMessages.push({ textParts, imageHashes });
			} else if (msg.role === "toolResult") {
				const textParts: string[] = [];
				const imageHashes: string[] = [];
				if (Array.isArray(msg.content)) {
					for (const part of msg.content) {
						if (part.type === "text") {
							const trimmed = part.text.replace(/\r\n/g, "\n").trim();
							if (trimmed) textParts.push(trimmed);
						} else if (part.type === "image" && typeof part.data === "string" && part.data.length > 0) {
							imageHashes.push(
								crypto
									.createHash("sha256")
									.update(Buffer.from(part.data, "base64"))
									.digest("hex"),
							);
						}
					}
				}
				const fullText = textParts.join("\n");
				toolResults.push({
					toolCallId: msg.toolCallId ?? "",
					...(msg.toolName ? { toolName: msg.toolName } : {}),
					...(fullText ? { fullText } : {}),
					...(imageHashes.length > 0 ? { imageHashes } : {}),
				});
			} else {
				hasUnexpectedRoles = true;
			}
		}

		return {
			userMessages,
			toolResults,
			hasUnexpectedRoles,
		};
	}

	private async captureStepContextBeforeStep(
		ledger: ManagedSessionLedger,
		visibleMessagesBeforeStep: readonly (UserMessage | AssistantMessage | ToolResultMessage)[],
	): Promise<void> {
		// 若上一步中间 toolUse 因 SQLite WAL 短暂延迟尚未登记边界，在进入下一步前按四重正向证据补登一次，保持工具循环时间线连续（P1-1）
		if (
			ledger.inTurnSyncedPrefix &&
			ledger.inTurnSyncedPrefix.messageCount > 0 &&
			ledger.inTurnSyncedPrefix.messageCount <= visibleMessagesBeforeStep.length
		) {
			const latestBoundary =
				ledger.verifiedStepBoundaries[ledger.verifiedStepBoundaries.length - 1];
			if (!latestBoundary || latestBoundary.messageCount < ledger.inTurnSyncedPrefix.messageCount) {
				const prefixSlice = visibleMessagesBeforeStep.slice(
					0,
					ledger.inTurnSyncedPrefix.messageCount,
				);
				if (computeStrictCompactionDigest(prefixSlice) === ledger.inTurnSyncedPrefix.strictDigest) {
					const maxPlannerIdx = await readCurrentMaxSqlitePlannerStepIdx(
						this.currentConfig,
						ledger.agySessionId,
					);
					if (
						maxPlannerIdx >= 0 &&
						(await this.verifyTurnStepBoundaryEvidence(ledger, maxPlannerIdx, prefixSlice))
					) {
						this.recordVerifiedStepBoundary(ledger, maxPlannerIdx, prefixSlice);
					}
				}
			}
		}

		// 进入新一推理步时清除上一步的当步 Checkpointer 标记（P2-4）
		if (ledger.backendCheckpoint) {
			ledger.backendCheckpoint.detectedInCurrentStep = false;
		}

		const preStepMaxStepIdx = await readCurrentMaxSqliteStepIdx(
			this.currentConfig,
			ledger.agySessionId,
		);
		const isIdleStart = !ledger.activePump && ledger.parkedCalls.size === 0;
		const preTurnSyncedCount = ledger.initialReplayPending
			? 0
			: isIdleStart
				? ledger.syncedMessageCount
				: (ledger.inTurnSyncedPrefix?.messageCount ?? ledger.syncedMessageCount);
		ledger.lastStepContext = {
			preStepMaxStepIdx,
			preTurnSyncedCount,
			...(ledger.initialReplayPending ? { isInitialReplayStep: true } : {}),
			inputMessageCount: visibleMessagesBeforeStep.length,
			inputTranscriptDigest: computeTranscriptDigest(visibleMessagesBeforeStep),
			inputStrictDigest: computeStrictCompactionDigest(visibleMessagesBeforeStep),
			inputEvidence: this.extractStepInputEvidence(visibleMessagesBeforeStep, preTurnSyncedCount),
		};
	}

	/**
	 * 依据 SQLite 单调步号时间线、前序历史连续性与当步输入正向内容/ID 落盘证明，计算 `step_type = 23` 检查点可严格证明的 Pi 覆盖下界：
	 * - 路径 A（历史落盘下界）：取 `verifiedStepBoundaries` 中所有 `maxStepIdx < checkpointStepIdx` 且严格内容一致的最大前缀；
	 * - 路径 B（当步新建四重铁锁证明）：
	 *   1. 当步输入正向落盘与内容关联锁：在 `(preStepMaxStepIdx, checkpointStepIdx)` 内必须存在已完成且内容/ID 与本步末尾输入匹配的 `step_type = 14 / 132` 步（P0-1 反例 C）；
	 *   2. 前序历史连续性锁：若本步前已有历史消息且 SQLite 已有历史步号（`preStepMaxStepIdx >= 0`），`verifiedStepBoundaries` 必须已严格覆盖至 `preTurnSyncedCount`，
	 *      无法证明前序连续性时绝不采用路径 B，安全退回路径 A 已验证的历史边界；
	 *   3. 检查点后步骤干净锁（无新用户输入/工具/其他步且至多 1 条末步回复）；
	 *   4. 输入前缀 `strictDigest` 精确一致锁。
	 */
	private async resolveProvenCheckpointCoverage(
		ledger: ManagedSessionLedger,
		checkpointStepIdx: number,
		stepsAfterCheckpoint: SqlitePostCheckpointStepsSummary | undefined,
		currentVisible: readonly (UserMessage | AssistantMessage | ToolResultMessage)[],
	): Promise<{ messageCount: number; provenForAutoCompact: boolean; usedPathB: boolean } | undefined> {
		if (checkpointStepIdx < 0 || currentVisible.length === 0) {
			return undefined;
		}

		// 路径 A：严格早于 checkpointStepIdx 的历史落盘边界
		let timelineProvenCount = 0;
		for (const boundary of ledger.verifiedStepBoundaries) {
			if (
				boundary.maxStepIdx >= 0 &&
				boundary.maxStepIdx < checkpointStepIdx &&
				boundary.messageCount > timelineProvenCount &&
				boundary.messageCount <= currentVisible.length &&
				computeStrictCompactionDigest(currentVisible.slice(0, boundary.messageCount)) ===
					boundary.strictDigest
			) {
				timelineProvenCount = boundary.messageCount;
			}
		}

		// 路径 B：本步刚产生的检查点，必须通过前序连续性与当步输入正向内容关联四重锁证明
		let currentStepCount = 0;
		let currentStepStrictAutoCompactOk = false;
		const stepCtx = ledger.lastStepContext;
		const postStepsClean = Boolean(
			stepsAfterCheckpoint &&
				stepsAfterCheckpoint.userInputs === 0 &&
				stepsAfterCheckpoint.toolSteps === 0 &&
				stepsAfterCheckpoint.otherSteps === 0 &&
				stepsAfterCheckpoint.plannerResponses <= 1,
		);
		const priorContinuityProven = Boolean(
			stepCtx &&
				(stepCtx.preTurnSyncedCount === 0 ||
					(stepCtx.preStepMaxStepIdx >= 0 &&
						ledger.verifiedStepBoundaries.some(
							(b) =>
								b.maxStepIdx >= 0 &&
								b.maxStepIdx <= stepCtx.preStepMaxStepIdx &&
								b.messageCount >= stepCtx.preTurnSyncedCount &&
								b.messageCount <= currentVisible.length &&
								computeStrictCompactionDigest(currentVisible.slice(0, b.messageCount)) ===
									b.strictDigest,
						))),
		);
		// 若此前 SQLite 已有历史轨迹（preStepMaxStepIdx >= 0）但中间轮次缺乏连续落盘边界，禁止路径 B 越界扩大覆盖范围
		const pathBAllowedForHistory = Boolean(
			stepCtx && (priorContinuityProven || stepCtx.preStepMaxStepIdx < 0),
		);
		if (
			stepCtx &&
			checkpointStepIdx > stepCtx.preStepMaxStepIdx &&
			pathBAllowedForHistory &&
			postStepsClean &&
			stepCtx.inputMessageCount > 0 &&
			stepCtx.inputMessageCount <= currentVisible.length &&
			computeStrictCompactionDigest(currentVisible.slice(0, stepCtx.inputMessageCount)) ===
				stepCtx.inputStrictDigest
		) {
			const inputPersistedBeforeCkpt = await verifyStepInputPersistedBeforeCheckpoint(
				this.currentConfig,
				ledger.agySessionId,
				stepCtx.preStepMaxStepIdx,
				checkpointStepIdx,
				stepCtx.inputEvidence,
			);
			if (inputPersistedBeforeCkpt) {
				currentStepCount = stepCtx.inputMessageCount;
				// 破坏性自动压缩拦截严格要求前序历史连续性完全成立
				currentStepStrictAutoCompactOk = priorContinuityProven;
			}
		}

		if (currentStepCount > timelineProvenCount) {
			return {
				messageCount: currentStepCount,
				provenForAutoCompact: currentStepStrictAutoCompactOk,
				usedPathB: true,
			};
		}
		if (timelineProvenCount > 0) {
			return {
				messageCount: timelineProvenCount,
				provenForAutoCompact: true,
				usedPathB: false,
			};
		}
		return undefined;
	}

	get config(): BridgeConfig {
		return this.currentConfig;
	}

	setConfig(nextConfig: BridgeConfig): void {
		this.currentConfig = nextConfig;
		setActiveObservedAuthFingerprint(computeAgyAuthStateFingerprint(nextConfig));
		this.httpMcpBridge.setHoldLimitMs(nextConfig.mcpHoldLimitMs);
		updateAntigravityStatusBar(this.activeContext, this.currentConfig, this.getTelemetrySnapshot());
	}

	getActiveContext(): ExtensionContext | undefined {
		return this.activeContext;
	}

	setActiveContext(ctx: ExtensionContext | undefined): void {
		this.activeContext = ctx;
		const piSid = ctx?.sessionManager?.getSessionId?.();
		const matchedLedger = piSid ? this.ledgers.get(piSid) : undefined;
		if (ctx && matchedLedger) {
			matchedLedger.uiContext = ctx;
		}
		this.mirrorBroker.setFallbackUiContext(ctx, matchedLedger?.agySessionId);
		updateAntigravityStatusBar(ctx, this.currentConfig, this.getTelemetrySnapshot());
	}

	setLatestTier(tier: AcpTierInfo | undefined, allowClear = false): void {
		if (tier || allowClear) {
			this.latestTier = tier;
		}
	}

	getTelemetrySnapshot(piSessionId?: string): RuntimeTelemetrySnapshot {
		const key = piSessionId || this.resolveCurrentPiSessionKey();
		const ledger = this.ledgers.get(key);
		return {
			agySessionId: ledger?.agySessionId,
			tier: ledger?.tier ?? this.latestTier,
			usedTokens: ledger?.usedTokens,
			windowSize: ledger?.windowSize,
			backendCompactedRecently: ledger?.backendCompactedRecently,
			effectiveExecMode: ledger?.effectiveExecMode,
			activeTurn: Boolean(
				ledger && (ledger.activePump || ledger.parkedCalls.size > 0 || ledger.inFlightPrompt),
			),
			runningBackgroundTasks: this.backgroundTasks.listRunning().length,
		};
	}

	/** 返回当前 Pi 会话上下文绑定的活跃 AGY 会话 ID，供镜像工具执行入口精确隔离跨会话调用身份 */
	getActiveAgySessionId(ctx?: ExtensionContext): string | undefined {
		const explicitPiSessionId = ctx?.sessionManager?.getSessionId?.();
		if (explicitPiSessionId) {
			return this.ledgers.get(explicitPiSessionId)?.agySessionId;
		}
		const key = this.resolveCurrentPiSessionKey();
		return this.ledgers.get(key)?.agySessionId;
	}

	/** 解析当前会话中需同步观测窗口的 Antigravity 物理模型对象（兼容虚拟模型路由场景） */
	private resolvePhysicalAgyCatalogModel(modelId: string | undefined): Model<Api> | undefined {
		if (!modelId) return undefined;
		const activeModel = this.activeContext?.model;
		if (activeModel?.provider === ANTIGRAVITY_PROVIDER_ID && activeModel.id === modelId) {
			return activeModel;
		}
		return this.activeContext?.modelRegistry?.find?.(ANTIGRAVITY_PROVIDER_ID, modelId);
	}

	/** 用户主动取消某个正在执行的 AGY 原生会话 */
	cancelAgySessionById(agySessionId: string): void {
		const ledger = this.ledgersByAgyId.get(agySessionId);
		if (!ledger) return;
		this.abortLedgerTurnNonBlocking(ledger);
	}

	/** 实时切换当前活跃会话的 AGY 原生执行模式（`default` | `accept-edits` | `auto` | `plan`） */
	async applyExecutionModeLive(mode: string): Promise<{
		applied: boolean;
		unsupported?: boolean;
		availableModes?: string[];
		fallbackMode?: string;
		error?: string;
	}> {
		const ledger = this.ledgers.get(this.resolveCurrentPiSessionKey());
		if (!ledger || !ledger.conn.isAlive || ledger.toolMode === "pi-tools") {
			return { applied: true };
		}
		if (
			mode === "auto" &&
			ledger.availableModeIds.size > 0 &&
			!ledger.availableModeIds.has("auto")
		) {
			ledger.appliedExecMode = mode;
			if (!ledger.effectiveExecMode) {
				ledger.effectiveExecMode = "default";
			}
			return {
				applied: false,
				unsupported: true,
				availableModes: Array.from(ledger.availableModeIds),
				fallbackMode: ledger.effectiveExecMode,
			};
		}
		try {
			const res = await ledger.conn.request<AcpSetConfigOptionResult>(
				"session/set_config_option",
				{
					sessionId: ledger.agySessionId,
					configId: "mode",
					value: mode,
				},
				{ timeoutMs: 8_000 },
			);
			this.applyLedgerModeMetadata(ledger, res.configOptions, undefined, { mergePartial: true });
			ledger.appliedExecMode = mode;
			if (!res.configOptions?.some((o) => o.id === "mode")) {
				ledger.effectiveExecMode = mode;
			}
			updateAntigravityStatusBar(
				this.activeContext,
				this.currentConfig,
				this.getTelemetrySnapshot(ledger.piSessionKey),
			);
			return { applied: true };
		} catch (error) {
			if (error instanceof AcpRpcError) {
				ledger.appliedExecMode = mode;
				if (!ledger.effectiveExecMode) {
					ledger.effectiveExecMode = "default";
				}
				return {
					applied: false,
					error: error.message,
					fallbackMode: ledger.effectiveExecMode,
				};
			}
			return {
				applied: false,
				error: error instanceof Error ? error.message : String(error),
				fallbackMode: ledger.effectiveExecMode ?? "default",
			};
		}
	}

	/** 当发生 `/compact`、`/new` 或切换会话时清理旧后端会话绑定 */
	async invalidatePiSession(piSessionId?: string): Promise<void> {
		const key = piSessionId || this.resolveCurrentPiSessionKey();
		const ledger = this.ledgers.get(key);
		if (!ledger) return;
		await this.teardownLedger(ledger);
	}

	/**
	 * 校验当前 Pi 会话投影与活跃 AGY ledger 的严格内容前缀、物理会话归属及本次压缩裁切边界：
	 * - 使用独立严格内容摘要（纳入工具正文、图片哈希与 assistant provider/model/responseId），防止 `context_edit` 或跨会话同 provider 绕过；
	 * - 精确计算 `firstKeptEntryId` 之前将被 Pi 丢弃的可见消息数 `discardedCount`，供后续校验 AGY 原生摘要是否完整覆盖。
	 */
	private verifyProjectionForNativeCompaction(
		ledger: ManagedSessionLedger,
		event: SessionBeforeCompactEvent,
		ctx: ExtensionContext,
		isVirtualModel: boolean,
	):
		| {
				allVisible: (UserMessage | AssistantMessage | ToolResultMessage)[];
				discardedCount: number;
				verifiedSyncedCount: number;
		  }
		| undefined {
		if (ledger.initialReplayPending) {
			return undefined;
		}
		const projected = ctx.sessionManager?.buildSessionProjection?.();
		if (
			!projected ||
			!Array.isArray(projected.entries) ||
			!Array.isArray(projected.messages) ||
			projected.entries.length === 0
		) {
			return undefined;
		}

		const allVisible = extractVisibleMessages(convertToLlm(projected.messages));
		if (allVisible.length === 0) {
			return undefined;
		}

		const isActiveTurn = Boolean(ledger.activePump || ledger.parkedCalls.size > 0);
		let verifiedSyncedCount = 0;

		if (!isActiveTurn) {
			if (
				ledger.syncedMessageCount <= 0 ||
				!ledger.syncedStrictDigest ||
				allVisible.length !== ledger.syncedMessageCount ||
				computeTranscriptDigest(allVisible) !== ledger.syncedTranscriptDigest ||
				computeStrictCompactionDigest(allVisible) !== ledger.syncedStrictDigest
			) {
				return undefined;
			}
			verifiedSyncedCount = allVisible.length;
		} else {
			const inTurn = ledger.inTurnSyncedPrefix;
			if (
				!inTurn ||
				inTurn.messageCount <= 0 ||
				!inTurn.strictDigest ||
				inTurn.messageCount > allVisible.length ||
				computeTranscriptDigest(allVisible.slice(0, inTurn.messageCount)) !== inTurn.transcriptDigest ||
				computeStrictCompactionDigest(allVisible.slice(0, inTurn.messageCount)) !== inTurn.strictDigest
			) {
				return undefined;
			}
			// 活跃工具循环中，已同步前缀之后只允许尚未提交或刚产生的 toolResult / user，绝不允许出现外部模型生成的 assistant
			const trailing = allVisible.slice(inTurn.messageCount);
			if (trailing.some((m) => m.role === "assistant")) {
				return undefined;
			}
			verifiedSyncedCount = inTurn.messageCount;
		}

		// 校验已同步前缀中最近一条 assistant 的物理归属：
		// 虚拟路由下必须严格匹配 provider === antigravity 且 responseId === 当前 ledger.agySessionId；
		// 直连模式下若存在最近 assistant，其 provider 亦必须为 antigravity。
		let lastAssistant: AssistantMessage | undefined;
		for (let i = verifiedSyncedCount - 1; i >= 0; i--) {
			const msg = allVisible[i];
			if (msg.role === "assistant") {
				lastAssistant = msg;
				break;
			}
		}
		if (isVirtualModel) {
			if (
				!lastAssistant ||
				lastAssistant.provider !== ANTIGRAVITY_PROVIDER_ID ||
				lastAssistant.responseId !== ledger.agySessionId
			) {
				return undefined;
			}
		} else if (
			lastAssistant &&
			(lastAssistant.provider !== ANTIGRAVITY_PROVIDER_ID ||
				(lastAssistant.responseId && lastAssistant.responseId !== ledger.agySessionId))
		) {
			return undefined;
		}

		const firstKeptIdx = projected.entries.findIndex(
			(pe) => pe.sourceEntry.id === event.preparation.firstKeptEntryId,
		);
		if (firstKeptIdx < 0) {
			return undefined;
		}
		const discardedVisible = extractVisibleMessages(
			convertToLlm(projected.entries.slice(0, firstKeptIdx).flatMap((pe) => pe.messages)),
		);
		const keptVisible = extractVisibleMessages(
			convertToLlm(projected.entries.slice(firstKeptIdx).flatMap((pe) => pe.messages)),
		);
		if (
			discardedVisible.length === 0 ||
			discardedVisible.length + keptVisible.length !== allVisible.length ||
			computeStrictCompactionDigest(allVisible.slice(0, discardedVisible.length)) !==
				computeStrictCompactionDigest(discardedVisible)
		) {
			return undefined;
		}

		return {
			allVisible,
			discardedCount: discardedVisible.length,
			verifiedSyncedCount,
		};
	}

	/**
	 * 在 Pi 触发自动压缩（`reason === "threshold"` / `"overflow"`）前，检查当前活跃 AGY 会话是否已经或正在执行
	 * 后端原生 Checkpointer（`step_type = 23`）：
	 * - 严守边界：绝不拦截用户主动执行的 `/compact`（`reason === "manual"`）或带自定义指令的压缩；
	 * - 必须通过严格全内容摘要、物理会话归属与可信时间线/当步边界证明 AGY 原生摘要覆盖全部将被 Pi 丢弃的消息；
	 * - 轮询状态不确定、超时或无法证明覆盖完整时主动放弃拦截，交由 Pi 执行完整压缩，绝不静默丢弃上下文。
	 */
	async tryProvideBackendCompactionForAutoCompact(
		event: SessionBeforeCompactEvent,
		ctx: ExtensionContext,
	): Promise<SessionBeforeCompactResult | undefined> {
		if (event.reason === "manual" || (event.customInstructions?.trim().length ?? 0) > 0) {
			return undefined;
		}
		if (event.signal?.aborted) {
			return undefined;
		}

		const isDirectAgy = ctx.model?.provider === ANTIGRAVITY_PROVIDER_ID;
		const isVirtualModel = !isDirectAgy && isVirtualModelSelection(ctx.model);
		if (!isDirectAgy && !isVirtualModel) {
			return undefined;
		}

		const piSessionKey = this.resolveCurrentPiSessionKey(ctx.sessionManager?.getSessionId?.());
		const ledger = this.ledgers.get(piSessionKey);
		if (!ledger || !ledger.conn.isAlive) {
			return undefined;
		}

		const initialVerified = this.verifyProjectionForNativeCompaction(
			ledger,
			event,
			ctx,
			isVirtualModel,
		);
		if (!initialVerified) {
			return undefined;
		}

		let newlyDetectedCurrentTurn = false;
		if (hasLocalConversationDb(this.currentConfig, ledger.agySessionId)) {
			let status = await readLatestSqliteCheckpointStepStatus(
				this.currentConfig,
				ledger.agySessionId,
				ledger.lastObservedCheckpointStepIdx,
			);
			if (event.signal?.aborted || this.ledgers.get(piSessionKey) !== ledger || !ledger.conn.isAlive) {
				return undefined;
			}
			// SQLite 锁冲突/读取异常时状态不确定，必须直接放弃拦截，绝不回退复用旧 backendCheckpoint
			if (status?.readError) {
				return undefined;
			}
			let sawInProgress = false;
			if (status?.inProgress) {
				sawInProgress = true;
				const deadline = Date.now() + 15_000;
				while (status?.inProgress && Date.now() < deadline && !event.signal?.aborted) {
					await new Promise<void>((resolve) => {
						const timer = setTimeout(() => {
							event.signal?.removeEventListener("abort", onAbort);
							resolve();
						}, 200);
						const onAbort = () => {
							clearTimeout(timer);
							resolve();
						};
						event.signal?.addEventListener("abort", onAbort, { once: true });
					});
					if (
						event.signal?.aborted ||
						this.ledgers.get(piSessionKey) !== ledger ||
						!ledger.conn.isAlive
					) {
						return undefined;
					}
					status = await readLatestSqliteCheckpointStepStatus(
						this.currentConfig,
						ledger.agySessionId,
						ledger.lastObservedCheckpointStepIdx,
					);
				}
				// 一旦观测到进行中的新检查点，无论是超时仍在进行，还是因 SQLITE_BUSY/暂不可读返回 undefined/readError，
				// 既作废旧检查点又直接放弃拦截，绝不允许本次或下一次调用回退复用更早的旧 backendCheckpoint（P1-2）。
				if (sawInProgress && !status?.completed) {
					ledger.backendCheckpoint = undefined;
					return undefined;
				}
			}

			if (event.signal?.aborted || this.ledgers.get(piSessionKey) !== ledger || !ledger.conn.isAlive) {
				return undefined;
			}

			if (status?.completed && status.stepIdx > ledger.lastObservedCheckpointStepIdx) {
				const postPollVerified = this.verifyProjectionForNativeCompaction(
					ledger,
					event,
					ctx,
					isVirtualModel,
				);
				if (!postPollVerified) {
					return undefined;
				}
				ledger.lastObservedCheckpointStepIdx = status.stepIdx;
				ledger.backendCompactedRecently = true;

				const checkpointModel =
					this.resolvePhysicalAgyCatalogModel(ledger.lastSelectedModelId) ??
					(ctx.model?.provider === ANTIGRAVITY_PROVIDER_ID ? ctx.model : undefined);
				const triggerTokens = status.triggerPromptTokens ?? ledger.peakUsedTokens;
				const isAuthoritative = status.triggerPromptTokens !== undefined;
				if (checkpointModel && triggerTokens !== undefined) {
					const learned = learnObservedCheckpointCeiling(
						checkpointModel.id,
						triggerTokens,
						checkpointModel.contextWindow,
						isAuthoritative,
						ledger.authFingerprint,
					);
					if (learned !== undefined) {
						if (ledger.authFingerprint === computeAgyAuthStateFingerprint(this.currentConfig)) {
							this.refreshModelContextWindow(checkpointModel, ledger.authFingerprint);
						}
						this.persistObservedLimitIfEnabled(checkpointModel.id, ledger.authFingerprint);
					}
				}

				const syncedVisible = postPollVerified.allVisible.slice(
					0,
					postPollVerified.verifiedSyncedCount,
				);
				const proven = await this.resolveProvenCheckpointCoverage(
					ledger,
					status.stepIdx,
					status.stepsAfterCheckpoint,
					syncedVisible,
				);
				if (!proven || !proven.provenForAutoCompact) {
					// 后端已产生更高 stepIdx 的新检查点但无法严格证明其覆盖范围：
					// 必须立即作废已被取代的旧 backendCheckpoint，防止下一次调用因水位已推进而回退签发旧摘要（P1-2）。
					ledger.backendCheckpoint = undefined;
					return undefined;
				}
				const coveredSlice = syncedVisible.slice(0, proven.messageCount);
				ledger.backendCheckpoint = {
					agySessionId: ledger.agySessionId,
					stepIdx: status.stepIdx,
					messageCount: coveredSlice.length,
					transcriptDigest: computeTranscriptDigest(coveredSlice),
					strictDigest: computeStrictCompactionDigest(coveredSlice),
					summary: status.summary,
					provenForAutoCompact: true,
					detectedInCurrentStep: proven.usedPathB,
				};
				ledger.syncedPostCheckpointProjectedCount = 0;
				newlyDetectedCurrentTurn = proven.usedPathB;
			}
		}

		// SQLite 轮询之后重新核验取消信号、ledger 身份与当前投影一致性
		if (event.signal?.aborted || this.ledgers.get(piSessionKey) !== ledger || !ledger.conn.isAlive) {
			return undefined;
		}
		const verified = this.verifyProjectionForNativeCompaction(ledger, event, ctx, isVirtualModel);
		if (!verified) {
			return undefined;
		}

		const ckpt = ledger.backendCheckpoint;
		if (
			!ckpt ||
			!ckpt.provenForAutoCompact ||
			!ckpt.strictDigest ||
			ckpt.agySessionId !== ledger.agySessionId ||
			ckpt.stepIdx < ledger.lastObservedCheckpointStepIdx ||
			ckpt.stepIdx <= (ledger.lastSyncedToPiCheckpointStepIdx ?? -1)
		) {
			return undefined;
		}

		// 核心安全不变量（P0-1 + P0-2）：
		// 1. 校验原生检查点摘要对应的严格全内容前缀（strictDigest）与当前投影完全一致；
		// 2. 校验原生检查点可信覆盖范围（ckpt.messageCount）完整覆盖本次 Pi 将丢弃的全部前缀消息（discardedCount）。
		if (
			ckpt.messageCount <= 0 ||
			ckpt.messageCount > verified.allVisible.length ||
			ckpt.messageCount < verified.discardedCount ||
			computeTranscriptDigest(verified.allVisible.slice(0, ckpt.messageCount)) !==
				ckpt.transcriptDigest ||
			computeStrictCompactionDigest(verified.allVisible.slice(0, ckpt.messageCount)) !==
				ckpt.strictDigest
		) {
			return undefined;
		}

		// 若非本轮刚触发且经证明无后续轮次的原生压缩，额外验证当前会话水位确实低于触发前的 tokensBefore，双重防旧摘要误用；
		// 兼容 buildFinalStepUsage / persistTurnAnchor 先于 session_before_compact 完成当步探测的情形（P2-4）。
		const isCurrentTurnFreshCheckpoint =
			newlyDetectedCurrentTurn || Boolean(ckpt.detectedInCurrentStep);
		if (
			!isCurrentTurnFreshCheckpoint &&
			(typeof ledger.usedTokens !== "number" ||
				ledger.usedTokens <= 0 ||
				ledger.usedTokens >= event.preparation.tokensBefore * 0.75)
		) {
			return undefined;
		}

		const summary = (
			ckpt.summary ??
			(await readSqliteCheckpointSummaryAtStep(
				this.currentConfig,
				ledger.agySessionId,
				ckpt.stepIdx,
			))
		)?.trim();

		if (
			!summary ||
			event.signal?.aborted ||
			this.ledgers.get(piSessionKey) !== ledger ||
			!ledger.conn.isAlive ||
			ledger.backendCheckpoint?.agySessionId !== ledger.agySessionId ||
			ledger.backendCheckpoint?.stepIdx !== ckpt.stepIdx ||
			ledger.backendCheckpoint?.strictDigest !== ckpt.strictDigest
		) {
			return undefined;
		}
		const finalVerified = this.verifyProjectionForNativeCompaction(
			ledger,
			event,
			ctx,
			isVirtualModel,
		);
		if (
			!finalVerified ||
			ckpt.messageCount > finalVerified.allVisible.length ||
			ckpt.messageCount < finalVerified.discardedCount ||
			computeStrictCompactionDigest(finalVerified.allVisible.slice(0, ckpt.messageCount)) !==
				ckpt.strictDigest
		) {
			return undefined;
		}

		ckpt.summary = summary;
		const token = crypto.randomUUID();
		ledger.pendingNativeCompactionSync = {
			token,
			agySessionId: ledger.agySessionId,
			stepIdx: ckpt.stepIdx,
			summary,
		};

		return {
			compaction: {
				summary,
				firstKeptEntryId: event.preparation.firstKeptEntryId,
				tokensBefore: event.preparation.tokensBefore,
				details: {
					antigravityNativeCheckpoint: {
						token,
						agySessionId: ledger.agySessionId,
						stepIdx: ckpt.stepIdx,
					},
				},
			},
		};
	}

	/** 压缩失败或被取消时清理待确认的原生压缩同步状态，防止后续会话误认 */
	handleSessionCompactFailed(ctx: ExtensionContext): void {
		const piSessionKey = this.resolveCurrentPiSessionKey(ctx.sessionManager?.getSessionId?.());
		const ledger = this.ledgers.get(piSessionKey);
		if (ledger) {
			ledger.pendingNativeCompactionSync = undefined;
		}
	}

	/** 将已完成原生压缩同步的活跃 AGY ledger 前缀、投影计数与检查点边界对齐至压缩后的 Pi 投影 */
	private realignLedgerAfterNativeCompaction(
		ledger: ManagedSessionLedger,
		postCompactVisible: readonly (UserMessage | AssistantMessage | ToolResultMessage)[],
		isActiveTurn: boolean,
		syncedStepIdx: number,
	): void {
		const postProjection = inspectTrafficOptProjectionState(postCompactVisible);
		ledger.syncedProjectionDigest = postProjection.projectionDigest;
		ledger.syncedProjectedCount = postProjection.archivedCount;
		ledger.syncedPostCheckpointProjectedCount = postProjection.archivedCount;
		ledger.failedTurnSyncedPrefix = undefined;
		// 压缩后的投影坐标已整体重建，以本次严格确认的 syncedStepIdx 与已消费水位建立新坐标系原点，避免后续原生检查点永久断链（P1-1）
		const postCompactBoundaryStepIdx = Math.max(syncedStepIdx, ledger.lastConsumedStepIdx);
		ledger.verifiedStepBoundaries = [];

		// 仅当 ledger.backendCheckpoint 仍精确指向本次确认的 stepIdx 时才重对齐为 messageCount: 1；
		// 若期间已推进至更新的 stepIdx，清除过期坐标避免将新检查点与旧摘要错绑。
		if (ledger.backendCheckpoint) {
			if (
				postCompactVisible.length > 0 &&
				ledger.backendCheckpoint.agySessionId === ledger.agySessionId &&
				ledger.backendCheckpoint.stepIdx === syncedStepIdx
			) {
				const summarySlice = postCompactVisible.slice(0, 1);
				ledger.backendCheckpoint = {
					...ledger.backendCheckpoint,
					messageCount: 1,
					transcriptDigest: computeTranscriptDigest(summarySlice),
					strictDigest: computeStrictCompactionDigest(summarySlice),
					provenForAutoCompact: false,
					detectedInCurrentStep: false,
				};
			} else {
				ledger.backendCheckpoint = undefined;
			}
		}

		if (!isActiveTurn) {
			ledger.initialReplayPending = false;
			ledger.syncedMessageCount = postCompactVisible.length;
			ledger.syncedTranscriptDigest = computeTranscriptDigest(postCompactVisible);
			ledger.syncedStrictDigest = computeStrictCompactionDigest(postCompactVisible);
			if (postCompactVisible.length > 0 && postCompactBoundaryStepIdx >= 0) {
				ledger.verifiedStepBoundaries = [
					{
						maxStepIdx: postCompactBoundaryStepIdx,
						messageCount: postCompactVisible.length,
						transcriptDigest: ledger.syncedTranscriptDigest,
						strictDigest: ledger.syncedStrictDigest,
					},
				];
			}
			ledger.inTurnSyncedPrefix = undefined;
			ledger.pendingPostCompactRealignment = false;
			return;
		}

		// 工具循环中途压缩（P1-1）：
		// 仅将已由 AGY 实际收到的最新 assistant(toolUse) 之前的前缀登记为 inTurnSyncedPrefix 与新时间线原点，
		// 绝不把压缩后尾部尚未送达 AGY 的宿主 toolResult 误记为普通 syncedMessageCount；
		// 将 syncedMessageCount 置零，确保即使压缩后立刻按 Esc 中断，下轮也会走 failedTurnSyncedPrefix 补发未送达的宿主工具结果。
		let lastToolUseIdx = -1;
		for (let i = postCompactVisible.length - 1; i >= 0; i--) {
			const msg = postCompactVisible[i];
			if (msg.role === "assistant" && msg.stopReason === "toolUse") {
				lastToolUseIdx = i;
				break;
			}
		}
		if (lastToolUseIdx >= 0) {
			const prefix = postCompactVisible.slice(0, lastToolUseIdx + 1);
			const toolUseMsg = postCompactVisible[lastToolUseIdx] as AssistantMessage;
			const toolCallIds = toolUseMsg.content
				.filter((b): b is Extract<typeof b, { type: "toolCall" }> => b.type === "toolCall")
				.map((b) => b.id);
			const prefixDigest = computeTranscriptDigest(prefix);
			const prefixStrictDigest = computeStrictCompactionDigest(prefix);
			ledger.inTurnSyncedPrefix = {
				messageCount: prefix.length,
				transcriptDigest: prefixDigest,
				strictDigest: prefixStrictDigest,
				...(toolCallIds.length > 0 ? { lastAssistantToolCallIds: toolCallIds } : {}),
			};
			if (postCompactBoundaryStepIdx >= 0) {
				ledger.verifiedStepBoundaries = [
					{
						maxStepIdx: postCompactBoundaryStepIdx,
						messageCount: prefix.length,
						transcriptDigest: prefixDigest,
						strictDigest: prefixStrictDigest,
					},
				];
			}
		} else {
			ledger.inTurnSyncedPrefix = undefined;
		}
		ledger.syncedMessageCount = 0;
		ledger.syncedTranscriptDigest = "";
		ledger.syncedStrictDigest = "";
		ledger.pendingPostCompactRealignment = true;
	}

	/**
	 * 处理 `session_compact` 生命周期事件：
	 * - 仅当本轮唯一同步令牌、会话 ID 与 `stepIdx` 全部精确匹配时，保留该热会话（含进行中的 `activePump`、
	 *   后台任务与 `brain/<uuid>` 目录），并立即将同步前缀与检查点边界对齐至压缩后的 Pi 投影；
	 * - 否则（用户主动 `/compact`、外部模型压缩或 Pi 自行完成的自动压缩），关闭旧 ACP 会话使下一轮携带压缩摘要轻装重启。
	 */
	async handleSessionCompact(event: SessionCompactEvent, ctx: ExtensionContext): Promise<void> {
		const piSessionKey = this.resolveCurrentPiSessionKey(ctx.sessionManager?.getSessionId?.());
		const ledger = this.ledgers.get(piSessionKey);
		const pending = ledger?.pendingNativeCompactionSync;
		const marker = extractNativeCompactionMarker(event.compactionEntry.details);

		const matchedByToken = Boolean(
			ledger &&
				pending &&
				event.fromExtension &&
				marker &&
				marker.token === pending.token &&
				marker.agySessionId === ledger.agySessionId &&
				marker.stepIdx === pending.stepIdx &&
				event.compactionEntry.summary.trim() === pending.summary.trim(),
		);

		if (ledger && pending && matchedByToken) {
			ledger.pendingNativeCompactionSync = undefined;
			ledger.lastSyncedToPiCheckpointStepIdx = pending.stepIdx;
			ledger.backendCompactedRecently = true;

			try {
				const projected = ctx.sessionManager?.buildSessionProjection?.();
				if (!projected?.messages) {
					await this.teardownLedger(ledger);
					return;
				}
				const postCompactVisible = extractVisibleMessages(convertToLlm(projected.messages));
				const isActiveTurn = Boolean(ledger.activePump || ledger.parkedCalls.size > 0);
				this.realignLedgerAfterNativeCompaction(
					ledger,
					postCompactVisible,
					isActiveTurn,
					pending.stepIdx,
				);
			} catch {
				// 投影读取异常时安全回退关闭旧会话，避免前缀错位
				await this.teardownLedger(ledger);
			}
			return;
		}

		if (ledger) {
			ledger.pendingNativeCompactionSync = undefined;
		}
		await this.invalidatePiSession(piSessionKey);
	}

	/**
	 * 标记全部活跃会话在下一空闲轮次自动重载本机 `agy` 账号凭据（用于 `/agy login`、`/agy refresh` 或外部切账号后热生效）。
	 * 默认同步退休连接池中的旧空闲进程，确保后续模型探测与新会话立即加载最新账号。
	 */
	async markSessionsForAuthRefresh(forceResetProcesses = true): Promise<void> {
		for (const ledger of this.ledgers.values()) {
			ledger.authReloadPending = true;
		}
		if (forceResetProcesses) {
			await this.processManager.invalidateForAuthRefresh();
		}
	}

	/** 当检测到配额耗尽（429）或认证失效时，同步标记全部活跃会话与当前连接需在下一轮热重载账号 */
	private markAuthReloadRequired(
		ledger?: ManagedSessionLedger,
		connOverride?: AcpClientConnection,
	): void {
		for (const item of this.ledgers.values()) {
			item.authReloadPending = true;
		}
		const targetConn = connOverride ?? ledger?.conn;
		if (targetConn) {
			this.processManager.markConnectionAuthStale(targetConn);
		}
	}

	/** 在每轮对话正常稳定完结时，将最新会话锚点（含可选 SQLite 检查点）追加进 Pi `.jsonl` 分支 */
	async persistTurnAnchor(
		messagesSnapshot?: readonly (UserMessage | AssistantMessage | ToolResultMessage)[],
		piSessionId?: string,
	): Promise<void> {
		if (messagesSnapshot && messagesSnapshot.length > 0) {
			const tail = messagesSnapshot[messagesSnapshot.length - 1];
			if (
				tail.role === "assistant" &&
				(tail.stopReason === "aborted" ||
					tail.stopReason === "error" ||
					tail.stopReason === "toolUse")
			) {
				return;
			}
		}

		const key = this.resolveCurrentPiSessionKey(piSessionId);
		const ledger = this.ledgers.get(key);
		if (!ledger || ledger.activePump || ledger.parkedCalls.size > 0) {
			return;
		}

		const settled = await this.waitForInFlightPrompt(ledger, 1_500);
		if (!settled || ledger.initialReplayPending || ledger.activePump || ledger.parkedCalls.size > 0) {
			return;
		}

		const checkpointModel =
			this.resolvePhysicalAgyCatalogModel(ledger.lastSelectedModelId) ??
			(this.activeContext?.model?.provider === ANTIGRAVITY_PROVIDER_ID
				? this.activeContext.model
				: undefined);

		if (messagesSnapshot) {
			const snapTranscriptDigest = computeTranscriptDigest(messagesSnapshot);
			const snapStrictDigest = computeStrictCompactionDigest(messagesSnapshot);
			// 若本会话已记录精确同步前缀，但 turn_end 快照长度或严格内容与之不符（如扩展在生成期间异步插队了未送达 AGY 的可见消息），
			// 绝不盲目推进 syncedMessageCount 或落盘失真锚点，仅保留窗口学习后立即返回（P0-3）。
			if (
				ledger.syncedMessageCount > 0 &&
				(messagesSnapshot.length !== ledger.syncedMessageCount ||
					snapStrictDigest !== ledger.syncedStrictDigest)
			) {
				await this.syncBackendCheckpointIfDetected(
					ledger,
					undefined,
					checkpointModel,
					ledger.usedTokens,
					true,
				);
				return;
			}
			ledger.syncedMessageCount = messagesSnapshot.length;
			ledger.syncedTranscriptDigest = snapTranscriptDigest;
			ledger.syncedStrictDigest = snapStrictDigest;
		}

		await this.syncBackendCheckpointIfDetected(
			ledger,
			messagesSnapshot,
			checkpointModel,
			ledger.usedTokens,
			true,
		);

		const dbCheckpoint = await captureSqliteCheckpoint(this.currentConfig, ledger.agySessionId);
		if (messagesSnapshot && dbCheckpoint && dbCheckpoint.steps > 0) {
			// 仅当经过前序连续性、当步完整输入与本轮回复归属四重正向证据验证后，才允许登记新历史边界（P0-1）
			const maxPlannerStepIdx = await readCurrentMaxSqlitePlannerStepIdx(
				this.currentConfig,
				ledger.agySessionId,
			);
			if (
				maxPlannerStepIdx >= 0 &&
				(await this.verifyTurnStepBoundaryEvidence(ledger, maxPlannerStepIdx, messagesSnapshot))
			) {
				this.recordVerifiedStepBoundary(ledger, maxPlannerStepIdx, messagesSnapshot);
			}
		}
		const latestVerifiedBoundary =
			ledger.verifiedStepBoundaries[ledger.verifiedStepBoundaries.length - 1];
		const persistableVerifiedStepBoundary: VerifiedStepBoundaryAnchor | undefined =
			latestVerifiedBoundary &&
			latestVerifiedBoundary.maxStepIdx >= 0 &&
			latestVerifiedBoundary.messageCount > 0 &&
			latestVerifiedBoundary.messageCount <= ledger.syncedMessageCount &&
			(!messagesSnapshot ||
				computeStrictCompactionDigest(messagesSnapshot.slice(0, latestVerifiedBoundary.messageCount)) ===
					latestVerifiedBoundary.strictDigest)
				? {
						maxStepIdx: latestVerifiedBoundary.maxStepIdx,
						messageCount: latestVerifiedBoundary.messageCount,
						transcriptDigest: latestVerifiedBoundary.transcriptDigest,
						strictDigest: latestVerifiedBoundary.strictDigest,
					}
				: undefined;
		const persistableBackendCheckpoint: BackendCheckpointAnchor | undefined =
			ledger.backendCheckpoint &&
			ledger.backendCheckpoint.agySessionId === ledger.agySessionId &&
			ledger.backendCheckpoint.messageCount > 0 &&
			ledger.backendCheckpoint.messageCount <= ledger.syncedMessageCount
				? {
						stepIdx: ledger.backendCheckpoint.stepIdx,
						messageCount: ledger.backendCheckpoint.messageCount,
						transcriptDigest: ledger.backendCheckpoint.transcriptDigest,
						...(ledger.backendCheckpoint.strictDigest
							? { strictDigest: ledger.backendCheckpoint.strictDigest }
							: {}),
						...(typeof ledger.backendCheckpoint.provenForAutoCompact === "boolean"
							? { provenForAutoCompact: ledger.backendCheckpoint.provenForAutoCompact }
							: {}),
					}
				: undefined;
		const anchor: AgySessionAnchor = {
			version: 1,
			agySessionId: ledger.agySessionId,
			toolMode: ledger.toolMode,
			transcriptDigest: ledger.syncedTranscriptDigest,
			messageCount: ledger.syncedMessageCount,
			mountDigest: ledger.mountDigest,
			toolsDigest: ledger.toolsDigest,
			...(ledger.syncedProjectedCount > 0
				? {
						projectionDigest: ledger.syncedProjectionDigest,
						projectedCount: ledger.syncedProjectedCount,
					}
				: {}),
			...(typeof ledger.usedTokens === "number" ? { usedTokens: ledger.usedTokens } : {}),
			...(persistableBackendCheckpoint
				? { backendCheckpoint: persistableBackendCheckpoint }
				: {}),
			...(persistableVerifiedStepBoundary
				? { verifiedStepBoundary: persistableVerifiedStepBoundary }
				: {}),
			...(typeof ledger.lastSyncedToPiCheckpointStepIdx === "number"
				? { lastSyncedToPiCheckpointStepIdx: ledger.lastSyncedToPiCheckpointStepIdx }
				: {}),
			dbCheckpoint,
		};

		try {
			this.pi.appendEntry(AGY_SESSION_ANCHOR_CUSTOM_TYPE, anchor);
		} catch {
			// 非持久化模式或只读上下文下忽略
		}
	}

	/** 供 `/agy sessions` 浏览导入后直接建立内存与分支锚点绑定 */
	registerImportedSessionAnchor(params: {
		agySessionId: string;
		visibleMessages: readonly (UserMessage | AssistantMessage | ToolResultMessage)[];
		mountDigest: string;
		importedRaw?: boolean;
	}): AgySessionAnchor {
		const anchor: AgySessionAnchor = {
			version: 1,
			agySessionId: params.agySessionId,
			toolMode: this.currentConfig.toolMode,
			transcriptDigest: computeTranscriptDigest(params.visibleMessages),
			messageCount: params.visibleMessages.length,
			mountDigest: params.mountDigest,
			toolsDigest: "",
			importedRaw: params.importedRaw,
		};
		try {
			this.pi.appendEntry(AGY_SESSION_ANCHOR_CUSTOM_TYPE, anchor);
		} catch {
			// 忽略
		}
		return anchor;
	}

	/**
	 * 当用户按下 `Esc` 中断流或在工具执行期间中断整个 Agent Run 时，
	 * 0 毫秒同步清理挂起中的 MCP 工具调用与活跃队列，并发送 ACP 单向 `session/cancel` 通知。
	 */
	cancelActiveTurnForPiSession(piSessionId?: string): void {
		const key = piSessionId || this.resolveCurrentPiSessionKey();
		const ledger = this.ledgers.get(key);
		if (!ledger) return;
		if (!ledger.activePump && ledger.parkedCalls.size === 0 && !ledger.inFlightPrompt) {
			return;
		}
		this.abortLedgerTurnNonBlocking(ledger);
	}

	/** 轮次收口后，仅后台任务仍需按原身份接收迟到更新。 */
	private clearTurnToolCallIds(ledger: ManagedSessionLedger): void {
		ledger.hostMcpAnnouncementIds.clear();
		for (const id of ledger.nonHostToolCallIds) {
			if (!this.backgroundTasks.has(ledger.agySessionId, id)) {
				ledger.nonHostToolCallIds.delete(id);
			}
		}
	}

	private abortLedgerTurnNonBlocking(ledger: ManagedSessionLedger): void {
		ledger.pendingNativeCompactionSync = undefined;
		if (!ledger.initialReplayPending && ledger.inTurnSyncedPrefix) {
			ledger.failedTurnSyncedPrefix = ledger.inTurnSyncedPrefix;
		} else if (ledger.pendingPostCompactRealignment) {
			// 工具循环中途压缩后若在无 toolUse 前缀下被中止，清空未完成对齐的同步前缀使下轮安全重建，绝不跳过未送达结果
			ledger.syncedMessageCount = 0;
			ledger.syncedTranscriptDigest = "";
			ledger.syncedStrictDigest = "";
			ledger.failedTurnSyncedPrefix = undefined;
		}
		if (ledger.pendingPostCompactRealignment) {
			ledger.inTurnSyncedPrefix = undefined;
		}
		ledger.pendingPostCompactRealignment = false;
		this.httpMcpBridge.markSessionTurnCancelled(ledger.agySessionId);
		this.mirrorBroker.abortSessionCalls(ledger.agySessionId, "Aborted");
		this.clearBackgroundTasksForSession(ledger.agySessionId);
		this.clearTurnToolCallIds(ledger);
		for (const [, parked] of ledger.parkedCalls) {
			parked.settle({
				isError: true,
				content: [{ type: "text", text: "Cancelled" }],
			});
		}
		ledger.parkedCalls.clear();
		ledger.pendingGenSlicePool = undefined;
		if (ledger.activePump) {
			ledger.activePump.finished = true;
		}
		ledger.activePump = undefined;
		ledger.conn.notify("session/cancel", { sessionId: ledger.agySessionId });
	}

	/**
	 * 等待会话在途的 `session/prompt` 请求结算完成。
	 * 若超出最大容忍时间仍未结算（例如底层进程死锁），返回 `false` 以便上层驱逐卡死进程并无缝重建。
	 */
	private async waitForInFlightPrompt(
		ledger: ManagedSessionLedger,
		timeoutMs: number,
		signal?: AbortSignal,
	): Promise<boolean> {
		const inflight = ledger.inFlightPrompt;
		if (!inflight) return true;
		if (signal?.aborted) return false;

		return new Promise<boolean>((resolve) => {
			let done = false;
			const finish = (ok: boolean) => {
				if (done) return;
				done = true;
				clearTimeout(timer);
				signal?.removeEventListener("abort", onAbort);
				resolve(ok);
			};

			const onAbort = () => finish(false);
			signal?.addEventListener("abort", onAbort, { once: true });

			const timer = setTimeout(() => {
				finish(false);
			}, timeoutMs);

			void inflight.finally(() => {
				finish(true);
			});
		});
	}

	/** 驱逐已卡死的后端连接与会话绑定，确保下一轮消息能通过健康新进程正常响应 */
	private async discardWedgedLedger(ledger: ManagedSessionLedger): Promise<void> {
		this.ledgers.delete(ledger.piSessionKey);
		this.ledgersByAgyId.delete(ledger.agySessionId);

		for (const [, parked] of ledger.parkedCalls) {
			parked.settle({
				isError: true,
				content: [{ type: "text", text: "Session reset" }],
			});
		}
		ledger.parkedCalls.clear();
		ledger.detachedCallIds.clear();
		ledger.activePump = undefined;
		ledger.inFlightPrompt = undefined;
		ledger.pendingNativeCompactionSync = undefined;
		ledger.pendingPostCompactRealignment = false;

		if (ledger.mcpToken) {
			this.httpMcpBridge.unregisterSessionBinding(ledger.mcpToken);
		}
		this.mirrorBroker.abortSessionCalls(ledger.agySessionId, "Session reset");
		this.retireToolSession(ledger);
		await this.processManager.evict(ledger.conn);
	}

	/** Pi `registerProvider` 核心流式入口 */
	streamSimple(
		model: Model<Api>,
		context: TranscriptContext,
		options?: SimpleStreamOptions,
	): AssistantMessageEventStream {
		const writer = new StepStreamWriter(model, {
			thinkingLevel: options?.reasoning,
		});

		const signal = options?.signal;
		const piSessionKeyForAbort = this.resolveCurrentPiSessionKey(options?.sessionId);
		const primaryLedgerForAbort = this.ledgers.get(piSessionKeyForAbort);
		const hasBusyPrimaryForAbort = Boolean(
			primaryLedgerForAbort &&
				(primaryLedgerForAbort.activePump || primaryLedgerForAbort.parkedCalls.size > 0),
		);
		// 旁路单轮辅助请求拥有独立临时会话与取消信号，取消辅助请求绝不得误杀正在运行的主会话（P1-4）
		const isAuxRequest = isAuxiliarySingleTurnRequest(context, options, hasBusyPrimaryForAbort);
		if (signal?.aborted) {
			if (!isAuxRequest) {
				this.cancelActiveTurnForPiSession(options?.sessionId);
			}
			writer.fail("aborted", "Request aborted by user");
			return writer.stream;
		}

		const onImmediateAbort = () => {
			if (!isAuxRequest) {
				this.cancelActiveTurnForPiSession(options?.sessionId);
			}
			if (!writer.isTerminated) {
				writer.fail("aborted", "Request aborted by user");
			}
		};
		signal?.addEventListener("abort", onImmediateAbort, { once: true });

		void this.runStreamStep(writer, model, context, options)
			.catch((error) => {
				if (!writer.isTerminated) {
					const isAborted = Boolean(signal?.aborted);
					const msg = error instanceof Error ? error.message : String(error);
					writer.fail(isAborted ? "aborted" : "error", msg);
				}
			})
			.finally(() => {
				signal?.removeEventListener("abort", onImmediateAbort);
			});

		return writer.stream;
	}

	async dispose(): Promise<void> {
		for (const ledger of Array.from(this.ledgers.values())) {
			await this.teardownLedger(ledger);
		}
		this.ledgers.clear();
		this.ledgersByAgyId.clear();
		this.backgroundTasks.clear();
		for (const entry of this.detachedAgentMessages.values()) {
			if (entry.timer) clearTimeout(entry.timer);
		}
		this.detachedAgentMessages.clear();
		if (this.backgroundWidgetTimer) {
			clearInterval(this.backgroundWidgetTimer);
			this.backgroundWidgetTimer = undefined;
		}
		this.backgroundWidgetShown = false;
		await this.httpMcpBridge.dispose();
		await this.processManager.disposeAll();
	}

	/** 借用带回放监听器的临时监听通道（供 `/agy sessions` 的 `session/load` 使用） */
	registerAuxiliaryUpdateListener(
		agySessionId: string,
		listener: (update: AcpSessionUpdatePayload) => void,
	): () => void {
		this.auxUpdateListeners.set(agySessionId, listener);
		return () => {
			this.auxUpdateListeners.delete(agySessionId);
		};
	}

	private resolveCurrentPiSessionKey(explicitSessionId?: string): string {
		if (explicitSessionId) return explicitSessionId;
		try {
			const sm = this.activeContext?.sessionManager;
			const id = sm?.getSessionId?.();
			if (id) return id;
		} catch {
			// 忽略
		}
		return DEFAULT_SESSION_KEY;
	}

	private handleSessionUpdate(notification: AcpSessionUpdateNotification): void {
		const { sessionId, update } = notification;

		const auxListener = this.auxUpdateListeners.get(sessionId);
		if (auxListener) {
			auxListener(update);
			return;
		}

		const ledger = this.ledgersByAgyId.get(sessionId);
		if (!ledger) return;

		if (update.sessionUpdate === "usage_update") {
			if (typeof update.used === "number") {
				if (
					typeof ledger.usedTokens === "number" &&
					ledger.usedTokens > 64_000 &&
					update.used < ledger.usedTokens * 0.65
				) {
					ledger.peakUsedTokens = Math.max(ledger.peakUsedTokens ?? 0, ledger.usedTokens);
					ledger.backendCompactedRecently = true;
				} else {
					ledger.peakUsedTokens = Math.max(ledger.peakUsedTokens ?? 0, update.used);
				}
				ledger.usedTokens = update.used;
			}
			const reportedSize = normalizeReportedContextWindow(update.size);
			if (reportedSize !== undefined) {
				ledger.windowSize = reportedSize;
				const activeModel = this.activeContext?.model;
				const targetModelId =
					ledger.lastSelectedModelId ??
					(activeModel?.provider === ANTIGRAVITY_PROVIDER_ID ? activeModel.id : undefined);
				if (targetModelId) {
					if (recordObservedContextWindow(targetModelId, reportedSize, ledger.authFingerprint)) {
						this.persistObservedLimitIfEnabled(targetModelId, ledger.authFingerprint);
					}
				}
				const catalogModel = this.resolvePhysicalAgyCatalogModel(targetModelId);
				if (
					catalogModel &&
					(!ledger.lastSelectedModelId || catalogModel.id === ledger.lastSelectedModelId) &&
					ledger.authFingerprint === computeAgyAuthStateFingerprint(this.currentConfig)
				) {
					this.refreshModelContextWindow(catalogModel, ledger.authFingerprint, reportedSize);
				}
			}
			updateAntigravityStatusBar(
				this.activeContext,
				this.currentConfig,
				this.getTelemetrySnapshot(ledger.piSessionKey),
			);
			return;
		}

		if (update.sessionUpdate === "session_info_update") {
			const newTitle = update.title?.trim();
			if (newTitle) {
				try {
					if (!this.pi.getSessionName()) {
						this.pi.setSessionName(newTitle);
					}
				} catch {
					// 忽略未绑定运行态
				}
			}
			return;
		}

		if (update.sessionUpdate === "config_option_update" && update.configOptions) {
			this.applyLedgerModeMetadata(ledger, update.configOptions, undefined, { mergePartial: true });
			updateAntigravityStatusBar(
				this.activeContext,
				this.currentConfig,
				this.getTelemetrySnapshot(ledger.piSessionKey),
			);
			return;
		}

		if (update.sessionUpdate === "current_mode_update" && update.currentModeId) {
			ledger.effectiveExecMode = update.currentModeId;
			updateAntigravityStatusBar(
				this.activeContext,
				this.currentConfig,
				this.getTelemetrySnapshot(ledger.piSessionKey),
			);
			return;
		}

		if (
			update.sessionUpdate === "agent_thought_chunk" ||
			update.sessionUpdate === "agent_message_chunk"
		) {
			// 在推入队列的同时立即结算仍未显式上报 completed 的挂起镜像工具，消除队列尚未被下一轮消费时的死锁窗口
			this.mirrorBroker.completePendingCallsImplicitly(sessionId);
			// 正文或思考可能与权限请求交错，镜像隐式结算不代表调用身份已失效。
			const pump = ledger.activePump;
			if (!pump || pump.finished) {
				// 轮次之外到达的正文（如后台任务完成后的汇报）没有活跃 pump 承接，改为通知用户
				if (update.sessionUpdate === "agent_message_chunk") {
					this.collectDetachedAgentMessage(sessionId, update);
				}
				return;
			}
			pump.queue.push({ kind: "acp_update", update });
			return;
		}

		// 处理工具调用事件路由：优先依据真实 `update.name` 精准区分宿主 MCP 工具前置宣告与 AGY 原生工具调用
		if (update.sessionUpdate === "tool_call") {
			const hasActiveTurn = Boolean(ledger.activePump && !ledger.activePump.finished);
			const isTerminal = isTerminalToolStatus(update.status);
			const isHostMcpAnnouncement = this.isHostMcpToolEvent(
				ledger,
				update.title,
				update.name,
				update.rawInput,
				update.args,
			);
			if (update.toolCallId) {
				if (isTerminal) {
					ledger.hostMcpAnnouncementIds.delete(update.toolCallId);
					ledger.nonHostToolCallIds.delete(update.toolCallId);
				} else if (hasActiveTurn) {
					if (isHostMcpAnnouncement) {
						ledger.nonHostToolCallIds.delete(update.toolCallId);
						ledger.hostMcpAnnouncementIds.add(update.toolCallId);
					} else {
						ledger.hostMcpAnnouncementIds.delete(update.toolCallId);
						ledger.nonHostToolCallIds.add(update.toolCallId);
					}
				}
			}
			if (isHostMcpAnnouncement) {
				const announcedName =
					this.extractHostMcpAnnouncementName(
						ledger,
						update.title,
						update.name,
						update.rawInput,
						update.args,
					) ||
					update.name ||
					update.title ||
					"";
				this.httpMcpBridge.recordAcpToolAnnouncement(sessionId, announcedName);
				if (ledger.activePump && !ledger.activePump.finished) {
					ledger.activePump.pendingAnnouncedMcpCount++;
				}
				return;
			}

			if (ledger.toolMode === "pi-tools") {
				// 忽略 pi-tools 模式下非宿主 MCP 的后端内部自执行工具事件，避免污染门控计数或派发未激活的镜像工具
				return;
			}

			// 模式 A / Hybrid 下的 AGY 原生工具调用：先同步登记状态，避免紧随其后到达的正文触发隐式完结时找不到该调用
			this.mirrorBroker.registerOrUpdateCall(sessionId, update);
			ledger.activePump?.queue.push({ kind: "acp_update", update });
			return;
		}

		if (update.sessionUpdate === "tool_call_update") {
			const isKnownNonHost = Boolean(
				update.toolCallId && ledger.nonHostToolCallIds.has(update.toolCallId),
			);
			const isHostMcp =
				!isKnownNonHost &&
				(ledger.hostMcpAnnouncementIds.has(update.toolCallId) ||
					this.isHostMcpToolEvent(ledger, update.title, update.name, update.rawInput, update.args));
			const isBackground = this.backgroundTasks.has(sessionId, update.toolCallId);
			if (isTerminalToolStatus(update.status)) {
				ledger.hostMcpAnnouncementIds.delete(update.toolCallId);
				// 后台跟踪器只在 completed / failed 时收口，取消更新后仍需接收迟到终态。
				if (!isBackground || update.status === "completed" || update.status === "failed") {
					ledger.nonHostToolCallIds.delete(update.toolCallId);
				}
			}
			if (!isHostMcp && ledger.toolMode !== "pi-tools") {
				if (isBackground) {
					// 已转入后台的命令由跟踪器接手，迟到的终态更新不再静默丢弃
					const finished = this.backgroundTasks.applyToolCallUpdate(sessionId, update);
					this.refreshBackgroundTaskUi();
					if (finished) {
						this.notifyBackgroundTaskFinished(finished);
					}
				} else {
					this.mirrorBroker.registerOrUpdateCall(sessionId, update, { isUpdateOnly: true });
					const terminated = this.backgroundTasks.markKilledByTaskId(sessionId, update);
					if (terminated) {
						ledger.nonHostToolCallIds.delete(terminated.toolCallId);
						this.refreshBackgroundTaskUi();
						this.notifyBackgroundTaskFinished(terminated);
					}
				}
			}
			return;
		}

		ledger.activePump?.queue.push({ kind: "acp_update", update });
	}

	/** 接手模型已继续下一步但仍在后台运行的原生命令：登记跟踪并补齐任务 ID 与日志路径 */
	private handleDetachedMirrorCalls(agySessionId: string, calls: DetachedMirrorCall[]): void {
		for (const call of calls) {
			this.backgroundTasks.register(agySessionId, call);
			void this.resolveBackgroundTaskDetails(agySessionId, call.toolCallId);
		}
		this.refreshBackgroundTaskUi();
	}

	private async resolveBackgroundTaskDetails(
		agySessionId: string,
		toolCallId: string,
	): Promise<void> {
		for (const delayMs of [0, 400, 2_000]) {
			if (delayMs > 0) {
				await new Promise<void>((resolve) => {
					const wait = setTimeout(resolve, delayMs);
					wait.unref?.();
				});
			}
			if (!this.backgroundTasks.has(agySessionId, toolCallId)) return;
			const details = await lookupBackgroundTaskDetails(
				this.currentConfig,
				agySessionId,
				toolCallId,
			);
			if (!details) continue;
			this.backgroundTasks.attachDetails(agySessionId, toolCallId, details);
			this.mirrorBroker.attachBackgroundTaskInfo(toolCallId, details, agySessionId);
			this.refreshBackgroundTaskUi();
			return;
		}
	}

	private collectDetachedAgentMessage(
		agySessionId: string,
		update: Extract<AcpSessionUpdatePayload, { content: unknown }>,
	): void {
		if (update.content.type !== "text" || !update.content.text) return;
		const entry = this.detachedAgentMessages.get(agySessionId) ?? { text: "" };
		entry.text += update.content.text;
		if (entry.timer) clearTimeout(entry.timer);
		entry.timer = setTimeout(() => {
			this.detachedAgentMessages.delete(agySessionId);
			const ctx = this.activeContext;
			if (!ctx?.hasUI) return;
			const message = formatDetachedAgentMessageNotice(entry.text);
			if (message) {
				ctx.ui.notify?.(message, "info");
			}
		}, 1_200);
		entry.timer.unref?.();
		this.detachedAgentMessages.set(agySessionId, entry);
	}

	private notifyBackgroundTaskFinished(record: BackgroundTaskRecord): void {
		const ctx = this.activeContext;
		if (!ctx?.hasUI) return;
		const { message, level } = formatBackgroundTaskFinishedNotice(record);
		ctx.ui.notify?.(message, level);
	}

	private clearBackgroundTasksForSession(agySessionId: string): void {
		this.backgroundTasks.clearSession(agySessionId);
		const pending = this.detachedAgentMessages.get(agySessionId);
		if (pending?.timer) clearTimeout(pending.timer);
		this.detachedAgentMessages.delete(agySessionId);
		this.refreshBackgroundTaskUi();
	}

	/** 旧 AGY 会话退役，后台任务与调用身份均不得迁移到新会话。 */
	private retireToolSession(ledger: ManagedSessionLedger): void {
		this.mirrorBroker.retireSession(ledger.agySessionId);
		ledger.hostMcpAnnouncementIds.clear();
		ledger.nonHostToolCallIds.clear();
		this.clearBackgroundTasksForSession(ledger.agySessionId);
	}

	/** 刷新后台任务挂件与状态栏；存在运行中任务时启动定时刷新以更新耗时与最新输出 */
	private refreshBackgroundTaskUi(): void {
		const ctx = this.activeContext;
		const running = this.backgroundTasks.listRunning();

		if (ctx?.hasUI && (running.length > 0 || this.backgroundWidgetShown)) {
			const lines = formatBackgroundTaskWidgetLines(running, Date.now(), (record) =>
				readTaskLogLastLine(record.logPath),
			);
			ctx.ui.setWidget?.(BACKGROUND_TASKS_WIDGET_KEY, lines);
			this.backgroundWidgetShown = lines !== undefined;
		}

		if (running.length > 0) {
			if (!this.backgroundWidgetTimer) {
				this.backgroundWidgetTimer = setInterval(() => this.refreshBackgroundTaskUi(), 5_000);
				this.backgroundWidgetTimer.unref?.();
			}
		} else if (this.backgroundWidgetTimer) {
			clearInterval(this.backgroundWidgetTimer);
			this.backgroundWidgetTimer = undefined;
		}

		updateAntigravityStatusBar(ctx, this.currentConfig, this.getTelemetrySnapshot());
	}

	private getSafeRegisteredTools(): Array<{ name: string; promptGuidelines?: readonly string[] }> {
		try {
			return this.pi.getAllTools();
		} catch {
			return [];
		}
	}

	private computeCustomizationMount(messages: readonly Message[], cwd: string) {
		return prepareCustomizationMount(messages as Message[], this.currentConfig, cwd, process.env, {
			registeredTools: this.getSafeRegisteredTools(),
		});
	}

	private applyLedgerModeMetadata(
		ledger: ManagedSessionLedger,
		configOptions: readonly AcpConfigOption[] | undefined,
		modes: AcpSessionNewResult["modes"] | undefined,
		options?: { mergePartial?: boolean },
	): void {
		if (configOptions) {
			const isPartial =
				Boolean(options?.mergePartial) &&
				ledger.configOptions.length > 0 &&
				!configOptions.some((o) => o.id === "model");
			ledger.configOptions = isPartial
				? mergeConfigOptionsById(ledger.configOptions, configOptions)
				: [...configOptions];
		}
		const meta = extractModeMetadata(configOptions ?? ledger.configOptions, modes);
		if (meta.availableModeIds.size > 0) {
			ledger.availableModeIds = meta.availableModeIds;
		}
		if (meta.currentModeId) {
			ledger.effectiveExecMode = meta.currentModeId;
		}
	}

	private matchesExposedHostMcpTool(ledger: ManagedSessionLedger, candidate: string): boolean {
		if (ledger.hostMcpTools.length === 0) return false;
		const trimmed = candidate.trim();
		if (!trimmed) return false;
		const lower = trimmed.toLowerCase();
		const hasPrefix = lower.startsWith("mcp_pi_tools_");
		const bare = hasPrefix ? lower.slice("mcp_pi_tools_".length) : lower;
		const bareNorm = normalizeToolMatchToken(bare);
		return ledger.hostMcpTools.some((t) => {
			const origLower = t.name.toLowerCase();
			const exposedLower = toExposedMcpToolName(t.name).toLowerCase();
			if (bare === origLower || bare === exposedLower) {
				return true;
			}
			if (hasPrefix && bareNorm.length > 0) {
				return (
					bareNorm === normalizeToolMatchToken(t.name) ||
					bareNorm === normalizeToolMatchToken(exposedLower)
				);
			}
			return false;
		});
	}

	private extractHostMcpAnnouncementName(
		ledger: ManagedSessionLedger,
		rawTitle: string | undefined,
		rawName?: string,
		rawInput?: unknown,
		args?: unknown,
	): string | undefined {
		const lowerName = rawName?.trim().toLowerCase() ?? "";
		if (lowerName === "call_mcp_tool" || !lowerName) {
			const toolName = hostMcpInputToolName(
				extractCallMcpToolInfo(rawInput, args),
				lowerName === "call_mcp_tool",
			);
			if (toolName) return toolName;
		}
		if (rawName && rawName.trim().length > 0) {
			return rawName.trim();
		}
		if (rawTitle && this.matchesExposedHostMcpTool(ledger, rawTitle)) {
			return rawTitle.trim();
		}
		return rawTitle?.trim() || undefined;
	}

	private isHostMcpToolEvent(
		ledger: ManagedSessionLedger,
		rawTitle: string | undefined,
		rawName?: string,
		rawInput?: unknown,
		args?: unknown,
	): boolean {
		if (ledger.hostMcpTools.length === 0) {
			return false;
		}
		const lowerName = rawName?.trim().toLowerCase();
		// 只有明确带宿主前缀的直接调用才忽略业务参数；裸名可能与原生或外部工具重名。
		if (lowerName?.startsWith("mcp_pi_tools_")) {
			return this.matchesExposedHostMcpTool(ledger, lowerName);
		}
		if (lowerName !== "call_mcp_tool" && hasNativeAgyCommandOrFileInput(rawInput, args)) {
			return false;
		}
		const info = extractCallMcpToolInfo(rawInput, args);
		if (info.serverName !== undefined && info.serverName !== MCP_SERVER_NAME) {
			return false;
		}
		if (lowerName && lowerName !== "call_mcp_tool") {
			return this.matchesExposedHostMcpTool(ledger, lowerName);
		}
		const toolName = hostMcpInputToolName(info, lowerName === "call_mcp_tool");
		if (toolName) {
			return this.matchesExposedHostMcpTool(ledger, toolName);
		}
		if (lowerName === "call_mcp_tool" || info.serverName !== undefined) {
			return false;
		}
		const trimmedTitle = rawTitle?.trim();
		if (!trimmedTitle) {
			return false;
		}
		const prefixedMatch = /^(?:run\s+|mcp\s+tool\s+)?(mcp_pi_tools_[a-zA-Z0-9_.-]+)$/i.exec(
			trimmedTitle,
		);
		if (prefixedMatch?.[1]) {
			return this.matchesExposedHostMcpTool(ledger, prefixedMatch[1]);
		}
		if (!/\s/.test(trimmedTitle)) {
			return this.matchesExposedHostMcpTool(ledger, trimmedTitle);
		}
		return false;
	}

	private isHostMcpPermissionRequest(
		ledger: ManagedSessionLedger,
		params: AcpRequestPermissionParams,
	): boolean {
		if (!ledger.mcpToken || ledger.hostMcpTools.length === 0) {
			return false;
		}
		const tc = params.toolCall;
		if (!tc) {
			return false;
		}
		if (tc.toolCallId && ledger.nonHostToolCallIds.has(tc.toolCallId)) {
			return false;
		}

		const lowerName = tc.name?.trim().toLowerCase();
		if (lowerName && lowerName !== "call_mcp_tool") {
			// 直接带宿主前缀的工具调用不受自身业务参数字段影响。
			return (
				lowerName.startsWith("mcp_pi_tools_") && this.matchesExposedHostMcpTool(ledger, lowerName)
			);
		}

		if (hasNativeAgyCommandOrFileInput(tc.rawInput)) {
			return false;
		}
		const info = extractCallMcpToolInfo(tc.rawInput);
		if (info.serverName !== undefined && info.serverName !== MCP_SERVER_NAME) {
			return false;
		}

		const toolName = hostMcpInputToolName(info, lowerName === "call_mcp_tool");
		if (toolName) {
			return this.matchesExposedHostMcpTool(ledger, toolName);
		}
		if (!lowerName && tc.toolCallId && ledger.hostMcpAnnouncementIds.has(tc.toolCallId)) {
			return true;
		}
		if (lowerName === "call_mcp_tool" || info.serverName !== undefined) {
			return false;
		}

		const trimmedTitle = tc.title?.trim();
		if (!trimmedTitle) {
			return false;
		}
		const prefixedMatch = /^(?:run\s+|mcp\s+tool\s+)?(mcp_pi_tools_[a-zA-Z0-9_.-]+)$/i.exec(
			trimmedTitle,
		);
		if (prefixedMatch?.[1]) {
			return this.matchesExposedHostMcpTool(ledger, prefixedMatch[1]);
		}
		return false;
	}

	private async runStreamStep(
		writer: StepStreamWriter,
		model: Model<Api>,
		context: TranscriptContext,
		options?: SimpleStreamOptions,
	): Promise<void> {
		// 同步当前配置对应的活跃账号观测桶，并支持 7 天 TTL 学习水位过期后原地自动恢复基准窗口。
		const activeAuthFp = computeAgyAuthStateFingerprint(this.currentConfig);
		setActiveObservedAuthFingerprint(activeAuthFp);
		this.refreshModelContextWindow(model, activeAuthFp);
		const piSessionKey = this.resolveCurrentPiSessionKey(options?.sessionId);
		const primaryLedger = this.ledgers.get(piSessionKey);
		const hasBusyPrimary = Boolean(
			primaryLedger && (primaryLedger.activePump || primaryLedger.parkedCalls.size > 0),
		);

		// 1. 旁路隔离单轮无工具辅助请求（压缩摘要、分支总结、预热等）
		if (isAuxiliarySingleTurnRequest(context, options, hasBusyPrimary)) {
			await this.runEphemeralAuxiliaryTurn(writer, model, context, options);
			return;
		}

		const cwd = this.activeContext?.cwd ?? process.cwd();
		const isProjectTrusted = this.activeContext?.isProjectTrusted?.() ?? false;
		const declaredTools = getCurrentTools(context.messages);
		const hostMcpTools = filterToolsForHostMcpBridge(declaredTools, this.currentConfig);
		const toolsDigest = computeToolsFingerprint(hostMcpTools);
		const visibleMessages = extractVisibleMessages(context.messages);

		// 2. 优先检查活跃轮次续接（2a / 2b）：不因中途编辑 AGENTS.md / SKILL.md 改变 mountDigest 而跳过挂起结算导致死锁，
		// 将规则挂载变更延后至下一新轮次生效。
		const existing = this.ledgers.get(piSessionKey);
		if (existing && this.isContextMatchingPiSession(this.activeContext, piSessionKey)) {
			existing.uiContext = this.activeContext;
		}
		if (
			existing &&
			existing.conn.isAlive &&
			existing.toolMode === this.currentConfig.toolMode
		) {
			// 2a. 模式 B / Hybrid：结算挂起中的 Parked MCP 工具调用
			if (existing.parkedCalls.size > 0 || existing.detachedCallIds.size > 0) {
				await this.continueFromParkedOrDetachedToolResults(
					existing,
					writer,
					model,
					context.messages,
					visibleMessages,
					hostMcpTools,
					toolsDigest,
					options,
				);
				return;
			}

			// 2b. 模式 A / Hybrid：镜像工具执行完毕，若用户在工具运行期间按下 Enter 发送了转向消息（steer），
			// 立即在当前工具边界无损收口后台循环并以真实用户身份切入同一会话；否则无缝续接后台同一活跃 ACP Turn 队列。
			if (existing.activePump) {
				const { trailingUsers } = this.collectRecentToolResultsAndSteeringUsers(visibleMessages);
				if (trailingUsers.length > 0) {
					this.abortLedgerTurnNonBlocking(existing);
					const idleOk = await this.waitForInFlightPrompt(existing, 2_500, options?.signal);
					if (!idleOk) {
						if (options?.signal?.aborted) {
							writer.fail("aborted", "Request aborted by user");
							return;
						}
						await this.discardWedgedLedger(existing);
						// 驱逐后直接跳至第 3 步重建，绝不穿透落入 2c 对已销毁 ledger 执行操作
					} else {
						existing.lastConsumedStepIdx = Math.max(
							existing.lastConsumedStepIdx,
							await readCurrentMaxSqliteStepIdx(this.currentConfig, existing.agySessionId),
						);
						existing.lastReportedUpstreamGenIdx = Math.max(
							existing.lastReportedUpstreamGenIdx,
							await readCurrentMaxSqliteGenIdx(this.currentConfig, existing.agySessionId),
						);
						this.httpMcpBridge.clearSessionCancelled(existing.agySessionId);
						await this.executePromptOnLedger(
							existing,
							convertUserMessagesToPromptBlocks(trailingUsers),
							visibleMessages,
							writer,
							model,
							options,
						);
						return;
					}
				} else {
					const currentProjection = inspectTrafficOptProjectionState(visibleMessages);
					existing.activePump.lastStepProjectionSynced =
						currentProjection.projectionDigest === existing.syncedProjectionDigest;
					existing.activePump.lastStepUsedSlicePool = false;
					writer.setResponseMetadata({
						responseId: existing.agySessionId,
						providerThinkingLevel: existing.appliedThoughtLevel,
					});
					writer.ensureStarted();
					await this.captureStepContextBeforeStep(existing, visibleMessages);
					await this.consumePumpForSingleStep(
						existing,
						existing.activePump,
						visibleMessages,
						writer,
						model,
						options,
					);
					return;
				}
			}
		}

		// 进入新用户轮次（2c）或重建路径（3）时才计算最新规则与技能挂载指纹
		const mountInfo = this.computeCustomizationMount(context.messages, cwd);

		// 2c. 连续正常追问：先确认上一轮在途请求已完全收敛；若底层卡死则自动驱逐重建，否则直接复用会话与缓存
		const currentAuthFingerprint = computeAgyAuthStateFingerprint(this.currentConfig);
		const currentProcessProfileDigest = computeLaunchProfileDigest(this.currentConfig);
		let skipAnchorRestoreForProjectionSync = false;
		const idleCandidate = this.ledgers.get(piSessionKey);
		if (
			idleCandidate &&
			idleCandidate.conn.isAlive &&
			idleCandidate.toolMode === this.currentConfig.toolMode &&
			idleCandidate.mountDigest === mountInfo.mountDigest &&
			idleCandidate.processProfileDigest === currentProcessProfileDigest
		) {
			const idleOk = await this.waitForInFlightPrompt(idleCandidate, 2_500, options?.signal);
			if (!idleOk) {
				if (options?.signal?.aborted) {
					writer.fail("aborted", "Request aborted by user");
					return;
				}
				await this.discardWedgedLedger(idleCandidate);
			} else {
				const continuation = this.tryExtractIncrementalUserPrompts(
					idleCandidate,
					visibleMessages,
				);
				if (continuation) {
					if (
						shouldRebuildLedgerForProjectionSync(
							idleCandidate,
							visibleMessages,
							continuation.matchedPrefixCount,
						)
					) {
						// pi-traffic-optimization 触发批量 GC（或用户关闭优化恢复原文）：在空闲轮次边界重建瘦身/还原后的新 AGY 会话
						skipAnchorRestoreForProjectionSync = true;
					} else {
						const needsAuthReload =
							Boolean(idleCandidate.authReloadPending) ||
							idleCandidate.conn.isAuthStale ||
							idleCandidate.authFingerprint !== currentAuthFingerprint ||
							idleCandidate.conn.authFingerprint !== currentAuthFingerprint;
						let authReady = true;
						if (needsAuthReload) {
							authReady = await this.reloadLedgerForAuthChange(
								idleCandidate,
								hostMcpTools,
								toolsDigest,
								mountInfo.mountedPluginPaths,
								options?.signal,
							);
							if (options?.signal?.aborted) {
								writer.fail("aborted", "Request aborted by user");
								return;
							}
						}

						if (authReady) {
							if (continuation.resumedFromFailedPrefix && !needsAuthReload) {
								// 上一轮在工具循环中途被用户 Esc 中断或报错：推进已落盘水位，确保后续增量统计纯净且不复用残留取消标志
								idleCandidate.lastConsumedStepIdx = Math.max(
									idleCandidate.lastConsumedStepIdx,
									await readCurrentMaxSqliteStepIdx(
										this.currentConfig,
										idleCandidate.agySessionId,
									),
								);
								idleCandidate.lastReportedUpstreamGenIdx = Math.max(
									idleCandidate.lastReportedUpstreamGenIdx,
									await readCurrentMaxSqliteGenIdx(
										this.currentConfig,
										idleCandidate.agySessionId,
									),
								);
								this.httpMcpBridge.clearSessionCancelled(idleCandidate.agySessionId);
							}

							const retryFallbackPrefix =
								continuation.resumedFromFailedPrefix &&
								idleCandidate.failedTurnSyncedPrefix?.lastAssistantToolCallIds?.length
									? idleCandidate.failedTurnSyncedPrefix
									: undefined;
							const continuationPrompts = continuation.blocks;
							if (exceedsSafeSingleStepBudget(continuationPrompts)) {
								// 热会话中单次追问本身超过单步 64k 安全线：只读分叉并预注入前序分片后无缝续接，失败则落入路径 3 全量预注入重建
								const toolsReady =
									idleCandidate.toolsDigest === toolsDigest ||
									(await this.syncLedgerToolsBetweenTurns(
										idleCandidate,
										hostMcpTools,
										toolsDigest,
										options?.signal,
									));
								if (toolsReady) {
									const preloadedBlocks = await this.tryPreloadOversizedContinuationOnLedger(
										idleCandidate,
										continuationPrompts,
										options?.signal,
									);
									if (preloadedBlocks) {
										await this.executePromptOnLedger(
											idleCandidate,
											preloadedBlocks,
											visibleMessages,
											writer,
											model,
											options,
											retryFallbackPrefix ? { failedFallbackPrefix: retryFallbackPrefix } : undefined,
										);
										return;
									}
								}
							} else if (idleCandidate.toolsDigest === toolsDigest) {
								await this.executePromptOnLedger(
									idleCandidate,
									continuationPrompts,
									visibleMessages,
									writer,
									model,
									options,
									retryFallbackPrefix ? { failedFallbackPrefix: retryFallbackPrefix } : undefined,
								);
								return;
							} else {
								// 跨轮次仅动态工具集合变化：优先通过活跃 SSE 或原地 session/resume 重拉 tools/list，零历史丢失
								const syncedTools = await this.syncLedgerToolsBetweenTurns(
									idleCandidate,
									hostMcpTools,
									toolsDigest,
									options?.signal,
								);
								if (syncedTools) {
									await this.executePromptOnLedger(
										idleCandidate,
										continuationPrompts,
										visibleMessages,
										writer,
										model,
										options,
										retryFallbackPrefix ? { failedFallbackPrefix: retryFallbackPrefix } : undefined,
									);
									return;
								}
							}
						}
					}
				}
			}
		}

		// 3. 会话不存在、工具集/模式变更、归档投影瘦身或历史分支偏离：安全拆解旧会话并按三级状态机重建/恢复
		const stillExisting = this.ledgers.get(piSessionKey);
		const previousBackendCheckpoint = stillExisting?.backendCheckpoint;
		if (stillExisting) {
			const settled = await this.waitForInFlightPrompt(stillExisting, 1_500, options?.signal);
			if (!settled) {
				await this.discardWedgedLedger(stillExisting);
			} else {
				await this.teardownLedger(stillExisting);
			}
		}

		const { ledger, initialPromptBlocks } = await this.bootstrapOrRestoreLedger({
			piSessionKey,
			cwd,
			isProjectTrusted,
			visibleMessages,
			hostMcpTools,
			toolsDigest,
			mountedPluginPaths: mountInfo.mountedPluginPaths,
			mountDigest: mountInfo.mountDigest,
			additionalDirectories: mountInfo.additionalDirectories,
			workspaceContextBlock: mountInfo.workspaceContextBlock,
			modelContextWindow: model.contextWindow,
			skipAnchorRestore: skipAnchorRestoreForProjectionSync,
			previousBackendCheckpoint,
			signal: options?.signal,
		});

		await this.executePromptOnLedger(
			ledger,
			initialPromptBlocks,
			visibleMessages,
			writer,
			model,
			options,
		);
	}

	private extractTrailingUsersFromDelta(
		delta: readonly (UserMessage | AssistantMessage | ToolResultMessage)[],
	): AcpPromptBlock[] | undefined {
		if (delta.length === 0) {
			return undefined;
		}
		if (delta.every((m): m is UserMessage => m.role === "user")) {
			const blocks = convertUserMessagesToPromptBlocks(delta);
			return blocks.length > 0 ? blocks : undefined;
		}

		// 若增量片段中仅包含因按 Esc 中断或报错失败的未完结轮次（无任何已执行工具结果），
		// 跳过失败片段仅提取末尾新增用户消息，在同一热缓存会话上无损续接，避免误拆长会话退化为截断重放。
		if (delta.some((m) => m.role === "toolResult")) {
			return undefined;
		}
		let lastFailedAssistantIdx = -1;
		for (let i = 0; i < delta.length; i++) {
			const m = delta[i];
			if (m.role === "assistant") {
				if (m.stopReason !== "aborted" && m.stopReason !== "error") {
					return undefined;
				}
				lastFailedAssistantIdx = i;
			}
		}
		if (lastFailedAssistantIdx === -1 || lastFailedAssistantIdx >= delta.length - 1) {
			return undefined;
		}
		const trailingUsers = delta.slice(lastFailedAssistantIdx + 1);
		if (!trailingUsers.every((m): m is UserMessage => m.role === "user")) {
			return undefined;
		}
		const blocks = convertUserMessagesToPromptBlocks(trailingUsers);
		return blocks.length > 0 ? blocks : undefined;
	}

	/**
	 * 从中断/出错前缀之后的增量片段中提取续接 Prompt：
	 * - 无工具结果时直接走标准 `extractTrailingUsersFromDelta`；
	 * - 若用户在工具执行期间按 Esc 中断（前缀末尾为 `assistant(toolUse)`，增量以对应的中止/已完成 `toolResult` 开头，
	 *   随后跟可选的 `aborted`/`error` assistant 与末尾新用户消息）：
	 *   仅允许属于该次中断调用的 `toolResult`，自动忽略已由 AGY 自身处理的原生 `agy_*` 镜像结果或 `isError: true` 中止结果，
	 *   若存在未送达后端的宿主成功工具结果则随新用户消息一并补发，杜绝丢结果与误拆热会话。
	 */
	private extractContinuationFromFailedPrefixDelta(
		delta: readonly (UserMessage | AssistantMessage | ToolResultMessage)[],
		lastAssistantToolCallIds?: readonly string[],
	): AcpPromptBlock[] | undefined {
		if (!delta.some((m) => m.role === "toolResult")) {
			return this.extractTrailingUsersFromDelta(delta);
		}
		if (!lastAssistantToolCallIds || lastAssistantToolCallIds.length === 0) {
			return undefined;
		}
		const allowedIds = new Set(lastAssistantToolCallIds);
		const seenToolCallIds = new Set<string>();
		let phase: "toolResults" | "failedAssistants" | "trailingUsers" = "toolResults";
		let matchedCompletedToolResultCount = 0;
		let hasCancelledToolResult = false;
		const unsentHostToolResults: ToolResultMessage[] = [];
		const trailingUsers: UserMessage[] = [];

		for (const msg of delta) {
			if (msg.role === "toolResult") {
				if (
					phase !== "toolResults" ||
					!allowedIds.has(msg.toolCallId) ||
					seenToolCallIds.has(msg.toolCallId)
				) {
					return undefined;
				}
				seenToolCallIds.add(msg.toolCallId);
				if (isCancelledOrAbortedToolResult(msg)) {
					hasCancelledToolResult = true;
				} else {
					matchedCompletedToolResultCount++;
					if (!msg.toolName.startsWith("agy_")) {
						// 同时保留宿主工具的成功结果与真实执行错误（isError: true），绝不丢失失败原因
						unsentHostToolResults.push(msg);
					}
				}
				continue;
			}
			if (msg.role === "assistant") {
				if (phase === "trailingUsers") {
					return undefined;
				}
				if (msg.stopReason !== "aborted" && msg.stopReason !== "error") {
					return undefined;
				}
				phase = "failedAssistants";
				continue;
			}
			if (msg.role === "user") {
				phase = "trailingUsers";
				trailingUsers.push(msg);
			}
		}

		if (trailingUsers.length === 0) {
			// 无新用户追问时，必须确保该批并发工具调用 ID 集合完整且无用户取消结果，才允许原地续跑；
			// 宿主工具的真实失败结果会随状态标记一并补发给模型，避免静默丢失失败原因或漏发并发调用。
			if (
				hasCancelledToolResult ||
				seenToolCallIds.size !== allowedIds.size ||
				matchedCompletedToolResultCount !== allowedIds.size
			) {
				return undefined;
			}
			if (unsentHostToolResults.length > 0) {
				return buildReplayContinuationToolResultBlocks(unsentHostToolResults);
			}
			return [
				{
					type: "text",
					text: "The previous tool execution(s) completed. Please continue the task using your native structured tool-calling interface when needed.",
				},
			];
		}
		if (unsentHostToolResults.length > 0) {
			return buildReplayContinuationToolResultBlocks(unsentHostToolResults, trailingUsers);
		}
		const blocks = convertUserMessagesToPromptBlocks(trailingUsers);
		return blocks.length > 0 ? blocks : undefined;
	}

	private tryExtractIncrementalUserPrompts(
		ledger: ManagedSessionLedger,
		visibleMessages: readonly (UserMessage | AssistantMessage | ToolResultMessage)[],
	): IncrementalContinuationMatch | undefined {
		if (ledger.initialReplayPending) {
			return undefined;
		}
		if (ledger.syncedMessageCount > 0 && visibleMessages.length > ledger.syncedMessageCount) {
			const prefix = visibleMessages.slice(0, ledger.syncedMessageCount);
			if (computeTranscriptDigest(prefix) === ledger.syncedTranscriptDigest) {
				const delta = visibleMessages.slice(ledger.syncedMessageCount);
				const extracted = this.extractTrailingUsersFromDelta(delta);
				if (extracted) {
					return {
						blocks: extracted,
						matchedPrefixCount: ledger.syncedMessageCount,
						resumedFromFailedPrefix: false,
					};
				}
			}
		}

		// 若上一轮在执行若干工具步后因按 Esc 中断、429 配额耗尽或服务端报错结束，AGY 会话已保留中断前全部工具进度；
		// 校验中断前前缀一致后提取末尾新增用户消息，直接在原热会话（或切账号重载后的同会话）无损续接，避免重建触发历史重放膨胀。
		const failedPrefix = ledger.failedTurnSyncedPrefix;
		if (failedPrefix && visibleMessages.length > failedPrefix.messageCount) {
			const prefix = visibleMessages.slice(0, failedPrefix.messageCount);
			if (computeTranscriptDigest(prefix) === failedPrefix.transcriptDigest) {
				const delta = visibleMessages.slice(failedPrefix.messageCount);
				const extracted = this.extractContinuationFromFailedPrefixDelta(
					delta,
					failedPrefix.lastAssistantToolCallIds,
				);
				if (extracted) {
					return {
						blocks: extracted,
						matchedPrefixCount: failedPrefix.messageCount,
						resumedFromFailedPrefix: true,
					};
				}
			}
		}

		return undefined;
	}

	/**
	 * 账号切换、配额耗尽（429）或显式认证刷新后的热生效重载流程：
	 * 1. 关闭旧会话并彻底销毁旧 ACP 进程（释放内存中的旧账号令牌及 Windows/Linux SQLite 文件锁）；
	 * 2. 拉起读取最新本机账号凭据的全新 ACP 进程，并原地通过 `session/resume` 无损恢复原 `agySessionId`；
	 * 3. 若当前环境无本地 SQLite 或服务端拒绝恢复，返回 `false` 由调用方基于新进程平滑回退至路径 3 重建。
	 */
	private async reloadLedgerForAuthChange(
		ledger: ManagedSessionLedger,
		hostMcpTools: Tool[],
		toolsDigest: string,
		mountedPluginPaths: readonly string[],
		signal?: AbortSignal,
	): Promise<boolean> {
		const previousConn = ledger.conn;
		const targetSessionId = ledger.agySessionId;

		await previousConn.closeSessionSafe(targetSessionId);
		await this.processManager.invalidateForAuthRefresh(previousConn);

		if (signal?.aborted) {
			return false;
		}

		const freshConn = await this.processManager.acquire(
			this.currentConfig,
			{ mountedPluginPaths: [...mountedPluginPaths] },
			signal,
		);
		const useHttpMcp = Boolean(
			this.currentConfig.processPerSession && freshConn.capabilities?.mcpCapabilities?.http,
		);

		const adoptFreshWithoutResume = () => {
			ledger.conn = freshConn;
			ledger.useHttpMcp = useHttpMcp;
			ledger.authFingerprint = freshConn.authFingerprint;
			ledger.authReloadPending = false;
		};

		if (
			!freshConn.capabilities?.sessionCapabilities?.resume ||
			(await readCurrentMaxSqliteStepIdx(this.currentConfig, targetSessionId)) < 0
		) {
			adoptFreshWithoutResume();
			return false;
		}

		if (ledger.mcpToken) {
			this.httpMcpBridge.updateBindingTools(ledger.mcpToken, hostMcpTools);
		} else if (hostMcpTools.length > 0) {
			adoptFreshWithoutResume();
			return false;
		}

		const mcpServers = await this.buildSessionMcpServersSpec({
			mcpToken: ledger.mcpToken,
			useHttpMcp,
			cwd: ledger.cwd,
			isProjectTrusted: ledger.isProjectTrusted,
		});
		const addDirs =
			ledger.additionalDirectories.length > 0 ? ledger.additionalDirectories : undefined;

		try {
			const resumed = await freshConn.request<AcpSessionResumeResult>(
				"session/resume",
				{
					sessionId: targetSessionId,
					cwd: ledger.cwd,
					mcpServers,
					additionalDirectories: addDirs,
				},
				{ timeoutMs: 25_000, signal },
			);
			freshConn.trackSession(resumed.sessionId);
			ledger.conn = freshConn;
			ledger.useHttpMcp = useHttpMcp;
			if (resumed.sessionId !== targetSessionId) {
				this.ledgersByAgyId.delete(targetSessionId);
				this.retireToolSession(ledger);
				ledger.agySessionId = resumed.sessionId;
				this.ledgersByAgyId.set(resumed.sessionId, ledger);
				if (ledger.backendCheckpoint) {
					if (hasLocalConversationDb(this.currentConfig, resumed.sessionId)) {
						ledger.backendCheckpoint = {
							...ledger.backendCheckpoint,
							agySessionId: resumed.sessionId,
						};
					} else {
						ledger.backendCheckpoint = undefined;
					}
				}
				if (
					this.activeContext &&
					ledger.uiContext === this.activeContext &&
					this.isContextMatchingPiSession(this.activeContext, ledger.piSessionKey)
				) {
					this.mirrorBroker.setFallbackUiContext(this.activeContext, resumed.sessionId);
				}
				if (ledger.mcpToken) {
					this.httpMcpBridge.updateBindingSessionId(ledger.mcpToken, resumed.sessionId);
				}
			}
			this.applyLedgerModeMetadata(ledger, resumed.configOptions, resumed.modes);
			if (resumed.models?.availableModels) {
				ledger.availableModels = resumed.models.availableModels;
			}
			const tier = resumed._meta?.antigravity?.tier;
			// 切至无 tier 新账号时必须清空旧账号 tier，防止状态栏残留（P2-5）
			ledger.tier = tier;
			this.setLatestTier(tier, true);
			ledger.appliedModelValue = undefined;
			ledger.appliedThoughtLevel = undefined;
			ledger.appliedExecMode = undefined;
			ledger.hostMcpTools = hostMcpTools;
			ledger.toolsDigest = toolsDigest;
			ledger.authFingerprint = freshConn.authFingerprint;
			ledger.authReloadPending = false;
			ledger.inTurnSyncedPrefix = undefined;
			ledger.failedTurnSyncedPrefix = undefined;
			ledger.cachedPrefixTokens = 0;
			ledger.pendingGenSlicePool = undefined;
			ledger.lastConsumedStepIdx = Math.max(
				ledger.lastConsumedStepIdx,
				await readCurrentMaxSqliteStepIdx(this.currentConfig, ledger.agySessionId),
			);
			ledger.lastObservedCheckpointStepIdx = Math.max(
				ledger.lastObservedCheckpointStepIdx,
				await readCurrentMaxSqliteCheckpointStepIdx(this.currentConfig, ledger.agySessionId),
			);
			ledger.lastReportedUpstreamGenIdx = Math.max(
				ledger.lastReportedUpstreamGenIdx,
				await readCurrentMaxSqliteGenIdx(this.currentConfig, ledger.agySessionId),
			);
			updateAntigravityStatusBar(
				this.activeContext,
				this.currentConfig,
				this.getTelemetrySnapshot(ledger.piSessionKey),
			);
			return true;
		} catch (error) {
			if (signal?.aborted) {
				throw error;
			}
			if (isQuotaOrAuthError(error)) {
				this.processManager.markConnectionAuthStale(freshConn);
			}
			adoptFreshWithoutResume();
			return false;
		}
	}

	/** 构造当前会话所需的 ACP `mcpServers` 列表（供初次建连与原地 `session/resume` 工具热重载复用） */
	private async buildSessionMcpServersSpec(params: {
		mcpToken?: string;
		useHttpMcp: boolean;
		cwd: string;
		isProjectTrusted: boolean;
	}): Promise<AcpMcpServerSpec[]> {
		const mcpServers: AcpMcpServerSpec[] = [];
		if (params.mcpToken) {
			mcpServers.push(
				await this.httpMcpBridge.buildAcpMcpServerSpec(params.mcpToken, params.useHttpMcp),
			);
		}
		const effectiveFlags = resolveEffectiveFlags(this.currentConfig);
		if (
			effectiveFlags.toolMode !== "pi-tools" &&
			effectiveFlags.bridgePiMcp &&
			this.currentConfig.piMcpBridgeStrategy === "direct-config"
		) {
			mcpServers.push(
				...loadDirectPiMcpServerSpecs({
					cwd: params.cwd,
					isProjectTrusted: params.isProjectTrusted,
					processPerSession: params.useHttpMcp,
				}),
			);
		}
		return mcpServers;
	}

	/**
	 * 通过「官方 `session/new` 建空模板 -> `session/close` -> `VACUUM INTO` 克隆新 UUID 并写入预注入步 -> `session/resume`」
	 * 创建带有完整 `trajectory_metadata_blob`（包含 `pi-bridge` 等 Agent 规格、挂载插件与工作区配置）的多步预注入会话。
	 * 任意环节失败时立即清理模板与临时副本并返回 `undefined`，由调用方安全降级至单步重放，绝不生成无 Agent 规格的裸库。
	 */
	private async createPreloadedSessionFromTemplate(params: {
		conn: AcpClientConnection;
		cwd: string;
		mcpServers: AcpMcpServerSpec[];
		additionalDirectories?: string[];
		preloadedTurns: readonly PreloadedSqliteTurn[];
		signal?: AbortSignal;
	}): Promise<AcpSessionResumeResult | undefined> {
		if (
			params.preloadedTurns.length === 0 ||
			!this.currentConfig.enableSqliteFork ||
			!params.conn.capabilities?.sessionCapabilities?.resume
		) {
			return undefined;
		}

		let templateSessionId: string | undefined;
		let clonedSessionId: string | undefined;
		try {
			const templateRes = await params.conn.request<AcpSessionNewResult>(
				"session/new",
				{
					cwd: params.cwd,
					mcpServers: [],
					additionalDirectories: params.additionalDirectories,
				},
				{ timeoutMs: 20_000, signal: params.signal },
			);
			const createdTemplateId = templateRes.sessionId;
			if (!createdTemplateId) {
				return undefined;
			}
			templateSessionId = createdTemplateId;
			await params.conn.closeSessionSafe(createdTemplateId);

			clonedSessionId = await cloneTemplateSqliteConversationWithPreload(
				this.currentConfig,
				createdTemplateId,
				params.preloadedTurns,
				{ signal: params.signal },
			);
			if (!clonedSessionId) {
				return undefined;
			}

			return await params.conn.request<AcpSessionResumeResult>(
				"session/resume",
				{
					sessionId: clonedSessionId,
					cwd: params.cwd,
					mcpServers: params.mcpServers,
					additionalDirectories: params.additionalDirectories,
				},
				{ timeoutMs: 25_000, signal: params.signal },
			);
		} catch (error) {
			if (clonedSessionId) {
				removeEmptyProbeSessionFiles(this.currentConfig, clonedSessionId);
			}
			if (params.signal?.aborted) {
				throw error;
			}
			return undefined;
		} finally {
			if (templateSessionId) {
				removeEmptyProbeSessionFiles(this.currentConfig, templateSessionId);
			}
		}
	}

	/**
	 * 热会话中遇到单条追问超过单步 64k 安全预算时，严格遵循只读原库原则：
	 * 通过 `VACUUM INTO` 克隆当前会话快照至新 UUID `.db`，追加前 N-1 个安全文本分片后切换 `session/resume`，
	 * 返回仅包含最后 1 片（及原图）的安全 `finalPromptBlocks`。若不可行则返回 `undefined` 交由上层重建兜底。
	 */
	private async tryPreloadOversizedContinuationOnLedger(
		ledger: ManagedSessionLedger,
		continuationPrompts: readonly AcpPromptBlock[],
		signal?: AbortSignal,
	): Promise<AcpPromptBlock[] | undefined> {
		if (
			!this.currentConfig.enableSqliteFork ||
			!ledger.conn.isAlive ||
			!ledger.conn.capabilities?.sessionCapabilities?.resume ||
			!hasLocalConversationDb(this.currentConfig, ledger.agySessionId)
		) {
			return undefined;
		}
		const plan = buildPromptBlocksPreloadPlan(continuationPrompts, {
			segmentLabel: "user-message-part",
		});
		if (plan.preloadedTurns.length === 0) {
			return plan.finalPromptBlocks;
		}

		const ckpt = await captureSqliteCheckpoint(this.currentConfig, ledger.agySessionId);
		if (!ckpt) {
			return undefined;
		}
		const forkedId = await forkSqliteConversationAtCheckpoint(
			this.currentConfig,
			ledger.agySessionId,
			ckpt,
		);
		if (!forkedId) {
			return undefined;
		}

		const appended = await appendPreloadedTurnsToSqliteConversation(
			this.currentConfig,
			forkedId,
			plan.preloadedTurns,
		);
		if (!appended) {
			removeEmptyProbeSessionFiles(this.currentConfig, forkedId);
			return undefined;
		}

		const mcpServers = await this.buildSessionMcpServersSpec({
			mcpToken: ledger.mcpToken,
			useHttpMcp: ledger.useHttpMcp,
			cwd: ledger.cwd,
			isProjectTrusted: ledger.isProjectTrusted,
		});
		const addDirs =
			ledger.additionalDirectories.length > 0 ? ledger.additionalDirectories : undefined;
		const previousSessionId = ledger.agySessionId;

		try {
			await ledger.conn.closeSessionSafe(previousSessionId);
			const resumed = await ledger.conn.request<AcpSessionResumeResult>(
				"session/resume",
				{
					sessionId: forkedId,
					cwd: ledger.cwd,
					mcpServers,
					additionalDirectories: addDirs,
				},
				{ timeoutMs: 25_000, signal },
			);
			ledger.conn.trackSession(resumed.sessionId);
			this.ledgersByAgyId.delete(previousSessionId);
			this.retireToolSession(ledger);
			ledger.agySessionId = resumed.sessionId;
			this.ledgersByAgyId.set(resumed.sessionId, ledger);
			if (this.activeContext && ledger.uiContext === this.activeContext) {
				this.mirrorBroker.setFallbackUiContext(this.activeContext, resumed.sessionId);
			}
			if (ledger.mcpToken) {
				this.httpMcpBridge.updateBindingSessionId(ledger.mcpToken, resumed.sessionId);
			}
			this.applyLedgerModeMetadata(ledger, resumed.configOptions, resumed.modes);
			if (resumed.models?.availableModels) {
				ledger.availableModels = resumed.models.availableModels;
			}
			ledger.appliedModelValue = undefined;
			ledger.appliedThoughtLevel = undefined;
			ledger.appliedExecMode = undefined;
			ledger.lastConsumedStepIdx = await readCurrentMaxSqliteStepIdx(
				this.currentConfig,
				resumed.sessionId,
			);
			ledger.lastObservedCheckpointStepIdx = await readCurrentMaxSqliteCheckpointStepIdx(
				this.currentConfig,
				resumed.sessionId,
			);
			if (ledger.backendCheckpoint) {
				ledger.backendCheckpoint = {
					...ledger.backendCheckpoint,
					agySessionId: resumed.sessionId,
				};
			}
			ledger.lastReportedUpstreamGenIdx = await readCurrentMaxSqliteGenIdx(
				this.currentConfig,
				resumed.sessionId,
			);
			ledger.pendingPreloadedTurns = plan.preloadedTurns;
			return plan.finalPromptBlocks;
		} catch {
			removeEmptyProbeSessionFiles(this.currentConfig, forkedId);
			return undefined;
		}
	}

	/**
	 * 确保工具边界切入或迟到补发的提示词块严守 `agy` 单步 64k 安全预算：
	 * 预算内零开销原样直发；超预算时优先通过只读 SQLite 分叉预注入前序分片，不可用时平滑回退单步安全分片。
	 */
	private async resolveSafeContinuationBlocksOnLedger(
		ledger: ManagedSessionLedger,
		blocks: readonly AcpPromptBlock[],
		signal?: AbortSignal,
	): Promise<AcpPromptBlock[]> {
		if (!exceedsSafeSingleStepBudget(blocks)) {
			return [...blocks];
		}
		const preloaded = await this.tryPreloadOversizedContinuationOnLedger(ledger, blocks, signal);
		if (preloaded) {
			return preloaded;
		}
		return buildPromptBlocksPreloadPlan(blocks).singleStepFallbackBlocks;
	}

	private async reloadLedgerSessionForTools(
		ledger: ManagedSessionLedger,
		hostMcpTools: Tool[],
		toolsDigest: string,
		signal?: AbortSignal,
	): Promise<boolean> {
		if (
			!ledger.conn.isAlive ||
			!ledger.conn.capabilities?.sessionCapabilities?.resume ||
			(await readCurrentMaxSqliteStepIdx(this.currentConfig, ledger.agySessionId)) < 0
		) {
			return false;
		}

		if (ledger.mcpToken) {
			this.httpMcpBridge.updateBindingTools(ledger.mcpToken, hostMcpTools);
		} else if (hostMcpTools.length > 0) {
			// 原会话无 MCP 通道（例如 agy-tools 原本零 MCP 工具，后新增 MCP 工具）时由上层重建
			return false;
		}

		const mcpServers = await this.buildSessionMcpServersSpec({
			mcpToken: ledger.mcpToken,
			useHttpMcp: ledger.useHttpMcp,
			cwd: ledger.cwd,
			isProjectTrusted: ledger.isProjectTrusted,
		});
		const addDirs =
			ledger.additionalDirectories.length > 0 ? ledger.additionalDirectories : undefined;

		try {
			await ledger.conn.closeSessionSafe(ledger.agySessionId);
			const resumed = await ledger.conn.request<AcpSessionResumeResult>(
				"session/resume",
				{
					sessionId: ledger.agySessionId,
					cwd: ledger.cwd,
					mcpServers,
					additionalDirectories: addDirs,
				},
				{ timeoutMs: 20_000, signal },
			);
			ledger.conn.trackSession(resumed.sessionId);
			this.applyLedgerModeMetadata(ledger, resumed.configOptions, resumed.modes);
			if (resumed.models?.availableModels) {
				ledger.availableModels = resumed.models.availableModels;
			}
			ledger.appliedModelValue = undefined;
			ledger.appliedThoughtLevel = undefined;
			ledger.appliedExecMode = undefined;
			ledger.hostMcpTools = hostMcpTools;
			ledger.toolsDigest = toolsDigest;
			ledger.lastConsumedStepIdx = Math.max(
				ledger.lastConsumedStepIdx,
				await readCurrentMaxSqliteStepIdx(this.currentConfig, ledger.agySessionId),
			);
			ledger.lastObservedCheckpointStepIdx = Math.max(
				ledger.lastObservedCheckpointStepIdx,
				await readCurrentMaxSqliteCheckpointStepIdx(this.currentConfig, ledger.agySessionId),
			);
			return true;
		} catch {
			return false;
		}
	}

	private async syncLedgerToolsBetweenTurns(
		ledger: ManagedSessionLedger,
		hostMcpTools: Tool[],
		toolsDigest: string,
		signal?: AbortSignal,
	): Promise<boolean> {
		if (ledger.mcpToken) {
			const deliveredViaSse = this.httpMcpBridge.updateBindingTools(
				ledger.mcpToken,
				hostMcpTools,
			);
			if (deliveredViaSse) {
				ledger.hostMcpTools = hostMcpTools;
				ledger.toolsDigest = toolsDigest;
				return true;
			}
		}
		return this.reloadLedgerSessionForTools(ledger, hostMcpTools, toolsDigest, signal);
	}

	private collectRecentToolResultsAndSteeringUsers(
		visibleMessages: readonly (UserMessage | AssistantMessage | ToolResultMessage)[],
	): { recentToolResults: Map<string, ToolResultMessage>; trailingUsers: UserMessage[] } {
		const recentToolResults = new Map<string, ToolResultMessage>();
		const trailingUsers: UserMessage[] = [];
		for (let i = visibleMessages.length - 1; i >= 0; i--) {
			const msg = visibleMessages[i];
			if (msg.role === "toolResult") {
				recentToolResults.set(msg.toolCallId, msg);
			} else if (msg.role === "user" && recentToolResults.size === 0) {
				trailingUsers.unshift(msg);
			} else if (msg.role === "assistant") {
				break;
			}
		}
		return { recentToolResults, trailingUsers };
	}

	private async continueFromParkedOrDetachedToolResults(
		ledger: ManagedSessionLedger,
		writer: StepStreamWriter,
		model: Model<Api>,
		fullContextMessages: readonly Message[],
		visibleMessages: readonly (UserMessage | AssistantMessage | ToolResultMessage)[],
		hostMcpTools: Tool[],
		toolsDigest: string,
		options?: SimpleStreamOptions,
	): Promise<void> {
		// 更新动态工具表（例如上一轮刚执行了 tool_search 激活了新工具）；
		// 仅在存在活跃 SSE 客户端即时送达变更时更新 ledger.toolsDigest；否则在无 SSE 通道下通过原地 session/resume 重拉 tools/list。
		let needsMidTurnToolsReload = false;
		if (ledger.mcpToken && ledger.toolsDigest !== toolsDigest) {
			const deliveredViaSse = this.httpMcpBridge.updateBindingTools(ledger.mcpToken, hostMcpTools);
			if (deliveredViaSse) {
				ledger.hostMcpTools = hostMcpTools;
				ledger.toolsDigest = toolsDigest;
			} else {
				needsMidTurnToolsReload = true;
			}
		}

		// 从末尾收集本轮产生的 ToolResultMessage 与可能夹带的 Steering UserMessage
		const { recentToolResults, trailingUsers } =
			this.collectRecentToolResultsAndSteeringUsers(visibleMessages);

		// 分支 A：若存在因超过 165 秒守护阈值已剥离的调用，等待在途取消收敛后通过新 session/prompt 补发迟到结果（同时保留前序暂存的延迟大输出，P2-3）
		if (ledger.detachedCallIds.size > 0) {
			const preDetachedFallbackPrefix = ledger.inTurnSyncedPrefix ?? ledger.failedTurnSyncedPrefix;
			const deferredOutBlocks = buildDeferredMcpOutputPromptBlocks(
				ledger.activePump?.deferredMcpOutputs.splice(0) ?? [],
				false,
			);
			const detachedResults: ToolResultMessage[] = [];
			for (const msg of visibleMessages) {
				if (msg.role === "toolResult" && ledger.detachedCallIds.has(msg.toolCallId)) {
					detachedResults.push(msg);
				}
			}
			for (const callId of ledger.detachedCallIds) {
				const parked = ledger.parkedCalls.get(callId);
				parked?.settle({
					isError: true,
					content: [{ type: "text", text: "Detached" }],
				});
				ledger.parkedCalls.delete(callId);
			}
			ledger.detachedCallIds.clear();
			ledger.activePump = undefined;

			const idleOk = await this.waitForInFlightPrompt(ledger, 2_500, options?.signal);
			if (!idleOk) {
				if (options?.signal?.aborted) {
					writer.fail("aborted", "Request aborted by user");
					return;
				}
				await this.discardWedgedLedger(ledger);
				const cwd = this.activeContext?.cwd ?? process.cwd();
				const isProjectTrusted = this.activeContext?.isProjectTrusted?.() ?? false;
				const mountInfo = this.computeCustomizationMount(fullContextMessages, cwd);
				const restored = await this.bootstrapOrRestoreLedger({
					piSessionKey: ledger.piSessionKey,
					cwd,
					isProjectTrusted,
					visibleMessages,
					hostMcpTools,
					toolsDigest,
					mountedPluginPaths: mountInfo.mountedPluginPaths,
					mountDigest: mountInfo.mountDigest,
					additionalDirectories: mountInfo.additionalDirectories,
					workspaceContextBlock: mountInfo.workspaceContextBlock,
					modelContextWindow: model.contextWindow,
					previousBackendCheckpoint: ledger.backendCheckpoint,
					signal: options?.signal,
				});
				await this.executePromptOnLedger(
					restored.ledger,
					restored.initialPromptBlocks,
					visibleMessages,
					writer,
					model,
					options,
				);
				return;
			}

			this.httpMcpBridge.clearSessionCancelled(ledger.agySessionId);

			if (detachedResults.length > 0 || deferredOutBlocks.length > 0) {
				const rawLateBlocks =
					detachedResults.length > 0
						? [...deferredOutBlocks, ...buildDetachedToolResultBlocks(detachedResults, trailingUsers)]
						: [...deferredOutBlocks, ...convertUserMessagesToPromptBlocks(trailingUsers)];
				const safeLateBlocks = await this.resolveSafeContinuationBlocksOnLedger(
					ledger,
					rawLateBlocks,
					options?.signal,
				);
				await this.executePromptOnLedger(
					ledger,
					safeLateBlocks,
					visibleMessages,
					writer,
					model,
					options,
					preDetachedFallbackPrefix
						? { failedFallbackPrefix: preDetachedFallbackPrefix }
						: undefined,
				);
				return;
			}

			const lateFallbackBlocks = buildFreshReplayPlan({
				visibleMessages,
				maxContextWindowTokens: model.contextWindow,
			}).singleStepFallbackBlocks;

			await this.executePromptOnLedger(
				ledger,
				lateFallbackBlocks,
				visibleMessages,
				writer,
				model,
				options,
			);
			return;
		}

		// 分支 B：165 秒内正常完成，直接结算已发给 Pi 的挂起 HTTP MCP 请求并继续消费同一活跃 ACP Turn
		const pump = ledger.activePump;
		if (!pump) {
			for (const [, parked] of ledger.parkedCalls) {
				parked.settle({
					isError: true,
					content: [{ type: "text", text: "Turn ended" }],
				});
			}
			ledger.parkedCalls.clear();
			const idleOk = await this.waitForInFlightPrompt(ledger, 2_000, options?.signal);
			if (!idleOk) {
				if (options?.signal?.aborted) {
					writer.fail("aborted", "Request aborted by user");
					return;
				}
				await this.discardWedgedLedger(ledger);
				const cwd = this.activeContext?.cwd ?? process.cwd();
				const isProjectTrusted = this.activeContext?.isProjectTrusted?.() ?? false;
				const mountInfo = this.computeCustomizationMount(fullContextMessages, cwd);
				const restored = await this.bootstrapOrRestoreLedger({
					piSessionKey: ledger.piSessionKey,
					cwd,
					isProjectTrusted,
					visibleMessages,
					hostMcpTools,
					toolsDigest,
					mountedPluginPaths: mountInfo.mountedPluginPaths,
					mountDigest: mountInfo.mountDigest,
					additionalDirectories: mountInfo.additionalDirectories,
					workspaceContextBlock: mountInfo.workspaceContextBlock,
					modelContextWindow: model.contextWindow,
					previousBackendCheckpoint: ledger.backendCheckpoint,
					signal: options?.signal,
				});
				await this.executePromptOnLedger(
					restored.ledger,
					restored.initialPromptBlocks,
					visibleMessages,
					writer,
					model,
					options,
				);
				return;
			}
			const fallbackPlan = buildFreshReplayPlan({
				visibleMessages,
				maxContextWindowTokens: model.contextWindow,
			});
			if (fallbackPlan.preloadedTurns.length > 0) {
				await this.teardownLedger(ledger);
				const cwd = this.activeContext?.cwd ?? process.cwd();
				const isProjectTrusted = this.activeContext?.isProjectTrusted?.() ?? false;
				const mountInfo = this.computeCustomizationMount(fullContextMessages, cwd);
				const restored = await this.bootstrapOrRestoreLedger({
					piSessionKey: ledger.piSessionKey,
					cwd,
					isProjectTrusted,
					visibleMessages,
					hostMcpTools,
					toolsDigest,
					mountedPluginPaths: mountInfo.mountedPluginPaths,
					mountDigest: mountInfo.mountDigest,
					additionalDirectories: mountInfo.additionalDirectories,
					workspaceContextBlock: mountInfo.workspaceContextBlock,
					modelContextWindow: model.contextWindow,
					previousBackendCheckpoint: ledger.backendCheckpoint,
					signal: options?.signal,
				});
				await this.executePromptOnLedger(
					restored.ledger,
					restored.initialPromptBlocks,
					visibleMessages,
					writer,
					model,
					options,
				);
				return;
			}
			await this.executePromptOnLedger(
				ledger,
				fallbackPlan.finalPromptBlocks,
				visibleMessages,
				writer,
				model,
				options,
			);
			return;
		}

		// 仅结算已发给 Pi 执行的工具调用，保留仍在队列中等待下一步发出的并发/顺序后续请求
		const entriesToSettle = Array.from(ledger.parkedCalls.entries()).filter(
			([callId]) => pump.emittedMcpCallIds.has(callId) || recentToolResults.has(callId),
		);
		const settlingIdSet = new Set(entriesToSettle.map(([callId]) => callId));
		const hasRemainingParkedCalls =
			Array.from(ledger.parkedCalls.keys()).some((id) => !settlingIdSet.has(id)) ||
			pump.queue.some((item) => item.kind === "mcp_parked" && !settlingIdSet.has(item.call.callId));

		// 检测本次结算的宿主 MCP 工具结果是否包含超过 agy 10KB 内联上限的图片，若是则将大图延迟至同会话 session/prompt 投递
		const settlePayloads: Array<{
			callId: string;
			parked: ParkedToolCall;
			content: Array<TextContent | ImageContent>;
			isError: boolean;
		}> = [];
		let hasDeferredImagesInSettledBatch = false;
		let hasDeferredTextsInSettledBatch = false;
		for (const [callId, parked] of entriesToSettle) {
			const tr = recentToolResults.get(callId);
			if (!tr) {
				settlePayloads.push({
					callId,
					parked,
					content: [{ type: "text", text: "(tool call skipped)" }],
					isError: true,
				});
				continue;
			}
			const rawTextBlocks: TextContent[] = [];
			const inlineImages: ImageContent[] = [];
			const oversizedImages: ImageContent[] = [];
			for (const block of tr.content) {
				if (block.type === "image") {
					if (getDecodedBase64Bytes(block.data) > AGY_MCP_INLINE_IMAGE_SAFE_BYTES) {
						oversizedImages.push(block);
					} else {
						inlineImages.push(block);
					}
				} else {
					rawTextBlocks.push(block);
				}
			}

			const joinedText = rawTextBlocks.map((b) => b.text).join("\n");
			const joinedTextBytes = Buffer.byteLength(joinedText, "utf8");
			const isOversizedText = joinedTextBytes > AGY_MCP_INLINE_TEXT_SAFE_BYTES;

			const mcpContent: Array<TextContent | ImageContent> = [];
			if (isOversizedText) {
				hasDeferredTextsInSettledBatch = true;
				mcpContent.push({
					type: "text",
					text: `[Tool "${tr.toolName}" produced ${joinedTextBytes} bytes of text output; full untruncated content is delivered in the immediately following prompt block.]`,
				});
			} else {
				mcpContent.push(...rawTextBlocks);
			}
			mcpContent.push(...inlineImages);

			if (oversizedImages.length > 0) {
				hasDeferredImagesInSettledBatch = true;
				if (!isOversizedText) {
					mcpContent.push({
						type: "text",
						text: `[${oversizedImages.length} image(s) (>10KB) delivered via follow-up multimodal prompt block.]`,
					});
				}
			}

			if (isOversizedText || oversizedImages.length > 0) {
				pump.deferredMcpOutputs.push({
					toolCallId: tr.toolCallId,
					toolName: tr.toolName,
					isError: tr.isError,
					texts: isOversizedText ? rawTextBlocks.map((b) => b.text) : [],
					images: oversizedImages,
				});
			}

			settlePayloads.push({
				callId,
				parked,
				content: mcpContent,
				isError: tr.isError,
			});
		}

		// 若即将执行工具边界切入（用户 steer、无 SSE 下的动态工具重载、或同批工具已全数结算且存在超过 10KB 内联上限的文本/图片），
		// 先开启切入保护标志，防止 settle 后毫秒级冲入的同批后续 MCP 工具被挂起拖慢收口。
		const willCutInForSteer = trailingUsers.length > 0;
		const willCutInForToolsReload =
			!willCutInForSteer &&
			needsMidTurnToolsReload &&
			Boolean(ledger.conn.capabilities?.sessionCapabilities?.resume) &&
			hasLocalConversationDb(this.currentConfig, ledger.agySessionId);
		const willCutInForDeferredOutputs =
			!willCutInForSteer &&
			!willCutInForToolsReload &&
			!hasRemainingParkedCalls &&
			pump.deferredMcpOutputs.length > 0;

		const willCutInAny =
			willCutInForSteer || willCutInForToolsReload || willCutInForDeferredOutputs;
		if (willCutInAny) {
			ledger.steeringCutInPending = true;
		} else {
			// 在把宿主工具结果送回 AGY 之前严格采集前置 SQLite 步号，避免 AGY 抢先落盘新检查点导致水位错位
			await this.captureStepContextBeforeStep(ledger, visibleMessages);
		}

		const settledMcpIds: string[] = [];
		for (const item of settlePayloads) {
			ledger.parkedCalls.delete(item.callId);
			pump.emittedMcpCallIds.delete(item.callId);
			settledMcpIds.push(item.callId);

			item.parked.settle({
				content: item.content,
				isError: item.isError,
			});
		}

		const currentProjectionForMcp = inspectTrafficOptProjectionState(visibleMessages);
		const isMcpProjectionSynced =
			currentProjectionForMcp.projectionDigest === ledger.syncedProjectionDigest;

		if (options?.onResponse && settledMcpIds.length > 0) {
			const responseHeaders: Record<string, string> = {
				"x-acp-session-id": ledger.agySessionId,
				"x-acp-transport": "acp-mcp-result",
				"x-acp-settled-mcp-ids": settledMcpIds.join(","),
				"x-acp-projection-synced": isMcpProjectionSynced ? "1" : "0",
			};
			if (hasDeferredImagesInSettledBatch) {
				responseHeaders["x-acp-mcp-images-deferred"] = String(AGY_MCP_INLINE_IMAGE_SAFE_BYTES);
			}
			if (hasDeferredTextsInSettledBatch) {
				responseHeaders["x-acp-mcp-text-deferred"] = String(AGY_MCP_INLINE_TEXT_SAFE_BYTES);
			}
			if (willCutInAny) {
				responseHeaders["x-acp-mcp-cutin"] = "1";
			}
			responseHeaders["x-acp-upstream-pending"] = "1";
			if (!willCutInAny) pump.awaitingUpstreamTelemetry = true;
			await options.onResponse(
				{
					status: 200,
					headers: responseHeaders,
				},
				model,
			);
		}
		pump.lastStepProjectionSynced = isMcpProjectionSynced;
		pump.lastStepUsedSlicePool = false;

		// 若用户在工具执行期间按 Enter 发送了转向消息（steer）：
		// 先等待刚结算的工具输出落盘至本地会话库，随即在当前工具边界收口后台自动循环，立即在同一热缓存会话上以真实用户身份发送转向消息！
		if (willCutInForSteer) {
			const deferredOutBlocks = buildDeferredMcpOutputPromptBlocks(
				pump.deferredMcpOutputs.splice(0),
				false,
			);
			try {
				await waitForSqliteToolStepsSettled(
					this.currentConfig,
					ledger.agySessionId,
					160,
					options?.signal,
				);
			} finally {
				ledger.steeringCutInPending = false;
			}
			this.abortLedgerTurnNonBlocking(ledger);
			const idleOk = await this.waitForInFlightPrompt(ledger, 2_500, options?.signal);
			if (!idleOk) {
				if (options?.signal?.aborted) {
					writer.fail("aborted", "Request aborted by user");
					return;
				}
				await this.discardWedgedLedger(ledger);
				const cwd = this.activeContext?.cwd ?? process.cwd();
				const isProjectTrusted = this.activeContext?.isProjectTrusted?.() ?? false;
				const mountInfo = this.computeCustomizationMount(fullContextMessages, cwd);
				const restored = await this.bootstrapOrRestoreLedger({
					piSessionKey: ledger.piSessionKey,
					cwd,
					isProjectTrusted,
					visibleMessages,
					hostMcpTools,
					toolsDigest,
					mountedPluginPaths: mountInfo.mountedPluginPaths,
					mountDigest: mountInfo.mountDigest,
					additionalDirectories: mountInfo.additionalDirectories,
					workspaceContextBlock: mountInfo.workspaceContextBlock,
					modelContextWindow: model.contextWindow,
					previousBackendCheckpoint: ledger.backendCheckpoint,
					signal: options?.signal,
				});
				await this.executePromptOnLedger(
					restored.ledger,
					restored.initialPromptBlocks,
					visibleMessages,
					writer,
					model,
					options,
				);
				return;
			}

			await this.flushCutInCancelledUpstreamTelemetry(ledger, model, options);
			if (needsMidTurnToolsReload) {
				const reloaded = await this.reloadLedgerSessionForTools(
					ledger,
					hostMcpTools,
					toolsDigest,
					options?.signal,
				);
				if (!reloaded) {
					if (options?.signal?.aborted) {
						writer.fail("aborted", "Request aborted by user");
						return;
					}
					// 原地 close + session/resume 失败时绝不向已关闭会话发 prompt，改为安全重建（P2-5）
					await this.discardWedgedLedger(ledger);
					const cwd = this.activeContext?.cwd ?? process.cwd();
					const isProjectTrusted = this.activeContext?.isProjectTrusted?.() ?? false;
					const mountInfo = this.computeCustomizationMount(fullContextMessages, cwd);
					const restored = await this.bootstrapOrRestoreLedger({
						piSessionKey: ledger.piSessionKey,
						cwd,
						isProjectTrusted,
						visibleMessages,
						hostMcpTools,
						toolsDigest,
						mountedPluginPaths: mountInfo.mountedPluginPaths,
						mountDigest: mountInfo.mountDigest,
						additionalDirectories: mountInfo.additionalDirectories,
						workspaceContextBlock: mountInfo.workspaceContextBlock,
						modelContextWindow: model.contextWindow,
						previousBackendCheckpoint: ledger.backendCheckpoint,
						signal: options?.signal,
					});
					await this.executePromptOnLedger(
						restored.ledger,
						restored.initialPromptBlocks,
						visibleMessages,
						writer,
						model,
						options,
					);
					return;
				}
			} else {
				ledger.lastConsumedStepIdx = Math.max(
					ledger.lastConsumedStepIdx,
					await readCurrentMaxSqliteStepIdx(this.currentConfig, ledger.agySessionId),
				);
			}
			this.httpMcpBridge.clearSessionCancelled(ledger.agySessionId);
			const steerTargetBlocks = await this.resolveSafeContinuationBlocksOnLedger(
				ledger,
				[...deferredOutBlocks, ...convertUserMessagesToPromptBlocks(trailingUsers)],
				options?.signal,
			);
			await this.executePromptOnLedger(
				ledger,
				steerTargetBlocks,
				visibleMessages,
				writer,
				model,
				options,
				deferredOutBlocks.length > 0 && ledger.failedTurnSyncedPrefix
					? { failedFallbackPrefix: ledger.failedTurnSyncedPrefix }
					: undefined,
			);
			return;
		}

		// 默认 processPerSession: true（无 SSE 订阅）下工具集动态变化（如 tool_search 解锁新工具）：
		// 在当前工具落盘后通过原地 close + session/resume 重拉 tools/list，使模型当轮立即可见并调用新解锁工具！
		if (willCutInForToolsReload) {
			const deferredOutBlocks = buildDeferredMcpOutputPromptBlocks(
				pump.deferredMcpOutputs.splice(0),
				false,
			);
			try {
				await waitForSqliteToolStepsSettled(
					this.currentConfig,
					ledger.agySessionId,
					160,
					options?.signal,
				);
			} finally {
				ledger.steeringCutInPending = false;
			}
			this.abortLedgerTurnNonBlocking(ledger);
			const idleOk = await this.waitForInFlightPrompt(ledger, 2_500, options?.signal);
			if (idleOk) {
				await this.flushCutInCancelledUpstreamTelemetry(ledger, model, options);
				const reloaded = await this.reloadLedgerSessionForTools(
					ledger,
					hostMcpTools,
					toolsDigest,
					options?.signal,
				);
				if (reloaded) {
					this.httpMcpBridge.clearSessionCancelled(ledger.agySessionId);
					const reloadBlocks = await this.resolveSafeContinuationBlocksOnLedger(
						ledger,
						[
							...deferredOutBlocks,
							{
								type: "text",
								text: "The newly activated tools are now loaded and available. Please continue.",
							},
						],
						options?.signal,
					);
					await this.executePromptOnLedger(
						ledger,
						reloadBlocks,
						visibleMessages,
						writer,
						model,
						options,
						deferredOutBlocks.length > 0 && ledger.failedTurnSyncedPrefix
							? { failedFallbackPrefix: ledger.failedTurnSyncedPrefix }
							: undefined,
					);
					return;
				}
			} else if (options?.signal?.aborted) {
				writer.fail("aborted", "Request aborted by user");
				return;
			}
			// 若原地重载未能收敛，直接重建会话避免悬空
			await this.discardWedgedLedger(ledger);
			const cwd = this.activeContext?.cwd ?? process.cwd();
			const isProjectTrusted = this.activeContext?.isProjectTrusted?.() ?? false;
			const mountInfo = this.computeCustomizationMount(fullContextMessages, cwd);
			const restored = await this.bootstrapOrRestoreLedger({
				piSessionKey: ledger.piSessionKey,
				cwd,
				isProjectTrusted,
				visibleMessages,
				hostMcpTools,
				toolsDigest,
				mountedPluginPaths: mountInfo.mountedPluginPaths,
				mountDigest: mountInfo.mountDigest,
				additionalDirectories: mountInfo.additionalDirectories,
				workspaceContextBlock: mountInfo.workspaceContextBlock,
				modelContextWindow: model.contextWindow,
				previousBackendCheckpoint: ledger.backendCheckpoint,
				signal: options?.signal,
			});
			await this.executePromptOnLedger(
				restored.ledger,
				restored.initialPromptBlocks,
				visibleMessages,
				writer,
				model,
				options,
			);
			return;
		}

		// 宿主 MCP 工具返回 > 9.2KB 文本或 > 9.6KB 图片：在当前工具落盘后收口旧后台循环，在同一热缓存会话上以 session/prompt 完整投递，
		// 彻底规避 agy McpToolConfig.MaxOutputBytes (10KB) 造成的文本腰斩与图片丢弃，同时保持 100% 热前缀缓存！
		if (willCutInForDeferredOutputs) {
			const deferredOutBlocks = buildDeferredMcpOutputPromptBlocks(
				pump.deferredMcpOutputs.splice(0),
				true,
			);
			try {
				await waitForSqliteToolStepsSettled(
					this.currentConfig,
					ledger.agySessionId,
					160,
					options?.signal,
				);
			} finally {
				ledger.steeringCutInPending = false;
			}
			this.abortLedgerTurnNonBlocking(ledger);
			const idleOk = await this.waitForInFlightPrompt(ledger, 2_500, options?.signal);
			if (!idleOk) {
				if (options?.signal?.aborted) {
					writer.fail("aborted", "Request aborted by user");
					return;
				}
				await this.discardWedgedLedger(ledger);
				const cwd = this.activeContext?.cwd ?? process.cwd();
				const isProjectTrusted = this.activeContext?.isProjectTrusted?.() ?? false;
				const mountInfo = this.computeCustomizationMount(fullContextMessages, cwd);
				const restored = await this.bootstrapOrRestoreLedger({
					piSessionKey: ledger.piSessionKey,
					cwd,
					isProjectTrusted,
					visibleMessages,
					hostMcpTools,
					toolsDigest,
					mountedPluginPaths: mountInfo.mountedPluginPaths,
					mountDigest: mountInfo.mountDigest,
					additionalDirectories: mountInfo.additionalDirectories,
					workspaceContextBlock: mountInfo.workspaceContextBlock,
					modelContextWindow: model.contextWindow,
					previousBackendCheckpoint: ledger.backendCheckpoint,
					signal: options?.signal,
				});
				await this.executePromptOnLedger(
					restored.ledger,
					restored.initialPromptBlocks,
					visibleMessages,
					writer,
					model,
					options,
				);
				return;
			}

			await this.flushCutInCancelledUpstreamTelemetry(ledger, model, options);
			ledger.lastConsumedStepIdx = Math.max(
				ledger.lastConsumedStepIdx,
				await readCurrentMaxSqliteStepIdx(this.currentConfig, ledger.agySessionId),
			);
			this.httpMcpBridge.clearSessionCancelled(ledger.agySessionId);
			const safeDeferredBlocks = await this.resolveSafeContinuationBlocksOnLedger(
				ledger,
				deferredOutBlocks,
				options?.signal,
			);
			await this.executePromptOnLedger(
				ledger,
				safeDeferredBlocks,
				visibleMessages,
				writer,
				model,
				options,
				ledger.failedTurnSyncedPrefix
					? { failedFallbackPrefix: ledger.failedTurnSyncedPrefix }
					: undefined,
			);
			return;
		}

		writer.setResponseMetadata({
			responseId: ledger.agySessionId,
			providerThinkingLevel: ledger.appliedThoughtLevel,
		});
		writer.ensureStarted();

		await this.consumePumpForSingleStep(ledger, pump, visibleMessages, writer, model, options);
	}

	private async bootstrapOrRestoreLedger(params: {
		piSessionKey: string;
		cwd: string;
		isProjectTrusted: boolean;
		visibleMessages: readonly (UserMessage | AssistantMessage | ToolResultMessage)[];
		hostMcpTools: Tool[];
		toolsDigest: string;
		mountedPluginPaths: string[];
		mountDigest: string;
		additionalDirectories: string[];
		workspaceContextBlock?: string;
		modelContextWindow?: number;
		skipAnchorRestore?: boolean;
		previousBackendCheckpoint?: LiveBackendCheckpointState;
		signal?: AbortSignal;
	}): Promise<{ ledger: ManagedSessionLedger; initialPromptBlocks: AcpPromptBlock[] }> {
		let conn = await this.processManager.acquire(
			this.currentConfig,
			{ mountedPluginPaths: params.mountedPluginPaths },
			params.signal,
		);
		let useHttpMcp = Boolean(
			this.currentConfig.processPerSession && conn.capabilities?.mcpCapabilities?.http,
		);

		let mcpToken: string | undefined;
		let mcpServers: AcpMcpServerSpec[] = [];

		const ledgerDraft: Partial<ManagedSessionLedger> = {
			parkedCalls: new Map(),
			detachedCallIds: new Set(),
		};

		if (
			this.currentConfig.toolMode === "pi-tools" ||
			params.hostMcpTools.length > 0
		) {
			mcpToken = this.httpMcpBridge.registerSessionBinding({
				tools: params.hostMcpTools,
				onParkedCall: (call) => {
					const fullLedger = ledgerDraft as ManagedSessionLedger;
					if (
						fullLedger.steeringCutInPending ||
						!fullLedger.activePump ||
						fullLedger.activePump.finished
					) {
						if (fullLedger.activePump) {
							fullLedger.activePump.pendingAnnouncedMcpCount = Math.max(
								0,
								fullLedger.activePump.pendingAnnouncedMcpCount - 1,
							);
						}
						call.settle({
							isError: true,
							content: [{ type: "text", text: "Turn cancelled." }],
						});
						return;
					}
					fullLedger.parkedCalls.set(call.callId, call);
					fullLedger.activePump.pendingAnnouncedMcpCount = Math.max(
						0,
						fullLedger.activePump.pendingAnnouncedMcpCount - 1,
					);
					fullLedger.activePump.queue.push({ kind: "mcp_parked", call });
				},
				onRejectedCall: () => {
					const fullLedger = ledgerDraft as ManagedSessionLedger;
					if (fullLedger.activePump) {
						fullLedger.activePump.pendingAnnouncedMcpCount = Math.max(
							0,
							fullLedger.activePump.pendingAnnouncedMcpCount - 1,
						);
					}
				},
				onClientDisconnect: (callId) => {
					const fullLedger = ledgerDraft as ManagedSessionLedger;
					if (fullLedger.activePump?.cancelledByHoldTimeout) {
						fullLedger.detachedCallIds.add(callId);
					}
					fullLedger.parkedCalls.delete(callId);
					fullLedger.activePump?.emittedMcpCallIds.delete(callId);
				},
				onHoldTimeout: async (call) => {
					const fullLedger = ledgerDraft as ManagedSessionLedger;
					fullLedger.detachedCallIds.add(call.callId);
					if (fullLedger.activePump) {
						fullLedger.activePump.cancelledByHoldTimeout = true;
						for (const emittedId of fullLedger.activePump.emittedMcpCallIds) {
							fullLedger.detachedCallIds.add(emittedId);
						}
					}
					for (const parkedId of fullLedger.parkedCalls.keys()) {
						fullLedger.detachedCallIds.add(parkedId);
					}
					if (fullLedger.agySessionId) {
						this.httpMcpBridge.markSessionTurnCancelled(fullLedger.agySessionId);
						this.clearTurnToolCallIds(fullLedger);
						fullLedger.conn.notify("session/cancel", { sessionId: fullLedger.agySessionId });
					}
				},
			});
		}

		let boundToLedger = false;
		const refreshMcpSpecForConnection = async (activeConn: AcpClientConnection): Promise<void> => {
			useHttpMcp = Boolean(
				this.currentConfig.processPerSession && activeConn.capabilities?.mcpCapabilities?.http,
			);
			mcpServers = await this.buildSessionMcpServersSpec({
				mcpToken,
				useHttpMcp,
				cwd: params.cwd,
				isProjectTrusted: params.isProjectTrusted,
			});
		};

		try {
			await refreshMcpSpecForConnection(conn);

			// 拆分前序历史与末尾待发送的新增用户消息，尝试沿会话分支查找锚点恢复
			let tailStartIdx = params.visibleMessages.length;
			while (
				tailStartIdx > 0 &&
				params.visibleMessages[tailStartIdx - 1].role === "user"
			) {
				tailStartIdx--;
			}
			const priorHistory = params.visibleMessages.slice(0, tailStartIdx);
			const pendingUserMessages = params.visibleMessages
				.slice(tailStartIdx)
				.filter((m): m is UserMessage => m.role === "user");

			const priorProjection = inspectTrafficOptProjectionState(priorHistory);
			const branchEntries = this.activeContext?.sessionManager?.getBranch?.() ?? [];
			let reusableBackendCheckpoint: LiveBackendCheckpointState | undefined;
			const prevCkpt = params.previousBackendCheckpoint;
			if (
				prevCkpt &&
				prevCkpt.strictDigest &&
				prevCkpt.provenForAutoCompact === true &&
				(Boolean(prevCkpt.summary) ||
					hasLocalConversationDb(this.currentConfig, prevCkpt.agySessionId)) &&
				prevCkpt.messageCount > 0 &&
				prevCkpt.messageCount <= priorHistory.length &&
				computeTranscriptDigest(priorHistory.slice(0, prevCkpt.messageCount)) ===
					prevCkpt.transcriptDigest &&
				computeStrictCompactionDigest(priorHistory.slice(0, prevCkpt.messageCount)) ===
					prevCkpt.strictDigest
			) {
				reusableBackendCheckpoint = prevCkpt;
			}
			const branchCkpt = findLatestBackendCheckpointForHistory({
				branchEntries,
				priorMessages: priorHistory,
				config: this.currentConfig,
			});
			if (
				branchCkpt &&
				(!reusableBackendCheckpoint ||
					branchCkpt.checkpoint.messageCount > reusableBackendCheckpoint.messageCount)
			) {
				reusableBackendCheckpoint = {
					agySessionId: branchCkpt.agySessionId,
					...branchCkpt.checkpoint,
				};
			}

			// 当末尾为 toolResult（例如虚拟路由在工具结束后试探外部模型失败并切回 AGY）或 assistant 时，
			// 同样沿会话分支匹配最近可分叉的历史锚点，避免因 pendingUserMessages 为空而跳过锚点退化为全量截断重放。
			let anchorMatch =
				!params.skipAnchorRestore && priorHistory.length > 0
					? findBranchAnchorForHistory({
							branchEntries,
							priorMessages: priorHistory,
							toolMode: this.currentConfig.toolMode,
							mountDigest: params.mountDigest,
							config: this.currentConfig,
						})
					: ({ kind: "none" } as const);

			// 自愈校验：若历史锚点指向的本地库缺失 trajectory_metadata_blob（以及 pi-tools 模式下的 pi-bridge 规格），
			// 跳过直接恢复/分叉，改由路径 3 通过官方模板重建，防止回退或加载受损裸库。
			if (anchorMatch.kind !== "none" && !anchorMatch.anchor.importedRaw) {
				const requiredAgent =
					this.currentConfig.toolMode === "pi-tools" ? BRIDGE_AGENT_NAME : undefined;
				const metadataValid = await hasValidAgentMetadataBlob(
					this.currentConfig,
					anchorMatch.anchor.agySessionId,
					requiredAgent,
				);
				if (!metadataValid) {
					anchorMatch = { kind: "none" };
				}
			}

			const addDirs =
				params.additionalDirectories.length > 0 ? params.additionalDirectories : undefined;

			let sessionInfo: AcpSessionNewResult | undefined;
			let initialPromptBlocks: AcpPromptBlock[] | undefined;
			let appliedPreloadedTurns: readonly PreloadedSqliteTurn[] | undefined;
			let priorHistoryRestored = false;
			let syncedProjectionDigest = priorProjection.projectionDigest;
			let syncedProjectedCount = priorProjection.archivedCount;
			let restoredBackendCheckpoint: LiveBackendCheckpointState | undefined;
			let restoredVerifiedStepBoundary: VerifiedStepBoundaryAnchor | undefined;
			let restoredLastSyncedToPiCheckpointStepIdx: number | undefined;
			let restoredSourceAgySessionId: string | undefined;
			let restoredUsedTokens: number | undefined;

			if (anchorMatch.kind === "exact" && conn.capabilities?.sessionCapabilities?.resume) {
				const { anchor } = anchorMatch;
				const saved = anchor.dbCheckpoint;
				if (saved) {
					const current = await captureSqliteCheckpoint(this.currentConfig, anchor.agySessionId);
					if (
						!current ||
						current.steps < saved.steps ||
						current.generations < saved.generations ||
						current.executions < saved.executions
					) {
						anchorMatch = { kind: "none" };
					} else if (
						current.steps > saved.steps ||
						current.generations > saved.generations ||
						current.executions > saved.executions
					) {
						// Pi 仍指向历史节点时，已有新写入的轨迹只能从旧检查点分叉。
						anchorMatch = this.currentConfig.enableSqliteFork ? { kind: "forkable", anchor } : { kind: "none" };
					} else if (current.fingerprint !== saved.fingerprint) {
						anchorMatch = { kind: "none" };
					}
				} else if (!anchor.importedRaw || (await readCurrentMaxSqliteStepIdx(this.currentConfig, anchor.agySessionId)) < 0) {
					// 无检查点的旧桥接锚点无法校验轨迹位置。原生导入仍读取非空源会话。
					anchorMatch = { kind: "none" };
				}
			}

			if (
				anchorMatch.kind === "exact" &&
				conn.capabilities?.sessionCapabilities?.resume &&
				!shouldRebuildAnchorForProjectionSync(anchorMatch.anchor, priorHistory, priorProjection)
			) {
				const pendingBlocks: AcpPromptBlock[] =
					pendingUserMessages.length > 0
						? convertUserMessagesToPromptBlocks(pendingUserMessages)
						: [
								{
									type: "text",
									text: "Please continue. Use your native structured tool-calling interface if you need to invoke any tools.",
								},
							];
				const pendingPlan = buildPromptBlocksPreloadPlan(pendingBlocks, {
					segmentLabel: "user-message-part",
				});

				// 若本轮单条新提问本身超过单步 64k 安全线，先只读分叉并预注入前序分片，再恢复分叉会话仅发最后一片
				if (
					!params.signal?.aborted &&
					pendingPlan.preloadedTurns.length > 0 &&
					this.currentConfig.enableSqliteFork &&
					anchorMatch.anchor.dbCheckpoint
				) {
					const forkedId = await forkSqliteConversationAtCheckpoint(
						this.currentConfig,
						anchorMatch.anchor.agySessionId,
						anchorMatch.anchor.dbCheckpoint,
					);
					if (forkedId) {
						const appended = await appendPreloadedTurnsToSqliteConversation(
							this.currentConfig,
							forkedId,
							pendingPlan.preloadedTurns,
						);
						if (appended) {
							try {
								sessionInfo = await conn.request<AcpSessionResumeResult>(
									"session/resume",
									{
										sessionId: forkedId,
										cwd: params.cwd,
										mcpServers,
										additionalDirectories: addDirs,
									},
									{ timeoutMs: 25_000, signal: params.signal },
								);
								initialPromptBlocks = pendingPlan.finalPromptBlocks;
								appliedPreloadedTurns = pendingPlan.preloadedTurns;
								priorHistoryRestored = true;
								restoredSourceAgySessionId = anchorMatch.anchor.agySessionId;
								syncedProjectionDigest = anchorMatch.anchor.projectionDigest ?? "";
								syncedProjectedCount = anchorMatch.anchor.projectedCount ?? 0;
								restoredUsedTokens = anchorMatch.anchor.usedTokens;
								if (anchorMatch.anchor.backendCheckpoint) {
									restoredBackendCheckpoint = {
										agySessionId: sessionInfo.sessionId,
										...anchorMatch.anchor.backendCheckpoint,
									};
								}
								if (
									anchorMatch.anchor.verifiedStepBoundary &&
									anchorMatch.anchor.verifiedStepBoundary.maxStepIdx <
										anchorMatch.anchor.dbCheckpoint.steps
								) {
									restoredVerifiedStepBoundary = anchorMatch.anchor.verifiedStepBoundary;
								}
								restoredLastSyncedToPiCheckpointStepIdx =
									anchorMatch.anchor.lastSyncedToPiCheckpointStepIdx;
							} catch (error) {
								sessionInfo = undefined;
								removeEmptyProbeSessionFiles(this.currentConfig, forkedId);
								if (params.signal?.aborted) {
									throw error;
								}
							}
						} else {
							removeEmptyProbeSessionFiles(this.currentConfig, forkedId);
						}
					}
				}

				if (!sessionInfo && !params.signal?.aborted && pendingPlan.preloadedTurns.length === 0) {
					const tryExactResume = async (
						activeConn: AcpClientConnection,
						activeMcpServers: AcpMcpServerSpec[],
					) =>
						activeConn.request<AcpSessionResumeResult>(
							"session/resume",
							{
								sessionId: anchorMatch.anchor.agySessionId,
								cwd: params.cwd,
								mcpServers: activeMcpServers,
								additionalDirectories: addDirs,
							},
							{ timeoutMs: 30_000, signal: params.signal },
						);

					try {
						sessionInfo = await tryExactResume(conn, mcpServers);
					} catch (error) {
						sessionInfo = undefined;
						if (params.signal?.aborted) {
							throw error;
						}
						// 重启后首次冷启动若因旧 worker 退出或连接瞬断导致 resume 失败，重获取健康连接并按新连接能力重算 MCP 规格后重试一次；
						// 若重获取连接本身失败则直接抛出退出，绝不携带死亡连接穿透落入路径 3。
						if (!conn.isAlive) {
							conn = await this.processManager.acquire(
								this.currentConfig,
								{ mountedPluginPaths: params.mountedPluginPaths },
								params.signal,
							);
							await refreshMcpSpecForConnection(conn);
							if (conn.capabilities?.sessionCapabilities?.resume) {
								try {
									sessionInfo = await tryExactResume(conn, mcpServers);
								} catch (retryError) {
									sessionInfo = undefined;
									if (params.signal?.aborted) {
										throw retryError;
									}
								}
							}
						}
					}

					if (sessionInfo) {
						initialPromptBlocks = pendingPlan.finalPromptBlocks;
						priorHistoryRestored = true;
						syncedProjectionDigest = anchorMatch.anchor.projectionDigest ?? "";
						syncedProjectedCount = anchorMatch.anchor.projectedCount ?? 0;
						restoredUsedTokens = anchorMatch.anchor.usedTokens;
						if (anchorMatch.anchor.backendCheckpoint) {
							restoredBackendCheckpoint = {
								agySessionId: sessionInfo.sessionId,
								...anchorMatch.anchor.backendCheckpoint,
							};
						}
						if (anchorMatch.anchor.verifiedStepBoundary) {
							restoredVerifiedStepBoundary = anchorMatch.anchor.verifiedStepBoundary;
						}
						restoredLastSyncedToPiCheckpointStepIdx =
							anchorMatch.anchor.lastSyncedToPiCheckpointStepIdx;
					}
				}
			}

			// 路径 2：命中历史中间锚点且锚点前缀未落后于新一轮归档 GC 或更新的后端 Checkpointer -> 只读 VACUUM INTO 快照分叉截断 + 扣减已有占用的预算重放 + session/resume
			if (
				!sessionInfo &&
				!params.signal?.aborted &&
				anchorMatch.kind === "forkable" &&
				anchorMatch.anchor.dbCheckpoint &&
				conn.capabilities?.sessionCapabilities?.resume
			) {
				const forkPrefixMessages = priorHistory.slice(0, anchorMatch.anchor.messageCount);
				const forkPrefixProjection = inspectTrafficOptProjectionState(forkPrefixMessages);
				const forkStaleByProjection = shouldRebuildAnchorForProjectionSync(
					anchorMatch.anchor,
					forkPrefixMessages,
					forkPrefixProjection,
				);
				const forkSupersededByBackendCheckpoint = Boolean(
					reusableBackendCheckpoint &&
						reusableBackendCheckpoint.messageCount > anchorMatch.anchor.messageCount,
				);
				const effectiveWindow = Math.max(32_000, params.modelContextWindow ?? 200_000);
				const anchorUsed = anchorMatch.anchor.usedTokens ?? 0;
				const maxAllowedWindowUsage = Math.floor(effectiveWindow * 0.85);
				// 对缺失 usedTokens 的旧版/零水位锚点同样保守估算其已占用的前缀 token，防止超大增量或超大 activeTail 绕过预算撑爆窗口
				const estimatedAnchorUsed =
					anchorUsed > 0
						? anchorUsed
						: estimateReplayHistoryTokens(forkPrefixMessages, maxAllowedWindowUsage);
				const remainingHeadroom =
					anchorUsed > 0
						? maxAllowedWindowUsage - anchorUsed
						: Math.min(Math.floor(effectiveWindow * 0.6), maxAllowedWindowUsage - estimatedAnchorUsed);
				let forkMaxTotalHistoryTokens: number | undefined;
				let forkWouldOverflowCeiling = false;
				// 允许锚点在有效窗口 85% 以内继续走只读分叉（512k 模型对应 435.2k，仍为生成与压缩预留 15% 余量）；
				// 剩余余量不足 8k 时立即跳过，避免无意义扫描与分叉。
				if (remainingHeadroom < 8_000) {
					forkWouldOverflowCeiling = true;
				} else {
					forkMaxTotalHistoryTokens = Math.min(
						Math.floor(effectiveWindow * 0.72),
						remainingHeadroom,
					);
				}

				if (
					!forkStaleByProjection &&
					!forkSupersededByBackendCheckpoint &&
					!forkWouldOverflowCeiling
				) {
					// 在执行 SQLite 分叉前先规划增量并统一核算完整增量开销（预注入分片 + 最终 prompt + activeTail + 图片），
					// 无论锚点是否记录了 usedTokens，均阻止超大增量或超大工具结果撑爆模型窗口，同时省去无效分叉副本。
					const remainingAfterFork = params.visibleMessages.slice(
						anchorMatch.anchor.messageCount,
					);
					const forkPlan = buildFreshReplayPlan({
						visibleMessages: remainingAfterFork,
						maxContextWindowTokens: params.modelContextWindow,
						maxTotalHistoryTokens: forkMaxTotalHistoryTokens,
					});
					let preloadedTokens = 0;
					for (const turn of forkPlan.preloadedTurns) {
						preloadedTokens +=
							estimateStepTokens(turn.userText) + estimateStepTokens(turn.assistantAckText) + 16;
					}
					const finalPromptTokens = measurePromptBlocksSize(forkPlan.finalPromptBlocks).tokens;
					const totalForkDeltaTokens = preloadedTokens + finalPromptTokens;
					if (
						forkPlan.omittedMessageCount > 0 ||
						forkPlan.truncatedHistoryEntry ||
						totalForkDeltaTokens > remainingHeadroom
					) {
						forkWouldOverflowCeiling = true;
					}

					const forkedId = forkWouldOverflowCeiling
						? undefined
						: await forkSqliteConversationAtCheckpoint(
								this.currentConfig,
								anchorMatch.anchor.agySessionId,
								anchorMatch.anchor.dbCheckpoint,
							);
					if (forkedId) {
						let forkPromptBlocks = forkPlan.finalPromptBlocks;
						let forkUsedPreload = false;
						if (forkPlan.preloadedTurns.length > 0) {
							const appended = await appendPreloadedTurnsToSqliteConversation(
								this.currentConfig,
								forkedId,
								forkPlan.preloadedTurns,
							);
							if (appended) {
								forkUsedPreload = true;
							} else {
								forkPromptBlocks = forkPlan.singleStepFallbackBlocks;
							}
						}

						try {
							sessionInfo = await conn.request<AcpSessionResumeResult>(
								"session/resume",
								{
									sessionId: forkedId,
									cwd: params.cwd,
									mcpServers,
									additionalDirectories: addDirs,
								},
								{ timeoutMs: 25_000, signal: params.signal },
							);
							initialPromptBlocks = forkPromptBlocks;
							if (forkUsedPreload) {
								appliedPreloadedTurns = forkPlan.preloadedTurns;
							}
							if (
								forkPrefixProjection.projectionDigest ===
								(anchorMatch.anchor.projectionDigest ?? "")
							) {
								syncedProjectionDigest = priorProjection.projectionDigest;
								syncedProjectedCount = priorProjection.archivedCount;
							} else {
								syncedProjectionDigest = anchorMatch.anchor.projectionDigest ?? "";
								syncedProjectedCount = anchorMatch.anchor.projectedCount ?? 0;
							}
							restoredUsedTokens = anchorMatch.anchor.usedTokens;
							restoredSourceAgySessionId = anchorMatch.anchor.agySessionId;
							if (
								anchorMatch.anchor.backendCheckpoint &&
								anchorMatch.anchor.backendCheckpoint.stepIdx <
									anchorMatch.anchor.dbCheckpoint.steps
							) {
								restoredBackendCheckpoint = {
									agySessionId: sessionInfo.sessionId,
									...anchorMatch.anchor.backendCheckpoint,
								};
							}
							if (
								anchorMatch.anchor.verifiedStepBoundary &&
								anchorMatch.anchor.verifiedStepBoundary.maxStepIdx <
									anchorMatch.anchor.dbCheckpoint.steps
							) {
								restoredVerifiedStepBoundary = anchorMatch.anchor.verifiedStepBoundary;
							}
							if (
								typeof anchorMatch.anchor.lastSyncedToPiCheckpointStepIdx === "number" &&
								anchorMatch.anchor.lastSyncedToPiCheckpointStepIdx <
									anchorMatch.anchor.dbCheckpoint.steps
							) {
								restoredLastSyncedToPiCheckpointStepIdx =
									anchorMatch.anchor.lastSyncedToPiCheckpointStepIdx;
							}
						} catch (error) {
							sessionInfo = undefined;
							removeEmptyProbeSessionFiles(this.currentConfig, forkedId);
							if (params.signal?.aborted) {
								throw error;
							}
						}
					}
				}
			}

			if (params.signal?.aborted) {
				throw new Error("Request aborted by user");
			}

			// 路径 3：新建会话并重放历史（若分支或旧会话存在有效的 AGY 原生 Checkpointer 摘要，直接复用该摘要 + 压缩后新增消息，防止倒灌几十万 token 旧历史）
			if (!sessionInfo || !initialPromptBlocks) {
				// 确保进入路径 3 时连接处于存活态，并在重连后同步重算 MCP 规格
				if (!conn.isAlive) {
					conn = await this.processManager.acquire(
						this.currentConfig,
						{ mountedPluginPaths: params.mountedPluginPaths },
						params.signal,
					);
					await refreshMcpSpecForConnection(conn);
				}
				let replayMessages = params.visibleMessages;
				let priorSummaryForReplay: { text: string; coveredMessageCount: number } | undefined;
				if (reusableBackendCheckpoint) {
					const summaryText =
						reusableBackendCheckpoint.summary ??
						(await readSqliteCheckpointSummaryAtStep(
							this.currentConfig,
							reusableBackendCheckpoint.agySessionId,
							reusableBackendCheckpoint.stepIdx,
						));
					if (summaryText) {
						replayMessages = params.visibleMessages.slice(
							reusableBackendCheckpoint.messageCount,
						);
						priorSummaryForReplay = {
							text: summaryText,
							coveredMessageCount: reusableBackendCheckpoint.messageCount,
						};
					}
				}

				const replayPlan = buildFreshReplayPlan({
					visibleMessages: replayMessages,
					workspaceContextBlock: params.workspaceContextBlock,
					priorSummary: priorSummaryForReplay,
					maxContextWindowTokens: params.modelContextWindow,
				});

				if (replayPlan.preloadedTurns.length > 0) {
					const preloadedRes = await this.createPreloadedSessionFromTemplate({
						conn,
						cwd: params.cwd,
						mcpServers,
						additionalDirectories: addDirs,
						preloadedTurns: replayPlan.preloadedTurns,
						signal: params.signal,
					});
					if (preloadedRes) {
						sessionInfo = preloadedRes;
						initialPromptBlocks = replayPlan.finalPromptBlocks;
						appliedPreloadedTurns = replayPlan.preloadedTurns;
					}
				}

				if (!sessionInfo || !initialPromptBlocks) {
					const openSession = () => conn.request<AcpSessionNewResult>(
						"session/new",
						{ cwd: params.cwd, mcpServers, additionalDirectories: addDirs },
						{ timeoutMs: 25_000, signal: params.signal },
					);
					sessionInfo = await openSession();
					if (!params.signal?.aborted && await hasIncompleteSqliteConversationSchema(this.currentConfig, sessionInfo.sessionId)) {
						// agy 建表失败时仍可能返回 sessionId。首条用户请求发出前最多重建一次。
						const incompleteSessionId = sessionInfo.sessionId;
						try {
							sessionInfo = await openSession();
							await conn.closeSessionSafe(incompleteSessionId);
						} catch (error) {
							if (params.signal?.aborted) {
								void conn.closeSessionSafe(incompleteSessionId);
								throw error;
							}
							// 首个会话仍可对话，后端重建失败时沿用现有会话。
						}
					}
					initialPromptBlocks =
						replayPlan.preloadedTurns.length > 0
							? replayPlan.singleStepFallbackBlocks
							: replayPlan.finalPromptBlocks;
				}

				syncedProjectionDigest = priorProjection.projectionDigest;
				syncedProjectedCount = priorProjection.archivedCount;
			}

			conn.trackSession(sessionInfo.sessionId);
			if (mcpToken) {
				this.httpMcpBridge.updateBindingSessionId(mcpToken, sessionInfo.sessionId);
			}

			const tier = sessionInfo._meta?.antigravity?.tier;
			if (tier) {
				this.latestTier = tier;
			}

			const initialMaxStepIdx = await readCurrentMaxSqliteStepIdx(
				this.currentConfig,
				sessionInfo.sessionId,
			);
			const initialMaxCheckpointStepIdx = await readCurrentMaxSqliteCheckpointStepIdx(
				this.currentConfig,
				sessionInfo.sessionId,
			);
			const initialMaxGenIdx = await readCurrentMaxSqliteGenIdx(
				this.currentConfig,
				sessionInfo.sessionId,
			);
			const syncedPostCheckpointProjectedCount = restoredBackendCheckpoint
				? inspectTrafficOptProjectionState(
						priorHistory.slice(restoredBackendCheckpoint.messageCount),
					).archivedCount
				: 0;

			const branchSyncedCkptStepIdxForNew = findMaxSyncedNativeCheckpointStepIdxInBranch(
				branchEntries,
				sessionInfo.sessionId,
			);
			const branchSyncedCkptStepIdxForParent =
				restoredSourceAgySessionId && restoredSourceAgySessionId !== sessionInfo.sessionId
					? findMaxSyncedNativeCheckpointStepIdxInBranch(branchEntries, restoredSourceAgySessionId)
					: undefined;
			const branchSyncedCkptStepIdx =
				branchSyncedCkptStepIdxForNew !== undefined && branchSyncedCkptStepIdxForParent !== undefined
					? Math.max(branchSyncedCkptStepIdxForNew, branchSyncedCkptStepIdxForParent)
					: (branchSyncedCkptStepIdxForNew ?? branchSyncedCkptStepIdxForParent);
			const effectiveLastSyncedToPiCheckpointStepIdx =
				restoredLastSyncedToPiCheckpointStepIdx !== undefined &&
				branchSyncedCkptStepIdx !== undefined
					? Math.max(restoredLastSyncedToPiCheckpointStepIdx, branchSyncedCkptStepIdx)
					: (restoredLastSyncedToPiCheckpointStepIdx ?? branchSyncedCkptStepIdx);

			const matchingUiCtx = this.isContextMatchingPiSession(this.activeContext, params.piSessionKey)
				? this.activeContext
				: undefined;
			const initialModeMeta = extractModeMetadata(sessionInfo.configOptions, sessionInfo.modes);
			const ledger: ManagedSessionLedger = Object.assign(ledgerDraft, {
				piSessionKey: params.piSessionKey,
				agySessionId: sessionInfo.sessionId,
				conn,
				uiContext: matchingUiCtx,
				cwd: params.cwd,
				isProjectTrusted: params.isProjectTrusted,
				additionalDirectories: [...params.additionalDirectories],
				useHttpMcp,
				mcpToken,
				hostMcpTools: params.hostMcpTools,
				toolsDigest: params.toolsDigest,
				mountDigest: params.mountDigest,
				processProfileDigest: computeLaunchProfileDigest(this.currentConfig),
				toolMode: this.currentConfig.toolMode,
				configOptions: sessionInfo.configOptions ?? [],
				availableModels: sessionInfo.models?.availableModels ?? [],
				availableModeIds: initialModeMeta.availableModeIds,
				effectiveExecMode: initialModeMeta.currentModeId,
				pendingPreloadedTurns: appliedPreloadedTurns,
				initialReplayPending: priorHistory.length > 0 && !priorHistoryRestored,
				syncedMessageCount: priorHistory.length,
				syncedTranscriptDigest: computeTranscriptDigest(priorHistory),
				syncedStrictDigest: computeStrictCompactionDigest(priorHistory),
				// 严格分离「已同步消息数」与「已证明落盘历史边界」：恢复会话时仅接受锚点显式持久化且严格摘要一致的可信边界，
				// 绝不凭 initialMaxStepIdx + priorHistory.length 臆造全量历史已落盘覆盖证明（P0-1）。
				verifiedStepBoundaries:
					priorHistoryRestored &&
					restoredVerifiedStepBoundary &&
					restoredVerifiedStepBoundary.maxStepIdx >= 0 &&
					restoredVerifiedStepBoundary.maxStepIdx <= initialMaxStepIdx &&
					restoredVerifiedStepBoundary.messageCount > 0 &&
					restoredVerifiedStepBoundary.messageCount <= priorHistory.length &&
					computeStrictCompactionDigest(
						priorHistory.slice(0, restoredVerifiedStepBoundary.messageCount),
					) === restoredVerifiedStepBoundary.strictDigest
						? [
								{
									maxStepIdx: restoredVerifiedStepBoundary.maxStepIdx,
									messageCount: restoredVerifiedStepBoundary.messageCount,
									transcriptDigest: restoredVerifiedStepBoundary.transcriptDigest,
									strictDigest: restoredVerifiedStepBoundary.strictDigest,
								},
							]
						: [],
				syncedProjectionDigest,
				syncedProjectedCount,
				syncedPostCheckpointProjectedCount,
				usedTokens: restoredUsedTokens,
				peakUsedTokens: restoredUsedTokens,
				cachedPrefixTokens: 0,
				lastConsumedStepIdx: initialMaxStepIdx,
				lastObservedCheckpointStepIdx: Math.max(
					initialMaxCheckpointStepIdx,
					restoredBackendCheckpoint?.stepIdx ?? -1,
				),
				lastReportedUpstreamGenIdx: initialMaxGenIdx,
				tier,
				backendCompactedRecently: Boolean(restoredBackendCheckpoint),
				backendCheckpoint: restoredBackendCheckpoint,
				lastSyncedToPiCheckpointStepIdx: effectiveLastSyncedToPiCheckpointStepIdx,
				parkedCalls: ledgerDraft.parkedCalls!,
				detachedCallIds: ledgerDraft.detachedCallIds!,
				hostMcpAnnouncementIds: new Set<string>(),
				nonHostToolCallIds: new Set<string>(),
				authFingerprint: conn.authFingerprint,
			});

			this.ledgers.set(params.piSessionKey, ledger);
			this.ledgersByAgyId.set(sessionInfo.sessionId, ledger);
			if (matchingUiCtx) {
				this.mirrorBroker.setFallbackUiContext(matchingUiCtx, sessionInfo.sessionId);
			}
			boundToLedger = true;
			updateAntigravityStatusBar(
				this.activeContext,
				this.currentConfig,
				this.getTelemetrySnapshot(params.piSessionKey),
			);

			return { ledger, initialPromptBlocks };
		} catch (error) {
			if (isQuotaOrAuthError(error)) {
				this.processManager.markConnectionAuthStale(conn);
			}
			throw error;
		} finally {
			if (!boundToLedger && mcpToken) {
				this.httpMcpBridge.unregisterSessionBinding(mcpToken);
			}
		}
	}

	private async syncSessionModelAndMode(
		ledger: ManagedSessionLedger,
		model: Model<Api>,
		options?: SimpleStreamOptions,
	): Promise<void> {
		const resolved = resolveSessionModelSelection(
			model.id,
			options?.reasoning,
			ledger.configOptions,
			ledger.availableModels,
		);

		if (ledger.appliedModelValue !== resolved.configModelValue) {
			try {
				const res = await ledger.conn.request<AcpSetConfigOptionResult>(
					"session/set_config_option",
					{
						sessionId: ledger.agySessionId,
						configId: "model",
						value: resolved.configModelValue,
					},
					{ timeoutMs: 10_000, signal: options?.signal },
				);
				if (res.configOptions) {
					this.applyLedgerModeMetadata(ledger, res.configOptions, undefined);
				}
				ledger.appliedModelValue = resolved.configModelValue;
				// 切换模型后服务端可能重置 thought_level 为新模型默认值，同步刷新本地缓存以触发精确重对齐
				const refreshedThought = ledger.configOptions.find((o) => o.id === "thought_level");
				ledger.appliedThoughtLevel = refreshedThought?.currentValue;
			} catch {
				// 若特定渠道不支持切换配置项则保持服务端默认选择
			}
		}

		if (resolved.configThoughtLevel && ledger.appliedThoughtLevel !== resolved.configThoughtLevel) {
			// 校验切换模型后最新通告的 thought_level 候选集
			const thoughtOpt = ledger.configOptions.find((o) => o.id === "thought_level");
			const supportedSet = new Set((thoughtOpt?.options ?? []).map((c) => c.value));
			const targetEffort =
				supportedSet.size === 0 || supportedSet.has(resolved.configThoughtLevel)
					? resolved.configThoughtLevel
					: thoughtOpt?.currentValue;

			if (targetEffort) {
				try {
					const res = await ledger.conn.request<AcpSetConfigOptionResult>(
						"session/set_config_option",
						{
							sessionId: ledger.agySessionId,
							configId: "thought_level",
							value: targetEffort,
						},
						{ timeoutMs: 10_000, signal: options?.signal },
					);
					if (res.configOptions) {
						this.applyLedgerModeMetadata(ledger, res.configOptions, undefined);
					}
					ledger.appliedThoughtLevel = targetEffort;
				} catch {
					ledger.appliedThoughtLevel = resolved.effectiveEffort;
				}
			}
		} else if (resolved.effectiveEffort) {
			ledger.appliedThoughtLevel = resolved.effectiveEffort;
		}

		if (
			ledger.toolMode !== "pi-tools" &&
			ledger.appliedExecMode !== this.currentConfig.agyExecutionMode
		) {
			const targetMode = this.currentConfig.agyExecutionMode;
			if (
				targetMode === "auto" &&
				ledger.availableModeIds.size > 0 &&
				!ledger.availableModeIds.has("auto")
			) {
				ledger.appliedExecMode = targetMode;
				if (!ledger.effectiveExecMode) {
					ledger.effectiveExecMode = "default";
				}
				return;
			}
			try {
				const res = await ledger.conn.request<AcpSetConfigOptionResult>(
					"session/set_config_option",
					{
						sessionId: ledger.agySessionId,
						configId: "mode",
						value: targetMode,
					},
					{ timeoutMs: 8_000, signal: options?.signal },
				);
				this.applyLedgerModeMetadata(ledger, res.configOptions, undefined, { mergePartial: true });
				ledger.appliedExecMode = targetMode;
				if (!res.configOptions?.some((o) => o.id === "mode")) {
					ledger.effectiveExecMode = targetMode;
				}
			} catch (error) {
				if (error instanceof AcpRpcError) {
					ledger.appliedExecMode = targetMode;
					if (!ledger.effectiveExecMode) {
						ledger.effectiveExecMode = "default";
					}
				}
			}
		}
	}

	private startTrackedSessionPrompt(
		ledger: ManagedSessionLedger,
		pump: ActiveTurnPump,
		outboundPayload: { sessionId: string; prompt: AcpPromptBlock[] },
	): void {
		this.clearTurnToolCallIds(ledger);
		this.httpMcpBridge.clearSessionCancelled(ledger.agySessionId);
		pump.finished = false;

		let trackedRef: Promise<void> | undefined;
		const tracked = ledger.conn
			.request<AcpPromptResponse>("session/prompt", outboundPayload)
			.then((response) => {
				pump.finished = true;
				if (ledger.activePump === pump) {
					this.mirrorBroker.completePendingCallsImplicitly(ledger.agySessionId);
					this.clearTurnToolCallIds(ledger);
				}
				pump.queue.push({ kind: "prompt_done", response });
			})
			.catch((error) => {
				pump.finished = true;
				if (ledger.activePump === pump) {
					this.mirrorBroker.abortSessionCalls(ledger.agySessionId, "ACP prompt error");
					this.clearTurnToolCallIds(ledger);
				}
				pump.queue.push({ kind: "prompt_error", error });
			})
			.finally(() => {
				if (ledger.inFlightPrompt === trackedRef) {
					ledger.inFlightPrompt = undefined;
				}
			});
		trackedRef = tracked;
		ledger.inFlightPrompt = tracked;
	}

	private async executePromptOnLedger(
		ledger: ManagedSessionLedger,
		promptBlocks: AcpPromptBlock[],
		visibleMessagesBeforeAssistant: readonly (
			| UserMessage
			| AssistantMessage
			| ToolResultMessage
		)[],
		writer: StepStreamWriter,
		model: Model<Api>,
		options?: SimpleStreamOptions,
		stepOptions?: { failedFallbackPrefix?: SyncedPrefixMarker },
	): Promise<void> {
		const idleOk = await this.waitForInFlightPrompt(ledger, 2_500, options?.signal);
		if (options?.signal?.aborted) {
			writer.fail("aborted", "Request aborted by user");
			return;
		}
		if (!idleOk) {
			await this.discardWedgedLedger(ledger);
			writer.fail(
				"error",
				"Previous Antigravity request did not finish in time; session was reset. Please retry.",
			);
			return;
		}

		ledger.lastSelectedModelId = model.id;
		await this.syncSessionModelAndMode(ledger, model, options);
		if (options?.signal?.aborted || writer.isTerminated) {
			if (!writer.isTerminated) {
				writer.fail("aborted", "Request aborted by user");
			}
			return;
		}

		writer.setResponseMetadata({
			responseId: ledger.agySessionId,
			providerThinkingLevel: ledger.appliedThoughtLevel,
		});

		const preloadedTurns = ledger.pendingPreloadedTurns;
		ledger.pendingPreloadedTurns = undefined;
		const outboundPayload = {
			sessionId: ledger.agySessionId,
			prompt: promptBlocks.length > 0 ? promptBlocks : [{ type: "text" as const, text: "Continue." }],
			...(preloadedTurns?.length ? { preloadedTurns } : {}),
		};
		const currentProjection = inspectTrafficOptProjectionState(visibleMessagesBeforeAssistant);
		const isProjectionSynced = currentProjection.projectionDigest === ledger.syncedProjectionDigest;

		const pump: ActiveTurnPump = {
			queue: new AsyncEventQueue<PumpQueueItem>(),
			finished: false,
			cancelledByHoldTimeout: false,
			accountedOutputTokens: 0,
			intermediateStepCount: 0,
			hasSqliteGenTelemetry: false,
			pendingAnnouncedMcpCount: 0,
			emittedMcpCallIds: new Set<string>(),
			deferredMcpOutputs: [],
			autoContinuedTurnCount: 0,
			awaitingUpstreamTelemetry: false,
			lastStepProjectionSynced: isProjectionSynced,
			lastStepUsedSlicePool: false,
			...(stepOptions?.failedFallbackPrefix
				? { failedFallbackPrefix: stepOptions.failedFallbackPrefix }
				: {}),
		};
		await this.captureStepContextBeforeStep(ledger, visibleMessagesBeforeAssistant);
		if (!(await this.startObservedSessionPrompt(ledger, pump, outboundPayload, writer, model, options))) return;

		writer.ensureStarted();

		await this.consumePumpForSingleStep(
			ledger,
			pump,
			visibleMessagesBeforeAssistant,
			writer,
			model,
			options,
		);
	}

	private async handleElicitationRequest(params: AcpElicitationCreateParams) {
		const sid = params.sessionId?.trim() || "";
		if (!sid || !this.ledgersByAgyId.has(sid)) {
			// 未知、空或已退役会话的结构化提问立即取消，绝不越界路由给其他活跃会话 UI（P0-2 / P0-3）
			return { action: "cancel" as const };
		}
		return this.mirrorBroker.handleElicitationRequest(params);
	}

	private async handlePermissionRequest(params: AcpRequestPermissionParams) {
		const sid = params.sessionId?.trim() || "";
		const ledger = sid ? this.ledgersByAgyId.get(sid) : undefined;
		if (!sid || !ledger) {
			// 未知、空或已退役会话的权限请求立即取消，绝不越界路由给当前其他活跃会话的 UI（P0-3）
			return { outcome: { outcome: "cancelled" as const } };
		}
		if (
			this.currentConfig.autoApproveHostMcpTools &&
			ledger &&
			this.isHostMcpPermissionRequest(ledger, params)
		) {
			const allowOption = pickAutoApprovePermissionOption(params.options);
			if (allowOption) {
				return {
					outcome: {
						outcome: "selected" as const,
						optionId: allowOption.optionId,
					},
				};
			}
		}

		const pump = ledger?.activePump;
		const canPrompt = this.activeContext?.hasUI ?? false;
		const result = await this.mirrorBroker.handlePermissionRequest(params);
		const selection = result.outcome;
		const rejected = selection.outcome === "cancelled" || params.options.some(
			(option) => option.optionId === selection.optionId &&
				(option.kind === "reject_once" || option.kind === "reject_always"),
		);
		if (pump && rejected) {
			const title = params.toolCall?.title ?? "Antigravity 工具";
			pump.permissionDeclined = canPrompt
				? `工具未获批准：${title}`
				: `「${title}」需要批准。请在 Pi 交互模式中重试并确认。`;
		}
		return result;
	}

	private async startObservedSessionPrompt(
		ledger: ManagedSessionLedger,
		pump: ActiveTurnPump,
		payload: { sessionId: string; prompt: AcpPromptBlock[]; preloadedTurns?: readonly PreloadedSqliteTurn[] },
		writer: StepStreamWriter,
		model: Model<Api>,
		options?: SimpleStreamOptions,
	): Promise<boolean> {
		const replaced = await options?.onPayload?.(payload, model);
		if (replaced && typeof replaced === "object" && "prompt" in replaced) {
			payload = replaced as typeof payload;
		}
		if (options?.signal?.aborted || writer.isTerminated) {
			if (!writer.isTerminated) writer.fail("aborted", "Request aborted by user");
			return false;
		}
		ledger.activePump = pump;
		const { sessionId, prompt } = payload;
		this.startTrackedSessionPrompt(ledger, pump, { sessionId, prompt });
		updateAntigravityStatusBar(
			this.activeContext,
			this.currentConfig,
			this.getTelemetrySnapshot(ledger.piSessionKey),
		);
		if (options?.onResponse) {
			// 轨迹库可能直到收到 prompt 才出现。本地载荷先暂存到观测结束。
			pump.awaitingUpstreamTelemetry = true;
			await options.onResponse({
				status: 200,
				headers: {
					"x-acp-session-id": ledger.agySessionId,
					"x-acp-projection-synced": pump.lastStepProjectionSynced ? "1" : "0",
					"x-acp-upstream-pending": "1",
				},
			}, model);
		}
		return true;
	}

	private async recordInTurnToolUseProgress(
		ledger: ManagedSessionLedger,
		visibleMessagesBeforeStep: readonly (UserMessage | AssistantMessage | ToolResultMessage)[],
		assistantToolUseMessage: AssistantMessage,
		confirmedStepIdx?: number,
		signal?: AbortSignal,
	): Promise<boolean> {
		let effectiveBefore = visibleMessagesBeforeStep;
		if (ledger.pendingPostCompactRealignment) {
			try {
				const projCtx =
					ledger.uiContext ??
					(this.isContextMatchingPiSession(this.activeContext, ledger.piSessionKey)
						? this.activeContext
						: undefined);
				const projected = projCtx?.sessionManager?.buildSessionProjection?.();
				if (projected?.messages) {
					effectiveBefore = extractVisibleMessages(convertToLlm(projected.messages));
				}
			} catch {
				// 忽略只读投影异常，回退使用 visibleMessagesBeforeStep
			}
		}
		const alreadyIncludesToolUse =
			effectiveBefore.length > 0 &&
			effectiveBefore[effectiveBefore.length - 1] === assistantToolUseMessage;
		const progressed = alreadyIncludesToolUse
			? [...effectiveBefore]
			: [...effectiveBefore, assistantToolUseMessage];
		// 中间 toolUse 步同样按四重正向证据验证落盘边界，防止一次工具调用后 verifiedStepBoundaries 永久断链（P1-1）；
		// 异步校验必须在 writer.finishWithToolUse 推送 stream done 之前完成，杜绝调用方醒来瞬间读到未写入的 inTurnSyncedPrefix
		const boundaryVerified =
			confirmedStepIdx !== undefined &&
			confirmedStepIdx >= 0 &&
			(await this.verifyTurnStepBoundaryEvidence(ledger, confirmedStepIdx, progressed));
		if (signal?.aborted) {
			return false;
		}
		ledger.initialReplayPending = false;
		ledger.pendingPostCompactRealignment = false;
		if (boundaryVerified && confirmedStepIdx !== undefined) {
			this.recordVerifiedStepBoundary(ledger, confirmedStepIdx, progressed);
		}
		const toolCallIds = assistantToolUseMessage.content
			.filter((b): b is Extract<typeof b, { type: "toolCall" }> => b.type === "toolCall")
			.map((b) => b.id);
		ledger.inTurnSyncedPrefix = {
			messageCount: progressed.length,
			transcriptDigest: computeTranscriptDigest(progressed),
			strictDigest: computeStrictCompactionDigest(progressed),
			...(toolCallIds.length > 0 ? { lastAssistantToolCallIds: toolCallIds } : {}),
		};
		return true;
	}

	/**
	 * 只读探测本地 SQLite 是否新落盘了 AGY 原生 `CHECKPOINT`（`step_type = 23`）步骤：
	 * - 仅登记经时间线或当步水位严格证明的 Pi 覆盖前缀下界与严格摘要，绝不将历史旧检查点错绑到全部最新消息；
	 * - 若该模型的实际触发水位显著低于当前有效窗口，按当前账号分桶动态学习并收窄其有效窗口上限。
	 */
	private async syncBackendCheckpointIfDetected(
		ledger: ManagedSessionLedger,
		visibleMessages: readonly (UserMessage | AssistantMessage | ToolResultMessage)[] | undefined,
		model: Model<Api> | undefined,
		currentUsageTokens: number | undefined,
		forceCheck = false,
	): Promise<void> {
		if (!forceCheck && !hasLocalConversationDb(this.currentConfig, ledger.agySessionId)) {
			return;
		}
		const ckptStep = await readLatestSqliteCheckpointStep(
			this.currentConfig,
			ledger.agySessionId,
			ledger.lastObservedCheckpointStepIdx,
		);
		if (!ckptStep || ckptStep.stepIdx <= ledger.lastObservedCheckpointStepIdx) {
			return;
		}
		ledger.lastObservedCheckpointStepIdx = ckptStep.stepIdx;
		ledger.backendCompactedRecently = true;

		if (visibleMessages && visibleMessages.length > 0) {
			const proven = await this.resolveProvenCheckpointCoverage(
				ledger,
				ckptStep.stepIdx,
				ckptStep.stepsAfterCheckpoint,
				visibleMessages,
			);
			if (proven && proven.messageCount > 0) {
				const coveredSlice = visibleMessages.slice(0, proven.messageCount);
				ledger.backendCheckpoint = {
					agySessionId: ledger.agySessionId,
					stepIdx: ckptStep.stepIdx,
					messageCount: coveredSlice.length,
					transcriptDigest: computeTranscriptDigest(coveredSlice),
					strictDigest: computeStrictCompactionDigest(coveredSlice),
					summary: ckptStep.summary,
					provenForAutoCompact: proven.provenForAutoCompact,
					detectedInCurrentStep: proven.usedPathB,
				};
				ledger.syncedPostCheckpointProjectedCount = 0;
			} else {
				// 新检查点已覆盖后端上下文但无法证明其 Pi 消息范围时，作废过时的旧检查点避免后续回退签发
				ledger.backendCheckpoint = undefined;
			}
		} else {
			ledger.backendCheckpoint = undefined;
		}

		const triggerTokens = ckptStep.triggerPromptTokens ?? ledger.peakUsedTokens;
		const isAuthoritative = ckptStep.triggerPromptTokens !== undefined;
		if (model && triggerTokens !== undefined) {
			const learned = learnObservedCheckpointCeiling(
				model.id,
				triggerTokens,
				model.contextWindow,
				isAuthoritative,
				ledger.authFingerprint,
			);
			if (learned !== undefined) {
				if (ledger.authFingerprint === computeAgyAuthStateFingerprint(this.currentConfig)) {
					this.refreshModelContextWindow(model, ledger.authFingerprint);
					const catalogModel = this.resolvePhysicalAgyCatalogModel(model.id);
					if (catalogModel) {
						this.refreshModelContextWindow(catalogModel, ledger.authFingerprint);
					}
				}
				this.persistObservedLimitIfEnabled(model.id, ledger.authFingerprint);
			}
		}

		if (typeof currentUsageTokens === "number" && currentUsageTokens > 0) {
			ledger.peakUsedTokens = currentUsageTokens;
		} else {
			ledger.peakUsedTokens = undefined;
		}

		updateAntigravityStatusBar(
			this.activeContext,
			this.currentConfig,
			this.getTelemetrySnapshot(ledger.piSessionKey),
		);
	}

	private async consumePumpForSingleStep(
		ledger: ManagedSessionLedger,
		pump: ActiveTurnPump,
		visibleMessagesBeforeStep: readonly (UserMessage | AssistantMessage | ToolResultMessage)[],
		writer: StepStreamWriter,
		model: Model<Api>,
		options?: SimpleStreamOptions,
	): Promise<void> {
		const signal = options?.signal;
		let abortedDuringPostCompactRealignment = false;

		const abortCurrentTurnSync = () => {
			if (ledger.pendingPostCompactRealignment) {
				abortedDuringPostCompactRealignment = true;
			}
			this.abortLedgerTurnNonBlocking(ledger);
		};

		try {
			while (!writer.isTerminated) {
			if (signal?.aborted) {
				abortCurrentTurnSync();
				writer.fail("aborted", "Request aborted by user");
				return;
			}

			let item: PumpQueueItem;
			try {
				item = await pump.queue.shift(signal);
			} catch {
				abortCurrentTurnSync();
				writer.fail("aborted", "Request aborted by user");
				return;
			}

			if (item.kind === "acp_update") {
				const update = item.update;
				if (options?.onProviderStreamEvent) {
					await options.onProviderStreamEvent(update, model);
				}

				if (update.sessionUpdate === "agent_thought_chunk") {
					this.mirrorBroker.completePendingCallsImplicitly(ledger.agySessionId);
					if (update.content.type === "text") {
						writer.appendThinkingDelta(update.content.text);
					}
					continue;
				}

				if (update.sessionUpdate === "agent_message_chunk") {
					this.mirrorBroker.completePendingCallsImplicitly(ledger.agySessionId);
					if (update.content.type === "text") {
						const { quotaError, accountError } = writer.appendTextDelta(update.content.text);
						if (quotaError || accountError) {
							this.markAuthReloadRequired(ledger);
							await this.emitUpstreamTelemetryForStep(ledger, pump, model, options, {
								status: quotaError ? 429 : 403,
							});
							abortCurrentTurnSync();
							writer.fail(
								"error",
								quotaError
									? `Antigravity quota exceeded (429): ${quotaError}`
									: `Antigravity account/service error: ${accountError}`,
							);
							return;
						}
					}
					continue;
				}

				if (update.sessionUpdate === "tool_call") {
					const classified = this.mirrorBroker.registerOrUpdateCall(
						ledger.agySessionId,
						update,
					);
					await writer.appendToolCallStreaming(
						{
							id: update.toolCallId,
							name: classified.mirrorToolName,
							arguments: classified.arguments,
						},
						writer.hasEmittedAnyDelta ? 0 : 2,
					);

					// 短窗口合并同一帧并发到达的额外原生 tool_call
					await new Promise((r) => setTimeout(r, 15));
					while (!signal?.aborted) {
						const nextPeek = pump.queue.peek();
						if (
							nextPeek?.kind === "acp_update" &&
							nextPeek.update.sessionUpdate === "tool_call"
						) {
							const extra = (await pump.queue.shift()) as {
								kind: "acp_update";
								update: Extract<AcpSessionUpdatePayload, { sessionUpdate: "tool_call" }>;
							};
							const extraClassified = this.mirrorBroker.registerOrUpdateCall(
								ledger.agySessionId,
								extra.update,
							);
							writer.appendToolCall({
								id: extra.update.toolCallId,
								name: extraClassified.mirrorToolName,
								arguments: extraClassified.arguments,
							});
						} else {
							break;
						}
					}

					if (signal?.aborted) {
						abortCurrentTurnSync();
						writer.fail("aborted", "Request aborted by user");
						return;
					}

					const mirrorUsage = await this.buildIntermediateStepUsage(
						ledger,
						pump,
						writer,
						visibleMessagesBeforeStep,
						model,
					);
					await this.emitUpstreamTelemetryForStep(ledger, pump, model, options, {
						status: 200,
					});
					const mirrorMsg = writer.prepareToolUseMessage(mirrorUsage);
					const committed = await this.recordInTurnToolUseProgress(
						ledger,
						visibleMessagesBeforeStep,
						mirrorMsg,
						pump.confirmedSqliteStepIdx,
						signal,
					);
					if (!committed) {
						abortCurrentTurnSync();
						writer.fail("aborted", "Request aborted by user");
						return;
					}
					writer.finishWithToolUse(mirrorUsage);
					return;
				}

				continue;
			}

			if (item.kind === "mcp_parked") {
				pump.emittedMcpCallIds.add(item.call.callId);
				await writer.appendToolCallStreaming(
					{
						id: item.call.callId,
						name: item.call.toolName,
						arguments: item.call.arguments,
					},
					writer.hasEmittedAnyDelta ? 0 : 2,
				);

				// 聚合同一推理步并发触发的其余 MCP 工具调用（若已有 ACP 前置宣告仍在 loopback 传输途中则短窗口收齐）
				const batchDeadline = Date.now() + 180;
				while (!signal?.aborted) {
					if (pump.queue.peek()?.kind === "mcp_parked") {
						const nextItem = (await pump.queue.shift()) as {
							kind: "mcp_parked";
							call: ParkedToolCall;
						};
						pump.emittedMcpCallIds.add(nextItem.call.callId);
						writer.appendToolCall({
							id: nextItem.call.callId,
							name: nextItem.call.toolName,
							arguments: nextItem.call.arguments,
						});
						continue;
					}

					const waitWindowMs = 10;
					if (pump.pendingAnnouncedMcpCount <= 0) {
						// 无额外已宣告在途请求时严格仅做 1 次 10ms 微批探测即收口
						await new Promise((r) => setTimeout(r, waitWindowMs));
						while (pump.queue.peek()?.kind === "mcp_parked") {
							const nextItem = (await pump.queue.shift()) as {
								kind: "mcp_parked";
								call: ParkedToolCall;
							};
							pump.emittedMcpCallIds.add(nextItem.call.callId);
							writer.appendToolCall({
								id: nextItem.call.callId,
								name: nextItem.call.toolName,
								arguments: nextItem.call.arguments,
							});
						}
						break;
					}

					if (Date.now() >= batchDeadline) {
						pump.pendingAnnouncedMcpCount = 0;
						break;
					}
					await new Promise((r) => setTimeout(r, waitWindowMs));
				}

				if (signal?.aborted) {
					abortCurrentTurnSync();
					writer.fail("aborted", "Request aborted by user");
					return;
				}

				const mcpUsage = await this.buildIntermediateStepUsage(
					ledger,
					pump,
					writer,
					visibleMessagesBeforeStep,
					model,
				);
				await this.emitUpstreamTelemetryForStep(ledger, pump, model, options, {
					status: 200,
				});
				const mcpMsg = writer.prepareToolUseMessage(mcpUsage);
				const committed = await this.recordInTurnToolUseProgress(
					ledger,
					visibleMessagesBeforeStep,
					mcpMsg,
					pump.confirmedSqliteStepIdx,
					signal,
				);
				if (!committed) {
					abortCurrentTurnSync();
					writer.fail("aborted", "Request aborted by user");
					return;
				}
				writer.finishWithToolUse(mcpUsage);
				return;
			}

			if (item.kind === "prompt_done") {
				this.mirrorBroker.completePendingCallsImplicitly(ledger.agySessionId);

				if (ledger.windowSize !== undefined) {
					if (recordObservedContextWindow(model.id, ledger.windowSize, ledger.authFingerprint)) {
						this.persistObservedLimitIfEnabled(model.id, ledger.authFingerprint);
					}
					if (ledger.authFingerprint === computeAgyAuthStateFingerprint(this.currentConfig)) {
						this.refreshModelContextWindow(model, ledger.authFingerprint, ledger.windowSize);
					}
				}

				if (item.response.stopReason === "cancelled") {
					if (!signal?.aborted) {
						await this.emitUpstreamTelemetryForStep(ledger, pump, model, options, { status: 499 });
					}
					ledger.activePump = undefined;
					writer.fail("aborted", "Request aborted");
					return;
				}
				if (item.response.stopReason === "refusal") {
					await this.emitUpstreamTelemetryForStep(ledger, pump, model, options, {
						status: 400,
					});
					ledger.activePump = undefined;
					writer.fail("error", "Model refused the request");
					return;
				}

				if (pump.permissionDeclined && !writer.message.content.some((b) => b.type === "text" && b.text.trim())) {
					await this.emitUpstreamTelemetryForStep(ledger, pump, model, options, { status: 403 });
					ledger.activePump = undefined;
					writer.fail("error", pump.permissionDeclined);
					return;
				}

				// 当单次连续工具循环触及 agy 单轮最大生成次数限制（max_turn_requests）时，在同一热会话上自动无感续接
				if (
					ledger.toolMode === "pi-tools" &&
					item.response.stopReason === "max_turn_requests" &&
					!signal?.aborted &&
					pump.autoContinuedTurnCount < MAX_AUTO_CONTINUED_TURN_REQUESTS
				) {
					// 先结算当前请求。后续请求缺少快照时只回退其自身的本地载荷。
					await this.emitUpstreamTelemetryForStep(ledger, pump, model, options, { status: 200 });
					if (signal?.aborted || writer.isTerminated) return;
					pump.autoContinuedTurnCount++;
					pump.lastStepUsedSlicePool = false;
					const started = await this.startObservedSessionPrompt(ledger, pump, {
						sessionId: ledger.agySessionId,
						prompt: [{ type: "text", text: "Continue from where you left off." }],
					}, writer, model, options);
					if (!started) return;
					continue;
				}

				ledger.activePump = undefined;

				if (
					item.response.stopReason === "max_turn_requests" &&
					!writer.message.content.some((b) => b.type === "text" && b.text.trim().length > 0)
				) {
					writer.appendTextDelta(
						"[Reached maximum consecutive steps for this turn. Send a message to continue.]",
					);
				}

				const calibratedUsage = await this.buildFinalStepUsage(
					ledger,
					pump,
					writer,
					item.response.usage,
					visibleMessagesBeforeStep,
					model,
				);
				await this.emitUpstreamTelemetryForStep(ledger, pump, model, options, {
					status: 200,
				});
				if (
					pump.confirmedSqliteStepIdx !== undefined &&
					pump.confirmedSqliteStepIdx >= 0 &&
					writer.message.stopReason !== "error" &&
					writer.message.stopReason !== "aborted" &&
					writer.message.stopReason !== "toolUse"
				) {
					const fullTurnForVerify =
						visibleMessagesBeforeStep.length > 0 &&
						visibleMessagesBeforeStep[visibleMessagesBeforeStep.length - 1] === writer.message
							? visibleMessagesBeforeStep
							: [...visibleMessagesBeforeStep, writer.message];
					if (
						await this.verifyTurnStepBoundaryEvidence(
							ledger,
							pump.confirmedSqliteStepIdx,
							fullTurnForVerify,
						)
					) {
						pump.verifiedStepBoundaryIdx = pump.confirmedSqliteStepIdx;
					}
				}
				const { quotaError, accountError } = writer.finishTurn(
					item.response.stopReason,
					calibratedUsage,
				);
				if (quotaError || accountError) {
					this.markAuthReloadRequired(ledger);
					writer.fail(
						"error",
						quotaError
							? `Antigravity quota exceeded (429): ${quotaError}`
							: `Antigravity account/service error: ${accountError}`,
					);
				}
				return;
			}

			if (item.kind === "prompt_error") {
				const errMsg =
					item.error instanceof Error ? item.error.message : String(item.error);
				const quotaOrAuth = isQuotaOrAuthError(item.error);
				if (quotaOrAuth) {
					this.markAuthReloadRequired(ledger);
				}
				const statusMatch = /\b([45]\d\d)\b/.exec(errMsg);
				if (!signal?.aborted) {
					await this.emitUpstreamTelemetryForStep(ledger, pump, model, options, {
						status: statusMatch ? Number(statusMatch[1]) : isQuotaErrorMessage(errMsg) ? 429 : 500,
					});
				}
				this.mirrorBroker.abortSessionCalls(ledger.agySessionId, "ACP prompt error");
				ledger.activePump = undefined;
				const formattedErrMsg =
					isQuotaErrorMessage(errMsg) && !/quota\s+exceeded/i.test(errMsg)
						? `Antigravity quota exceeded (429): ${errMsg}`
						: errMsg;
				writer.fail(signal?.aborted ? "aborted" : "error", formattedErrMsg);
				return;
			}
			}
		} finally {
			// 在 writer.finishTurn / writer.fail 的同一同步帧内立即收口 syncedMessageCount / syncedStrictDigest，
			// 避免调用方 await stream.result() 醒来触发 turn_end 或 session_before_compact 时读到滞后一微任务的旧同步边界。
			if (
				!abortedDuringPostCompactRealignment &&
				!ledger.activePump &&
				ledger.parkedCalls.size === 0 &&
				writer.isTerminated &&
				writer.message.stopReason !== "toolUse"
			) {
				this.recordSyncedTranscript(
					ledger,
					visibleMessagesBeforeStep,
					writer.message,
					pump.verifiedStepBoundaryIdx,
					pump.failedFallbackPrefix,
				);
			}
		}
	}

	/**
	 * 工具边界切入（延迟大图、steer、动态重载）触发 `session/cancel` 并等待前序在途请求收敛后，
	 * 若 `agy` 已在 20ms 落盘窗口内抢跑发起了 1 次被取消的上游生成，提前按其自身真实快照独立结算并推进水位，
	 * 防止随后的切入多模态请求因 `newGenCount > 1` 而把新大图误重计到前序被取消代次中。
	 */
	private async flushCutInCancelledUpstreamTelemetry(
		ledger: ManagedSessionLedger,
		model: Model<Api>,
		options: SimpleStreamOptions | undefined,
	): Promise<void> {
		if (!options?.onResponse || !hasLocalConversationDb(this.currentConfig, ledger.agySessionId)) return;
		const query = await readSqliteUpstreamRequestsSince(
			this.currentConfig,
			ledger.agySessionId,
			ledger.lastReportedUpstreamGenIdx,
			[],
		);
		ledger.lastReportedUpstreamGenIdx = query.maxGenIdx;
		await this.emitUpstreamSnapshots(query.snapshots, 499, {
			"x-acp-session-id": ledger.agySessionId,
			"x-acp-upstream-detached": "1",
		}, model, options.onResponse);
	}

	private async emitUpstreamSnapshots(
		snapshots: readonly SqliteUpstreamRequestSnapshot[],
		status: number,
		headers: Record<string, string>,
		model: Model<Api>,
		onResponse: NonNullable<SimpleStreamOptions["onResponse"]>,
	): Promise<void> {
		for (const [index, snapshot] of snapshots.entries()) {
			const isLast = index === snapshots.length - 1;
			await onResponse({
				status: isLast ? status : 200,
				headers: {
					...headers,
					"x-acp-transport": "acp-upstream",
					"x-acp-model-id": model.id,
					"x-acp-upstream-snapshot": JSON.stringify(snapshot),
					...(!isLast ? { "x-acp-upstream-intermediate": "1" } : {}),
				},
			}, model);
		}
	}

	/**
	 * 在当前推理步完成后，从只读 SQLite `gen_metadata` 提取 `agy` 实际发往远端云端的全量请求分类统计并通过 `options.onResponse` 上报。
	 * - 若本步产生了新上游生成：发射 `x-acp-transport: acp-upstream` 携带精确全量统计与图片清单；
	 * - 若本步仅复用同一次生成的顺序工具切片（未新发外网请求）：发射 `x-acp-transport: acp-upstream-reused` 防止重复计费；
	 * - 若本地库不可用或无快照且曾通告 `x-acp-upstream-pending: 1`：发射 `x-acp-transport: acp-upstream-unavailable` 让观测扩展平滑回退至本地载荷计量。
	 */
	private async emitUpstreamTelemetryForStep(
		ledger: ManagedSessionLedger,
		pump: ActiveTurnPump,
		model: Model<Api>,
		options: SimpleStreamOptions | undefined,
		params: { status: number },
	): Promise<void> {
		if (!options?.onResponse) return;
		const wasAwaiting = pump.awaitingUpstreamTelemetry;
		pump.awaitingUpstreamTelemetry = false;

		const hasDb = hasLocalConversationDb(this.currentConfig, ledger.agySessionId);
		if (!hasDb && !wasAwaiting) {
			return;
		}

		const projectionHeader = pump.lastStepProjectionSynced ? "1" : "0";
		const retryDelays = pump.lastStepUsedSlicePool
			? []
			: pump.hasSqliteGenTelemetry
				? [15]
				: [20, 40];
		const lastGenIdx = ledger.lastReportedUpstreamGenIdx;
		const query = hasDb
			? await readSqliteUpstreamRequestsSince(this.currentConfig, ledger.agySessionId, lastGenIdx, retryDelays)
			: { maxGenIdx: lastGenIdx, snapshots: [] };
		ledger.lastReportedUpstreamGenIdx = query.maxGenIdx;

		if (query.snapshots.length > 0) {
			await this.emitUpstreamSnapshots(query.snapshots, params.status, {
				"x-acp-session-id": ledger.agySessionId,
				"x-acp-projection-synced": projectionHeader,
			}, model, options.onResponse);
			return;
		}

		if (query.maxGenIdx === lastGenIdx && pump.lastStepUsedSlicePool) {
			await options.onResponse(
				{
					status: params.status,
					headers: {
						"x-acp-session-id": ledger.agySessionId,
						"x-acp-transport": "acp-upstream-reused",
						"x-acp-projection-synced": projectionHeader,
					},
				},
				model,
			);
			return;
		}

		if (wasAwaiting) {
			await options.onResponse(
				{
					status: params.status,
					headers: {
						"x-acp-session-id": ledger.agySessionId,
						"x-acp-transport": "acp-upstream-unavailable",
						"x-acp-projection-synced": projectionHeader,
					},
				},
				model,
			);
		}
	}

	private drainPendingSlicePool(ledger: ManagedSessionLedger): {
		input: number;
		cacheRead: number;
		cacheWrite: number;
		output: number;
		windowTotal: number;
	} {
		const pool = ledger.pendingGenSlicePool;
		ledger.pendingGenSlicePool = undefined;
		if (!pool) {
			return { input: 0, cacheRead: 0, cacheWrite: 0, output: 0, windowTotal: 0 };
		}
		return {
			input: pool.input,
			cacheRead: pool.cacheRead,
			cacheWrite: pool.cacheWrite,
			output: pool.output,
			windowTotal: pool.windowTotal,
		};
	}

	/**
	 * 为多步工具调用循环中的单个中间 `toolUse` 步构建精确归因 `Usage`：
	 * 1. 优先从会话只读 SQLite `steps.metadata` 与 `step_payload`（`step_type = 15`）提取当前最新一次生成的上游明细与工具总数（非切片路径带短 WAL 重试，避免大 WAL 锁竞争误落回退）；
	 * 2. 若单次模型生成包含多个顺序执行的工具调用，按整数守恒池向后续子步预留等比例切片（单切片 `<= 1000`、总预留控制 `<= 1000`），保持缓存命中率稳定、累计守恒且降低对 Pi `cache-stats` 的干扰；
	 * 3. 在无本地库的环境下仅依据真实观测到的上游命中率（含 `0%` 未命中）平滑回退，绝不凭空伪造命中率。
	 */
	private async buildIntermediateStepUsage(
		ledger: ManagedSessionLedger,
		pump: ActiveTurnPump,
		writer: StepStreamWriter,
		visibleMessagesBeforeStep?: readonly (UserMessage | AssistantMessage | ToolResultMessage)[],
		model?: Model<Api>,
	): Promise<Usage> {
		const hasPendingSlices =
			ledger.pendingGenSlicePool !== undefined &&
			ledger.pendingGenSlicePool.remainingSlices > 0;
		const dbGens = hasPendingSlices
			? await readSqliteGenerationUsagesSince(
					this.currentConfig,
					ledger.agySessionId,
					ledger.lastConsumedStepIdx,
				)
			: await readSqliteGenerationUsagesSinceWithRetry(
					this.currentConfig,
					ledger.agySessionId,
					ledger.lastConsumedStepIdx,
					[20, 40, 80],
				);

		const liveWindowUsed =
			typeof ledger.usedTokens === "number" && ledger.usedTokens > 0
				? Math.floor(ledger.usedTokens)
				: 0;

		if (dbGens.length > 0) {
			// 新生成已落盘，丢弃上一生成未耗尽的旧切片池，绝不跨生成混算污染当次缓存命中率
			ledger.pendingGenSlicePool = undefined;
			pump.hasSqliteGenTelemetry = true;
			pump.intermediateStepCount++;
			if (liveWindowUsed > 0) {
				pump.lastAccountedWindowUsed = liveWindowUsed;
			}

			// 始终以最新一条真实生成作为本步归因，避免多行叠加混算导致虚假均值命中率
			const lastGen = dbGens[dbGens.length - 1];
			ledger.lastConsumedStepIdx = lastGen.stepIdx;
			pump.confirmedSqliteStepIdx = lastGen.stepIdx;

			const genInput = lastGen.inputTokens;
			const genOutput = lastGen.outputTokens;
			const genCacheWrite = lastGen.cacheWriteTokens;
			const genCacheRead = lastGen.cacheReadTokens;
			const hasThought = lastGen.thoughtTokens !== undefined;
			const thoughtSum = lastGen.thoughtTokens ?? 0;

			const genPromptSum = genInput + genCacheRead + genCacheWrite;
			if (genPromptSum > 0) {
				ledger.lastObservedCacheRatio = Math.min(1, Math.max(0, genCacheRead / genPromptSum));
			}

			// 优先采用本地 SQLite 单次生成精确总量（input + cacheRead + cacheWrite + output），避免被异步乱序到达的旧 usage_update 污染
			const latestGenWindowTotal = genPromptSum + genOutput;
			const effectiveWindow = latestGenWindowTotal > 0 ? latestGenWindowTotal : liveWindowUsed;
			pump.accountedOutputTokens += genOutput;
			ledger.cachedPrefixTokens = effectiveWindow;
			if (effectiveWindow > 0) {
				ledger.usedTokens = effectiveWindow;
				ledger.peakUsedTokens = Math.max(ledger.peakUsedTokens ?? 0, effectiveWindow);
			}
			await this.syncBackendCheckpointIfDetected(
				ledger,
				visibleMessagesBeforeStep,
				model,
				effectiveWindow,
			);

			const emittedToolCount = Math.max(
				1,
				writer.message.content.filter((b) => b.type === "toolCall").length,
			);
			const plannedTools = lastGen.plannedToolCalls ?? 1;
			const remainingSlices = Math.max(0, plannedTools - emittedToolCount);

			if (remainingSlices > 0 && genPromptSum >= (remainingSlices + 1) * 20) {
				// 尽量将全部预留切片总扣减控制在 <= 1000（低于 Pi cache-stats 的 1024 噪声门限），
				// 且单切片保持在 [100, 1000] 内兼顾状态栏显示精度与不自触发假未命中告警
				const targetPerSlice = Math.min(
					1_000,
					Math.max(100, Math.floor(1_000 / remainingSlices)),
				);
				const sliceBudget = Math.min(
					targetPerSlice,
					Math.floor(genPromptSum / (remainingSlices + 1)),
				);
				const ratioCr = genPromptSum > 0 ? genCacheRead / genPromptSum : 0;
				const ratioCw = genPromptSum > 0 ? genCacheWrite / genPromptSum : 0;
				const perCr = Math.round(sliceBudget * ratioCr);
				const perCw = Math.min(sliceBudget - perCr, Math.round(sliceBudget * ratioCw));
				const perIn = Math.max(0, sliceBudget - perCr - perCw);

				const resCr = Math.min(genCacheRead, remainingSlices * perCr);
				const resCw = Math.min(genCacheWrite, remainingSlices * perCw);
				const resIn = Math.min(genInput, remainingSlices * perIn);
				// 严格保证第 1 步 output >= reasoning，仅在扣除思考 Token 仍有余量时才向后续切片预留 output
				const minStepOut = Math.max(1, hasThought ? thoughtSum : 1);
				const resOut = Math.min(remainingSlices, Math.max(0, genOutput - minStepOut));

				ledger.pendingGenSlicePool = {
					remainingSlices,
					input: resIn,
					cacheRead: resCr,
					cacheWrite: resCw,
					output: resOut,
					windowTotal: effectiveWindow,
				};

				const stepOut = Math.max(1, genOutput - resOut);
				return {
					input: genInput - resIn,
					output: stepOut,
					cacheRead: genCacheRead - resCr,
					cacheWrite: genCacheWrite - resCw,
					reasoning: hasThought ? Math.min(stepOut, thoughtSum) : undefined,
					totalTokens: effectiveWindow,
					cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
				};
			}

			const finalStepOut = Math.max(1, genOutput);
			return {
				input: genInput,
				output: finalStepOut,
				cacheRead: genCacheRead,
				cacheWrite: genCacheWrite,
				reasoning: hasThought ? Math.min(finalStepOut, thoughtSum) : undefined,
				totalTokens: effectiveWindow,
				cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
			};
		}

		// 同一次模型生成拆出第 2..N 个工具调用：优先从整数守恒池弹出等比例切片，保持命中率稳定显示且累计值 100% 守恒
		if (
			pump.hasSqliteGenTelemetry ||
			(liveWindowUsed > 0 && pump.lastAccountedWindowUsed === liveWindowUsed)
		) {
			pump.lastStepUsedSlicePool = true;
			const pool = ledger.pendingGenSlicePool;
			if (pool && pool.remainingSlices > 0) {
				const k = pool.remainingSlices;
				const takeIn = Math.round(pool.input / k);
				const takeCr = Math.round(pool.cacheRead / k);
				const takeCw = Math.round(pool.cacheWrite / k);
				const takeOut = Math.round(pool.output / k);
				pool.input -= takeIn;
				pool.cacheRead -= takeCr;
				pool.cacheWrite -= takeCw;
				pool.output -= takeOut;
				pool.remainingSlices -= 1;
				const win = pool.windowTotal > 0 ? pool.windowTotal : liveWindowUsed;
				if (pool.remainingSlices <= 0) {
					ledger.pendingGenSlicePool = undefined;
				}
				return {
					input: takeIn,
					output: takeOut,
					cacheRead: takeCr,
					cacheWrite: takeCw,
					totalTokens: win,
					cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
				};
			}

			// 切片池耗尽或无本地库回退路径下的同次生成拆分步：若会话已有真实缓存观测值（含 0%），返回极小整数比例样本维持 UI 显示稳定
			if (ledger.lastObservedCacheRatio !== undefined) {
				const win = liveWindowUsed > 0 ? liveWindowUsed : ledger.cachedPrefixTokens;
				const cr =
					ledger.lastObservedCacheRatio > 0
						? Math.max(1, Math.min(100, Math.round(100 * ledger.lastObservedCacheRatio)))
						: 0;
				return {
					input: 100 - cr,
					output: 0,
					cacheRead: cr,
					cacheWrite: 0,
					totalTokens: win,
					cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
				};
			}

			return createZeroUsage();
		}

		pump.intermediateStepCount++;
		if (liveWindowUsed > 0) {
			pump.lastAccountedWindowUsed = liveWindowUsed;
		}

		const output = Math.max(1, Math.round(writer.estimatedOutputTokens));
		const thought =
			writer.estimatedThoughtTokens > 0
				? Math.min(output, Math.round(writer.estimatedThoughtTokens))
				: undefined;
		pump.accountedOutputTokens += output;

		if (liveWindowUsed === 0 && ledger.cachedPrefixTokens === 0) {
			return {
				input: 0,
				output,
				cacheRead: 0,
				cacheWrite: 0,
				reasoning: thought,
				totalTokens: output,
				cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
			};
		}

		const prevCachedPrefix = ledger.cachedPrefixTokens;
		const stepTotal = Math.max(output + 1, liveWindowUsed || prevCachedPrefix + output);
		const promptTokens = Math.max(1, stepTotal - output);
		// 仅依据已真实观测到的上游缓存命中率折算（含 0% 未命中）；尚未获得任何上游缓存遥测时绝不硬编码伪造命中率
		const cacheRead =
			ledger.lastObservedCacheRatio !== undefined
				? Math.min(promptTokens, Math.round(promptTokens * ledger.lastObservedCacheRatio))
				: 0;
		const input = Math.max(0, promptTokens - cacheRead);
		const totalTokens = input + cacheRead + output;
		ledger.cachedPrefixTokens = Math.max(prevCachedPrefix, totalTokens);

		return {
			input,
			output,
			cacheRead,
			cacheWrite: 0,
			reasoning: thought,
			totalTokens,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
		};
	}

	/**
	 * 为最终 `stop` 步校准 `Usage`：
	 * 1. 优先读取本地 SQLite `steps.metadata` 中末步真实生成明细（精确匹配上游单步命中率与真实 `output`，含 `0%` 未命中且不混入跨生成旧切片）；
	 * 2. 回退路径下：单步轮次或无 SQLite 环境才从 `acpUsage` 更新观测比率，多步 SQLite WAL 延迟回退时保留精确单步观测比率且绝不将整轮累计 `output` 余量倒灌至最后一条消息。
	 */
	private async buildFinalStepUsage(
		ledger: ManagedSessionLedger,
		pump: ActiveTurnPump,
		writer: StepStreamWriter,
		acpUsage?: AcpPromptUsage,
		visibleMessagesBeforeStep?: readonly (UserMessage | AssistantMessage | ToolResultMessage)[],
		model?: Model<Api>,
	): Promise<Usage> {
		const raw = convertAcpUsageToPiUsage(acpUsage);
		const rawPromptTotal = raw.input + raw.cacheRead + raw.cacheWrite;

		const liveWindowUsed =
			typeof ledger.usedTokens === "number" && ledger.usedTokens > 0
				? Math.floor(ledger.usedTokens)
				: undefined;

		const dbGens = await readSqliteGenerationUsagesSinceWithRetry(
			this.currentConfig,
			ledger.agySessionId,
			ledger.lastConsumedStepIdx,
		);

		if (dbGens.length > 0) {
			// 新生成已落盘，丢弃上一生成未耗尽的旧切片池并取最新一条真实生成，确保末步命中率与输出 100% 纯净
			ledger.pendingGenSlicePool = undefined;
			pump.hasSqliteGenTelemetry = true;
			const lastGen = dbGens[dbGens.length - 1];
			ledger.lastConsumedStepIdx = lastGen.stepIdx;
			pump.confirmedSqliteStepIdx = lastGen.stepIdx;

			const promptSum =
				lastGen.inputTokens + lastGen.cacheReadTokens + lastGen.cacheWriteTokens;
			if (promptSum > 0) {
				ledger.lastObservedCacheRatio = Math.min(
					1,
					Math.max(0, lastGen.cacheReadTokens / promptSum),
				);
			}
			const latestGenWindowTotal = promptSum + lastGen.outputTokens;
			const effectiveWindow =
				latestGenWindowTotal > 0 ? latestGenWindowTotal : (liveWindowUsed ?? 0);
			ledger.cachedPrefixTokens = effectiveWindow;
			if (effectiveWindow > 0) {
				ledger.usedTokens = effectiveWindow;
				ledger.peakUsedTokens = Math.max(ledger.peakUsedTokens ?? 0, effectiveWindow);
			}
			await this.syncBackendCheckpointIfDetected(
				ledger,
				visibleMessagesBeforeStep,
				model,
				effectiveWindow,
			);

			const hasThought = lastGen.thoughtTokens !== undefined;
			return {
				input: lastGen.inputTokens,
				output: lastGen.outputTokens,
				cacheRead: lastGen.cacheReadTokens,
				cacheWrite: lastGen.cacheWriteTokens,
				reasoning: hasThought
					? Math.min(lastGen.outputTokens, lastGen.thoughtTokens!)
					: undefined,
				totalTokens: effectiveWindow,
				cost: raw.cost,
			};
		}

		if (pump.hasSqliteGenTelemetry) {
			const carry = this.drainPendingSlicePool(ledger);
			if (carry.input + carry.cacheRead + carry.cacheWrite + carry.output > 0) {
				return {
					input: carry.input,
					output: carry.output,
					cacheRead: carry.cacheRead,
					cacheWrite: carry.cacheWrite,
					totalTokens: carry.windowTotal > 0 ? carry.windowTotal : (liveWindowUsed ?? 0),
					cost: raw.cost,
				};
			}
			// 若末步 SQLite WAL 延迟落盘或遇到锁冲突导致 dbGens 为空，回退至下方末步估算与缓存命中率对齐，
			// 绝不直接返回全零 Usage 导致末步 output 与状态栏缓存命中率消失。
			if (
				writer.estimatedOutputTokens === 0 &&
				raw.output === 0 &&
				ledger.lastObservedCacheRatio === undefined
			) {
				return createZeroUsage();
			}
		}

		// 仅在单步轮次或无 SQLite 遥测时才从整轮汇总 acpUsage 更新观测比率（含 0%），避免多步累计均值污染 SQLite 单步基准
		if (
			rawPromptTotal > 0 &&
			(pump.intermediateStepCount === 0 || !pump.hasSqliteGenTelemetry)
		) {
			ledger.lastObservedCacheRatio = Math.min(1, Math.max(0, raw.cacheRead / rawPromptTotal));
		}

		const cacheRatio = ledger.lastObservedCacheRatio ?? 0;

		// 情况 A：单步无中间工具调用
		if (pump.intermediateStepCount === 0) {
			const effectiveOutput =
				raw.output > 0 ? raw.output : Math.max(0, Math.round(writer.estimatedOutputTokens));
			if (liveWindowUsed !== undefined && raw.totalTokens > liveWindowUsed * 1.05) {
				const cappedOutput = Math.min(effectiveOutput, liveWindowUsed);
				const promptBudget = Math.max(0, liveWindowUsed - cappedOutput);
				const cacheRead = Math.min(promptBudget, Math.round(promptBudget * cacheRatio));
				const input = Math.max(0, promptBudget - cacheRead);
				ledger.cachedPrefixTokens = liveWindowUsed;
				return {
					input,
					output: cappedOutput,
					cacheRead,
					cacheWrite: 0,
					reasoning: raw.reasoning !== undefined ? Math.min(raw.reasoning, cappedOutput) : undefined,
					totalTokens: input + cacheRead + cappedOutput,
					cost: raw.cost,
				};
			}

			const finalSingle: Usage =
				raw.output === effectiveOutput
					? raw
					: {
							...raw,
							output: effectiveOutput,
							totalTokens: rawPromptTotal + effectiveOutput,
						};
			ledger.cachedPrefixTokens = liveWindowUsed ?? finalSingle.totalTokens;
			return finalSingle;
		}

		// 情况 B：无本地库时的多步终态回退，仅按末步自身估算输出记账，不倒灌整轮累计余量
		const estOut = Math.round(writer.estimatedOutputTokens);
		const output =
			raw.output > 0
				? Math.min(raw.output, Math.max(estOut > 0 ? 1 : 0, estOut))
				: Math.max(estOut > 0 ? 1 : 0, estOut);
		const thought =
			writer.estimatedThoughtTokens > 0
				? Math.min(output, Math.round(writer.estimatedThoughtTokens))
				: undefined;

		const targetTotal =
			liveWindowUsed !== undefined
				? Math.max(output, liveWindowUsed)
				: Math.max(ledger.cachedPrefixTokens, output);
		const promptTokens = Math.max(0, targetTotal - output);
		const cacheRead = Math.min(promptTokens, Math.round(promptTokens * cacheRatio));
		const input = Math.max(0, promptTokens - cacheRead);
		const totalTokens = input + cacheRead + output;
		ledger.cachedPrefixTokens = totalTokens;

		return {
			input,
			output,
			cacheRead,
			cacheWrite: 0,
			reasoning: thought,
			totalTokens,
			cost: raw.cost,
		};
	}

	private recordSyncedTranscript(
		ledger: ManagedSessionLedger,
		priorMessages: readonly (UserMessage | AssistantMessage | ToolResultMessage)[],
		finalAssistantMessage: AssistantMessage,
		confirmedStepIdx?: number,
		failedFallbackPrefix?: SyncedPrefixMarker,
	): void {
		// 中间 toolUse 步的同步进度已由 recordInTurnToolUseProgress 单独维护；
		// 即使在 finishWithToolUse 后毫秒级收到 Esc 中断清空了 activePump/parkedCalls，也绝不能把 toolUse 误记为完结轮次并抹掉 failedTurnSyncedPrefix。
		if (finalAssistantMessage.stopReason === "toolUse") {
			return;
		}
		if (
			finalAssistantMessage.stopReason === "error" ||
			finalAssistantMessage.stopReason === "aborted"
		) {
			// 若本步执行期间发生过工具循环中途压缩，priorMessages 仍为压缩前旧数组，绝不能拿旧坐标覆盖已重对齐的新前缀；
			// 若本步为延迟大输出切入、剥离工具补发或失败前缀重发，失败/中断时保留切入前已确认前缀（含 lastAssistantToolCallIds），杜绝重试丢工具结果（P1-2）。
			if (ledger.pendingPostCompactRealignment) {
				ledger.failedTurnSyncedPrefix = ledger.inTurnSyncedPrefix;
			} else if (failedFallbackPrefix) {
				ledger.failedTurnSyncedPrefix = failedFallbackPrefix;
			} else if (!ledger.initialReplayPending && priorMessages.length > 0) {
				const existingInTurn = ledger.inTurnSyncedPrefix;
				if (!existingInTurn || priorMessages.length >= existingInTurn.messageCount) {
					ledger.failedTurnSyncedPrefix = {
						messageCount: priorMessages.length,
						transcriptDigest: computeTranscriptDigest(priorMessages),
						strictDigest: computeStrictCompactionDigest(priorMessages),
					};
				} else {
					ledger.failedTurnSyncedPrefix = existingInTurn;
				}
			}
			ledger.inTurnSyncedPrefix = undefined;
			ledger.pendingPostCompactRealignment = false;
			return;
		}
		let effectivePrior = priorMessages;
		if (ledger.pendingPostCompactRealignment) {
			try {
				const projCtx =
					ledger.uiContext ??
					(this.isContextMatchingPiSession(this.activeContext, ledger.piSessionKey)
						? this.activeContext
						: undefined);
				const projected = projCtx?.sessionManager?.buildSessionProjection?.();
				if (projected?.messages) {
					effectivePrior = extractVisibleMessages(convertToLlm(projected.messages));
				}
			} catch {
				// 忽略只读投影异常，回退使用 priorMessages
			}
		}
		const alreadyIncludesFinal =
			effectivePrior.length > 0 &&
			effectivePrior[effectivePrior.length - 1] === finalAssistantMessage;
		const full = alreadyIncludesFinal
			? [...effectivePrior]
			: [...effectivePrior, finalAssistantMessage];
		ledger.initialReplayPending = false;
		ledger.syncedMessageCount = full.length;
		ledger.syncedTranscriptDigest = computeTranscriptDigest(full);
		ledger.syncedStrictDigest = computeStrictCompactionDigest(full);
		// 仅使用本轮真实从 SQLite 确认的新落盘步号建立单调边界，绝不复用滞后的 ledger.lastConsumedStepIdx（P0-1）
		if (confirmedStepIdx !== undefined && confirmedStepIdx >= 0) {
			this.recordVerifiedStepBoundary(ledger, confirmedStepIdx, full);
		}
		ledger.inTurnSyncedPrefix = undefined;
		ledger.failedTurnSyncedPrefix = undefined;
		ledger.pendingPostCompactRealignment = false;
		ledger.authReloadPending = false;
	}

	/** 执行用完即关的无状态单轮辅助请求（用于 `/compact` 摘要等，绝不修改系统提示词且不干扰主会话） */
	private async runEphemeralAuxiliaryTurn(
		writer: StepStreamWriter,
		model: Model<Api>,
		context: TranscriptContext,
		options?: SimpleStreamOptions,
	): Promise<void> {
		const cwd = this.activeContext?.cwd ?? process.cwd();
		const conn = await this.processManager.acquire(
			this.currentConfig,
			{
				userAgentName: undefined,
				disableBuiltinTools: true,
				excludeDefaultComponents: true,
				inheritCustomizations: false,
				inheritMcp: false,
				mountedPluginPaths: [],
				includeDefaultCustomizations: false,
			},
			options?.signal,
		);

		const visible = extractVisibleMessages(context.messages);
		const auxInstructions = extractAuxiliaryTaskInstructions(context);
		const auxPlan = buildFreshReplayPlan({
			visibleMessages: visible,
			workspaceContextBlock: auxInstructions
				? `<task_instructions>\n${auxInstructions}\n</task_instructions>`
				: undefined,
			maxContextWindowTokens: model.contextWindow,
		});

		let sessionRes: AcpSessionNewResult | undefined;
		let promptBlocks: AcpPromptBlock[] = auxPlan.finalPromptBlocks;
		let usedAuxPreload = false;

		if (auxPlan.preloadedTurns.length > 0) {
			sessionRes = await this.createPreloadedSessionFromTemplate({
				conn,
				cwd,
				mcpServers: [],
				preloadedTurns: auxPlan.preloadedTurns,
				signal: options?.signal,
			});
			if (sessionRes) {
				usedAuxPreload = true;
			}
		}

		if (!sessionRes) {
			sessionRes = await conn.request<AcpSessionNewResult>(
				"session/new",
				{
					cwd,
					mcpServers: [],
				},
				{ timeoutMs: 20_000, signal: options?.signal },
			);
			if (auxPlan.preloadedTurns.length > 0) {
				promptBlocks = auxPlan.singleStepFallbackBlocks;
			}
		}

		const tempSessionId = sessionRes.sessionId;
		const resolved = resolveSessionModelSelection(
			model.id,
			options?.reasoning,
			sessionRes.configOptions ?? [],
			sessionRes.models?.availableModels ?? [],
		);

		let tempSessionCleaned = false;
		const cleanupTempSession = async () => {
			if (tempSessionCleaned) return;
			tempSessionCleaned = true;
			await conn.closeSessionSafe(tempSessionId);
			removeEmptyProbeSessionFiles(this.currentConfig, tempSessionId);
		};

		try {
			const modelRes = await conn
				.request<AcpSetConfigOptionResult>(
					"session/set_config_option",
					{
						sessionId: tempSessionId,
						configId: "model",
						value: resolved.configModelValue,
					},
					{ timeoutMs: 8_000, signal: options?.signal },
				)
				.catch(() => undefined);

			if (resolved.configThoughtLevel) {
				const latestOpts = modelRes?.configOptions ?? sessionRes.configOptions ?? [];
				const thoughtOpt = latestOpts.find((o) => o.id === "thought_level");
				const supported = new Set((thoughtOpt?.options ?? []).map((c) => c.value));
				if (supported.size === 0 || supported.has(resolved.configThoughtLevel)) {
					await conn
						.request(
							"session/set_config_option",
							{
								sessionId: tempSessionId,
								configId: "thought_level",
								value: resolved.configThoughtLevel,
							},
							{ timeoutMs: 8_000, signal: options?.signal },
						)
						.catch(() => {});
				}
			}

			let detectedQuotaErr: string | undefined;
			let detectedAccountErr: string | undefined;
			const unsubscribe = this.registerAuxiliaryUpdateListener(tempSessionId, (update) => {
				if (update.sessionUpdate === "agent_thought_chunk" && update.content.type === "text") {
					writer.appendThinkingDelta(update.content.text);
				} else if (
					update.sessionUpdate === "agent_message_chunk" &&
					update.content.type === "text"
				) {
					const { quotaError, accountError } = writer.appendTextDelta(update.content.text);
					if (quotaError) {
						detectedQuotaErr = quotaError;
					} else if (accountError) {
						detectedAccountErr = accountError;
					}
				}
			});

			try {
				const onAuxAbort = () => {
					conn.notify("session/cancel", { sessionId: tempSessionId });
				};
				options?.signal?.addEventListener("abort", onAuxAbort, { once: true });
				try {
					let auxOutboundPayload: {
						sessionId: string;
						prompt: AcpPromptBlock[];
						preloadedTurns?: readonly PreloadedSqliteTurn[];
					} = {
						sessionId: tempSessionId,
						prompt: promptBlocks,
						...(usedAuxPreload && auxPlan.preloadedTurns.length > 0
							? { preloadedTurns: auxPlan.preloadedTurns }
							: {}),
					};
					if (options?.onPayload) {
						const replaced = await options.onPayload(auxOutboundPayload, model);
						if (
							replaced &&
							typeof replaced === "object" &&
							"prompt" in (replaced as Record<string, unknown>)
						) {
							auxOutboundPayload = replaced as typeof auxOutboundPayload;
						}
					}
					if (options?.signal?.aborted || writer.isTerminated) {
						if (!writer.isTerminated) {
							writer.fail("aborted", "Request aborted by user");
						}
						return;
					}
					const auxHeaders = { "x-acp-session-id": tempSessionId, "x-acp-auxiliary": "1" };
					await options?.onResponse?.({
						status: 200,
						headers: { ...auxHeaders, "x-acp-upstream-pending": "1" },
					}, model);
					writer.ensureStarted();
					const reportAuxiliaryUpstream = async (status: number, retryDelays: number[]) => {
						if (!options?.onResponse) return;
						const { snapshots } = await readSqliteUpstreamRequestsSince(
							this.currentConfig, tempSessionId, -1, retryDelays,
						);
						if (snapshots.length > 0) {
							await this.emitUpstreamSnapshots(snapshots, status, auxHeaders, model, options.onResponse);
						} else {
							await options.onResponse({
								status,
								headers: { ...auxHeaders, "x-acp-transport": "acp-upstream-unavailable" },
							}, model);
						}
					};
					let promptRes: AcpPromptResponse;
					try {
						promptRes = await conn.request<AcpPromptResponse>(
							"session/prompt",
							{ sessionId: auxOutboundPayload.sessionId, prompt: auxOutboundPayload.prompt },
							{ signal: options?.signal },
						);
					} catch (auxError) {
						const message = auxError instanceof Error ? auxError.message : String(auxError);
						if (isQuotaOrAuthError(auxError)) {
							this.markAuthReloadRequired(undefined, conn);
						}
						const statusMatch = /\b([45]\d\d)\b/.exec(message);
						await reportAuxiliaryUpstream(
							statusMatch ? Number(statusMatch[1]) : isQuotaErrorMessage(message) ? 429 : 500,
							[],
						);
						if (isQuotaErrorMessage(message) && !/quota\s+exceeded/i.test(message)) {
							throw new Error(`Antigravity quota exceeded (429): ${message}`);
						}
						throw auxError;
					}
					let status = 200;
					if (detectedQuotaErr) status = 429;
					else if (detectedAccountErr) status = 403;
					else if (promptRes.stopReason === "cancelled") status = 499;
					else if (promptRes.stopReason === "refusal") status = 400;
					await reportAuxiliaryUpstream(status, [20, 40]);

					if (detectedQuotaErr || detectedAccountErr) {
						this.markAuthReloadRequired(undefined, conn);
						writer.fail(
							"error",
							detectedQuotaErr
								? `Antigravity quota exceeded (429): ${detectedQuotaErr}`
								: `Antigravity account/service error: ${detectedAccountErr}`,
						);
						return;
					}
					if (promptRes.stopReason === "cancelled") {
						writer.fail("aborted", "Request aborted");
						return;
					}
					if (promptRes.stopReason === "refusal") {
						writer.fail("error", "Model refused the request");
						return;
					}
					// 成功结果交回 Pi 前收好临时会话，避免下一次压缩看到尚未清理的快照。
					await cleanupTempSession();
					const { quotaError, accountError } = writer.finishTurn(
						promptRes.stopReason,
						promptRes.usage,
					);
					if (quotaError || accountError) {
						this.markAuthReloadRequired(undefined, conn);
						writer.fail(
							"error",
							quotaError
								? `Antigravity quota exceeded (429): ${quotaError}`
								: `Antigravity account/service error: ${accountError}`,
						);
					}
				} finally {
					options?.signal?.removeEventListener("abort", onAuxAbort);
				}
			} finally {
				unsubscribe();
			}
		} finally {
			await cleanupTempSession();
		}
	}

	private async teardownLedger(ledger: ManagedSessionLedger): Promise<void> {
		this.ledgers.delete(ledger.piSessionKey);
		this.ledgersByAgyId.delete(ledger.agySessionId);

		for (const [, parked] of ledger.parkedCalls) {
			parked.settle({
				isError: true,
				content: [{ type: "text", text: "Session closed" }],
			});
		}
		ledger.parkedCalls.clear();
		ledger.detachedCallIds.clear();
		ledger.activePump = undefined;
		ledger.inFlightPrompt = undefined;
		ledger.pendingNativeCompactionSync = undefined;
		ledger.pendingPostCompactRealignment = false;

		if (ledger.mcpToken) {
			this.httpMcpBridge.unregisterSessionBinding(ledger.mcpToken);
		}
		this.mirrorBroker.abortSessionCalls(ledger.agySessionId, "Session closed");
		this.retireToolSession(ledger);
		await ledger.conn.closeSessionSafe(ledger.agySessionId);

		const currentAuthFingerprint = computeAgyAuthStateFingerprint(this.currentConfig);
		if (
			ledger.authReloadPending ||
			ledger.conn.isAuthStale ||
			ledger.authFingerprint !== currentAuthFingerprint ||
			ledger.conn.authFingerprint !== currentAuthFingerprint
		) {
			await this.processManager.invalidateForAuthRefresh(ledger.conn);
		}
	}
}
