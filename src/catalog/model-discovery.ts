import * as crypto from "node:crypto";
import * as fs from "node:fs";
import { createRequire } from "node:module";
import * as path from "node:path";
import type { ThinkingLevel, ThinkingLevelMap } from "@earendil-works/pi-ai";
import {
	type BuiltinProvider,
	getBuiltinModels,
	getBuiltinProviders,
} from "@earendil-works/pi-ai/providers/all";
import type { ProviderModelConfig } from "@earendil-works/pi-coding-agent";

export type ChatModelConfig = Extract<ProviderModelConfig, { reasoning: boolean }>;
import {
	computeAgyAuthStateFingerprint,
	isQuotaOrAuthError,
} from "../acp/auth-state.ts";
import type { AcpProcessManager } from "../acp/process-manager.ts";
import type {
	AcpAvailableModel,
	AcpConfigOption,
	AcpSessionNewResult,
	AcpTierInfo,
} from "../acp/protocol.ts";
import {
	type BridgeConfig,
	resolveAgyConversationsDir,
	resolveModelCachePath,
} from "../config.ts";

export const ANTIGRAVITY_PROVIDER_ID = "antigravity";
export const ANTIGRAVITY_API_ID = "antigravity-acp";
export const ANTIGRAVITY_BASE_URL = "acp://antigravity-cli";
export const VIRTUAL_MODEL_API = "pi-virtual";

/** 判断当前模型是否为 Pi 虚拟路由模型（例如 pi-fusion-router 注册的 router/fusion） */
export function isVirtualModelSelection(model: { api?: string } | undefined): boolean {
	return model?.api === VIRTUAL_MODEL_API;
}

const EFFORT_SUFFIXES = ["minimal", "low", "medium", "high", "xhigh", "max"] as const;
type EffortSuffix = (typeof EFFORT_SUFFIXES)[number];

const EFFORT_ORDER: readonly EffortSuffix[] = [
	"minimal",
	"low",
	"medium",
	"high",
	"xhigh",
	"max",
];

const ZERO_MODEL_COST: ChatModelConfig["cost"] = {
	input: 0,
	output: 0,
	cacheRead: 0,
	cacheWrite: 0,
};

/** 从 Pi 内置官方目录查找参考定价时的 Provider 优先级（优先官方直连定价，规避区域溢价与批量折扣条目） */
const PRICING_PROVIDER_PRIORITY: readonly string[] = [
	"google",
	"anthropic",
	"google-vertex",
	"openai",
	"radius",
	"groq",
	"together",
	"openrouter",
];

let cachedBuiltinCostIndex: Map<string, ChatModelConfig["cost"]> | undefined;

function cloneModelCost(cost: ChatModelConfig["cost"]): ChatModelConfig["cost"] {
	return {
		input: cost.input,
		output: cost.output,
		cacheRead: cost.cacheRead,
		cacheWrite: cost.cacheWrite,
		...(cost.tiers && cost.tiers.length > 0
			? { tiers: cost.tiers.map((tier) => ({ ...tier })) }
			: {}),
	};
}

function hasNonZeroModelCost(cost: ChatModelConfig["cost"] | undefined): boolean {
	if (!cost) return false;
	return cost.input > 0 || cost.output > 0 || cost.cacheRead > 0 || cost.cacheWrite > 0;
}

function getBuiltinCostIndex(): Map<string, ChatModelConfig["cost"]> {
	if (cachedBuiltinCostIndex) {
		return cachedBuiltinCostIndex;
	}
	const index = new Map<string, ChatModelConfig["cost"]>();
	try {
		const availableProviders = new Set<string>(getBuiltinProviders());
		for (const provider of PRICING_PROVIDER_PRIORITY) {
			if (!availableProviders.has(provider)) continue;
			const models = getBuiltinModels(provider as BuiltinProvider);
			for (const m of models) {
				const rawId = m.id.toLowerCase();
				if (rawId.includes(":batch") || rawId.endsWith("-batch")) continue;
				if (!hasNonZeroModelCost(m.cost)) continue;
				if (!index.has(rawId)) {
					index.set(rawId, m.cost);
				}
				const slashIdx = rawId.lastIndexOf("/");
				if (slashIdx !== -1 && slashIdx < rawId.length - 1) {
					const bareId = rawId.slice(slashIdx + 1);
					if (!index.has(bareId)) {
						index.set(bareId, m.cost);
					}
				}
			}
		}
	} catch {
		// 若上游 pi-ai 目录结构变化则安全回退至零费用，绝不阻塞模型注册
	}
	cachedBuiltinCostIndex = index;
	return index;
}

function buildPricingLookupCandidates(modelId: string, displayName?: string): string[] {
	const candidates: string[] = [];
	const push = (id: string) => {
		const normalized = id.trim().toLowerCase();
		if (normalized && !candidates.includes(normalized)) {
			candidates.push(normalized);
		}
	};

	const raw = modelId.trim().toLowerCase();
	const bases: string[] = [raw];

	// 去除 -thinking 尾缀（如 claude-opus-4-6-thinking -> claude-opus-4-6）
	if (raw.endsWith("-thinking") && raw.length > "-thinking".length) {
		bases.push(raw.slice(0, -"-thinking".length));
	}
	// 去除固定单档位后缀（如 gpt-oss-120b-medium -> gpt-oss-120b）
	const effortSplit = splitEffortSuffix(raw);
	if (effortSplit) {
		bases.push(effortSplit.baseId);
	}

	for (const base of bases) {
		push(base);
		// 点号/连字符版本互转（如 claude-sonnet-4.6 <-> claude-sonnet-4-6）
		const dashedVer = base.replace(/(\d)\.(\d)/g, "$1-$2");
		const dottedVer = base.replace(/-(\d+)-(\d+)(?=$|-)/g, "-$1.$2");
		push(dashedVer);
		push(dottedVer);
		if (!base.endsWith("-preview")) {
			push(`${base}-preview`);
		}
	}

	// Antigravity Orchestrator 封装项按底层对应代号匹配 Gemini 4 同级参考定价
	if (raw.includes("orchestrator")) {
		const hint = `${raw} ${(displayName ?? "").toLowerCase()}`;
		const flavorMatch = hint.match(/\b(neon|carbon|argon|hydrogen)\b/);
		if (flavorMatch) {
			push(`gemini-4-${flavorMatch[1]}`);
		} else {
			push("gemini-4-carbon");
		}
	}

	return candidates;
}

/**
 * 从 Pi 内置模型目录动态解析 Antigravity 模型对应的官方参考定价（美元/百万 Token，含缓存读写与阶梯价）。
 * 订阅制账号在 Pi 状态栏中会自动附加 `(sub)` 标记，并支持 `/model`、`/usage` 与缓存浪费统计展示。
 */
export function resolveBuiltinModelCost(
	modelId: string,
	displayName?: string,
): ChatModelConfig["cost"] {
	const index = getBuiltinCostIndex();
	for (const key of buildPricingLookupCandidates(modelId, displayName)) {
		const matched = index.get(key);
		if (matched) {
			return cloneModelCost(matched);
		}
	}
	return cloneModelCost(ZERO_MODEL_COST);
}

export interface ObservedCheckpointCeilingRecord {
	ceiling: number;
	updatedAt: number;
}

export interface DiscoveredCatalogSnapshot {
	version: 1;
	updatedAt: number;
	/** 写入该快照时对应的外部认证元数据指纹（仅 stat 元数据，不含任何凭据） */
	authFingerprint?: string;
	tier?: AcpTierInfo;
	models: ChatModelConfig[];
	modelEfforts: Record<string, EffortSuffix[]>;
	/** 可选：运行期从 usage_update.size 观测到的模型真实容量 */
	observedWindows?: Record<string, number>;
	/** 可选：运行期从原生 Checkpointer (step_type=23) 学习到的模型有效压缩水位（带 7 天自动过期） */
	observedCheckpointCeilings?: Record<string, ObservedCheckpointCeilingRecord>;
}

/** 持久化的学习 Checkpointer 水位默认 7 天后自动过期重探，避免服务端调高窗口后被永久锁死在旧阈值 */
export const OBSERVED_CHECKPOINT_CEILING_TTL_MS = 7 * 24 * 60 * 60 * 1000;
/** 允许的最大正向时钟偏差（5 分钟），拒绝明显超前于当前时间的异常时间戳以防永久不过期 */
const MAX_OBSERVED_CEILING_FUTURE_SKEW_MS = 5 * 60 * 1000;

interface ObservedAccountLimitsBucket {
	/** 运行时从 usage_update.size 观测到的后端容量，可能大于原生 Checkpointer 水位。 */
	windows: Map<string, number>;
	/** 运行时在本地 SQLite 观测到原生 Checkpointer（step_type=23）触发时的实际水位上限（按裸模型 ID 归一） */
	ceilings: Map<string, ObservedCheckpointCeilingRecord>;
}

const DEFAULT_OBSERVED_ACCOUNT_BUCKET = "__default__";

/** 按账号认证指纹分桶存储运行期观测窗口与 Checkpointer 水位，杜绝旧账号迟到响应污染新账号内存 */
const observedLimitsByAccount = new Map<string, ObservedAccountLimitsBucket>();

/** 当前进程活跃账号指纹（缺省调用 getObserved* 时读取该账号桶，外部账号切换时自动切换指向） */
let activeObservedAuthFingerprint: string | undefined;

function resolveObservedBucketKey(authFingerprint?: string): string {
	return authFingerprint || activeObservedAuthFingerprint || DEFAULT_OBSERVED_ACCOUNT_BUCKET;
}

function getOrCreateObservedBucket(bucketKey: string): ObservedAccountLimitsBucket {
	let bucket = observedLimitsByAccount.get(bucketKey);
	if (!bucket) {
		bucket = { windows: new Map(), ceilings: new Map() };
		observedLimitsByAccount.set(bucketKey, bucket);
	}
	return bucket;
}

/** 显式切换当前进程活跃账号作用域（仅改变默认读取桶，不抹除未结束的旧账号桶隔离） */
export function setActiveObservedAuthFingerprint(authFingerprint: string | undefined): void {
	activeObservedAuthFingerprint = authFingerprint;
}

/** 重置进程内观测窗口与 Checkpointer 水位缓存（传入 authFingerprint 时仅清理该账号桶，否则全部清空） */
export function clearObservedModelLimits(authFingerprint?: string): void {
	if (authFingerprint) {
		observedLimitsByAccount.delete(authFingerprint);
		return;
	}
	observedLimitsByAccount.clear();
	activeObservedAuthFingerprint = undefined;
}

function normalizeCheckpointCeilingModelKey(modelId: string): string {
	const lower = modelId.trim().toLowerCase();
	return splitEffortSuffix(lower)?.baseId ?? lower;
}

function isFreshObservedCeilingRecord(
	record: ObservedCheckpointCeilingRecord | undefined,
	now = Date.now(),
): record is ObservedCheckpointCeilingRecord {
	return Boolean(
		record &&
			typeof record.ceiling === "number" &&
			Number.isFinite(record.ceiling) &&
			record.ceiling >= 32_000 &&
			typeof record.updatedAt === "number" &&
			Number.isFinite(record.updatedAt) &&
			record.updatedAt <= now + MAX_OBSERVED_CEILING_FUTURE_SKEW_MS &&
			now - record.updatedAt <= OBSERVED_CHECKPOINT_CEILING_TTL_MS,
	);
}

export function normalizeReportedContextWindow(size: number | undefined): number | undefined {
	if (typeof size !== "number" || !Number.isFinite(size) || size < 16_000) {
		return undefined;
	}
	return Math.floor(size);
}

export function recordObservedContextWindow(
	modelId: string,
	size: number | undefined,
	authFingerprint?: string,
): boolean {
	const window = normalizeReportedContextWindow(size);
	if (window === undefined) {
		return false;
	}
	if (authFingerprint && activeObservedAuthFingerprint === undefined) {
		activeObservedAuthFingerprint = authFingerprint;
	}
	const bucket = getOrCreateObservedBucket(resolveObservedBucketKey(authFingerprint));
	if (bucket.windows.get(modelId) === window) {
		return false;
	}
	bucket.windows.set(modelId, window);
	return true;
}

export function getObservedContextWindow(
	modelId: string,
	authFingerprint?: string,
): number | undefined {
	const bucket = observedLimitsByAccount.get(resolveObservedBucketKey(authFingerprint));
	return bucket?.windows.get(modelId);
}

/**
 * 记录运行期间实测到的后端原生 Checkpointer 触发水位，供尚未纳入静态表的模型或低水位变体动态收窄有效窗口，
 * 避免模型反复撞线触发后端压缩。按账号指纹分桶存储，防止跨账号串台污染。
 */
export function recordObservedCheckpointCeiling(
	modelId: string,
	observedCeiling: number | undefined,
	updatedAt = Date.now(),
	authFingerprint?: string,
): boolean {
	if (
		typeof observedCeiling !== "number" ||
		!Number.isFinite(observedCeiling) ||
		observedCeiling < 32_000 ||
		typeof updatedAt !== "number" ||
		!Number.isFinite(updatedAt) ||
		updatedAt > Date.now() + MAX_OBSERVED_CEILING_FUTURE_SKEW_MS
	) {
		return false;
	}
	const key = normalizeCheckpointCeilingModelKey(modelId);
	if (!key) return false;
	if (authFingerprint && activeObservedAuthFingerprint === undefined) {
		activeObservedAuthFingerprint = authFingerprint;
	}
	const bucket = getOrCreateObservedBucket(resolveObservedBucketKey(authFingerprint));
	const normalized = Math.floor(observedCeiling);
	const prev = bucket.ceilings.get(key);
	const validPrev = isFreshObservedCeilingRecord(prev) ? prev : undefined;
	const nextCeiling = validPrev !== undefined ? Math.min(validPrev.ceiling, normalized) : normalized;
	const nextUpdatedAt = validPrev !== undefined ? Math.max(validPrev.updatedAt, updatedAt) : updatedAt;
	if (validPrev && validPrev.ceiling === nextCeiling) {
		// 即使水位未进一步收窄，也续期时间戳避免近期仍有效的学习结果过期
		if (nextUpdatedAt > validPrev.updatedAt) {
			bucket.ceilings.set(key, { ceiling: nextCeiling, updatedAt: nextUpdatedAt });
		}
		return false;
	}
	bucket.ceilings.set(key, { ceiling: nextCeiling, updatedAt: nextUpdatedAt });
	return true;
}

export function getObservedCheckpointCeiling(
	modelId: string,
	authFingerprint?: string,
): number | undefined {
	const key = normalizeCheckpointCeilingModelKey(modelId);
	const bucket = observedLimitsByAccount.get(resolveObservedBucketKey(authFingerprint));
	if (!bucket) return undefined;
	const record = bucket.ceilings.get(key);
	if (!isFreshObservedCeilingRecord(record)) {
		if (record) bucket.ceilings.delete(key);
		return undefined;
	}
	return record.ceiling;
}

/**
 * 根据运行期实测的后端原生 Checkpointer（step_type=23）触发水位动态收窄未知或变体模型的有效窗口。
 * 仅当实测触发水位显著低于当前有效窗口时才按 16k 边界向下取整记录，避免已对齐模型出现噪声抖动。
 */
export function learnObservedCheckpointCeiling(
	modelId: string,
	triggerPromptTokens: number | undefined,
	currentEffectiveWindow: number,
	isAuthoritativeMetadata = true,
	authFingerprint?: string,
): number | undefined {
	if (
		typeof triggerPromptTokens !== "number" ||
		!Number.isFinite(triggerPromptTokens) ||
		triggerPromptTokens < 32_000
	) {
		return undefined;
	}
	const ratioGate = isAuthoritativeMetadata ? 0.92 : 0.85;
	if (triggerPromptTokens >= currentEffectiveWindow * ratioGate) {
		return undefined;
	}
	const quantized = Math.max(32_000, Math.floor(triggerPromptTokens / 16_000) * 16_000);
	if (quantized >= currentEffectiveWindow) {
		return undefined;
	}
	recordObservedCheckpointCeiling(modelId, quantized, Date.now(), authFingerprint);
	return getObservedCheckpointCeiling(modelId, authFingerprint);
}

/**
 * 仅按已核实的 AGY 官方静态 Checkpointer 水位计算基准有效窗口（不叠加动态学习水位）。
 * 用于持久化到磁盘缓存的基准容量，确保 7 天 TTL 过期后能准确恢复至官方基准窗口而不被锁死。
 */
export function resolveAgyBaseContextWindow(modelId: string, capacity: number): number {
	const baseId = normalizeCheckpointCeilingModelKey(modelId);
	let effective = capacity;

	if (baseId.startsWith("gemini-4-") || baseId.includes("orchestrator")) {
		effective = Math.min(effective, 512_000);
	} else if (baseId === "gemini-3.8-flash") {
		effective = Math.min(effective, 256_000);
	} else if (baseId === "gemini-2.5-flash") {
		effective = Math.min(effective, 128_000);
	} else if (baseId === "claude-opus-5-5" || baseId === "claude-sonnet-5-5") {
		effective = Math.min(effective, 840_000);
	} else if (baseId.includes("gpt-oss")) {
		effective = Math.min(effective, 80_000);
	}
	return effective;
}

/**
 * 以已核实的 AGY 原生 Checkpointer 水位规划回放和 Pi 自动压缩：
 * - Gemini 4 全系（Neon / Carbon / Hydrogen / Argon 及后续同代模型）与 Orchestrator：512,000；
 * - Gemini 3.8 Flash：256,000；
 * - Gemini 2.5 Flash：128,000；
 * - Claude Opus/Sonnet 5.5（默认 claude-1m_840k 变体）：840,000；
 * - GPT-OSS 120B：80,000；
 * 同时叠加同一账号下运行时观测到的更低 Checkpointer 触发水位，避免单步与重建反复撞线。
 */
export function resolveAgyContextWindow(
	modelId: string,
	capacity: number,
	authFingerprint?: string,
): number {
	const baseId = normalizeCheckpointCeilingModelKey(modelId);
	let effective = resolveAgyBaseContextWindow(modelId, capacity);

	const observedCeiling = getObservedCheckpointCeiling(baseId, authFingerprint);
	if (observedCeiling !== undefined) {
		effective = Math.min(effective, observedCeiling);
	}
	return effective;
}

interface ModelBaseSymbolMeta {
	baseWindow: number;
	expectedWindow: number;
	fromCatalog: boolean;
}

export interface RegisteredModelBaseMetadata {
	baseWindow: number;
	fromCatalog: boolean;
}

/** 随对象浅拷贝（`{ ...model }` / `Object.assign`）自动传播的目录来源与基准窗口符号，零序列化污染且绝不误判外部人工覆写窗口 */
const MODEL_BASE_CONTEXT_WINDOW_SYMBOL = Symbol("pi.antigravity.modelBaseContextWindow");

/** 保存每个运行时模型对象的未降窗基准容量与来源标记（避免从已降窗缓存创建的模型对象在 7 天 TTL 过期后永久卡死低水位，同时绝不抬高自定义模型） */
const modelUnnarrowedBaseWindows = new WeakMap<object, RegisteredModelBaseMetadata>();

export function registerModelBaseContextWindow(
	model: object,
	baseWindow: number,
	expectedWindow?: number,
	options?: { fromCatalog?: boolean },
): void {
	const normalized = normalizeReportedContextWindow(baseWindow);
	if (normalized !== undefined) {
		const prev = modelUnnarrowedBaseWindows.get(model);
		const fromCatalog = options?.fromCatalog ?? prev?.fromCatalog ?? false;
		modelUnnarrowedBaseWindows.set(model, { baseWindow: normalized, fromCatalog });
		const normalizedExpected =
			typeof expectedWindow === "number" && Number.isFinite(expectedWindow) && expectedWindow > 0
				? Math.floor(expectedWindow)
				: normalized;
		if (fromCatalog || normalizedExpected < normalized) {
			(model as Record<symbol, ModelBaseSymbolMeta>)[MODEL_BASE_CONTEXT_WINDOW_SYMBOL] = {
				baseWindow: normalized,
				expectedWindow: normalizedExpected,
				fromCatalog,
			};
		} else if (MODEL_BASE_CONTEXT_WINDOW_SYMBOL in model) {
			delete (model as Record<symbol, ModelBaseSymbolMeta | undefined>)[
				MODEL_BASE_CONTEXT_WINDOW_SYMBOL
			];
		}
	}
}

export function getRegisteredModelBaseMetadata(
	model: object,
): RegisteredModelBaseMetadata | undefined {
	const direct = modelUnnarrowedBaseWindows.get(model);
	if (direct !== undefined) {
		return direct;
	}
	const meta = (model as Record<symbol, ModelBaseSymbolMeta | undefined>)[
		MODEL_BASE_CONTEXT_WINDOW_SYMBOL
	];
	const currentWindow = (model as { contextWindow?: unknown }).contextWindow;
	// 仅当对象保留原始来源符号且其 contextWindow 未被外部人工覆写为自定义容量时，才还原基准并晋升写入 WeakMap（防止二次降窗后失配，P1-14）
	if (
		meta &&
		typeof currentWindow === "number" &&
		Number.isFinite(currentWindow) &&
		Math.floor(currentWindow) === meta.expectedWindow &&
		meta.baseWindow >= meta.expectedWindow
	) {
		const promoted: RegisteredModelBaseMetadata = {
			baseWindow: meta.baseWindow,
			fromCatalog: Boolean(meta.fromCatalog),
		};
		modelUnnarrowedBaseWindows.set(model, promoted);
		return promoted;
	}
	return undefined;
}

export function getRegisteredModelBaseContextWindow(model: object): number | undefined {
	return getRegisteredModelBaseMetadata(model)?.baseWindow;
}

/** 按模型家族推断纯官方静态规格（绝不混入任何账号的运行期实测容量或动态学习水位，专用于磁盘基准容量持久化） */
function inferModelOfficialBaseSpecs(modelId: string): {
	contextWindow: number;
	maxTokens: number;
	supportsImage: boolean;
} {
	const lower = modelId.toLowerCase();

	if (lower.includes("gpt-oss")) {
		return {
			contextWindow: resolveAgyBaseContextWindow(modelId, 131_072),
			maxTokens: 16_384,
			supportsImage: false,
		};
	}
	if (lower.includes("claude-")) {
		return {
			contextWindow: resolveAgyBaseContextWindow(modelId, 1_000_000),
			maxTokens: 64_000,
			supportsImage: true,
		};
	}
	if (
		lower.includes("gemini-4-") ||
		lower.includes("gemini-3") ||
		lower.includes("orchestrator")
	) {
		return {
			contextWindow: resolveAgyBaseContextWindow(modelId, 1_048_576),
			maxTokens: 65_536,
			supportsImage: true,
		};
	}
	return {
		contextWindow: resolveAgyBaseContextWindow(modelId, 256_000),
		maxTokens: 32_768,
		supportsImage: true,
	};
}

/** 返回指定模型 ID 的纯官方静态基准上下文窗口（不含任何运行期观测或学习水位） */
export function inferOfficialModelBaseContextWindow(modelId: string): number {
	return inferModelOfficialBaseSpecs(modelId).contextWindow;
}

/** 按模型家族推断默认上下文窗口与最大输出 Token 规格（可叠加当前账号观测容量与学习水位） */
export function inferModelSpecs(
	modelId: string,
	authFingerprint?: string,
): {
	contextWindow: number;
	maxTokens: number;
	supportsImage: boolean;
} {
	const official = inferModelOfficialBaseSpecs(modelId);
	const observed = getObservedContextWindow(modelId, authFingerprint);
	return {
		...official,
		contextWindow: resolveAgyContextWindow(
			modelId,
			observed ?? official.contextWindow,
			authFingerprint,
		),
	};
}

/** 根据该模型实际支持的档位集合构建 Pi 原生 ThinkingLevelMap */
export function buildThinkingLevelMap(supportedEfforts: readonly string[]): ThinkingLevelMap {
	const allowed = new Set(supportedEfforts.map((e) => e.toLowerCase()));
	const map: ThinkingLevelMap = {
		minimal: allowed.has("minimal") ? "minimal" : null,
		low: allowed.has("low") ? "low" : null,
		medium: allowed.has("medium") ? "medium" : null,
		high: allowed.has("high") ? "high" : null,
		xhigh: allowed.has("xhigh") ? "xhigh" : null,
		max: allowed.has("max") ? "max" : null,
	};
	return map;
}

function splitEffortSuffix(
	modelId: string,
): { baseId: string; effort: EffortSuffix } | undefined {
	for (const suffix of EFFORT_SUFFIXES) {
		const token = `-${suffix}`;
		if (modelId.endsWith(token) && modelId.length > token.length) {
			return {
				baseId: modelId.slice(0, -token.length),
				effort: suffix,
			};
		}
	}
	return undefined;
}

function stripTrailingEffortDisplayLabel(displayName: string): string {
	return displayName.replace(/\s*\((Minimal|Low|Medium|High|XHigh|Extra|Max)\)\s*$/i, "").trim();
}

function makeChatModelConfig(
	id: string,
	name: string,
	efforts: EffortSuffix[],
): ChatModelConfig {
	const official = inferModelOfficialBaseSpecs(id);
	const specs = inferModelSpecs(id);
	const hasReasoning = efforts.length > 0;
	const cfg: ChatModelConfig = {
		type: "chat",
		id,
		name,
		api: ANTIGRAVITY_API_ID,
		baseUrl: ANTIGRAVITY_BASE_URL,
		reasoning: hasReasoning,
		thinkingLevelMap: hasReasoning ? buildThinkingLevelMap(efforts) : undefined,
		input: specs.supportsImage ? ["text", "image"] : ["text"],
		cost: resolveBuiltinModelCost(id, name),
		contextWindow: specs.contextWindow,
		maxTokens: specs.maxTokens,
	};
	registerModelBaseContextWindow(cfg, official.contextWindow, specs.contextWindow, {
		fromCatalog: true,
	});
	return cfg;
}

/**
 * 双轨聚合算法：融合 `models.availableModels`（展开后缀列表）与 `configOptions[id="model"]`（裸选择器项），
 * 生成清爽无重复的 Pi 模型目录及每个模型精确的 Thinking 档位集合。
 */
export function aggregateAcpModels(
	availableModels: readonly AcpAvailableModel[] = [],
	configOptions: readonly AcpConfigOption[] = [],
): {
	models: ChatModelConfig[];
	modelEfforts: Record<string, EffortSuffix[]>;
} {
	const modelConfigOpt = configOptions.find((opt) => opt.id === "model");
	const configIds = new Set<string>(
		(modelConfigOpt?.options ?? []).map((choice) => choice.value),
	);
	const configDisplayNames = new Map<string, string>(
		(modelConfigOpt?.options ?? []).map((choice) => [choice.value, choice.name]),
	);

	// 统计去掉档位后缀后的候选家族变体
	const groupedByBase = new Map<
		string,
		Array<{ raw: AcpAvailableModel; effort: EffortSuffix }>
	>();
	for (const item of availableModels) {
		const split = splitEffortSuffix(item.modelId);
		if (!split) continue;
		const list = groupedByBase.get(split.baseId) ?? [];
		list.push({ raw: item, effort: split.effort });
		groupedByBase.set(split.baseId, list);
	}

	const models: ChatModelConfig[] = [];
	const modelEfforts: Record<string, EffortSuffix[]> = {};
	const emittedIds = new Set<string>();

	const registerEntry = (id: string, name: string, rawEfforts: Iterable<EffortSuffix>) => {
		if (emittedIds.has(id)) return;
		emittedIds.add(id);
		const set = new Set(rawEfforts);
		const ordered = EFFORT_ORDER.filter((e) => set.has(e));
		modelEfforts[id] = ordered;
		models.push(makeChatModelConfig(id, name, ordered));
	};

	// 优先遵循 configOptions[id="model"] 的官方顺序
	if (modelConfigOpt?.options && modelConfigOpt.options.length > 0) {
		for (const choice of modelConfigOpt.options) {
			const id = choice.value;
			const variants = groupedByBase.get(id);
			if (variants && variants.length > 0) {
				registerEntry(
					id,
					choice.name || stripTrailingEffortDisplayLabel(variants[0].raw.name),
					variants.map((v) => v.effort),
				);
				continue;
			}

			// 固定单档位模型（例如 gpt-oss-120b-medium 或 gemini-pro-orchestrator）
			const selfSplit = splitEffortSuffix(id);
			if (selfSplit && !configIds.has(selfSplit.baseId)) {
				registerEntry(id, choice.name || id, [selfSplit.effort]);
			} else {
				// 若该裸模型在 availableModels 中无展开变体，检查当前默认 thought_level 选项
				const currentThoughtOpt = configOptions.find((opt) => opt.id === "thought_level");
				const fallbackEfforts =
					modelConfigOpt.currentValue === id && currentThoughtOpt?.options
						? currentThoughtOpt.options
								.map((o) => o.value as EffortSuffix)
								.filter((v): v is EffortSuffix =>
									(EFFORT_SUFFIXES as readonly string[]).includes(v),
								)
						: [];
				registerEntry(id, choice.name || id, fallbackEfforts);
			}
		}
	}

	// 补充仅出现在 availableModels 中的条目（兼容仅返回后缀 ID 的渠道）
	for (const item of availableModels) {
		if (emittedIds.has(item.modelId)) continue;
		const split = splitEffortSuffix(item.modelId);
		if (split) {
			const siblings = groupedByBase.get(split.baseId) ?? [];
			const shouldAggregate = configIds.has(split.baseId) || siblings.length >= 2;
			if (shouldAggregate) {
				if (!emittedIds.has(split.baseId)) {
					const displayName =
						configDisplayNames.get(split.baseId) ||
						stripTrailingEffortDisplayLabel(item.name) ||
						split.baseId;
					registerEntry(
						split.baseId,
						displayName,
						siblings.map((s) => s.effort),
					);
				}
				continue;
			}
			registerEntry(item.modelId, item.name || item.modelId, [split.effort]);
		} else {
			registerEntry(item.modelId, item.name || item.modelId, []);
		}
	}

	return { models, modelEfforts };
}

/** 离线首次启动时的保守种子模型目录 */
export function getSeedModels(): ChatModelConfig[] {
	return [
		makeChatModelConfig("gemini-4-neon", "Gemini 4 Neon", ["low", "medium", "high", "xhigh"]),
		makeChatModelConfig("gemini-4-carbon", "Gemini 4 Carbon", ["low", "medium", "high"]),
		makeChatModelConfig("gemini-4-hydrogen", "Gemini 4 Hydrogen", ["low", "medium", "high", "xhigh"]),
		makeChatModelConfig("gemini-3.8-flash", "Gemini 3.8 Flash", ["low", "medium", "high"]),
		makeChatModelConfig("claude-sonnet-5-5", "Claude Sonnet 5.5", ["low", "medium", "high"]),
		makeChatModelConfig("claude-opus-5-5", "Claude Opus 5.5", ["low", "medium", "high"]),
	];
}

function hydrateObservedLimitsFromDisk(
	raw: DiscoveredCatalogSnapshot,
	now = Date.now(),
	expectedAuthFingerprint?: string,
	preferDiskWindows = false,
): void {
	if (expectedAuthFingerprint && raw.authFingerprint !== expectedAuthFingerprint) {
		// 磁盘快照缺失指纹或属于不同账号：绝不水合无法证明同账号归属的观测窗口与学习水位
		return;
	}
	const targetAuthFp = expectedAuthFingerprint ?? raw.authFingerprint;
	const bucket = getOrCreateObservedBucket(resolveObservedBucketKey(targetAuthFp));
	if (raw.observedWindows && typeof raw.observedWindows === "object") {
		for (const [modelId, size] of Object.entries(raw.observedWindows)) {
			const normalized = normalizeReportedContextWindow(size);
			if (normalized !== undefined && (preferDiskWindows || !bucket.windows.has(modelId))) {
				bucket.windows.set(modelId, normalized);
			}
		}
	}
	if (raw.observedCheckpointCeilings && typeof raw.observedCheckpointCeilings === "object") {
		for (const [modelId, entry] of Object.entries(raw.observedCheckpointCeilings)) {
			if (typeof entry === "number") {
				const ts = raw.updatedAt ?? now;
				if (isFreshObservedCeilingRecord({ ceiling: entry, updatedAt: ts }, now)) {
					recordObservedCheckpointCeiling(modelId, entry, ts, targetAuthFp);
				}
			} else if (entry && typeof entry === "object" && isFreshObservedCeilingRecord(entry, now)) {
				recordObservedCheckpointCeiling(modelId, entry.ceiling, entry.updatedAt, targetAuthFp);
			}
		}
	}
}

function collectPersistableObservedLimits(
	models: readonly ChatModelConfig[],
	authFingerprint?: string,
	now = Date.now(),
): {
	observedWindows?: Record<string, number>;
	observedCheckpointCeilings?: Record<string, ObservedCheckpointCeilingRecord>;
} {
	const bucket = observedLimitsByAccount.get(resolveObservedBucketKey(authFingerprint));
	if (!bucket) {
		return {};
	}
	const modelKeys = new Set<string>();
	for (const m of models) {
		modelKeys.add(m.id);
		modelKeys.add(normalizeCheckpointCeilingModelKey(m.id));
	}

	const observedWindows: Record<string, number> = {};
	for (const [id, win] of bucket.windows.entries()) {
		if (modelKeys.has(id) || modelKeys.has(normalizeCheckpointCeilingModelKey(id))) {
			observedWindows[id] = win;
		}
	}

	const observedCheckpointCeilings: Record<string, ObservedCheckpointCeilingRecord> = {};
	for (const [baseId, rec] of bucket.ceilings.entries()) {
		if (!isFreshObservedCeilingRecord(rec, now)) {
			bucket.ceilings.delete(baseId);
			continue;
		}
		if (modelKeys.has(baseId)) {
			observedCheckpointCeilings[baseId] = { ceiling: rec.ceiling, updatedAt: rec.updatedAt };
		}
	}

	return {
		...(Object.keys(observedWindows).length > 0 ? { observedWindows } : {}),
		...(Object.keys(observedCheckpointCeilings).length > 0
			? { observedCheckpointCeilings }
			: {}),
	};
}

function stripObservedLimitsForDiskModels(models: readonly ChatModelConfig[]): ChatModelConfig[] {
	return models.map((m) => {
		// 磁盘 models[].contextWindow 始终保存纯官方静态基准，绝不混入任何账号的运行期实测容量或动态学习水位
		const official = inferModelOfficialBaseSpecs(m.id);
		return {
			...m,
			contextWindow: official.contextWindow,
		};
	});
}

function calibrateModelsForAccount(
	models: readonly ChatModelConfig[],
	authFingerprint?: string,
): ChatModelConfig[] {
	return models.map((m) => {
		const unlearnedBase = m.contextWindow;
		const calibrated: ChatModelConfig = {
			...m,
			cost: hasNonZeroModelCost(m.cost) ? m.cost : resolveBuiltinModelCost(m.id, m.name),
			contextWindow: resolveAgyContextWindow(
				m.id,
				getObservedContextWindow(m.id, authFingerprint) ?? unlearnedBase,
				authFingerprint,
			),
		};
		registerModelBaseContextWindow(calibrated, unlearnedBase, calibrated.contextWindow, {
			fromCatalog: true,
		});
		return calibrated;
	});
}

function sleepSyncBrief(ms: number): void {
	try {
		Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, ms);
	} catch {
		// 环境不支持 SharedArrayBuffer 时忽略重试等待
	}
}

const CATALOG_LOCK_STALE_MS = 5_000;
/** 持锁提交安全租约上限（仅用于无 node:sqlite 的降级目录锁路径） */
const CATALOG_LOCK_COMMIT_LEASE_MS = CATALOG_LOCK_STALE_MS - 1_000;
const CATALOG_SQLITE_LOCK_BUSY_TIMEOUT_MS = 600;
const activeCatalogTxLockPaths = new Set<string>();
const nodeRequireForSqlite = createRequire(import.meta.url);
type NodeSqliteSyncModule = typeof import("node:sqlite");
let cachedNodeSqliteSync: NodeSqliteSyncModule | null | undefined;

function loadNodeSqliteSync(): NodeSqliteSyncModule | undefined {
	if (cachedNodeSqliteSync !== undefined) {
		return cachedNodeSqliteSync ?? undefined;
	}
	try {
		cachedNodeSqliteSync = nodeRequireForSqlite("node:sqlite") as typeof import("node:sqlite");
		return cachedNodeSqliteSync;
	} catch {
		cachedNodeSqliteSync = null;
		return undefined;
	}
}

/**
 * 检查并兼容处理历史旧版进程可能遗留的 `${cachePath}.lock`（普通文件或目录锁）：
 * - 若存在未过期的活跃外部锁（或目录锁中存在任意活跃令牌），保守返回 `false` 退让；
 * - 若为已过期旧普通文件锁，仅用 POSIX `unlinkSync`（对目录原子失败返回 EISDIR/EPERM，绝不破坏已易主的新目录锁）；
 * - 若为已过期旧目录锁，仅删除过期令牌后由 `rmdirSync` 原子检验空目录清理。
 */
function ensureNoActiveLegacyLock(lockPath: string): boolean {
	if (!fs.existsSync(lockPath)) {
		return true;
	}
	try {
		const st = fs.lstatSync(lockPath);
		const now = Date.now();
		if (st.isDirectory()) {
			if (now - st.mtimeMs <= CATALOG_LOCK_STALE_MS) {
				return false;
			}
			const entries = fs.readdirSync(lockPath);
			let hasFreshToken = false;
			for (const entry of entries) {
				const entryPath = path.join(lockPath, entry);
				try {
					const est = fs.lstatSync(entryPath);
					if (est.isFile() && now - est.mtimeMs > CATALOG_LOCK_STALE_MS) {
						fs.unlinkSync(entryPath);
					} else {
						hasFreshToken = true;
					}
				} catch {
					// 忽略并发清理
				}
			}
			if (hasFreshToken) {
				return false;
			}
			try {
				fs.rmdirSync(lockPath);
				return true;
			} catch {
				return false;
			}
		}
		if (st.isFile()) {
			if (now - st.mtimeMs <= CATALOG_LOCK_STALE_MS) {
				return false;
			}
			try {
				const stCheck = fs.lstatSync(lockPath);
				if (stCheck.isFile() && Date.now() - stCheck.mtimeMs > CATALOG_LOCK_STALE_MS) {
					fs.unlinkSync(lockPath);
					return true;
				}
				return false;
			} catch {
				return !fs.existsSync(lockPath);
			}
		}
		return false;
	} catch (err) {
		return (err as NodeJS.ErrnoException | undefined)?.code === "ENOENT";
	}
}

function withCatalogDirectoryFallbackLockSync<T>(
	cachePath: string,
	fn: (stillOwnsLock: () => boolean) => T,
	fallbackValue: T,
): T {
	const dir = path.dirname(cachePath);
	const lockPath = `${cachePath}.lock`;
	const tokenFileName = `owner-${process.pid}-${Date.now()}-${crypto.randomUUID()}`;
	const tokenPath = path.join(lockPath, tokenFileName);
	let acquired = false;
	let acquiredAt = 0;
	for (let attempt = 0; attempt < 5; attempt++) {
		const stagingDir = path.join(dir, `.${path.basename(lockPath)}.stage.${tokenFileName}`);
		try {
			fs.mkdirSync(stagingDir);
			fs.writeFileSync(path.join(stagingDir, tokenFileName), tokenFileName, "utf8");
		} catch {
			cleanupStagingLockDir(stagingDir, tokenFileName);
			return fallbackValue;
		}
		try {
			fs.renameSync(stagingDir, lockPath);
			acquired = true;
			acquiredAt = Date.now();
			break;
		} catch (err) {
			cleanupStagingLockDir(stagingDir, tokenFileName);
			const code = (err as NodeJS.ErrnoException | undefined)?.code;
			const lockExists = fs.existsSync(lockPath);
			const isContention =
				code === "ENOTEMPTY" ||
				code === "EEXIST" ||
				((code === "EPERM" || code === "EACCES" || code === "ENOTDIR" || code === "EISDIR") &&
					lockExists);
			if (!isContention) {
				return fallbackValue;
			}
			if (ensureNoActiveLegacyLock(lockPath)) {
				continue;
			}
			if (attempt < 4) {
				sleepSyncBrief(15 * (attempt + 1));
			}
		}
	}
	if (!acquired) {
		return fallbackValue;
	}
	const stillOwnsLock = (): boolean => {
		const now = Date.now();
		if (now - acquiredAt >= CATALOG_LOCK_COMMIT_LEASE_MS) {
			return false;
		}
		try {
			const dirSt = fs.lstatSync(lockPath);
			if (!dirSt.isDirectory() || now - dirSt.mtimeMs >= CATALOG_LOCK_COMMIT_LEASE_MS) {
				return false;
			}
			const tokSt = fs.lstatSync(tokenPath);
			return tokSt.isFile() && now - tokSt.mtimeMs < CATALOG_LOCK_COMMIT_LEASE_MS;
		} catch {
			return false;
		}
	};
	try {
		return fn(stillOwnsLock);
	} finally {
		try {
			fs.unlinkSync(tokenPath);
		} catch {
			// 忽略
		}
		try {
			fs.rmdirSync(lockPath);
		} catch {
			// 忽略
		}
	}
}

function cleanupStagingLockDir(stagingDir: string, tokenFileName: string): void {
	try {
		fs.unlinkSync(path.join(stagingDir, tokenFileName));
	} catch {
		// 忽略
	}
	try {
		fs.rmdirSync(stagingDir);
	} catch {
		// 忽略
	}
}

function buildCatalogFileSignature(st: fs.Stats, rawBytes: Buffer): string {
	const hash = crypto.createHash("sha256").update(rawBytes).digest("hex");
	return `exists:${st.ino}:${st.size}:${Math.trunc(st.mtimeMs)}:${hash}`;
}

function readCatalogWithSignature(
	cachePath: string,
): { rawText?: string; signature: string } {
	try {
		const rawBytes = fs.readFileSync(cachePath);
		const st = fs.lstatSync(cachePath);
		return {
			rawText: rawBytes.toString("utf8"),
			signature: buildCatalogFileSignature(st, rawBytes),
		};
	} catch (err) {
		const code = (err as NodeJS.ErrnoException | undefined)?.code;
		if (code === "ENOENT") {
			return { signature: "missing" };
		}
		return { signature: `err:${code ?? "unknown"}` };
	}
}

function captureCatalogFileSignature(cachePath: string): string {
	return readCatalogWithSignature(cachePath).signature;
}

function isSqliteCorruptOrNotDbError(err: unknown): boolean {
	if (!err || typeof err !== "object") return false;
	const rec = err as { code?: unknown; errstr?: unknown; message?: unknown };
	const combined = `${String(rec.code ?? "")} ${String(rec.errstr ?? "")} ${String(rec.message ?? "")}`.toLowerCase();
	return (
		combined.includes("sqlite_notadb") ||
		combined.includes("sqlite_corrupt") ||
		combined.includes("file is not a database") ||
		combined.includes("database disk image is malformed") ||
		combined.includes("not a database")
	);
}

function canonicalizeCatalogTxLockKey(dir: string, cachePath: string): string {
	let canonicalDir = path.resolve(dir);
	try {
		canonicalDir = fs.realpathSync(dir);
	} catch {
		// 目录尚未解析或符号链接不可达时回退规范化绝对路径
	}
	return path.join(canonicalDir, `.${path.basename(cachePath)}.tx.db`);
}

interface CatalogTxFileStatFingerprint {
	dev: number;
	ino: number;
	size: number;
	mtimeMs: number;
	ctimeMs: number;
}

function captureTxFileStatFingerprint(txDbPath: string): CatalogTxFileStatFingerprint | undefined {
	try {
		const st = fs.lstatSync(txDbPath);
		if (st.isDirectory()) return undefined;
		return {
			dev: st.dev,
			ino: st.ino,
			size: st.size,
			mtimeMs: st.mtimeMs,
			ctimeMs: st.ctimeMs,
		};
	} catch {
		return undefined;
	}
}

function isSameTxFileStat(
	a: CatalogTxFileStatFingerprint,
	b: CatalogTxFileStatFingerprint,
): boolean {
	return (
		a.dev === b.dev &&
		a.ino === b.ino &&
		a.size === b.size &&
		a.mtimeMs === b.mtimeMs &&
		a.ctimeMs === b.ctimeMs
	);
}

/**
 * 确认 `txDbPath` 在当前仍处于损坏态（既未变为健康库也未被他进程持锁占用）：
 * - 若可打开且 `BEGIN EXCLUSIVE` 正常或报 `SQLITE_BUSY`（说明已被他进程重建并持锁），均返回 `false`，绝不误删健康锁库。
 */
function isCatalogTxDbStillCorrupt(sqlite: NodeSqliteSyncModule, txDbPath: string): boolean {
	let probeDb: import("node:sqlite").DatabaseSync | undefined;
	let inTx = false;
	try {
		probeDb = new sqlite.DatabaseSync(txDbPath);
		probeDb.exec("PRAGMA busy_timeout = 0;");
		probeDb.exec("PRAGMA journal_mode = DELETE;");
		probeDb.exec(
			"CREATE TABLE IF NOT EXISTS catalog_tx_lock (id INTEGER PRIMARY KEY CHECK (id = 1), seq INTEGER NOT NULL DEFAULT 0);",
		);
		probeDb.exec("BEGIN EXCLUSIVE;");
		inTx = true;
		probeDb.exec("ROLLBACK;");
		inTx = false;
		return false;
	} catch (err) {
		return isSqliteCorruptOrNotDbError(err);
	} finally {
		if (probeDb && inTx) {
			try {
				probeDb.exec("ROLLBACK;");
			} catch {
				// 忽略
			}
		}
		if (probeDb) {
			try {
				probeDb.close();
			} catch {
				// 忽略
			}
		}
	}
}

function quarantineCorruptCatalogTxLockDb(
	sqlite: NodeSqliteSyncModule,
	txDbPath: string,
	expectedStat?: CatalogTxFileStatFingerprint,
): void {
	if (!expectedStat) return;
	const healLockDir = `${txDbPath}.heal.lock`;
	let acquiredHealLock = false;
	for (let attempt = 0; attempt < 3; attempt++) {
		try {
			fs.mkdirSync(healLockDir);
			acquiredHealLock = true;
			break;
		} catch (err) {
			const code = (err as NodeJS.ErrnoException | undefined)?.code;
			if (code !== "EEXIST") return;
			try {
				const st = fs.lstatSync(healLockDir);
				if (st.isDirectory() && Date.now() - st.mtimeMs > CATALOG_LOCK_STALE_MS) {
					try {
						fs.rmdirSync(healLockDir);
						continue;
					} catch {
						// 忽略并发清理
					}
				}
			} catch {
				continue;
			}
			sleepSyncBrief(15 * (attempt + 1));
		}
	}
	if (!acquiredHealLock) return;

	try {
		const currentStat = captureTxFileStatFingerprint(txDbPath);
		if (!currentStat || !isSameTxFileStat(currentStat, expectedStat)) {
			// 另一并发进程已完成自愈或替换了新锁库，绝不误删新建的健康锁库
			return;
		}
		if (!isCatalogTxDbStillCorrupt(sqlite, txDbPath)) {
			// 防止 inode 复用或并发重建后的健康/持锁库被误删
			return;
		}
		const quarantinePath = `${txDbPath}.corrupt.${process.pid}.${Date.now()}.${crypto.randomBytes(4).toString("hex")}`;
		let renamed = false;
		try {
			fs.renameSync(txDbPath, quarantinePath);
			renamed = true;
		} catch {
			return;
		}
		if (renamed) {
			for (const suffix of ["-journal", "-wal", "-shm"]) {
				try {
					fs.unlinkSync(`${txDbPath}${suffix}`);
				} catch {
					// 忽略不存在或不可删除的伴随日志
				}
			}
			try {
				fs.unlinkSync(quarantinePath);
			} catch {
				// 忽略临时隔离垃圾清理失败
			}
		}
	} finally {
		try {
			fs.rmdirSync(healLockDir);
		} catch {
			// 忽略
		}
	}
}

/**
 * 基于操作系统内核维护生命周期的跨进程事务互斥锁（优先使用 Node 内置 `node:sqlite` 的 `BEGIN EXCLUSIVE` 内核排他锁）：
 * - 锁生命周期由 OS 内核（Linux/macOS POSIX `fcntl` / Windows `LockFileEx`）直接托管，彻底消除用户态锁陈旧超时与
 *   `verifyBeforeCommit` 到 `renameSync` 之间的失锁覆盖窗口（P1-1）：只要持有进程存活，即使在 `renameSync` 前长时暂停，
 *   其他进程也无法抢占提交；持有进程若崩溃退出，内核自动释放锁永不死锁；
 * - 伴随锁库 `.${basename}.tx.db` 保留原地复用确保 inode 稳定；遇头损坏（`SQLITE_NOTADB`）或 B-tree 损坏（`SQLITE_CORRUPT`）
 *   时按 inode 校验原子隔离自愈重建，杜绝损坏锁库永久阻塞写盘；同时兼容检测外部遗留 `${cachePath}.lock`；
 * - 仅在运行环境不支持 `node:sqlite` 时退回目录锁降级路径。
 */
function withCatalogFileLockSync<T>(
	cachePath: string,
	fn: (stillOwnsLock: () => boolean) => T,
	fallbackValue: T,
): T {
	const dir = path.dirname(cachePath);
	try {
		fs.mkdirSync(dir, { recursive: true });
	} catch {
		return fallbackValue;
	}

	const sqlite = loadNodeSqliteSync();
	if (!sqlite) {
		return withCatalogDirectoryFallbackLockSync(cachePath, fn, fallbackValue);
	}

	const txDbPath = path.join(dir, `.${path.basename(cachePath)}.tx.db`);
	const txLockKey = canonicalizeCatalogTxLockKey(dir, cachePath);
	if (activeCatalogTxLockPaths.has(txLockKey)) {
		return fallbackValue;
	}

	let db: import("node:sqlite").DatabaseSync | undefined;
	let inTransaction = false;
	activeCatalogTxLockPaths.add(txLockKey);
	try {
		let acquired = false;
		for (let attempt = 0; attempt < 2; attempt++) {
			const preOpenStat = captureTxFileStatFingerprint(txDbPath);

			try {
				db = new sqlite.DatabaseSync(txDbPath);
				db.exec(`PRAGMA busy_timeout = ${CATALOG_SQLITE_LOCK_BUSY_TIMEOUT_MS};`);
				db.exec("PRAGMA journal_mode = DELETE;");
				db.exec(
					"CREATE TABLE IF NOT EXISTS catalog_tx_lock (id INTEGER PRIMARY KEY CHECK (id = 1), seq INTEGER NOT NULL DEFAULT 0);",
				);
				db.exec("BEGIN EXCLUSIVE;");
				inTransaction = true;
				// 执行实质写操作确保 OS 内核排他文件锁（fcntl/LockFileEx）立即生效至 COMMIT/close
				db.exec(
					"INSERT INTO catalog_tx_lock (id, seq) VALUES (1, 1) ON CONFLICT(id) DO UPDATE SET seq = seq + 1;",
				);
				acquired = true;
				break;
			} catch (err) {
				if (db && inTransaction) {
					try {
						db.exec("ROLLBACK;");
					} catch {
						// 忽略
					}
					inTransaction = false;
				}
				if (db) {
					try {
						db.close();
					} catch {
						// 忽略
					}
					db = undefined;
				}
				if (attempt === 0 && isSqliteCorruptOrNotDbError(err)) {
					quarantineCorruptCatalogTxLockDb(sqlite, txDbPath, preOpenStat);
					continue;
				}
				return fallbackValue;
			}
		}

		if (!acquired) {
			return fallbackValue;
		}

		// 兼容旧版外部进程或无 node:sqlite 降级进程持有的活跃 .lock 文件/目录锁（带短时退避重试，绝不强拆活跃外部锁）
		const legacyLockPath = `${cachePath}.lock`;
		let noActiveLegacy = false;
		for (let legacyAttempt = 0; legacyAttempt < 4; legacyAttempt++) {
			if (ensureNoActiveLegacyLock(legacyLockPath)) {
				noActiveLegacy = true;
				break;
			}
			if (legacyAttempt < 3) {
				sleepSyncBrief(15 * (legacyAttempt + 1));
			}
		}
		if (!noActiveLegacy) {
			return fallbackValue;
		}

		let lockHeld = true;
		const stillOwnsLock = (): boolean => lockHeld && !fs.existsSync(legacyLockPath);
		try {
			return fn(stillOwnsLock);
		} finally {
			lockHeld = false;
		}
	} catch {
		return fallbackValue;
	} finally {
		if (db && inTransaction) {
			try {
				db.exec("COMMIT;");
			} catch {
				try {
					db.exec("ROLLBACK;");
				} catch {
					// 忽略
				}
			}
		}
		if (db) {
			try {
				db.close();
			} catch {
				// 忽略
			}
		}
		activeCatalogTxLockPaths.delete(txLockKey);
	}
}

export interface ReadCachedCatalogOptions {
	/** 当前账号认证指纹（用于校验磁盘快照归属；若磁盘快照属于另一账号，直接返回 undefined 触发新账号刷新） */
	authFingerprint?: string;
}

/** 读取磁盘缓存的模型探测快照，并自动水合同一账号下未过期的动态观测窗口与 Checkpointer 水位 */
export function readCachedCatalog(
	env: NodeJS.ProcessEnv = process.env,
	options?: ReadCachedCatalogOptions,
): DiscoveredCatalogSnapshot | undefined {
	try {
		const cachePath = resolveModelCachePath(env);
		if (options?.authFingerprint) {
			setActiveObservedAuthFingerprint(options.authFingerprint);
		}
		if (!fs.existsSync(cachePath)) return undefined;
		const raw = JSON.parse(fs.readFileSync(cachePath, "utf8")) as DiscoveredCatalogSnapshot;
		if (raw?.version === 1 && Array.isArray(raw.models) && raw.models.length > 0) {
			// 磁盘快照缺失指纹（历史无归属旧缓存）或明确归属于另一账号：
			// 均拒绝沿用无法证明归属的 tier / 私有模型列表 / updatedAt / 动态容量水位，返回 undefined 触发新账号纯净刷新。
			if (options?.authFingerprint && raw.authFingerprint !== options.authFingerprint) {
				return undefined;
			}
			const probeState = liveProbeStateByCachePath.get(cachePath);
			const effectiveAuthFp = options?.authFingerprint ?? raw.authFingerprint;
			if (effectiveAuthFp) {
				setActiveObservedAuthFingerprint(effectiveAuthFp);
			}
			const authSwitchedFromLastProbe = Boolean(
				options?.authFingerprint &&
					probeState?.lastAuthFingerprint &&
					probeState.lastAuthFingerprint !== options.authFingerprint,
			);
			const skipHydrationForRefresh = Boolean(
				probeState?.refreshingAuth ||
					(authSwitchedFromLastProbe && !raw.authFingerprint),
			);
			if (!skipHydrationForRefresh) {
				hydrateObservedLimitsFromDisk(raw, Date.now(), effectiveAuthFp);
			}
			const calibrated = calibrateModelsForAccount(raw.models, effectiveAuthFp);
			return { ...raw, models: calibrated };
		}
	} catch {
		// 忽略损坏缓存
	}
	return undefined;
}

export interface WriteCachedCatalogOptions {
	/** 在执行最终原子 rename 前执行的最后一道一致性/持锁校验，返回 false 则立即中止提交并清理临时文件 */
	verifyBeforeCommit?: () => boolean;
}

/**
 * 将最新探测到的模型快照原子持久化至缓存目录（仅经由临时文件 `renameSync` 替换，绝不直接覆写目标文件产生半截 JSON）。
 * 返回 `true` 表示确实原子落盘成功，失败时保留原有缓存文件并返回 `false`。
 */
export function writeCachedCatalog(
	snapshot: DiscoveredCatalogSnapshot,
	env: NodeJS.ProcessEnv = process.env,
	options?: WriteCachedCatalogOptions,
): boolean {
	let tmpPath: string | undefined;
	try {
		const cachePath = resolveModelCachePath(env);
		const dir = path.dirname(cachePath);
		fs.mkdirSync(dir, { recursive: true });
		const payload = `${JSON.stringify(snapshot, null, 2)}\n`;
		const writtenTmpPath = path.join(
			dir,
			`.${path.basename(cachePath)}.${process.pid}.${Date.now()}.${Math.random().toString(36).slice(2, 8)}.tmp`,
		);
		tmpPath = writtenTmpPath;
		fs.writeFileSync(writtenTmpPath, payload, "utf8");

		// 兼容 Windows 短暂句柄占用：最多重试 3 次原子 rename；每次提交前先复核持锁围栏，失锁即中止提交绝不覆盖新进程快照
		for (let attempt = 0; attempt < 3; attempt++) {
			if (options?.verifyBeforeCommit && !options.verifyBeforeCommit()) {
				return false;
			}
			try {
				fs.renameSync(writtenTmpPath, cachePath);
				tmpPath = undefined;
				return true;
			} catch (err) {
				const code = (err as NodeJS.ErrnoException | undefined)?.code;
				const retryable = code === "EPERM" || code === "EBUSY" || code === "EACCES";
				if (!retryable || attempt === 2) {
					return false;
				}
				sleepSyncBrief(15 * (attempt + 1));
			}
		}
		return false;
	} catch {
		return false;
	} finally {
		if (tmpPath) {
			try {
				fs.unlinkSync(tmpPath);
			} catch {
				// 忽略清理异常
			}
		}
	}
}

export interface PersistObservedLimitOptions {
	/** 当前账号认证指纹，用于防止把新账号水位写入旧账号快照 */
	authFingerprint?: string;
}

/**
 * 将运行期刚观测到的模型窗口或 Checkpointer 触发水位增量写回本地模型缓存，避免重启后丢失。
 * 磁盘中的 `models[].contextWindow` 始终保留基准容量（不覆盖为学习后的低水位），确保 7 天 TTL 过期后能自动还原。
 * 仅在磁盘缓存已存在、账号一致且包含该模型时加锁合并更新，返回实际落盘结果。
 */
export function persistObservedModelLimitToCatalog(
	modelId: string,
	env: NodeJS.ProcessEnv = process.env,
	options?: PersistObservedLimitOptions,
): boolean {
	try {
		const cachePath = resolveModelCachePath(env);
		if (!fs.existsSync(cachePath)) return false;
		const probeState = liveProbeStateByCachePath.get(cachePath);
		if (probeState?.refreshingAuth) return false;

		return withCatalogFileLockSync(
			cachePath,
			(stillOwnsLock) => {
				const loaded = readCatalogWithSignature(cachePath);
				if (!loaded.rawText) return false;
				const baseSignature = loaded.signature;
				const raw = JSON.parse(loaded.rawText) as DiscoveredCatalogSnapshot;
				if (raw?.version !== 1 || !Array.isArray(raw.models) || raw.models.length === 0) {
					return false;
				}
				if (options?.authFingerprint && raw.authFingerprint !== options.authFingerprint) {
					return false;
				}
				const targetBase = normalizeCheckpointCeilingModelKey(modelId);
				const hasModel = raw.models.some(
					(m) => m.id === modelId || normalizeCheckpointCeilingModelKey(m.id) === targetBase,
				);
				if (!hasModel) {
					return false;
				}

				// 增量单模型合并：严格以锁内最新磁盘数据保留其他模型的观测窗口与学习水位，
				// 仅写入当前目标 modelId（及其基础模型键）的新观测，绝不用本进程旧内存覆盖其他进程的最新落盘值。
				const now = Date.now();
				const effectiveAuthFp = options?.authFingerprint ?? raw.authFingerprint;
				const bucket = observedLimitsByAccount.get(resolveObservedBucketKey(effectiveAuthFp));
				const modelKeys = new Set<string>();
				for (const m of raw.models) {
					modelKeys.add(m.id);
					modelKeys.add(normalizeCheckpointCeilingModelKey(m.id));
				}

				const nextWindows: Record<string, number> = {};
				if (raw.observedWindows && typeof raw.observedWindows === "object") {
					for (const [id, win] of Object.entries(raw.observedWindows)) {
						const norm = normalizeReportedContextWindow(win);
						if (
							norm !== undefined &&
							(modelKeys.has(id) || modelKeys.has(normalizeCheckpointCeilingModelKey(id)))
						) {
							nextWindows[id] = norm;
						}
					}
				}
				const targetWin = bucket?.windows.get(modelId);
				if (targetWin !== undefined) {
					nextWindows[modelId] = targetWin;
				}

				const nextCeilings: Record<string, ObservedCheckpointCeilingRecord> = {};
				if (raw.observedCheckpointCeilings && typeof raw.observedCheckpointCeilings === "object") {
					for (const [id, entry] of Object.entries(raw.observedCheckpointCeilings)) {
						const key = normalizeCheckpointCeilingModelKey(id);
						if (!modelKeys.has(key)) continue;
						const rec: ObservedCheckpointCeilingRecord | undefined =
							typeof entry === "number"
								? { ceiling: Math.floor(entry), updatedAt: raw.updatedAt ?? now }
								: entry && typeof entry === "object"
									? { ceiling: Math.floor(entry.ceiling), updatedAt: entry.updatedAt }
									: undefined;
						if (isFreshObservedCeilingRecord(rec, now)) {
							nextCeilings[key] = rec;
						}
					}
				}
				const memTargetCeiling = bucket?.ceilings.get(targetBase);
				if (isFreshObservedCeilingRecord(memTargetCeiling, now)) {
					const diskTargetCeiling = nextCeilings[targetBase];
					if (diskTargetCeiling) {
						nextCeilings[targetBase] = {
							ceiling: Math.min(diskTargetCeiling.ceiling, memTargetCeiling.ceiling),
							updatedAt: Math.max(diskTargetCeiling.updatedAt, memTargetCeiling.updatedAt),
						};
					} else {
						nextCeilings[targetBase] = {
							ceiling: memTargetCeiling.ceiling,
							updatedAt: memTargetCeiling.updatedAt,
						};
					}
				}

				const nextSnapshot: DiscoveredCatalogSnapshot = {
					version: 1,
					updatedAt: raw.updatedAt,
					...(effectiveAuthFp ? { authFingerprint: effectiveAuthFp } : {}),
					...(raw.tier ? { tier: raw.tier } : {}),
					models: raw.models,
					modelEfforts: raw.modelEfforts ?? {},
					...(Object.keys(nextWindows).length > 0 ? { observedWindows: nextWindows } : {}),
					...(Object.keys(nextCeilings).length > 0
						? { observedCheckpointCeilings: nextCeilings }
						: {}),
				};
				return writeCachedCatalog(nextSnapshot, env, {
					verifyBeforeCommit: () =>
						stillOwnsLock() && captureCatalogFileSignature(cachePath) === baseSignature,
				});
			},
			false,
		);
	} catch {
		return false;
	}
}

const CATALOG_FRESH_TTL_MS = 15_000;
const liveProbeStateByCachePath = new Map<
	string,
	{
		inFlight?: Promise<DiscoveredCatalogSnapshot>;
		inFlightAuthFingerprint?: string;
		lastSnapshot?: DiscoveredCatalogSnapshot;
		lastSnapshotGeneration?: number;
		lastAuthFingerprint?: string;
		lastAt: number;
		probeGeneration: number;
		refreshingAuth?: boolean;
	}
>();

/** 清理进程内在线模型探测短缓存（如 `/agy logout` 后立即失效 15 秒内存缓存，确保后续登录重新探测） */
export function clearLiveCatalogProbeCache(env?: NodeJS.ProcessEnv): void {
	if (env) {
		liveProbeStateByCachePath.delete(resolveModelCachePath(env));
		return;
	}
	liveProbeStateByCachePath.clear();
}

function raceCatalogProbeWithSignal<T>(promise: Promise<T>, signal?: AbortSignal): Promise<T> {
	if (!signal) return promise;
	if (signal.aborted) {
		return Promise.reject(signal.reason ?? new Error("模型探测已取消"));
	}
	return new Promise<T>((resolve, reject) => {
		const onAbort = () => {
			reject(signal.reason ?? new Error("模型探测已取消"));
		};
		signal.addEventListener("abort", onAbort, { once: true });
		promise.then(
			(v) => {
				signal.removeEventListener("abort", onAbort);
				resolve(v);
			},
			(err) => {
				signal.removeEventListener("abort", onAbort);
				reject(err);
			},
		);
	});
}

/**
 * 清理指定会话（如零消息探针或分叉失败副本）的 SQLite 数据库文件。
 * 支持延时异步重试，兼容 Windows 下 `agy acp --worker` 退出前短暂持有文件句柄的场景。
 */
export function removeEmptyProbeSessionFiles(config: BridgeConfig, sessionId: string): void {
	if (!sessionId) return;
	const convDir = resolveAgyConversationsDir(config);
	const tryRemove = (): boolean => {
		let allGone = true;
		for (const suffix of [".db", ".db-wal", ".db-shm", ".db-journal"]) {
			const target = path.join(convDir, `${sessionId}${suffix}`);
			try {
				if (fs.existsSync(target)) {
					fs.unlinkSync(target);
				}
			} catch {
				allGone = false;
			}
		}
		return allGone;
	};

	if (!tryRemove()) {
		setTimeout(() => {
			if (!tryRemove()) {
				setTimeout(() => {
					tryRemove();
				}, 1_200).unref();
			}
		}, 600).unref();
	}
}

export interface ProbeCatalogOptions {
	signal?: AbortSignal;
	force?: boolean;
	/** 是否在探测前主动刷新连接池认证状态（用于 `/agy refresh`、`/agy login` 等显式刷新账号场景） */
	refreshAuth?: boolean;
	/** 可选环境变量覆盖（主要用于隔离模型缓存写入目录，避免测试覆写用户全局缓存） */
	env?: NodeJS.ProcessEnv;
}

/**
 * 在线零配额探测当前账号可用的 AGY 模型与订阅层级。
 * 内置 Singleflight 并发合并与短时新鲜度缓存，彻底杜绝并发刷新产生多个孤儿 worker 与空数据库文件。
 */
export async function probeLiveAntigravityCatalog(
	processManager: AcpProcessManager,
	config: BridgeConfig,
	cwd: string,
	signalOrOptions?: AbortSignal | ProbeCatalogOptions,
): Promise<DiscoveredCatalogSnapshot> {
	const opts: ProbeCatalogOptions =
		signalOrOptions && "aborted" in signalOrOptions
			? { signal: signalOrOptions }
			: (signalOrOptions ?? {});

	if (opts.signal?.aborted) {
		throw opts.signal.reason ?? new Error("模型探测已取消");
	}

	const cacheKey = resolveModelCachePath(opts.env);
	const currentAuthFingerprint = computeAgyAuthStateFingerprint(config);
	let state = liveProbeStateByCachePath.get(cacheKey);
	const authChangedSinceLastProbe =
		state?.lastAuthFingerprint !== undefined &&
		state.lastAuthFingerprint !== currentAuthFingerprint;
	if (
		!opts.force &&
		!opts.refreshAuth &&
		!authChangedSinceLastProbe &&
		state?.lastSnapshot &&
		Date.now() - state.lastAt < CATALOG_FRESH_TTL_MS
	) {
		return state.lastSnapshot;
	}

	if (!state) {
		state = { lastAt: 0, probeGeneration: 0 };
		liveProbeStateByCachePath.set(cacheKey, state);
	}

	let inFlight =
		opts.refreshAuth || state.inFlightAuthFingerprint !== currentAuthFingerprint
			? undefined
			: state.inFlight;
	if (!inFlight) {
		const targetState = state;
		const myGeneration = ++targetState.probeGeneration;
		const isAuthResetProbe = Boolean(opts.refreshAuth || authChangedSinceLastProbe);
		if (isAuthResetProbe) {
			targetState.refreshingAuth = true;
			targetState.lastSnapshot = undefined;
			targetState.lastSnapshotGeneration = undefined;
			targetState.lastAt = 0;
		}
		let runPromise: Promise<DiscoveredCatalogSnapshot> | undefined;
		runPromise = (async (): Promise<DiscoveredCatalogSnapshot> => {
			if (opts.refreshAuth) {
				await processManager.invalidateForAuthRefresh();
			}
			const conn = await processManager.acquire(config, undefined);
			let sessionRes: AcpSessionNewResult;
			try {
				sessionRes = await conn.request<AcpSessionNewResult>(
					"session/new",
					{
						cwd,
						mcpServers: [],
					},
					{ timeoutMs: 20_000 },
				);
			} catch (error) {
				if (isQuotaOrAuthError(error)) {
					processManager.markConnectionAuthStale(conn);
				}
				throw error;
			}

			try {
				const { models, modelEfforts } = aggregateAcpModels(
					sessionRes.models?.availableModels ?? [],
					sessionRes.configOptions ?? [],
				);
				const baseDiscoveredModels = models.length > 0 ? models : getSeedModels();
				const diskModels = stripObservedLimitsForDiskModels(baseDiscoveredModels);

				const resolveSupersededSnapshot = async (): Promise<DiscoveredCatalogSnapshot | undefined> => {
					if (targetState.inFlight && targetState.inFlight !== runPromise) {
						return await targetState.inFlight;
					}
					if (
						targetState.lastSnapshot &&
						targetState.lastSnapshotGeneration === targetState.probeGeneration
					) {
						return targetState.lastSnapshot;
					}
					return undefined;
				};

				// 代次校验：若期间已发起更新的账号刷新探测，优先等待更新代次 inFlight，绝不回传旧账号 lastSnapshot（P1-13）
				if (targetState.probeGeneration !== myGeneration) {
					const superseded = await resolveSupersededSnapshot();
					if (superseded) {
						return superseded;
					}
					return {
						version: 1,
						updatedAt: Date.now(),
						authFingerprint: conn.authFingerprint,
						tier: sessionRes._meta?.antigravity?.tier,
						models: calibrateModelsForAccount(diskModels, conn.authFingerprint),
						modelEfforts,
					};
				}

				const isAuthStillCurrent = (): boolean =>
					!conn.isAuthStale && computeAgyAuthStateFingerprint(config) === currentAuthFingerprint;

				const now = Date.now();
				// 若探测飞行中途外部账号已切换或当前连接认证已失效，放弃写盘与内存回拨，杜绝跨进程覆盖新账号权威缓存（P1-13）
				if (!isAuthStillCurrent()) {
					return {
						version: 1,
						updatedAt: now,
						authFingerprint: conn.authFingerprint,
						tier: sessionRes._meta?.antigravity?.tier,
						models: calibrateModelsForAccount(diskModels, conn.authFingerprint),
						modelEfforts,
					};
				}

				// 认证重置/活跃指纹切换独立于磁盘文件锁执行，避免锁竞争失败时遗留旧账号内存水位（P1-13）
				if (isAuthResetProbe) {
					clearObservedModelLimits(conn.authFingerprint);
				}
				setActiveObservedAuthFingerprint(conn.authFingerprint);

				let finalRuntimeSnapshot: DiscoveredCatalogSnapshot | undefined;
				// 整个读改写合并事务在互斥文件锁内完成，并在提交前校验持锁、代次、认证状态与文件签名，杜绝失锁旧事务或并发覆盖新进程观测
				withCatalogFileLockSync(
					cacheKey,
					(stillOwnsLock) => {
						if (targetState.probeGeneration !== myGeneration || !isAuthStillCurrent()) {
							return false;
						}
						const loaded = readCatalogWithSignature(cacheKey);
						const baseSignature = loaded.signature;
						if (!isAuthResetProbe && loaded.rawText) {
							try {
								const diskRaw = JSON.parse(loaded.rawText) as DiscoveredCatalogSnapshot;
								if (
									diskRaw?.version === 1 &&
									Array.isArray(diskRaw.models) &&
									diskRaw.models.length > 0 &&
									diskRaw.authFingerprint === conn.authFingerprint
								) {
									// 同账号锁内读改写合并：优先尊重锁内磁盘上其他进程刚落盘的最新窗口观测，避免旧内存倒退覆盖
									hydrateObservedLimitsFromDisk(diskRaw, now, conn.authFingerprint, true);
								}
							} catch {
								// 忽略损坏磁盘旧缓存
							}
						}
						const persistedLimits = collectPersistableObservedLimits(
							diskModels,
							conn.authFingerprint,
							now,
						);
						const diskSnapshot: DiscoveredCatalogSnapshot = {
							version: 1,
							updatedAt: now,
							authFingerprint: conn.authFingerprint,
							tier: sessionRes._meta?.antigravity?.tier,
							models: diskModels,
							modelEfforts,
							...persistedLimits,
						};
						const runtimeSnapshot: DiscoveredCatalogSnapshot = {
							...diskSnapshot,
							models: calibrateModelsForAccount(diskModels, conn.authFingerprint),
						};
						finalRuntimeSnapshot = runtimeSnapshot;
						return writeCachedCatalog(diskSnapshot, opts.env, {
							verifyBeforeCommit: () =>
								targetState.probeGeneration === myGeneration &&
								isAuthStillCurrent() &&
								stillOwnsLock() &&
								captureCatalogFileSignature(cacheKey) === baseSignature,
						});
					},
					false,
				);

				if (targetState.probeGeneration !== myGeneration) {
					const superseded = await resolveSupersededSnapshot();
					if (superseded) {
						return superseded;
					}
				}

				const resolvedRuntimeSnapshot: DiscoveredCatalogSnapshot =
					finalRuntimeSnapshot ?? {
						version: 1,
						updatedAt: now,
						authFingerprint: conn.authFingerprint,
						tier: sessionRes._meta?.antigravity?.tier,
						models: calibrateModelsForAccount(diskModels, conn.authFingerprint),
						modelEfforts,
					};
				if (targetState.probeGeneration === myGeneration && isAuthStillCurrent()) {
					targetState.lastSnapshot = resolvedRuntimeSnapshot;
					targetState.lastSnapshotGeneration = myGeneration;
					targetState.lastAuthFingerprint = conn.authFingerprint;
					targetState.lastAt = Date.now();
				}
				return resolvedRuntimeSnapshot;
			} finally {
				if (sessionRes.sessionId) {
					await conn.closeSessionSafe(sessionRes.sessionId);
					removeEmptyProbeSessionFiles(config, sessionRes.sessionId);
				}
			}
		})().finally(() => {
			if (targetState.probeGeneration === myGeneration) {
				targetState.refreshingAuth = false;
			}
			if (targetState.inFlight === runPromise) {
				targetState.inFlight = undefined;
				targetState.inFlightAuthFingerprint = undefined;
			}
		});
		inFlight = runPromise;
		targetState.inFlight = runPromise;
		targetState.inFlightAuthFingerprint = currentAuthFingerprint;
	}

	return raceCatalogProbeWithSignal(inFlight, opts.signal);
}

export interface ResolvedModelSelection {
	/** 传给 configId="model" 的目标模型值 */
	configModelValue: string;
	/** 若使用裸模型 ID + thought_level，则需要同步设定的档位值 */
	configThoughtLevel?: string;
	/** 记录至 AssistantMessage.providerThinkingLevel 的实际生效档位 */
	effectiveEffort?: string;
}

/**
 * 根据用户在 Pi 中选择的模型 ID 与推理档位（`options.reasoning`），
 * 结合当前 ACP 会话实际通告的 `configOptions` 与 `availableModels` 计算精确下发指令。
 */
export function resolveSessionModelSelection(
	requestedModelId: string,
	requestedReasoning: ThinkingLevel | undefined,
	configOptions: readonly AcpConfigOption[] = [],
	availableModels: readonly AcpAvailableModel[] = [],
): ResolvedModelSelection {
	const modelOpt = configOptions.find((o) => o.id === "model");
	const configValues = new Set((modelOpt?.options ?? []).map((c) => c.value));
	const availableIds = new Set(availableModels.map((m) => m.modelId));

	// 收集该模型可用的后缀变体
	const variantEfforts: EffortSuffix[] = [];
	for (const suffix of EFFORT_ORDER) {
		if (availableIds.has(`${requestedModelId}-${suffix}`)) {
			variantEfforts.push(suffix);
		}
	}

	const pickBestEffort = (candidates: readonly string[]): string | undefined => {
		if (candidates.length === 0) return undefined;
		if (requestedReasoning && candidates.includes(requestedReasoning)) {
			return requestedReasoning;
		}
		if (!requestedReasoning) {
			// 用户在 Pi 设为 off 时回退至最低可用档位或默认档位
			if (candidates.includes("low")) return "low";
			return candidates[0];
		}
		// 按档位邻近度就近回退
		const targetIdx = EFFORT_ORDER.indexOf(requestedReasoning as EffortSuffix);
		if (targetIdx !== -1) {
			for (let i = targetIdx; i >= 0; i--) {
				if (candidates.includes(EFFORT_ORDER[i])) return EFFORT_ORDER[i];
			}
			for (let i = targetIdx + 1; i < EFFORT_ORDER.length; i++) {
				if (candidates.includes(EFFORT_ORDER[i])) return EFFORT_ORDER[i];
			}
		}
		return candidates[0];
	};

	// 路径 1：configOptions 包含裸模型 ID（标准双阶段下发）
	if (configValues.has(requestedModelId)) {
		const selfSuffix = splitEffortSuffix(requestedModelId);
		if (selfSuffix && variantEfforts.length === 0) {
			return {
				configModelValue: requestedModelId,
				effectiveEffort: selfSuffix.effort,
			};
		}
		const chosenEffort = pickBestEffort(variantEfforts);
		return {
			configModelValue: requestedModelId,
			configThoughtLevel: chosenEffort ?? requestedReasoning,
			effectiveEffort: chosenEffort ?? requestedReasoning,
		};
	}

	// 路径 2：服务端仅通告后缀展开模型 ID（回退为 ${modelId}-${effort}）
	const chosenEffort = pickBestEffort(variantEfforts) ?? requestedReasoning;
	if (chosenEffort) {
		const suffixed = `${requestedModelId}-${chosenEffort}`;
		if (configValues.has(suffixed) || availableIds.has(suffixed) || configValues.size === 0) {
			return {
				configModelValue: suffixed,
				effectiveEffort: chosenEffort,
			};
		}
	}

	return {
		configModelValue: requestedModelId,
		configThoughtLevel: requestedReasoning,
		effectiveEffort: requestedReasoning,
	};
}
