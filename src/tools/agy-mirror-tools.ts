import * as crypto from "node:crypto";
import { fileURLToPath } from "node:url";
import type { ImageContent, JsonObject, TextContent } from "@earendil-works/pi-ai";
import {
	defineTool,
	generateUnifiedPatch,
	type AgentToolResult,
	type AgentToolUpdateCallback,
	type ExtensionContext,
	type ToolDefinition,
} from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import type {
	AcpElicitationChoiceOption,
	AcpElicitationCreateParams,
	AcpElicitationCreateResult,
	AcpElicitationPropertySchema,
	AcpRequestPermissionParams,
	AcpRequestPermissionResult,
	AcpToolCallContentItem,
	AcpToolCallLocation,
	AcpToolKind,
	AcpToolStatus,
} from "../acp/protocol.ts";
import {
	AGY_MIRROR_TOOL_NAMES,
	type AgyDiffPayload,
	type AgyMirrorToolDetails,
	type AgyMirrorToolName,
	getMirrorToolRenderers,
} from "./agy-renderers.ts";

const MirrorToolParamsSchema = Type.Object(
	{
		title: Type.Optional(Type.String()),
		kind: Type.Optional(Type.String()),
		path: Type.Optional(Type.String()),
		line: Type.Optional(Type.Number()),
		limit: Type.Optional(Type.Number()),
		command: Type.Optional(Type.String()),
		query: Type.Optional(Type.String()),
		agentRole: Type.Optional(Type.String()),
		action: Type.Optional(Type.String()),
		taskId: Type.Optional(Type.String()),
	},
	{ additionalProperties: true },
);

export interface ClassifiedMirrorCall {
	mirrorToolName: AgyMirrorToolName;
	arguments: JsonObject;
}

/** 已转入后台运行的原生命令描述，供上层跟踪其后续终态 */
export interface DetachedMirrorCall {
	toolCallId: string;
	command: string;
	daemon: boolean;
}

/** 从本地只读会话库补全 ACP 漏传的原生工具输出（如 search_web、manage_task 或图片读取）的回调签名 */
export type MirrorToolResultBackfill = (params: {
	agySessionId: string;
	toolCallId: string;
	needsText: boolean;
	needsImages: boolean;
	signal?: AbortSignal;
}) => Promise<{ text?: string; images?: ImageContent[] } | undefined>;

/** 等待后台任务 ID 与日志路径回填的最长时间，超时后按未知处理 */
const BACKGROUND_TASK_INFO_GRACE_MS = 800;
/** 写入 LLM 历史工具结果文本的 Diff 安全上限（防止超大新建/覆写文件撑爆单条消息） */
const MAX_MIRROR_DIFF_TEXT_BYTES = 16_000;
/** 执行全量行级 Diff 计算的前置单文件输入字节保护上限（超出时跳过高耗 LCS 计算，改为头尾摘要） */
const MAX_DIFF_COMPUTE_INPUT_BYTES = 256_000;
/** 单次工具结果中多文件 Diff 累计输入字节保护上限，避免大量小文件叠加阻塞事件循环 */
const MAX_CUMULATIVE_DIFF_COMPUTE_INPUT_BYTES = 512_000;
const BINARY_IMAGE_PLACEHOLDER_REGEX = /^Showing binary file of type image\//i;

function isMeaninglessRawOutput(text: string | undefined): boolean {
	if (!text) return true;
	const trimmed = text.trim();
	return trimmed.length === 0 || trimmed === "{}" || trimmed === "[]" || trimmed === "null";
}

function utf8LeadByteLen(byte: number): number {
	if (byte < 0x80) return 1;
	if ((byte & 0xe0) === 0xc0) return 2;
	if ((byte & 0xf0) === 0xe0) return 3;
	if ((byte & 0xf8) === 0xf0) return 4;
	return 1;
}

function sliceMirrorUtf8PrefixSafe(buf: Buffer, maxBytes: number): string {
	if (maxBytes <= 0 || buf.length === 0) return "";
	if (buf.length <= maxBytes) return buf.toString("utf8");
	let i = maxBytes - 1;
	while (i > 0 && (buf[i] & 0xc0) === 0x80) {
		i--;
	}
	const leadLen = utf8LeadByteLen(buf[i]);
	const end = i + leadLen <= maxBytes ? i + leadLen : i;
	return buf.subarray(0, end).toString("utf8");
}

function sliceMirrorUtf8SuffixSafe(buf: Buffer, maxBytes: number): string {
	if (maxBytes <= 0 || buf.length === 0) return "";
	if (buf.length <= maxBytes) return buf.toString("utf8");
	let start = buf.length - maxBytes;
	while (start < buf.length && (buf[start] & 0xc0) === 0x80) {
		start++;
	}
	return buf.subarray(start).toString("utf8");
}

function truncateMirrorUtf8Middle(text: string, maxBytes: number): string {
	const buf = Buffer.from(text, "utf8");
	const totalBytes = buf.length;
	if (totalBytes <= maxBytes) return text;
	const marker = `\n...[diff truncated in tool result; total ${totalBytes} bytes]...\n`;
	const markerBytes = Buffer.byteLength(marker, "utf8");
	const budget = Math.max(0, maxBytes - markerBytes);
	if (budget < 16) {
		return sliceMirrorUtf8PrefixSafe(buf, maxBytes);
	}
	const headBudget = Math.floor(budget * 0.65);
	const tailBudget = budget - headBudget;
	const head = sliceMirrorUtf8PrefixSafe(buf, headBudget);
	const tail = sliceMirrorUtf8SuffixSafe(buf, tailBudget);
	return `${head}${marker}${tail}`;
}

interface PreparedMirrorDiffEntry {
	item: AgyDiffPayload;
	isLargePreview: boolean;
	rawPatch?: string;
	sectionText: string;
}

/**
 * 单次遍历预计算全部镜像 Diff（共享 512KB 累计输入预算，绝不重复运行 LCS）：
 * - 超出单文件 256KB 或累计 512KB 时标记 `isLargePreview = true`，改为头尾预览；
 * - 常规文件保留未截断的完整 `rawPatch` 供去重校验，彻底避免 16KB 中段截断破坏 hunk 完整性（P1-16）。
 */
function prepareMirrorDiffEntries(diffs: readonly AgyDiffPayload[]): PreparedMirrorDiffEntry[] {
	const entries: PreparedMirrorDiffEntry[] = [];
	let cumulativeInputBytes = 0;
	for (const diffItem of diffs) {
		const oldText = diffItem.oldText ?? "";
		const newText = diffItem.newText ?? "";
		const verb = oldText.length === 0 ? "Created" : "Updated";
		const oldBytes = Buffer.byteLength(oldText, "utf8");
		const newBytes = Buffer.byteLength(newText, "utf8");
		const itemBytes = oldBytes + newBytes;
		if (
			itemBytes > MAX_DIFF_COMPUTE_INPUT_BYTES ||
			cumulativeInputBytes + itemBytes > MAX_CUMULATIVE_DIFF_COMPUTE_INPUT_BYTES
		) {
			const preview = truncateMirrorUtf8Middle(newText, Math.floor(MAX_MIRROR_DIFF_TEXT_BYTES * 0.6));
			entries.push({
				item: diffItem,
				isLargePreview: true,
				sectionText: `${verb} ${diffItem.path} (large file change: ${oldBytes}B -> ${newBytes}B):\n${preview}`,
			});
			continue;
		}
		cumulativeInputBytes += itemBytes;
		// 仅剥离补丁末尾单个换行符，保留最后一个 diff 行的有效尾空格
		const patch = generateUnifiedPatch(diffItem.path, oldText, newText).replace(/\r?\n$/, "");
		if (patch.includes("@@")) {
			entries.push({
				item: diffItem,
				isLargePreview: false,
				rawPatch: patch,
				sectionText: `${verb} ${diffItem.path}:\n${patch}`,
			});
		} else {
			entries.push({
				item: diffItem,
				isLargePreview: false,
				sectionText: `${verb} ${diffItem.path}`,
			});
		}
	}
	return entries;
}

/**
 * 将镜像编辑工具的 Diff 载荷格式化为标准 Unified Diff 文本，供压缩摘要、历史重放与跨模型切换保留代码变更上下文。
 * 单文件超大或多文件累计输入超限时跳过高耗 LCS 计算，改为头尾预览，并保留末行有效尾空格。
 */
export function formatMirrorDiffsAsText(diffs: readonly AgyDiffPayload[]): string {
	const entries = prepareMirrorDiffEntries(diffs);
	return truncateMirrorUtf8Middle(
		entries.map((e) => e.sectionText).join("\n\n"),
		MAX_MIRROR_DIFF_TEXT_BYTES,
	);
}

function isDaemonInput(raw: unknown): boolean {
	const obj = asRecord(raw);
	if (!obj) return false;
	const value = obj.IsDaemon;
	return (
		value === true ||
		(typeof value === "string" && value.trim().toLowerCase() === "true")
	);
}

/** 判断原生命令在模型继续下一步后是否仍会后台运行：守护进程或带完成通知的异步命令 */
export function isBackgroundCommandInput(raw: unknown): boolean {
	const obj = asRecord(raw);
	if (!obj) return false;
	if (isDaemonInput(obj)) return true;
	const timeout = obj.NotificationTimeoutSeconds;
	return typeof timeout === "number" && Number.isFinite(timeout);
}

function asRecord(val: unknown): Record<string, unknown> | undefined {
	if (val && typeof val === "object" && !Array.isArray(val)) {
		return val as Record<string, unknown>;
	}
	return undefined;
}

function pickFirstString(
	obj: Record<string, unknown> | undefined,
	keys: readonly string[],
): string | undefined {
	if (!obj) return undefined;
	for (const k of keys) {
		const v = obj[k];
		if (typeof v === "string" && v.trim().length > 0) {
			return v.trim();
		}
	}
	return undefined;
}

function pickFirstPositiveInt(
	obj: Record<string, unknown> | undefined,
	keys: readonly string[],
): number | undefined {
	if (!obj) return undefined;
	for (const k of keys) {
		const v = obj[k];
		if (typeof v === "number" && Number.isSafeInteger(v) && v >= 1) {
			return v;
		}
		if (typeof v === "string" && /^\d+$/.test(v.trim())) {
			const parsed = Number.parseInt(v.trim(), 10);
			if (Number.isSafeInteger(parsed) && parsed >= 1) {
				return parsed;
			}
		}
	}
	return undefined;
}

function normalizeMirrorFilePath(rawPath: string | undefined): string | undefined {
	if (!rawPath) return undefined;
	const trimmed = rawPath.trim();
	if (!trimmed) return undefined;
	if (/^file:\/\//i.test(trimmed)) {
		try {
			return fileURLToPath(trimmed);
		} catch {
			return trimmed;
		}
	}
	return trimmed;
}

/**
 * 将 AGY 原生 `tool_call` 事件智能归类为对应的 Pi 语义镜像工具与展示参数。
 */
export function classifyAgyToolCall(input: {
	name?: string;
	args?: unknown;
	title?: string;
	kind?: AcpToolKind;
	rawInput?: unknown;
	locations?: AcpToolCallLocation[];
	content?: AcpToolCallContentItem[];
}): ClassifiedMirrorCall {
	const rawInputObj = asRecord(input.rawInput);
	const argsObj = asRecord(input.args);
	const rawObj =
		rawInputObj && argsObj ? { ...argsObj, ...rawInputObj } : (rawInputObj ?? argsObj);
	const lowerName = input.name?.trim().toLowerCase() ?? "";
	const title = input.title?.trim() ?? "";
	const lowerTitle = title.toLowerCase();
	const kind = (input.kind ?? "").toLowerCase();

	const locPath = normalizeMirrorFilePath(input.locations?.[0]?.path);
	const locLine =
		typeof input.locations?.[0]?.line === "number" &&
		Number.isSafeInteger(input.locations[0].line) &&
		input.locations[0].line >= 1
			? input.locations[0].line
			: pickFirstPositiveInt(rawObj, ["StartLine", "start_line", "startLine", "offset", "line"]);
	const explicitLimit = pickFirstPositiveInt(rawObj, ["limit", "Limit", "num_lines", "NumLines"]);
	const endLine = pickFirstPositiveInt(rawObj, ["EndLine", "end_line", "endLine"]);
	const lineLimit =
		explicitLimit ??
		(endLine !== undefined && endLine >= (locLine ?? 1) ? endLine - (locLine ?? 1) + 1 : undefined);
	const filePath =
		locPath ||
		normalizeMirrorFilePath(
			pickFirstString(rawObj, ["Path", "path", "TargetFile", "AbsolutePath", "file_path", "uri"]),
		);
	const command = pickFirstString(rawObj, ["CommandLine", "command", "cmd"]);
	const query = pickFirstString(rawObj, ["Query", "query", "Pattern", "pattern", "SearchPath"]);
	// 仅匹配明确的子代理专属字段，避免普通工具的通用 name / Description 字段误触发 agy_subagent
	const agentRole = pickFirstString(rawObj, [
		"Role",
		"TypeName",
		"SubagentType",
		"subagent_type",
		"agent_role",
	]);

	const hasDiffBlock = Boolean(input.content?.some((item) => item.type === "diff"));
	const isAskQuestionCall = lowerName === "ask_question";
	const isExplicitSubagentTitle =
		lowerTitle.includes("subagent") ||
		lowerTitle.includes("swarm") ||
		lowerTitle.includes("workflow");
	const isExplicitReadName = lowerName === "read_file" || lowerName === "view_file";
	const isTaskManagerCall = lowerName === "manage_task";
	const isDaemonCommand = isDaemonInput(rawObj);

	let mirrorToolName: AgyMirrorToolName = "agy_tool";

	if (isTaskManagerCall) {
		mirrorToolName = "agy_task";
	} else if (isAskQuestionCall || kind === "other") {
		mirrorToolName = "agy_tool";
	} else if (isExplicitSubagentTitle) {
		mirrorToolName = "agy_subagent";
	} else if (isExplicitReadName) {
		mirrorToolName = "agy_read";
	} else if (isDaemonCommand) {
		mirrorToolName = "agy_task";
	} else if (kind === "execute" || command !== undefined || lowerTitle.startsWith("run ")) {
		mirrorToolName = "agy_bash";
	} else if (hasDiffBlock || kind === "edit" || lowerTitle.startsWith("edit")) {
		mirrorToolName = "agy_edit";
	} else if (lowerTitle.startsWith("write") || lowerTitle.startsWith("create ")) {
		mirrorToolName = "agy_write";
	} else if (kind === "read" || lowerTitle.startsWith("read") || lowerTitle.startsWith("view")) {
		mirrorToolName = "agy_read";
	} else if (
		kind === "search" ||
		kind === "fetch" ||
		query !== undefined ||
		lowerTitle.includes("search") ||
		lowerTitle.includes("grep") ||
		lowerTitle.includes("find")
	) {
		mirrorToolName = "agy_search";
	} else if (agentRole !== undefined) {
		mirrorToolName = "agy_subagent";
	}

	const args: Record<string, string | number> = {};
	if (title) args.title = title;
	if (input.kind) args.kind = input.kind;
	if (filePath) args.path = filePath;
	if (typeof locLine === "number") args.line = locLine;
	if (mirrorToolName === "agy_read" && typeof lineLimit === "number") args.limit = lineLimit;
	if (command) args.command = command;
	if (query) args.query = query;
	if (agentRole) args.agentRole = agentRole;
	if (mirrorToolName === "agy_task") {
		const action = pickFirstString(rawObj, ["Action", "action"]);
		const taskId = pickFirstString(rawObj, ["TaskId", "taskId", "task_id"]);
		if (action) args.action = action;
		if (taskId) args.taskId = taskId;
	}

	return {
		mirrorToolName,
		arguments: args,
	};
}

interface TrackedMirrorCallState {
	toolCallId: string;
	agySessionId: string;
	title?: string;
	kind?: string;
	path?: string;
	line?: number;
	limit?: number;
	command?: string;
	query?: string;
	agentRole?: string;
	action?: string;
	taskId?: string;
	logPath?: string;
	rawInput?: unknown;
	daemon?: boolean;
	/** 模型已继续下一步但命令仍在后台运行 */
	detached?: boolean;
	/** 后台任务信息回填或超时后结算 */
	detachReady?: Promise<void>;
	resolveDetachReady?: () => void;
	status: AcpToolStatus;
	contentBlocks: Array<TextContent | ImageContent>;
	diffs: AgyDiffPayload[];
	rawOutputText?: string;
	backfillAttempted?: boolean;
	backfillAbort?: AbortController;
	abortReason?: string;
	/** 不可逆终态锁：一旦进入 failed 或 aborted，绝不允许后续迟到的 completed 覆写回成功 */
	terminalOutcome?: "completed" | "failed" | "aborted";
	/** 会话已彻底退役销毁：在途微任务唤醒后必须直接拒返并跳过墓碑/已消费/索引写回（P1-1） */
	retired?: boolean;
	completed: boolean;
	failed: boolean;
	onUpdate?: AgentToolUpdateCallback<AgyMirrorToolDetails>;
	activeCtx?: ExtensionContext;
	activeSignal?: AbortSignal;
	resolveCompletion?: (result: AgentToolResult<AgyMirrorToolDetails>) => void;
}

function mergeContentItems(
	items: readonly AcpToolCallContentItem[] | undefined,
): { blocks: Array<TextContent | ImageContent>; diffs: AgyDiffPayload[] } {
	const blocks: Array<TextContent | ImageContent> = [];
	const diffs: AgyDiffPayload[] = [];
	if (!items) return { blocks, diffs };

	for (const item of items) {
		if (item.type === "content") {
			if (item.content.type === "text") {
				blocks.push({ type: "text", text: item.content.text });
			} else if (item.content.type === "image") {
				blocks.push({
					type: "image",
					data: item.content.data,
					mimeType: item.content.mimeType,
				});
			}
		} else if (item.type === "diff") {
			diffs.push({
				path: normalizeMirrorFilePath(item.path) ?? item.path,
				oldText: item.oldText ?? "",
				newText: item.newText,
			});
		}
	}
	return { blocks, diffs };
}

function formatRawOutputFallback(rawOutput: unknown): string | undefined {
	if (rawOutput === undefined || rawOutput === null) return undefined;
	if (typeof rawOutput === "string") return rawOutput;
	try {
		return JSON.stringify(rawOutput, null, 2);
	} catch {
		return String(rawOutput);
	}
}

const ANSI_CSI_SEQUENCE = /\u001b\[[0-?]*[ -/]*[@-~]/g;
const TERMINAL_SPINNER_CHAR = /[⣾⣽⣻⢿⡿⣟⣯⣷⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏]/;
const TERMINAL_SPINNER_FRAME = /^[⣾⣽⣻⢿⡿⣟⣯⣷⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏]+$/;

function isTerminalSpinnerFrame(segment: string): boolean {
	const visibleText = segment.replace(ANSI_CSI_SEQUENCE, "").trim();
	return TERMINAL_SPINNER_FRAME.test(visibleText);
}

/** 移除命令行加载动画帧，保留同一输出中的正常文本及与动画无关的回车进度 */
export function stripTerminalSpinnerFrames(text: string): string {
	if (!TERMINAL_SPINNER_CHAR.test(text)) return text;

	const rawLines = text.split("\n");
	let frameCount = 0;
	let hasCarriageReturnFrame = false;
	for (const rawLine of rawLines) {
		const segments = rawLine.split("\r");
		for (const segment of segments) {
			if (!isTerminalSpinnerFrame(segment)) continue;
			frameCount++;
			if (segments.length > 1) hasCarriageReturnFrame = true;
		}
	}

	// 单独的盲文字符也可能是正常输出；仅在出现回车覆盖或多帧序列时按动画处理
	if (!hasCarriageReturnFrame && frameCount < 2) return text;

	const cleanedLines: string[] = [];
	for (const rawLine of rawLines) {
		if (!TERMINAL_SPINNER_CHAR.test(rawLine)) {
			cleanedLines.push(rawLine);
			continue;
		}

		const segments = rawLine.split("\r");
		if (!segments.some(isTerminalSpinnerFrame)) {
			cleanedLines.push(rawLine);
			continue;
		}

		const keptSegments = segments.filter((segment) => {
			if (isTerminalSpinnerFrame(segment)) return false;
			return segment.replace(ANSI_CSI_SEQUENCE, "").trim().length > 0;
		});
		if (keptSegments.length === 0) continue;

		const trailingCarriageReturn = rawLine.endsWith("\r") ? "\r" : "";
		cleanedLines.push(`${keptSegments.join("\r")}${trailingCarriageReturn}`);
	}

	return cleanedLines.join("\n");
}

type ElicitationChoiceValue = string | number | boolean;

interface ElicitationChoiceOption {
	value: ElicitationChoiceValue;
	label: string;
}

interface CompanionOtherField {
	key: string;
	schema: AcpElicitationPropertySchema;
}

const ELICITATION_OTHER_CHOICE_LABEL = "✎ 其他 (自定义输入)...";

function isPrimitiveChoiceValue(val: unknown): val is ElicitationChoiceValue {
	return typeof val === "string" || typeof val === "number" || typeof val === "boolean";
}

function extractTitledChoiceOptions(
	items: readonly AcpElicitationChoiceOption[] | undefined,
): ElicitationChoiceOption[] {
	if (!Array.isArray(items)) return [];
	const parsed: ElicitationChoiceOption[] = [];
	for (const item of items) {
		if (!item || typeof item !== "object") continue;
		const title = typeof item.title === "string" ? item.title.trim() : "";
		if (isPrimitiveChoiceValue(item.const)) {
			parsed.push({
				value: item.const,
				label: title || String(item.const),
			});
		} else if (title.length > 0) {
			parsed.push({ value: title, label: title });
		}
	}
	return parsed;
}

function extractEnumChoiceOptions(
	values: readonly unknown[] | undefined,
	names: readonly string[] | undefined,
): ElicitationChoiceOption[] {
	if (!Array.isArray(values)) return [];
	const hasMatchingNames = Array.isArray(names) && names.length === values.length;
	const parsed: ElicitationChoiceOption[] = [];
	for (let i = 0; i < values.length; i++) {
		const rawVal = values[i];
		if (!isPrimitiveChoiceValue(rawVal)) continue;
		const rawName = hasMatchingNames && typeof names[i] === "string" ? names[i].trim() : "";
		parsed.push({
			value: rawVal,
			label: rawName || String(rawVal),
		});
	}
	return parsed;
}

/** 从 MCP/ACP Elicitation 字段定义中解析单选或多选候选列表 */
function extractChoiceSchema(
	propSchema: AcpElicitationPropertySchema,
): { multiple: boolean; options: ElicitationChoiceOption[] } | undefined {
	if (propSchema.type === "array") {
		const items = propSchema.items;
		if (!items) return undefined;
		const options =
			extractTitledChoiceOptions(items.anyOf).length > 0
				? extractTitledChoiceOptions(items.anyOf)
				: extractTitledChoiceOptions(items.oneOf).length > 0
					? extractTitledChoiceOptions(items.oneOf)
					: extractEnumChoiceOptions(items.enum, items.enumNames);
		return options.length > 0 ? { multiple: true, options } : undefined;
	}

	const options =
		extractTitledChoiceOptions(propSchema.oneOf).length > 0
			? extractTitledChoiceOptions(propSchema.oneOf)
			: extractTitledChoiceOptions(propSchema.anyOf).length > 0
				? extractTitledChoiceOptions(propSchema.anyOf)
				: extractEnumChoiceOptions(propSchema.enum, propSchema.enumNames);
	return options.length > 0 ? { multiple: false, options } : undefined;
}

/** 为存在重名标题的选项附加区分标识，确保选择器按字符串回传时索引无歧义 */
function buildDistinctChoiceLabels(options: readonly ElicitationChoiceOption[]): string[] {
	const counts = new Map<string, number>();
	for (const opt of options) {
		counts.set(opt.label, (counts.get(opt.label) ?? 0) + 1);
	}
	const seen = new Set<string>();
	return options.map((opt, idx) => {
		let label = (counts.get(opt.label) ?? 0) > 1 ? `${opt.label} (${String(opt.value)})` : opt.label;
		if (seen.has(label)) {
			label = `${label} #${idx + 1}`;
		}
		seen.add(label);
		return label;
	});
}

function makeUniqueMenuLabel(base: string, existing: readonly string[]): string {
	let candidate = base;
	let suffix = 2;
	while (existing.includes(candidate)) {
		candidate = `${base} (${suffix++})`;
	}
	return candidate;
}

/**
 * 将 `q1`, `q10`, `q1_other`, `q2` 等按自然题号重排，修正 Go JSON 对 Map 键按字典序输出导致的乱序；
 * 非 `qN` 字段保持原有相对顺序不变。
 */
function sortElicitationEntries(
	entries: Array<[string, AcpElicitationPropertySchema]>,
): Array<[string, AcpElicitationPropertySchema]> {
	const indexedQSlots: number[] = [];
	const qEntries: Array<{
		entry: [string, AcpElicitationPropertySchema];
		num: number;
		isOther: boolean;
	}> = [];

	entries.forEach((entry, idx) => {
		const m = /^q(\d+)(_other)?$/.exec(entry[0]);
		if (!m) return;
		indexedQSlots.push(idx);
		qEntries.push({
			entry,
			num: Number.parseInt(m[1], 10),
			isOther: Boolean(m[2]),
		});
	});

	if (qEntries.length <= 1) return entries;
	qEntries.sort((a, b) => (a.num !== b.num ? a.num - b.num : Number(a.isOther) - Number(b.isOther)));

	const sorted = [...entries];
	for (let i = 0; i < indexedQSlots.length; i++) {
		sorted[indexedQSlots[i]] = qEntries[i].entry;
	}
	return sorted;
}

function buildOtherPromptTitle(
	message: string | undefined,
	baseFieldTitle: string,
	otherSchema: AcpElicitationPropertySchema,
): string {
	const desc = otherSchema.description?.trim();
	const customTitle =
		otherSchema.title && otherSchema.title.trim() !== "Other" ? otherSchema.title.trim() : "";
	const detail = desc || customTitle || `${baseFieldTitle}（自定义回答）`;
	return message ? `${message} — ${detail}` : detail;
}

interface MirrorCallTombstone {
	kind: "failed" | "aborted";
	reason: string;
}

const MAX_RETAINED_MIRROR_SESSIONS = 64;
const MAX_CONSUMED_CALLS_PER_SESSION = 2048;
const UNIFIED_DIFF_HUNK_LINE_REGEX = /^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@/;

function makeScopedCallKey(agySessionId: string, toolCallId: string): string {
	return `${agySessionId}\0${toolCallId}`;
}

function hashScopedCallKey(agySessionId: string, toolCallId: string): string {
	return crypto
		.createHash("sha256")
		.update(agySessionId)
		.update("\0")
		.update(toolCallId)
		.digest("hex")
		.slice(0, 32);
}

function normalizeDiffHeaderPath(rawPath: string): string {
	return rawPath.replace(/\\/g, "/");
}

function matchesUnifiedDiffHeaderLine(
	line: string,
	prefix: "---" | "+++",
	filePath: string,
	allowDevNull = false,
): boolean {
	const plainPrefix = `${prefix} `;
	if (!line.startsWith(plainPrefix)) {
		return false;
	}
	const rest = line.slice(plainPrefix.length);
	const tabIdx = rest.indexOf("\t");
	const headerPath = normalizeDiffHeaderPath(tabIdx >= 0 ? rest.slice(0, tabIdx) : rest);
	if (allowDevNull && headerPath === "/dev/null") {
		return true;
	}
	const normalizedTarget = normalizeDiffHeaderPath(filePath);
	const altPrefix = prefix === "---" ? "a/" : "b/";
	return headerPath === normalizedTarget || headerPath === `${altPrefix}${normalizedTarget}`;
}

function parseUnifiedDiffHunkHeader(
	line: string,
): { oldCount: number; newCount: number } | undefined {
	const match = UNIFIED_DIFF_HUNK_LINE_REGEX.exec(line);
	if (!match) return undefined;
	const oldCount = match[2] !== undefined ? Number.parseInt(match[2], 10) : 1;
	const newCount = match[4] !== undefined ? Number.parseInt(match[4], 10) : 1;
	if (!Number.isFinite(oldCount) || !Number.isFinite(newCount) || oldCount < 0 || newCount < 0) {
		return undefined;
	}
	return { oldCount, newCount };
}

/**
 * 依据 Unified Diff hunk 头部的精确行计数提取全部增删补丁行与尾换行标记：
 * - 在 `oldRemaining > 0 || newRemaining > 0` 期间，以 `--- ` 或 `+++ ` 开头的行分别属于删除 `-- ...`
 *   （如 SQL/Lua 注释、CLI 参数）与新增 `++ ...` 的真实补丁行，绝不提前截断 hunk 误吞后续差异（P2-1）；
 * - 保留紧随 `-`/`+` 行的 `\ No newline at end of file`（含 hunk 末行之后），区分增/删尾换行方向（P2-7）。
 */
function extractUnifiedDiffChangeLines(sectionLines: readonly string[]): string[] {
	const changes: string[] = [];
	let oldRemaining = 0;
	let newRemaining = 0;
	let lastWasChangeLine = false;
	for (const line of sectionLines) {
		if (line === "\\ No newline at end of file") {
			if (lastWasChangeLine) {
				changes.push(line);
			}
			lastWasChangeLine = false;
			continue;
		}
		if (oldRemaining === 0 && newRemaining === 0) {
			lastWasChangeLine = false;
			const hunk = parseUnifiedDiffHunkHeader(line);
			if (hunk) {
				oldRemaining = hunk.oldCount;
				newRemaining = hunk.newCount;
			}
			continue;
		}
		if (line.startsWith("-") && oldRemaining > 0) {
			changes.push(line);
			oldRemaining--;
			lastWasChangeLine = true;
			continue;
		}
		if (line.startsWith("+") && newRemaining > 0) {
			changes.push(line);
			newRemaining--;
			lastWasChangeLine = true;
			continue;
		}
		if ((line.startsWith(" ") || line === "") && oldRemaining > 0 && newRemaining > 0) {
			oldRemaining--;
			newRemaining--;
			lastWasChangeLine = false;
			continue;
		}
		// 异常截断行：重置 hunk 状态并尝试把该行作为新 hunk 头解析
		oldRemaining = 0;
		newRemaining = 0;
		lastWasChangeLine = false;
		const nextHunk = parseUnifiedDiffHunkHeader(line);
		if (nextHunk) {
			oldRemaining = nextHunk.oldCount;
			newRemaining = nextHunk.newCount;
		}
	}
	return changes;
}

function findUnifiedDiffSectionEnd(lines: readonly string[], startIdx: number): number {
	let oldRemaining = 0;
	let newRemaining = 0;
	for (let j = startIdx; j < lines.length; j++) {
		const line = lines[j];
		if (line === "\\ No newline at end of file") {
			continue;
		}
		if (oldRemaining === 0 && newRemaining === 0) {
			if (line.startsWith("--- ") && j + 1 < lines.length && lines[j + 1].startsWith("+++ ")) {
				return j;
			}
			const hunk = parseUnifiedDiffHunkHeader(line);
			if (hunk) {
				oldRemaining = hunk.oldCount;
				newRemaining = hunk.newCount;
			}
			continue;
		}
		if (line.startsWith("-") && oldRemaining > 0) {
			oldRemaining--;
			continue;
		}
		if (line.startsWith("+") && newRemaining > 0) {
			newRemaining--;
			continue;
		}
		if ((line.startsWith(" ") || line === "") && oldRemaining > 0 && newRemaining > 0) {
			oldRemaining--;
			newRemaining--;
			continue;
		}
		oldRemaining = 0;
		newRemaining = 0;
		if (line.startsWith("--- ") && j + 1 < lines.length && lines[j + 1].startsWith("+++ ")) {
			return j;
		}
		const nextHunk = parseUnifiedDiffHunkHeader(line);
		if (nextHunk) {
			oldRemaining = nextHunk.oldCount;
			newRemaining = nextHunk.newCount;
		}
	}
	return lines.length;
}

function areStringArraysEqual(a: readonly string[], b: readonly string[]): boolean {
	if (a.length === 0 || a.length !== b.length) {
		return false;
	}
	for (let i = 0; i < a.length; i++) {
		if (a[i] !== b[i]) {
			return false;
		}
	}
	return true;
}

function textAlreadyContainsUnifiedDiffForAll(
	existingText: string,
	preparedEntries: readonly PreparedMirrorDiffEntry[],
): boolean {
	if (!existingText || preparedEntries.length === 0) {
		return false;
	}
	const lines = existingText.split(/\r?\n/);
	return preparedEntries.every((entry) => {
		const d = entry.item;
		// 大文件或超 512KB 累计计算预算的预览摘要绝不按 Unified Diff 解析，仅当正文完整包含该预览时去重（P1-16）
		if (entry.isLargePreview || !entry.rawPatch) {
			return existingText.includes(entry.sectionText);
		}
		const oldEmpty = (d.oldText ?? "").length === 0;
		const newEmpty = (d.newText ?? "").length === 0;
		// 先扫描是否存在同文件 Diff 头，未命中时零开销直接返回 false（P1-16）
		const candidateHeaderIndices: number[] = [];
		for (let i = 0; i < lines.length - 1; i++) {
			if (
				matchesUnifiedDiffHeaderLine(lines[i], "---", d.path, oldEmpty) &&
				matchesUnifiedDiffHeaderLine(lines[i + 1], "+++", d.path, newEmpty)
			) {
				candidateHeaderIndices.push(i);
			}
		}
		if (candidateHeaderIndices.length === 0) {
			return false;
		}
		// 对未截断原始补丁跳过首两行文件头后提取权威差异行，避免 16KB 截断丢弃后续 hunk（P1-16）
		const rawPatchLines = entry.rawPatch.split(/\r?\n/);
		const bodyStart =
			rawPatchLines.length >= 2 &&
			rawPatchLines[0].startsWith("--- ") &&
			rawPatchLines[1].startsWith("+++ ")
				? 2
				: 0;
		const expectedChanges = extractUnifiedDiffChangeLines(rawPatchLines.slice(bodyStart));
		if (expectedChanges.length === 0) {
			return existingText.includes(entry.sectionText);
		}
		for (const i of candidateHeaderIndices) {
			const end = findUnifiedDiffSectionEnd(lines, i + 2);
			const existingChanges = extractUnifiedDiffChangeLines(lines.slice(i + 2, end));
			// 要求同文件增删行序列及尾换行标记严格等价（禁止夹带额外伪造增删行时吞掉权威结构化 Diff，P2-2 / P2-7）
			if (areStringArraysEqual(existingChanges, expectedChanges)) {
				return true;
			}
		}
		return false;
	});
}

export interface MirrorCallSessionScope {
	mode: "explicit";
	agySessionId: string | undefined;
}

export interface RegisterOrUpdateCallOptions {
	/** 设为 `true` 表示来自 `tool_call_update` 的迟到/增量更新：若不存在活跃调用则直接忽略，绝不凭空重建无人消费状态（P1-3） */
	isUpdateOnly?: boolean;
}

/**
 * 模式 A 镜像工具状态中枢，同时承载：
 * 1. `tool_call` / `tool_call_update` 与 `Mirror.execute()` 的跨循环实时同步；
 * 2. 并发 `session/request_permission` 与 `elicitation/create` 的 FIFO 互斥弹窗队列；
 * 3. `elicitation/create` 到 Pi 原生 `ctx.ui.select` / `ctx.ui.input` 的结构化表单映射。
 */
export class AgyTurnMirrorBroker {
	/** 以 `(agySessionId, toolCallId)` 复合键独立存储活跃调用，彻底隔离跨会话交错复用同一 toolCallId（P0-2） */
	private readonly calls = new Map<string, TrackedMirrorCallState>();
	/** 按 agySessionId 分桶保存不可逆 failed / aborted 详细终态墓碑（单会话内不设小容量淘汰上限，消费后不删除） */
	private readonly sessionTombstones = new Map<string, Map<string, MirrorCallTombstone>>();
	/** 超出详细墓碑会话上限后降级保留的轻量 128-bit 不可逆终态指纹（随 retireSession / retireConnection 完整回收，杜绝驱逐后复活） */
	private readonly evictedTombstoneDigests = new Set<string>();
	/** 按 agySessionId 索引已降级的指纹列表，便于会话或连接销毁时精准回收（P1-3） */
	private readonly evictedDigestsBySession = new Map<string, string[]>();
	/** 按 agySessionId 记录已成功消费完结的 toolCallId，阻止同会话重复迟到 completed 重建无人消费状态（P1-3） */
	private readonly consumedCallsBySession = new Map<string, Set<string>>();
	/** 超出详细已消费集合会话上限或单会话上限后降级保留的轻量 128-bit 已消费指纹（随 retireSession 完整回收，杜绝驱逐后迟到 completed 重建僵尸） */
	private readonly evictedConsumedDigests = new Set<string>();
	/** 按 agySessionId 索引已降级的已消费指纹列表，便于会话退役时彻底回收 */
	private readonly evictedConsumedDigestsBySession = new Map<string, string[]>();
	/** 正在 `executeMirrorCall` 异步在途等待中的状态集合，确保 `retireSession` 即使在 `abortSessionCalls` 之后调用也能标记全部在途微任务已退役 */
	private readonly inFlightStatesBySession = new Map<string, Set<TrackedMirrorCallState>>();
	/** 按连接代次记录归属的 agySessionId 集合，连接断开时一键回收全部会话墓碑与状态（P1-3） */
	private readonly sessionsByConnection = new Map<string, Set<string>>();
	/** 记录每个 toolCallId 关联的会话注册顺序（成功消费、驱逐与会话退役时即时清理，杜绝索引泄漏 P1-3） */
	private readonly callIdSessionOrder = new Map<string, string[]>();
	private fallbackUiContext?: ExtensionContext;
	private fallbackUiOwnerSessionId?: string;
	private uiContextOwnershipChecker?: (ctx: ExtensionContext, agySessionId: string) => boolean;
	private uiDialogMutex: Promise<void> = Promise.resolve();
	private detachedCallListener?: (agySessionId: string, calls: DetachedMirrorCall[]) => void;
	private toolResultBackfill?: MirrorToolResultBackfill;

	private addCallSessionRef(toolCallId: string, agySessionId: string): void {
		const list = this.callIdSessionOrder.get(toolCallId);
		if (!list) {
			this.callIdSessionOrder.set(toolCallId, [agySessionId]);
			return;
		}
		const idx = list.indexOf(agySessionId);
		if (idx >= 0) {
			list.splice(idx, 1);
		}
		list.push(agySessionId);
	}

	/** 仅当该会话尚未在归属顺序中时补入（不提升旧会话优先级，避免取消旧会话压过较新会话） */
	private ensureCallSessionRef(toolCallId: string, agySessionId: string): void {
		const list = this.callIdSessionOrder.get(toolCallId);
		if (!list) {
			this.callIdSessionOrder.set(toolCallId, [agySessionId]);
			return;
		}
		if (!list.includes(agySessionId)) {
			list.push(agySessionId);
		}
	}

	private removeCallSessionRef(toolCallId: string, agySessionId: string): void {
		const list = this.callIdSessionOrder.get(toolCallId);
		if (!list) return;
		const idx = list.indexOf(agySessionId);
		if (idx >= 0) {
			list.splice(idx, 1);
		}
		if (list.length === 0) {
			this.callIdSessionOrder.delete(toolCallId);
		}
	}

	private getSessionTombstone(
		agySessionId: string,
		toolCallId: string,
	): MirrorCallTombstone | undefined {
		const detailed = this.sessionTombstones.get(agySessionId)?.get(toolCallId);
		if (detailed) return detailed;
		if (this.evictedTombstoneDigests.has(hashScopedCallKey(agySessionId, toolCallId))) {
			return {
				kind: "failed",
				reason: "Mirror tool call state unavailable or evicted",
			};
		}
		return undefined;
	}

	private recordTerminalTombstone(
		agySessionId: string,
		toolCallId: string,
		kind: "failed" | "aborted",
		reason: string,
	): void {
		let bucket = this.sessionTombstones.get(agySessionId);
		if (bucket) {
			// 刷新会话 LRU 顺序
			this.sessionTombstones.delete(agySessionId);
			this.sessionTombstones.set(agySessionId, bucket);
		} else {
			bucket = new Map<string, MirrorCallTombstone>();
			this.sessionTombstones.set(agySessionId, bucket);
			while (this.sessionTombstones.size > MAX_RETAINED_MIRROR_SESSIONS) {
				const oldestSid = this.sessionTombstones.keys().next().value;
				if (oldestSid === undefined) break;
				const evicted = this.sessionTombstones.get(oldestSid);
				this.sessionTombstones.delete(oldestSid);
				if (evicted) {
					let digestList = this.evictedDigestsBySession.get(oldestSid);
					if (!digestList) {
						digestList = [];
						this.evictedDigestsBySession.set(oldestSid, digestList);
					}
					for (const cid of evicted.keys()) {
						const digest = hashScopedCallKey(oldestSid, cid);
						if (!this.evictedTombstoneDigests.has(digest)) {
							this.evictedTombstoneDigests.add(digest);
							digestList.push(digest);
						}
						this.removeCallSessionRef(cid, oldestSid);
					}
				}
			}
		}
		const prev = bucket.get(toolCallId);
		if (!prev) {
			bucket.set(toolCallId, { kind, reason });
		} else if (
			prev.kind === kind &&
			(prev.reason === "Tool execution failed" || prev.reason === "Cancelled") &&
			reason &&
			reason !== prev.reason
		) {
			bucket.set(toolCallId, { kind, reason });
		}
		this.ensureCallSessionRef(toolCallId, agySessionId);
	}

	private lockStateTerminalFailure(
		state: TrackedMirrorCallState,
		kind: "failed" | "aborted",
		reason: string,
		removeFromCalls = true,
	): void {
		state.completed = true;
		state.failed = true;
		state.status = "failed";
		state.terminalOutcome = kind;
		state.abortReason = state.abortReason || reason;
		state.resolveCompletion = undefined;
		state.backfillAbort?.abort();
		if (!state.retired) {
			this.recordTerminalTombstone(state.agySessionId, state.toolCallId, kind, state.abortReason);
		}
		const scopedKey = makeScopedCallKey(state.agySessionId, state.toolCallId);
		if (removeFromCalls && this.calls.get(scopedKey) === state) {
			this.calls.delete(scopedKey);
		}
		if (state.retired) {
			this.removeCallSessionRef(state.toolCallId, state.agySessionId);
		}
	}

	private findLatestActiveCallByToolCallId(
		toolCallId: string,
		strictSessionId?: string,
	): TrackedMirrorCallState | undefined {
		if (strictSessionId) {
			return this.calls.get(makeScopedCallKey(strictSessionId, toolCallId));
		}
		const order = this.callIdSessionOrder.get(toolCallId);
		if (!order) return undefined;
		for (let i = order.length - 1; i >= 0; i--) {
			const cand = this.calls.get(makeScopedCallKey(order[i], toolCallId));
			if (cand) return cand;
		}
		return undefined;
	}

	private findLatestTombstoneByToolCallId(
		toolCallId: string,
		strictSessionId?: string,
	): { agySessionId: string; tombstone: MirrorCallTombstone } | undefined {
		if (strictSessionId) {
			const exact = this.getSessionTombstone(strictSessionId, toolCallId);
			return exact ? { agySessionId: strictSessionId, tombstone: exact } : undefined;
		}
		const order = this.callIdSessionOrder.get(toolCallId);
		if (!order) return undefined;
		for (let i = order.length - 1; i >= 0; i--) {
			const sid = order[i];
			const tomb = this.getSessionTombstone(sid, toolCallId);
			if (tomb) return { agySessionId: sid, tombstone: tomb };
		}
		return undefined;
	}

	setFallbackUiContext(ctx: ExtensionContext | undefined, ownerAgySessionId?: string): void {
		this.fallbackUiContext = ctx;
		this.fallbackUiOwnerSessionId = ownerAgySessionId;
	}

	/** 注册 UI 上下文与 AGY 会话的归属校验器，防止未知会话的权限确认请求越界路由到其他会话的 UI（P0-3） */
	setUiContextOwnershipChecker(
		checker: ((ctx: ExtensionContext, agySessionId: string) => boolean) | undefined,
	): void {
		this.uiContextOwnershipChecker = checker;
	}

	/** 绑定 AGY 会话与底层连接标识，供连接销毁时统一回收全部历史状态与墓碑（P1-3） */
	bindSessionToConnection(agySessionId: string, connectionId: string): void {
		if (!agySessionId || !connectionId) return;
		let set = this.sessionsByConnection.get(connectionId);
		if (!set) {
			set = new Set<string>();
			this.sessionsByConnection.set(connectionId, set);
		}
		set.add(agySessionId);
	}

	/**
	 * 在 AGY 会话关闭销毁后彻底回收该会话的全部活跃调用、详细墓碑、降级指纹、已消费记录与反向索引（P1-3）。
	 * 同步标记全部活跃及在途微任务调用为 `retired = true`，防止微任务恢复执行时向已退役会话死灰复燃写回墓碑或索引（P1-1）。
	 */
	retireSession(agySessionId: string, reason = "Session closed"): void {
		if (!agySessionId) return;
		const inFlight = this.inFlightStatesBySession.get(agySessionId);
		if (inFlight) {
			for (const state of Array.from(inFlight)) {
				state.retired = true;
				state.abortReason = state.abortReason || reason;
				state.backfillAbort?.abort();
				const resolver = state.resolveCompletion;
				const detachResolve = state.resolveDetachReady;
				state.resolveCompletion = undefined;
				state.resolveDetachReady = undefined;
				state.completed = true;
				state.failed = true;
				state.status = "failed";
				state.terminalOutcome = "aborted";
				detachResolve?.();
				resolver?.({
					content: [{ type: "text", text: reason }],
					details: { status: "failed" },
				});
			}
		}
		for (const [key, state] of Array.from(this.calls.entries())) {
			if (state.agySessionId !== agySessionId) continue;
			state.retired = true;
			state.abortReason = state.abortReason || reason;
			state.backfillAbort?.abort();
			const resolver = state.resolveCompletion;
			const detachResolve = state.resolveDetachReady;
			state.resolveCompletion = undefined;
			state.resolveDetachReady = undefined;
			state.completed = true;
			state.failed = true;
			state.status = "failed";
			state.terminalOutcome = "aborted";
			this.calls.delete(key);
			this.removeCallSessionRef(state.toolCallId, agySessionId);
			detachResolve?.();
			resolver?.({
				content: [{ type: "text", text: reason }],
				details: { status: "failed" },
			});
		}
		const tombs = this.sessionTombstones.get(agySessionId);
		if (tombs) {
			for (const cid of tombs.keys()) {
				this.removeCallSessionRef(cid, agySessionId);
			}
			this.sessionTombstones.delete(agySessionId);
		}
		const evictedDigests = this.evictedDigestsBySession.get(agySessionId);
		if (evictedDigests) {
			for (const d of evictedDigests) {
				this.evictedTombstoneDigests.delete(d);
			}
			this.evictedDigestsBySession.delete(agySessionId);
		}
		this.consumedCallsBySession.delete(agySessionId);
		const evictedConsumed = this.evictedConsumedDigestsBySession.get(agySessionId);
		if (evictedConsumed) {
			for (const d of evictedConsumed) {
				this.evictedConsumedDigests.delete(d);
			}
			this.evictedConsumedDigestsBySession.delete(agySessionId);
		}
		// 兜底清扫 callIdSessionOrder，保证绝不残留指向已退役会话的悬空引用
		for (const [cid, list] of Array.from(this.callIdSessionOrder.entries())) {
			const idx = list.indexOf(agySessionId);
			if (idx >= 0) {
				list.splice(idx, 1);
				if (list.length === 0) {
					this.callIdSessionOrder.delete(cid);
				}
			}
		}
		for (const [connId, sids] of Array.from(this.sessionsByConnection.entries())) {
			sids.delete(agySessionId);
			if (sids.size === 0) {
				this.sessionsByConnection.delete(connId);
			}
		}
		if (this.fallbackUiOwnerSessionId === agySessionId) {
			this.fallbackUiOwnerSessionId = undefined;
		}
	}

	/** 在底层 ACP 进程连接销毁/替换时，一键回收该连接关联的全部历史会话墓碑与状态（P1-3） */
	retireConnection(connectionId: string): void {
		const sids = this.sessionsByConnection.get(connectionId);
		if (!sids) return;
		for (const sid of Array.from(sids)) {
			this.retireSession(sid);
		}
		this.sessionsByConnection.delete(connectionId);
	}

	private recordEvictedConsumedDigest(agySessionId: string, toolCallId: string): void {
		const digest = hashScopedCallKey(agySessionId, toolCallId);
		if (this.evictedConsumedDigests.has(digest)) return;
		this.evictedConsumedDigests.add(digest);
		let list = this.evictedConsumedDigestsBySession.get(agySessionId);
		if (!list) {
			list = [];
			this.evictedConsumedDigestsBySession.set(agySessionId, list);
		}
		list.push(digest);
	}

	private isCallConsumed(agySessionId: string, toolCallId: string): boolean {
		if (this.consumedCallsBySession.get(agySessionId)?.has(toolCallId)) {
			return true;
		}
		return this.evictedConsumedDigests.has(hashScopedCallKey(agySessionId, toolCallId));
	}

	private recordConsumedCall(agySessionId: string, toolCallId: string): void {
		let bucket = this.consumedCallsBySession.get(agySessionId);
		if (bucket) {
			this.consumedCallsBySession.delete(agySessionId);
			this.consumedCallsBySession.set(agySessionId, bucket);
		} else {
			bucket = new Set<string>();
			this.consumedCallsBySession.set(agySessionId, bucket);
			while (this.consumedCallsBySession.size > MAX_RETAINED_MIRROR_SESSIONS) {
				const oldestSid = this.consumedCallsBySession.keys().next().value;
				if (oldestSid === undefined) break;
				const evictedBucket = this.consumedCallsBySession.get(oldestSid);
				this.consumedCallsBySession.delete(oldestSid);
				if (evictedBucket) {
					for (const cid of evictedBucket) {
						this.recordEvictedConsumedDigest(oldestSid, cid);
					}
				}
			}
		}
		bucket.add(toolCallId);
		while (bucket.size > MAX_CONSUMED_CALLS_PER_SESSION) {
			const oldestCallId = bucket.values().next().value;
			if (oldestCallId === undefined) break;
			bucket.delete(oldestCallId);
			this.recordEvictedConsumedDigest(agySessionId, oldestCallId);
		}
	}

	/** 注册「命令转入后台运行」回调，由协调器接手后续跟踪与界面展示 */
	setDetachedCallListener(
		listener: (agySessionId: string, calls: DetachedMirrorCall[]) => void,
	): void {
		this.detachedCallListener = listener;
	}

	/** 注册只读工具结果回填回调，补偿 ACP 未回传正文的原生工具（如 search_web、manage_task 及图片读取） */
	setToolResultBackfill(backfill: MirrorToolResultBackfill | undefined): void {
		this.toolResultBackfill = backfill;
	}

	registerOrUpdateCall(
		agySessionId: string,
		payload: {
			toolCallId: string;
			name?: string;
			args?: unknown;
			title?: string;
			kind?: AcpToolKind;
			status?: AcpToolStatus;
			rawInput?: unknown;
			rawOutput?: unknown;
			content?: AcpToolCallContentItem[];
			locations?: AcpToolCallLocation[];
		},
		options?: RegisterOrUpdateCallOptions,
	): ClassifiedMirrorCall {
		const classified = classifyAgyToolCall(payload);
		// 仅在同一会话作用域内拦截已锁定不可逆终态（含驱逐降级指纹），绝不复活已失败或已取消调用，同时绝不跨会话污染其他会话；
		// 若该墓碑已驱逐为紧凑指纹，绝不因迟到 failed 重新写回 sessionTombstones 或向 callIdSessionOrder 尾部追加旧会话（P1-15）
		const detailedTombstone = this.sessionTombstones.get(agySessionId)?.get(payload.toolCallId);
		const sameSessionTombstone =
			detailedTombstone ?? this.getSessionTombstone(agySessionId, payload.toolCallId);
		if (sameSessionTombstone) {
			if (
				detailedTombstone &&
				detailedTombstone.kind === "failed" &&
				payload.status === "failed"
			) {
				const rawErr = formatRawOutputFallback(payload.rawOutput);
				if (rawErr && !isMeaninglessRawOutput(rawErr)) {
					this.recordTerminalTombstone(agySessionId, payload.toolCallId, "failed", rawErr);
				}
			}
			return classified;
		}
		// 同一会话中已成功消费完结的调用（含超限降级指纹）绝不因迟到重复 completed 通知重建无人消费的僵尸状态（P1-3）
		if (this.isCallConsumed(agySessionId, payload.toolCallId)) {
			return classified;
		}

		const scopedKey = makeScopedCallKey(agySessionId, payload.toolCallId);
		let state = this.calls.get(scopedKey);

		if (!state) {
			// 纯增量更新（tool_call_update）找不到对应活跃调用时直接丢弃，绝不凭空创建无人消费的新状态（P1-3）
			if (options?.isUpdateOnly) {
				return classified;
			}
			state = {
				toolCallId: payload.toolCallId,
				agySessionId,
				title: payload.title,
				kind: payload.kind,
				path: typeof classified.arguments.path === "string" ? classified.arguments.path : undefined,
				line: typeof classified.arguments.line === "number" ? classified.arguments.line : undefined,
				limit:
					typeof classified.arguments.limit === "number" ? classified.arguments.limit : undefined,
				command:
					typeof classified.arguments.command === "string"
						? classified.arguments.command
						: undefined,
				query:
					typeof classified.arguments.query === "string" ? classified.arguments.query : undefined,
				agentRole:
					typeof classified.arguments.agentRole === "string"
						? classified.arguments.agentRole
						: undefined,
				action:
					typeof classified.arguments.action === "string"
						? classified.arguments.action
						: undefined,
				taskId:
					typeof classified.arguments.taskId === "string"
						? classified.arguments.taskId
						: undefined,
				rawInput: payload.rawInput ?? payload.args,
				daemon: isDaemonInput(payload.rawInput ?? payload.args),
				status: payload.status ?? "pending",
				contentBlocks: [],
				diffs: [],
				completed: false,
				failed: false,
			};
			this.calls.set(scopedKey, state);
			this.addCallSessionRef(payload.toolCallId, agySessionId);
		} else {
			// 一旦锁定 failed / aborted 不可逆终态，忽略后续非失败（如重复冲突 completed）的状态和正文覆写
			const lockedFailedOrAborted =
				state.terminalOutcome === "failed" || state.terminalOutcome === "aborted";
			if (lockedFailedOrAborted && payload.status !== "failed") {
				return classified;
			}
			if (payload.title) state.title = payload.title;
			if (payload.kind) state.kind = payload.kind;
			if (payload.status && !lockedFailedOrAborted && !state.completed) state.status = payload.status;
			if (payload.locations?.[0]?.path) {
				state.path = normalizeMirrorFilePath(payload.locations[0].path);
			}
			if (typeof payload.locations?.[0]?.line === "number") state.line = payload.locations[0].line;
			if (typeof classified.arguments.path === "string" && !state.path) {
				state.path = classified.arguments.path;
			}
			if (typeof classified.arguments.line === "number" && state.line === undefined) {
				state.line = classified.arguments.line;
			}
			if (typeof classified.arguments.limit === "number" && state.limit === undefined) {
				state.limit = classified.arguments.limit;
			}
			if (typeof classified.arguments.command === "string") {
				state.command = classified.arguments.command;
			}
			if (typeof classified.arguments.query === "string") {
				state.query = classified.arguments.query;
			}
			if (typeof classified.arguments.agentRole === "string") {
				state.agentRole = classified.arguments.agentRole;
			}
			if (typeof classified.arguments.action === "string") {
				state.action = classified.arguments.action;
			}
			if (typeof classified.arguments.taskId === "string") {
				state.taskId = classified.arguments.taskId;
			}
			if (payload.rawInput !== undefined) {
				state.rawInput = payload.rawInput;
			} else if (payload.args !== undefined) {
				state.rawInput = payload.args;
			}
			state.daemon = isDaemonInput(state.rawInput);
		}

		if (payload.content && payload.content.length > 0) {
			const merged = mergeContentItems(payload.content);
			if (merged.blocks.length > 0) {
				state.contentBlocks = merged.blocks;
			}
			if (merged.diffs.length > 0) {
				state.diffs = merged.diffs;
			}
		}

		const rawText = formatRawOutputFallback(payload.rawOutput);
		if (rawText) {
			state.rawOutputText = rawText;
		}

		const isTerminal = payload.status === "completed" || payload.status === "failed";
		if (isTerminal) {
			state.completed = true;
			if (payload.status === "failed") {
				// 失败态单向不可逆锁定：写入会话作用域墓碑、立刻从 this.calls 清理防未消费滞留、唤醒 detachReady 并中止在途 SQLite 回填（P1-15）
				const resolver = state.resolveCompletion;
				const detachResolve = state.resolveDetachReady;
				state.resolveDetachReady = undefined;
				state.failed = true;
				state.status = "failed";
				state.terminalOutcome = "failed";
				const failRes = this.buildToolResult(state);
				const failReason =
					state.abortReason ||
					failRes.content.find((c): c is TextContent => c.type === "text")?.text ||
					"Tool execution failed";
				this.lockStateTerminalFailure(state, "failed", failReason, true);
				detachResolve?.();
				resolver?.(failRes);
			} else if (state.terminalOutcome !== "failed" && state.terminalOutcome !== "aborted") {
				state.failed = false;
				state.status = "completed";
				state.terminalOutcome = "completed";
				if (state.resolveCompletion) {
					const resolver = state.resolveCompletion;
					state.resolveCompletion = undefined;
					resolver(this.buildToolResult(state));
				}
			}
		} else if (state.onUpdate) {
			state.onUpdate(this.buildToolResult(state));
		}

		// 若正在等待 SQLite 回填且刚收到迟到的真实 ACP 正文/rawOutput/Diff/图片并满足全部缺口，立即唤醒跳过等待
		if (state.backfillAbort && !state.failed) {
			const remainingNeed = this.inspectBackfillNeed(state);
			if (!remainingNeed.needsText && !remainingNeed.needsImages) {
				state.backfillAbort.abort();
			}
		}

		return classified;
	}

	/** 由镜像工具 `execute()` 调用，等待同一 `toolCallId` 到达终态并实时转发流式更新 */
	async executeMirrorCall(
		toolCallId: string,
		signal: AbortSignal | undefined,
		onUpdate: AgentToolUpdateCallback<AgyMirrorToolDetails> | undefined,
		ctx: ExtensionContext,
		onUserAbortSession?: (agySessionId: string) => void,
		sessionScope?: string | MirrorCallSessionScope,
	): Promise<AgentToolResult<AgyMirrorToolDetails>> {
		const isExplicitScope =
			typeof sessionScope === "string" ||
			(sessionScope !== undefined && sessionScope.mode === "explicit");
		const explicitSessionId =
			typeof sessionScope === "string" ? sessionScope : sessionScope?.agySessionId;

		// 生产显式会话模式：一旦解析不到对应 AGY 会话 ID，立即保守拒绝，绝不回落全局表误消费其他会话结果（P0-3）
		if (isExplicitScope && !explicitSessionId) {
			if (signal?.aborted) {
				throw new Error("Tool execution aborted");
			}
			throw new Error("Mirror tool call session unavailable");
		}

		const state = explicitSessionId
			? this.calls.get(makeScopedCallKey(explicitSessionId, toolCallId))
			: this.findLatestActiveCallByToolCallId(toolCallId);
		const tombstoneEntry = state
			? (() => {
					const t = this.getSessionTombstone(state.agySessionId, toolCallId);
					return t ? { agySessionId: state.agySessionId, tombstone: t } : undefined;
				})()
			: this.findLatestTombstoneByToolCallId(toolCallId, explicitSessionId);
		const ownerSid = state?.agySessionId ?? tombstoneEntry?.agySessionId ?? explicitSessionId;

		// 所有成功兜底前优先检查外部取消信号与同会话不可逆终态墓碑，绝不复活失败/取消态或对未知调用误返 (completed)
		if (signal?.aborted) {
			if (state) {
				this.lockStateTerminalFailure(state, "aborted", "Tool execution aborted", true);
			} else if (ownerSid && !tombstoneEntry) {
				this.recordTerminalTombstone(ownerSid, toolCallId, "aborted", "Tool execution aborted");
			}
			if (ownerSid) {
				onUserAbortSession?.(ownerSid);
			}
			throw new Error("Tool execution aborted");
		}
		if (tombstoneEntry) {
			// 消费墓碑后绝不删除，确保后续同会话迟到 completed 无法复活
			if (state && state.agySessionId === tombstoneEntry.agySessionId) {
				this.calls.delete(makeScopedCallKey(state.agySessionId, toolCallId));
			}
			throw new Error(tombstoneEntry.tombstone.reason);
		}
		if (!state) {
			throw new Error("Mirror tool call state unavailable or evicted");
		}

		const scopedKey = makeScopedCallKey(state.agySessionId, toolCallId);
		state.onUpdate = onUpdate;
		state.activeCtx = ctx;
		state.activeSignal = signal;

		let sessionInFlight = this.inFlightStatesBySession.get(state.agySessionId);
		if (!sessionInFlight) {
			sessionInFlight = new Set<TrackedMirrorCallState>();
			this.inFlightStatesBySession.set(state.agySessionId, sessionInFlight);
		}
		sessionInFlight.add(state);

		const cleanupCallIfOwned = (releaseSessionRef: boolean) => {
			if (this.calls.get(scopedKey) === state) {
				this.calls.delete(scopedKey);
			}
			if (releaseSessionRef) {
				this.removeCallSessionRef(toolCallId, state.agySessionId);
			}
		};

		const rejectAsAborted = (): never => {
			this.lockStateTerminalFailure(state, "aborted", "Tool execution aborted", true);
			if (!state.retired) {
				onUserAbortSession?.(state.agySessionId);
			}
			throw new Error("Tool execution aborted");
		};

		const rejectIfFailedOrEvicted = (): void => {
			if (state.retired) {
				cleanupCallIfOwned(true);
				throw new Error(state.abortReason || "Session closed");
			}
			if (signal?.aborted) {
				rejectAsAborted();
			}
			const liveTombstone = this.getSessionTombstone(state.agySessionId, toolCallId);
			if (
				liveTombstone ||
				state.failed ||
				state.terminalOutcome === "failed" ||
				state.terminalOutcome === "aborted" ||
				this.calls.get(scopedKey) !== state
			) {
				cleanupCallIfOwned(false);
				const failRes = this.buildToolResult(state);
				const errText =
					liveTombstone?.reason ||
					state.abortReason ||
					failRes.content.find((c): c is TextContent => c.type === "text")?.text ||
					"Tool execution failed";
				if (!state.retired) {
					this.recordTerminalTombstone(
						state.agySessionId,
						toolCallId,
						state.terminalOutcome === "aborted" || liveTombstone?.kind === "aborted"
							? "aborted"
							: "failed",
						errText,
					);
				}
				throw new Error(errText);
			}
		};

		const waitPromiseWithAbort = async <T>(promise: Promise<T>): Promise<T> => {
			if (state.retired) {
				cleanupCallIfOwned(true);
				throw new Error(state.abortReason || "Session closed");
			}
			if (signal?.aborted) {
				rejectAsAborted();
			}
			if (!signal) {
				return promise;
			}
			return new Promise<T>((resolve, reject) => {
				const onAbort = () => {
					this.lockStateTerminalFailure(state, "aborted", "Tool execution aborted", true);
					if (!state.retired) {
						onUserAbortSession?.(state.agySessionId);
					}
					reject(new Error("Tool execution aborted"));
				};
				signal.addEventListener("abort", onAbort, { once: true });
				promise.then(
					(val) => {
						signal.removeEventListener("abort", onAbort);
						resolve(val);
					},
					(err) => {
						signal.removeEventListener("abort", onAbort);
						reject(err);
					},
				);
			});
		};

		try {
			// 1. 尚未到达终态时等待完成（期间持续保留 abort 监听与流式进度推送）
			if (!state.completed) {
				if (state.contentBlocks.length > 0 || state.diffs.length > 0) {
					onUpdate?.(this.buildToolResult(state));
				}
				await waitPromiseWithAbort(
					new Promise<AgentToolResult<AgyMirrorToolDetails>>((resolve) => {
						state.resolveCompletion = resolve;
					}),
				);
			}

			// 2. 后台任务等待 taskId / logPath 回填（同样受 abort 监听保护）
			if (state.detachReady) {
				await waitPromiseWithAbort(state.detachReady);
			}

			// 3. 复查信号、退役状态、失败态及调用对象身份（覆盖终态失败、abortSessionCalls 与 retireSession）
			rejectIfFailedOrEvicted();

			// 4. 在统一信号保护下按需执行只读 SQLite 回填（回填期间若被取消、退役、失败或收到迟到 ACP 正文均安全收口）
			await waitPromiseWithAbort(this.applyToolResultBackfillIfNeeded(state, signal));

			// 5. 回填结束后再次严格复查，防止回填期间触发 abort / retireSession / abortSessionCalls / 迟到 failed 仍成功返回
			rejectIfFailedOrEvicted();

			const finalRes = this.buildToolResult(state);
			// 正常成功消费完后立即释放活跃状态与归属索引，并登记已消费集合阻止迟到重复终态重建僵尸状态（P1-3）
			this.recordConsumedCall(state.agySessionId, toolCallId);
			cleanupCallIfOwned(true);
			return finalRes;
		} finally {
			const tracked = this.inFlightStatesBySession.get(state.agySessionId);
			if (tracked) {
				tracked.delete(state);
				if (tracked.size === 0) {
					this.inFlightStatesBySession.delete(state.agySessionId);
				}
			}
		}
	}

	/**
	 * 隐式完结兜底：当 AGY 未发送 `completed` 即进入下一段思考/正文或结束 Turn 时，
	 * 自动结算该会话下所有挂起的镜像工具以防死锁。
	 */
	completePendingCallsImplicitly(agySessionId: string): void {
		const detached: DetachedMirrorCall[] = [];

		for (const state of Array.from(this.calls.values())) {
			if (state.agySessionId !== agySessionId || state.completed) continue;

			const isBackground =
				state.status !== "completed" &&
				state.status !== "failed" &&
				isBackgroundCommandInput(state.rawInput);

			state.completed = true;
			if (isBackground) {
				state.detached = true;
				state.daemon = isDaemonInput(state.rawInput);
				state.detachReady = new Promise<void>((resolve) => {
					const timer = setTimeout(resolve, BACKGROUND_TASK_INFO_GRACE_MS);
					timer.unref?.();
					state.resolveDetachReady = () => {
						clearTimeout(timer);
						resolve();
					};
				});
				detached.push({
					toolCallId: state.toolCallId,
					command: state.command ?? state.title ?? "",
					daemon: state.daemon,
				});
			} else {
				state.status = "completed";
			}

			if (state.detachReady) {
				// 后台任务先等待任务 ID 与日志路径回填（带上限），再结算镜像结果
				void state.detachReady.then(() => {
					const resolver = state.resolveCompletion;
					state.resolveCompletion = undefined;
					resolver?.(this.buildToolResult(state));
				});
			} else if (state.resolveCompletion) {
				const resolver = state.resolveCompletion;
				state.resolveCompletion = undefined;
				resolver(this.buildToolResult(state));
			}
		}

		if (detached.length > 0) {
			this.detachedCallListener?.(agySessionId, detached);
		}
	}

	/** 回填后台任务 ID 与日志路径，使镜像结果与界面展示包含完整任务信息 */
	attachBackgroundTaskInfo(
		toolCallId: string,
		details: { taskId?: string; logPath?: string },
		agySessionId?: string,
	): void {
		const state = this.findLatestActiveCallByToolCallId(toolCallId, agySessionId);
		if (!state) return;
		if (details.taskId) state.taskId = details.taskId;
		if (details.logPath) state.logPath = details.logPath;
		const resolve = state.resolveDetachReady;
		state.resolveDetachReady = undefined;
		resolve?.();
	}

	/** 会话异常终止或取消时清理残留状态 */
	abortSessionCalls(agySessionId: string, reason = "Cancelled"): void {
		for (const [, state] of Array.from(this.calls.entries())) {
			if (state.agySessionId !== agySessionId) continue;
			const resolver = state.resolveCompletion;
			const detachResolve = state.resolveDetachReady;
			state.resolveDetachReady = undefined;
			this.lockStateTerminalFailure(state, "aborted", reason, true);
			detachResolve?.();
			if (resolver) {
				resolver({
					content: [{ type: "text", text: reason }],
					details: { status: "failed" },
				});
			}
		}
	}

	private enqueueUiDialog<T>(run: () => Promise<T>): Promise<T> {
		const task = this.uiDialogMutex.then(run, run);
		this.uiDialogMutex = task.then(
			() => undefined,
			() => undefined,
		);
		return task;
	}

	/**
	 * 统一解析并核验 `session/request_permission` 与 `elicitation/create` 可安全使用的宿主 UI 上下文（P0-2 / P0-3）：
	 * - 严格要求 `sessionId` 非空；缺失或空串一律拒绝，绝不退化为跨全会话检索或裸用 `fallbackUiContext`；
	 * - 优先使用同会话在途调用绑定的 `activeCtx`；回退 `fallbackUiContext` 时必须通过 `uiContextOwnershipChecker`
	 *   或显式 `fallbackUiOwnerSessionId` 精确归属验证。
	 */
	private resolveAuthorizedUiContext(
		sessionId: string | undefined,
		callState?: TrackedMirrorCallState,
	): { uiCtx?: ExtensionContext; deniedByOwnership: boolean } {
		const normalizedSid = sessionId?.trim() || "";
		if (!normalizedSid) {
			return { deniedByOwnership: true };
		}
		if (callState && callState.agySessionId === normalizedSid && callState.activeCtx) {
			return { uiCtx: callState.activeCtx, deniedByOwnership: false };
		}
		if (!this.fallbackUiContext) {
			return { deniedByOwnership: false };
		}
		const ownsByChecker = this.uiContextOwnershipChecker
			? this.uiContextOwnershipChecker(this.fallbackUiContext, normalizedSid)
			: undefined;
		const ownsByExplicitOwner =
			this.fallbackUiOwnerSessionId !== undefined
				? this.fallbackUiOwnerSessionId === normalizedSid
				: undefined;
		const allowed =
			ownsByChecker === true || (ownsByChecker === undefined && ownsByExplicitOwner === true);
		if (!allowed) {
			return { deniedByOwnership: true };
		}
		return { uiCtx: this.fallbackUiContext, deniedByOwnership: false };
	}

	/** FIFO 串行化处理来自 AGY 主代理或并行 Subagent 的权限确认弹窗 */
	handlePermissionRequest(
		params: AcpRequestPermissionParams,
	): Promise<AcpRequestPermissionResult> {
		return this.enqueueUiDialog(async () => {
			const sid = params.sessionId?.trim() || "";
			if (!sid) {
				return { outcome: { outcome: "cancelled" } };
			}
			const callId = params.toolCall?.toolCallId;
			const rawCallState = callId ? this.calls.get(makeScopedCallKey(sid, callId)) : undefined;
			const callState =
				rawCallState && !rawCallState.completed && !rawCallState.failed && !rawCallState.retired
					? rawCallState
					: undefined;
			const { uiCtx } = this.resolveAuthorizedUiContext(sid, callState);
			const signal = callState?.activeSignal ?? uiCtx?.signal;

			if (!uiCtx || !uiCtx.hasUI || params.options.length === 0) {
				return { outcome: { outcome: "cancelled" } };
			}
			if (signal?.aborted) {
				return { outcome: { outcome: "cancelled" } };
			}

			const toolTitle =
				params.toolCall?.title || callState?.title || params.toolCall?.kind || "Antigravity Tool";
			const labels = params.options.map((opt) => opt.name || opt.optionId);
			const selectedLabel = await uiCtx.ui.select(
				`授权确认：${toolTitle}`,
				labels,
				{ signal },
			);

			if (!selectedLabel) {
				return { outcome: { outcome: "cancelled" } };
			}

			const chosen = params.options[labels.indexOf(selectedLabel)];
			if (!chosen) return { outcome: { outcome: "cancelled" } };
			return {
				outcome: {
					outcome: "selected",
					optionId: chosen.optionId,
				},
			};
		});
	}

	/** 处理 ACP `elicitation/create` 结构化提问请求（与权限确认共享严格的会话归属隔离守卫） */
	handleElicitationRequest(
		params: AcpElicitationCreateParams,
	): Promise<AcpElicitationCreateResult> {
		return this.enqueueUiDialog(async () => {
			const sid = params.sessionId?.trim() || "";
			if (!sid) {
				return { action: "cancel" };
			}
			const activeCall = Array.from(this.calls.values()).find(
				(c) =>
					c.agySessionId === sid &&
					!c.completed &&
					!c.retired &&
					(c.activeCtx !== undefined || c.activeSignal !== undefined),
			);
			const { uiCtx, deniedByOwnership } = this.resolveAuthorizedUiContext(sid, activeCall);
			if (deniedByOwnership) {
				return { action: "cancel" };
			}
			if (!uiCtx || !uiCtx.hasUI) {
				throw new Error("Interactive UI unavailable in current mode");
			}

			const signal = activeCall?.activeSignal ?? uiCtx.signal;
			if (signal?.aborted) {
				return { action: "cancel" };
			}

			if (params.mode === "url" && params.url) {
				const confirmed = await uiCtx.ui.confirm(
					params.message || "外部授权确认",
					`请确认是否已完成访问：${params.url}`,
					{ signal },
				);
				return { action: confirmed ? "accept" : "decline" };
			}

			const props = params.requestedSchema?.properties;
			if (!props || Object.keys(props).length === 0) {
				const answer = await uiCtx.ui.input(params.message || "请输入回复", undefined, { signal });
				if (answer === undefined) {
					return { action: "cancel" };
				}
				return {
					action: "accept",
					content: { response: answer },
				};
			}

			const requiredSet = new Set(params.requestedSchema?.required ?? []);
			const orderedEntries = sortElicitationEntries(Object.entries(props));
			const propsMap = new Map(orderedEntries);

			// 识别成对出现的 `qN`（选项）+ `qN_other`（可选自由补充），避免选中固定选项后仍多余弹出 Other
			const companionOtherByBase = new Map<string, CompanionOtherField>();
			const consumedOtherKeys = new Set<string>();
			for (const [key, schema] of orderedEntries) {
				const match = /^(q\d+)_other$/.exec(key);
				if (!match) continue;
				const baseKey = match[1];
				const baseSchema = propsMap.get(baseKey);
				if (!baseSchema || !extractChoiceSchema(baseSchema)) continue;
				if (schema.type !== undefined && schema.type !== "string") continue;
				if (requiredSet.has(baseKey) || requiredSet.has(key)) continue;
				companionOtherByBase.set(baseKey, { key, schema });
				consumedOtherKeys.add(key);
			}

			const content: Record<string, unknown> = {};
			for (const [key, propSchema] of orderedEntries) {
				if (consumedOtherKeys.has(key)) continue;

				const fieldTitle = propSchema.title || propSchema.description || key;
				const promptTitle = params.message ? `${params.message} — ${fieldTitle}` : fieldTitle;
				const choiceSchema = extractChoiceSchema(propSchema);
				const companionOther = companionOtherByBase.get(key);

				if (choiceSchema && !choiceSchema.multiple) {
					const cancelled = await this.collectSingleChoiceAnswer({
						uiCtx,
						signal,
						key,
						promptTitle,
						fieldTitle,
						message: params.message,
						options: choiceSchema.options,
						companionOther,
						content,
					});
					if (cancelled) return { action: "cancel" };
					continue;
				}

				if (choiceSchema && choiceSchema.multiple) {
					const cancelled = await this.collectMultiChoiceAnswer({
						uiCtx,
						signal,
						key,
						propSchema,
						promptTitle,
						fieldTitle,
						message: params.message,
						isRequired: requiredSet.has(key),
						options: choiceSchema.options,
						companionOther,
						content,
					});
					if (cancelled) return { action: "cancel" };
					continue;
				}

				if (propSchema.type === "boolean") {
					const picked = await uiCtx.ui.select(promptTitle, ["是 (Yes)", "否 (No)"], { signal });
					if (picked === undefined) {
						return { action: "cancel" };
					}
					content[key] = picked.startsWith("是");
					continue;
				}

				const placeholder =
					propSchema.default !== undefined ? String(propSchema.default) : undefined;
				const rawInput = await uiCtx.ui.input(promptTitle, placeholder, { signal });
				if (rawInput === undefined) {
					return { action: "cancel" };
				}

				if (propSchema.type === "array") {
					const items = rawInput
						.split(/[,，\n]/)
						.map((item) => item.trim())
						.filter((item) => item.length > 0);
					if (items.length > 0 || requiredSet.has(key)) {
						content[key] = items;
					}
				} else if (propSchema.type === "number" || propSchema.type === "integer") {
					const trimmed = rawInput.trim();
					if (trimmed.length === 0) {
						if (
							typeof propSchema.default === "number" &&
							Number.isFinite(propSchema.default)
						) {
							content[key] = propSchema.default;
						} else if (requiredSet.has(key)) {
							content[key] = rawInput;
						}
					} else {
						const num = Number(trimmed);
						content[key] = Number.isFinite(num) ? num : rawInput;
					}
				} else {
					content[key] = rawInput;
				}
			}

			return {
				action: "accept",
				content,
			};
		});
	}

	private async collectSingleChoiceAnswer(params: {
		uiCtx: ExtensionContext;
		signal: AbortSignal | undefined;
		key: string;
		promptTitle: string;
		fieldTitle: string;
		message: string | undefined;
		options: readonly ElicitationChoiceOption[];
		companionOther: CompanionOtherField | undefined;
		content: Record<string, unknown>;
	}): Promise<boolean> {
		const {
			uiCtx,
			signal,
			key,
			promptTitle,
			fieldTitle,
			message,
			options,
			companionOther,
			content,
		} = params;
		const displayLabels = buildDistinctChoiceLabels(options);
		const otherMenuLabel = companionOther
			? makeUniqueMenuLabel(ELICITATION_OTHER_CHOICE_LABEL, displayLabels)
			: undefined;
		const menuChoices = otherMenuLabel ? [...displayLabels, otherMenuLabel] : displayLabels;

		const picked = await uiCtx.ui.select(promptTitle, menuChoices, { signal });
		if (picked === undefined) {
			return true;
		}

		if (otherMenuLabel && picked === otherMenuLabel && companionOther) {
			const otherPrompt = buildOtherPromptTitle(message, fieldTitle, companionOther.schema);
			const placeholder =
				companionOther.schema.default !== undefined
					? String(companionOther.schema.default)
					: undefined;
			const rawOther = await uiCtx.ui.input(otherPrompt, placeholder, { signal });
			if (rawOther === undefined) {
				return true;
			}
			if (rawOther.length > 0) {
				content[companionOther.key] = rawOther;
			}
			return false;
		}

		const choiceIdx = displayLabels.indexOf(picked);
		if (choiceIdx >= 0) {
			content[key] = options[choiceIdx].value;
		} else {
			content[key] = picked;
		}
		return false;
	}

	private async collectMultiChoiceAnswer(params: {
		uiCtx: ExtensionContext;
		signal: AbortSignal | undefined;
		key: string;
		propSchema: AcpElicitationPropertySchema;
		promptTitle: string;
		fieldTitle: string;
		message: string | undefined;
		isRequired: boolean;
		options: readonly ElicitationChoiceOption[];
		companionOther: CompanionOtherField | undefined;
		content: Record<string, unknown>;
	}): Promise<boolean> {
		const {
			uiCtx,
			signal,
			key,
			propSchema,
			promptTitle,
			fieldTitle,
			message,
			isRequired,
			options,
			companionOther,
			content,
		} = params;
		const distinctLabels = buildDistinctChoiceLabels(options);
		const minItems =
			typeof propSchema.minItems === "number" && propSchema.minItems > 0 ? propSchema.minItems : 0;
		const maxItems =
			typeof propSchema.maxItems === "number" && propSchema.maxItems > 0
				? propSchema.maxItems
				: Number.POSITIVE_INFINITY;

		const selectedIndices = new Set<number>();
		let otherText: string | undefined;

		while (true) {
			const menuEntries: Array<{
				label: string;
				kind: "confirm" | "toggle" | "other";
				optionIndex?: number;
			}> = [];
			const usedLabels: string[] = [];
			const pushEntry = (
				baseLabel: string,
				kind: "confirm" | "toggle" | "other",
				optionIndex?: number,
			) => {
				const label = makeUniqueMenuLabel(baseLabel, usedLabels);
				usedLabels.push(label);
				menuEntries.push({ label, kind, optionIndex });
			};

			const hasOther = otherText !== undefined && otherText.length > 0;
			const hasSelection = selectedIndices.size > 0 || hasOther;
			const meetsMinItems = selectedIndices.size >= minItems || (minItems === 0 && hasOther);
			const canConfirm = meetsMinItems && (!isRequired || hasSelection);

			const buildConfirmLabel = () => {
				const parts: string[] = [];
				if (selectedIndices.size > 0) {
					const pickedLabels = Array.from(selectedIndices)
						.sort((a, b) => a - b)
						.map((i) => distinctLabels[i]);
					const preview =
						pickedLabels.length <= 2
							? pickedLabels.join(", ")
							: `${pickedLabels.slice(0, 2).join(", ")} 等 ${pickedLabels.length} 项`;
					parts.push(`已选 ${selectedIndices.size} 项: ${preview}`);
				}
				if (hasOther) {
					parts.push("已填写其他");
				}
				return parts.length > 0 ? `✓ 确认提交 (${parts.join("；")})` : "✓ 确认提交 (跳过)";
			};

			// 已有选择时将确认项置顶，方便用户一次回车即完成提交；未选前先展示候选避免误按直接空交
			if (hasSelection && canConfirm) {
				pushEntry(buildConfirmLabel(), "confirm");
			}

			for (let i = 0; i < distinctLabels.length; i++) {
				const prefix = selectedIndices.has(i) ? "[x] " : "[ ] ";
				pushEntry(`${prefix}${distinctLabels[i]}`, "toggle", i);
			}

			if (companionOther) {
				const otherLabel = hasOther
					? `✎ 其他：${otherText}`
					: ELICITATION_OTHER_CHOICE_LABEL;
				pushEntry(otherLabel, "other");
			}

			if (!hasSelection && canConfirm) {
				pushEntry(buildConfirmLabel(), "confirm");
			}

			const picked = await uiCtx.ui.select(
				`${promptTitle} (多选)`,
				menuEntries.map((e) => e.label),
				{ signal },
			);
			if (picked === undefined) {
				return true;
			}

			const chosen = menuEntries.find((e) => e.label === picked);
			if (!chosen) continue;

			if (chosen.kind === "toggle" && chosen.optionIndex !== undefined) {
				if (selectedIndices.has(chosen.optionIndex)) {
					selectedIndices.delete(chosen.optionIndex);
				} else if (selectedIndices.size >= maxItems) {
					uiCtx.ui.notify?.(`最多选择 ${maxItems} 项`, "warning");
				} else {
					selectedIndices.add(chosen.optionIndex);
				}
				continue;
			}

			if (chosen.kind === "other" && companionOther) {
				const otherPrompt = buildOtherPromptTitle(message, fieldTitle, companionOther.schema);
				const rawOther = await uiCtx.ui.input(otherPrompt, otherText, { signal });
				if (rawOther === undefined) {
					return true;
				}
				otherText = rawOther.length > 0 ? rawOther : undefined;
				continue;
			}

			if (chosen.kind === "confirm") {
				break;
			}
		}

		if (selectedIndices.size > 0) {
			content[key] = Array.from(selectedIndices)
				.sort((a, b) => a - b)
				.map((idx) => options[idx].value);
		} else if (!companionOther || isRequired) {
			content[key] = [];
		}

		if (companionOther && otherText !== undefined && otherText.length > 0) {
			content[companionOther.key] = otherText;
		}
		return false;
	}

	private inspectBackfillNeed(state: TrackedMirrorCallState): {
		needsText: boolean;
		needsImages: boolean;
	} {
		const hasMeaningfulText =
			state.diffs.length > 0 ||
			state.contentBlocks.some((b) => b.type === "text" && !isMeaninglessRawOutput(b.text)) ||
			!isMeaninglessRawOutput(state.rawOutputText);
		const hasImages = state.contentBlocks.some((b) => b.type === "image");
		const isBinaryImagePlaceholder =
			!hasImages &&
			(state.contentBlocks.some(
				(b) => b.type === "text" && BINARY_IMAGE_PLACEHOLDER_REGEX.test(b.text.trim()),
			) ||
				Boolean(
					state.rawOutputText && BINARY_IMAGE_PLACEHOLDER_REGEX.test(state.rawOutputText.trim()),
				));

		const needsText = !hasMeaningfulText;
		// 支持两类图片回填：1) ACP 仅给了二进制图片占位；2) ACP 完全无正文且无图，SQLite 中存有纯图片结果
		const needsImages = isBinaryImagePlaceholder || (!hasImages && needsText);
		return { needsText, needsImages };
	}

	private async applyToolResultBackfillIfNeeded(
		state: TrackedMirrorCallState,
		signal?: AbortSignal,
	): Promise<boolean> {
		const scopedKey = makeScopedCallKey(state.agySessionId, state.toolCallId);
		if (
			!this.toolResultBackfill ||
			!state.completed ||
			state.failed ||
			state.detached ||
			state.backfillAttempted ||
			signal?.aborted ||
			this.calls.get(scopedKey) !== state
		) {
			return false;
		}

		const initialNeed = this.inspectBackfillNeed(state);
		if (!initialNeed.needsText && !initialNeed.needsImages) {
			return false;
		}
		state.backfillAttempted = true;

		const backfillCtrl = new AbortController();
		state.backfillAbort = backfillCtrl;
		const onOuterAbort = () => backfillCtrl.abort();
		signal?.addEventListener("abort", onOuterAbort, { once: true });

		try {
			const backfilled = await new Promise<{ text?: string; images?: ImageContent[] } | undefined>(
				(resolve, reject) => {
					if (backfillCtrl.signal.aborted) {
						resolve(undefined);
						return;
					}
					const onBackfillAbort = () => resolve(undefined);
					backfillCtrl.signal.addEventListener("abort", onBackfillAbort, { once: true });
					this.toolResultBackfill!({
						agySessionId: state.agySessionId,
						toolCallId: state.toolCallId,
						needsText: initialNeed.needsText,
						needsImages: initialNeed.needsImages,
						signal: backfillCtrl.signal,
					}).then(
						(res) => {
							backfillCtrl.signal.removeEventListener("abort", onBackfillAbort);
							resolve(res);
						},
						(err) => {
							backfillCtrl.signal.removeEventListener("abort", onBackfillAbort);
							reject(err);
						},
					);
				},
			);
			// 回填返回后再次严格复查：若期间发生 abort / failed / 会话驱逐，严禁写入任何结果
			if (
				!backfilled ||
				backfillCtrl.signal.aborted ||
				signal?.aborted ||
				state.failed ||
				this.calls.get(scopedKey) !== state
			) {
				return false;
			}

			// 迟到的真实 ACP 终态正文/图片优先：合并前重新检查当前真实缺口
			const latestNeed = this.inspectBackfillNeed(state);
			let changed = false;
			if (latestNeed.needsText && backfilled.text && !isMeaninglessRawOutput(backfilled.text)) {
				state.contentBlocks = [
					{ type: "text", text: backfilled.text },
					...state.contentBlocks.filter((b) => b.type !== "text" || !isMeaninglessRawOutput(b.text)),
				];
				changed = true;
			}
			if (latestNeed.needsImages && backfilled.images && backfilled.images.length > 0) {
				if (state.contentBlocks.length === 0 && state.rawOutputText && !isMeaninglessRawOutput(state.rawOutputText)) {
					state.contentBlocks = [{ type: "text", text: state.rawOutputText }];
				}
				state.contentBlocks = [...state.contentBlocks, ...backfilled.images];
				changed = true;
			}
			return changed;
		} catch {
			return false;
		} finally {
			signal?.removeEventListener("abort", onOuterAbort);
			if (state.backfillAbort === backfillCtrl) {
				state.backfillAbort = undefined;
			}
		}
	}

	private buildToolResult(
		state: TrackedMirrorCallState,
	): AgentToolResult<AgyMirrorToolDetails> {
		let content = [...state.contentBlocks];
		const meaningfulTextBlocks = content.filter(
			(b): b is TextContent => b.type === "text" && !isMeaninglessRawOutput(b.text),
		);
		const hasMeaningfulTextInContent = meaningfulTextBlocks.length > 0;
		const meaningfulRawOutput = !isMeaninglessRawOutput(state.rawOutputText)
			? state.rawOutputText
			: undefined;
		const nonTextBlocks = content.filter((b) => b.type !== "text");

		if (state.failed) {
			// 失败态严格过滤 "{}" 等无意义占位块，优先保留真实错误原因（有意义 content 文本 > 非空 rawOutput > abortReason），绝不让 Diff 或 "{}" 污染报错与墓碑（P2-6）
			if (hasMeaningfulTextInContent) {
				content = [...meaningfulTextBlocks, ...nonTextBlocks];
			} else {
				const errText = meaningfulRawOutput ?? state.abortReason;
				content = errText ? [{ type: "text", text: errText }, ...nonTextBlocks] : [...nonTextBlocks];
			}
		} else {
			// 成功态统一有效文本语义：若 content 仅含 "{}" 等无意义占位而 rawOutput 有真实正文，用真实 rawOutput 替换占位；
			// 若携带结构化 Diff，单次共享 512KB 预算计算补丁并去重，杜绝重复 LCS 与截断/大文件预览误吞（P1-16）。
			let effectiveTextBlocks: TextContent[] = hasMeaningfulTextInContent
				? [...meaningfulTextBlocks]
				: meaningfulRawOutput
					? [{ type: "text", text: meaningfulRawOutput }]
					: [];

			if (state.diffs.length > 0) {
				const preparedDiffs = prepareMirrorDiffEntries(state.diffs);
				const diffText = truncateMirrorUtf8Middle(
					preparedDiffs.map((e) => e.sectionText).join("\n\n"),
					MAX_MIRROR_DIFF_TEXT_BYTES,
				);
				if (diffText) {
					const existingJoined = effectiveTextBlocks.map((b) => b.text).join("\n");
					const alreadyHasDiff =
						existingJoined.length > 0 &&
						(existingJoined.includes(diffText) ||
							textAlreadyContainsUnifiedDiffForAll(existingJoined, preparedDiffs));
					if (!alreadyHasDiff) {
						if (effectiveTextBlocks.length > 0) {
							effectiveTextBlocks = [...effectiveTextBlocks, { type: "text", text: diffText }];
						} else {
							effectiveTextBlocks = [{ type: "text", text: diffText }];
						}
					}
				}
			}

			if (effectiveTextBlocks.length > 0 || nonTextBlocks.length > 0) {
				content = [...effectiveTextBlocks, ...nonTextBlocks];
			} else if (content.length === 0 && meaningfulRawOutput) {
				content = [{ type: "text", text: meaningfulRawOutput }];
			}
		}

		if (content.length === 0 && state.detached) {
			const lines = [state.daemon ? "后台任务已启动" : "命令已转入后台运行"];
			if (state.command) lines.push(`命令：${state.command}`);
			if (state.taskId) lines.push(`任务 ID：${state.taskId}`);
			if (state.logPath) lines.push(`日志：${state.logPath}`);
			content = [{ type: "text", text: lines.join("\n") }];
		}

		if (state.kind === "execute" || state.command !== undefined) {
			content = content.map((block) =>
				block.type === "text"
					? { type: "text", text: stripTerminalSpinnerFrames(block.text) }
					: block,
			);
		}

		return {
			content,
			details: {
				kind: state.kind,
				title: state.title,
				path: state.path,
				line: state.line,
				limit: state.limit,
				command: state.command,
				query: state.query,
				agentRole: state.agentRole,
				action: state.action,
				taskId: state.taskId,
				logPath: state.logPath,
				detached: state.detached ? true : undefined,
				diffs: state.diffs.length > 0 ? state.diffs : undefined,
				status: state.status,
			},
		};
	}
}

export interface MirrorToolDefinitionOptions {
	/** 处于虚拟路由模型下时向 Pi 隐藏镜像工具声明（保持可执行，但不暴露给非 Antigravity 模型与系统提示词） */
	shouldHideMirrorDeclarations?: () => boolean;
	/** 解析当前执行上下文对应的活跃 AGY 会话 ID，保证并发多会话调用身份严格隔离 */
	resolveAgySessionId?: (ctx: ExtensionContext) => string | undefined;
}

/**
 * 构建全部 8 个模式 A 语义镜像工具定义。
 * 默认设为 `defaultActive: false` 且无 `promptSnippet`，仅在激活 `agy-tools` / `hybrid` 模式时动态启用。
 * 设为 `exposure: "model-only"`，确保不会被 `codemode` 等工具列为可编排子工具。
 */
export function createAgyMirrorToolDefinitions(
	broker: AgyTurnMirrorBroker,
	onUserAbortSession?: (agySessionId: string) => void,
	options?: MirrorToolDefinitionOptions,
): ToolDefinition<typeof MirrorToolParamsSchema, AgyMirrorToolDetails>[] {
	const labels: Record<AgyMirrorToolName, string> = {
		agy_read: "Antigravity Read",
		agy_edit: "Antigravity Edit",
		agy_write: "Antigravity Write",
		agy_bash: "Antigravity Shell",
		agy_search: "Antigravity Search",
		agy_subagent: "Antigravity Subagent",
		agy_task: "Antigravity Background Task",
		agy_tool: "Antigravity Tool",
	};

	return AGY_MIRROR_TOOL_NAMES.map((toolName) => {
		const renderers = getMirrorToolRenderers(toolName);
		return defineTool({
			name: toolName,
			label: labels[toolName],
			description: `Mirrors native Antigravity tool execution (${toolName}).`,
			parameters: MirrorToolParamsSchema,
			exposure: "model-only",
			defaultActive: false,
			executionMode: "parallel",
			prepareLoadout: options?.shouldHideMirrorDeclarations
				? () =>
						options.shouldHideMirrorDeclarations?.()
							? { hiddenDeclarations: [toolName] }
							: undefined
				: undefined,
			renderShell: renderers.renderShell,
			renderCall: renderers.renderCall,
			renderResult: renderers.renderResult,
			async execute(toolCallId, _params, signal, onUpdate, ctx) {
				const sessionScope: MirrorCallSessionScope | undefined = options?.resolveAgySessionId
					? { mode: "explicit", agySessionId: options.resolveAgySessionId(ctx) }
					: undefined;
				return broker.executeMirrorCall(
					toolCallId,
					signal,
					onUpdate,
					ctx,
					onUserAbortSession,
					sessionScope,
				);
			},
		});
	});
}
