import { fileURLToPath } from "node:url";
import type { ImageContent, JsonObject, TextContent } from "@earendil-works/pi-ai";
import {
	defineTool,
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

/** 等待后台任务 ID 与日志路径回填的最长时间，超时后按未知处理 */
const BACKGROUND_TASK_INFO_GRACE_MS = 800;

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

/**
 * 模式 A 镜像工具状态中枢，同时承载：
 * 1. `tool_call` / `tool_call_update` 与 `Mirror.execute()` 的跨循环实时同步；
 * 2. 并发 `session/request_permission` 与 `elicitation/create` 的 FIFO 互斥弹窗队列；
 * 3. `elicitation/create` 到 Pi 原生 `ctx.ui.select` / `ctx.ui.input` 的结构化表单映射。
 */
export class AgyTurnMirrorBroker {
	private readonly calls = new Map<string, TrackedMirrorCallState>();
	private fallbackUiContext?: ExtensionContext;
	private uiDialogMutex: Promise<void> = Promise.resolve();
	private detachedCallListener?: (agySessionId: string, calls: DetachedMirrorCall[]) => void;

	setFallbackUiContext(ctx: ExtensionContext | undefined): void {
		this.fallbackUiContext = ctx;
	}

	/** 注册「命令转入后台运行」回调，由协调器接手后续跟踪与界面展示 */
	setDetachedCallListener(
		listener: (agySessionId: string, calls: DetachedMirrorCall[]) => void,
	): void {
		this.detachedCallListener = listener;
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
	): ClassifiedMirrorCall {
		const classified = classifyAgyToolCall(payload);
		let state = this.calls.get(payload.toolCallId);

		if (!state) {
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
			this.calls.set(payload.toolCallId, state);
		} else {
			if (payload.title) state.title = payload.title;
			if (payload.kind) state.kind = payload.kind;
			if (payload.status) state.status = payload.status;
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
			state.failed = payload.status === "failed";
			if (state.resolveCompletion) {
				const resolver = state.resolveCompletion;
				state.resolveCompletion = undefined;
				resolver(this.buildToolResult(state));
			}
		} else if (state.onUpdate) {
			state.onUpdate(this.buildToolResult(state));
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
	): Promise<AgentToolResult<AgyMirrorToolDetails>> {
		const state = this.calls.get(toolCallId);
		if (!state) {
			return {
				content: [{ type: "text", text: "(completed)" }],
				details: {},
			};
		}

		state.onUpdate = onUpdate;
		state.activeCtx = ctx;
		state.activeSignal = signal;

		// 若在 Pi 调度到 execute() 前该原生工具已极速执行完毕，直接返回结果并清理记录
		if (state.completed) {
			if (state.detachReady) {
				await state.detachReady;
			}
			const finalRes = this.buildToolResult(state);
			this.calls.delete(toolCallId);
			if (state.failed) {
				const errMsg =
					finalRes.content.find((c): c is TextContent => c.type === "text")?.text ||
					"Tool execution failed";
				throw new Error(errMsg);
			}
			return finalRes;
		}

		if (state.contentBlocks.length > 0 || state.diffs.length > 0) {
			onUpdate?.(this.buildToolResult(state));
		}

		const result = await new Promise<AgentToolResult<AgyMirrorToolDetails>>((resolve, reject) => {
			if (signal?.aborted) {
				onUserAbortSession?.(state.agySessionId);
				reject(new Error("Tool execution aborted"));
				return;
			}

			const onAbort = () => {
				state.resolveCompletion = undefined;
				this.calls.delete(toolCallId);
				onUserAbortSession?.(state.agySessionId);
				reject(new Error("Tool execution aborted"));
			};

			signal?.addEventListener("abort", onAbort, { once: true });

			state.resolveCompletion = (res) => {
				signal?.removeEventListener("abort", onAbort);
				this.calls.delete(toolCallId);
				if (state.failed) {
					const errText =
						res.content.find((c): c is TextContent => c.type === "text")?.text ||
						"Tool execution failed";
					reject(new Error(errText));
				} else {
					resolve(res);
				}
			};
		});

		return result;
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
	): void {
		const state = this.calls.get(toolCallId);
		if (!state) return;
		if (details.taskId) state.taskId = details.taskId;
		if (details.logPath) state.logPath = details.logPath;
		const resolve = state.resolveDetachReady;
		state.resolveDetachReady = undefined;
		resolve?.();
	}

	/** 会话异常终止或取消时清理残留状态 */
	abortSessionCalls(agySessionId: string, reason = "Cancelled"): void {
		for (const [id, state] of Array.from(this.calls.entries())) {
			if (state.agySessionId !== agySessionId) continue;
			state.completed = true;
			state.failed = true;
			if (state.resolveCompletion) {
				const resolver = state.resolveCompletion;
				state.resolveCompletion = undefined;
				resolver({
					content: [{ type: "text", text: reason }],
					details: { status: "failed" },
				});
			}
			this.calls.delete(id);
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

	/** FIFO 串行化处理来自 AGY 主代理或并行 Subagent 的权限确认弹窗 */
	handlePermissionRequest(
		params: AcpRequestPermissionParams,
	): Promise<AcpRequestPermissionResult> {
		return this.enqueueUiDialog(async () => {
			const callId = params.toolCall?.toolCallId;
			const callState = callId ? this.calls.get(callId) : undefined;
			const uiCtx = callState?.activeCtx ?? this.fallbackUiContext;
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

	/** 处理 ACP `elicitation/create` 结构化提问请求 */
	handleElicitationRequest(
		params: AcpElicitationCreateParams,
	): Promise<AcpElicitationCreateResult> {
		return this.enqueueUiDialog(async () => {
			const activeCall = params.sessionId
				? Array.from(this.calls.values()).find(
						(c) =>
							c.agySessionId === params.sessionId &&
							!c.completed &&
							(c.activeCtx !== undefined || c.activeSignal !== undefined),
					)
				: undefined;
			const uiCtx = activeCall?.activeCtx ?? this.fallbackUiContext;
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

	private buildToolResult(
		state: TrackedMirrorCallState,
	): AgentToolResult<AgyMirrorToolDetails> {
		let content = [...state.contentBlocks];
		if (content.length === 0 && state.rawOutputText) {
			content = [{ type: "text", text: state.rawOutputText }];
		}
		if (content.length === 0 && state.diffs.length > 0) {
			content = [
				{
					type: "text",
					text: state.diffs.map((d) => `Updated ${d.path}`).join("\n"),
				},
			];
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
				return broker.executeMirrorCall(
					toolCallId,
					signal,
					onUpdate,
					ctx,
					onUserAbortSession,
				);
			},
		});
	});
}
