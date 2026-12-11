import type { ExtensionContext } from "@earendil-works/pi-coding-agent";
import type { AcpTierInfo } from "../acp/protocol.ts";
import type { BridgeConfig } from "../config.ts";
import {
	ANTIGRAVITY_PROVIDER_ID,
	isVirtualModelSelection,
} from "../catalog/model-discovery.ts";

export const STATUS_BAR_KEY = "antigravity";

export interface RuntimeTelemetrySnapshot {
	agySessionId?: string;
	tier?: AcpTierInfo;
	usedTokens?: number;
	windowSize?: number;
	backendCompactedRecently?: boolean;
	/** 当前会话后端实际生效的 AGY 原生执行模式 */
	effectiveExecMode?: string;
	/** 当前是否存在正在进行中的 Antigravity 推理轮次 */
	activeTurn?: boolean;
	/** 当前仍在后台运行的 Antigravity 原生命令数量 */
	runningBackgroundTasks?: number;
}

function isContextUsingAntigravity(
	ctx: ExtensionContext,
	telemetry: RuntimeTelemetrySnapshot,
): boolean {
	if (ctx.model?.provider === ANTIGRAVITY_PROVIDER_ID) {
		return true;
	}
	if (!isVirtualModelSelection(ctx.model)) {
		return false;
	}
	if (telemetry.activeTurn || (telemetry.runningBackgroundTasks ?? 0) > 0) {
		return true;
	}
	try {
		const branch = ctx.sessionManager?.getBranch?.();
		if (Array.isArray(branch)) {
			for (let i = branch.length - 1; i >= 0; i--) {
				const entry = branch[i] as {
					type?: string;
					message?: { role?: string; provider?: string; stopReason?: string };
				};
				if (
					entry?.type === "message" &&
					entry.message?.role === "assistant" &&
					entry.message.stopReason !== "error" &&
					entry.message.stopReason !== "aborted"
				) {
					return entry.message.provider === ANTIGRAVITY_PROVIDER_ID;
				}
			}
		}
	} catch {
		// 忽略精简上下文未实现 sessionManager.getBranch 的场景
	}
	return false;
}

/**
 * 构建面向最终用户的简洁状态栏标识（仅展示模式与后端压缩标记，避免与 Pi 自带的上下文窗口进度重复）。
 * 在选中 `antigravity` 模型、或虚拟路由模型当前正路由至 `antigravity` 时展示；切换至其他 Provider 时自动清除。
 */
export function updateAntigravityStatusBar(
	ctx: ExtensionContext | undefined,
	config: BridgeConfig,
	telemetry: RuntimeTelemetrySnapshot,
): void {
	if (!ctx || !ctx.hasUI) return;

	if (!ctx.model || !isContextUsingAntigravity(ctx, telemetry)) {
		ctx.ui.setStatus(STATUS_BAR_KEY, undefined);
		return;
	}

	let badge: string;
	const execMode = telemetry.effectiveExecMode ?? config.agyExecutionMode;
	if (config.toolMode === "pi-tools") {
		badge = "AGY:pi-tools";
	} else if (config.toolMode === "agy-tools") {
		badge = `AGY:native(${execMode})`;
	} else {
		badge = `AGY:hybrid(${execMode})`;
	}

	if (telemetry.backendCompactedRecently) {
		badge += " [checkpointed]";
	}

	if ((telemetry.runningBackgroundTasks ?? 0) > 0) {
		badge += ` · 后台任务 ${telemetry.runningBackgroundTasks}`;
	}

	ctx.ui.setStatus(STATUS_BAR_KEY, badge);
}
