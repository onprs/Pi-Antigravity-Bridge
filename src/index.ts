import { spawnSync } from "node:child_process";
import * as fs from "node:fs";
import * as path from "node:path";
import type {
	OAuthCredentials,
	OAuthLoginCallbacks,
} from "@earendil-works/pi-ai";
import type {
	ExtensionAPI,
	ExtensionContext,
	ProviderConfig,
	TurnEndEvent,
} from "@earendil-works/pi-coding-agent";
import { buildAgySpawnSpec, resolveAgyBinary } from "./acp/binary-resolver.ts";
import { computeAgyAuthStateFingerprint } from "./acp/auth-state.ts";
import { AcpProcessManager } from "./acp/process-manager.ts";
import {
	ANTIGRAVITY_API_ID,
	ANTIGRAVITY_BASE_URL,
	ANTIGRAVITY_PROVIDER_ID,
	type ChatModelConfig,
	getSeedModels,
	isVirtualModelSelection,
	probeLiveAntigravityCatalog,
	readCachedCatalog,
} from "./catalog/model-discovery.ts";
import { loadBridgeConfig, resolvePiAgentDir } from "./config.ts";
import { discoverAgySkillDirectoriesForPi } from "./session/customization-mounter.ts";
import { extractVisibleMessages } from "./session/reconcile.ts";
import { TurnCoordinator } from "./session/turn-coordinator.ts";
import {
	AgyTurnMirrorBroker,
	createAgyMirrorToolDefinitions,
} from "./tools/agy-mirror-tools.ts";
import { createAgyToolRendererResolver } from "./tools/agy-renderers.ts";
import {
	registerAntigravityCommands,
	ToolActivationController,
} from "./ui/commands.ts";
import { updateAntigravityStatusBar } from "./ui/status-bar.ts";

const SENTINEL_API_KEY = "agy-managed";
const TEN_YEARS_MS = 10 * 365 * 24 * 60 * 60 * 1000;
const MODEL_CACHE_STALE_MS = 6 * 60 * 60 * 1000;

/**
 * 读取 Pi 的 `trust.json` 判断指定工作目录在 `resources_discover` 早期阶段是否已被授予项目信任。
 */
function checkProjectTrustedFromStore(cwd: string): boolean {
	try {
		const trustFile = path.join(resolvePiAgentDir(), "trust.json");
		if (!fs.existsSync(trustFile)) return false;
		const parsed: unknown = JSON.parse(fs.readFileSync(trustFile, "utf8"));
		if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return false;
		const store = parsed as Record<string, unknown>;
		const isWin = process.platform === "win32";
		const norm = (p: string) => {
			let resolved = p;
			try {
				resolved = fs.realpathSync(p);
			} catch {
				resolved = path.resolve(p);
			}
			return isWin ? resolved.toLowerCase() : resolved;
		};

		const normalizedStore = new Map<string, boolean>();
		for (const [k, v] of Object.entries(store)) {
			if (typeof v === "boolean") {
				normalizedStore.set(norm(k), v);
			}
		}

		let current = norm(cwd);
		while (true) {
			const decision = normalizedStore.get(current);
			if (typeof decision === "boolean") {
				return decision;
			}
			const parent = path.dirname(current);
			if (parent === current) return false;
			current = parent;
		}
	} catch {
		return false;
	}
}

/**
 * Pi × Antigravity ACP 桥接扩展主入口。
 */
export default function antigravityBridgeExtension(pi: ExtensionAPI): void {
	let currentConfig = loadBridgeConfig();
	const processManager = new AcpProcessManager();
	const mirrorBroker = new AgyTurnMirrorBroker();
	const coordinator = new TurnCoordinator(pi, processManager, mirrorBroker, currentConfig, {
		persistObservedLimits: true,
	});
	const toolActivation = new ToolActivationController(pi);

	let currentAuthFingerprint = computeAgyAuthStateFingerprint(currentConfig);
	const cachedCatalog = readCachedCatalog(process.env, {
		authFingerprint: currentAuthFingerprint,
	});
	if (cachedCatalog?.tier) {
		coordinator.setLatestTier(cachedCatalog.tier);
	}
	let currentModels: ChatModelConfig[] = cachedCatalog?.models ?? getSeedModels();
	let currentModelsUpdatedAt = cachedCatalog?.updatedAt ?? 0;
	/** 认证切换代次：仅在实际切换账号或显式认证重置时推进 */
	let providerAuthEpoch = 0;
	/** 在线模型探测代次：仅在发起真实网络探测时推进，绝不被离线 refreshModels({ allowNetwork: false }) 干扰（P0-2） */
	let onlineProbeEpoch = 0;
	/** 最近一次调用 pi.registerProvider 时对应的认证指纹，防止离线 refreshModels 提前推进指纹导致后续跳过注册 */
	let lastRegisteredAuthFingerprint: string | undefined;

	/** 统一检测认证指纹变化：切换账号后立即推进代次、清空旧账号 tier 并将模型目录重置为目标账号缓存或纯净官方种子 */
	const reconcileProviderAuthState = (
		nextAuthFp: string,
		diskCache?: ReturnType<typeof readCachedCatalog>,
	): boolean => {
		if (nextAuthFp === currentAuthFingerprint) {
			return false;
		}
		currentAuthFingerprint = nextAuthFp;
		providerAuthEpoch++;
		currentModels =
			diskCache?.models && diskCache.models.length > 0 ? diskCache.models : getSeedModels();
		currentModelsUpdatedAt = diskCache?.updatedAt ?? 0;
		coordinator.setLatestTier(diskCache?.tier, true);
		return true;
	};

	const buildProviderConfig = (models: ChatModelConfig[]): ProviderConfig => ({
		name: "Google Antigravity (ACP)",
		baseUrl: ANTIGRAVITY_BASE_URL,
		apiKey: SENTINEL_API_KEY,
		api: ANTIGRAVITY_API_ID,
		models,
		streamSimple: (model, context, options) => coordinator.streamSimple(model, context, options),
		async refreshModels(refreshCtx) {
			const expectedAuthFp = computeAgyAuthStateFingerprint(coordinator.config);
			const diskForExpected = readCachedCatalog(process.env, {
				authFingerprint: expectedAuthFp,
			});
			const authSwitched = reconcileProviderAuthState(expectedAuthFp, diskForExpected);
			if (!refreshCtx.allowNetwork) {
				// 离线刷新绝不推进 onlineProbeEpoch，避免 Pi registerProvider 异步触发的离线刷新误杀在途在线探测（P0-2）
				const diskUpdatedAt = diskForExpected?.updatedAt ?? 0;
				if (
					!authSwitched &&
					diskForExpected?.models &&
					diskForExpected.models.length > 0 &&
					(currentModelsUpdatedAt === 0 || diskUpdatedAt >= currentModelsUpdatedAt)
				) {
					if (diskForExpected.tier) {
						coordinator.setLatestTier(diskForExpected.tier);
					}
					currentModels = diskForExpected.models;
					currentModelsUpdatedAt = diskUpdatedAt;
				}
				return currentModels;
			}
			const myAuthEpoch = providerAuthEpoch;
			const myOnlineEpoch = ++onlineProbeEpoch;
			const snapshot = await probeLiveAntigravityCatalog(
				processManager,
				coordinator.config,
				process.cwd(),
				{ signal: refreshCtx.signal, force: refreshCtx.force },
			);
			const currentAuthFp = computeAgyAuthStateFingerprint(coordinator.config);
			const changedDuringProbe = reconcileProviderAuthState(
				currentAuthFp,
				readCachedCatalog(process.env, { authFingerprint: currentAuthFp }),
			);
			if (
				changedDuringProbe ||
				myAuthEpoch !== providerAuthEpoch ||
				myOnlineEpoch !== onlineProbeEpoch ||
				refreshCtx.signal?.aborted ||
				(snapshot.authFingerprint && snapshot.authFingerprint !== currentAuthFp)
			) {
				return currentModels;
			}
			coordinator.setLatestTier(snapshot.tier, true);
			currentModels = snapshot.models;
			currentModelsUpdatedAt = snapshot.updatedAt;
			return snapshot.models;
		},
		oauth: {
			name: "Google Antigravity CLI (agy)",
			isSubscription: true,
			async login(callbacks: OAuthLoginCallbacks): Promise<OAuthCredentials> {
				callbacks.onProgress?.(
					"认证由官方 agy CLI 本地自行管理，本扩展不读取或存储任何 OAuth 令牌。",
				);
				const bin = resolveAgyBinary({
					configuredBin: coordinator.config.agyBin,
					geminiDir: coordinator.config.geminiDir,
				});
				if (!bin) {
					throw new Error("未找到本机 agy 可执行文件，请先安装 Antigravity CLI。");
				}

				// 先探测当前本机 agy 是否已处于有效登录态（强制绕过短缓存并刷新连接池，避免 OS Keyring 登出后 15 秒内误命中旧态）
				try {
					const beforeLoginFp = computeAgyAuthStateFingerprint(coordinator.config);
					if (
						reconcileProviderAuthState(
							beforeLoginFp,
							readCachedCatalog(process.env, { authFingerprint: beforeLoginFp }),
						) ||
						lastRegisteredAuthFingerprint !== currentAuthFingerprint
					) {
						registerCurrentProvider();
					}
					const myAuthEpoch = providerAuthEpoch;
					const myOnlineEpoch = ++onlineProbeEpoch;
					const snapshot = await probeLiveAntigravityCatalog(
						processManager,
						coordinator.config,
						process.cwd(),
						{ signal: callbacks.signal, force: true, refreshAuth: true },
					);
					const liveAuthFp = computeAgyAuthStateFingerprint(coordinator.config);
					const changedDuringLoginProbe = reconcileProviderAuthState(
						liveAuthFp,
						readCachedCatalog(process.env, { authFingerprint: liveAuthFp }),
					);
					if (changedDuringLoginProbe || lastRegisteredAuthFingerprint !== currentAuthFingerprint) {
						registerCurrentProvider();
					}
					if (snapshot.models.length > 0) {
						if (
							!changedDuringLoginProbe &&
							myAuthEpoch === providerAuthEpoch &&
							myOnlineEpoch === onlineProbeEpoch &&
							(!snapshot.authFingerprint || snapshot.authFingerprint === liveAuthFp)
						) {
							currentModels = snapshot.models;
							currentModelsUpdatedAt = snapshot.updatedAt;
							coordinator.setLatestTier(snapshot.tier, true);
							registerCurrentProvider();
						}
						return {
							access: SENTINEL_API_KEY,
							refresh: SENTINEL_API_KEY,
							expires: Date.now() + TEN_YEARS_MS,
						};
					}
				} catch {
					// 未登录或探测失败时继续后续引导
				}

				const activeCtx = coordinator.getActiveContext();
				if (activeCtx?.mode === "tui") {
					throw new Error(
						"当前处于交互式 TUI 面板，请按 Esc 返回后执行 `/agy login`（自动安全释放并恢复终端完成登录），或在独立终端运行 `agy acp --login`。",
					);
				}

				const loginSpec = buildAgySpawnSpec(bin, [
					"acp",
					"--login",
					"--gemini-dir",
					coordinator.config.geminiDir,
				]);
				const res = spawnSync(loginSpec.command, loginSpec.args, {
					stdio: "inherit",
					windowsVerbatimArguments: loginSpec.windowsVerbatimArguments,
				});
				if (res.status !== 0) {
					throw new Error("官方 agy 登录未完成，可在独立终端运行 `agy acp --login` 后重试。");
				}

				await coordinator.markSessionsForAuthRefresh(true);

				return {
					access: SENTINEL_API_KEY,
					refresh: SENTINEL_API_KEY,
					expires: Date.now() + TEN_YEARS_MS,
				};
			},
			async refreshToken(credentials: OAuthCredentials): Promise<OAuthCredentials> {
				return {
					...credentials,
					access: SENTINEL_API_KEY,
					expires: Date.now() + TEN_YEARS_MS,
				};
			},
			getApiKey(): string {
				return SENTINEL_API_KEY;
			},
		},
	});

	const registerCurrentProvider = (): void => {
		lastRegisteredAuthFingerprint = currentAuthFingerprint;
		pi.registerProvider(ANTIGRAVITY_PROVIDER_ID, buildProviderConfig(currentModels));
	};

	// 1. 注册 Antigravity 自定义 Provider
	registerCurrentProvider();

	// 2. 注册模式 A 镜像工具定义与全局渲染器（支持历史回放与 HTML 导出渲染）
	const mirrorTools = createAgyMirrorToolDefinitions(
		mirrorBroker,
		(agySessionId) => {
			coordinator.cancelAgySessionById(agySessionId);
		},
		{
			shouldHideMirrorDeclarations: () => toolActivation.shouldHideMirrorDeclarations(),
			resolveAgySessionId: (ctx) => coordinator.getActiveAgySessionId(ctx),
		},
	);
	for (const tool of mirrorTools) {
		pi.registerTool(tool);
	}
	pi.registerToolRenderer(createAgyToolRendererResolver());

	// 3. 注册 `/agy` 命令族
	let backgroundRefreshController: AbortController | undefined;
	const refreshAndReRegisterModels = async (
		ctx: ExtensionContext,
		overrideSignal?: AbortSignal,
		options?: { refreshAuth?: boolean },
	): Promise<number> => {
		const signal = overrideSignal ?? ctx.signal;
		const beforeAuthFp = computeAgyAuthStateFingerprint(coordinator.config);
		if (
			reconcileProviderAuthState(
				beforeAuthFp,
				readCachedCatalog(process.env, { authFingerprint: beforeAuthFp }),
			) ||
			lastRegisteredAuthFingerprint !== currentAuthFingerprint
		) {
			registerCurrentProvider();
		}
		if (options?.refreshAuth) {
			providerAuthEpoch++;
		}
		const myAuthEpoch = providerAuthEpoch;
		const myOnlineEpoch = ++onlineProbeEpoch;
		const snapshot = await probeLiveAntigravityCatalog(
			processManager,
			coordinator.config,
			ctx.cwd,
			{ signal, force: true, refreshAuth: options?.refreshAuth },
		);
		const currentAuthFp = computeAgyAuthStateFingerprint(coordinator.config);
		const changedDuringProbe = reconcileProviderAuthState(
			currentAuthFp,
			readCachedCatalog(process.env, { authFingerprint: currentAuthFp }),
		);
		if (changedDuringProbe || lastRegisteredAuthFingerprint !== currentAuthFingerprint) {
			registerCurrentProvider();
		}
		if (
			changedDuringProbe ||
			signal?.aborted ||
			myAuthEpoch !== providerAuthEpoch ||
			myOnlineEpoch !== onlineProbeEpoch ||
			(snapshot.authFingerprint && snapshot.authFingerprint !== currentAuthFp)
		) {
			return currentModels.length;
		}
		coordinator.setLatestTier(snapshot.tier, true);
		currentModels = snapshot.models;
		currentModelsUpdatedAt = snapshot.updatedAt;
		registerCurrentProvider();
		updateAntigravityStatusBar(ctx, coordinator.config, coordinator.getTelemetrySnapshot());
		return currentModels.length;
	};

	registerAntigravityCommands({
		pi,
		processManager,
		coordinator,
		toolActivation,
		onRefreshProviderModels: (ctx, options) => refreshAndReRegisterModels(ctx, undefined, options),
	});

	// 4. 注册可选的反向 AGY Skills 发现钩子
	pi.on("resources_discover", (event) => {
		const isTrusted =
			coordinator.getActiveContext()?.cwd === event.cwd
				? (coordinator.getActiveContext()?.isProjectTrusted() ?? false)
				: checkProjectTrustedFromStore(event.cwd);
		const cfg = loadBridgeConfig({ cwd: event.cwd, isProjectTrusted: isTrusted });
		const skillDirs = discoverAgySkillDirectoriesForPi(cfg, event.cwd);
		if (skillDirs.length === 0) {
			return undefined;
		}
		return { skillPaths: skillDirs };
	});

	// 5. 会话生命周期与状态栏同步钩子
	pi.on("session_start", (_event, ctx) => {
		currentConfig = loadBridgeConfig({
			cwd: ctx.cwd,
			isProjectTrusted: ctx.isProjectTrusted(),
		});
		const nextAuthFingerprint = computeAgyAuthStateFingerprint(currentConfig);
		coordinator.setConfig(currentConfig);
		coordinator.setActiveContext(ctx);
		toolActivation.syncForContext(ctx, currentConfig);

		// 若首次加载尚无本地缓存快照、切换了账号或缓存已超过 6 小时，立即隔离旧账号模型并后台静默探测最新模型目录
		const diskCache = readCachedCatalog(process.env, {
			authFingerprint: nextAuthFingerprint,
		});
		if (
			reconcileProviderAuthState(nextAuthFingerprint, diskCache) ||
			lastRegisteredAuthFingerprint !== currentAuthFingerprint
		) {
			registerCurrentProvider();
		}
		const isCacheStale =
			!diskCache ||
			typeof diskCache.updatedAt !== "number" ||
			Date.now() - diskCache.updatedAt > MODEL_CACHE_STALE_MS;
		if (isCacheStale) {
			backgroundRefreshController?.abort();
			backgroundRefreshController = new AbortController();
			void refreshAndReRegisterModels(ctx, backgroundRefreshController.signal).catch(() => {});
		}
	});

	pi.on("model_select", (_event, ctx) => {
		coordinator.setActiveContext(ctx);
		toolActivation.syncForContext(ctx, coordinator.config);
		updateAntigravityStatusBar(ctx, coordinator.config, coordinator.getTelemetrySnapshot());
	});

	pi.on("before_agent_start", (_event, ctx) => {
		coordinator.setActiveContext(ctx);
		toolActivation.syncForContext(ctx, coordinator.config);
	});

	pi.on("turn_end", async (event: TurnEndEvent, ctx) => {
		const isAgyModel = ctx.model?.provider === ANTIGRAVITY_PROVIDER_ID;
		const isAgyAssistantTurn =
			event.message.role === "assistant" &&
			event.message.provider === ANTIGRAVITY_PROVIDER_ID;
		// 仅允许真实由 Antigravity 产出的轮次推进同步水位与落盘锚点，杜绝外部 Provider 流式期间切回 AGY 污染同步前缀（P1-6）
		if (!isAgyAssistantTurn) {
			if (isAgyModel && event.outcome === "aborted") {
				coordinator.cancelActiveTurnForPiSession(ctx.sessionManager.getSessionId());
			}
			if (isAgyModel || isVirtualModelSelection(ctx.model)) {
				updateAntigravityStatusBar(ctx, coordinator.config, coordinator.getTelemetrySnapshot());
			}
			return;
		}
		const stopReason = event.message.role === "assistant" ? event.message.stopReason : undefined;
		if (stopReason === "toolUse") {
			updateAntigravityStatusBar(ctx, coordinator.config, coordinator.getTelemetrySnapshot());
			return;
		}
		if (
			stopReason === "aborted" ||
			stopReason === "error" ||
			event.outcome !== "completed"
		) {
			if (stopReason === "aborted" || event.outcome === "aborted") {
				coordinator.cancelActiveTurnForPiSession(ctx.sessionManager.getSessionId());
			}
			updateAntigravityStatusBar(ctx, coordinator.config, coordinator.getTelemetrySnapshot());
			return;
		}
		const visible = extractVisibleMessages(event.context.llmMessages);
		await coordinator.persistTurnAnchor(visible, ctx.sessionManager.getSessionId());
		updateAntigravityStatusBar(ctx, coordinator.config, coordinator.getTelemetrySnapshot());
	});

	pi.on("agent_end", (_event, ctx) => {
		// 若用户在本地工具执行间隙按下 Esc 中断退出，同步结算挂起的后台 MCP 请求并异步发送 session/cancel
		coordinator.cancelActiveTurnForPiSession(ctx.sessionManager.getSessionId());
		updateAntigravityStatusBar(ctx, coordinator.config, coordinator.getTelemetrySnapshot());
	});

	pi.on("session_before_compact", async (event, ctx) => {
		return coordinator.tryProvideBackendCompactionForAutoCompact(event, ctx);
	});

	pi.on("session_compact_failed", (_event, ctx) => {
		coordinator.handleSessionCompactFailed(ctx);
	});

	pi.on("session_compact", async (event, ctx) => {
		// 若本次压缩同步自当前活跃 AGY 会话的原生 Checkpointer，则原地保留热会话；否则关闭旧会话使下一轮轻装重启
		await coordinator.handleSessionCompact(event, ctx);
		updateAntigravityStatusBar(ctx, coordinator.config, coordinator.getTelemetrySnapshot());
	});

	pi.on("session_tree", (_event, ctx) => {
		coordinator.handleSessionCompactFailed(ctx);
		coordinator.setActiveContext(ctx);
		toolActivation.syncForContext(ctx, coordinator.config);
		updateAntigravityStatusBar(ctx, coordinator.config, coordinator.getTelemetrySnapshot());
	});

	pi.on("session_shutdown", async () => {
		backgroundRefreshController?.abort();
		backgroundRefreshController = undefined;
		await coordinator.dispose();
	});
}
