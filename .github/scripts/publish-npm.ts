import { spawn } from "node:child_process";
import * as fs from "node:fs";
import * as path from "node:path";
import { fileURLToPath } from "node:url";

export type PublishFailureKind =
	| "auth_or_permanent"
	| "conflict"
	| "transient"
	| "unknown";

export type RegistryCheckResult =
	| { state: "published"; isLatest: boolean }
	| { state: "missing" }
	| { state: "error"; reason: string };

export interface CommandRunResult {
	exitCode: number;
	output: string;
}

export interface PublishWithRetryOptions {
	pkgName?: string;
	version?: string;
	cwd?: string;
	provenance?: boolean;
	maxAttempts?: number;
	retryDelaysMs?: readonly number[];
	postPublishPollTimeoutMs?: number;
	postPublishPollIntervalMs?: number;
	registryBaseUrl?: string;
	runCommand?: (
		command: string,
		args: readonly string[],
		cwd: string,
	) => Promise<CommandRunResult>;
	fetchImpl?: typeof fetch;
	sleep?: (ms: number) => Promise<void>;
	now?: () => number;
	log?: (message: string) => void;
	warn?: (message: string) => void;
}

export interface PublishResult {
	status: "published" | "already_published";
	attempts: number;
	verifiedOnRegistry: boolean;
}

const DEFAULT_RETRY_DELAYS_MS = [15_000, 30_000, 60_000, 90_000] as const;
const DEFAULT_MAX_ATTEMPTS = 5;
const DEFAULT_POST_POLL_TIMEOUT_MS = 180_000;
const DEFAULT_POST_POLL_INTERVAL_MS = 10_000;

export function classifyPublishFailure(output: string): PublishFailureKind {
	const text = output || "";

	// 永久性认证、权限或包定义错误立即失败，避免无效重试
	if (
		/\b(E401|E403|ENEEDAUTH|E400|E402|EINVALIDTAGNAME|ENEEDOTP|EOTP)\b/i.test(text) ||
		/\b(401\s+Unauthorized|403\s+Forbidden|Two-factor authentication|invalid package\.json)\b/i.test(
			text,
		)
	) {
		return "auth_or_permanent";
	}

	// Sigstore 透明日志及上游网关/网络瞬断可安全重试
	if (
		/\bTLOG_CREATE_ENTRY_ERROR\b/i.test(text) ||
		/error creating tlog entry/i.test(text) ||
		/unexpected result from transparency log/i.test(text) ||
		/an equivalent entry already exists/i.test(text) ||
		/\b(E500|E502|E503|E504|E429)\b/i.test(text) ||
		/\b(500\s+Internal Server Error|502\s+Bad Gateway|503\s+Service Unavailable|504\s+Gateway Timeout|Too Many Requests)\b/i.test(
			text,
		) ||
		/\b(ETIMEDOUT|ECONNRESET|ECONNREFUSED|ENOTFOUND|EAI_AGAIN|EPIPE|ERR_HTTP2_[A-Z_]+)\b/i.test(
			text,
		) ||
		/socket hang up|network timeout|fetch failed/i.test(text)
	) {
		return "transient";
	}

	// npm 仓库版本已存在冲突（可能由前次异步受理后重试触发）
	if (
		/\bEPUBLISHCONFLICT\b/i.test(text) ||
		/cannot publish over the previously published versions?/i.test(text)
	) {
		return "conflict";
	}

	return "unknown";
}

export function hasAsyncProcessingNotice(output: string): boolean {
	return /being processed and may take a few minutes to become available/i.test(output);
}

export async function checkVersionPublished(
	pkgName: string,
	version: string,
	options?: {
		registryBaseUrl?: string;
		fetchImpl?: typeof fetch;
		now?: () => number;
	},
): Promise<RegistryCheckResult> {
	const baseUrl = (options?.registryBaseUrl ?? "https://registry.npmjs.org").replace(/\/+$/, "");
	const fetchFn = options?.fetchImpl ?? fetch;
	const cacheBust = (options?.now ?? Date.now)();
	const encodedName = pkgName
		.split("/")
		.map((part) => encodeURIComponent(part))
		.join("/");
	const url = `${baseUrl}/${encodedName}?t=${cacheBust}`;

	try {
		const res = await fetchFn(url, {
			headers: {
				Accept: "application/json",
				"Cache-Control": "no-cache",
			},
		});
		if (res.status === 404) {
			return { state: "missing" };
		}
		if (!res.ok) {
			return { state: "error", reason: `HTTP ${res.status}` };
		}
		const data = (await res.json()) as {
			versions?: Record<string, unknown>;
			"dist-tags"?: Record<string, unknown>;
		};
		if (data.versions && Object.prototype.hasOwnProperty.call(data.versions, version)) {
			const isLatest = data["dist-tags"]?.latest === version;
			return { state: "published", isLatest };
		}
		return { state: "missing" };
	} catch (error) {
		return {
			state: "error",
			reason: error instanceof Error ? error.message : String(error),
		};
	}
}

async function defaultRunCommand(
	command: string,
	args: readonly string[],
	cwd: string,
): Promise<CommandRunResult> {
	return new Promise<CommandRunResult>((resolve, reject) => {
		const child = spawn(command, [...args], {
			cwd,
			env: process.env,
			stdio: ["ignore", "pipe", "pipe"],
			shell: process.platform === "win32",
		});
		let combined = "";
		child.stdout.setEncoding("utf8");
		child.stderr.setEncoding("utf8");
		child.stdout.on("data", (chunk: string) => {
			combined += chunk;
			process.stdout.write(chunk);
		});
		child.stderr.on("data", (chunk: string) => {
			combined += chunk;
			process.stderr.write(chunk);
		});
		child.on("error", reject);
		child.on("close", (code) => {
			resolve({
				exitCode: code ?? 1,
				output: combined,
			});
		});
	});
}

function defaultSleep(ms: number): Promise<void> {
	return new Promise((resolve) => setTimeout(resolve, ms));
}

function readPackageIdentity(cwd: string): { pkgName: string; version: string } {
	const raw = fs.readFileSync(path.join(cwd, "package.json"), "utf8");
	const parsed = JSON.parse(raw) as { name?: unknown; version?: unknown };
	if (typeof parsed.name !== "string" || !parsed.name.trim()) {
		throw new Error("package.json 缺少有效的 name 字段");
	}
	if (typeof parsed.version !== "string" || !parsed.version.trim()) {
		throw new Error("package.json 缺少有效的 version 字段");
	}
	return { pkgName: parsed.name.trim(), version: parsed.version.trim() };
}

export async function publishPackageWithRetry(
	options: PublishWithRetryOptions = {},
): Promise<PublishResult> {
	const cwd = options.cwd ?? process.cwd();
	const identity =
		options.pkgName && options.version
			? { pkgName: options.pkgName, version: options.version }
			: readPackageIdentity(cwd);
	const { pkgName, version } = identity;

	const provenance = options.provenance ?? true;
	const maxAttempts = Math.max(1, options.maxAttempts ?? DEFAULT_MAX_ATTEMPTS);
	const retryDelaysMs = options.retryDelaysMs ?? DEFAULT_RETRY_DELAYS_MS;
	const postPollTimeoutMs = options.postPublishPollTimeoutMs ?? DEFAULT_POST_POLL_TIMEOUT_MS;
	const postPollIntervalMs = options.postPublishPollIntervalMs ?? DEFAULT_POST_POLL_INTERVAL_MS;
	const runCommand = options.runCommand ?? defaultRunCommand;
	const sleep = options.sleep ?? defaultSleep;
	const now = options.now ?? Date.now;
	const log = options.log ?? ((msg: string) => console.log(msg));
	const warn = options.warn ?? ((msg: string) => console.warn(msg));
	const npmBin = process.platform === "win32" ? "npm.cmd" : "npm";
	const publishArgs = ["publish", ...(provenance ? ["--provenance"] : []), "--access", "public"];

	const checkRegistry = () =>
		checkVersionPublished(pkgName, version, {
			registryBaseUrl: options.registryBaseUrl,
			fetchImpl: options.fetchImpl,
			now,
		});

	for (let attempt = 1; attempt <= maxAttempts; attempt++) {
		const preCheck = await checkRegistry();
		if (preCheck.state === "published") {
			log(`[publish-npm] ${pkgName}@${version} 已存在于 npm 仓库，跳过重复发布。`);
			return {
				status: "already_published",
				attempts: attempt - 1,
				verifiedOnRegistry: true,
			};
		}

		log(
			`[publish-npm] 开始第 ${attempt}/${maxAttempts} 次发布：npm ${publishArgs.join(" ")}`,
		);
		const res = await runCommand(npmBin, publishArgs, cwd);

		if (res.exitCode === 0) {
			const asyncProcessing = hasAsyncProcessingNotice(res.output);
			const deadline = now() + postPollTimeoutMs;
			const maxPolls =
				postPollTimeoutMs > 0 && postPollIntervalMs > 0
					? Math.ceil(postPollTimeoutMs / postPollIntervalMs) + 1
					: 1;
			let verified = false;

			for (let poll = 0; poll < maxPolls; poll++) {
				const check = await checkRegistry();
				if (check.state === "published") {
					verified = true;
					break;
				}
				if ((!asyncProcessing && postPollTimeoutMs <= 0) || poll + 1 >= maxPolls || now() >= deadline) {
					break;
				}
				log(
					`[publish-npm] 等待 ${pkgName}@${version} 在 npm 仓库索引生效（${Math.round(
						postPollIntervalMs / 1000,
					)}s 后重试检查）...`,
				);
				await sleep(postPollIntervalMs);
			}

			if (verified) {
				log(`[publish-npm] 已确认 ${pkgName}@${version} 在 npm 仓库上线。`);
			} else {
				warn(
					`[publish-npm] npm publish 已受理 ${pkgName}@${version}，但超出轮询窗口暂未在公共索引查到；通常几分钟内自动生效。`,
				);
			}
			return {
				status: "published",
				attempts: attempt,
				verifiedOnRegistry: verified,
			};
		}

		const failureKind = classifyPublishFailure(res.output);
		if (failureKind === "auth_or_permanent") {
			throw new Error(`[publish-npm] 遇到鉴权或不可恢复错误，终止重试（exit=${res.exitCode}）。`);
		}

		if (failureKind === "conflict") {
			let postConflictCheck = await checkRegistry();
			if (postConflictCheck.state !== "published") {
				await sleep(Math.min(postPollIntervalMs, 10_000));
				postConflictCheck = await checkRegistry();
			}
			if (postConflictCheck.state === "published") {
				log(`[publish-npm] 版本冲突但确认 ${pkgName}@${version} 已在 npm 仓库生效。`);
				return {
					status: "already_published",
					attempts: attempt,
					verifiedOnRegistry: true,
				};
			}
			throw new Error(
				`[publish-npm] npm 返回版本冲突且仓库未检出 ${pkgName}@${version}（exit=${res.exitCode}）。`,
			);
		}

		if (failureKind === "transient") {
			const postErrCheck = await checkRegistry();
			if (postErrCheck.state === "published") {
				log(`[publish-npm] 虽出现瞬时错误，但确认 ${pkgName}@${version} 已成功落地 npm 仓库。`);
				return {
					status: "already_published",
					attempts: attempt,
					verifiedOnRegistry: true,
				};
			}
			if (attempt < maxAttempts) {
				const delayMs =
					retryDelaysMs[Math.min(attempt - 1, retryDelaysMs.length - 1)] ?? 30_000;
				warn(
					`[publish-npm] 第 ${attempt} 次发布遇到可恢复错误，将在 ${Math.round(
						delayMs / 1000,
					)}s 后进行第 ${attempt + 1} 次尝试...`,
				);
				await sleep(delayMs);
				continue;
			}
			throw new Error(
				`[publish-npm] 已重试 ${maxAttempts} 次仍发布失败，请检查 npm/Sigstore 服务状态（exit=${res.exitCode}）。`,
			);
		}

		throw new Error(`[publish-npm] npm publish 失败且未命中可恢复规则（exit=${res.exitCode}）。`);
	}

	throw new Error(`[publish-npm] 未能完成 ${pkgName}@${version} 发布。`);
}

function isExecutedDirectly(): boolean {
	const entry = process.argv[1];
	if (!entry) return false;
	try {
		const entryReal = fs.realpathSync(entry);
		const selfReal = fs.realpathSync(fileURLToPath(import.meta.url));
		return process.platform === "win32"
			? entryReal.toLowerCase() === selfReal.toLowerCase()
			: entryReal === selfReal;
	} catch {
		return path.resolve(entry) === path.resolve(fileURLToPath(import.meta.url));
	}
}

if (isExecutedDirectly()) {
	const skipProvenance =
		process.argv.includes("--skip-provenance") ||
		process.env.SKIP_NPM_PROVENANCE === "true";
	publishPackageWithRetry({ provenance: !skipProvenance }).catch((error) => {
		console.error(error instanceof Error ? error.message : String(error));
		process.exitCode = 1;
	});
}
