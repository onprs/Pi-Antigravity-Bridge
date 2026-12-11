import * as assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
	checkVersionPublished,
	classifyPublishFailure,
	hasAsyncProcessingNotice,
	publishPackageWithRetry,
} from "../.github/scripts/publish-npm.ts";

function makeMockFetch(
	handler: (url: string) => { status: number; body?: unknown },
): typeof fetch {
	return (async (input: string | URL | Request) => {
		const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
		const res = handler(url);
		return {
			status: res.status,
			ok: res.status >= 200 && res.status < 300,
			json: async () => res.body,
		} as Response;
	}) as typeof fetch;
}

describe("npm 发布重试与幂等校验脚本 (.github/scripts/publish-npm.ts)", () => {
	it("准确分类 Sigstore 透明日志错误、瞬时网络/5xx、版本冲突与永久鉴权错误", () => {
		assert.equal(
			classifyPublishFailure(
				"npm error code TLOG_CREATE_ENTRY_ERROR\nnpm error error creating tlog entry - (500) unexpected result from transparency log",
			),
			"transient",
		);
		assert.equal(
			classifyPublishFailure(
				"npm error code TLOG_CREATE_ENTRY_ERROR\nnpm error (409) an equivalent entry already exists",
			),
			"transient",
		);
		assert.equal(classifyPublishFailure("npm error code E502\n502 Bad Gateway"), "transient");
		assert.equal(classifyPublishFailure("request failed: ETIMEDOUT"), "transient");
		assert.equal(
			classifyPublishFailure(
				"npm error code EPUBLISHCONFLICT\nYou cannot publish over the previously published versions: 0.1.24.",
			),
			"conflict",
		);
		assert.equal(
			classifyPublishFailure("npm error code E401\n401 Unauthorized"),
			"auth_or_permanent",
		);
		assert.equal(
			classifyPublishFailure("npm error code E403\nTwo-factor authentication required"),
			"auth_or_permanent",
		);
		assert.equal(classifyPublishFailure("SyntaxError in build"), "unknown");

		assert.equal(
			hasAsyncProcessingNotice(
				"npm notice Your package is being processed and may take a few minutes to become available.\n+ pi-antigravity-bridge@0.1.24",
			),
			true,
		);
	});

	it("若目标版本已在 npm 仓库存在，预检直接幂等退出不重复调用 npm publish", async () => {
		let cmdCalls = 0;
		const res = await publishPackageWithRetry({
			pkgName: "pi-antigravity-bridge",
			version: "0.1.24",
			fetchImpl: makeMockFetch(() => ({
				status: 200,
				body: {
					"dist-tags": { latest: "0.1.24" },
					versions: { "0.1.23": {}, "0.1.24": {} },
				},
			})),
			runCommand: async () => {
				cmdCalls++;
				return { exitCode: 0, output: "" };
			},
			sleep: async () => {},
			log: () => {},
			warn: () => {},
		});

		assert.equal(cmdCalls, 0);
		assert.deepEqual(res, {
			status: "already_published",
			attempts: 0,
			verifiedOnRegistry: true,
		});
	});

	it("遇到 TLOG_CREATE_ENTRY_ERROR (500) 后按退避重试保留 --provenance 并等待异步处理上线", async () => {
		const recordedArgs: string[][] = [];
		const sleptMs: number[] = [];
		let publishSeq = 0;
		let registryChecks = 0;

		const res = await publishPackageWithRetry({
			pkgName: "@scope/demo",
			version: "1.2.3",
			maxAttempts: 4,
			retryDelaysMs: [100, 200, 400],
			postPublishPollTimeoutMs: 5_000,
			postPublishPollIntervalMs: 50,
			fetchImpl: makeMockFetch((url) => {
				assert.ok(url.includes("/%40scope/demo?t="));
				registryChecks++;
				// 前几次预检/出错回查与发布后首次轮询仍未出现，第 7 次检查时上线
				if (registryChecks >= 7) {
					return {
						status: 200,
						body: { "dist-tags": { latest: "1.2.3" }, versions: { "1.2.3": {} } },
					};
				}
				return { status: 200, body: { "dist-tags": { latest: "1.2.2" }, versions: { "1.2.2": {} } } };
			}),
			runCommand: async (_cmd, args) => {
				recordedArgs.push([...args]);
				publishSeq++;
				if (publishSeq === 1) {
					return {
						exitCode: 1,
						output:
							"npm error code TLOG_CREATE_ENTRY_ERROR\nnpm error error creating tlog entry - (500) unexpected result from transparency log",
					};
				}
				if (publishSeq === 2) {
					return {
						exitCode: 1,
						output:
							"npm error code TLOG_CREATE_ENTRY_ERROR\nnpm error (409) an equivalent entry already exists",
					};
				}
				return {
					exitCode: 0,
					output:
						"npm notice Your package is being processed and may take a few minutes to become available.\n+ @scope/demo@1.2.3",
				};
			},
			sleep: async (ms) => {
				sleptMs.push(ms);
			},
			log: () => {},
			warn: () => {},
		});

		assert.equal(publishSeq, 3);
		assert.deepEqual(recordedArgs, [
			["publish", "--provenance", "--access", "public"],
			["publish", "--provenance", "--access", "public"],
			["publish", "--provenance", "--access", "public"],
		]);
		assert.deepEqual(sleptMs, [100, 200, 50]);
		assert.deepEqual(res, {
			status: "published",
			attempts: 3,
			verifiedOnRegistry: true,
		});
	});

	it("发生 TLOG 错误或 EPUBLISHCONFLICT 后若仓库已实际落盘该版本，立即按成功收敛", async () => {
		let checkCount = 0;
		const resConflict = await publishPackageWithRetry({
			pkgName: "pi-antigravity-bridge",
			version: "0.1.24",
			fetchImpl: makeMockFetch(() => {
				checkCount++;
				if (checkCount === 1) {
					return { status: 200, body: { versions: { "0.1.23": {} } } };
				}
				return { status: 200, body: { versions: { "0.1.23": {}, "0.1.24": {} } } };
			}),
			runCommand: async () => ({
				exitCode: 1,
				output: "npm error code EPUBLISHCONFLICT\nYou cannot publish over the previously published versions",
			}),
			sleep: async () => {},
			log: () => {},
			warn: () => {},
		});
		assert.equal(resConflict.status, "already_published");
		assert.equal(resConflict.attempts, 1);

		let tlogCheckCount = 0;
		const resTlogLanded = await publishPackageWithRetry({
			pkgName: "pi-antigravity-bridge",
			version: "0.1.24",
			fetchImpl: makeMockFetch(() => {
				tlogCheckCount++;
				if (tlogCheckCount === 1) {
					return { status: 200, body: { versions: { "0.1.23": {} } } };
				}
				return { status: 200, body: { versions: { "0.1.23": {}, "0.1.24": {} } } };
			}),
			runCommand: async () => ({
				exitCode: 1,
				output: "npm error code TLOG_CREATE_ENTRY_ERROR\n(500) unexpected result from transparency log",
			}),
			sleep: async () => {},
			log: () => {},
			warn: () => {},
		});
		assert.equal(resTlogLanded.status, "already_published");
		assert.equal(resTlogLanded.attempts, 1);
	});

	it("鉴权失败 (E401/E403) 立即终止不重试，持续瞬时失败达到上限后显式报错", async () => {
		let authAttempts = 0;
		await assert.rejects(
			publishPackageWithRetry({
				pkgName: "pi-antigravity-bridge",
				version: "0.1.24",
				maxAttempts: 5,
				fetchImpl: makeMockFetch(() => ({ status: 404 })),
				runCommand: async () => {
					authAttempts++;
					return { exitCode: 1, output: "npm error code E401\n401 Unauthorized" };
				},
				sleep: async () => {},
				log: () => {},
				warn: () => {},
			}),
			/鉴权或不可恢复错误/,
		);
		assert.equal(authAttempts, 1);

		let transientAttempts = 0;
		const usedProvenanceFlags: boolean[] = [];
		await assert.rejects(
			publishPackageWithRetry({
				pkgName: "pi-antigravity-bridge",
				version: "0.1.24",
				maxAttempts: 3,
				retryDelaysMs: [10, 20],
				fetchImpl: makeMockFetch(() => ({ status: 404 })),
				runCommand: async (_cmd, args) => {
					transientAttempts++;
					usedProvenanceFlags.push(args.includes("--provenance"));
					return {
						exitCode: 1,
						output: "npm error code TLOG_CREATE_ENTRY_ERROR",
					};
				},
				sleep: async () => {},
				log: () => {},
				warn: () => {},
			}),
			/已重试 3 次仍发布失败/,
		);
		assert.equal(transientAttempts, 3);
		assert.deepEqual(usedProvenanceFlags, [true, true, true]);
	});

	it("显式关闭 provenance 时省略 --provenance，且 checkVersionPublished 能容错处理异常响应", async () => {
		let capturedArgs: string[] = [];
		const res = await publishPackageWithRetry({
			pkgName: "pi-antigravity-bridge",
			version: "0.1.24",
			provenance: false,
			fetchImpl: makeMockFetch(() => ({ status: 200, body: { versions: { "0.1.24": {} } } })),
			runCommand: async (_cmd, args) => {
				capturedArgs = [...args];
				return { exitCode: 0, output: "+ pi-antigravity-bridge@0.1.24" };
			},
			sleep: async () => {},
			log: () => {},
			warn: () => {},
		});
		// 预检返回 missing 时才会执行发布；上面预检命中了 200，所以再测一次 missing -> published
		assert.equal(res.status, "already_published");
		assert.deepEqual(capturedArgs, []);

		let calls = 0;
		const resNoProv = await publishPackageWithRetry({
			pkgName: "pi-antigravity-bridge",
			version: "0.1.24",
			provenance: false,
			fetchImpl: makeMockFetch(() => {
				calls++;
				return calls === 1
					? { status: 404 }
					: { status: 200, body: { versions: { "0.1.24": {} } } };
			}),
			runCommand: async (_cmd, args) => {
				capturedArgs = [...args];
				return { exitCode: 0, output: "+ pi-antigravity-bridge@0.1.24" };
			},
			sleep: async () => {},
			log: () => {},
			warn: () => {},
		});
		assert.equal(resNoProv.status, "published");
		assert.deepEqual(capturedArgs, ["publish", "--access", "public"]);

		const errCheck = await checkVersionPublished("pi-antigravity-bridge", "0.1.24", {
			fetchImpl: makeMockFetch(() => ({ status: 503 })),
		});
		assert.deepEqual(errCheck, { state: "error", reason: "HTTP 503" });

		// 发布后轮询耗尽窗口仍未查到时，应按 maxPolls 安全退出并标记 verifiedOnRegistry: false
		const warnings: string[] = [];
		const pollSleepCalls: number[] = [];
		const resTimeout = await publishPackageWithRetry({
			pkgName: "pi-antigravity-bridge",
			version: "0.1.24",
			postPublishPollTimeoutMs: 120,
			postPublishPollIntervalMs: 50,
			fetchImpl: makeMockFetch(() => ({ status: 404 })),
			runCommand: async () => ({
				exitCode: 0,
				output: "npm notice Your package is being processed and may take a few minutes to become available.",
			}),
			sleep: async (ms) => {
				pollSleepCalls.push(ms);
			},
			log: () => {},
			warn: (msg) => {
				warnings.push(msg);
			},
		});
		assert.equal(resTimeout.status, "published");
		assert.equal(resTimeout.verifiedOnRegistry, false);
		assert.equal(pollSleepCalls.length, 3);
		assert.equal(warnings.length, 1);
	});
});
