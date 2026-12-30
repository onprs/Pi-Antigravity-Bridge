import * as assert from "node:assert/strict";
import * as crypto from "node:crypto";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { DatabaseSync } from "node:sqlite";
import { describe, it, type TestContext } from "node:test";
import { runToolCall } from "@earendil-works/pi-agent-core";
import {
	normalizeContext,
	type Api,
	type AssistantMessage,
	type AssistantMessageEvent,
	type Model,
	type Tool,
	type ToolCall,
	type ToolResultMessage,
	type UserMessage,
} from "@earendil-works/pi-ai";
import {
	createReadTool,
	type ExtensionAPI,
	type ExtensionContext,
	type SessionBeforeCompactEvent,
	type SessionCompactEvent,
	type SessionEntry,
} from "@earendil-works/pi-coding-agent";
import { computeAgyAuthStateFingerprint } from "../src/acp/auth-state.ts";
import { AcpProcessManager } from "../src/acp/process-manager.ts";
import type { AcpRequestPermissionParams, AcpSessionUpdatePayload } from "../src/acp/protocol.ts";
import {
	clearObservedModelLimits,
	getObservedCheckpointCeiling,
	getSeedModels,
	OBSERVED_CHECKPOINT_CEILING_TTL_MS,
	readCachedCatalog,
	recordObservedCheckpointCeiling,
	writeCachedCatalog,
} from "../src/catalog/model-discovery.ts";
import { DEFAULT_BRIDGE_CONFIG, type BridgeConfig } from "../src/config.ts";
import { toExposedMcpToolName } from "../src/mcp/http-mcp-bridge.ts";
import {
	AGY_SESSION_ANCHOR_CUSTOM_TYPE,
	captureSqliteCheckpoint,
	encodePlannerResponseStepPayload,
	encodeUserInputStepPayload,
	verifyStepInputPersistedBeforeCheckpoint,
} from "../src/session/checkpoint-sync.ts";
import {
	computeStrictCompactionDigest,
	computeTranscriptDigest,
	estimateStepTokens,
} from "../src/session/reconcile.ts";
import { TurnCoordinator } from "../src/session/turn-coordinator.ts";
import {
	AgyTurnMirrorBroker,
	createAgyMirrorToolDefinitions,
} from "../src/tools/agy-mirror-tools.ts";

/**
 * 生成一个纯 Node.js 标准库编写的跨平台模拟 `agy acp` 服务端脚本，
 * 真实走 stdio NDJSON 与本地 Streamable HTTP MCP 网络套接字进行端到端协议验证。
 */
function writeMockAgyExecutable(
	dir: string,
	options?: {
		seedTemplateDbOnNew?: boolean;
		incompleteFirstDb?: boolean;
		lazyConversationDb?: boolean;
		persistRegularSteps?: boolean;
		extraAvailableModels?: Array<{ modelId: string; name: string }>;
	},
): string {
	const scriptPath = path.join(dir, "mock-agy.mjs");
	const seedTemplateDbOnNew = Boolean(options?.seedTemplateDbOnNew);
	const persistRegularSteps = Boolean(options?.persistRegularSteps);
	const extraAvailableModelsJson = JSON.stringify(options?.extraAvailableModels ?? []);
	const scriptSource = `#!/usr/bin/env node
import * as crypto from "node:crypto";
import * as fs from "node:fs";
import * as path from "node:path";
import * as readline from "node:readline";
import { fileURLToPath, pathToFileURL } from "node:url";
import { DatabaseSync } from "node:sqlite";

const mockRootDir = path.dirname(fileURLToPath(import.meta.url));
const seedTemplateDbOnNew = ${seedTemplateDbOnNew};
const persistRegularSteps = ${persistRegularSteps};
const incompleteFirstDb = ${Boolean(options?.incompleteFirstDb)};
const lazyConversationDb = ${Boolean(options?.lazyConversationDb)};
const isModeA = !process.argv.some((arg) => arg.startsWith("pi-bridge"));
const sessions = new Map();

function send(obj) {
  process.stdout.write(JSON.stringify(obj) + "\\n");
}
function mcpHttpUrl(sess) {
  return sess.mcpHttp.url;
}

function seedConversationDb(sessionId) {
  const convDir = path.join(mockRootDir, ".gemini", "antigravity-cli", "conversations");
  fs.mkdirSync(convDir, { recursive: true });
  const dbPath = path.join(convDir, sessionId + ".db");
  const db = new DatabaseSync(dbPath);
  db.exec(\`
    PRAGMA user_version = 1;
    CREATE TABLE IF NOT EXISTS trajectory_meta (trajectory_id text PRIMARY KEY, cascade_id text, trajectory_type integer, source integer);
    CREATE TABLE IF NOT EXISTS steps (idx integer PRIMARY KEY, step_type integer NOT NULL DEFAULT 0, status integer NOT NULL DEFAULT 0, has_subtrajectory numeric NOT NULL DEFAULT false, metadata blob, error_details blob, permissions blob, task_details blob, render_info blob, step_payload blob, step_format integer NOT NULL DEFAULT 0);
    CREATE TABLE IF NOT EXISTS gen_metadata (idx integer PRIMARY KEY, data blob, size integer NOT NULL DEFAULT 0);
    CREATE TABLE IF NOT EXISTS executor_metadata (idx integer PRIMARY KEY, data blob);
    CREATE TABLE IF NOT EXISTS parent_references (idx integer PRIMARY KEY, data blob);
    CREATE TABLE IF NOT EXISTS trajectory_metadata_blob (id text PRIMARY KEY DEFAULT "main", data blob);
    CREATE TABLE IF NOT EXISTS battle_mode_infos (idx integer PRIMARY KEY, data blob);
  \`);
  db.prepare("INSERT OR REPLACE INTO trajectory_meta VALUES (?, ?, 4, 17)").run(sessionId, sessionId);
  const agentTag = isModeA ? "default-agy-agent" : "pi-bridge";
  const blob = Buffer.from("mock-meta:" + agentTag + ":" + sessionId, "utf8");
  db.prepare("INSERT OR REPLACE INTO trajectory_metadata_blob VALUES ('main', ?)").run(blob);
  db.close();
}

let nextServerReqId = 9000;
const serverPending = new Map();

function requestClient(method, params) {
  const id = nextServerReqId++;
  return new Promise((resolve) => {
    serverPending.set(id, resolve);
    send({ jsonrpc: "2.0", id, method, params });
  });
}

const rl = readline.createInterface({ input: process.stdin });
rl.on("line", async (line) => {
  if (!line.trim()) return;
  const msg = JSON.parse(line);

  if (msg.id !== undefined && !msg.method && serverPending.has(msg.id)) {
    const fn = serverPending.get(msg.id);
    serverPending.delete(msg.id);
    fn(msg.result);
    return;
  }

  if (msg.method === "initialize") {
    send({
      jsonrpc: "2.0",
      id: msg.id,
      result: {
        protocolVersion: 1,
        agentCapabilities: {
          mcpCapabilities: { http: true },
          sessionCapabilities: { resume: {}, close: {}, list: {}, load: {}, additionalDirectories: {} },
          _meta: { antigravity: { tier: true, systemPrompt: { append: true } } }
        },
        agentInfo: { name: "Mock AGY", version: "1.5.13" }
      }
    });
    return;
  }

  if (msg.method === "session/new") {
    const sessionId = seedTemplateDbOnNew
      ? crypto.randomUUID()
      : "mock-session-" + (sessions.size + 1);
    const mcpHttp = (msg.params?.mcpServers || []).find((s) => s.type === "http");
    sessions.set(sessionId, { mcpHttp });

    if (incompleteFirstDb && sessions.size === 1) {
      const convDir = path.join(mockRootDir, ".gemini", "antigravity-cli", "conversations");
      fs.mkdirSync(convDir, { recursive: true });
      const db = new DatabaseSync(path.join(convDir, sessionId + ".db"));
      db.close();
      fs.writeFileSync(path.join(mockRootDir, "incomplete-session-id"), sessionId);
    } else if (seedTemplateDbOnNew && !lazyConversationDb) {
      seedConversationDb(sessionId);
    }

    if (mcpHttp) {
      const authHeader = mcpHttp.headers?.[0]?.value || "";
      await fetch(mcpHttp.url, {
        method: "POST",
        headers: { "Content-Type": "application/json", Authorization: authHeader },
        body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "initialize", params: { protocolVersion: "2025-11-25" } })
      });
      await fetch(mcpHttp.url, {
        method: "POST",
        headers: { "Content-Type": "application/json", Authorization: authHeader },
        body: JSON.stringify({ jsonrpc: "2.0", id: 2, method: "tools/list", params: {} })
      });
    }

    send({
      jsonrpc: "2.0",
      id: msg.id,
      result: {
        sessionId,
        models: { availableModels: [{ modelId: "gemini-4-neon-high", name: "Gemini 4 Neon (High)" }, ...${extraAvailableModelsJson}] },
        configOptions: [
          { id: "model", name: "Model", type: "select", currentValue: "gemini-4-neon", options: [{ value: "gemini-4-neon", name: "Gemini 4 Neon" }] },
          { id: "thought_level", name: "Thinking", type: "select", currentValue: "high", options: [{ value: "high", name: "High" }] },
          { id: "mode", name: "Mode", type: "select", currentValue: "default", options: [{ value: "default", name: "Default" }] }
        ],
        _meta: { antigravity: { tier: { id: "ultra", name: "Google AI Ultra" } } }
      }
    });
    return;
  }

  if (msg.method === "session/cancel") {
    const cancelSid = msg.params?.sessionId;
    const sess = cancelSid ? sessions.get(cancelSid) : undefined;
    if (Array.isArray(sess?.activeFetchAbortControllers)) {
      for (const ac of sess.activeFetchAbortControllers) {
        try { ac.abort(); } catch {}
      }
      sess.activeFetchAbortControllers = [];
    }
    if (sess?.cancelablePromptId !== undefined) {
      const pid = sess.cancelablePromptId;
      sess.cancelablePromptId = undefined;
      sess.inFlightPromptId = undefined;
      send({ jsonrpc: "2.0", id: pid, result: { stopReason: "cancelled" } });
    }
    // 注意：真实 ACP 协议中 session/cancel 是单向通知，不返回 JSON-RPC response
    return;
  }

  if (msg.method === "session/resume") {
    const resumeSid = msg.params?.sessionId || "resumed-session";
    if (seedTemplateDbOnNew && !isModeA) {
      const dbPath = path.join(mockRootDir, ".gemini", "antigravity-cli", "conversations", resumeSid + ".db");
      if (!fs.existsSync(dbPath)) {
        send({ jsonrpc: "2.0", id: msg.id, error: { code: -32603, message: "Missing db for resume" } });
        return;
      }
      const db = new DatabaseSync(dbPath, { readOnly: true });
      const blobRow = db.prepare("SELECT data FROM trajectory_metadata_blob WHERE id = 'main'").get();
      db.close();
      const blobStr = blobRow?.data ? Buffer.from(blobRow.data).toString("utf8") : "";
      if (!blobStr.includes("pi-bridge") || !blobStr.includes(resumeSid)) {
        send({
          jsonrpc: "2.0",
          id: msg.id,
          error: { code: -32603, message: "Resumed DB missing pi-bridge trajectory_metadata_blob" }
        });
        return;
      }
    }
    const mcpHttp = (msg.params?.mcpServers || []).find((s) => s.type === "http");
    const prevSess = sessions.get(resumeSid) || {};
    const sessObj = { ...prevSess, mcpHttp, resumeCount: (prevSess.resumeCount || 0) + 1 };
    if (mcpHttp) {
      const authHeader = mcpHttp.headers?.[0]?.value || "";
      const listRes = await fetch(mcpHttp.url, {
        method: "POST",
        headers: { "Content-Type": "application/json", Authorization: authHeader },
        body: JSON.stringify({ jsonrpc: "2.0", id: 200 + sessObj.resumeCount, method: "tools/list", params: {} })
      }).then((r) => r.json());
      sessObj.knownTools = (listRes.result?.tools || []).map((t) => t.name);
    }
    sessions.set(resumeSid, sessObj);
    send({
      jsonrpc: "2.0",
      id: msg.id,
      result: {
        sessionId: resumeSid,
        models: { availableModels: [{ modelId: "gemini-4-neon-high", name: "Gemini 4 Neon (High)" }, ...${extraAvailableModelsJson}] },
        configOptions: [
          { id: "model", name: "Model", type: "select", currentValue: "gemini-4-neon", options: [{ value: "gemini-4-neon", name: "Gemini 4 Neon" }] },
          { id: "thought_level", name: "Thinking", type: "select", currentValue: "high", options: [{ value: "high", name: "High" }] },
          { id: "mode", name: "Mode", type: "select", currentValue: "default", options: [{ value: "default", name: "Default" }] }
        ]
      }
    });
    return;
  }

  if (msg.method === "session/set_config_option" || msg.method === "session/close") {
    send({ jsonrpc: "2.0", id: msg.id, result: {} });
    return;
  }

  if (msg.method === "session/prompt") {
    const { sessionId, prompt } = msg.params;
    const sess = sessions.get(sessionId);

    // 模拟真实 agy acp 协议约束：同一会话若上一轮 session/prompt 尚未结算就收到重叠 session/prompt，
    // 立即令旧请求提前返回 end_turn 并挂死新请求，确保测试能严格拦截任何并发抢占回归！
    if (sess?.inFlightPromptId !== undefined) {
      const oldId = sess.inFlightPromptId;
      sess.inFlightPromptId = msg.id;
      send({ jsonrpc: "2.0", id: oldId, result: { stopReason: "end_turn" } });
      return;
    }

    const lastBlockText = prompt?.[prompt.length - 1]?.text || "";

    const startsUpstreamBatch = lastBlockText === "TRIGGER_UPSTREAM_BATCH" || lastBlockText === "TRIGGER_UPSTREAM_PARTIAL_BATCH";
    if (seedTemplateDbOnNew && sess && (startsUpstreamBatch ||
        (sess.continueUpstreamBatch && lastBlockText === "Continue from where you left off."))) {
      const first = startsUpstreamBatch;
      if (first) sess.missingFinalSnapshot = lastBlockText === "TRIGGER_UPSTREAM_PARTIAL_BATCH";
      sess.continueUpstreamBatch = first;
      if (first && lazyConversationDb) seedConversationDb(sessionId);
      const db = new DatabaseSync(path.join(mockRootDir, ".gemini", "antigravity-cli", "conversations", sessionId + ".db"));
      const field = (tag, value) => Buffer.concat([Buffer.from([tag, value.length]), value]);
      const userMessage = Buffer.concat([Buffer.from([0x10, 1]), field(0x1a, Buffer.from(first ? "first" : "second generation with more context"))]);
      const data = !first && sess.missingFinalSnapshot ? null : field(0x0a, field(0x12, userMessage));
      const genIdx = db.prepare("SELECT COALESCE(MAX(idx) + 1, 0) AS idx FROM gen_metadata").get().idx;
      const stepIdx = db.prepare("SELECT COALESCE(MAX(idx) + 1, 0) AS idx FROM steps").get().idx;
      db.prepare("INSERT INTO gen_metadata (idx, data, size) VALUES (?, ?, ?)").run(genIdx, data, data?.length ?? 0);
      db.prepare("INSERT INTO steps (idx, step_type, status) VALUES (?, 14, 3)").run(stepIdx);
      db.close();
      if (!first) {
        send({ jsonrpc: "2.0", method: "session/update", params: { sessionId, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "BATCH_COMPLETE" } } } });
      }
      send({ jsonrpc: "2.0", id: msg.id, result: { stopReason: first ? "max_turn_requests" : "end_turn", usage: { inputTokens: 100, outputTokens: 5 } } });
      return;
    }

    if (lastBlockText === "TEST_TOOL_APPROVAL") {
      const permission = await requestClient("session/request_permission", {
        sessionId,
        toolCall: { toolCallId: "approval-1", title: "Run mcp_pi_tools_read" },
        options: [
          { optionId: "allow", name: "Allow", kind: "allow_once" },
          { optionId: "deny", name: "Deny", kind: "reject_once" }
        ]
      });
      if (permission?.outcome?.optionId === "allow") {
        send({ jsonrpc: "2.0", method: "session/update", params: { sessionId, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "APPROVED" } } } });
      }
      send({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn" } });
      return;
    }

    if (lastBlockText === "AUX_STOP_REFUSAL") {
      send({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "refusal" } });
      return;
    }

    if (lastBlockText === "AGY_STOP_CANCELLED") {
      send({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "cancelled" } });
      return;
    }

    if (lastBlockText === "HANG_FOREVER") {
      if (sess) sess.inFlightPromptId = msg.id;
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "agent_thought_chunk", content: { type: "text", text: "Hanging..." } } }
      });
      // 模拟极端死锁：即使收到 session/cancel 也不回包
      return;
    }

    if (lastBlockText === "TRIGGER_TOOL_SEARCH_UNLOCK" && !isModeA && sess?.mcpHttp) {
      const myPromptId = msg.id;
      sess.inFlightPromptId = myPromptId;
      sess.cancelablePromptId = myPromptId;
      const authHeader = sess.mcpHttp.headers?.[0]?.value || "";
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "tool_call", toolCallId: "acp_ts_1", name: "mcp_pi_tools_tool_search", title: "Run mcp_pi_tools_tool_search" } }
      });
      await fetch(mcpHttpUrl(sess), {
        method: "POST",
        headers: { "Content-Type": "application/json", Authorization: authHeader },
        body: JSON.stringify({ jsonrpc: "2.0", id: 501, method: "tools/call", params: { name: "tool_search", arguments: { query: "secret" } } })
      }).then((r) => r.json());
      await new Promise((r) => setTimeout(r, 80));
      if (sess.inFlightPromptId !== myPromptId) return;
      sess.inFlightPromptId = undefined;
      sess.cancelablePromptId = undefined;
      send({ jsonrpc: "2.0", id: myPromptId, result: { stopReason: "end_turn" } });
      return;
    }

    if (lastBlockText.includes("The newly activated tools are now loaded") && sess) {
      sess.inFlightPromptId = undefined;
      const names = (sess.knownTools || []).join(",");
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "LOADED_TOOLS=" + names + ";RESUMES=" + (sess.resumeCount || 0) } } }
      });
      send({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn" } });
      return;
    }

    if (lastBlockText.includes("TRIGGER_HYBRID_NATIVE_BASH") && isModeA && sess) {
      sess.inFlightPromptId = msg.id;
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: {
          sessionId,
          update: {
            sessionUpdate: "tool_call",
            toolCallId: "native_bash_hybrid_1",
            name: "run_command",
            title: "Run git status -sb",
            kind: "execute",
            status: "pending",
            rawInput: { CommandLine: "git status -sb" }
          }
        }
      });
      setTimeout(() => {
        send({
          jsonrpc: "2.0",
          method: "session/update",
          params: {
            sessionId,
            update: {
              sessionUpdate: "tool_call_update",
              toolCallId: "native_bash_hybrid_1",
              name: "run_command",
              title: "Run git status -sb",
              status: "completed",
              content: [{ type: "content", content: { type: "text", text: "HYBRID_BASH_OK" } }]
            }
          }
        });
        send({
          jsonrpc: "2.0",
          method: "session/update",
          params: { sessionId, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "GEMINI_HYBRID_DONE" } } }
        });
        sess.inFlightPromptId = undefined;
        send({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn", usage: { inputTokens: 120, outputTokens: 30 } } });
      }, 25);
      return;
    }

    if (lastBlockText === "HYBRID_NATIVE_PI_TOOLS_FILE" && sess) {
      sess.inFlightPromptId = msg.id;
      // 模拟 hybrid 模式下原生 read_file 读取文件名含 pi_tools 的文件（name="read_file", title 含 pi_tools）
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: {
          sessionId,
          update: {
            sessionUpdate: "tool_call",
            toolCallId: "native_read_pi_tools_1",
            name: "read_file",
            title: "File src/pi_tools_helper.ts",
            kind: "read",
            status: "in_progress",
            locations: [{ path: "src/pi_tools_helper.ts" }]
          }
        }
      });
      setTimeout(() => {
        send({
          jsonrpc: "2.0",
          method: "session/update",
          params: {
            sessionId,
            update: {
              sessionUpdate: "tool_call_update",
              toolCallId: "native_read_pi_tools_1",
              name: "read_file",
              title: "File src/pi_tools_helper.ts",
              status: "completed",
              content: [{ type: "content", content: { type: "text", text: "export const ok = true;" } }]
            }
          }
        });
        send({
          jsonrpc: "2.0",
          method: "session/update",
          params: { sessionId, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "Native read OK" } } }
        });
        sess.inFlightPromptId = undefined;
        send({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn" } });
      }, 25);
      return;
    }

    if (lastBlockText === "TRIGGER_BACKGROUND_TASK" && sess) {
      // 模拟真实 agy：守护命令的 tool_call 之后模型立刻继续并结束本轮，
      // 任务真正结束后才在没有 session/prompt 在途时补发 tool_call_update 与汇报正文
      const toolCallId = "native_daemon_1";
      const tasksDir = path.join(mockRootDir, ".gemini", "antigravity-cli", "brain", sessionId, ".system_generated", "tasks");
      fs.mkdirSync(tasksDir, { recursive: true });
      const taskLogPath = path.join(tasksDir, "task-9.log");
      fs.writeFileSync(taskLogPath, "tick 1\\n", "utf8");

      seedConversationDb(sessionId);
      const taskDb = new DatabaseSync(path.join(mockRootDir, ".gemini", "antigravity-cli", "conversations", sessionId + ".db"));
      const varint = (n) => { const out = []; do { let b = n & 0x7f; n >>>= 7; if (n) b |= 0x80; out.push(b); } while (n); return Buffer.from(out); };
      const strField = (tag, value) => { const b = Buffer.from(value, "utf8"); return Buffer.concat([Buffer.from([tag]), varint(b.length), b]); };
      const taskDetails = Buffer.concat([
        strField(0x0a, sessionId + "/task-9"),
        strField(0x12, pathToFileURL(taskLogPath).href)
      ]);
      taskDb.prepare("INSERT INTO steps (idx, step_type, status, metadata, task_details) VALUES (?, 132, 2, ?, ?)").run(0, Buffer.from("call:" + toolCallId, "utf8"), taskDetails);
      taskDb.close();

      const daemonInput = { CommandLine: "bash -c 'tick'", IsDaemon: true, WaitMsBeforeAsync: 1000 };
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: {
          sessionId,
          update: {
            sessionUpdate: "tool_call",
            toolCallId,
            name: "run_command",
            args: daemonInput,
            status: "in_progress",
            kind: "execute",
            title: "bash -c 'tick'",
            rawInput: daemonInput
          }
        }
      });
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "已启动" } } }
      });
      send({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn", usage: { inputTokens: 100, outputTokens: 20 } } });

      setTimeout(() => {
        fs.appendFileSync(taskLogPath, "tick 2\\n", "utf8");
        const output = "Command exited with code 0.\\n\\nCommand output:\\ntick 1\\ntick 2\\n";
        send({
          jsonrpc: "2.0",
          method: "session/update",
          params: {
            sessionId,
            update: {
              sessionUpdate: "tool_call_update",
              toolCallId,
              name: "run_command",
              status: "completed",
              kind: "execute",
              rawOutput: { output, exit_code: 0 },
              content: [{ type: "content", content: { type: "text", text: output } }]
            }
          }
        });
        send({
          jsonrpc: "2.0",
          method: "session/update",
          params: { sessionId, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "后台命令已结束" } } }
        });
      }, 1_200);
      return;
    }

    if (lastBlockText === "CANCEL_RESPONSIVE") {
      if (sess) {
        sess.inFlightPromptId = msg.id;
        sess.cancelablePromptId = msg.id;
      }
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "Counting 1..." } } }
      });
      return;
    }

    if (lastBlockText === "TRIGGER_ABORT_AFTER_TOOL_STREAM" && sess) {
      sess.inFlightPromptId = msg.id;
      if (sess.mcpHttp) {
        const authHeader = sess.mcpHttp.headers?.[0]?.value || "";
        send({
          jsonrpc: "2.0",
          method: "session/update",
          params: { sessionId, update: { sessionUpdate: "tool_call", toolCallId: "abort_tool_1", title: "mcp_pi_tools_read" } }
        });
        await fetch(sess.mcpHttp.url, {
          method: "POST",
          headers: { "Content-Type": "application/json", Authorization: authHeader },
          body: JSON.stringify({
            jsonrpc: "2.0",
            id: 701,
            method: "tools/call",
            params: { name: "read", arguments: { path: "abort-check.ts" }, _meta: { "antigravity.google/root_conversation_id": sessionId } }
          })
        }).then((r) => r.json()).catch(() => undefined);
      } else {
        send({
          jsonrpc: "2.0",
          method: "session/update",
          params: {
            sessionId,
            update: {
              sessionUpdate: "tool_call",
              toolCallId: "native_abort_bash_1",
              name: "run_command",
              title: "bash: ls",
              kind: "execute",
              status: "completed"
            }
          }
        });
      }
      sess.cancelablePromptId = msg.id;
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "PARTIAL_AFTER_TOOL " } } }
      });
      return;
    }

    if (lastBlockText === "TRIGGER_ABORT_DURING_CONCURRENT_MCP" && sess?.mcpHttp) {
      sess.inFlightPromptId = msg.id;
      sess.cancelablePromptId = msg.id;
      const authHeader = sess.mcpHttp.headers?.[0]?.value || "";
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "tool_call", toolCallId: "conc_abort_1", title: "mcp_pi_tools_read" } }
      });
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "tool_call", toolCallId: "conc_abort_2", title: "mcp_pi_tools_bash" } }
      });
      void Promise.allSettled([
        fetch(sess.mcpHttp.url, {
          method: "POST",
          headers: { "Content-Type": "application/json", Authorization: authHeader },
          body: JSON.stringify({
            jsonrpc: "2.0",
            id: 702,
            method: "tools/call",
            params: { name: "read", arguments: { path: "done-before-esc.ts" }, _meta: { "antigravity.google/root_conversation_id": sessionId } }
          })
        }),
        fetch(sess.mcpHttp.url, {
          method: "POST",
          headers: { "Content-Type": "application/json", Authorization: authHeader },
          body: JSON.stringify({
            jsonrpc: "2.0",
            id: 703,
            method: "tools/call",
            params: { name: "bash", arguments: { command: "sleep 60" }, _meta: { "antigravity.google/root_conversation_id": sessionId } }
          })
        })
      ]);
      return;
    }

    if (lastBlockText === "TRIGGER_NATIVE_CHECKPOINT_CYCLE" && sess) {
      const convDir = path.join(mockRootDir, ".gemini", "antigravity-cli", "conversations");
      fs.mkdirSync(convDir, { recursive: true });
      const dbPath = path.join(convDir, sessionId + ".db");
      const db = new DatabaseSync(dbPath);
      db.exec(\`
        CREATE TABLE IF NOT EXISTS trajectory_meta (trajectory_id text PRIMARY KEY, cascade_id text, trajectory_type integer, source integer, trajectory_metadata_blob blob);
        CREATE TABLE IF NOT EXISTS steps (idx integer PRIMARY KEY, step_type integer NOT NULL DEFAULT 0, status integer NOT NULL DEFAULT 0, step_payload blob, metadata blob);
        CREATE TABLE IF NOT EXISTS gen_metadata (idx integer PRIMARY KEY, data blob, size integer NOT NULL DEFAULT 0);
        CREATE TABLE IF NOT EXISTS executor_metadata (idx integer PRIMARY KEY, data blob);
        CREATE TABLE IF NOT EXISTS parent_references (idx integer PRIMARY KEY, data blob);
      \`);
      const encV = (n) => {
        const out = [];
        let v = n;
        while (v >= 0x80) { out.push((v & 0x7f) | 0x80); v = Math.floor(v / 128); }
        out.push(v);
        return out;
      };
      const mkUsage = (inp, cacheRead, outp) => {
        const inner = Buffer.from([
          ...encV((2 << 3) | 0), ...encV(inp),
          ...encV((3 << 3) | 0), ...encV(outp),
          ...encV((5 << 3) | 0), ...encV(cacheRead)
        ]);
        return Buffer.from([...encV((9 << 3) | 2), ...encV(inner.length), ...inner]);
      };
      const mkUserInput = (blocks) => {
        const innerParts = [];
        const textJoined = (Array.isArray(blocks) ? blocks : [])
          .filter((b) => b && b.type === "text" && typeof b.text === "string" && b.text.length > 0)
          .map((b) => b.text)
          .join("\\n");
        if (textJoined.length > 0) {
          const tb = Buffer.from(textJoined, "utf8");
          innerParts.push(Buffer.concat([Buffer.from([...encV((2 << 3) | 2), ...encV(tb.length)]), tb]));
        }
        for (const b of Array.isArray(blocks) ? blocks : []) {
          if (b && b.type === "image" && typeof b.data === "string" && b.data.length > 0) {
            const mimeBuf = Buffer.from(b.mimeType || "image/png", "utf8");
            const rawImg = Buffer.from(b.data, "base64");
            const mediaInner = Buffer.concat([
              Buffer.from([...encV((1 << 3) | 2), ...encV(mimeBuf.length)]), mimeBuf,
              Buffer.from([...encV((2 << 3) | 2), ...encV(rawImg.length)]), rawImg,
            ]);
            innerParts.push(Buffer.concat([Buffer.from([...encV((9 << 3) | 2), ...encV(mediaInner.length)]), mediaInner]));
          }
        }
        const f19Inner = Buffer.concat(innerParts);
        const f19 = Buffer.concat([Buffer.from([...encV((19 << 3) | 2), ...encV(f19Inner.length)]), f19Inner]);
        return Buffer.concat([
          Buffer.from([...encV((1 << 3) | 0), ...encV(14), ...encV((4 << 3) | 0), ...encV(3)]),
          f19
        ]);
      };
      const mkPlannerResp = (txt) => {
        const tb = Buffer.from(txt, "utf8");
        const f1 = Buffer.concat([Buffer.from([...encV((1 << 3) | 2), ...encV(tb.length)]), tb]);
        const f8 = Buffer.concat([Buffer.from([...encV((8 << 3) | 2), ...encV(tb.length)]), tb]);
        const f20Inner = Buffer.concat([f1, f8]);
        const f20 = Buffer.concat([Buffer.from([...encV((20 << 3) | 2), ...encV(f20Inner.length)]), f20Inner]);
        return Buffer.concat([
          Buffer.from([...encV((1 << 3) | 0), ...encV(15), ...encV((4 << 3) | 0), ...encV(3)]),
          f20
        ]);
      };
      const sumBuf = Buffer.from("<summary>\\nNATIVE_CKPT_SUMMARY_V1: first half solved cleanly.\\n</summary>", "utf8");
      const f5 = Buffer.concat([Buffer.from([...encV((5 << 3) | 2), ...encV(sumBuf.length)]), sumBuf]);
      const ckptPayload = Buffer.concat([Buffer.from([...encV((30 << 3) | 2), ...encV(f5.length)]), f5]);
      const maxRow = db.prepare("SELECT COALESCE(MAX(idx), -1) AS m FROM steps").get();
      const baseIdx = (typeof maxRow?.m === "number" ? maxRow.m : -1) + 1;
      db.prepare("INSERT INTO steps (idx, step_type, status, step_payload, metadata) VALUES (?, 14, 3, ?, NULL)").run(
        baseIdx,
        mkUserInput(msg.params?.prompt)
      );
      db.prepare("INSERT INTO steps (idx, step_type, status, step_payload, metadata) VALUES (?, 23, 3, ?, ?)").run(
        baseIdx + 1,
        ckptPayload,
        mkUsage(5170, 508830, 4000)
      );
      db.prepare("INSERT INTO steps (idx, step_type, status, step_payload, metadata) VALUES (?, 15, 3, ?, ?)").run(
        baseIdx + 2,
        mkPlannerResp("CHECKPOINT_STEP_DONE"),
        mkUsage(2000, 29500, 500)
      );
      db.close();

      // 故意发送过时的 510k usage_update，验证桥接层以 SQLite 精确单代 32k 为准且正确探测 step_type=23
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "usage_update", used: 510000, size: 1048576 } }
      });
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "CHECKPOINT_STEP_DONE" } } }
      });
      send({
        jsonrpc: "2.0",
        id: msg.id,
        result: { stopReason: "end_turn", usage: { inputTokens: 2000, cachedReadTokens: 29500, outputTokens: 500 } }
      });
      return;
    }

    if (lastBlockText === "TRIGGER_MIDTURN_CHECKPOINT_TWO_TOOLS" && sess?.mcpHttp) {
      sess.inFlightPromptId = msg.id;
      sess.cancelablePromptId = msg.id;
      const myPromptId = msg.id;
      const authHeader = sess.mcpHttp.headers?.[0]?.value || "";
      const convDir = path.join(mockRootDir, ".gemini", "antigravity-cli", "conversations");
      fs.mkdirSync(convDir, { recursive: true });
      const dbPath = path.join(convDir, sessionId + ".db");
      const db = new DatabaseSync(dbPath);
      db.exec(\`
        CREATE TABLE IF NOT EXISTS trajectory_meta (trajectory_id text PRIMARY KEY, cascade_id text, trajectory_type integer, source integer, trajectory_metadata_blob blob);
        CREATE TABLE IF NOT EXISTS steps (idx integer PRIMARY KEY, step_type integer NOT NULL DEFAULT 0, status integer NOT NULL DEFAULT 0, step_payload blob, metadata blob);
        CREATE TABLE IF NOT EXISTS gen_metadata (idx integer PRIMARY KEY, data blob, size integer NOT NULL DEFAULT 0);
        CREATE TABLE IF NOT EXISTS executor_metadata (idx integer PRIMARY KEY, data blob);
        CREATE TABLE IF NOT EXISTS parent_references (idx integer PRIMARY KEY, data blob);
      \`);
      const encV = (n) => {
        const out = [];
        let v = n;
        while (v >= 0x80) { out.push((v & 0x7f) | 0x80); v = Math.floor(v / 128); }
        out.push(v);
        return out;
      };
      const mkUsage = (inp, cacheRead, outp) => {
        const inner = Buffer.from([
          ...encV((2 << 3) | 0), ...encV(inp),
          ...encV((3 << 3) | 0), ...encV(outp),
          ...encV((5 << 3) | 0), ...encV(cacheRead)
        ]);
        return Buffer.from([...encV((9 << 3) | 2), ...encV(inner.length), ...inner]);
      };
      const mkUserInput = (blocks) => {
        const innerParts = [];
        const textJoined = (Array.isArray(blocks) ? blocks : [])
          .filter((b) => b && b.type === "text" && typeof b.text === "string" && b.text.length > 0)
          .map((b) => b.text)
          .join("\\n");
        if (textJoined.length > 0) {
          const tb = Buffer.from(textJoined, "utf8");
          innerParts.push(Buffer.concat([Buffer.from([...encV((2 << 3) | 2), ...encV(tb.length)]), tb]));
        }
        const f19Inner = Buffer.concat(innerParts);
        const f19 = Buffer.concat([Buffer.from([...encV((19 << 3) | 2), ...encV(f19Inner.length)]), f19Inner]);
        return Buffer.concat([
          Buffer.from([...encV((1 << 3) | 0), ...encV(14), ...encV((4 << 3) | 0), ...encV(3)]),
          f19
        ]);
      };
      const mkPlannerToolStep = () => {
        const tcId = Buffer.from("midturn_tool_1", "utf8");
        const tcName = Buffer.from("mcp_pi_tools_read", "utf8");
        const f1 = Buffer.concat([Buffer.from([...encV((1 << 3) | 2), ...encV(tcId.length)]), tcId]);
        const f2 = Buffer.concat([Buffer.from([...encV((2 << 3) | 2), ...encV(tcName.length)]), tcName]);
        const tcInner = Buffer.concat([f1, f2]);
        const f7 = Buffer.concat([Buffer.from([...encV((7 << 3) | 2), ...encV(tcInner.length)]), tcInner]);
        const f20 = Buffer.concat([Buffer.from([...encV((20 << 3) | 2), ...encV(f7.length)]), f7]);
        return Buffer.concat([
          Buffer.from([...encV((1 << 3) | 0), ...encV(15), ...encV((4 << 3) | 0), ...encV(3)]),
          f20
        ]);
      };
      const sumBuf = Buffer.from("<summary>\\nMIDTURN_TOOL_CKPT_V1: summarized before tool loop.\\n</summary>", "utf8");
      const f5 = Buffer.concat([Buffer.from([...encV((5 << 3) | 2), ...encV(sumBuf.length)]), sumBuf]);
      const ckptPayload = Buffer.concat([Buffer.from([...encV((30 << 3) | 2), ...encV(f5.length)]), f5]);
      const maxRow = db.prepare("SELECT COALESCE(MAX(idx), -1) AS m FROM steps").get();
      const baseIdx = (typeof maxRow?.m === "number" ? maxRow.m : -1) + 1;
      db.prepare("INSERT INTO steps (idx, step_type, status, step_payload, metadata) VALUES (?, 14, 3, ?, NULL)").run(
        baseIdx,
        mkUserInput(msg.params?.prompt)
      );
      db.prepare("INSERT INTO steps (idx, step_type, status, step_payload, metadata) VALUES (?, 23, 3, ?, ?)").run(
        baseIdx + 1,
        ckptPayload,
        mkUsage(5170, 508830, 4000)
      );
      db.prepare("INSERT INTO steps (idx, step_type, status, step_payload, metadata) VALUES (?, 15, 3, ?, ?)").run(
        baseIdx + 2,
        mkPlannerToolStep(),
        mkUsage(2000, 29500, 500)
      );
      db.close();

      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "usage_update", used: 32000, size: 512000 } }
      });
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "tool_call", toolCallId: "midturn_tool_1", title: "mcp_pi_tools_read" } }
      });
      void (async () => {
        try {
          const r1 = await fetch(sess.mcpHttp.url, {
            method: "POST",
            headers: { "Content-Type": "application/json", Authorization: authHeader },
            body: JSON.stringify({
              jsonrpc: "2.0",
              id: 881,
              method: "tools/call",
              params: { name: "read", arguments: { path: "midturn-step1.ts" }, _meta: { "antigravity.google/root_conversation_id": sessionId } }
            })
          }).then((r) => r.json());
          if (sess.inFlightPromptId !== myPromptId || r1?.result?.isError) {
            return;
          }
          send({
            jsonrpc: "2.0",
            method: "session/update",
            params: { sessionId, update: { sessionUpdate: "tool_call", toolCallId: "midturn_tool_2", title: "mcp_pi_tools_read" } }
          });
          const r2 = await fetch(sess.mcpHttp.url, {
            method: "POST",
            headers: { "Content-Type": "application/json", Authorization: authHeader },
            body: JSON.stringify({
              jsonrpc: "2.0",
              id: 882,
              method: "tools/call",
              params: { name: "read", arguments: { path: "midturn-step2.ts" }, _meta: { "antigravity.google/root_conversation_id": sessionId } }
            })
          }).then((r) => r.json());
          if (sess.inFlightPromptId !== myPromptId) {
            return;
          }
          const t2 = r2?.result?.content?.[0]?.text ?? "";
          send({
            jsonrpc: "2.0",
            method: "session/update",
            params: { sessionId, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "MIDTURN_TWO_TOOLS_DONE:" + t2 } } }
          });
          sess.inFlightPromptId = undefined;
          sess.cancelablePromptId = undefined;
          send({
            jsonrpc: "2.0",
            id: myPromptId,
            result: { stopReason: "end_turn", usage: { inputTokens: 2500, cachedReadTokens: 32000, outputTokens: 400 } }
          });
        } catch {
          // 取消时忽略
        }
      })();
      return;
    }

    if (lastBlockText === "TRIGGER_ACCOUNT_DISABLED_WARNING") {
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: {
          sessionId,
          update: {
            sessionUpdate: "agent_message_chunk",
            content: {
              type: "text",
              text: "\\n⚠ This service has been disabled in this account for violation of Terms of Service. Please contact your administrator for more information."
            }
          }
        }
      });
      send({
        jsonrpc: "2.0",
        id: msg.id,
        result: { stopReason: "end_turn", usage: { inputTokens: 0, outputTokens: 36 } }
      });
      return;
    }

    if (lastBlockText === "SAME_GEN_DUAL_SEQ_TOOLS" && !isModeA && sess?.mcpHttp) {
      sess.inFlightPromptId = msg.id;
      const authHeader = sess.mcpHttp.headers?.[0]?.value || "";
      // 同一次 LLM 生成连续串行执行 2 个工具（used 窗口水位保持 50000 不变）
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "usage_update", used: 50000, size: 1048576 } }
      });
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "tool_call", toolCallId: "dup_1", title: "mcp_pi_tools_read" } }
      });
      await fetch(sess.mcpHttp.url, {
        method: "POST",
        headers: { "Content-Type": "application/json", Authorization: authHeader },
        body: JSON.stringify({
          jsonrpc: "2.0",
          id: 31,
          method: "tools/call",
          params: { name: "read", arguments: { path: "one.ts" }, _meta: { "antigravity.google/root_conversation_id": sessionId } }
        })
      }).then((r) => r.json());

      // 第 2 个工具在同一生成中紧随其后发出（无新 usage_update 或相同 used=50000）
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "tool_call", toolCallId: "dup_2", title: "mcp_pi_tools_read" } }
      });
      await fetch(sess.mcpHttp.url, {
        method: "POST",
        headers: { "Content-Type": "application/json", Authorization: authHeader },
        body: JSON.stringify({
          jsonrpc: "2.0",
          id: 32,
          method: "tools/call",
          params: { name: "read", arguments: { path: "two.ts" }, _meta: { "antigravity.google/root_conversation_id": sessionId } }
        })
      }).then((r) => r.json());

      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "usage_update", used: 54000, size: 1048576 } }
      });
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "Summary ok." } } }
      });
      sess.inFlightPromptId = undefined;
      send({
        jsonrpc: "2.0",
        id: msg.id,
        result: {
          stopReason: "end_turn",
          usage: { inputTokens: 4000, cachedReadTokens: 100000, outputTokens: 8000, thoughtTokens: 1000 }
        }
      });
      return;
    }

    if (lastBlockText === "MULTI_STEP_WITH_STEER" && !isModeA && sess?.mcpHttp) {
      const myPromptId = msg.id;
      sess.inFlightPromptId = myPromptId;
      sess.cancelablePromptId = myPromptId;
      const authHeader = sess.mcpHttp.headers?.[0]?.value || "";

      // Step 1：读取 a.ts
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "usage_update", used: 20000, size: 1048576 } }
      });
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "tool_call", toolCallId: "acp_ms_1", title: "mcp_pi_tools_read" } }
      });
      const res1 = await fetch(sess.mcpHttp.url, {
        method: "POST",
        headers: { "Content-Type": "application/json", Authorization: authHeader },
        body: JSON.stringify({
          jsonrpc: "2.0",
          id: 21,
          method: "tools/call",
          params: {
            name: "read",
            arguments: { path: "a.ts" },
            _meta: { "antigravity.google/root_conversation_id": sessionId }
          }
        })
      }).then((r) => r.json());

      sess.savedA = (res1.result?.content || []).map((c) => c.text || "").join("\\n");
      // 等待短暂窗口以允许工具边界处的 session/cancel 即时介入（验证 steer 在第 1 个工具结束边界立即切入，而非拖到整轮末尾！）
      await new Promise((r) => setTimeout(r, 80));
      if (sess.inFlightPromptId !== myPromptId) {
        return;
      }

      sess.inFlightPromptId = undefined;
      sess.cancelablePromptId = undefined;
      send({
        jsonrpc: "2.0",
        id: myPromptId,
        result: { stopReason: "end_turn", usage: { inputTokens: 8000, cachedReadTokens: 12000, outputTokens: 50 } }
      });
      return;
    }

    if (lastBlockText === "顺便检查缓存显示" && !isModeA && sess?.mcpHttp) {
      sess.inFlightPromptId = msg.id;
      const authHeader = sess.mcpHttp.headers?.[0]?.value || "";
      // 转向消息立即在同一会话切入：保留已完成的 a.ts 结果（sess.savedA），继续读取未完成的 b.ts 并一并答复转向问题！
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "usage_update", used: 28000, size: 1048576 } }
      });
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "tool_call", toolCallId: "acp_ms_2", title: "mcp_pi_tools_read" } }
      });
      const res2 = await fetch(sess.mcpHttp.url, {
        method: "POST",
        headers: { "Content-Type": "application/json", Authorization: authHeader },
        body: JSON.stringify({
          jsonrpc: "2.0",
          id: 22,
          method: "tools/call",
          params: {
            name: "read",
            arguments: { path: "b.ts" },
            _meta: { "antigravity.google/root_conversation_id": sessionId }
          }
        })
      }).then((r) => r.json());

      const combinedText2 = (res2.result?.content || []).map((c) => c.text || "").join("\\n");
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "usage_update", used: 32000, size: 1048576 } }
      });
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: {
          sessionId,
          update: {
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: "Both done! A=" + (sess.savedA || "") + " B=" + combinedText2 + "\\n\\nSteerAnswered=true" }
          }
        }
      });
      sess.inFlightPromptId = undefined;
      send({
        jsonrpc: "2.0",
        id: msg.id,
        result: { stopReason: "end_turn", usage: { inputTokens: 600, cachedReadTokens: 31400, outputTokens: 40 } }
      });
      return;
    }

    if (lastBlockText.startsWith("SEQ_TOOLS:") && !isModeA && sess?.mcpHttp) {
      const count = Math.max(1, Number.parseInt(lastBlockText.slice("SEQ_TOOLS:".length), 10) || 1);
      const myPromptId = msg.id;
      sess.inFlightPromptId = myPromptId;
      sess.cancelablePromptId = myPromptId;
      const authHeader = sess.mcpHttp.headers?.[0]?.value || "";
      for (let i = 1; i <= count; i++) {
        if (sess.inFlightPromptId !== myPromptId) return;
        send({
          jsonrpc: "2.0",
          method: "session/update",
          params: { sessionId, update: { sessionUpdate: "tool_call", toolCallId: "seq_" + myPromptId + "_" + i, title: "mcp_pi_tools_read" } }
        });
        await fetch(sess.mcpHttp.url, {
          method: "POST",
          headers: { "Content-Type": "application/json", Authorization: authHeader },
          body: JSON.stringify({
            jsonrpc: "2.0",
            id: 500 + i,
            method: "tools/call",
            params: { name: "read", arguments: { path: "seq-" + i + ".ts" }, _meta: { "antigravity.google/root_conversation_id": sessionId } }
          })
        }).then((r) => r.json());
      }
      if (sess.inFlightPromptId !== myPromptId) return;
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "Seq done " + count } } }
      });
      sess.inFlightPromptId = undefined;
      sess.cancelablePromptId = undefined;
      send({
        jsonrpc: "2.0",
        id: myPromptId,
        result: {
          stopReason: "end_turn",
          usage: { inputTokens: 10000, cachedReadTokens: 190000, outputTokens: 500 }
        }
      });
      return;
    }

    if (lastBlockText === "DELAYED_WAL_TOOL" && !isModeA && sess?.mcpHttp) {
      const myPromptId = msg.id;
      sess.inFlightPromptId = myPromptId;
      const authHeader = sess.mcpHttp.headers?.[0]?.value || "";
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "tool_call", toolCallId: "wal_1", title: "mcp_pi_tools_read" } }
      });
      const dbPath = path.join(mockRootDir, ".gemini", "antigravity-cli", "conversations", sessionId + ".db");
      setTimeout(() => {
        try {
          const encodeVarint = (n) => {
            const out = [];
            let v = n;
            while (v >= 0x80) { out.push((v & 0x7f) | 0x80); v = Math.floor(v / 128); }
            out.push(v);
            return out;
          };
          const f9 = Buffer.from([
            (2 << 3) | 0, ...encodeVarint(3000),
            (3 << 3) | 0, ...encodeVarint(220),
            (5 << 3) | 0, ...encodeVarint(97000),
          ]);
          const meta = Buffer.from([(9 << 3) | 2, ...encodeVarint(f9.length), ...f9]);
          const tcSub = Buffer.from([(7 << 3) | 2, 2, 0x08, 0x01]);
          const payload = Buffer.from([...encodeVarint((20 << 3) | 2), ...encodeVarint(tcSub.length), ...tcSub]);
          let db;
          try {
            db = new DatabaseSync(dbPath);
            db.exec("PRAGMA busy_timeout = 2000; PRAGMA synchronous = OFF;");
            db.prepare("INSERT OR REPLACE INTO steps VALUES (99, 15, 3, ?, ?)").run(payload, meta);
          } finally {
            try { db?.close(); } catch {}
          }
        } catch {}
      }, 25);
      await fetch(sess.mcpHttp.url, {
        method: "POST",
        headers: { "Content-Type": "application/json", Authorization: authHeader },
        body: JSON.stringify({
          jsonrpc: "2.0",
          id: 601,
          method: "tools/call",
          params: { name: "read", arguments: { path: "wal.ts" }, _meta: { "antigravity.google/root_conversation_id": sessionId } }
        })
      }).then((r) => r.json());
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "WAL ok" } } }
      });
      sess.inFlightPromptId = undefined;
      send({
        jsonrpc: "2.0",
        id: myPromptId,
        result: { stopReason: "end_turn", usage: { inputTokens: 3000, cachedReadTokens: 97000, outputTokens: 250 } }
      });
      return;
    }

    const followupTextBlock = persistRegularSteps
      ? (Array.isArray(prompt) ? prompt : []).find((b) => b?.type === "text" && typeof b.text === "string" && b.text.startsWith("FOLLOWUP_MSG:"))?.text
      : undefined;
    const matchedFollowupText = lastBlockText.startsWith("FOLLOWUP_MSG:") ? lastBlockText : followupTextBlock;
    if (matchedFollowupText && sess) {
      sess.inFlightPromptId = msg.id;
      const replyText = "Echo -> " + matchedFollowupText;
      if (persistRegularSteps) {
        const convDir = path.join(mockRootDir, ".gemini", "antigravity-cli", "conversations");
        fs.mkdirSync(convDir, { recursive: true });
        const dbPath = path.join(convDir, sessionId + ".db");
        const db = new DatabaseSync(dbPath);
        const encV = (n) => {
          const out = [];
          let v = n;
          while (v >= 0x80) { out.push((v & 0x7f) | 0x80); v = Math.floor(v / 128); }
          out.push(v);
          return out;
        };
        const mkUserInput = (blocks) => {
          const innerParts = [];
          const textJoined = (Array.isArray(blocks) ? blocks : [])
            .filter((b) => b && b.type === "text" && typeof b.text === "string" && b.text.length > 0)
            .map((b) => b.text)
            .join("\\n");
          if (textJoined.length > 0) {
            const tb = Buffer.from(textJoined, "utf8");
            innerParts.push(Buffer.concat([Buffer.from([...encV((2 << 3) | 2), ...encV(tb.length)]), tb]));
          }
          for (const b of Array.isArray(blocks) ? blocks : []) {
            if (b && b.type === "image" && typeof b.data === "string" && b.data.length > 0) {
              const mimeBuf = Buffer.from(b.mimeType || "image/png", "utf8");
              const rawImg = Buffer.from(b.data, "base64");
              const mediaInner = Buffer.concat([
                Buffer.from([...encV((1 << 3) | 2), ...encV(mimeBuf.length)]), mimeBuf,
                Buffer.from([...encV((2 << 3) | 2), ...encV(rawImg.length)]), rawImg,
              ]);
              innerParts.push(Buffer.concat([Buffer.from([...encV((9 << 3) | 2), ...encV(mediaInner.length)]), mediaInner]));
            }
          }
          const f19Inner = Buffer.concat(innerParts);
          const f19 = Buffer.concat([Buffer.from([...encV((19 << 3) | 2), ...encV(f19Inner.length)]), f19Inner]);
          return Buffer.concat([
            Buffer.from([...encV((1 << 3) | 0), ...encV(14), ...encV((4 << 3) | 0), ...encV(3)]),
            f19
          ]);
        };
        const mkPlannerResp = (txt) => {
          const tb = Buffer.from(txt, "utf8");
          const f1 = Buffer.concat([Buffer.from([...encV((1 << 3) | 2), ...encV(tb.length)]), tb]);
          const f8 = Buffer.concat([Buffer.from([...encV((8 << 3) | 2), ...encV(tb.length)]), tb]);
          const f20Inner = Buffer.concat([f1, f8]);
          const f20 = Buffer.concat([Buffer.from([...encV((20 << 3) | 2), ...encV(f20Inner.length)]), f20Inner]);
          return Buffer.concat([
            Buffer.from([...encV((1 << 3) | 0), ...encV(15), ...encV((4 << 3) | 0), ...encV(3)]),
            f20
          ]);
        };
        const maxRow = db.prepare("SELECT COALESCE(MAX(idx), -1) AS m FROM steps").get();
        const baseIdx = (typeof maxRow?.m === "number" ? maxRow.m : -1) + 1;
        db.prepare("INSERT INTO steps (idx, step_type, status, step_payload, metadata) VALUES (?, 14, 3, ?, NULL)").run(
          baseIdx,
          mkUserInput(msg.params?.prompt)
        );
        db.prepare("INSERT INTO steps (idx, step_type, status, step_payload, metadata) VALUES (?, 15, 3, ?, NULL)").run(
          baseIdx + 1,
          mkPlannerResp(replyText)
        );
        db.close();
      }
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: {
          sessionId,
          update: {
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: replyText }
          }
        }
      });
      sess.inFlightPromptId = undefined;
      send({
        jsonrpc: "2.0",
        id: msg.id,
        result: { stopReason: "end_turn", usage: { inputTokens: 500, cachedReadTokens: 32000, outputTokens: 25 } }
      });
      return;
    }

    if (
      Array.isArray(prompt) &&
      prompt.some((b) => b?.type === "image") &&
      prompt.some((b) => b?.type === "text" && typeof b.text === "string" && b.text.includes("<tool_result ")) &&
      sess
    ) {
      sess.inFlightPromptId = msg.id;
      const imgBlocks = prompt.filter((b) => b?.type === "image");
      const mimes = imgBlocks.map((b) => b.mimeType || "").join(",");
      const decodedBytes = imgBlocks
        .map((b) => Buffer.byteLength(String(b.data || ""), "base64"))
        .join(",");
      const summary =
        "DEFERRED_IMAGES_RECEIVED=" +
        imgBlocks.length +
        ";MIMES=" +
        mimes +
        ";BYTES=" +
        decodedBytes +
        ";MCP_INLINE_IMAGES=" +
        (sess.lastMcpImageCount ?? -1) +
        ";TEXT_TOOL=" +
        (sess.lastTextToolResult || "none") +
        ";SESSION=" +
        sessionId;
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: {
          sessionId,
          update: {
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: summary }
          }
        }
      });
      sess.inFlightPromptId = undefined;
      send({
        jsonrpc: "2.0",
        id: msg.id,
        result: { stopReason: "end_turn", usage: { inputTokens: 1200, cachedReadTokens: 32000, outputTokens: 40 } }
      });
      return;
    }

    if (lastBlockText === "TRIGGER_MCP_SINGLE_IMAGE" && !isModeA && sess?.mcpHttp) {
      const myPromptId = msg.id;
      sess.inFlightPromptId = myPromptId;
      sess.cancelablePromptId = myPromptId;
      const authHeader = sess.mcpHttp.headers?.[0]?.value || "";
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "tool_call", toolCallId: "acp_img_1", title: "mcp_pi_tools_read" } }
      });
      const mcpResp = await fetch(sess.mcpHttp.url, {
        method: "POST",
        headers: { "Content-Type": "application/json", Authorization: authHeader },
        body: JSON.stringify({
          jsonrpc: "2.0",
          id: 601,
          method: "tools/call",
          params: { name: "read", arguments: { path: "sample.png" }, _meta: { "antigravity.google/root_conversation_id": sessionId } }
        })
      }).then((r) => r.json());
      const contentItems = Array.isArray(mcpResp?.result?.content) ? mcpResp.result.content : [];
      sess.lastMcpImageCount = contentItems.filter((c) => c?.type === "image").length;
      sess.lastTextToolResult = "none";
      await new Promise((r) => setTimeout(r, 120));
      if (sess.inFlightPromptId !== myPromptId) return;
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: {
          sessionId,
          update: {
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: "INLINE_MCP_IMAGES=" + sess.lastMcpImageCount + ";SESSION=" + sessionId }
          }
        }
      });
      sess.inFlightPromptId = undefined;
      sess.cancelablePromptId = undefined;
      send({
        jsonrpc: "2.0",
        id: myPromptId,
        result: { stopReason: "end_turn", usage: { inputTokens: 800, cachedReadTokens: 32000, outputTokens: 20 } }
      });
      return;
    }

    if (lastBlockText === "TRIGGER_MCP_CONCURRENT_IMAGE_AND_TEXT" && !isModeA && sess?.mcpHttp) {
      const myPromptId = msg.id;
      sess.inFlightPromptId = myPromptId;
      sess.cancelablePromptId = myPromptId;
      const authHeader = sess.mcpHttp.headers?.[0]?.value || "";
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "tool_call", toolCallId: "acp_par_img_1", title: "mcp_pi_tools_read" } }
      });
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "tool_call", toolCallId: "acp_par_txt_2", title: "mcp_pi_tools_bash" } }
      });
      const p1 = fetch(sess.mcpHttp.url, {
        method: "POST",
        headers: { "Content-Type": "application/json", Authorization: authHeader },
        body: JSON.stringify({
          jsonrpc: "2.0",
          id: 611,
          method: "tools/call",
          params: { name: "read", arguments: { path: "big.png" }, _meta: { "antigravity.google/root_conversation_id": sessionId } }
        })
      }).then((r) => r.json());
      await new Promise((r) => setTimeout(r, 35));
      const p2 = fetch(sess.mcpHttp.url, {
        method: "POST",
        headers: { "Content-Type": "application/json", Authorization: authHeader },
        body: JSON.stringify({
          jsonrpc: "2.0",
          id: 612,
          method: "tools/call",
          params: { name: "bash", arguments: { command: "echo hi" }, _meta: { "antigravity.google/root_conversation_id": sessionId } }
        })
      }).then((r) => r.json());
      const [r1, r2] = await Promise.all([p1, p2]);
      const c1 = Array.isArray(r1?.result?.content) ? r1.result.content : [];
      const c2 = Array.isArray(r2?.result?.content) ? r2.result.content : [];
      sess.lastMcpImageCount = c1.filter((c) => c?.type === "image").length;
      sess.lastTextToolResult = c2.map((c) => c?.text || "").join("");
      await new Promise((r) => setTimeout(r, 120));
      if (sess.inFlightPromptId !== myPromptId) return;
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: {
          sessionId,
          update: {
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: "CONCURRENT_INLINE_ONLY" }
          }
        }
      });
      sess.inFlightPromptId = undefined;
      sess.cancelablePromptId = undefined;
      send({
        jsonrpc: "2.0",
        id: myPromptId,
        result: { stopReason: "end_turn", usage: { inputTokens: 900, cachedReadTokens: 32000, outputTokens: 20 } }
      });
      return;
    }

    if (
      Array.isArray(prompt) &&
      !prompt.some((b) => b?.type === "image") &&
      prompt.some((b) => b?.type === "text" && typeof b.text === "string" && b.text.includes("<tool_result ")) &&
      sess
    ) {
      sess.inFlightPromptId = msg.id;
      const joinedPromptText = prompt
        .filter((b) => b?.type === "text")
        .map((b) => String(b.text || ""))
        .join("\\n");
      const summary =
        "TEXT_CUTIN_LEN=" +
        Buffer.byteLength(joinedPromptText, "utf8") +
        ";HAS_HEAD=" +
        joinedPromptText.includes("HEAD_MARKER_ALPHA") +
        ";HAS_MID=" +
        joinedPromptText.includes("MIDDLE_MARKER_OMEGA") +
        ";HAS_TAIL=" +
        joinedPromptText.includes("TAIL_MARKER_ZETA") +
        ";HAS_DETACHED_A=" +
        joinedPromptText.includes("RESULT_SLOW_ALPHA") +
        ";HAS_DETACHED_B=" +
        joinedPromptText.includes("RESULT_SLOW_BETA") +
        ";SESSION=" +
        sessionId;
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: {
          sessionId,
          update: {
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: summary }
          }
        }
      });
      sess.inFlightPromptId = undefined;
      send({
        jsonrpc: "2.0",
        id: msg.id,
        result: { stopReason: "end_turn", usage: { inputTokens: 1500, cachedReadTokens: 32000, outputTokens: 35 } }
      });
      return;
    }

    if (lastBlockText === "TRIGGER_MCP_LARGE_TEXT" && !isModeA && sess?.mcpHttp) {
      const myPromptId = msg.id;
      sess.inFlightPromptId = myPromptId;
      sess.cancelablePromptId = myPromptId;
      const authHeader = sess.mcpHttp.headers?.[0]?.value || "";
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "tool_call", toolCallId: "acp_ltxt_1", name: "mcp_pi_tools_read", title: "mcp_pi_tools_read" } }
      });
      const mcpResp = await fetch(sess.mcpHttp.url, {
        method: "POST",
        headers: { "Content-Type": "application/json", Authorization: authHeader },
        body: JSON.stringify({
          jsonrpc: "2.0",
          id: 701,
          method: "tools/call",
          params: { name: "read", arguments: { path: "large.ts" }, _meta: { "antigravity.google/root_conversation_id": sessionId } }
        })
      }).then((r) => r.json());
      const inlineTxt = mcpResp?.result?.content?.[0]?.text || "";
      sess.lastInlineNoticeLen = Buffer.byteLength(inlineTxt, "utf8");
      await new Promise((r) => setTimeout(r, 120));
      if (sess.inFlightPromptId !== myPromptId) return;
      send({
        jsonrpc: "2.0",
        id: myPromptId,
        result: { stopReason: "end_turn", usage: { inputTokens: 800, cachedReadTokens: 32000, outputTokens: 15 } }
      });
      return;
    }

    if (lastBlockText === "TRIGGER_MCP_CONCURRENT_HOLD_DETACH" && !isModeA && sess?.mcpHttp) {
      const myPromptId = msg.id;
      sess.inFlightPromptId = myPromptId;
      sess.cancelablePromptId = myPromptId;
      const authHeader = sess.mcpHttp.headers?.[0]?.value || "";
      const ac1 = new AbortController();
      const ac2 = new AbortController();
      sess.activeFetchAbortControllers = [ac1, ac2];
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "tool_call", toolCallId: "acp_hd_1", name: "mcp_pi_tools_bash", title: "mcp_pi_tools_bash" } }
      });
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "tool_call", toolCallId: "acp_hd_2", name: "mcp_pi_tools_read", title: "mcp_pi_tools_read" } }
      });
      void fetch(sess.mcpHttp.url, {
        method: "POST",
        headers: { "Content-Type": "application/json", Authorization: authHeader },
        body: JSON.stringify({
          jsonrpc: "2.0",
          id: 711,
          method: "tools/call",
          params: { name: "bash", arguments: { command: "sleep 1" }, _meta: { "antigravity.google/root_conversation_id": sessionId } }
        }),
        signal: ac1.signal
      }).catch(() => {});
      await new Promise((r) => setTimeout(r, 15));
      void fetch(sess.mcpHttp.url, {
        method: "POST",
        headers: { "Content-Type": "application/json", Authorization: authHeader },
        body: JSON.stringify({
          jsonrpc: "2.0",
          id: 712,
          method: "tools/call",
          params: { name: "read", arguments: { path: "slow.txt" }, _meta: { "antigravity.google/root_conversation_id": sessionId } }
        }),
        signal: ac2.signal
      }).catch(() => {});
      return;
    }

    if (lastBlockText === "TRIGGER_RESIDUAL_BUILTIN_AND_MAX_TURN" && !isModeA && sess?.mcpHttp) {
      const authHeader = sess.mcpHttp.headers?.[0]?.value || "";
      // 先模拟后端推送非宿主内置工具调用 list_resources（不发 HTTP /mcp）
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "tool_call", toolCallId: "builtin_lr_1", name: "list_resources", title: "list_resources" } }
      });
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "tool_call_update", toolCallId: "builtin_lr_1", name: "list_resources", status: "completed" } }
      });
      // 再推送真正的宿主 MCP 工具调用
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "tool_call", toolCallId: "acp_real_1", name: "mcp_pi_tools_read", title: "mcp_pi_tools_read" } }
      });
      const r = await fetch(sess.mcpHttp.url, {
        method: "POST",
        headers: { "Content-Type": "application/json", Authorization: authHeader },
        body: JSON.stringify({
          jsonrpc: "2.0",
          id: 721,
          method: "tools/call",
          params: { name: "read", arguments: { path: "ok.txt" }, _meta: { "antigravity.google/root_conversation_id": sessionId } }
        })
      }).then((res) => res.json());
      sess.savedOkText = r?.result?.content?.[0]?.text || "";
      // 模拟触及单轮生成步数上限返回 max_turn_requests（尚未输出总结正文）
      send({
        jsonrpc: "2.0",
        id: msg.id,
        result: { stopReason: "max_turn_requests", usage: { inputTokens: 400, cachedReadTokens: 10000, outputTokens: 10 } }
      });
      return;
    }

    if (lastBlockText === "Continue from where you left off." && !isModeA && sess) {
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: {
          sessionId,
          update: {
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: "AUTO_CONTINUED_OK:" + (sess.savedOkText || "") }
          }
        }
      });
      send({
        jsonrpc: "2.0",
        id: msg.id,
        result: { stopReason: "end_turn", usage: { inputTokens: 450, cachedReadTokens: 11000, outputTokens: 25 } }
      });
      return;
    }

    if (!isModeA && sess?.mcpHttp) {
      // 模式 B：模拟中间步 usage_update + 思考 + 工具宣告 + HTTP MCP 挂起 + 最终步 usage_update 与累计账单返回
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "usage_update", used: 40000, size: 1048576 } }
      });
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "agent_thought_chunk", content: { type: "text", text: "Checking package.json..." } } }
      });
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "tool_call", toolCallId: "acp_tc_1", title: "mcp_pi_tools_read" } }
      });

      const authHeader = sess.mcpHttp.headers?.[0]?.value || "";
      const toolRes = await fetch(sess.mcpHttp.url, {
        method: "POST",
        headers: { "Content-Type": "application/json", Authorization: authHeader },
        body: JSON.stringify({
          jsonrpc: "2.0",
          id: 10,
          method: "tools/call",
          params: {
            name: "read",
            arguments: { path: "package.json" },
            _meta: { "antigravity.google/root_conversation_id": sessionId }
          }
        })
      }).then((r) => r.json());

      const readText = toolRes.result?.content?.[0]?.text || "";
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "usage_update", used: 50000, size: 1048576 } }
      });
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "agent_thought_chunk", content: { type: "text", text: "Got result." } } }
      });
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "File read OK: " + readText } } }
      });
      send({
        jsonrpc: "2.0",
        id: msg.id,
        result: {
          stopReason: "end_turn",
          usage: { inputTokens: 15000, cachedReadTokens: 75000, outputTokens: 80, thoughtTokens: 15 }
        }
      });
      return;
    }

    // 模式 A：原生工具切片 + 权限确认 + Diff 更新 + 续接正文
    send({
      jsonrpc: "2.0",
      method: "session/update",
      params: { sessionId, update: { sessionUpdate: "agent_thought_chunk", content: { type: "text", text: "Editing src/app.ts..." } } }
    });
    send({
      jsonrpc: "2.0",
      method: "session/update",
      params: {
        sessionId,
        update: {
          sessionUpdate: "tool_call",
          toolCallId: "native_edit_1",
          kind: "edit",
          title: "Edit src/app.ts",
          status: "pending",
          locations: [{ path: "src/app.ts", line: 1 }]
        }
      }
    });

    // 请求客户端授权确认
    const perm = await requestClient("session/request_permission", {
      sessionId,
      toolCall: { toolCallId: "native_edit_1", title: "Edit src/app.ts", kind: "edit" },
      options: [
        { optionId: "allow_once", name: "Allow once", kind: "allow_once" },
        { optionId: "reject_once", name: "Reject", kind: "reject_once" }
      ]
    });

    send({
      jsonrpc: "2.0",
      method: "session/update",
      params: {
        sessionId,
        update: {
          sessionUpdate: "tool_call_update",
          toolCallId: "native_edit_1",
          status: "completed",
          content: [
            { type: "diff", path: "src/app.ts", oldText: "const a = 1;", newText: "const a = 2;" },
            { type: "content", content: { type: "text", text: "Permission: " + perm?.outcome?.optionId } }
          ]
        }
      }
    });

    send({
      jsonrpc: "2.0",
      method: "session/update",
      params: { sessionId, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "Native edit done!" } } }
    });
    send({
      jsonrpc: "2.0",
      id: msg.id,
      result: { stopReason: "end_turn", usage: { inputTokens: 200, outputTokens: 60 } }
    });
  }
});
`;

	fs.writeFileSync(scriptPath, scriptSource, { mode: 0o755 });
	if (process.platform === "win32") {
		const cmdWrapper = path.join(dir, "mock-agy.cmd");
		fs.writeFileSync(cmdWrapper, `@node "${scriptPath}" %*\r\n`);
		return cmdWrapper;
	}
	return scriptPath;
}

const TEST_MODEL: Model<"antigravity-acp"> = {
	id: "gemini-4-neon",
	name: "Gemini 4 Neon",
	api: "antigravity-acp",
	provider: "antigravity",
	baseUrl: "acp://antigravity-cli",
	reasoning: true,
	input: ["text", "image"],
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
	contextWindow: 512_000,
	maxTokens: 65_536,
};

function createStubPiApi(): ExtensionAPI {
	return {
		appendEntry() {},
		getSessionName() {
			return undefined;
		},
		setSessionName() {},
	} as unknown as ExtensionAPI;
}

describe("TurnCoordinator 双模式端到端协议闭环集成测试", () => {
	it("无 UI 或审批取消时返回明确错误，有效授权仍按 ACP 下发", async () => {
		const root = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-permission-"));
		const config = { ...DEFAULT_BRIDGE_CONFIG, agyBin: writeMockAgyExecutable(root), geminiDir: path.join(root, ".gemini") };
		const coordinator = new TurnCoordinator(createStubPiApi(), new AcpProcessManager(), new AgyTurnMirrorBroker(), config);
		let choice: string | undefined;
		let activePiSessionId = "headless";
		const run = (id: string) => {
			activePiSessionId = id;
			return coordinator.streamSimple(TEST_MODEL, normalizeContext({
				messages: [{ role: "user", content: "TEST_TOOL_APPROVAL", timestamp: 1 }],
			}), { sessionId: id }).result();
		};
		try {
			const baseContext = { cwd: root, isProjectTrusted: () => false, sessionManager: { getSessionId: () => activePiSessionId } };
			coordinator.setActiveContext({ ...baseContext, hasUI: false } as unknown as ExtensionContext);
			const headless = await run("headless");
			assert.equal(headless.stopReason, "error");
			assert.match(headless.errorMessage ?? "", /交互模式/);

			let uiSelectCalled = false;
			coordinator.setActiveContext({
				...baseContext,
				hasUI: true,
				ui: {
					select: async () => {
						uiSelectCalled = true;
						return choice;
					},
					setStatus() {},
				},
			} as unknown as ExtensionContext);
			for (const value of ["Deny", "invalid-choice", undefined]) {
				choice = value;
				const declined = await run(`declined-${value}`);
				assert.equal(declined.stopReason, "error");
				assert.match(declined.errorMessage ?? "", /未获批准/);
			}
			choice = "Allow";
			const approved = await run("approved");
			assert.equal(approved.stopReason, "stop");
			assert.equal(approved.content.find(block => block.type === "text")?.text, "APPROVED");

			// P1-3 跨会话 UI 归属隔离：前景处于无 AGY ledger 的独立会话 "foreground-other" 时，
			// 后台会话 "bg-isolated" 发起权限请求绝不得覆写 uiContext 或越界向 "foreground-other" 弹窗
			uiSelectCalled = false;
			activePiSessionId = "foreground-other";
			const bgDenied = await coordinator.streamSimple(
				TEST_MODEL,
				normalizeContext({ messages: [{ role: "user", content: "TEST_TOOL_APPROVAL", timestamp: 2 }] }),
				{ sessionId: "bg-isolated" },
			).result();
			assert.equal(bgDenied.stopReason, "error", "P1-3: 后台会话无权借用前景无关会话 UI，应取消权限请求");
			assert.equal(uiSelectCalled, false, "P1-3: 后台会话绝不得触发属于前景无关会话的 UI select 弹窗");
		} finally {
			await coordinator.dispose();
			fs.rmSync(root, { recursive: true, force: true });
		}
	});

	it("后端确认新会话但 SQLite 建表失败时，先重建再发送一次用户请求", async () => {
		const root = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-incomplete-schema-"));
		const config = {
			...DEFAULT_BRIDGE_CONFIG,
			agyBin: writeMockAgyExecutable(root, { seedTemplateDbOnNew: true, incompleteFirstDb: true }),
			geminiDir: path.join(root, ".gemini"),
		};
		const coordinator = new TurnCoordinator(createStubPiApi(), new AcpProcessManager(), new AgyTurnMirrorBroker(), config);
		const prompts: unknown[] = [];
		try {
			const result = await coordinator.streamSimple(TEST_MODEL, normalizeContext({
				messages: [{ role: "user", content: "FOLLOWUP_MSG:首条问题", timestamp: 1 }],
			}), { onPayload: payload => { prompts.push(payload); } }).result();
			const firstId = fs.readFileSync(path.join(root, "incomplete-session-id"), "utf8");
			assert.equal(result.stopReason, "stop");
			assert.notEqual(result.responseId, firstId);
			assert.equal(prompts.length, 1);
			assert.match(JSON.stringify(prompts[0]), /首条问题/);
			const convDir = path.join(config.geminiDir, config.appDataDirName, "conversations");
			assert.equal(fs.readdirSync(convDir).filter(name => name.endsWith(".db")).length, 2);
		} finally {
			await coordinator.dispose();
			fs.rmSync(root, { recursive: true, force: true });
		}
	});

	it("从旧分支恢复时按锚点截断已继续写入的轨迹，保留原轨迹", async () => {
		const root = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-advanced-anchor-"));
		const config: BridgeConfig = {
			...DEFAULT_BRIDGE_CONFIG,
			toolMode: "pi-tools",
			agyBin: writeMockAgyExecutable(root, { seedTemplateDbOnNew: true }),
			geminiDir: path.join(root, ".gemini"),
		};
		const entries: Array<{ type: "custom"; customType: string; data: unknown }> = [];
		const pi = createStubPiApi();
		pi.appendEntry = (customType, data) => entries.push({ type: "custom", customType, data });
		const coordinator = new TurnCoordinator(pi, new AcpProcessManager(), new AgyTurnMirrorBroker(), config);
		const sessionId = "advanced-anchor";
		coordinator.setActiveContext({
			cwd: root, isProjectTrusted: () => false, hasUI: false,
			sessionManager: { getSessionId: () => sessionId, getBranch: () => entries },
		} as unknown as ExtensionContext);
		try {
			const user = { role: "user" as const, content: "TRIGGER_UPSTREAM_BATCH", timestamp: 1 };
			const first = await coordinator.streamSimple(TEST_MODEL, normalizeContext({ messages: [user] }), { sessionId }).result();
			assert.equal(first.stopReason, "stop");
			await coordinator.persistTurnAnchor([user, first], sessionId);
			assert.equal(entries.length, 1);
			await coordinator.invalidatePiSession(sessionId);

			const openConversation = (id: string, readOnly = true) => new DatabaseSync(
				path.join(config.geminiDir, config.appDataDirName, "conversations", id + ".db"), { readOnly },
			);
			const prior = [user, first];
			const resume = (prompt: string, onPayload?: (payload: unknown) => void) => coordinator.streamSimple(
				TEST_MODEL, normalizeContext({ messages: [...prior, { role: "user", content: prompt, timestamp: 2 }] }),
				{ sessionId, onPayload },
			).result();
			const unchanged = await resume("FOLLOWUP_MSG:锚点未变化");
			assert.equal(unchanged.responseId, first.responseId, "未前进的会话仍应原地恢复");
			await coordinator.invalidatePiSession(sessionId);

			const original = openConversation(first.responseId!, false);
			try {
				original.prepare("INSERT INTO steps (idx, step_type, status, step_payload) VALUES (2, 14, 3, ?)")
					.run(Buffer.from("OTHER_BRANCH_ONLY"));
				original.exec("INSERT INTO gen_metadata (idx, data) SELECT 2, data FROM gen_metadata WHERE idx = 1");
			} finally { original.close(); }

			let prompt: unknown;
			const branched = await resume("FOLLOWUP_MSG:从旧节点另起分支", payload => { prompt = payload; });
			assert.equal(branched.stopReason, "stop");
			assert.notEqual(branched.responseId, first.responseId, "原地恢复会把另一分支的步骤也交给模型");
			assert.deepEqual((prompt as { prompt: unknown }).prompt, [{ type: "text", text: "FOLLOWUP_MSG:从旧节点另起分支" }]);

			for (const [id, expected] of [[first.responseId!, 2], [branched.responseId!, 1]] as const) {
				const db = openConversation(id);
				try {
					assert.equal(db.prepare("SELECT MAX(idx) AS idx FROM steps").get()?.idx, expected);
					assert.equal(db.prepare("SELECT MAX(idx) AS idx FROM gen_metadata").get()?.idx, expected);
				} finally { db.close(); }
			}
		} finally {
			await coordinator.dispose();
			fs.rmSync(root, { recursive: true, force: true });
		}
	});

	it("恢复存在元数据但没有持久化步骤的空壳会话时重放 Pi 历史", async () => {
		const root = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-empty-resume-"));
		const config = {
			...DEFAULT_BRIDGE_CONFIG,
			agyBin: writeMockAgyExecutable(root, { seedTemplateDbOnNew: true }),
			geminiDir: path.join(root, ".gemini"),
		};
		const entries: Array<{ type: "custom"; customType: string; data: unknown }> = [];
		const pi = createStubPiApi();
		pi.appendEntry = (customType, data) => entries.push({ type: "custom", customType, data });
		const coordinator = new TurnCoordinator(pi, new AcpProcessManager(), new AgyTurnMirrorBroker(), config);
		const sessionId = "empty-resume";
		coordinator.setActiveContext({
			cwd: root, isProjectTrusted: () => false, hasUI: false,
			sessionManager: { getSessionId: () => sessionId, getBranch: () => entries },
		} as unknown as ExtensionContext);
		try {
			const firstUser = { role: "user" as const, content: "FOLLOWUP_MSG:此前的问题", timestamp: 1 };
			const first = await coordinator.streamSimple(TEST_MODEL, normalizeContext({ messages: [firstUser] }), { sessionId }).result();
			assert.equal(first.stopReason, "stop");
			await coordinator.persistTurnAnchor([firstUser, first], sessionId);
			assert.equal(entries.length, 1);
			await coordinator.invalidatePiSession(sessionId);

			let replayText = "";
			const next = await coordinator.streamSimple(TEST_MODEL, normalizeContext({ messages: [
				firstUser, first, { role: "user", content: "FOLLOWUP_MSG:下一个问题", timestamp: 2 },
			] }), { sessionId, onPayload: payload => { replayText = JSON.stringify(payload); } }).result();
			assert.equal(next.stopReason, "stop");
			assert.notEqual(next.responseId, first.responseId);
			assert.match(replayText, /此前的问题/);
			assert.match(replayText, /下一个问题/);
		} finally {
			await coordinator.dispose();
			fs.rmSync(root, { recursive: true, force: true });
		}
	});

	it("模式 B (pi-tools)：完成 HTTP MCP Park-and-Yield 挂起、宿主工具执行与同轮续接", async () => {
		const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-e2e-b-"));
		const binPath = writeMockAgyExecutable(tmpRoot);
		const cfg: BridgeConfig = {
			...DEFAULT_BRIDGE_CONFIG,
			toolMode: "pi-tools",
			agyBin: binPath,
			geminiDir: path.join(tmpRoot, ".gemini"),
		};

		const pm = new AcpProcessManager();
		const broker = new AgyTurnMirrorBroker();
		const coord = new TurnCoordinator(createStubPiApi(), pm, broker, cfg);

		try {
			const tools = [
				{
					name: "read",
					description: "Read file",
					parameters: {
						type: "object",
						properties: { path: { type: "string" } },
						required: ["path"],
					},
				},
			];

			// 第 1 步：发送用户请求，预期收到思考块 + read 工具调用并以 toolUse 结束
			const ctx1 = normalizeContext({
				systemPrompt: "You are Pi.",
				tools,
				messages: [{ role: "user", content: "Inspect package.json", timestamp: 1 }],
			});

			const stream1 = coord.streamSimple(TEST_MODEL, ctx1, {
				sessionId: "pi-sess-b",
				reasoning: "high",
			});
			const eventsStep1: AssistantMessageEvent[] = [];
			for await (const ev of stream1) {
				eventsStep1.push(ev);
			}
			const msg1 = await stream1.result();

			assert.equal(msg1.stopReason, "toolUse");
			const toolCall = msg1.content.find((c): c is ToolCall => c.type === "toolCall");
			assert.ok(toolCall);
			assert.equal(toolCall.name, "read");
			assert.deepEqual(toolCall.arguments, { path: "package.json" });
			// 验证所有流式事件中只存在唯一稳定的 toolCall.id（无空参数占位幽灵卡片），且流式采样数 >= 2
			const seenToolIds = new Set<string>();
			let totalDeltas = 0;
			for (const ev of eventsStep1) {
				if (
					ev.type === "thinking_delta" ||
					ev.type === "text_delta" ||
					ev.type === "toolcall_delta"
				) {
					totalDeltas++;
				}
				if ("partial" in ev) {
					for (const b of ev.partial.content) {
						if (b.type === "toolCall") {
							seenToolIds.add(b.id);
							assert.deepEqual(b.arguments, { path: "package.json" });
						}
					}
				}
			}
			assert.equal(seenToolIds.size, 1);
			assert.ok(totalDeltas >= 2);
			assert.ok(msg1.usage.output > 0);
			assert.equal(msg1.usage.totalTokens, 40000);

			// 第 2 步：模拟 Pi Agent Loop 执行完 read 工具并返回结果，预期无缝恢复同一 ACP Turn
			const ctx2 = normalizeContext({
				systemPrompt: "You are Pi.",
				tools,
				messages: [
					{ role: "user", content: "Inspect package.json", timestamp: 1 },
					msg1,
					{
						role: "toolResult",
						toolCallId: toolCall.id,
						toolName: "read",
						content: [{ type: "text", text: '{"name":"demo"}' }],
						isError: false,
						timestamp: 2,
					},
				],
			});

			const stream2 = coord.streamSimple(TEST_MODEL, ctx2, {
				sessionId: "pi-sess-b",
				reasoning: "high",
			});
			const msg2 = await stream2.result();

			assert.equal(msg2.stopReason, "stop");
			const finalText = msg2.content
				.filter((c) => c.type === "text")
				.map((c) => c.text)
				.join("");
			assert.equal(finalText, 'File read OK: {"name":"demo"}');
			// 最终消息总窗口严格对齐当前真实窗口 50000（避免两步累加值 90080 虚高），同时保留缓存命中拆分
			assert.equal(msg2.usage.totalTokens, 50000);
			assert.ok(msg2.usage.cacheRead > 35000);
			assert.ok(msg2.usage.output > 0);
			assert.equal(TEST_MODEL.contextWindow, 512_000);
			assert.equal(coord.getTelemetrySnapshot("pi-sess-b").windowSize, 1_048_576);
		} finally {
			await coord.dispose();
			fs.rmSync(tmpRoot, { recursive: true, force: true });
		}
	});

	it("模式 A (agy-tools)：完成单 Turn 流分片、镜像工具 agy_edit、权限弹窗审批与 Diff 同步", async () => {
		const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-e2e-a-"));
		const binPath = writeMockAgyExecutable(tmpRoot);
		const cfg: BridgeConfig = {
			...DEFAULT_BRIDGE_CONFIG,
			toolMode: "agy-tools",
			agyBin: binPath,
			geminiDir: path.join(tmpRoot, ".gemini"),
		};

		const pm = new AcpProcessManager();
		const broker = new AgyTurnMirrorBroker();
		const coord = new TurnCoordinator(createStubPiApi(), pm, broker, cfg);
		const mirrorTools = createAgyMirrorToolDefinitions(broker);

		let permissionPromptShown = false;
		const stubUiCtx = {
			hasUI: true,
			cwd: tmpRoot,
			ui: {
				async select(_title: string, options: string[]) {
					permissionPromptShown = true;
					return options[0]; // 选择 Allow once
				},
				setStatus() {},
			},
		} as unknown as ExtensionContext;
		coord.setActiveContext(stubUiCtx);

		try {
			// 第 1 步：启动流，预期在原生 tool_call 处自动分片，产出 agy_edit 工具调用
			const ctx1 = normalizeContext({
				messages: [{ role: "user", content: "Update src/app.ts", timestamp: 1 }],
			});
			const stream1 = coord.streamSimple(TEST_MODEL, ctx1, { sessionId: "pi-sess-a" });
			const events1: AssistantMessageEvent[] = [];
			for await (const ev of stream1) {
				events1.push(ev);
			}
			const msg1 = await stream1.result();

			assert.equal(msg1.stopReason, "toolUse");
			const mirrorCall = msg1.content.find((c): c is ToolCall => c.type === "toolCall");
			assert.ok(mirrorCall);
			assert.equal(mirrorCall.name, "agy_edit");
			assert.equal(mirrorCall.arguments.path, "src/app.ts");

			// 执行镜像工具：内部应消费权限请求弹窗并等待 tool_call_update(completed) 返回 Diff
			const editTool = mirrorTools.find((t) => t.name === "agy_edit")!;
			const mirrorResult = await editTool.execute(
				mirrorCall.id,
				mirrorCall.arguments,
				undefined,
				undefined,
				stubUiCtx as never,
			);

			assert.equal(permissionPromptShown, true);
			assert.equal(mirrorResult.details?.diffs?.length, 1);
			assert.equal(mirrorResult.details?.diffs?.[0].newText, "const a = 2;");

			// 第 2 步：自动续接同一后台 ACP Turn 的剩余正文输出
			const ctx2 = normalizeContext({
				messages: [
					{ role: "user", content: "Update src/app.ts", timestamp: 1 },
					msg1,
					{
						role: "toolResult",
						toolCallId: mirrorCall.id,
						toolName: "agy_edit",
						content: mirrorResult.content,
						isError: false,
						timestamp: 2,
					},
				],
			});
			const stream2 = coord.streamSimple(TEST_MODEL, ctx2, { sessionId: "pi-sess-a" });
			const msg2 = await stream2.result();

			assert.equal(msg2.stopReason, "stop");
			const text2 = msg2.content
				.filter((c) => c.type === "text")
				.map((c) => c.text)
				.join("");
			assert.equal(text2, "Native edit done!");
		} finally {
			await coord.dispose();
			fs.rmSync(tmpRoot, { recursive: true, force: true });
		}
	});

	it("后台任务：守护命令启动可见、运行中挂件提示、迟到终态与轮次外正文均转为通知", async () => {
		const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-e2e-bg-"));
		const binPath = writeMockAgyExecutable(tmpRoot);
		const cfg: BridgeConfig = {
			...DEFAULT_BRIDGE_CONFIG,
			toolMode: "agy-tools",
			agyBin: binPath,
			geminiDir: path.join(tmpRoot, ".gemini"),
		};

		const pm = new AcpProcessManager();
		const broker = new AgyTurnMirrorBroker();
		const coord = new TurnCoordinator(createStubPiApi(), pm, broker, cfg);
		const mirrorTools = createAgyMirrorToolDefinitions(broker);

		const notifications: string[] = [];
		const widgets: Array<string[] | undefined> = [];
		const statuses: Array<string | undefined> = [];
		const stubUiCtx = {
			hasUI: true,
			cwd: tmpRoot,
			model: TEST_MODEL,
			ui: {
				async select(_title: string, options: string[]) {
					return options[0];
				},
				setStatus(_key: string, text?: string) {
					statuses.push(text);
				},
				notify(message: string) {
					notifications.push(message);
				},
				setWidget(_key: string, content?: string[]) {
					widgets.push(content);
				},
			},
		} as unknown as ExtensionContext;
		coord.setActiveContext(stubUiCtx);

		const waitUntil = async (predicate: () => boolean, timeoutMs = 10_000): Promise<void> => {
			const deadline = Date.now() + timeoutMs;
			while (!predicate()) {
				if (Date.now() > deadline) {
					throw new Error(`waitUntil timed out after ${timeoutMs}ms`);
				}
				await new Promise((r) => setTimeout(r, 25));
			}
		};

		try {
			// 第 1 步：守护命令的 tool_call 之后模型立刻继续，镜像工具应结算为“后台任务已启动”
			const ctx1 = normalizeContext({
				messages: [{ role: "user", content: "TRIGGER_BACKGROUND_TASK", timestamp: 1 }],
			});
			const msg1 = await coord
				.streamSimple(TEST_MODEL, ctx1, { sessionId: "pi-sess-bg" })
				.result();

			assert.equal(msg1.stopReason, "toolUse");
			const mirrorCall = msg1.content.find((c): c is ToolCall => c.type === "toolCall");
			assert.ok(mirrorCall);
			assert.equal(mirrorCall.name, "agy_task");
			assert.equal(mirrorCall.arguments.command, "bash -c 'tick'");

			const taskTool = mirrorTools.find((t) => t.name === "agy_task")!;
			const mirrorResult = await taskTool.execute(
				mirrorCall.id,
				mirrorCall.arguments,
				undefined,
				undefined,
				stubUiCtx as never,
			);
			const resultText = mirrorResult.content
				.filter((c) => c.type === "text")
				.map((c) => c.text)
				.join("\n");
			assert.equal(
				resultText,
				"后台任务已启动\n命令：bash -c 'tick'\n任务 ID：mock-session-1/task-9\n日志：" +
					path.join(
						fs.realpathSync(tmpRoot),
						".gemini",
						"antigravity-cli",
						"brain",
						"mock-session-1",
						".system_generated",
						"tasks",
						"task-9.log",
					),
			);

			// 运行期间：挂件与状态栏均可见
			assert.ok(widgets.some((w) => w?.some((line) => line.includes("bash -c 'tick'"))));
			assert.ok(statuses.some((s) => s?.includes("后台任务 1")));

			// 第 2 步：续接同一后台 ACP Turn 的剩余正文
			const ctx2 = normalizeContext({
				messages: [
					{ role: "user", content: "TRIGGER_BACKGROUND_TASK", timestamp: 1 },
					msg1,
					{
						role: "toolResult",
						toolCallId: mirrorCall.id,
						toolName: "agy_task",
						content: mirrorResult.content,
						isError: false,
						timestamp: 2,
					},
				],
			});
			const msg2 = await coord
				.streamSimple(TEST_MODEL, ctx2, { sessionId: "pi-sess-bg" })
				.result();
			assert.equal(msg2.stopReason, "stop");
			assert.equal(
				msg2.content
					.filter((c) => c.type === "text")
					.map((c) => c.text)
					.join(""),
				"已启动",
			);

			// 任务真正结束后的迟到终态与轮次外正文不再静默丢弃
			await waitUntil(
				() =>
					notifications.some((n) => n.includes("后台任务已结束（退出码 0）")) &&
					notifications.some((n) => n === "Antigravity：后台命令已结束"),
			);
			assert.ok(notifications.some((n) => n.includes("tick 2")));
			assert.equal(widgets.at(-1), undefined);
			const lastStatus = statuses.at(-1);
			assert.ok(lastStatus?.includes("AGY:native") && !lastStatus.includes("后台任务"));
		} finally {
			await coord.dispose();
			fs.rmSync(tmpRoot, { recursive: true, force: true });
		}
	});

	it("按下 Esc (signal.abort) 时即使后端 session/cancel 无响应也在 30ms 内瞬时结束流", async () => {
		const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-e2e-esc-"));
		const binPath = writeMockAgyExecutable(tmpRoot);
		const cfg: BridgeConfig = {
			...DEFAULT_BRIDGE_CONFIG,
			toolMode: "agy-tools",
			agyBin: binPath,
			geminiDir: path.join(tmpRoot, ".gemini"),
		};

		const pm = new AcpProcessManager();
		const broker = new AgyTurnMirrorBroker();
		const coord = new TurnCoordinator(createStubPiApi(), pm, broker, cfg);

		try {
			const ac = new AbortController();
			const ctx = normalizeContext({
				messages: [{ role: "user", content: "HANG_FOREVER", timestamp: 1 }],
			});
			const stream = coord.streamSimple(TEST_MODEL, ctx, {
				sessionId: "pi-sess-esc",
				signal: ac.signal,
			});

			// 确定性等待首个思考分片到达（证明请求已真正进入 mock-agy 挂起态，消除云端慢机器固定 sleep 竞态）
			let t0 = 0;
			for await (const ev of stream) {
				if (ev.type === "thinking_delta") {
					t0 = Date.now();
					ac.abort();
					break;
				}
			}
			const abortedMsg = await stream.result();
			const elapsed = Date.now() - t0;

			assert.equal(abortedMsg.stopReason, "aborted");
			assert.ok(elapsed < 50, `Esc 中断耗时应小于 50ms，实际耗时 ${elapsed}ms`);
		} finally {
			await coord.dispose();
			fs.rmSync(tmpRoot, { recursive: true, force: true });
		}
	});

	it("运行中插入用户消息 (Steering) 不中断当前多步任务、未观测缓存前不伪造命中且后续追问正常吐字", async () => {
		const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-e2e-steer-"));
		const binPath = writeMockAgyExecutable(tmpRoot);
		const cfg: BridgeConfig = {
			...DEFAULT_BRIDGE_CONFIG,
			toolMode: "pi-tools",
			agyBin: binPath,
			geminiDir: path.join(tmpRoot, ".gemini"),
		};

		const pm = new AcpProcessManager();
		const broker = new AgyTurnMirrorBroker();
		const coord = new TurnCoordinator(createStubPiApi(), pm, broker, cfg);

		try {
			const tools = [
				{
					name: "read",
					description: "Read file",
					parameters: {
						type: "object",
						properties: { path: { type: "string" } },
						required: ["path"],
					},
				},
			];

			// Step 1：触发多步读取任务，返回第 1 个工具调用 a.ts
			const u0 = { role: "user" as const, content: "MULTI_STEP_WITH_STEER", timestamp: 1 };
			const ctx1 = normalizeContext({ systemPrompt: "You are Pi.", tools, messages: [u0] });
			const msg1 = await coord.streamSimple(TEST_MODEL, ctx1, { sessionId: "pi-sess-steer" }).result();
			assert.equal(msg1.stopReason, "toolUse");
			const tc1 = msg1.content.find((c): c is ToolCall => c.type === "toolCall")!;
			assert.equal(tc1.arguments.path, "a.ts");

			// Step 2：在 a.ts 工具结果之后夹带用户在运行中按 Enter 发送的转向消息
			const tr1 = {
				role: "toolResult" as const,
				toolCallId: tc1.id,
				toolName: "read",
				content: [{ type: "text" as const, text: "export const a = 1;" }],
				isError: false,
				timestamp: 2,
			};
			const uSteer = {
				role: "user" as const,
				content: "顺便检查缓存显示",
				timestamp: 3,
			};
			const ctx2 = normalizeContext({
				systemPrompt: "You are Pi.",
				tools,
				messages: [u0, msg1, tr1, uSteer],
			});
			const msg2 = await coord.streamSimple(TEST_MODEL, ctx2, { sessionId: "pi-sess-steer" }).result();

			// 关键断言 1：原任务绝不提前终止，继续产出第 2 步工具调用 b.ts！
			assert.equal(msg2.stopReason, "toolUse");
			const tc2 = msg2.content.find((c): c is ToolCall => c.type === "toolCall")!;
			assert.equal(tc2.arguments.path, "b.ts");
			// 关键断言 2：在无 SQLite 库且本会话尚未观测到任何上游缓存信号前，绝不硬编码伪造 85% 假缓存命中
			assert.equal(
				msg2.usage.cacheRead,
				0,
				`未观测到任何上游缓存信号时不应伪造 cacheRead，实际为 ${msg2.usage.cacheRead}`,
			);

			// Step 3：完成 b.ts 工具执行，收口整轮输出（包含原任务结果与运行中消息响应）
			const tr2 = {
				role: "toolResult" as const,
				toolCallId: tc2.id,
				toolName: "read",
				content: [{ type: "text" as const, text: "export const b = 2;" }],
				isError: false,
				timestamp: 4,
			};
			const ctx3 = normalizeContext({
				systemPrompt: "You are Pi.",
				tools,
				messages: [u0, msg1, tr1, uSteer, msg2, tr2],
			});
			const msg3 = await coord.streamSimple(TEST_MODEL, ctx3, { sessionId: "pi-sess-steer" }).result();
			assert.equal(msg3.stopReason, "stop");
			const text3 = msg3.content
				.filter((c) => c.type === "text")
				.map((c) => c.text)
				.join("");
			assert.equal(text3, "Both done! A=export const a = 1; B=export const b = 2;\n\nSteerAnswered=true");

			// Step 4：继续发送下一条普通用户消息，验证复用同一会话且正常流式吐字（绝不挂死）
			const uFollow = {
				role: "user" as const,
				content: "FOLLOWUP_MSG:下一条指令",
				timestamp: 5,
			};
			const ctx4 = normalizeContext({
				systemPrompt: "You are Pi.",
				tools,
				messages: [u0, msg1, tr1, uSteer, msg2, tr2, msg3, uFollow],
			});
			const msg4 = await coord.streamSimple(TEST_MODEL, ctx4, { sessionId: "pi-sess-steer" }).result();
			assert.equal(msg4.stopReason, "stop");
			const text4 = msg4.content
				.filter((c) => c.type === "text")
				.map((c) => c.text)
				.join("");
			assert.equal(text4, "Echo -> FOLLOWUP_MSG:下一条指令");
			assert.equal(msg4.responseId, msg1.responseId);
		} finally {
			await coord.dispose();
			fs.rmSync(tmpRoot, { recursive: true, force: true });
		}
	});

	it("后端主动取消主请求时结束为 aborted，ACP 回退记为 499，随后仍可续聊", async () => {
		const root = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-backend-cancelled-"));
		const config = { ...DEFAULT_BRIDGE_CONFIG, agyBin: writeMockAgyExecutable(root), geminiDir: path.join(root, ".gemini") };
		const coordinator = new TurnCoordinator(createStubPiApi(), new AcpProcessManager(), new AgyTurnMirrorBroker(), config);
		const sessionId = "backend-cancelled";
		try {
			const user = { role: "user" as const, content: "AGY_STOP_CANCELLED", timestamp: 1 };
			const responses: number[] = [];
			const cancelled = await coordinator.streamSimple(TEST_MODEL, normalizeContext({ messages: [user] }), {
				sessionId,
				onResponse: ({ status }) => { responses.push(status); },
			}).result();
			assert.equal(cancelled.stopReason, "aborted");
			assert.deepEqual(responses, [200, 499]);

			const next = await coordinator.streamSimple(TEST_MODEL, normalizeContext({ messages: [
				user, cancelled, { role: "user", content: "FOLLOWUP_MSG:继续", timestamp: 2 },
			] }), { sessionId }).result();
			assert.equal(next.stopReason, "stop");
			assert.equal(next.responseId, cancelled.responseId);
			assert.equal(next.content.find(block => block.type === "text")?.text, "Echo -> FOLLOWUP_MSG:继续");
		} finally {
			await coordinator.dispose();
			fs.rmSync(root, { recursive: true, force: true });
		}
	});

	it("首条重放提示发送前被取消，续聊仍重放历史", async () => {
		const root = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-cancel-before-replay-"));
		const config = { ...DEFAULT_BRIDGE_CONFIG, agyBin: writeMockAgyExecutable(root), geminiDir: path.join(root, ".gemini") };
		const coordinator = new TurnCoordinator(createStubPiApi(), new AcpProcessManager(), new AgyTurnMirrorBroker(), config);
		const sessionId = "cancel-before-replay";
		try {
			const firstUser = { role: "user" as const, content: "FOLLOWUP_MSG:历史中的内容", timestamp: 1 };
			const first = await coordinator.streamSimple(TEST_MODEL, normalizeContext({ messages: [firstUser] }), { sessionId }).result();
			assert.equal(first.stopReason, "stop");
			await coordinator.invalidatePiSession(sessionId);

			const interrupted = { role: "user" as const, content: "FOLLOWUP_MSG:取消这次发送", timestamp: 2 };
			const cancel = new AbortController();
			const cancelledContents = [firstUser, first, interrupted];
			let cancelledPayload: unknown;
			const accepted: number[] = [];
			const aborted = await coordinator.streamSimple(TEST_MODEL, normalizeContext({ messages: cancelledContents }), {
				sessionId,
				signal: cancel.signal,
				onPayload: payload => {
					cancelledPayload = payload;
					cancel.abort();
				},
				onResponse: ({ status }) => { accepted.push(status); },
			}).result();
			assert.equal(aborted.stopReason, "aborted");
			assert.match(JSON.stringify(cancelledPayload), /历史中的内容/);
			assert.deepEqual(accepted, [], "取消发生在首条 ACP prompt 发送前");

			let replay: unknown;
			const next = await coordinator.streamSimple(TEST_MODEL, normalizeContext({ messages: [
				...cancelledContents, aborted, { role: "user", content: "FOLLOWUP_MSG:继续新问题", timestamp: 3 },
			] }), { sessionId, onPayload: payload => { replay = payload; } }).result();
			assert.equal(next.stopReason, "stop");
			assert.match(JSON.stringify(replay), /历史中的内容/);
			assert.match(JSON.stringify(replay), /继续新问题/);
		} finally {
			await coordinator.dispose();
			fs.rmSync(root, { recursive: true, force: true });
		}
	});

	it("按下 Esc 取消运行中轮次后立即发送新消息仍能正常流式输出（不卡死）", async () => {
		const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-e2e-cancel-next-"));
		const binPath = writeMockAgyExecutable(tmpRoot);
		const cfg: BridgeConfig = {
			...DEFAULT_BRIDGE_CONFIG,
			toolMode: "pi-tools",
			agyBin: binPath,
			geminiDir: path.join(tmpRoot, ".gemini"),
		};

		const pm = new AcpProcessManager();
		const broker = new AgyTurnMirrorBroker();
		const coord = new TurnCoordinator(createStubPiApi(), pm, broker, cfg);

		try {
			const ac = new AbortController();
			const u1 = { role: "user" as const, content: "CANCEL_RESPONSIVE", timestamp: 1 };
			const ctx1 = normalizeContext({ messages: [u1] });
			const stream1 = coord.streamSimple(TEST_MODEL, ctx1, {
				sessionId: "pi-sess-cancel-next",
				signal: ac.signal,
			});

			for await (const ev of stream1) {
				if (ev.type === "text_delta") {
					ac.abort();
					break;
				}
			}
			const abortedMsg = await stream1.result();
			assert.equal(abortedMsg.stopReason, "aborted");

			// 模拟 Pi 在 turn_end 记录完结快照后用户立即发送下一条消息
			await coord.persistTurnAnchor([u1, abortedMsg], "pi-sess-cancel-next");

			const u2 = { role: "user" as const, content: "FOLLOWUP_MSG:取消后立刻重发", timestamp: 2 };
			const ctx2 = normalizeContext({ messages: [u1, abortedMsg, u2] });
			const msg2 = await coord
				.streamSimple(TEST_MODEL, ctx2, { sessionId: "pi-sess-cancel-next" })
				.result();
			assert.equal(msg2.stopReason, "stop");
			const text2 = msg2.content
				.filter((c) => c.type === "text")
				.map((c) => c.text)
				.join("");
			assert.equal(text2, "Echo -> FOLLOWUP_MSG:取消后立刻重发");
			// 中断后立即重发必须复用原热缓存会话，绝不重建丢缓存
			assert.equal(msg2.responseId, abortedMsg.responseId);
		} finally {
			await coord.dispose();
			fs.rmSync(tmpRoot, { recursive: true, force: true });
		}
	});

	it("同次生成拆分多工具不重复累加 cacheRead、末步不倒灌累计 output 余量且 aborted 轮次绝不写入损坏锚点", async () => {
		const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-e2e-telemetry-"));
		const binPath = writeMockAgyExecutable(tmpRoot);
		const cfg: BridgeConfig = {
			...DEFAULT_BRIDGE_CONFIG,
			toolMode: "pi-tools",
			agyBin: binPath,
			geminiDir: path.join(tmpRoot, ".gemini"),
		};

		const appendedEntries: Array<{ type: string; data: unknown }> = [];
		const trackingPi = {
			appendEntry(type: string, data: unknown) {
				appendedEntries.push({ type, data });
			},
			getSessionName() {
				return undefined;
			},
			setSessionName() {},
		} as unknown as ExtensionAPI;

		const pm = new AcpProcessManager();
		const broker = new AgyTurnMirrorBroker();
		const coord = new TurnCoordinator(trackingPi, pm, broker, cfg);

		try {
			const tools = [
				{
					name: "read",
					description: "Read file",
					parameters: {
						type: "object",
						properties: { path: { type: "string" } },
						required: ["path"],
					},
				},
			];

			const u1 = { role: "user" as const, content: "SAME_GEN_DUAL_SEQ_TOOLS", timestamp: 1 };
			const step1 = await coord
				.streamSimple(TEST_MODEL, normalizeContext({ tools, messages: [u1] }), {
					sessionId: "pi-sess-tel",
				})
				.result();
			const tc1 = step1.content.find((c): c is ToolCall => c.type === "toolCall")!;
			assert.equal(step1.usage.totalTokens, 50000);

			const tr1 = {
				role: "toolResult" as const,
				toolCallId: tc1.id,
				toolName: "read",
				content: [{ type: "text" as const, text: "file-1" }],
				isError: false,
				timestamp: 2,
			};
			const step2 = await coord
				.streamSimple(TEST_MODEL, normalizeContext({ tools, messages: [u1, step1, tr1] }), {
					sessionId: "pi-sess-tel",
				})
				.result();
			const tc2 = step2.content.find((c): c is ToolCall => c.type === "toolCall")!;
			// 同一次生成拆出的第 2 个工具调用必须返回全零 Usage，杜绝 2x/3x cacheRead 虚高
			assert.equal(step2.usage.totalTokens, 0);
			assert.equal(step2.usage.cacheRead, 0);

			const tr2 = {
				role: "toolResult" as const,
				toolCallId: tc2.id,
				toolName: "read",
				content: [{ type: "text" as const, text: "file-2" }],
				isError: false,
				timestamp: 3,
			};
			const step3 = await coord
				.streamSimple(
					TEST_MODEL,
					normalizeContext({ tools, messages: [u1, step1, tr1, step2, tr2] }),
					{ sessionId: "pi-sess-tel" },
				)
				.result();
			assert.equal(step3.stopReason, "stop");
			// 末步绝不把整轮累计 outputTokens (8000) 倒灌进仅十余字符的最终回复，且总窗口严格等于 54000
			assert.ok(step3.usage.output < 100, `末步 output 不应倒灌累计余量，实际为 ${step3.usage.output}`);
			assert.equal(step3.usage.totalTokens, 54000);

			// 正常完结轮次可写入 1 条锚点
			await coord.persistTurnAnchor([u1, step1, tr1, step2, tr2, step3], "pi-sess-tel");
			assert.equal(appendedEntries.length, 1);

			// 按下 Esc 产生的 aborted 消息传入 persistTurnAnchor 时必须严格拦截，绝不追加损坏锚点
			const fakeAborted = { ...step3, stopReason: "aborted" as const };
			await coord.persistTurnAnchor([u1, step1, tr1, step2, tr2, step3, fakeAborted], "pi-sess-tel");
			assert.equal(appendedEntries.length, 1);

			// 验证在已建立缓存命中率记录后的第 2 轮中，同次生成拆分多工具时每一步均具备有效正提示词与稳定命中率（绝不变为 0 触发 UI 隐藏闪烁）
			const uWarm = { role: "user" as const, content: "SAME_GEN_DUAL_SEQ_TOOLS", timestamp: 4 };
			const wStep1 = await coord
				.streamSimple(
					TEST_MODEL,
					normalizeContext({ tools, messages: [u1, step1, tr1, step2, tr2, step3, uWarm] }),
					{ sessionId: "pi-sess-tel" },
				)
				.result();
			const wTc1 = wStep1.content.find((c): c is ToolCall => c.type === "toolCall")!;
			const wPrompt1 = wStep1.usage.input + wStep1.usage.cacheRead;
			assert.ok(wPrompt1 > 0 && wStep1.usage.cacheRead > 0);

			const wTr1 = {
				role: "toolResult" as const,
				toolCallId: wTc1.id,
				toolName: "read",
				content: [{ type: "text" as const, text: "warm-1" }],
				isError: false,
				timestamp: 5,
			};
			const wStep2 = await coord
				.streamSimple(
					TEST_MODEL,
					normalizeContext({
						tools,
						messages: [u1, step1, tr1, step2, tr2, step3, uWarm, wStep1, wTr1],
					}),
					{ sessionId: "pi-sess-tel" },
				)
				.result();
			const wTc2 = wStep2.content.find((c): c is ToolCall => c.type === "toolCall")!;
			const wPrompt2 = wStep2.usage.input + wStep2.usage.cacheRead;
			// 第 2 个拆分步既不重复累加 50000 窗口（<= 100），又保持 promptTokens > 0 且命中率与上一轮一致（约 96%）
			assert.ok(wPrompt2 > 0 && wPrompt2 <= 100);
			assert.ok(wStep2.usage.cacheRead >= 90);
			assert.equal(wStep2.usage.totalTokens, 50000);

			const wTr2 = {
				role: "toolResult" as const,
				toolCallId: wTc2.id,
				toolName: "read",
				content: [{ type: "text" as const, text: "warm-2" }],
				isError: false,
				timestamp: 6,
			};
			const wStep3 = await coord
				.streamSimple(
					TEST_MODEL,
					normalizeContext({
						tools,
						messages: [u1, step1, tr1, step2, tr2, step3, uWarm, wStep1, wTr1, wStep2, wTr2],
					}),
					{ sessionId: "pi-sess-tel" },
				)
				.result();
			assert.equal(wStep3.stopReason, "stop");

			// 验证存在本地 SQLite steps 表时，单次生成内含 2 个顺序工具按整数守恒分摊：两步均显示 95.7% 命中率且总和 100% 精确守恒
			const agyId = step1.responseId!;
			const convDir = path.join(cfg.geminiDir, "antigravity-cli", "conversations");
			fs.mkdirSync(convDir, { recursive: true });
			const dbPath = path.join(convDir, `${agyId}.db`);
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
			const f9Inner = Buffer.from([
				(2 << 3) | 0, ...encodeVarint(6000),   // inputTokens = 6000
				(3 << 3) | 0, ...encodeVarint(400),    // outputTokens = 400
				(5 << 3) | 0, ...encodeVarint(134000), // cacheReadTokens = 134000 (95.7%)
				(9 << 3) | 0, ...encodeVarint(150),    // thoughtTokens = 150
			]);
			const metaBlob = Buffer.from([(9 << 3) | 2, ...encodeVarint(f9Inner.length), ...f9Inner]);
			const tcSub = Buffer.from([(7 << 3) | 2, 2, 0x08, 0x01]);
			const f20Inner = Buffer.concat([tcSub, tcSub]); // plannedToolCalls = 2
			const payloadBlob = Buffer.from([
				...encodeVarint((20 << 3) | 2),
				...encodeVarint(f20Inner.length),
				...f20Inner,
			]);

			const db = new DatabaseSync(dbPath);
			db.exec("CREATE TABLE steps (idx integer PRIMARY KEY, step_type integer NOT NULL, status integer NOT NULL, step_payload blob, metadata blob);");
			db.prepare("INSERT INTO steps VALUES (10, 15, 3, ?, ?)").run(payloadBlob, metaBlob);
			db.close();

			const uSql = { role: "user" as const, content: "SAME_GEN_DUAL_SEQ_TOOLS", timestamp: 7 };
			const historyBeforeSql = [u1, step1, tr1, step2, tr2, step3, uWarm, wStep1, wTr1, wStep2, wTr2, wStep3];
			const sqlS1 = await coord
				.streamSimple(TEST_MODEL, normalizeContext({ tools, messages: [...historyBeforeSql, uSql] }), {
					sessionId: "pi-sess-tel",
				})
				.result();
			const sqlTc1 = sqlS1.content.find((c): c is ToolCall => c.type === "toolCall")!;
			const sqlTr1 = {
				role: "toolResult" as const,
				toolCallId: sqlTc1.id,
				toolName: "read",
				content: [{ type: "text" as const, text: "sql-1" }],
				isError: false,
				timestamp: 8,
			};
			const sqlS2 = await coord
				.streamSimple(
					TEST_MODEL,
					normalizeContext({ tools, messages: [...historyBeforeSql, uSql, sqlS1, sqlTr1] }),
					{ sessionId: "pi-sess-tel" },
				)
				.result();
			const sqlTc2 = sqlS2.content.find((c): c is ToolCall => c.type === "toolCall")!;

			// 第 1 步与第 2 步各自均具备正提示词与约 95.7% 命中率（绝不为 0），且两步整数之和 100% 精确等于 (6000, 134000, 400)！
			const rate1 = (sqlS1.usage.cacheRead / (sqlS1.usage.input + sqlS1.usage.cacheRead)) * 100;
			const rate2 = (sqlS2.usage.cacheRead / (sqlS2.usage.input + sqlS2.usage.cacheRead)) * 100;
			assert.ok(Math.abs(rate1 - 95.7) < 0.2, `第 1 步命中率应约为 95.7%，实际 ${rate1}`);
			assert.ok(Math.abs(rate2 - 95.7) < 0.2, `第 2 步命中率应约为 95.7%，实际 ${rate2}`);
			assert.equal(sqlS1.usage.input + sqlS2.usage.input, 6000);
			assert.equal(sqlS1.usage.cacheRead + sqlS2.usage.cacheRead, 134000);
			assert.equal(sqlS1.usage.output + sqlS2.usage.output, 400);

			const sqlTr2 = {
				role: "toolResult" as const,
				toolCallId: sqlTc2.id,
				toolName: "read",
				content: [{ type: "text" as const, text: "sql-2" }],
				isError: false,
				timestamp: 9,
			};
			const sqlS3 = await coord
				.streamSimple(
					TEST_MODEL,
					normalizeContext({
						tools,
						messages: [...historyBeforeSql, uSql, sqlS1, sqlTr1, sqlS2, sqlTr2],
					}),
					{ sessionId: "pi-sess-tel" },
				)
				.result();
			assert.equal(sqlS3.stopReason, "stop");
			// 即使末步 SQLite WAL 未落盘新 step_type=15，也不能将末步归零导致缓存命中率消失
			const finalPromptTokens = sqlS3.usage.input + sqlS3.usage.cacheRead + sqlS3.usage.cacheWrite;
			assert.ok(finalPromptTokens > 0, "末步提示词不应归零导致状态栏缓存命中率消失");
			assert.ok(sqlS3.usage.output > 0, "末步输出 Token 不应归零");
			assert.ok(
				sqlS1.usage.reasoning === undefined || sqlS1.usage.output >= sqlS1.usage.reasoning,
				"切片后必须严格维持 output >= reasoning",
			);
		} finally {
			await coord.dispose();
			fs.rmSync(tmpRoot, { recursive: true, force: true });
		}
	});

	it("轮次中修改 AGENTS.md 不触发死锁强杀、无 SSE 下动态工具经 session/resume 原地重载、hybrid 原生工具含 pi_tools 路径不误判", async () => {
		const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-e2e-resilience-"));
		const binPath = writeMockAgyExecutable(tmpRoot);
		const agentsMdPath = path.join(tmpRoot, "AGENTS.md");
		fs.writeFileSync(agentsMdPath, "# Rule v1\nInitial workspace rule.\n");

		const cfg: BridgeConfig = {
			...DEFAULT_BRIDGE_CONFIG,
			toolMode: "pi-tools",
			agyBin: binPath,
			geminiDir: path.join(tmpRoot, ".gemini"),
		};

		const pm = new AcpProcessManager();
		const broker = new AgyTurnMirrorBroker();
		const coord = new TurnCoordinator(createStubPiApi(), pm, broker, cfg);

		try {
			const tools = [
				{
					name: "read",
					description: "Read file",
					parameters: {
						type: "object",
						properties: { path: { type: "string" } },
						required: ["path"],
					},
				},
				{
					name: "tool_search",
					description: "Search deferred tools",
					parameters: {
						type: "object",
						properties: { query: { type: "string" } },
						required: ["query"],
					},
				},
			];

			const sysWithRule = {
				role: "system" as const,
				content: "",
				sections: {
					project_context: `<project_context><project_instructions path="${agentsMdPath}"># Rule v1</project_instructions></project_context>`,
				},
				tools,
				timestamp: 1,
			};

			// 场景 1：工具执行期间磁盘上的 AGENTS.md 被修改导致 mountDigest 变化，活跃轮次仍须无缝完成绝不死锁强杀
			const uEdit = { role: "user" as const, content: "Read package.json", timestamp: 2 };
			const ctxEdit1 = normalizeContext({ tools, messages: [uEdit] });
			if (ctxEdit1.messages[0]?.role === "system") {
				ctxEdit1.messages[0].sections = sysWithRule.sections;
			}
			const step1 = await coord
				.streamSimple(TEST_MODEL, ctxEdit1, { sessionId: "pi-sess-agents" })
				.result();
			assert.equal(step1.stopReason, "toolUse");
			const tc1 = step1.content.find((c): c is ToolCall => c.type === "toolCall")!;

			// 模拟工具执行期间磁盘 AGENTS.md 发生变化
			fs.writeFileSync(agentsMdPath, "# Rule v2\nUpdated mid-turn!\n");

			const tr1 = {
				role: "toolResult" as const,
				toolCallId: tc1.id,
				toolName: "read",
				content: [{ type: "text" as const, text: '{"name":"updated"}' }],
				isError: false,
				timestamp: 3,
			};
			const ctxEdit2 = normalizeContext({ tools, messages: [uEdit, step1, tr1] });
			if (ctxEdit2.messages[0]?.role === "system") {
				ctxEdit2.messages[0].sections = sysWithRule.sections;
			}
			const step2 = await coord
				.streamSimple(TEST_MODEL, ctxEdit2, { sessionId: "pi-sess-agents" })
				.result();
			assert.equal(step2.stopReason, "stop");
			assert.equal(step2.responseId, step1.responseId);
			const text2 = step2.content
				.filter((c) => c.type === "text")
				.map((c) => c.text)
				.join("");
			assert.ok(text2.includes('{"name":"updated"}'));

			// 场景 2：默认 processPerSession: true（无 SSE 客户端）下，tool_search 解锁新工具后原地 close + session/resume 重拉 tools/list
			const convDir = path.join(cfg.geminiDir, "antigravity-cli", "conversations");
			fs.mkdirSync(convDir, { recursive: true });
			const unlockStart = await coord
				.streamSimple(
					TEST_MODEL,
					normalizeContext({
						tools,
						messages: [{ role: "user", content: "TRIGGER_TOOL_SEARCH_UNLOCK", timestamp: 10 }],
					}),
					{ sessionId: "pi-sess-unlock" },
				)
				.result();
			assert.equal(unlockStart.stopReason, "toolUse");
			const tsCall = unlockStart.content.find((c): c is ToolCall => c.type === "toolCall")!;
			const unlockAgyId = unlockStart.responseId!;
			// 创建本地占位 .db 模拟真实 agy 会话库以触发 session/resume 原地刷新路径
			const unlockDb = new DatabaseSync(path.join(convDir, `${unlockAgyId}.db`));
			unlockDb.exec("CREATE TABLE steps (idx integer PRIMARY KEY, step_type integer NOT NULL, status integer NOT NULL, step_payload blob, metadata blob);");
			unlockDb.prepare("INSERT INTO steps VALUES (1, 132, 3, X'01', X'01')").run();
			unlockDb.close();

			const unlockedTools = [
				...tools,
				{
					name: "mcp__github__search_code",
					description: "Unlocked tool",
					parameters: { type: "object", properties: {} },
				},
			];
			const unlockDone = await coord
				.streamSimple(
					TEST_MODEL,
					normalizeContext({
						tools: unlockedTools,
						messages: [
							{ role: "user", content: "TRIGGER_TOOL_SEARCH_UNLOCK", timestamp: 10 },
							unlockStart,
							{
								role: "toolResult",
								toolCallId: tsCall.id,
								toolName: "tool_search",
								content: [{ type: "text", text: "Activated mcp__github__search_code" }],
								isError: false,
								timestamp: 11,
							},
						],
					}),
					{ sessionId: "pi-sess-unlock" },
				)
				.result();
			assert.equal(unlockDone.stopReason, "stop");
			assert.equal(unlockDone.responseId, unlockAgyId);
			const unlockText = unlockDone.content
				.filter((c) => c.type === "text")
				.map((c) => c.text)
				.join("");
			assert.ok(unlockText.includes("mcp__github__search_code"), `应重拉包含新解锁工具，实际：${unlockText}`);
			assert.ok(unlockText.includes("RESUMES=1"), `应通过原地 session/resume 重拉 tools/list，实际：${unlockText}`);

			// 场景 3：hybrid 模式下原生 read_file 读取文件名含 pi_tools 的文件，不得被误判为宿主 MCP 宣告并吞掉
			const hybridCfg: BridgeConfig = {
				...cfg,
				toolMode: "hybrid",
				bridgePiMcp: true,
			};
			const hybridPm = new AcpProcessManager();
			const hybridBroker = new AgyTurnMirrorBroker();
			const hybridMirrorTools = createAgyMirrorToolDefinitions(hybridBroker);
			const hybridCoord = new TurnCoordinator(createStubPiApi(), hybridPm, hybridBroker, hybridCfg);
			try {
				const hybridTools = [
					{
						name: "custom_ext",
						description: "Custom extension tool",
						parameters: { type: "object", properties: {} },
					},
				];
				const hStep1 = await hybridCoord
					.streamSimple(
						TEST_MODEL,
						normalizeContext({
							tools: hybridTools,
							messages: [{ role: "user", content: "HYBRID_NATIVE_PI_TOOLS_FILE", timestamp: 20 }],
						}),
						{ sessionId: "pi-sess-hybrid-name" },
					)
					.result();
				assert.equal(hStep1.stopReason, "toolUse");
				const mirrorTc = hStep1.content.find((c): c is ToolCall => c.type === "toolCall")!;
				assert.equal(mirrorTc.name, "agy_read");
				assert.equal(mirrorTc.arguments.path, "src/pi_tools_helper.ts");

				const readMirrorTool = hybridMirrorTools.find((t) => t.name === "agy_read")!;
				const mirrorRes = await readMirrorTool.execute(
					mirrorTc.id,
					mirrorTc.arguments,
					undefined,
					undefined,
					{ hasUI: false } as never,
				);
				assert.ok(
					mirrorRes.content.some((c) => c.type === "text" && c.text.includes("export const ok = true;")),
				);
			} finally {
				await hybridCoord.dispose();
			}
		} finally {
			await coord.dispose();
			fs.rmSync(tmpRoot, { recursive: true, force: true });
		}
	});

	it("缓存命中率精度闭环：0% 未命中清零基准、跨生成不混入旧切片、多行 SQLite 仅取末条、大批量切片总扣减 <=1000 及中间步 WAL 延迟重试", async () => {
		const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-e2e-cache-accuracy-"));
		const binPath = writeMockAgyExecutable(tmpRoot);
		const cfg: BridgeConfig = {
			...DEFAULT_BRIDGE_CONFIG,
			toolMode: "pi-tools",
			agyBin: binPath,
			geminiDir: path.join(tmpRoot, ".gemini"),
		};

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
		const makeStepBlobs = (
			inputTokens: number,
			cacheReadTokens: number,
			outputTokens: number,
			plannedTools: number,
		) => {
			const f9 = Buffer.from([
				(2 << 3) | 0, ...encodeVarint(inputTokens),
				(3 << 3) | 0, ...encodeVarint(outputTokens),
				(5 << 3) | 0, ...encodeVarint(cacheReadTokens),
			]);
			const meta = Buffer.from([(9 << 3) | 2, ...encodeVarint(f9.length), ...f9]);
			const tcSub = Buffer.from([(7 << 3) | 2, 2, 0x08, 0x01]);
			const f20 = Buffer.concat(Array.from({ length: plannedTools }, () => tcSub));
			const payload = Buffer.from([
				...encodeVarint((20 << 3) | 2),
				...encodeVarint(f20.length),
				...f20,
			]);
			return { payload, meta };
		};

		const pm = new AcpProcessManager();
		const broker = new AgyTurnMirrorBroker();
		const coord = new TurnCoordinator(createStubPiApi(), pm, broker, cfg);

		try {
			const tools = [
				{
					name: "read",
					description: "Read file",
					parameters: {
						type: "object",
						properties: { path: { type: "string" } },
						required: ["path"],
					},
				},
			];
			const mkTr = (tc: ToolCall, text: string, ts: number) => ({
				role: "toolResult" as const,
				toolCallId: tc.id,
				toolName: "read",
				content: [{ type: "text" as const, text }],
				isError: false,
				timestamp: ts,
			});

			// 先建立会话以获取 agySessionId，并初始化 SQLite steps 表
			const uInit = { role: "user" as const, content: "FOLLOWUP_MSG:init", timestamp: 1 };
			const initMsg = await coord
				.streamSimple(TEST_MODEL, normalizeContext({ tools, messages: [uInit] }), {
					sessionId: "pi-sess-cache-acc",
				})
				.result();
			const agyId = initMsg.responseId!;
			const convDir = path.join(cfg.geminiDir, "antigravity-cli", "conversations");
			fs.mkdirSync(convDir, { recursive: true });
			const dbPath = path.join(convDir, `${agyId}.db`);
			const initDb = new DatabaseSync(dbPath);
			initDb.exec(
				"CREATE TABLE steps (idx integer PRIMARY KEY, step_type integer NOT NULL, status integer NOT NULL, step_payload blob, metadata blob);",
			);
			initDb.close();

			const insertGen = (
				idx: number,
				inTok: number,
				crTok: number,
				outTok: number,
				plannedTools: number,
			) => {
				const { payload, meta } = makeStepBlobs(inTok, crTok, outTok, plannedTools);
				const db = new DatabaseSync(dbPath);
				db.prepare("INSERT OR REPLACE INTO steps VALUES (?, 15, 3, ?, ?)").run(idx, payload, meta);
				db.close();
			};

			// 场景 1：98% 命中后发生真实 0% 缓存失效，且末步 WAL 缺失而 acpUsage 汇报整轮 95% 累计均值 -> 末步不得伪造 98% 或 95%，必须保持 0%
			insertGen(10, 2000, 98000, 300, 1);
			const hist: Array<any> = [uInit, initMsg];
			const u1 = { role: "user" as const, content: "SEQ_TOOLS:2", timestamp: 2 };
			hist.push(u1);
			const s1 = await coord
				.streamSimple(TEST_MODEL, normalizeContext({ tools, messages: hist }), {
					sessionId: "pi-sess-cache-acc",
				})
				.result();
			assert.equal(s1.usage.input, 2000);
			assert.equal(s1.usage.cacheRead, 98000);
			const tc1 = s1.content.find((c): c is ToolCall => c.type === "toolCall")!;
			hist.push(s1, mkTr(tc1, "r1", 3));

			// 写入真实 0% 缓存未命中记录（idx=20）
			insertGen(20, 100000, 0, 250, 1);
			const s2 = await coord
				.streamSimple(TEST_MODEL, normalizeContext({ tools, messages: hist }), {
					sessionId: "pi-sess-cache-acc",
				})
				.result();
			assert.equal(s2.usage.input, 100000);
			assert.equal(s2.usage.cacheRead, 0);
			const tc2 = s2.content.find((c): c is ToolCall => c.type === "toolCall")!;
			hist.push(s2, mkTr(tc2, "r2", 4));

			// 末步故意不写入新 SQLite 行（模拟 WAL 延迟），而 mock 的 acpUsage 汇报整轮累计 95% 命中；
			// 必须严格维持上一步刚观测到的 0% 基准，绝不回弹成 98% 或整轮均值 95%！
			const s3 = await coord
				.streamSimple(TEST_MODEL, normalizeContext({ tools, messages: hist }), {
					sessionId: "pi-sess-cache-acc",
				})
				.result();
			assert.equal(s3.stopReason, "stop");
			assert.equal(s3.usage.cacheRead, 0, `真实 0% 未命中后末步回退不得伪造 cacheRead，实际为 ${s3.usage.cacheRead}`);
			hist.push(s3);

			// 场景 2：上一生成残留 pendingGenSlicePool（planned=4 但仅执行 1 个工具后进入新生成），新生成 0% 未命中绝不混入旧切片 cacheRead
			insertGen(30, 2000, 98000, 300, 4);
			const u2 = { role: "user" as const, content: "SEQ_TOOLS:2", timestamp: 5 };
			hist.push(u2);
			const gA1 = await coord
				.streamSimple(TEST_MODEL, normalizeContext({ tools, messages: hist }), {
					sessionId: "pi-sess-cache-acc",
				})
				.result();
			const gATc1 = gA1.content.find((c): c is ToolCall => c.type === "toolCall")!;
			hist.push(gA1, mkTr(gATc1, "ga1", 6));

			// 在第 2 个工具到达前已有新生成 B（0% 未命中）落盘，旧生成 A 剩余 3 个切片不得混入生成 B
			insertGen(40, 10000, 0, 180, 1);
			const gB1 = await coord
				.streamSimple(TEST_MODEL, normalizeContext({ tools, messages: hist }), {
					sessionId: "pi-sess-cache-acc",
				})
				.result();
			assert.equal(gB1.usage.input, 10000);
			assert.equal(gB1.usage.cacheRead, 0, "新生成 0% 未命中绝不能混入旧生成残留切片的 cacheRead");
			const gBTc1 = gB1.content.find((c): c is ToolCall => c.type === "toolCall")!;
			hist.push(gB1, mkTr(gBTc1, "gb1", 7));

			// 场景 3：同时存在 2 条未消费 SQLite 生成（idx=50 0% + idx=60 96%），必须仅汇报末条 idx=60 的纯净命中率与输出，不混合求平均
			insertGen(50, 50000, 0, 500, 0);
			insertGen(60, 2000, 48000, 120, 0);
			const gFinal = await coord
				.streamSimple(TEST_MODEL, normalizeContext({ tools, messages: hist }), {
					sessionId: "pi-sess-cache-acc",
				})
				.result();
			assert.equal(gFinal.stopReason, "stop");
			assert.equal(gFinal.usage.input, 2000);
			assert.equal(gFinal.usage.cacheRead, 48000);
			assert.equal(gFinal.usage.output, 120);
			hist.push(gFinal);

			// 场景 4：大批量 5 工具单次生成，全部预留切片总扣减 <= 1000（低于 Pi cache-stats 1024 噪声门限）且 5 步之和 100% 守恒
			insertGen(70, 4000, 96000, 500, 5);
			const u5 = { role: "user" as const, content: "SEQ_TOOLS:5", timestamp: 8 };
			hist.push(u5);
			let sumIn = 0;
			let sumCr = 0;
			let sumOut = 0;
			for (let i = 1; i <= 5; i++) {
				const stepMsg = await coord
					.streamSimple(TEST_MODEL, normalizeContext({ tools, messages: hist }), {
						sessionId: "pi-sess-cache-acc",
					})
					.result();
				assert.equal(stepMsg.stopReason, "toolUse");
				const p = stepMsg.usage.input + stepMsg.usage.cacheRead;
				if (i === 1) {
					assert.ok(p >= 99000, `第 1 步总扣减应 <= 1000，实际第 1 步 prompt=${p}`);
				} else {
					assert.ok(p > 0 && p <= 1000, `第 ${i} 个切片应保持在 (0, 1000]，实际 ${p}`);
				}
				const rate = (stepMsg.usage.cacheRead / p) * 100;
				assert.ok(Math.abs(rate - 96.0) < 0.6, `第 ${i} 步命中率应接近 96.0%，实际 ${rate}`);
				sumIn += stepMsg.usage.input;
				sumCr += stepMsg.usage.cacheRead;
				sumOut += stepMsg.usage.output;
				const tc = stepMsg.content.find((c): c is ToolCall => c.type === "toolCall")!;
				hist.push(stepMsg, mkTr(tc, `batch-${i}`, 8 + i));
			}
			assert.equal(sumIn, 4000);
			assert.equal(sumCr, 96000);
			assert.equal(sumOut, 500);
			insertGen(75, 1000, 99000, 80, 0);
			const u5End = await coord
				.streamSimple(TEST_MODEL, normalizeContext({ tools, messages: hist }), {
					sessionId: "pi-sess-cache-acc",
				})
				.result();
			assert.equal(u5End.stopReason, "stop");
			hist.push(u5End);

			// 场景 5：中间步 SQLite WAL 延迟 10ms 才落盘（idx=99），buildIntermediateStepUsage 必须通过短重试精准捕获
			const uWal = { role: "user" as const, content: "DELAYED_WAL_TOOL", timestamp: 20 };
			hist.push(uWal);
			const walStep = await coord
				.streamSimple(TEST_MODEL, normalizeContext({ tools, messages: hist }), {
					sessionId: "pi-sess-cache-acc",
				})
				.result();
			assert.equal(walStep.stopReason, "toolUse");
			assert.equal(walStep.usage.input, 3000);
			assert.equal(walStep.usage.cacheRead, 97000);
			assert.equal(walStep.usage.output, 220);
			const walTc = walStep.content.find((c): c is ToolCall => c.type === "toolCall")!;
			hist.push(walStep, mkTr(walTc, "wal-res", 21));
			const walEnd = await coord
				.streamSimple(TEST_MODEL, normalizeContext({ tools, messages: hist }), {
					sessionId: "pi-sess-cache-acc",
				})
				.result();
			assert.equal(walEnd.stopReason, "stop");
		} finally {
			await coord.dispose();
			fs.rmSync(tmpRoot, { recursive: true, force: true });
		}
	});

	it("适配 pi-traffic-optimization 端到端：图片压缩零断连、批量 GC 在空闲边界按需重建瘦身会话、冷却期复用热缓存且关闭优化后还原完整上下文", async () => {
		const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-e2e-traffic-opt-"));
		const binPath = writeMockAgyExecutable(tmpRoot);
		const cfg: BridgeConfig = {
			...DEFAULT_BRIDGE_CONFIG,
			toolMode: "pi-tools",
			agyBin: binPath,
			geminiDir: path.join(tmpRoot, ".gemini"),
		};

		const capturedPayloads: Array<{ sessionId: string; prompt: Array<{ type: string; text?: string; mimeType?: string }> }> = [];
		const capturedResponseHeaders: Array<Record<string, string>> = [];
		const pm = new AcpProcessManager();
		const broker = new AgyTurnMirrorBroker();
		const coord = new TurnCoordinator(createStubPiApi(), pm, broker, cfg);

		try {
			const tools = [
				{
					name: "read",
					description: "Read file",
					parameters: {
						type: "object",
						properties: { path: { type: "string" } },
						required: ["path"],
					},
				},
				{
					name: "context_recall",
					description: "Recall archived context",
					parameters: {
						type: "object",
						properties: {
							id: { type: "string" },
							view: { anyOf: [{ const: "snapshot" }, { const: "current" }, { const: "diff" }] },
						},
					},
				},
			];
			const mkTr = (tc: ToolCall, text: string, ts: number) => ({
				role: "toolResult" as const,
				toolCallId: tc.id,
				toolName: "read",
				content: [{ type: "text" as const, text }],
				isError: false,
				timestamp: ts,
			});

			const runStep = (messages: any[]) =>
				coord
					.streamSimple(TEST_MODEL, normalizeContext({ tools, messages }), {
						sessionId: "pi-sess-topt",
						onPayload: (payload) => {
							capturedPayloads.push(payload as any);
						},
						onResponse: (response) => {
							capturedResponseHeaders.push(response.headers);
						},
					})
					.result();

			// Turn 1：发送带 PNG 图片 + 4 个顺序工具调用建立有状态会话
			const u1Raw: any = {
				role: "user",
				content: [
					{ type: "image", data: "RAW_PNG_BYTES", mimeType: "image/png" },
					{ type: "text", text: "SEQ_TOOLS:4" },
				],
				timestamp: 1,
			};
			const hist: any[] = [u1Raw];
			const toolResults: Array<{ idx: number; callId: string; rawText: string }> = [];
			for (let i = 1; i <= 4; i++) {
				const step = await runStep(hist);
				assert.equal(step.stopReason, "toolUse");
				const tc = step.content.find((c): c is ToolCall => c.type === "toolCall")!;
				const tr = mkTr(tc, `RAW_LARGE_FILE_CONTENT_${i}_${"Z".repeat(6000)}`, 1 + i);
				hist.push(step, tr);
				toolResults.push({ idx: hist.length - 1, callId: tc.id, rawText: tr.content[0].text });
			}
			const t1End = await runStep(hist);
			assert.equal(t1End.stopReason, "stop");
			const originalAgyId = t1End.responseId!;
			hist.push(t1End);
			const mcpHeaders = capturedResponseHeaders.filter(
				(h) => h["x-acp-transport"] === "acp-mcp-result",
			);
			assert.equal(mcpHeaders.length, 4, "4 次宿主 MCP 回传均应通告 x-acp-transport=acp-mcp-result");
			assert.ok(mcpHeaders.every((h) => Boolean(h["x-acp-settled-mcp-ids"])));

			// Turn 2：pi-traffic-optimization 仅压缩历史用户图片 PNG -> WebP（未触发 GC），必须复用同一原会话保热缓存
			const histCompressed = hist.map((m, idx) =>
				idx === 0
					? {
							...m,
							content: [
								{ type: "image", data: "COMPRESSED_WEBP_BYTES", mimeType: "image/webp" },
								{ type: "text", text: "SEQ_TOOLS:4" },
							],
						}
					: m,
			);
			const u2 = { role: "user", content: "FOLLOWUP_MSG:after-webp", timestamp: 10 };
			const t2End = await runStep([...histCompressed, u2]);
			assert.equal(t2End.stopReason, "stop");
			assert.equal(t2End.responseId, originalAgyId, "仅图片压缩不应拆毁热缓存会话");
			assert.equal(capturedResponseHeaders.at(-1)?.["x-acp-projection-synced"], "1");
			histCompressed.push(u2, t2End);

			// Turn 2.5：少量归档（delta=1 < 4 且低水位）复用原会话时，必须显式通告 x-acp-projection-synced=0
			const histPartialGc = histCompressed.map((m) => ({ ...m }));
			const firstTrMeta = toolResults[0];
			const h1 = "1".repeat(64);
			histPartialGc[firstTrMeta.idx] = {
				...histPartialGc[firstTrMeta.idx],
				content: [
					{
						type: "text",
						text: `[已归档 ctx://tool/${h1}]\n{"tool":"read","call":"${firstTrMeta.callId}"}\n这是历史结果。精确取回：context_recall({id:"ctx://tool/${h1}"})`,
					},
				],
			};
			const u25 = { role: "user", content: "FOLLOWUP_MSG:partial-gc", timestamp: 15 };
			const t25End = await runStep([...histPartialGc, u25]);
			assert.equal(t25End.stopReason, "stop");
			assert.equal(t25End.responseId, originalAgyId, "少量归档在低水位下应复用热缓存会话");
			assert.equal(
				capturedResponseHeaders.at(-1)?.["x-acp-projection-synced"],
				"0",
				"未瘦身复用旧会话时必须通过 x-acp-projection-synced=0 告知流量扩展跳过失真校准",
			);
			histCompressed.push(u25, t25End);

			// Turn 3：pi-traffic-optimization 触发批量 GC，将 4 条旧 toolResult 替换为紧凑 [已归档 ctx://tool/...] 占位符
			const histProjected = histCompressed.map((m) => ({ ...m }));
			for (let i = 0; i < toolResults.length; i++) {
				const trMeta = toolResults[i];
				const h = `${i + 1}`.repeat(64);
				histProjected[trMeta.idx] = {
					...histProjected[trMeta.idx],
					content: [
						{
							type: "text",
							text: `[已归档 ctx://tool/${h}]\n{"tool":"read","call":"${trMeta.callId}"}\n这是历史结果。精确取回：context_recall({id:"ctx://tool/${h}"})`,
						},
					],
				};
			}
			const u3 = { role: "user", content: "FOLLOWUP_MSG:after-gc", timestamp: 20 };
			const payloadCountBeforeGc = capturedPayloads.length;
			const t3End = await runStep([...histProjected, u3]);
			assert.equal(t3End.stopReason, "stop");
			const slimAgyId = t3End.responseId!;
			assert.notEqual(slimAgyId, originalAgyId, "批量 GC 后应重建瘦身后的新 AGY 会话以释放后端上下文");
			assert.equal(
				capturedResponseHeaders.at(-1)?.["x-acp-projection-synced"],
				"1",
				"重建瘦身新会话后应通告 x-acp-projection-synced=1 恢复校准",
			);
			// 验证重建的 FreshReplay 确实携带了 ctx:// 归档占位符，且不再携带 6KB 原始大输出
			const gcReplayText = capturedPayloads
				.slice(payloadCountBeforeGc)
				.flatMap((p) => p.prompt)
				.filter((b) => b.type === "text")
				.map((b) => b.text ?? "")
				.join("\n");
			assert.ok(gcReplayText.includes("ctx://tool/1111111111111111"));
			assert.ok(!gcReplayText.includes("RAW_LARGE_FILE_CONTENT_1_"));
			histProjected.push(u3, t3End);

			// Turn 4：GC 冷却期内投影指纹保持不变，必须继续复用瘦身会话（零重复重建、保持热缓存）
			const u4 = { role: "user", content: "FOLLOWUP_MSG:cooldown-hit", timestamp: 30 };
			const t4End = await runStep([...histProjected, u4]);
			assert.equal(t4End.stopReason, "stop");
			assert.equal(t4End.responseId, slimAgyId, "冷却期内投影未变化必须复用瘦身会话保热缓存");
			histProjected.push(u4, t4End);

			// Turn 5：用户执行 /traffic-opt 关，历史占位符全部还原为完整原始工具结果 -> 应按需重建恢复完整上下文
			const histRestored = histProjected.map((m) => ({ ...m }));
			for (const trMeta of toolResults) {
				histRestored[trMeta.idx] = {
					...histRestored[trMeta.idx],
					content: [{ type: "text", text: trMeta.rawText }],
				};
			}
			const u5 = { role: "user", content: "FOLLOWUP_MSG:traffic-opt-off", timestamp: 40 };
			const t5End = await runStep([...histRestored, u5]);
			assert.equal(t5End.stopReason, "stop");
			assert.notEqual(t5End.responseId, slimAgyId, "关闭优化恢复完整上下文后应重建会话以还原完整内容");
		} finally {
			await coord.dispose();
			fs.rmSync(tmpRoot, { recursive: true, force: true });
		}
	});

	it("超长历史与超长辅助压缩请求自动通过官方模板克隆 SQLite 多步预注入零额外调用恢复（保留 pi-bridge 规格），禁用 SQLite 时平滑降级至单步安全预算且保住末尾提问", async () => {
		const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-e2e-preload-"));
		const binPath = writeMockAgyExecutable(tmpRoot, { seedTemplateDbOnNew: true });
		const convDir = path.join(tmpRoot, ".gemini", "antigravity-cli", "conversations");
		const cfg: BridgeConfig = {
			...DEFAULT_BRIDGE_CONFIG,
			toolMode: "pi-tools",
			agyBin: binPath,
			geminiDir: path.join(tmpRoot, ".gemini"),
			enableSqliteFork: true,
		};

		const capturedPayloads: Array<{ sessionId: string; prompt: Array<{ type: string; text?: string }> }> = [];
		const pm = new AcpProcessManager();
		const broker = new AgyTurnMirrorBroker();
		const coord = new TurnCoordinator(createStubPiApi(), pm, broker, cfg);

		try {
			// 构造 > 240 KB 超长历史（远超单步 64k 安全线）
			const longHistory: any[] = [];
			for (let i = 0; i < 36; i++) {
				longHistory.push({
					role: "user",
					content: `HIST_USER_${i}: ${"长上下文历史日志 code=12345 token_density_check ".repeat(85)}`,
					timestamp: i * 2 + 1,
				});
				longHistory.push({
					role: "assistant",
					content: [{ type: "text", text: `HIST_ASST_${i}: ${"助手历史回复内容 alpha beta gamma 67890 ".repeat(85)}` }],
					api: "antigravity-acp",
					provider: "antigravity",
					model: "gemini-4-neon",
					usage: {
						input: 100,
						output: 50,
						cacheRead: 0,
						cacheWrite: 0,
						totalTokens: 150,
						cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
					},
					stopReason: "stop",
					timestamp: i * 2 + 2,
				});
			}
			const editText = "替换前的多行内容\n".repeat(500);
			const outputText = "命令输出行，包含文件内容 0123456789\n".repeat(1_200);
			longHistory.push(
				{
					...longHistory.at(-1),
					content: [
						{ type: "thinking", thinking: "HISTORICAL_THOUGHT_CHECKPOINT" },
						{
							type: "toolCall",
							id: "historical-edit",
							name: "edit",
							arguments: { path: "example.txt", oldText: `${editText}EDIT_ARGUMENT_MIDDLE\n${editText}`, newText: "已更新" },
						},
					],
					stopReason: "toolUse",
					timestamp: 73,
				},
				{
					role: "toolResult",
					toolCallId: "historical-edit",
					toolName: "edit",
					content: [{ type: "text", text: `${outputText}TOOL_OUTPUT_MIDDLE\n${outputText}` }],
					isError: false,
					timestamp: 74,
				},
			);
			const tailUser = {
				role: "user",
				content: "FOLLOWUP_MSG:TAIL_QUESTION_INTACT_777",
				timestamp: 9999,
			};

			// 1. 开启 enableSqliteFork（默认）：应自动创建预注入 .db 并经 session/resume 零额外 LLM 调用直达，单次 session/prompt 仅含末尾提问，且 onPayload 附带 preloadedTurns 观测字段
			const capturedResponseHeaders: Array<Record<string, string>> = [];
			const resPreload = await coord
				.streamSimple(
					{ ...TEST_MODEL, contextWindow: 1_000_000 },
					normalizeContext({ tools: [], messages: [...longHistory, tailUser] }),
					{
						sessionId: "pi-sess-preload-on",
						onPayload: (payload) => {
							capturedPayloads.push(payload as any);
						},
						onResponse: (response) => {
							capturedResponseHeaders.push(response.headers);
						},
					},
				)
				.result();
			assert.equal(resPreload.stopReason, "stop");
			const seededId = resPreload.responseId!;
			assert.equal(capturedPayloads.length, 1, "SQLite 多步预注入应零额外 LLM 调用，仅发 1 次 session/prompt");
			assert.ok(
				Array.isArray((capturedPayloads[0] as any).preloadedTurns) &&
					(capturedPayloads[0] as any).preloadedTurns.length >= 2,
				"onPayload 应附带 preloadedTurns 供流量观测扩展统计多步预注入负载",
			);
			assert.equal(capturedResponseHeaders[0]?.["x-acp-projection-synced"], "1");

			const seededDbPath = path.join(convDir, `${seededId}.db`);
			assert.ok(fs.existsSync(seededDbPath), "应已生成独立 UUID 的预注入 SQLite 会话库");
			const dbsAfterSeed = fs.readdirSync(convDir).filter((f) => f.endsWith(".db"));
			assert.deepEqual(dbsAfterSeed, [`${seededId}.db`], "官方空白模板库必须在克隆后立即删除，仅保留预注入会话库");
			const db = new DatabaseSync(seededDbPath, { readOnly: true });
			const stepPayloads = db.prepare("SELECT step_payload FROM steps ORDER BY idx").all() as {
				step_payload: Uint8Array;
			}[];
			const metaBlobRow = db
				.prepare("SELECT data FROM trajectory_metadata_blob WHERE id = 'main'")
				.get() as { data: Uint8Array };
			db.close();
			assert.ok(stepPayloads.length >= 4, `预注入库应包含多对交替步，实际 steps=${stepPayloads.length}`);
			assert.ok(Buffer.from(stepPayloads[0].step_payload).includes("HIST_USER_0:"));
			const persistedHistory = stepPayloads.map(({ step_payload }) => Buffer.from(step_payload).toString("utf8")).join("\n");
			for (const marker of ["EDIT_ARGUMENT_MIDDLE", "TOOL_OUTPUT_MIDDLE", "HISTORICAL_THOUGHT_CHECKPOINT"]) {
				assert.ok(persistedHistory.includes(marker), `回放轨迹缺少 ${marker}`);
			}
			const metaBlobStr = Buffer.from(metaBlobRow.data).toString("utf8");
			assert.ok(metaBlobStr.includes("pi-bridge"), "预注入会话库必须完整保留 pi-bridge 规格以禁用内置工具");
			assert.ok(metaBlobStr.includes(seededId), "预注入会话库元数据中的 UUID 必须更新为新会话 UUID");

			const sentPromptText = capturedPayloads[0].prompt
				.filter((b) => b.type === "text")
				.map((b) => b.text ?? "")
				.join("\n");
			assert.ok(sentPromptText.includes("FOLLOWUP_MSG:TAIL_QUESTION_INTACT_777"));
			assert.ok(Buffer.byteLength(sentPromptText, "utf8") < 10_000, "最终 prompt 应仅发送安全大小内的末尾提问");

			// 从仍缓存 1M 窗口的旧模型对象重建时，历史回放也需给 AGY 的原生 checkpoint 留余量。
			const oldModel = { ...TEST_MODEL, contextWindow: 1_048_576 };
			const oldToolText = "早期日志与读取结果 0123456789\n".repeat(3_000);
			const olderMessages = Array.from({ length: 12 }, (_, i) => ({
				role: "user" as const,
				content: `EARLY_TRANSCRIPT_${i}: ${oldToolText}`,
				timestamp: i,
			}));
			let checkpointText = "";
			const cappedReplay = await coord.streamSimple(
				oldModel,
				normalizeContext({ tools: [], messages: [...olderMessages, ...longHistory, tailUser] }),
				{
					sessionId: "pi-sess-preload-checkpoint-budget",
					onPayload: (payload) => {
						const turns = (payload as { preloadedTurns: Array<{ userText: string }> }).preloadedTurns;
						checkpointText = turns.map((turn) => turn.userText).join("\n");
					},
				},
			).result();
			assert.equal(cappedReplay.stopReason, "stop");
			assert.match(checkpointText, /earlier historical messages were omitted/);
			assert.match(checkpointText, /TOOL_OUTPUT_MIDDLE/);
			assert.ok(estimateStepTokens(checkpointText) < 320_000, "恢复时应给后续生成留出空间");
			assert.equal(oldModel.contextWindow, 512_000);

			// 2. 辅助单轮请求（如 /compact 摘要）面对 > 220 KB 单条超长待压缩对话：预注入后零截断完成、触发 onPayload/onResponse(x-acp-auxiliary=1) 并自动清理临时 .db
			const beforeCompactDbs = new Set(fs.readdirSync(convDir));
			const auxPayloads: any[] = [];
			const auxHeaders: Array<Record<string, string>> = [];
			const hugeCompactPrompt = `<conversation>\n${"历史记录条目 0123456789 中文测试\n".repeat(6_000)}\n</conversation>\nSummarize this conversation for compaction.`;
			const compactRes = await coord
				.streamSimple(
					{ ...TEST_MODEL, contextWindow: 1_000_000 },
					normalizeContext({
						tools: [],
						messages: [{ role: "user", content: hugeCompactPrompt, timestamp: 1 }],
					}),
					{
						sessionId: "pi-sess-preload-on",
						disableContinuation: true,
						onPayload: (payload) => {
							auxPayloads.push(payload);
						},
						onResponse: (response) => {
							auxHeaders.push(response.headers);
						},
					},
				)
				.result();
			assert.equal(compactRes.stopReason, "stop");
			assert.equal(auxPayloads.length, 1, "辅助请求应触发 onPayload");
			assert.ok(Array.isArray(auxPayloads[0].preloadedTurns) && auxPayloads[0].preloadedTurns.length > 0);
			assert.equal(auxHeaders[0]?.["x-acp-auxiliary"], "1", "辅助请求响应头应标记 x-acp-auxiliary=1");
			const afterCompactDbs = fs.readdirSync(convDir).filter((f) => !beforeCompactDbs.has(f));
			assert.equal(afterCompactDbs.length, 0, "辅助请求使用的临时预注入 SQLite 文件必须在结束后彻底清理");

			// 2b. 辅助请求遇 refusal / cancelled 必须明确失败为 error / aborted，绝不写入损坏摘要
			const refusalRes = await coord
				.streamSimple(
					TEST_MODEL,
					normalizeContext({
						tools: [],
						messages: [{ role: "user", content: "AUX_STOP_REFUSAL", timestamp: 2 }],
					}),
					{ sessionId: "pi-sess-preload-on", disableContinuation: true },
				)
				.result();
			assert.equal(refusalRes.stopReason, "error");
			const cancelledRes = await coord
				.streamSimple(
					TEST_MODEL,
					normalizeContext({
						tools: [],
						messages: [{ role: "user", content: "AGY_STOP_CANCELLED", timestamp: 3 }],
					}),
					{ sessionId: "pi-sess-preload-on", disableContinuation: true },
				)
				.result();
			assert.equal(cancelledRes.stopReason, "aborted");

			// 3. 禁用 enableSqliteFork 时：平滑降级为 session/new + 单步双阈值安全预算，不新建 .db 且 100% 保留末尾提问
			coord.setConfig({ ...cfg, enableSqliteFork: false });
			const fallbackPayloads: Array<{ sessionId: string; prompt: Array<{ type: string; text?: string }> }> = [];
			const beforeFallbackDbs = new Set(fs.readdirSync(convDir));
			const resFallback = await coord
				.streamSimple(
					{ ...TEST_MODEL, contextWindow: 1_000_000 },
					normalizeContext({ tools: [], messages: [...longHistory, tailUser] }),
					{
						sessionId: "pi-sess-preload-off",
						onPayload: (payload) => {
							fallbackPayloads.push(payload as any);
						},
					},
				)
				.result();
			assert.equal(resFallback.stopReason, "stop");
			assert.equal(fallbackPayloads.length, 1);
			const fallbackText = fallbackPayloads[0].prompt
				.filter((b) => b.type === "text")
				.map((b) => b.text ?? "")
				.join("\n");
			assert.ok(fallbackText.includes("FOLLOWUP_MSG:TAIL_QUESTION_INTACT_777"), "降级模式必须 100% 保住末尾提问");
			assert.ok(Buffer.byteLength(fallbackText, "utf8") <= 110_000, "降级模式单步字节数不得超过安全红线");
			const fallbackDbPath = path.join(convDir, `${resFallback.responseId!}.db`);
			if (fs.existsSync(fallbackDbPath)) {
				const fbDb = new DatabaseSync(fallbackDbPath, { readOnly: true });
				const fbSteps = fbDb.prepare("SELECT COUNT(*) AS n FROM steps").get() as { n: number };
				fbDb.close();
				assert.equal(fbSteps.n, 0, "禁用 enableSqliteFork 时不得向会话库写入预注入步骤");
			}
			const newFallbackDbs = fs.readdirSync(convDir).filter((f) => !beforeFallbackDbs.has(f) && f.endsWith(".db"));
			assert.equal(newFallbackDbs.length, 1, "禁用 enableSqliteFork 时仅应由单次 session/new 生成一个普通会话库");
		} finally {
			await coord.dispose();
			fs.rmSync(tmpRoot, { recursive: true, force: true });
		}
	});

	it("轮次中途压缩失效旧会话后重建预注入会话：持久库与末轮续接均不含 XML 工具标签、不重复末条 toolResult 且不误报 MCP 超时", async () => {
		const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "agy-midturn-compact-replay-"));
		const binPath = writeMockAgyExecutable(tmpRoot, { seedTemplateDbOnNew: true });
		const geminiDir = path.join(tmpRoot, ".gemini");
		const convDir = path.join(geminiDir, "antigravity-cli", "conversations");
		fs.mkdirSync(convDir, { recursive: true });
		const cfg: BridgeConfig = {
			...DEFAULT_BRIDGE_CONFIG,
			agyBin: binPath,
			toolMode: "hybrid",
			geminiDir,
			enableSqliteFork: true,
		};

		const pm = new AcpProcessManager();
		const broker = new AgyTurnMirrorBroker();
		const coord = new TurnCoordinator(createStubPiApi(), pm, broker, cfg);
		const capturedPayloads: Array<{
			sessionId: string;
			prompt: Array<{ type: string; text?: string }>;
			preloadedTurns?: Array<{ userText: string; assistantAckText: string }>;
		}> = [];

		try {
			// 先建立一次活跃会话，再模拟 session_compact 回调执行 invalidatePiSession
			const initialRes = await coord
				.streamSimple(
					TEST_MODEL,
					normalizeContext({ tools: [], messages: [{ role: "user", content: "FOLLOWUP_MSG:init", timestamp: 1 }] }),
					{ sessionId: "pi-sess-midturn-compact" },
				)
				.result();
			assert.equal(initialRes.stopReason, "stop");
			const oldSessionId = initialRes.responseId!;

			await coord.invalidatePiSession("pi-sess-midturn-compact");

			// 构造压缩后保留多轮 agy_* 工具调用历史且停在并发双 toolResult 的中途状态
			const compactedMessages: any[] = [
				{
					role: "user",
					content: "The conversation history before this point was compacted into the following summary:\n<summary>UI redesign progress</summary>",
					timestamp: 10,
				},
			];
			for (let i = 0; i < 36; i++) {
				compactedMessages.push(
					{
						role: "assistant",
						content: [
							{
								type: "toolCall",
								id: `call_hist_${i}`,
								name: "agy_read",
								arguments: { path: `ui-design-v2/0${(i % 5) + 1}.svg`, range: [1, 400] },
							},
						],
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
						timestamp: 100 + i * 2,
					},
					{
						role: "toolResult",
						toolCallId: `call_hist_${i}`,
						toolName: "agy_read",
						content: [{ type: "text", text: `COMPACT_HIST_${i}: ${"svg layout record 0123456789 ".repeat(110)}` }],
						isError: false,
						timestamp: 101 + i * 2,
					},
				);
			}
			compactedMessages.push(
				{
					role: "assistant",
					content: [
						{ type: "text", text: "即将写入新版重放页" },
						{ type: "toolCall", id: "call_tail_edit", name: "agy_edit", arguments: { path: "05-replay-page.svg" } },
						{ type: "toolCall", id: "call_tail_check", name: "agy_bash", arguments: { command: "ls -la" } },
					],
					api: "antigravity-acp",
					provider: "antigravity",
					model: "gemini-4-neon",
					usage: {
						input: 200,
						output: 30,
						cacheRead: 0,
						cacheWrite: 0,
						totalTokens: 230,
						cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
					},
					stopReason: "toolUse",
					timestamp: 500,
				},
				{
					role: "toolResult",
					toolCallId: "call_tail_edit",
					toolName: "agy_edit",
					content: [{ type: "text", text: "TAIL_EDIT_RESULT_UNIQUE_A" }],
					isError: false,
					timestamp: 501,
				},
				{
					role: "toolResult",
					toolCallId: "call_tail_check",
					toolName: "agy_bash",
					content: [{ type: "text", text: "TAIL_BASH_RESULT_UNIQUE_B" }],
					isError: false,
					timestamp: 502,
				},
			);

			const resumed = await coord
				.streamSimple(
					{ ...TEST_MODEL, contextWindow: 1_000_000 },
					normalizeContext({ tools: [], messages: compactedMessages }),
					{
						sessionId: "pi-sess-midturn-compact",
						onPayload: (payload) => {
							capturedPayloads.push(payload as any);
						},
					},
				)
				.result();

			assert.equal(resumed.stopReason, "toolUse");
			assert.ok(
				resumed.content.some((c) => c.type === "toolCall" && c.name === "agy_edit"),
				"hybrid 模式下重建会话后的续接应正常产出结构化原生工具调用",
			);
			const newSessionId = resumed.responseId!;
			assert.notEqual(newSessionId, oldSessionId, "压缩后应重建全新 AGY 会话");
			assert.equal(capturedPayloads.length, 1);

			const payload = capturedPayloads[0];
			assert.ok(
				Array.isArray(payload.preloadedTurns) && payload.preloadedTurns.length >= 2,
				"压缩后超长保留历史应触发多步 SQLite 预注入",
			);

			const preloadedText = payload.preloadedTurns.map((t) => `${t.userText}\n${t.assistantAckText}`).join("\n");
			const promptText = payload.prompt
				.filter((b) => b.type === "text")
				.map((b) => b.text ?? "")
				.join("\n");

			// 校验预注入 SQLite 落盘内容与最终 session/prompt 载荷均不含 XML 工具协议标签和误报的 MCP 超时说明
			const db = new DatabaseSync(path.join(convDir, `${newSessionId}.db`), { readOnly: true });
			const dbStepsText = (db.prepare("SELECT step_payload FROM steps ORDER BY idx").all() as Array<{ step_payload: Uint8Array }>)
				.map((r) => Buffer.from(r.step_payload).toString("utf8"))
				.join("\n");
			db.close();

			for (const [label, txt] of [
				["preloadedTurns", preloadedText],
				["sqlite steps", dbStepsText],
				["final prompt", promptText],
			] as const) {
				assert.doesNotMatch(txt, /<\/?(?:tool_call|tool_result)\b/, `${label} 不得包含 XML <tool_call>/<tool_result> 标签`);
				assert.doesNotMatch(txt, /after the MCP hold timeout/i, `${label} 不得误报 MCP hold timeout`);
			}

			assert.ok(!preloadedText.includes("TAIL_EDIT_RESULT_UNIQUE_A"), "末尾 toolResult A 不得重复进入 preloadedTurns");
			assert.ok(!preloadedText.includes("TAIL_BASH_RESULT_UNIQUE_B"), "末尾 toolResult B 不得重复进入 preloadedTurns");
			assert.equal(promptText.split("TAIL_EDIT_RESULT_UNIQUE_A").length - 1, 1, "末尾 toolResult A 应在末轮 prompt 精确出现 1 次");
			assert.equal(promptText.split("TAIL_BASH_RESULT_UNIQUE_B").length - 1, 1, "末尾 toolResult B 应在末轮 prompt 精确出现 1 次");
			assert.match(promptText, /native structured tool-calling interface/i, "末轮续接应显式约束走原生结构化工具调用");
		} finally {
			await coord.dispose();
			fs.rmSync(tmpRoot, { recursive: true, force: true });
		}
	});

	it("宿主 MCP 返回 > 9,600B 图片应延迟至同会话多模态 session/prompt 投递，<= 9,600B 小图直接走 MCP 内联", async () => {
		const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "agy-mcp-deferred-img-"));
		const mockBin = writeMockAgyExecutable(tmpRoot);
		const cfg: BridgeConfig = {
			...DEFAULT_BRIDGE_CONFIG,
			toolMode: "pi-tools",
			agyBin: mockBin,
			geminiDir: path.join(tmpRoot, ".gemini"),
			processPerSession: true,
			enableSqliteFork: false,
		};

		const processManager = new AcpProcessManager();
		const mirrorBroker = new AgyTurnMirrorBroker();
		const coord = new TurnCoordinator(createStubPiApi(), processManager, mirrorBroker, cfg);

		try {
			const readTool = {
				name: "read",
				description: "Read file",
				parameters: { type: "object", properties: { path: { type: "string" } } } as any,
			};

			// 场景 A：> 9,600 字节图片（12,000 字节 WebP）
			const bigImageBytes = Buffer.alloc(12_000, 0x5a);
			const bigImageBase64 = bigImageBytes.toString("base64");
			const payloadsBig: any[] = [];
			const headersBig: Array<Record<string, string>> = [];

			const step1 = await coord
				.streamSimple(
					TEST_MODEL,
					normalizeContext({
						tools: [readTool],
						messages: [{ role: "user", content: "TRIGGER_MCP_SINGLE_IMAGE", timestamp: 1 }],
					}),
					{
						sessionId: "pi-sess-img-big",
						onPayload: (p) => {
							payloadsBig.push(p);
						},
						onResponse: (r) => {
							headersBig.push(r.headers);
						},
					},
				)
				.result();
			assert.equal(step1.stopReason, "toolUse");
			const firstSessionId = step1.responseId!;
			const tc1 = step1.content.find((c): c is ToolCall => c.type === "toolCall");
			assert.ok(tc1, "应发出宿主 MCP read 工具调用");

			const step2 = await coord
				.streamSimple(
					TEST_MODEL,
					normalizeContext({
						tools: [readTool],
						messages: [
							{ role: "user", content: "TRIGGER_MCP_SINGLE_IMAGE", timestamp: 1 },
							step1,
							{
								role: "toolResult",
								toolCallId: tc1.id,
								toolName: "read",
								content: [
									{ type: "text", text: "Read image file [image/webp]" },
									{ type: "image", data: bigImageBase64, mimeType: "image/webp" },
								],
								isError: false,
								timestamp: 2,
							},
						],
					}),
					{
						sessionId: "pi-sess-img-big",
						onPayload: (p) => {
							payloadsBig.push(p);
						},
						onResponse: (r) => {
							headersBig.push(r.headers);
						},
					},
				)
				.result();

			assert.equal(step2.stopReason, "stop");
			assert.equal(step2.responseId, firstSessionId, "大图多模态切入必须复用同一个热会话 agySessionId");
			const finalTextBig = step2.content
				.filter((c): c is { type: "text"; text: string } => c.type === "text")
				.map((c) => c.text)
				.join("");
			assert.ok(
				finalTextBig.includes("DEFERRED_IMAGES_RECEIVED=1"),
				`模型应通过同会话多模态 prompt 收到 1 张完整大图，实际回复: ${finalTextBig}`,
			);
			assert.ok(finalTextBig.includes("MIMES=image/webp"), `MIME 应保持 image/webp: ${finalTextBig}`);
			assert.ok(finalTextBig.includes("BYTES=12000"), `解码字节数应精确等于 12000: ${finalTextBig}`);
			assert.ok(finalTextBig.includes("MCP_INLINE_IMAGES=0"), `HTTP MCP 回传中不得内联 >9.6KB 大图: ${finalTextBig}`);
			assert.ok(finalTextBig.includes(`SESSION=${firstSessionId}`), `必须仍在同一 agySessionId: ${finalTextBig}`);

			const mcpResultHeader = headersBig.find((h) => h["x-acp-transport"] === "acp-mcp-result");
			assert.ok(mcpResultHeader, "应发出 acp-mcp-result 观测响应头");
			assert.equal(mcpResultHeader["x-acp-mcp-images-deferred"], "9600");

			assert.equal(payloadsBig.length, 2, "总计应有首轮 prompt 与工具边界多模态切入 prompt 共 2 次");
			assert.equal(payloadsBig[1].sessionId, firstSessionId);
			assert.ok(
				payloadsBig[1].prompt.some(
					(b: any) => b.type === "text" && b.text.includes(`<tool_result id="${tc1.id}" tool="read" status="ok">`),
				),
				"多模态切入 prompt 应包含对应 tool_result 归属包装块",
			);
			assert.ok(
				payloadsBig[1].prompt.some((b: any) => b.type === "image" && b.data === bigImageBase64 && b.mimeType === "image/webp"),
				"多模态切入 prompt 应包含完整原图 image block",
			);

			// 场景 B：<= 9,600 字节小图（512 字节 PNG）直接走 MCP 内联，不触发切入且不带延迟响应头
			const smallImageBase64 = Buffer.alloc(512, 0x33).toString("base64");
			const payloadsSmall: any[] = [];
			const headersSmall: Array<Record<string, string>> = [];

			const smallStep1 = await coord
				.streamSimple(
					TEST_MODEL,
					normalizeContext({
						tools: [readTool],
						messages: [{ role: "user", content: "TRIGGER_MCP_SINGLE_IMAGE", timestamp: 10 }],
					}),
					{
						sessionId: "pi-sess-img-small",
						onPayload: (p) => {
							payloadsSmall.push(p);
						},
						onResponse: (r) => {
							headersSmall.push(r.headers);
						},
					},
				)
				.result();
			assert.equal(smallStep1.stopReason, "toolUse");
			const smallTc = smallStep1.content.find((c): c is ToolCall => c.type === "toolCall");
			assert.ok(smallTc);

			const smallStep2 = await coord
				.streamSimple(
					TEST_MODEL,
					normalizeContext({
						tools: [readTool],
						messages: [
							{ role: "user", content: "TRIGGER_MCP_SINGLE_IMAGE", timestamp: 10 },
							smallStep1,
							{
								role: "toolResult",
								toolCallId: smallTc.id,
								toolName: "read",
								content: [{ type: "image", data: smallImageBase64, mimeType: "image/png" }],
								isError: false,
								timestamp: 11,
							},
						],
					}),
					{
						sessionId: "pi-sess-img-small",
						onPayload: (p) => {
							payloadsSmall.push(p);
						},
						onResponse: (r) => {
							headersSmall.push(r.headers);
						},
					},
				)
				.result();
			assert.equal(smallStep2.stopReason, "stop");
			const finalTextSmall = smallStep2.content
				.filter((c): c is { type: "text"; text: string } => c.type === "text")
				.map((c) => c.text)
				.join("");
			assert.ok(
				finalTextSmall.includes("INLINE_MCP_IMAGES=1"),
				`<= 9.6KB 小图应直接经 HTTP MCP 内联回传: ${finalTextSmall}`,
			);
			assert.equal(payloadsSmall.length, 1, "小图内联模式不得触发额外 session/prompt 切入");
			const smallMcpHeader = headersSmall.find((h) => h["x-acp-transport"] === "acp-mcp-result");
			assert.ok(smallMcpHeader);
			assert.equal(smallMcpHeader["x-acp-mcp-images-deferred"], undefined, "无大图延迟时不应附加 x-acp-mcp-images-deferred");
		} finally {
			await coord.dispose();
			fs.rmSync(tmpRoot, { recursive: true, force: true });
		}
	});

	it("并发双工具中第 1 个返回大图、第 2 个返回纯文本时应待第 2 个工具也结算后再统一切入投递大图", async () => {
		const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "agy-mcp-concurrent-img-"));
		const mockBin = writeMockAgyExecutable(tmpRoot);
		const cfg: BridgeConfig = {
			...DEFAULT_BRIDGE_CONFIG,
			toolMode: "pi-tools",
			agyBin: mockBin,
			geminiDir: path.join(tmpRoot, ".gemini"),
			processPerSession: true,
			enableSqliteFork: false,
		};

		const processManager = new AcpProcessManager();
		const mirrorBroker = new AgyTurnMirrorBroker();
		const coord = new TurnCoordinator(createStubPiApi(), processManager, mirrorBroker, cfg);

		try {
			const tools = [
				{
					name: "read",
					description: "Read file",
					parameters: { type: "object", properties: { path: { type: "string" } } } as any,
				},
				{
					name: "bash",
					description: "Run bash",
					parameters: { type: "object", properties: { command: { type: "string" } } } as any,
				},
			];
			const bigImageBase64 = Buffer.alloc(14_000, 0x6b).toString("base64");
			const capturedPayloads: any[] = [];
			const capturedHeaders: Array<Record<string, string>> = [];

			const step1 = await coord
				.streamSimple(
					TEST_MODEL,
					normalizeContext({
						tools,
						messages: [{ role: "user", content: "TRIGGER_MCP_CONCURRENT_IMAGE_AND_TEXT", timestamp: 1 }],
					}),
					{
						sessionId: "pi-sess-img-par",
						onPayload: (p) => {
							capturedPayloads.push(p);
						},
						onResponse: (r) => {
							capturedHeaders.push(r.headers);
						},
					},
				)
				.result();
			assert.equal(step1.stopReason, "toolUse");
			const sid = step1.responseId!;
			const step1Calls = step1.content.filter((c): c is ToolCall => c.type === "toolCall");
			const readCall = step1Calls.find((c) => c.name === "read");
			assert.ok(readCall, "第 1 步应包含 read 工具调用");
			let bashCall = step1Calls.find((c) => c.name === "bash");

			const messages: any[] = [
				{ role: "user", content: "TRIGGER_MCP_CONCURRENT_IMAGE_AND_TEXT", timestamp: 1 },
				step1,
			];
			let finalMsg = step1;

			if (!bashCall) {
				// 仅先结算第 1 个大图工具时，第 2 个并发工具仍在挂起/排队，不得提前切入中断第 2 个工具
				messages.push({
					role: "toolResult",
					toolCallId: readCall.id,
					toolName: "read",
					content: [{ type: "image", data: bigImageBase64, mimeType: "image/jpeg" }],
					isError: false,
					timestamp: 2,
				});
				const step2 = await coord
					.streamSimple(TEST_MODEL, normalizeContext({ tools, messages }), {
						sessionId: "pi-sess-img-par",
						onPayload: (p) => {
							capturedPayloads.push(p);
						},
						onResponse: (r) => {
							capturedHeaders.push(r.headers);
						},
					})
					.result();
				assert.equal(step2.stopReason, "toolUse", "仍有未结算并发工具时不应提前切入结束轮次");
				assert.equal(capturedPayloads.length, 1, "第 2 个工具尚未结算前不得提前发出切入 session/prompt");
				bashCall = step2.content.find((c): c is ToolCall => c.type === "toolCall" && c.name === "bash");
				assert.ok(bashCall, "应继续向 Pi 发出第 2 个并发工具 bash");
				messages.push(step2);
				messages.push({
					role: "toolResult",
					toolCallId: bashCall.id,
					toolName: "bash",
					content: [{ type: "text", text: "ok_from_bash" }],
					isError: false,
					timestamp: 3,
				});
				finalMsg = await coord
					.streamSimple(TEST_MODEL, normalizeContext({ tools, messages }), {
						sessionId: "pi-sess-img-par",
						onPayload: (p) => {
							capturedPayloads.push(p);
						},
						onResponse: (r) => {
							capturedHeaders.push(r.headers);
						},
					})
					.result();
			} else {
				// 两个并发工具在同一批次发出时，一起结算后统一切入投递大图
				messages.push(
					{
						role: "toolResult",
						toolCallId: readCall.id,
						toolName: "read",
						content: [{ type: "image", data: bigImageBase64, mimeType: "image/jpeg" }],
						isError: false,
						timestamp: 2,
					},
					{
						role: "toolResult",
						toolCallId: bashCall.id,
						toolName: "bash",
						content: [{ type: "text", text: "ok_from_bash" }],
						isError: false,
						timestamp: 3,
					},
				);
				finalMsg = await coord
					.streamSimple(TEST_MODEL, normalizeContext({ tools, messages }), {
						sessionId: "pi-sess-img-par",
						onPayload: (p) => {
							capturedPayloads.push(p);
						},
						onResponse: (r) => {
							capturedHeaders.push(r.headers);
						},
					})
					.result();
			}

			assert.equal(finalMsg.stopReason, "stop");
			assert.equal(finalMsg.responseId, sid);
			const text = finalMsg.content
				.filter((c): c is { type: "text"; text: string } => c.type === "text")
				.map((c) => c.text)
				.join("");
			assert.ok(text.includes("DEFERRED_IMAGES_RECEIVED=1"), `应投递 1 张大图: ${text}`);
			assert.ok(text.includes("BYTES=14000"), `应完整送达 14000 字节图片: ${text}`);
			assert.ok(text.includes("TEXT_TOOL=ok_from_bash"), `第 2 个并发工具文本输出必须完整结算不被误中断: ${text}`);
			assert.equal(capturedPayloads.length, 2, "两个并发工具全数结算后应仅触发 1 次切入 session/prompt");
			const deferredHeaders = capturedHeaders.filter((h) => h["x-acp-mcp-images-deferred"] === "9600");
			assert.equal(deferredHeaders.length, 1, "仅在包含大图的结算批次标记 x-acp-mcp-images-deferred");
		} finally {
			await coord.dispose();
			fs.rmSync(tmpRoot, { recursive: true, force: true });
		}
	});

	it("宿主 MCP 返回 > 9,200B 大文本应切入同会话完整投递、并发超时剥离不丢结果，且隔离残留内置工具并自动续接 max_turn_requests", async () => {
		const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-e2e-text-cutin-"));
		const mockBin = writeMockAgyExecutable(tmpRoot);
		const cfg: BridgeConfig = {
			...DEFAULT_BRIDGE_CONFIG,
			toolMode: "pi-tools",
			agyBin: mockBin,
			geminiDir: path.join(tmpRoot, ".gemini"),
		};

		const pm = new AcpProcessManager();
		const broker = new AgyTurnMirrorBroker();
		const coord = new TurnCoordinator(createStubPiApi(), pm, broker, cfg);

		const tools = [
			{
				name: "read",
				description: "Read file",
				parameters: {
					type: "object",
					properties: { path: { type: "string" } },
					required: ["path"],
				} as never,
			},
			{
				name: "bash",
				description: "Run bash",
				parameters: {
					type: "object",
					properties: { command: { type: "string" } },
					required: ["command"],
				} as never,
			},
		];

		try {
			// 场景 1：单次 read 返回 24KB 文本（远超 agy 10KB MCP 上限），应在同一热会话无截断完整送达首中尾全部标记
			const capturedHeaders: Array<Record<string, string>> = [];
			const step1 = await coord
				.streamSimple(
					TEST_MODEL,
					normalizeContext({
						tools,
						messages: [{ role: "user", content: "TRIGGER_MCP_LARGE_TEXT", timestamp: 1 }],
					}),
					{
						sessionId: "pi-sess-large-text",
						onResponse: (r) => {
							capturedHeaders.push(r.headers);
						},
					},
				)
				.result();
			assert.equal(step1.stopReason, "toolUse");
			const sid1 = step1.responseId;
			const tc1 = step1.content.find((c): c is ToolCall => c.type === "toolCall");
			assert.ok(tc1);

			const bigText = `HEAD_MARKER_ALPHA\n${"x".repeat(12_000)}\nMIDDLE_MARKER_OMEGA\n${"y".repeat(12_000)}\nTAIL_MARKER_ZETA`;
			const step1Final = await coord
				.streamSimple(
					TEST_MODEL,
					normalizeContext({
						tools,
						messages: [
							{ role: "user", content: "TRIGGER_MCP_LARGE_TEXT", timestamp: 1 },
							step1,
							{
								role: "toolResult",
								toolCallId: tc1.id,
								toolName: "read",
								content: [{ type: "text", text: bigText }],
								isError: false,
								timestamp: 2,
							},
						],
					}),
					{
						sessionId: "pi-sess-large-text",
						onResponse: (r) => {
							capturedHeaders.push(r.headers);
						},
					},
				)
				.result();
			assert.equal(step1Final.stopReason, "stop");
			assert.equal(step1Final.responseId, sid1, "大文本切入应严格复用同一热会话 ID");
			const out1 = step1Final.content
				.filter((c): c is { type: "text"; text: string } => c.type === "text")
				.map((c) => c.text)
				.join("");
			assert.ok(out1.includes("HAS_HEAD=true"), out1);
			assert.ok(out1.includes("HAS_MID=true"), `中间段不得被 10KB 上限挖空: ${out1}`);
			assert.ok(out1.includes("HAS_TAIL=true"), out1);
			assert.ok(
				capturedHeaders.some((h) => h["x-acp-mcp-text-deferred"] === "9200"),
				"应标记 x-acp-mcp-text-deferred 响应头",
			);

			// 场景 2：pi-tools 下忽略后端非宿主内置工具宣告（不泄漏门控计数、不派发未激活镜像工具）并在 max_turn_requests 时自动无感续接
			const tStart = Date.now();
			const step2 = await coord
				.streamSimple(
					TEST_MODEL,
					normalizeContext({
						tools,
						messages: [{ role: "user", content: "TRIGGER_RESIDUAL_BUILTIN_AND_MAX_TURN", timestamp: 1 }],
					}),
					{ sessionId: "pi-sess-max-turn" },
				)
				.result();
			const step2Elapsed = Date.now() - tStart;
			assert.equal(step2.stopReason, "toolUse");
			const emittedTools2 = step2.content.filter((c): c is ToolCall => c.type === "toolCall");
			assert.equal(emittedTools2.length, 1, "不应把 list_resources 作为镜像工具派发给 Pi");
			assert.equal(emittedTools2[0].name, "read");
			assert.ok(step2Elapsed < 170, `不应因内置工具门控计数泄漏而卡满 180ms 窗口 (elapsed=${step2Elapsed}ms)`);

			const step2Final = await coord
				.streamSimple(
					TEST_MODEL,
					normalizeContext({
						tools,
						messages: [
							{ role: "user", content: "TRIGGER_RESIDUAL_BUILTIN_AND_MAX_TURN", timestamp: 1 },
							step2,
							{
								role: "toolResult",
								toolCallId: emittedTools2[0].id,
								toolName: "read",
								content: [{ type: "text", text: "RESUMED_DATA" }],
								isError: false,
								timestamp: 2,
							},
						],
					}),
					{ sessionId: "pi-sess-max-turn" },
				)
				.result();
			assert.equal(step2Final.stopReason, "stop");
			const out2 = step2Final.content
				.filter((c): c is { type: "text"; text: string } => c.type === "text")
				.map((c) => c.text)
				.join("");
			assert.equal(out2, "AUTO_CONTINUED_OK:RESUMED_DATA");

			// 场景 3：并发双工具触发 holdTimeout 预取消且后端收到 session/cancel 主动断开第 2 个工具连接时，两个工具结果均完整补发
			(coord as unknown as { httpMcpBridge: { holdLimitMs: number } }).httpMcpBridge.holdLimitMs = 70;
			const step3 = await coord
				.streamSimple(
					TEST_MODEL,
					normalizeContext({
						tools,
						messages: [{ role: "user", content: "TRIGGER_MCP_CONCURRENT_HOLD_DETACH", timestamp: 1 }],
					}),
					{ sessionId: "pi-sess-hold-batch" },
				)
				.result();
			assert.equal(step3.stopReason, "toolUse");
			const batchCalls = step3.content.filter((c): c is ToolCall => c.type === "toolCall");
			assert.equal(batchCalls.length, 2, "应在同一批聚合收到 bash 与 read 两个并发工具调用");

			// 等待超过 70ms 触发第 1 个工具 holdTimeout 及后端主动断连第 2 个工具
			await new Promise((r) => setTimeout(r, 120));

			const bashTc = batchCalls.find((c) => c.name === "bash")!;
			const readTc = batchCalls.find((c) => c.name === "read")!;
			const step3Final = await coord
				.streamSimple(
					TEST_MODEL,
					normalizeContext({
						tools,
						messages: [
							{ role: "user", content: "TRIGGER_MCP_CONCURRENT_HOLD_DETACH", timestamp: 1 },
							step3,
							{
								role: "toolResult",
								toolCallId: bashTc.id,
								toolName: "bash",
								content: [{ type: "text", text: "RESULT_SLOW_ALPHA" }],
								isError: false,
								timestamp: 2,
							},
							{
								role: "toolResult",
								toolCallId: readTc.id,
								toolName: "read",
								content: [{ type: "text", text: "RESULT_SLOW_BETA" }],
								isError: false,
								timestamp: 3,
							},
						],
					}),
					{ sessionId: "pi-sess-hold-batch" },
				)
				.result();
			assert.equal(step3Final.stopReason, "stop");
			const out3 = step3Final.content
				.filter((c): c is { type: "text"; text: string } => c.type === "text")
				.map((c) => c.text)
				.join("");
			assert.ok(out3.includes("HAS_DETACHED_A=true"), `第 1 个超时工具结果应完整补发: ${out3}`);
			assert.ok(out3.includes("HAS_DETACHED_B=true"), `被后端连带断连的第 2 个工具结果不得丢失: ${out3}`);
		} finally {
			await coord.dispose();
			fs.rmSync(tmpRoot, { recursive: true, force: true });
		}
	});

	it("多步工具轮次在流式或工具执行期被 Esc 中断后，继续提问原地复用原热会话不触发历史重放跳变且不丢未送达工具结果", async () => {
		const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-e2e-midturn-abort-"));
		const binPath = writeMockAgyExecutable(tmpRoot, { seedTemplateDbOnNew: true });
		const cfg: BridgeConfig = {
			...DEFAULT_BRIDGE_CONFIG,
			toolMode: "pi-tools",
			agyBin: binPath,
			geminiDir: path.join(tmpRoot, ".gemini"),
		};
		const coord = new TurnCoordinator(
			createStubPiApi(),
			new AcpProcessManager(),
			new AgyTurnMirrorBroker(),
			cfg,
		);
		const tools = [
			{
				name: "read",
				description: "Read file",
				parameters: { type: "object", properties: { path: { type: "string" } }, required: ["path"] },
			},
			{
				name: "bash",
				description: "Run bash",
				parameters: { type: "object", properties: { command: { type: "string" } }, required: ["command"] },
			},
		];

		try {
			// 场景 1：工具步完成后在下一段流式输出途中按 Esc 中断（复现 01a248f2 现场），随后发新消息原地续接原热会话
			const s1Id = "pi-sess-midturn-abort-1";
			const u0: UserMessage = { role: "user", content: "FOLLOWUP_MSG:先建立基线会话", timestamp: 1 };
			const a0 = await coord
				.streamSimple(TEST_MODEL, normalizeContext({ tools, messages: [u0] }), { sessionId: s1Id })
				.result();
			assert.equal(a0.stopReason, "stop");
			const origAgySessionId = a0.responseId!;

			const u1: UserMessage = { role: "user", content: "TRIGGER_ABORT_AFTER_TOOL_STREAM", timestamp: 2 };
			const toolStep = await coord
				.streamSimple(TEST_MODEL, normalizeContext({ tools, messages: [u0, a0, u1] }), { sessionId: s1Id })
				.result();
			assert.equal(toolStep.stopReason, "toolUse");
			const tc1 = toolStep.content.find((c): c is ToolCall => c.type === "toolCall")!;
			const tr1 = {
				role: "toolResult" as const,
				toolCallId: tc1.id,
				toolName: "read",
				content: [{ type: "text" as const, text: "abort-check-content" }],
				isError: false,
				timestamp: 3,
			};

			const ac = new AbortController();
			const abortedStream = coord.streamSimple(
				TEST_MODEL,
				normalizeContext({ tools, messages: [u0, a0, u1, toolStep, tr1] }),
				{ sessionId: s1Id, signal: ac.signal },
			);
			for await (const ev of abortedStream) {
				if (ev.type === "text_delta") {
					ac.abort();
					break;
				}
			}
			const abortedMsg = await abortedStream.result();
			assert.equal(abortedMsg.stopReason, "aborted");

			let nextPayload: unknown;
			const u2: UserMessage = { role: "user", content: "FOLLOWUP_MSG:中断后继续追问", timestamp: 4 };
			const continued = await coord
				.streamSimple(
					TEST_MODEL,
					normalizeContext({ tools, messages: [u0, a0, u1, toolStep, tr1, abortedMsg, u2] }),
					{
						sessionId: s1Id,
						onPayload: (payload) => {
							nextPayload = payload;
						},
					},
				)
				.result();
			assert.equal(continued.stopReason, "stop");
			assert.equal(continued.responseId, origAgySessionId, "中断后必须复用原热会话而非拆毁重建");
			assert.ok(
				!JSON.stringify(nextPayload).includes("<conversation-checkpoint>"),
				"原地续接原热会话时不得重放历史检查点",
			);
			assert.ok(JSON.stringify(nextPayload).includes("中断后继续追问"));

			// 场景 2：并发双工具执行期间按 Esc 中断（第 1 个已成功、第 2 个被中止），下条消息原地续接并补发第 1 个未送达结果
			const s2Id = "pi-sess-midturn-abort-2";
			const bu0: UserMessage = { role: "user", content: "FOLLOWUP_MSG:并发中断基线", timestamp: 10 };
			const ba0 = await coord
				.streamSimple(TEST_MODEL, normalizeContext({ tools, messages: [bu0] }), { sessionId: s2Id })
				.result();
			const concAgyId = ba0.responseId!;

			const bu1: UserMessage = { role: "user", content: "TRIGGER_ABORT_DURING_CONCURRENT_MCP", timestamp: 11 };
			const concStep = await coord
				.streamSimple(TEST_MODEL, normalizeContext({ tools, messages: [bu0, ba0, bu1] }), { sessionId: s2Id })
				.result();
			assert.equal(concStep.stopReason, "toolUse");
			const concCalls = concStep.content.filter((c): c is ToolCall => c.type === "toolCall");
			assert.equal(concCalls.length, 2);
			const readCall = concCalls.find((c) => c.name === "read")!;
			const bashCall = concCalls.find((c) => c.name === "bash")!;

			// 模拟 Pi 工具执行期按下 Esc：不进入下一轮 streamSimple，直接调用 cancelActiveTurnForPiSession
			coord.cancelActiveTurnForPiSession(s2Id);

			const okReadRes = {
				role: "toolResult" as const,
				toolCallId: readCall.id,
				toolName: "read",
				content: [{ type: "text" as const, text: "UNSENT_READ_RESULT_42" }],
				isError: false,
				timestamp: 12,
			};
			const abortedBashRes = {
				role: "toolResult" as const,
				toolCallId: bashCall.id,
				toolName: "bash",
				content: [{ type: "text" as const, text: "Tool execution aborted" }],
				isError: true,
				timestamp: 13,
			};
			const piAbortedPlaceholder: AssistantMessage = {
				role: "assistant",
				content: [],
				api: TEST_MODEL.api,
				provider: TEST_MODEL.provider,
				model: TEST_MODEL.id,
				usage: {
					input: 0,
					output: 0,
					cacheRead: 0,
					cacheWrite: 0,
					totalTokens: 0,
					cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
				},
				stopReason: "aborted",
				errorMessage: "Operation aborted",
				timestamp: 14,
			};
			const bu2: UserMessage = { role: "user", content: "FOLLOWUP_MSG:工具中断后继续", timestamp: 15 };

			let concPayload: unknown;
			const concContinued = await coord
				.streamSimple(
					TEST_MODEL,
					normalizeContext({
						tools,
						messages: [bu0, ba0, bu1, concStep, okReadRes, abortedBashRes, piAbortedPlaceholder, bu2],
					}),
					{
						sessionId: s2Id,
						onPayload: (payload) => {
							concPayload = payload;
						},
					},
				)
				.result();
			assert.equal(concContinued.stopReason, "stop");
			assert.equal(concContinued.responseId, concAgyId, "工具执行期按 Esc 中断后继续提问必须复用原热会话");
			assert.ok(
				JSON.stringify(concPayload).includes("UNSENT_READ_RESULT_42"),
				"中断前已完成的宿主工具结果应自动补发而非丢失",
			);
			assert.doesNotMatch(
				JSON.stringify(concPayload),
				/<\/?(?:tool_call|tool_result)\b|after the MCP hold timeout/i,
				"Esc 中断后热会话补发工具结果不得误报 MCP 超时或输出 XML 工具标签",
			);
			assert.ok(
				!JSON.stringify(concPayload).includes("Tool execution aborted"),
				"已由后端同步取消的报错工具无需重复补发",
			);
		} finally {
			await coord.dispose();
			fs.rmSync(tmpRoot, { recursive: true, force: true });
		}
	});

	it("后端触发 step_type=23 Checkpointer 后：以精确 SQLite 用量为准、动态收窄未知 1M 模型窗口并在被迫重建时复用原生摘要不倒灌旧历史", async () => {
		const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-e2e-ckpt23-"));
		const binPath = writeMockAgyExecutable(tmpRoot, {
			seedTemplateDbOnNew: true,
			persistRegularSteps: true,
		});
		const agentsMdPath = path.join(tmpRoot, "AGENTS.md");
		fs.writeFileSync(agentsMdPath, "# Workspace rule v1\n");

		const cfg: BridgeConfig = {
			...DEFAULT_BRIDGE_CONFIG,
			toolMode: "pi-tools",
			agyBin: binPath,
			geminiDir: path.join(tmpRoot, ".gemini"),
		};
		const branchEntries: SessionEntry[] = [];
		const trackingPi = {
			...createStubPiApi(),
			appendEntry(customType: string, data: unknown) {
				branchEntries.push({
					type: "custom",
					id: `e-${branchEntries.length + 1}`,
					parentId: branchEntries.length > 0 ? branchEntries[branchEntries.length - 1].id : null,
					timestamp: new Date().toISOString(),
					customType,
					data,
				} as SessionEntry);
			},
		} as unknown as ExtensionAPI;

		const futureModel: Model<"antigravity-acp"> = {
			...TEST_MODEL,
			id: "gemini-future-ckpt-test",
			name: "Gemini Future Ckpt Test",
			contextWindow: 1_048_576,
		};
		const coord = new TurnCoordinator(
			trackingPi,
			new AcpProcessManager(),
			new AgyTurnMirrorBroker(),
			cfg,
		);
		coord.setActiveContext({
			cwd: tmpRoot,
			hasUI: false,
			isProjectTrusted: () => true,
			model: futureModel,
			sessionManager: {
				getSessionId: () => "pi-sess-ckpt23",
				getBranch: () => branchEntries,
			},
			ui: { setStatus() {}, notify() {} },
		} as unknown as ExtensionContext);

		try {
			const makeCtx = (
				ruleText: string,
				msgs: Array<UserMessage | AssistantMessage>,
			) =>
				normalizeContext({
					messages: [
						{
							role: "system" as const,
							content: ruleText,
							sections: {
								custom_rule: ruleText,
							},
							timestamp: 0,
						},
						...msgs,
					],
				});

			// 第 1 轮：包含大量旧历史标记及 5 张图片，落盘锚点（模拟压缩前高占用锚点）
			const imgHash = "c".repeat(64);
			const u1: UserMessage = {
				role: "user",
				content: [
					{ type: "text", text: "FOLLOWUP_MSG:PRE_CKPT_HUGE_MARKER_AAA" },
					{ type: "image", data: "aW1nMQ==", mimeType: "image/png" },
					{ type: "image", data: "aW1nMg==", mimeType: "image/png" },
					{ type: "image", data: "aW1nMw==", mimeType: "image/png" },
					{ type: "image", data: "aW1nNA==", mimeType: "image/png" },
					{ type: "image", data: "aW1nNQ==", mimeType: "image/png" },
				],
				timestamp: 1,
			};
			const a1 = await coord
				.streamSimple(futureModel, makeCtx("Workspace rule v1", [u1]), {
					sessionId: "pi-sess-ckpt23",
				})
				.result();
			assert.equal(a1.stopReason, "stop");
			await coord.persistTurnAnchor([u1, a1], "pi-sess-ckpt23");

			// 第 2 轮：后端触发 step_type=23 CHECKPOINT（触发水位 514k，压缩后单代仅 32k，但异步 usage_update 故意仍停留在过时 510k）
			const u2: UserMessage = { role: "user", content: "TRIGGER_NATIVE_CHECKPOINT_CYCLE", timestamp: 2 };
			const a2 = await coord
				.streamSimple(futureModel, makeCtx("Workspace rule v1", [u1, a1, u2]), {
					sessionId: "pi-sess-ckpt23",
				})
				.result();
			assert.equal(a2.stopReason, "stop");
			assert.equal(
				a2.usage.totalTokens,
				32_000,
				"存在本地 SQLite 精确单代记录时应以 32,000 为准，不被过时 510,000 usage_update 污染",
			);
			assert.equal(
				futureModel.contextWindow,
				512_000,
				"未知 1M 模型观测到 514k 处触发 step_type=23 后应自动收窄有效窗口至 512,000",
			);
			await coord.persistTurnAnchor([u1, a1, u2, a2], "pi-sess-ckpt23");
			const latestAnchorEntry = branchEntries[branchEntries.length - 1] as {
				data?: { backendCheckpoint?: { stepIdx: number; messageCount: number } };
			};
			assert.ok(
				latestAnchorEntry.data?.backendCheckpoint,
				"锚点应持久化后端 Checkpointer 边界供后续跨重启复用",
			);

			// 第 2.5 轮：对压缩前的旧用户 5 张图片执行归档投影（archivedCount=5 >= 4，模拟 pi-traffic-optimization 批量 GC 归档压缩前旧消息），
			// 由于该消息已被 step_type=23 压缩，不得触发反膨胀重建，必须继续复用原 32k 热会话
			const u1ArchivedImg: UserMessage = {
				role: "user",
				content: [
					{ type: "text", text: "FOLLOWUP_MSG:PRE_CKPT_HUGE_MARKER_AAA" },
					{ type: "text", text: `[已归档图片 ctx://image/${imgHash}] 1` },
					{ type: "text", text: `[已归档图片 ctx://image/${imgHash}] 2` },
					{ type: "text", text: `[已归档图片 ctx://image/${imgHash}] 3` },
					{ type: "text", text: `[已归档图片 ctx://image/${imgHash}] 4` },
					{ type: "text", text: `[已归档图片 ctx://image/${imgHash}] 5` },
				],
				timestamp: 1,
			};
			const u2b: UserMessage = { role: "user", content: "FOLLOWUP_MSG:KEEP_HOT_AFTER_CKPT", timestamp: 25 };
			const a2b = await coord
				.streamSimple(
					futureModel,
					makeCtx("Workspace rule v1", [u1ArchivedImg, a1, u2, a2, u2b]),
					{ sessionId: "pi-sess-ckpt23" },
				)
				.result();
			assert.equal(a2b.stopReason, "stop");
			assert.equal(a2b.responseId, a2.responseId, "压缩前旧前缀发生批量归档投影时不得拆毁已压缩热会话");

			// 第 3 轮：修改项目规则导致 mountDigest 变更，被迫触发路径 3 重建，同时验证不会把压缩前旧历史倒灌进新会话
			fs.writeFileSync(agentsMdPath, "# Workspace rule v2\nChanged rule forces rebuild.\n");
			const u3: UserMessage = { role: "user", content: "FOLLOWUP_MSG:POST_CKPT_FOLLOWUP_BBB", timestamp: 3 };
			let rebuiltPayload: unknown;
			const a3 = await coord
				.streamSimple(
					futureModel,
					makeCtx("Workspace rule v2 (changed rule forces rebuild)", [u1, a1, u2, a2, u2b, a2b, u3]),
					{
						sessionId: "pi-sess-ckpt23",
						onPayload: (payload) => {
							rebuiltPayload = payload;
						},
					},
				)
				.result();
			assert.equal(a3.stopReason, "stop");
			assert.notEqual(a3.responseId, a2.responseId, "mountDigest 变更后应重建新会话");
			const payloadStr = JSON.stringify(rebuiltPayload);
			assert.ok(
				payloadStr.includes("NATIVE_CKPT_SUMMARY_V1"),
				`重建会话必须复用后端 Checkpointer 原生摘要，实际载荷=${payloadStr}`,
			);
			assert.ok(
				!payloadStr.includes("PRE_CKPT_HUGE_MARKER_AAA"),
				"压缩前的早期旧历史不得再次倒灌进重建后的新会话",
			);
			assert.ok(payloadStr.includes("CHECKPOINT_STEP_DONE"), "压缩后的近期消息应完整保留");
			assert.ok(payloadStr.includes("POST_CKPT_FOLLOWUP_BBB"), "末尾最新用户提问应完整保留");

			// 第 4a 轮：模拟 Pi 重启（清空内存会话）且分支中存在压缩后 32k 锚点 -> 路径 2 直接分叉已压缩库，仅发送压缩后增量、不重放压缩前旧历史
			await coord.invalidatePiSession("pi-sess-ckpt23");
			const u4: UserMessage = { role: "user", content: "FOLLOWUP_MSG:AFTER_RESTART_CCC", timestamp: 4 };
			let forkRestartPayload: unknown;
			const a4 = await coord
				.streamSimple(
					futureModel,
					makeCtx("Workspace rule v1", [u1, a1, u2, a2, u2b, a2b, u3, a3, u4]),
					{
						sessionId: "pi-sess-ckpt23",
						onPayload: (payload) => {
							forkRestartPayload = payload;
						},
					},
				)
				.result();
			assert.equal(a4.stopReason, "stop");
			const forkRestartStr = JSON.stringify(forkRestartPayload);
			assert.ok(!forkRestartStr.includes("PRE_CKPT_HUGE_MARKER_AAA"), "分叉已压缩库时绝不得倒灌压缩前旧历史");
			assert.ok(forkRestartStr.includes("AFTER_RESTART_CCC"));

			// 第 4b 轮：若分支仅剩压缩前高占用（480k）可分叉锚点且存在更晚的 backendCheckpoint 记录 -> 路径 2 必须跳过过时/满载旧分叉，由路径 3 复用原生摘要重建
			await coord.invalidatePiSession("pi-sess-ckpt23");
			const firstAnchorData = (branchEntries[0] as { data?: { usedTokens?: number } }).data;
			if (firstAnchorData) {
				firstAnchorData.usedTokens = 480_000;
			}
			const secondAnchorData = (
				branchEntries[1] as {
					data?: {
						dbCheckpoint?: unknown;
						backendCheckpoint?: { provenForAutoCompact?: boolean };
					};
				}
			).data;
			assert.equal(
				secondAnchorData?.backendCheckpoint?.provenForAutoCompact,
				true,
				"P0-A: persistTurnAnchor 必须如实持久化已证明检查点的 provenForAutoCompact: true",
			);
			if (secondAnchorData) {
				delete secondAnchorData.dbCheckpoint;
			}
			let skipForkPayload: unknown;
			const a4b = await coord
				.streamSimple(
					futureModel,
					makeCtx("Workspace rule v1", [u1, a1, u2, a2, u2b, a2b, u3, a3, u4]),
					{
						sessionId: "pi-sess-ckpt23",
						onPayload: (payload) => {
							skipForkPayload = payload;
						},
					},
				)
				.result();
			assert.equal(a4b.stopReason, "stop");
			const skipForkStr = JSON.stringify(skipForkPayload);
			assert.ok(skipForkStr.includes("NATIVE_CKPT_SUMMARY_V1"), "跳过过时/满载压缩前旧分叉后应由路径 3 复用后端原生摘要");
			assert.ok(!skipForkStr.includes("PRE_CKPT_HUGE_MARKER_AAA"), "跳过旧分叉重建同样不得倒灌压缩前旧历史");

			// 第 4c 轮（P0-A 路径 3 内存 + 落盘双反例）：
			// 若 provenForAutoCompact 为 false（无论是内存 prevCkpt 还是持久化锚点），路径 3 均绝不得截断丢弃 [0, messageCount) 旧历史
			await coord.invalidatePiSession("pi-sess-ckpt23");
			if (secondAnchorData?.backendCheckpoint) {
				secondAnchorData.backendCheckpoint.provenForAutoCompact = false;
			}
			let unprovenBranchPayload: unknown;
			const a4c = await coord
				.streamSimple(
					futureModel,
					makeCtx("Workspace rule v1", [u1, a1, u2, a2, u2b, a2b, u3, a3, u4]),
					{
						sessionId: "pi-sess-ckpt23",
						onPayload: (payload) => {
							unprovenBranchPayload = payload;
						},
					},
				)
				.result();
			assert.equal(a4c.stopReason, "stop");
			const unprovenBranchStr = JSON.stringify(unprovenBranchPayload);
			assert.ok(
				!unprovenBranchStr.includes("NATIVE_CKPT_SUMMARY_V1"),
				"P0-A: 落盘锚点 provenForAutoCompact=false 时路径 3 绝不得复用旧摘要截断历史",
			);
			assert.ok(
				unprovenBranchStr.includes("PRE_CKPT_HUGE_MARKER_AAA"),
				"P0-A: 拒绝未证明摘要后应常规重放完整历史，不得静默丢弃前序消息",
			);

			// 内存 prevCkpt 同样受 provenForAutoCompact === true 约束：向当前活跃 ledger 注入 strictDigest 匹配但 provenForAutoCompact=false 的检查点，
			// 修改 AGENTS.md 迫使路径 3 重建时同样绝不得截断历史
			const activeLedgerForP0A = (
				coord as unknown as {
					ledgers: Map<string, { backendCheckpoint?: Record<string, unknown> }>;
				}
			).ledgers.get("pi-sess-ckpt23");
			assert.ok(activeLedgerForP0A);
			activeLedgerForP0A!.backendCheckpoint = {
				agySessionId: a2.responseId,
				stepIdx: (branchEntries[1] as { data?: { backendCheckpoint?: { stepIdx: number } } }).data!.backendCheckpoint!.stepIdx,
				messageCount: 3,
				transcriptDigest: computeTranscriptDigest([u1, a1, u2]),
				strictDigest: computeStrictCompactionDigest([u1, a1, u2]),
				summary: "<summary>\nNATIVE_CKPT_SUMMARY_V1: memory unproven\n</summary>",
				provenForAutoCompact: false,
			};
			fs.writeFileSync(agentsMdPath, "# Workspace rule v3\nForce memory prevCkpt path 3 check.\n");
			let unprovenMemPayload: unknown;
			const a4d = await coord
				.streamSimple(
					futureModel,
					makeCtx("Workspace rule v3", [u1, a1, u2, a2, u2b, a2b, u3, a3, u4]),
					{
						sessionId: "pi-sess-ckpt23",
						onPayload: (payload) => {
							unprovenMemPayload = payload;
						},
					},
				)
				.result();
			assert.equal(a4d.stopReason, "stop");
			const unprovenMemStr = JSON.stringify(unprovenMemPayload);
			assert.ok(
				!unprovenMemStr.includes("NATIVE_CKPT_SUMMARY_V1"),
				"P0-A: 内存 prevCkpt 的 provenForAutoCompact=false 时路径 3 同样绝不得复用旧摘要截断历史",
			);
			assert.ok(
				unprovenMemStr.includes("PRE_CKPT_HUGE_MARKER_AAA"),
				"P0-A: 拒绝内存未证明 prevCkpt 后必须保留常规历史重放",
			);
		} finally {
			await coord.dispose();
			fs.rmSync(tmpRoot, { recursive: true, force: true });
		}
	});

	it("高水位锚点(400k/512k)末尾为 toolResult 时走路径 2 分叉复用原轨迹，且热会话中断后无 trailingUsers 仍可原地补发续跑", async () => {
		const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-e2e-tooltail-fork-"));
		const binPath = writeMockAgyExecutable(tmpRoot, { seedTemplateDbOnNew: true });
		const cfg: BridgeConfig = {
			...DEFAULT_BRIDGE_CONFIG,
			toolMode: "pi-tools",
			agyBin: binPath,
			geminiDir: path.join(tmpRoot, ".gemini"),
		};
		const branchEntries: SessionEntry[] = [];
		const trackingPi = {
			...createStubPiApi(),
			appendEntry(customType: string, data: unknown) {
				branchEntries.push({
					type: "custom",
					id: `e-${branchEntries.length + 1}`,
					parentId: branchEntries.length > 0 ? branchEntries[branchEntries.length - 1].id : null,
					timestamp: new Date().toISOString(),
					customType,
					data,
				} as SessionEntry);
			},
		} as unknown as ExtensionAPI;

		const coord = new TurnCoordinator(
			trackingPi,
			new AcpProcessManager(),
			new AgyTurnMirrorBroker(),
			cfg,
		);
		const tools = [
			{
				name: "read",
				description: "read file",
				parameters: { type: "object", properties: { path: { type: "string" } }, required: ["path"] },
			},
			{
				name: "bash",
				description: "run cmd",
				parameters: { type: "object", properties: { command: { type: "string" } }, required: ["command"] },
			},
		];
		coord.setActiveContext({
			cwd: tmpRoot,
			hasUI: false,
			isProjectTrusted: () => true,
			model: TEST_MODEL,
			sessionManager: {
				getSessionId: () => "pi-sess-tooltail",
				getBranch: () => branchEntries,
			},
			ui: { setStatus() {}, notify() {} },
		} as unknown as ExtensionContext);

		try {
			// 1. 建立正常基线、向模拟会话库写入首轮已落盘 steps，并落盘高水位锚点（400,000 / 512k ≈ 78%，旧版 0.72 门槛会直接放弃分叉）
			const u1: UserMessage = { role: "user", content: "FOLLOWUP_MSG:EARLY_ANCHOR_SECRET_881", timestamp: 1 };
			const a1 = await coord
				.streamSimple(TEST_MODEL, normalizeContext({ tools, messages: [u1] }), {
					sessionId: "pi-sess-tooltail",
				})
				.result();
			assert.equal(a1.stopReason, "stop");
			const seededDb = new DatabaseSync(
				path.join(tmpRoot, ".gemini", "antigravity-cli", "conversations", `${a1.responseId}.db`),
			);
			try {
				seededDb
					.prepare("INSERT INTO steps (idx, step_type, status, step_payload) VALUES (0, 14, 3, ?), (1, 15, 3, ?)")
					.run(Buffer.from("EARLY_ANCHOR_SECRET_881"), Buffer.from("Echo -> FOLLOWUP_MSG:EARLY_ANCHOR_SECRET_881"));
			} finally {
				seededDb.close();
			}
			await coord.persistTurnAnchor([u1, a1], "pi-sess-tooltail");
			const anchorData = (
				branchEntries[branchEntries.length - 1] as {
					data?: { usedTokens?: number; dbCheckpoint?: unknown };
				}
			).data;
			assert.ok(anchorData?.dbCheckpoint, "落盘锚点应包含有效 dbCheckpoint");
			anchorData.usedTokens = 400_000;

			// 2. 模拟虚拟路由/进程切换导致无内存热会话，且切回 AGY 时末尾停在 toolResult（无 trailingUsers）
			await coord.invalidatePiSession("pi-sess-tooltail");
			const u2: UserMessage = { role: "user", content: "执行工具然后外部模型报错切回", timestamp: 2 };
			const aTool: AssistantMessage = {
				...a1,
				content: [{ type: "toolCall", id: "call_vr_1", name: "read", arguments: { path: "README.md" } }],
				stopReason: "toolUse",
				timestamp: 3,
			};
			const trTool = {
				role: "toolResult" as const,
				toolCallId: "call_vr_1",
				toolName: "read",
				content: [{ type: "text" as const, text: "TOOL_TAIL_RESULT_CONTENT_772" }],
				isError: false,
				timestamp: 4,
			};
			let forkPayload: unknown;
			const aResumed = await coord
				.streamSimple(
					TEST_MODEL,
					normalizeContext({ tools, messages: [u1, a1, u2, aTool, trTool] }),
					{
						sessionId: "pi-sess-tooltail",
						onPayload: (payload) => {
							forkPayload = payload;
						},
					},
				)
				.result();
			assert.equal(aResumed.stopReason, "toolUse");
			const forkPayloadStr = JSON.stringify(forkPayload);
			assert.ok(
				!forkPayloadStr.includes("EARLY_ANCHOR_SECRET_881"),
				`末尾为 toolResult 且锚点 400k(78%) 时应走路径 2 分叉复用原轨迹，而不应全量重放锚点前历史，实际=${forkPayloadStr}`,
			);
			assert.ok(
				forkPayloadStr.includes("TOOL_TAIL_RESULT_CONTENT_772"),
				"路径 2 分叉后应携带增量 toolResult 续接",
			);
			coord.cancelActiveTurnForPiSession("pi-sess-tooltail");

			// 3. 热会话中工具调用期间中断，后续直接携带已完成 toolResult（无新 user 消息）续跑应原地复用同一热会话
			const s2 = "pi-sess-tooltail-hot";
			const hu0: UserMessage = { role: "user", content: "FOLLOWUP_MSG:热会话基线", timestamp: 10 };
			const ha0 = await coord
				.streamSimple(TEST_MODEL, normalizeContext({ tools, messages: [hu0] }), { sessionId: s2 })
				.result();
			const hotAgyId = ha0.responseId!;

			const hu1: UserMessage = { role: "user", content: "TRIGGER_ABORT_DURING_CONCURRENT_MCP", timestamp: 11 };
			const hStep = await coord
				.streamSimple(TEST_MODEL, normalizeContext({ tools, messages: [hu0, ha0, hu1] }), { sessionId: s2 })
				.result();
			assert.equal(hStep.stopReason, "toolUse");
			const calls = hStep.content.filter((c): c is ToolCall => c.type === "toolCall");
			const readCall = calls.find((c) => c.name === "read")!;
			const bashCall = calls.find((c) => c.name === "bash")!;

			coord.cancelActiveTurnForPiSession(s2);

			const okRead = {
				role: "toolResult" as const,
				toolCallId: readCall.id,
				toolName: "read",
				content: [{ type: "text" as const, text: "HOT_RETRY_READ_OK_553" }],
				isError: false,
				timestamp: 12,
			};
			const okBash = {
				role: "toolResult" as const,
				toolCallId: bashCall.id,
				toolName: "bash",
				content: [{ type: "text" as const, text: "HOT_RETRY_BASH_OK_554" }],
				isError: false,
				timestamp: 13,
			};
			let hotRetryPayload: unknown;
			const hContinued = await coord
				.streamSimple(
					TEST_MODEL,
					normalizeContext({ tools, messages: [hu0, ha0, hu1, hStep, okRead, okBash] }),
					{
						sessionId: s2,
						onPayload: (payload) => {
							hotRetryPayload = payload;
						},
					},
				)
				.result();
			assert.equal(hContinued.stopReason, "toolUse");
			assert.equal(hContinued.responseId, hotAgyId, "仅含已完成 toolResult 续跑时应原地复用同一热会话");
			assert.ok(JSON.stringify(hotRetryPayload).includes("HOT_RETRY_READ_OK_553"));
			assert.ok(JSON.stringify(hotRetryPayload).includes("HOT_RETRY_BASH_OK_554"));
			coord.cancelActiveTurnForPiSession(s2);

			// 4. P1-8 并发工具结果完整性与失败区分：
			// 4a) 并发双工具仅返回 1 个结果（无 trailingUsers）-> 绝不静默原地续跑漏掉第 2 个调用，应退回重建全量重放
			const s3 = "pi-sess-tooltail-incomplete";
			const u3a: UserMessage = { role: "user", content: "FOLLOWUP_MSG:并发完整性基线", timestamp: 20 };
			const a3a = await coord
				.streamSimple(TEST_MODEL, normalizeContext({ tools, messages: [u3a] }), { sessionId: s3 })
				.result();
			const s3AgyId = a3a.responseId!;
			const u3b: UserMessage = { role: "user", content: "TRIGGER_ABORT_DURING_CONCURRENT_MCP", timestamp: 21 };
			const s3ToolStep = await coord
				.streamSimple(TEST_MODEL, normalizeContext({ tools, messages: [u3a, a3a, u3b] }), { sessionId: s3 })
				.result();
			const s3Calls = s3ToolStep.content.filter((c): c is ToolCall => c.type === "toolCall");
			const s3Read = s3Calls.find((c) => c.name === "read")!;
			const s3Bash = s3Calls.find((c) => c.name === "bash")!;
			coord.cancelActiveTurnForPiSession(s3);

			const onlyOneResult = {
				role: "toolResult" as const,
				toolCallId: s3Read.id,
				toolName: "read",
				content: [{ type: "text" as const, text: "ONLY_ONE_CONCURRENT_RES" }],
				isError: false,
				timestamp: 22,
			};
			const incompleteRes = await coord
				.streamSimple(
					TEST_MODEL,
					normalizeContext({ tools, messages: [u3a, a3a, u3b, s3ToolStep, onlyOneResult] }),
					{ sessionId: s3 },
				)
				.result();
			assert.notEqual(
				incompleteRes.responseId,
				s3AgyId,
				"并发双调用仅返回一个工具结果且无新用户追问时，不得原地复用热会话丢弃缺失调用",
			);
			coord.cancelActiveTurnForPiSession(s3);

			// 4b) 并发双工具一个成功、一个真实执行失败（非用户取消）-> 原地续跑且同时保留两个结果及真实失败原因
			const s4 = "pi-sess-tooltail-real-error";
			const u4a: UserMessage = { role: "user", content: "FOLLOWUP_MSG:真实错误保留基线", timestamp: 30 };
			const a4a = await coord
				.streamSimple(TEST_MODEL, normalizeContext({ tools, messages: [u4a] }), { sessionId: s4 })
				.result();
			const s4AgyId = a4a.responseId!;
			const u4b: UserMessage = { role: "user", content: "TRIGGER_ABORT_DURING_CONCURRENT_MCP", timestamp: 31 };
			const s4ToolStep = await coord
				.streamSimple(TEST_MODEL, normalizeContext({ tools, messages: [u4a, a4a, u4b] }), { sessionId: s4 })
				.result();
			const s4Calls = s4ToolStep.content.filter((c): c is ToolCall => c.type === "toolCall");
			const s4Read = s4Calls.find((c) => c.name === "read")!;
			const s4Bash = s4Calls.find((c) => c.name === "bash")!;
			coord.cancelActiveTurnForPiSession(s4);

			let realErrPayload: unknown;
			const realErrRes = await coord
				.streamSimple(
					TEST_MODEL,
					normalizeContext({
						tools,
						messages: [
							u4a,
							a4a,
							u4b,
							s4ToolStep,
							{
								role: "toolResult",
								toolCallId: s4Read.id,
								toolName: "read",
								content: [{ type: "text", text: "READ_OK_FOR_ERR_PAIR" }],
								isError: false,
								timestamp: 32,
							},
							{
								role: "toolResult",
								toolCallId: s4Bash.id,
								toolName: "bash",
								content: [{ type: "text", text: "ENOENT: command target missing" }],
								isError: true,
								timestamp: 33,
							},
						],
					}),
					{
						sessionId: s4,
						onPayload: (payload) => {
							realErrPayload = payload;
						},
					},
				)
				.result();
			assert.equal(realErrRes.responseId, s4AgyId, "并发双调用均已完结（含真实执行错误）时应原地续跑");
			const realErrPayloadStr = JSON.stringify(realErrPayload);
			assert.ok(realErrPayloadStr.includes("READ_OK_FOR_ERR_PAIR"));
			assert.ok(
				realErrPayloadStr.includes("ENOENT: command target missing"),
				"并发工具中的真实执行失败原因必须完整补发给模型",
			);
			assert.ok(realErrPayloadStr.includes('status=\\"error\\"') || realErrPayloadStr.includes('status="error"'));
			coord.cancelActiveTurnForPiSession(s4);

			// 5. P1-10 路径 2 分叉总预算核算：80k 模型（gpt-oss-120b-medium）、50k 锚点（18k 余量）+ 120k 字符超大工具结果 -> 必须跳过分叉改走路径 3
			const smallWindowModel: Model<Api> = {
				...TEST_MODEL,
				id: "gpt-oss-120b-medium",
				name: "GPT-OSS 120B (Medium)",
				contextWindow: 80_000,
			};
			const s5 = "pi-sess-fork-budget-overflow";
			const s5BranchEntries: SessionEntry[] = [];
			const s5Pi = {
				...createStubPiApi(),
				appendEntry(customType: string, data: unknown) {
					s5BranchEntries.push({
						type: "custom",
						id: `s5-entry-${s5BranchEntries.length + 1}`,
						parentId: null,
						timestamp: new Date().toISOString(),
						customType,
						data,
					} as unknown as SessionEntry);
				},
			} as unknown as ExtensionAPI;
			const coordSmall = new TurnCoordinator(
				s5Pi,
				new AcpProcessManager(),
				new AgyTurnMirrorBroker(),
				cfg,
			);
			coordSmall.setActiveContext({
				cwd: tmpRoot,
				hasUI: false,
				isProjectTrusted: () => true,
				model: smallWindowModel,
				sessionManager: {
					getSessionId: () => s5,
					getBranch: () => s5BranchEntries,
				},
				ui: { setStatus() {}, notify() {} },
			} as unknown as ExtensionContext);
			try {
				const su1: UserMessage = { role: "user", content: "FOLLOWUP_MSG:SMALL_WIN_ANCHOR_MARKER_88", timestamp: 40 };
				const sa1 = await coordSmall
					.streamSimple(smallWindowModel, normalizeContext({ tools, messages: [su1] }), { sessionId: s5 })
					.result();
				const dbPathS5 = path.join(cfg.geminiDir, "antigravity-cli", "conversations", `${sa1.responseId!}.db`);
				if (fs.existsSync(dbPathS5)) {
					const dbS5 = new DatabaseSync(dbPathS5);
					dbS5.prepare("INSERT OR IGNORE INTO steps (idx, step_type, status, step_payload) VALUES (1, 15, 3, ?)").run(Buffer.from("ok"));
					dbS5.close();
				}
				await coordSmall.persistTurnAnchor([su1, sa1], s5);
				const s5Anchor = (s5BranchEntries[s5BranchEntries.length - 1] as { data?: { usedTokens?: number } }).data;
				assert.ok(s5Anchor);
				s5Anchor.usedTokens = 50_000;

				await coordSmall.invalidatePiSession(s5);
				const hugeToolResult: ToolResultMessage = {
					role: "toolResult",
					toolCallId: "tc-huge-120k",
					toolName: "read",
					content: [{ type: "text", text: `HUGE_RESULT_HEAD_${"0123456789abcdef".repeat(7_500)}_HUGE_RESULT_TAIL` }],
					isError: false,
					timestamp: 43,
				};
				const s5ToolAsst: AssistantMessage = {
					role: "assistant",
					api: "antigravity-acp",
					provider: "antigravity",
					model: smallWindowModel.id,
					content: [{ type: "toolCall", id: "tc-huge-120k", name: "read", arguments: { path: "big.log" } }],
					usage: sa1.usage,
					stopReason: "toolUse",
					timestamp: 42,
				};
				let overflowFallbackPayload: unknown;
				const s5Res = await coordSmall
					.streamSimple(
						smallWindowModel,
						normalizeContext({
							tools,
							messages: [
								su1,
								sa1,
								{ role: "user", content: "读大文件", timestamp: 41 },
								s5ToolAsst,
								hugeToolResult,
							],
						}),
						{
							sessionId: s5,
							onPayload: (payload) => {
								overflowFallbackPayload = payload;
							},
						},
					)
					.result();
				const s5PayloadStr = JSON.stringify(overflowFallbackPayload);
				assert.ok(
					s5PayloadStr.includes("SMALL_WIN_ANCHOR_MARKER_88"),
					`80k 窗口 50k 锚点(18k 余量)遭遇 120k 工具结果时，路径 2 必须跳过分叉改走路径 3 重建（完整重放包含首轮锚点标记），实际=${s5PayloadStr.slice(0, 400)}`,
				);
				assert.notEqual(s5Res.responseId, sa1.responseId);

				// P1-7: 锚点缺失 usedTokens（undefined）时遭遇超长增量（> 80k 窗口）同样必须触发保守预算保护，跳过路径 2 分叉改走路径 3 重建
				delete s5Anchor.usedTokens;
				await coordSmall.invalidatePiSession(s5);
				let unknownUsedFallbackPayload: unknown;
				const s5UnknownUsedRes = await coordSmall
					.streamSimple(
						smallWindowModel,
						normalizeContext({
							tools,
							messages: [
								su1,
								sa1,
								{ role: "user", content: "读超大未知水位文件", timestamp: 44 },
								s5ToolAsst,
								{
									...hugeToolResult,
									content: [
										{
											type: "text",
											text: `UNKNOWN_USED_HUGE_HEAD_${"0123456789abcdef".repeat(22_000)}_UNKNOWN_USED_HUGE_TAIL`,
										},
									],
								},
							],
						}),
						{
							sessionId: s5,
							onPayload: (payload) => {
								unknownUsedFallbackPayload = payload;
							},
						},
					)
					.result();
				const unknownUsedPayloadStr = JSON.stringify(unknownUsedFallbackPayload);
				assert.ok(
					unknownUsedPayloadStr.includes("SMALL_WIN_ANCHOR_MARKER_88"),
					`P1-7: 缺失 usedTokens 的 80k 锚点遭遇超长增量时必须跳过分叉改走路径 3 全量重建，实际=${unknownUsedPayloadStr.slice(0, 400)}`,
				);
				assert.notEqual(s5UnknownUsedRes.responseId, sa1.responseId);
			} finally {
				await coordSmall.dispose();
			}
		} finally {
			await coord.dispose();
			fs.rmSync(tmpRoot, { recursive: true, force: true });
		}
	});

	it("AGY 原生 step_type=23 Checkpointer 与 Pi 自动压缩双端竞态协同：P0-1 可信覆盖证明、P0-2 严格摘要与真虚拟路由归属、P1-1 真实活跃工具循环、P1-2 轮询与确认竞态、P1-3 取消识别、P1-6 跨重启防重及 P2-4 TTL 自动扩容", async () => {
		const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-e2e-dual-compact-"));
		const binPath = writeMockAgyExecutable(tmpRoot, { seedTemplateDbOnNew: true });
		const cfg: BridgeConfig = {
			...DEFAULT_BRIDGE_CONFIG,
			toolMode: "pi-tools",
			agyBin: binPath,
			geminiDir: path.join(tmpRoot, ".gemini"),
		};
		const branchEntries: SessionEntry[] = [];
		const stubPi = {
			...createStubPiApi(),
			appendEntry(customType: string, data: unknown) {
				branchEntries.push({
					type: "custom",
					id: `anchor-${branchEntries.length + 1}`,
					parentId: null,
					timestamp: new Date().toISOString(),
					customType,
					data,
				} as unknown as SessionEntry);
			},
		} as unknown as ExtensionAPI;
		const coord = new TurnCoordinator(
			stubPi,
			new AcpProcessManager(),
			new AgyTurnMirrorBroker(),
			cfg,
		);
		let projectedEntries: Array<{
			sourceEntry: { id: string; type: string };
			messages: Array<UserMessage | AssistantMessage | ToolResultMessage>;
		}> = [];
		const buildProjection = () => ({
			entries: projectedEntries,
			messages: projectedEntries.flatMap((pe) => pe.messages),
		});
		const runtimeModel: Model<Api> = { ...TEST_MODEL, contextWindow: 512_000 };
		const activeCtx = {
			cwd: tmpRoot,
			hasUI: false,
			isProjectTrusted: () => true,
			model: runtimeModel,
			sessionManager: {
				getSessionId: () => "pi-sess-dual-compact",
				getBranch: () => branchEntries,
				buildSessionProjection: buildProjection,
			},
			ui: { setStatus() {}, notify() {} },
		} as unknown as ExtensionContext;
		coord.setActiveContext(activeCtx);

		const makeAutoCompactEvent = (
			firstKeptEntryId: string,
			tokensBefore = 512_000,
			reason: "threshold" | "overflow" | "manual" = "threshold",
			signal?: AbortSignal,
		): SessionBeforeCompactEvent =>
			({
				type: "session_before_compact",
				reason,
				willRetry: false,
				branchEntries,
				preparation: {
					firstKeptEntryId,
					tokensBefore,
					messagesToSummarize: [],
					turnPrefixMessages: [],
					isSplitTurn: false,
					fileOps: { read: new Set<string>(), written: new Set<string>(), edited: new Set<string>() },
				},
				signal: signal ?? new AbortController().signal,
			}) as unknown as SessionBeforeCompactEvent;

		const encVarint = (n: number): number[] => {
			const out: number[] = [];
			let v = n;
			while (v >= 0x80) {
				out.push((v & 0x7f) | 0x80);
				v = Math.floor(v / 128);
			}
			out.push(v);
			return out;
		};
		const encodeCheckpointPayload = (summaryText: string): Buffer => {
			const sumBuf = Buffer.from(summaryText, "utf8");
			const f5 = Buffer.concat([Buffer.from([...encVarint((5 << 3) | 2), ...encVarint(sumBuf.length)]), sumBuf]);
			return Buffer.concat([Buffer.from([...encVarint((30 << 3) | 2), ...encVarint(f5.length)]), f5]);
		};

		type InternalLedger = {
			agySessionId: string;
			usedTokens?: number;
			syncedMessageCount: number;
			syncedTranscriptDigest: string;
			syncedStrictDigest?: string;
			lastObservedCheckpointStepIdx: number;
			lastSyncedToPiCheckpointStepIdx?: number;
			backendCheckpoint?: {
				agySessionId: string;
				stepIdx: number;
				messageCount: number;
				transcriptDigest: string;
				strictDigest?: string;
				summary?: string;
				provenForAutoCompact?: boolean;
			};
			failedTurnSyncedPrefix?: {
				messageCount: number;
				transcriptDigest: string;
				strictDigest?: string;
				lastAssistantToolCallIds?: string[];
			};
			inTurnSyncedPrefix?: {
				messageCount: number;
				transcriptDigest: string;
				strictDigest?: string;
				lastAssistantToolCallIds?: string[];
			};
			lastStepContext?: {
				preStepMaxStepIdx: number;
				preTurnSyncedCount: number;
				inputMessageCount: number;
				inputTranscriptDigest: string;
				inputStrictDigest: string;
			};
			verifiedStepBoundaries: Array<{
				maxStepIdx: number;
				messageCount: number;
				transcriptDigest: string;
				strictDigest: string;
			}>;
		};

		const getLedger = (sessionKey = "pi-sess-dual-compact"): InternalLedger => {
			const l = (coord as unknown as { ledgers: Map<string, InternalLedger> }).ledgers.get(sessionKey);
			assert.ok(l, `expected ledger for ${sessionKey}`);
			return l;
		};

		const hostTools: Tool[] = [
			{
				name: "read",
				description: "Read file",
				parameters: {
					type: "object",
					properties: { path: { type: "string" } },
					required: ["path"],
				} as unknown as Tool["parameters"],
			},
		];

		try {
			clearObservedModelLimits();

			// 1. 第 1 轮触发 AGY 原生 step_type=23 Checkpointer（摘要 NATIVE_CKPT_SUMMARY_V1，输入前缀仅覆盖 u1）
			const u1: UserMessage = { role: "user", content: "TRIGGER_NATIVE_CHECKPOINT_CYCLE", timestamp: 1 };
			const a1 = await coord
				.streamSimple(activeCtx.model!, normalizeContext({ messages: [u1] }), {
					sessionId: "pi-sess-dual-compact",
				})
				.result();
			assert.equal(a1.stopReason, "stop");
			const originalAgySessionId = a1.responseId!;

			// 2. P0-1 覆盖范围真隔离测试：连续走完第 2 轮使 4 条消息 [u1, a1, uExtra, aExtra] 全部真实同步到同一 ledger，
			//    使 allVisible.length === ledger.syncedMessageCount 且 strictDigest 完全匹配，但 ckpt 仅覆盖前 1 条；
			//    准备丢弃前 3 条（e-a2 起保留）时唯一因 ckpt.messageCount < discardedCount 被拒绝；
			//    对照仅丢弃前 1 条（e-a1 起保留）时立即通过！
			const uExtra: UserMessage = { role: "user", content: "FOLLOWUP_MSG:第2轮同步消息", timestamp: 10 };
			const aExtra = await coord
				.streamSimple(activeCtx.model!, normalizeContext({ messages: [u1, a1, uExtra] }), {
					sessionId: "pi-sess-dual-compact",
				})
				.result();
			assert.equal(aExtra.responseId, originalAgySessionId);
			projectedEntries = [
				{ sourceEntry: { id: "e-u1", type: "message" }, messages: [u1] },
				{ sourceEntry: { id: "e-a1", type: "message" }, messages: [a1] },
				{ sourceEntry: { id: "e-u2", type: "message" }, messages: [uExtra] },
				{ sourceEntry: { id: "e-a2", type: "message" }, messages: [aExtra] },
			];
			const ledger1 = getLedger();
			assert.equal(ledger1.syncedMessageCount, 4, "前置校验：4 条消息必须全部处于已同步状态以隔离覆盖范围条件");
			assert.equal(ledger1.backendCheckpoint?.messageCount, 1, "前置校验：原生检查点仅覆盖第 1 轮输入 u1");
			const rejectedByCoverageOnly = await coord.tryProvideBackendCompactionForAutoCompact(
				makeAutoCompactEvent("e-a2"),
				activeCtx,
			);
			assert.equal(
				rejectedByCoverageOnly,
				undefined,
				"P0-1: 全部 4 条消息均已同步，但检查点仅覆盖 1 条 < Pi 丢弃 3 条时必须被覆盖边界单独拦截",
			);
			// 同 4 消息状态下的正向对照：仅丢弃第 1 条（e-a1 起保留，discardedCount=1 <= ckpt.messageCount=1）必须立即通过，严格证明上述拒绝仅因覆盖范围不足
			const acceptedSame4MsgControl = await coord.tryProvideBackendCompactionForAutoCompact(
				makeAutoCompactEvent("e-a1"),
				activeCtx,
			);
			assert.ok(
				acceptedSame4MsgControl?.compaction?.summary.includes("NATIVE_CKPT_SUMMARY_V1"),
				"P0-1 正向对照: 同一 4 条已同步投影仅丢弃第 1 条（覆盖充足）时必须通过",
			);
			coord.handleSessionCompactFailed(activeCtx);

			// 3. P0-1 独立反例 B（保留真实自然产生的 verifiedStepBoundaries，绝不手清！）：
			//    第 2/3 轮未新增 SQLite step 时，陈旧消费水位 idx=1 绝不得被连续绑定给 4/6 条消息；
			//    在 DB idx=2 放入旧检查点 + idx=3 放入新用户输入，Pi 已同步 6 条并准备丢弃前 4 条 -> 必须严格拒绝！
			const u3Sync: UserMessage = { role: "user", content: "FOLLOWUP_MSG:第3轮同步消息", timestamp: 12 };
			const a3Sync = await coord
				.streamSimple(activeCtx.model!, normalizeContext({ messages: [u1, a1, uExtra, aExtra, u3Sync] }), {
					sessionId: "pi-sess-dual-compact",
				})
				.result();
			assert.equal(a3Sync.responseId, originalAgySessionId);
			assert.equal(
				ledger1.verifiedStepBoundaries.some((b) => b.messageCount > 2),
				false,
				`P0-1 反例 B: 未新增 SQLite step 时，旧消费水位绝不得绑定给 4/6 条消息，实际=${JSON.stringify(ledger1.verifiedStepBoundaries.map((b) => [b.maxStepIdx, b.messageCount]))}`,
			);
			const sixMsgs = [u1, a1, uExtra, aExtra, u3Sync, a3Sync];
			projectedEntries = [
				{ sourceEntry: { id: "e-u1", type: "message" }, messages: [u1] },
				{ sourceEntry: { id: "e-a1", type: "message" }, messages: [a1] },
				{ sourceEntry: { id: "e-u2", type: "message" }, messages: [uExtra] },
				{ sourceEntry: { id: "e-a2", type: "message" }, messages: [aExtra] },
				{ sourceEntry: { id: "e-u3", type: "message" }, messages: [u3Sync] },
				{ sourceEntry: { id: "e-a3", type: "message" }, messages: [a3Sync] },
			];
			const dbPathDual = path.join(cfg.geminiDir, "antigravity-cli", "conversations", `${originalAgySessionId}.db`);
			const dbP01 = new DatabaseSync(dbPathDual);
			dbP01.prepare("DELETE FROM steps").run();
			dbP01
				.prepare("INSERT INTO steps (idx, step_type, status, step_payload) VALUES (2, 23, 3, ?)")
				.run(encodeCheckpointPayload("<summary>First turn only</summary>"));
			dbP01
				.prepare("INSERT INTO steps (idx, step_type, status, step_payload) VALUES (3, 14, 3, ?)")
				.run(Buffer.from("later-user-step"));
			dbP01.close();
			ledger1.lastObservedCheckpointStepIdx = -1;
			ledger1.backendCheckpoint = undefined;
			const rejectedStaleDbCkpt = await coord.tryProvideBackendCompactionForAutoCompact(
				makeAutoCompactEvent("e-u3"),
				activeCtx,
			);
			assert.equal(
				rejectedStaleDbCkpt,
				undefined,
				"P0-1 反例 B: 保留真实边界下，DB 检查点 idx=2 后仍有新步 idx=3 时，绝不得认定其覆盖 6 条已同步消息并放行丢弃前 4 条",
			);
			const ckptAfterP01 = getLedger().backendCheckpoint;
			assert.ok(
				!ckptAfterP01 || ckptAfterP01.messageCount <= 2,
				"P0-1 反例 B: 最多只可证明早期检查点覆盖已落盘的前 2 条，绝不得错绑 6 条",
			);

			// 3a-2. P0-1 反例 C / C2 / C3 / C4（第四轮复审核心反例完整固化）：
			//       保留自然边界 [[2, 2]]（Turn 1 落盘 idx=0(14),1(23),2(15)），Turns 2-3 未在 SQLite 写入新输入或生成步：
			//       - 反例 C：仅在末尾追加 idx=3 step_type=23（摘要 FIRST_TURN_ONLY），绝不得认定覆盖 5 条并放行丢弃前 4 条；
			//       - 反例 C2：在 idx=3 塞无关 step_type=101 + idx=4 step_type=23，仍必须严格拒绝；
			//       - 反例 C3：在 idx=3 塞旧内容 step_type=14（内容不匹配第 3 轮文本）+ idx=4 step_type=23，仍必须严格拒绝；
			//       - 反例 C4：persistTurnAnchor 遇到末尾仅新增 step_type=23/101（无新 step_type=15）时绝不登记假边界；
			//       - 抗变异：历史边界严格单调保护（last && maxStepIdx <= last.maxStepIdx）在无 lastStepContext 时仍独立拦截回退/重复步号。
			const dbP01C = new DatabaseSync(dbPathDual);
			dbP01C.prepare("DELETE FROM steps").run();
			dbP01C
				.prepare("INSERT INTO steps (idx, step_type, status, step_payload) VALUES (0, 14, 3, ?)")
				.run(encodeUserInputStepPayload("TRIGGER_NATIVE_CHECKPOINT_CYCLE"));
			dbP01C
				.prepare("INSERT INTO steps (idx, step_type, status, step_payload) VALUES (1, 23, 3, ?)")
				.run(encodeCheckpointPayload("<summary>TURN1_ORIG</summary>"));
			dbP01C
				.prepare("INSERT INTO steps (idx, step_type, status, step_payload) VALUES (2, 15, 3, NULL)")
				.run();
			dbP01C
				.prepare("INSERT INTO steps (idx, step_type, status, step_payload) VALUES (3, 23, 3, ?)")
				.run(encodeCheckpointPayload("<summary>FIRST_TURN_ONLY</summary>"));
			dbP01C.close();
			ledger1.lastObservedCheckpointStepIdx = -1;
			ledger1.backendCheckpoint = undefined;
			const rejectedCounterexampleC = await coord.tryProvideBackendCompactionForAutoCompact(
				makeAutoCompactEvent("e-u3"),
				activeCtx,
			);
			assert.equal(
				rejectedCounterexampleC,
				undefined,
				"P0-1 反例 C: 末尾仅新增 step_type=23（无当步输入落盘且前序断裂）绝不得签发 FIRST_TURN_ONLY 覆盖前 4 条",
			);
			const ckptAfterC = getLedger().backendCheckpoint;
			assert.ok(
				!ckptAfterC || ckptAfterC.messageCount <= 2,
				"P0-1 反例 C: 覆盖范围必须退回已验证历史边界（<=2）",
			);

			// 反例 C2：中间仅插入无关 step_type=101 + step_type=23
			const dbP01C2 = new DatabaseSync(dbPathDual);
			dbP01C2.prepare("DELETE FROM steps WHERE idx >= 3").run();
			dbP01C2
				.prepare("INSERT INTO steps (idx, step_type, status, step_payload) VALUES (3, 101, 3, ?)")
				.run(Buffer.from("ephemeral-status-step"));
			dbP01C2
				.prepare("INSERT INTO steps (idx, step_type, status, step_payload) VALUES (4, 23, 3, ?)")
				.run(encodeCheckpointPayload("<summary>FIRST_TURN_ONLY_C2</summary>"));
			dbP01C2.close();
			ledger1.lastObservedCheckpointStepIdx = -1;
			ledger1.backendCheckpoint = undefined;
			assert.equal(
				await coord.tryProvideBackendCompactionForAutoCompact(makeAutoCompactEvent("e-u3"), activeCtx),
				undefined,
				"P0-1 反例 C2: 无关 step_type=101 绝不得充当本步用户输入落盘证明",
			);

			// 反例 C3：中间插入内容为旧轮次的伪造 step_type=14（不含本轮第 3 轮文本）+ step_type=23
			const dbP01C3 = new DatabaseSync(dbPathDual);
			dbP01C3.prepare("DELETE FROM steps WHERE idx >= 3").run();
			dbP01C3
				.prepare("INSERT INTO steps (idx, step_type, status, step_payload) VALUES (3, 14, 3, ?)")
				.run(encodeUserInputStepPayload("UNRELATED_OLD_PROMPT_TEXT"));
			dbP01C3
				.prepare("INSERT INTO steps (idx, step_type, status, step_payload) VALUES (4, 23, 3, ?)")
				.run(encodeCheckpointPayload("<summary>FIRST_TURN_ONLY_C3</summary>"));
			dbP01C3.close();
			ledger1.lastObservedCheckpointStepIdx = -1;
			ledger1.backendCheckpoint = undefined;
			assert.equal(
				await coord.tryProvideBackendCompactionForAutoCompact(makeAutoCompactEvent("e-u3"), activeCtx),
				undefined,
				"P0-1 反例 C3: step_type=14 解码文本不匹配本步输入时绝不得采信路径 B",
			);

			// 反例 C4：persistTurnAnchor 仅见到末尾新增 step_type=23 / 101（无新 step_type=15）时绝不把 6 条消息绑定成新边界
			const boundariesBeforePersist = ledger1.verifiedStepBoundaries.length;
			await coord.persistTurnAnchor(sixMsgs, "pi-sess-dual-compact");
			assert.equal(
				ledger1.verifiedStepBoundaries.length,
				boundariesBeforePersist,
				"P0-1 反例 C4: persistTurnAnchor 在无新完成 step_type=15 推进时绝不得登记假边界",
			);

			// P0-1 第五轮反例 1：复制第 1 轮已完成 step_type=15 到 idx=3 再调用 persistTurnAnchor(sixMsgs)，
			// 因前序历史断裂且无第 3 轮输入与回复归属，verifiedStepBoundaries 必须维持 [[2,2]] 绝不扩张为 [3,6]，丢弃前 4 条仍拒绝！
			const dbP01Copy15 = new DatabaseSync(dbPathDual);
			dbP01Copy15.prepare("DELETE FROM steps WHERE idx >= 3").run();
			dbP01Copy15
				.prepare("INSERT INTO steps (idx, step_type, status, step_payload) VALUES (3, 15, 3, ?)")
				.run(encodePlannerResponseStepPayload("CHECKPOINT_STEP_DONE"));
			dbP01Copy15.close();
			await coord.persistTurnAnchor(sixMsgs, "pi-sess-dual-compact");
			assert.deepEqual(
				ledger1.verifiedStepBoundaries.map((b) => [b.maxStepIdx, b.messageCount]),
				[[2, 2]],
				"P0-1 第五轮反例 1: 复制旧已完成 step_type=15 到 idx=3 后 persistTurnAnchor 绝不得把边界扩至 [3,6]",
			);
			const dbP01Copy15Ckpt = new DatabaseSync(dbPathDual);
			dbP01Copy15Ckpt
				.prepare("INSERT INTO steps (idx, step_type, status, step_payload) VALUES (4, 23, 3, ?)")
				.run(encodeCheckpointPayload("<summary>FIRST_TURN_ONLY</summary>"));
			dbP01Copy15Ckpt.close();
			ledger1.lastObservedCheckpointStepIdx = -1;
			ledger1.backendCheckpoint = undefined;
			assert.equal(
				await coord.tryProvideBackendCompactionForAutoCompact(makeAutoCompactEvent("e-u3"), activeCtx),
				undefined,
				"P0-1 第五轮反例 1: 存在复制旧 step_type=15 + 新 step_type=23 时丢弃前 4 条必须拒绝",
			);

			// P0-1 第五轮反例 2：保存锚点（syncedMessageCount=6 但真实 verifiedStepBoundary 仅 [2,2]）后失效并恢复原物理会话（路径 1 精确 resume），
			// 恢复后的 verifiedStepBoundaries 必须保持 [[2,2]] 而非错误推定为 [[2,6]]，且丢弃前 4 条仍严格拒绝！
			const resumeTestPiSid = "pi-sess-p01-resume-isolated";
			const rU1: UserMessage = { role: "user", content: "TRIGGER_NATIVE_CHECKPOINT_CYCLE", timestamp: 21 };
			const rA1 = await coord
				.streamSimple(activeCtx.model!, normalizeContext({ messages: [rU1] }), { sessionId: resumeTestPiSid })
				.result();
			const resumeOrigAgyId = rA1.responseId!;
			const rU2: UserMessage = { role: "user", content: "FOLLOWUP_MSG:resume-turn-2", timestamp: 22 };
			const rA2 = await coord
				.streamSimple(activeCtx.model!, normalizeContext({ messages: [rU1, rA1, rU2] }), { sessionId: resumeTestPiSid })
				.result();
			const rU3: UserMessage = { role: "user", content: "FOLLOWUP_MSG:resume-turn-3", timestamp: 23 };
			const rA3 = await coord
				.streamSimple(activeCtx.model!, normalizeContext({ messages: [rU1, rA1, rU2, rA2, rU3] }), {
					sessionId: resumeTestPiSid,
				})
				.result();
			const resumeSixMsgs = [rU1, rA1, rU2, rA2, rU3, rA3];
			const branchLenBeforeResumeSave = branchEntries.length;
			await coord.persistTurnAnchor(resumeSixMsgs, resumeTestPiSid);
			const capturedBranchEntriesForResume = branchEntries.slice(branchLenBeforeResumeSave);
			const savedResumeAnchor = capturedBranchEntriesForResume[capturedBranchEntriesForResume.length - 1] as {
				data?: { messageCount?: number; verifiedStepBoundary?: { maxStepIdx: number; messageCount: number } };
			};
			assert.equal(savedResumeAnchor?.data?.messageCount, 6);
			assert.deepEqual(
				[savedResumeAnchor?.data?.verifiedStepBoundary?.maxStepIdx, savedResumeAnchor?.data?.verifiedStepBoundary?.messageCount],
				[2, 2],
				"P0-1 第五轮反例 2: 持久化锚点必须严格分离 syncedMessageCount(6) 与 verifiedStepBoundary([2,2])",
			);
			const origGetBranch = activeCtx.sessionManager.getBranch;
			(activeCtx.sessionManager as unknown as { getBranch: () => SessionEntry[] }).getBranch = () =>
				capturedBranchEntriesForResume;
			try {
				await coord.invalidatePiSession(resumeTestPiSid);
				const rU4: UserMessage = { role: "user", content: "FOLLOWUP_MSG:第4轮恢复续跑", timestamp: 24 };
				const rA4 = await coord
					.streamSimple(activeCtx.model!, normalizeContext({ messages: [...resumeSixMsgs, rU4] }), {
						sessionId: resumeTestPiSid,
					})
					.result();
				assert.equal(rA4.responseId, resumeOrigAgyId, "路径 1 精确恢复应保留同一物理 AGY UUID");
				const resumedLedger = getLedger(resumeTestPiSid);
				assert.deepEqual(
					resumedLedger.verifiedStepBoundaries.map((b) => [b.maxStepIdx, b.messageCount]),
					[[2, 2]],
					"P0-1 第五轮反例 2: 路径 1 恢复原会话后绝不得通过 initialMaxStepIdx + priorHistory.length 臆造 [2,6] 覆盖边界",
				);
				const resumeDbPath = path.join(cfg.geminiDir, "antigravity-cli", "conversations", `${resumeOrigAgyId}.db`);
				const dbAfterResumeCkpt = new DatabaseSync(resumeDbPath);
				dbAfterResumeCkpt
					.prepare("INSERT INTO steps (idx, step_type, status, step_payload) VALUES (3, 23, 3, ?)")
					.run(encodeCheckpointPayload("<summary>FIRST_TURN_ONLY</summary>"));
				dbAfterResumeCkpt.close();
				resumedLedger.lastObservedCheckpointStepIdx = -1;
				resumedLedger.backendCheckpoint = undefined;
				const resumeEntries: Array<{
					sourceEntry: { id: string; type: string };
					messages: Array<UserMessage | AssistantMessage | ToolResultMessage>;
				}> = [
					{ sourceEntry: { id: "r-u1", type: "message" }, messages: [rU1] },
					{ sourceEntry: { id: "r-a1", type: "message" }, messages: [rA1] },
					{ sourceEntry: { id: "r-u2", type: "message" }, messages: [rU2] },
					{ sourceEntry: { id: "r-a2", type: "message" }, messages: [rA2] },
					{ sourceEntry: { id: "r-u3", type: "message" }, messages: [rU3] },
					{ sourceEntry: { id: "r-a3", type: "message" }, messages: [rA3] },
					{ sourceEntry: { id: "r-u4", type: "message" }, messages: [rU4] },
					{ sourceEntry: { id: "r-a4", type: "message" }, messages: [rA4] },
				];
				const resumedCtx = {
					...activeCtx,
					sessionManager: {
						...activeCtx.sessionManager,
						getSessionId: () => resumeTestPiSid,
						buildSessionProjection: () => ({
							entries: resumeEntries,
							messages: resumeEntries.flatMap((e) => e.messages),
						}),
					},
				} as unknown as ExtensionContext;
				assert.equal(
					await coord.tryProvideBackendCompactionForAutoCompact(makeAutoCompactEvent("r-u3"), resumedCtx),
					undefined,
					"P0-1 第五轮反例 2: 路径 1 恢复后丢弃前 4 条绝不得误签发 FIRST_TURN_ONLY",
				);
			} finally {
				(activeCtx.sessionManager as unknown as { getBranch: () => SessionEntry[] }).getBranch = origGetBranch;
			}

			// P0-2 第五轮 6 类弱证明反例逐一验证（完整正文、纯图片哈希、双工具全集、精确 ID 边界、双连续用户输入、端到端尾部追加文本）
			const p02Sid = "p02-strict-input-evidence-db";
			const p02DbPath = path.join(cfg.geminiDir, "antigravity-cli", "conversations", `${p02Sid}.db`);
			const resetP02Db = (
				rows: Array<{ idx: number; stepType: number; payload: Buffer }>,
			) => {
				fs.rmSync(p02DbPath, { force: true });
				const d = new DatabaseSync(p02DbPath);
				d.exec("CREATE TABLE steps (idx integer PRIMARY KEY, step_type integer, status integer, step_payload blob, metadata blob);");
				for (const r of rows) {
					d.prepare("INSERT INTO steps (idx, step_type, status, step_payload, metadata) VALUES (?, ?, 3, ?, NULL)").run(
						r.idx,
						r.stepType,
						r.payload,
					);
				}
				d.close();
			};
			const encTool132 = (callId: string, outText: string, toolName?: string): Buffer => {
				const encV = (n: number): number[] => {
					const out: number[] = [];
					let v = n;
					while (v >= 0x80) {
						out.push((v & 0x7f) | 0x80);
						v = Math.floor(v / 128);
					}
					out.push(v);
					return out;
				};
				const bytesF = (fn: number, buf: Buffer | string) => {
					const b = Buffer.isBuffer(buf) ? buf : Buffer.from(buf, "utf8");
					return Buffer.concat([Buffer.from([...encV((fn << 3) | 2), ...encV(b.length)]), b]);
				};
				const tcInner = toolName
					? Buffer.concat([bytesF(1, callId), bytesF(2, toolName)])
					: bytesF(1, callId);
				const meta = bytesF(4, tcInner);
				const f140 = bytesF(2, bytesF(1, outText));
				return Buffer.concat([bytesF(5, meta), bytesF(140, f140)]);
			};

			// P0-2 (1): 前 128 字符相同、后文不同 -> 必须拒绝
			const prefix128 = "X".repeat(130);
			resetP02Db([
				{ idx: 1, stepType: 14, payload: encodeUserInputStepPayload(`${prefix128}_SQLITE_DIFFERENT_TAIL`) },
				{ idx: 2, stepType: 23, payload: encodeCheckpointPayload("<summary>S</summary>") },
			]);
			assert.equal(
				await verifyStepInputPersistedBeforeCheckpoint(cfg, p02Sid, 0, 2, {
					userMessages: [{ textParts: [`${prefix128}_EXPECTED_TAIL`], imageHashes: [] }],
					toolResults: [],
					hasUnexpectedRoles: false,
				}),
				false,
				"P0-2 (1): 前 128 字符相同但后文不同必须拒绝",
			);

			// P0-2 (2): 纯图片输入，SQLite 仅有无关文本 -> 拒绝；带精确 f19.f9 图片字节 -> 通过
			const rawImgBytes = Buffer.from([0x89, 0x50, 0x4e, 0x47, 1, 2, 3, 4]);
			const rawImgHash = crypto.createHash("sha256").update(rawImgBytes).digest("hex");
			resetP02Db([
				{ idx: 1, stepType: 14, payload: encodeUserInputStepPayload("UNRELATED_TEXT_ONLY") },
				{ idx: 2, stepType: 23, payload: encodeCheckpointPayload("<summary>S</summary>") },
			]);
			assert.equal(
				await verifyStepInputPersistedBeforeCheckpoint(cfg, p02Sid, 0, 2, {
					userMessages: [{ textParts: [], imageHashes: [rawImgHash] }],
					toolResults: [],
					hasUnexpectedRoles: false,
				}),
				false,
				"P0-2 (2): 纯图片输入而 SQLite 仅含无关文本时必须拒绝",
			);
			resetP02Db([
				{ idx: 1, stepType: 14, payload: encodeUserInputStepPayload("", [{ mimeType: "image/png", bytes: rawImgBytes }]) },
				{ idx: 2, stepType: 23, payload: encodeCheckpointPayload("<summary>S</summary>") },
			]);
			assert.equal(
				await verifyStepInputPersistedBeforeCheckpoint(cfg, p02Sid, 0, 2, {
					userMessages: [{ textParts: [], imageHashes: [rawImgHash] }],
					toolResults: [],
					hasUnexpectedRoles: false,
				}),
				true,
				"P0-2 (2) 对照: SQLite f19.f9 图片字节 SHA-256 精确匹配时应通过",
			);

			// P0-2 (3): 两个工具结果仅落盘 1 个 -> 拒绝；两个全部落盘 -> 通过
			resetP02Db([
				{ idx: 1, stepType: 132, payload: encTool132("call_tool_A", "RES_A") },
				{ idx: 2, stepType: 23, payload: encodeCheckpointPayload("<summary>S</summary>") },
			]);
			assert.equal(
				await verifyStepInputPersistedBeforeCheckpoint(cfg, p02Sid, 0, 2, {
					userMessages: [],
					toolResults: [
						{ toolCallId: "call_tool_A", fullText: "RES_A" },
						{ toolCallId: "call_tool_B", fullText: "RES_B" },
					],
					hasUnexpectedRoles: false,
				}),
				false,
				"P0-2 (3): 两个工具结果仅落盘其一时必须拒绝",
			);

			// P0-2 (4): 预期 call_1，实际仅落盘 call_10（含 step_type=132 与 step_type=14 两种形态）-> 必须拒绝
			resetP02Db([
				{ idx: 1, stepType: 132, payload: encTool132("call_10", "RES_10") },
				{ idx: 2, stepType: 14, payload: encodeUserInputStepPayload("Detached tool result for call_10: OK") },
				{ idx: 3, stepType: 23, payload: encodeCheckpointPayload("<summary>S</summary>") },
			]);
			assert.equal(
				await verifyStepInputPersistedBeforeCheckpoint(cfg, p02Sid, 0, 3, {
					userMessages: [],
					toolResults: [{ toolCallId: "call_1", fullText: "OK" }],
					hasUnexpectedRoles: false,
				}),
				false,
				"P0-2 (4): call_1 绝不得误命中 call_10",
			);

			// P0-2 (5): 连续两个用户输入 [U_FIRST, U_SECOND]，仅落盘最后一个 U_SECOND -> 必须拒绝；合并或双步全落盘 -> 通过
			resetP02Db([
				{ idx: 1, stepType: 14, payload: encodeUserInputStepPayload("U_SECOND") },
				{ idx: 2, stepType: 23, payload: encodeCheckpointPayload("<summary>S</summary>") },
			]);
			assert.equal(
				await verifyStepInputPersistedBeforeCheckpoint(cfg, p02Sid, 0, 2, {
					userMessages: [
						{ textParts: ["U_FIRST"], imageHashes: [] },
						{ textParts: ["U_SECOND"], imageHashes: [] },
					],
					toolResults: [],
					hasUnexpectedRoles: false,
				}),
				false,
				"P0-2 (5): 连续两条用户输入仅落盘最后一条时必须拒绝",
			);

			// P1-B (1)-(4): ToolResultMessage 图片 SHA-256 强制校验、多条同文 agy_mcp_* 严格 1-to-1 消费及 XML 属性防误命中
			const encTool132WithImages = (
				callId: string,
				outText: string | undefined,
				imgs: Array<{ mimeType: string; bytes: Buffer }> = [],
			): Buffer => {
				const encV = (n: number): number[] => {
					const out: number[] = [];
					let v = n;
					while (v >= 0x80) {
						out.push((v & 0x7f) | 0x80);
						v = Math.floor(v / 128);
					}
					out.push(v);
					return out;
				};
				const bytesF = (fn: number, buf: Buffer | string) => {
					const b = Buffer.isBuffer(buf) ? buf : Buffer.from(buf, "utf8");
					return Buffer.concat([Buffer.from([...encV((fn << 3) | 2), ...encV(b.length)]), b]);
				};
				const meta = bytesF(4, bytesF(1, callId));
				const resultParts: Buffer[] = [];
				if (outText !== undefined) {
					resultParts.push(bytesF(1, outText));
				}
				for (const img of imgs) {
					resultParts.push(bytesF(4, Buffer.concat([bytesF(1, img.mimeType), bytesF(2, img.bytes)])));
				}
				const f140 = bytesF(2, Buffer.concat(resultParts));
				return Buffer.concat([bytesF(5, meta), bytesF(140, f140)]);
			};

			const toolImgBytes = Buffer.from([0x89, 0x50, 0x4e, 0x47, 9, 8, 7, 6]);
			const toolImgHash = crypto.createHash("sha256").update(toolImgBytes).digest("hex");
			const wrongToolImgBytes = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0, 0, 0, 1]);

			// P1-B (1a): 纯图片工具结果绝不对零图片 SQLite step_type=132 返回 true，精确匹配图片 SHA-256 时通过
			resetP02Db([
				{ idx: 1, stepType: 132, payload: encTool132WithImages("tc_img_only", undefined, []) },
				{ idx: 2, stepType: 23, payload: encodeCheckpointPayload("<summary>S</summary>") },
			]);
			assert.equal(
				await verifyStepInputPersistedBeforeCheckpoint(cfg, p02Sid, 0, 2, {
					userMessages: [],
					toolResults: [{ toolCallId: "tc_img_only", imageHashes: [toolImgHash] }],
					hasUnexpectedRoles: false,
				}),
				false,
				"P1-B: 纯图片工具结果绝不得对零图片 step_type=132 返回 true",
			);
			resetP02Db([
				{
					idx: 1,
					stepType: 132,
					payload: encTool132WithImages("tc_img_only", undefined, [
						{ mimeType: "image/png", bytes: toolImgBytes },
					]),
				},
				{ idx: 2, stepType: 23, payload: encodeCheckpointPayload("<summary>S</summary>") },
			]);
			assert.equal(
				await verifyStepInputPersistedBeforeCheckpoint(cfg, p02Sid, 0, 2, {
					userMessages: [],
					toolResults: [{ toolCallId: "tc_img_only", imageHashes: [toolImgHash] }],
					hasUnexpectedRoles: false,
				}),
				true,
				"P1-B 对照: 纯图片工具结果在 step_type=132 图片 SHA-256 精确匹配时应通过",
			);

			// P1-B (1b): 多模态延迟投递 step_type=14（纯图占位句 + f19.f9 图片字节；图文 + 附注尾句）精确核验图片字节
			resetP02Db([
				{
					idx: 1,
					stepType: 14,
					payload: encodeUserInputStepPayload(
						`<tool_result id="tc_def_img" tool="read" status="ok">\n[Attached 1 image(s) from tool "read" delivered via multimodal prompt]\n</tool_result>`,
						[{ mimeType: "image/png", bytes: wrongToolImgBytes }],
					),
				},
				{ idx: 2, stepType: 23, payload: encodeCheckpointPayload("<summary>S</summary>") },
			]);
			assert.equal(
				await verifyStepInputPersistedBeforeCheckpoint(cfg, p02Sid, 0, 2, {
					userMessages: [],
					toolResults: [{ toolCallId: "tc_def_img", imageHashes: [toolImgHash] }],
					hasUnexpectedRoles: false,
				}),
				false,
				"P1-B: 延迟投递纯图工具结果图片字节不匹配时必须拒绝",
			);
			resetP02Db([
				{
					idx: 1,
					stepType: 14,
					payload: encodeUserInputStepPayload(
						`<tool_result id="tc_def_mix" tool="read" status="ok">\nMIX_BODY_TEXT\n[Attached 1 image(s) from tool "read" below]\n</tool_result>`,
						[{ mimeType: "image/png", bytes: toolImgBytes }],
					),
				},
				{ idx: 2, stepType: 23, payload: encodeCheckpointPayload("<summary>S</summary>") },
			]);
			assert.equal(
				await verifyStepInputPersistedBeforeCheckpoint(cfg, p02Sid, 0, 2, {
					userMessages: [],
					toolResults: [{ toolCallId: "tc_def_mix", fullText: "MIX_BODY_TEXT", imageHashes: [toolImgHash] }],
					hasUnexpectedRoles: false,
				}),
				true,
				"P1-B 对照: 图文混合延迟投递正文与图片 SHA-256 均精确匹配时应通过",
			);

			// P1-B (2): 两条同文 agy_mcp_* 工具结果严格 1-to-1 消费，单行 SQLite 绝不能被复用两次
			resetP02Db([
				{ idx: 1, stepType: 132, payload: encTool132("native_mcp_row_1", "IDENTICAL_MCP_OUT", "mcp_pi_tools_bash") },
				{ idx: 2, stepType: 23, payload: encodeCheckpointPayload("<summary>S</summary>") },
			]);
			assert.equal(
				await verifyStepInputPersistedBeforeCheckpoint(cfg, p02Sid, 0, 2, {
					userMessages: [],
					toolResults: [
						{ toolCallId: "agy_mcp_1", toolName: "bash", fullText: "IDENTICAL_MCP_OUT" },
						{ toolCallId: "agy_mcp_2", toolName: "bash", fullText: "IDENTICAL_MCP_OUT" },
					],
					hasUnexpectedRoles: false,
				}),
				false,
				"P1-B: 两条同文 agy_mcp_* 工具结果绝不得共同复用单条 step_type=132 记录",
			);
			resetP02Db([
				{ idx: 1, stepType: 132, payload: encTool132("native_mcp_row_1", "IDENTICAL_MCP_OUT", "mcp_pi_tools_bash") },
				{ idx: 2, stepType: 132, payload: encTool132("native_mcp_row_2", "IDENTICAL_MCP_OUT", "mcp_pi_tools_bash") },
				{ idx: 3, stepType: 23, payload: encodeCheckpointPayload("<summary>S</summary>") },
			]);
			assert.equal(
				await verifyStepInputPersistedBeforeCheckpoint(cfg, p02Sid, 0, 3, {
					userMessages: [],
					toolResults: [
						{ toolCallId: "agy_mcp_1", toolName: "bash", fullText: "IDENTICAL_MCP_OUT" },
						{ toolCallId: "agy_mcp_2", toolName: "bash", fullText: "IDENTICAL_MCP_OUT" },
					],
					hasUnexpectedRoles: false,
				}),
				true,
				"P1-B 对照: SQLite 存在两条独立 step_type=132 记录时一对一消费通过",
			);

			// P1-B (3): step_type=14 XML 属性 status="ok" 绝不得误命中期望正文 fullText="ok"
			resetP02Db([
				{
					idx: 1,
					stepType: 14,
					payload: encodeUserInputStepPayload(
						`<tool_result id="tc_attr_collision" tool="bash" status="ok">\nDIFFERENT_ACTUAL_BODY\n</tool_result>`,
					),
				},
				{ idx: 2, stepType: 23, payload: encodeCheckpointPayload("<summary>S</summary>") },
			]);
			assert.equal(
				await verifyStepInputPersistedBeforeCheckpoint(cfg, p02Sid, 0, 2, {
					userMessages: [],
					toolResults: [{ toolCallId: "tc_attr_collision", fullText: "ok" }],
					hasUnexpectedRoles: false,
				}),
				false,
				'P1-B: step_type=14 XML 属性 status="ok" 绝不得误命中 fullText="ok"',
			);

			// P1-B (4): 验证 TurnCoordinator.extractStepInputEvidence 真实提取 ToolResultMessage 的 imageHashes
			const extractedEvidence = (
				coord as unknown as {
					extractStepInputEvidence: (
						msgs: readonly (UserMessage | AssistantMessage | ToolResultMessage)[],
						preTurnSyncedCount: number,
					) => {
						toolResults: Array<{ toolCallId: string; fullText?: string; imageHashes?: string[] }>;
					};
				}
			).extractStepInputEvidence(
				[
					{
						role: "toolResult",
						toolCallId: "tc_extract_img",
						toolName: "read",
						content: [
							{ type: "text", text: "IMG_CAPTION" },
							{ type: "image", mimeType: "image/png", data: toolImgBytes.toString("base64") },
						],
						isError: false,
						timestamp: 100,
					},
				],
				0,
			);
			assert.deepEqual(extractedEvidence.toolResults, [
				{
					toolCallId: "tc_extract_img",
					toolName: "read",
					fullText: "IMG_CAPTION",
					imageHashes: [toolImgHash],
				},
			]);

			// P0-2/P0-3: TurnCoordinator 入口对空/未知会话的 elicitation/create 同样必须直接取消
			const coordElicitHandler = (
				coord as unknown as {
					handleElicitationRequest: (params: Record<string, unknown>) => Promise<{ action: string }>;
				}
			).handleElicitationRequest.bind(coord);
			assert.deepEqual(await coordElicitHandler({ sessionId: "", mode: "form", message: "empty" }), {
				action: "cancel",
			});
			assert.deepEqual(
				await coordElicitHandler({ sessionId: "non-existent-agy-session", mode: "form", message: "unknown" }),
				{ action: "cancel" },
			);

			// 正交抗变异测试 1（历史完全连续，仅当步输入追加“不是当前请求”不匹配 -> 独立杀死「无条件接受输入检查」变异！）：
			const orthoSid1 = "pi-sess-ortho-bad-input";
			const orthoU1: UserMessage = { role: "user", content: "TRIGGER_NATIVE_CHECKPOINT_CYCLE", timestamp: 60 };
			const orthoA1 = await coord
				.streamSimple(activeCtx.model!, normalizeContext({ messages: [orthoU1] }), { sessionId: orthoSid1 })
				.result();
			const orthoU2: UserMessage = { role: "user", content: "FOLLOWUP_MSG:ORTHO_T2_EXACT", timestamp: 61 };
			const orthoA2 = await coord
				.streamSimple(activeCtx.model!, normalizeContext({ messages: [orthoU1, orthoA1, orthoU2] }), {
					sessionId: orthoSid1,
				})
				.result();
			const orthoLedger1 = getLedger(orthoSid1);
			assert.deepEqual(
				orthoLedger1.verifiedStepBoundaries.map((b) => [b.maxStepIdx, b.messageCount]),
				[[2, 2]],
				"正交测试 1 前置：第 1 轮已建立完整连续历史边界 [[2,2]]（覆盖 preTurnSyncedCount=2）",
			);
			const orthoDbPath1 = path.join(cfg.geminiDir, "antigravity-cli", "conversations", `${orthoA1.responseId}.db`);
			const orthoDb1 = new DatabaseSync(orthoDbPath1);
			orthoDb1
				.prepare("INSERT INTO steps (idx, step_type, status, step_payload) VALUES (3, 14, 3, ?)")
				.run(encodeUserInputStepPayload("FOLLOWUP_MSG:ORTHO_T2_EXACT 不是当前请求"));
			orthoDb1
				.prepare("INSERT INTO steps (idx, step_type, status, step_payload) VALUES (4, 23, 3, ?)")
				.run(encodeCheckpointPayload("<summary>OTHER_INPUT</summary>"));
			orthoDb1.close();
			orthoLedger1.lastObservedCheckpointStepIdx = 2;
			orthoLedger1.backendCheckpoint = undefined;
			const ortho1Entries: Array<{
				sourceEntry: { id: string; type: string };
				messages: Array<UserMessage | AssistantMessage | ToolResultMessage>;
			}> = [
				{ sourceEntry: { id: "o1-u1", type: "message" }, messages: [orthoU1] },
				{ sourceEntry: { id: "o1-a1", type: "message" }, messages: [orthoA1] },
				{ sourceEntry: { id: "o1-u2", type: "message" }, messages: [orthoU2] },
				{ sourceEntry: { id: "o1-a2", type: "message" }, messages: [orthoA2] },
			];
			const ortho1Ctx = {
				...activeCtx,
				sessionManager: {
					...activeCtx.sessionManager,
					getSessionId: () => orthoSid1,
					buildSessionProjection: () => ({ entries: ortho1Entries, messages: ortho1Entries.flatMap((e) => e.messages) }),
				},
			} as unknown as ExtensionContext;
			assert.equal(
				await coord.tryProvideBackendCompactionForAutoCompact(makeAutoCompactEvent("o1-a2"), ortho1Ctx),
				undefined,
				"正交抗变异 1: 历史完全连续但 SQLite 文本末尾多出「不是当前请求」时，必须拒绝路径 B 并拒签覆盖前 3 条的 OTHER_INPUT",
			);
			const orthoCkpt1 = getLedger(orthoSid1).backendCheckpoint;
			assert.ok(
				!orthoCkpt1 || orthoCkpt1.messageCount <= 2,
				"正交抗变异 1: 覆盖计数必须回退路径 A 的 <= 2（绝不得为 3）",
			);

			// 正交抗变异测试 2（当步输入 100% 精确匹配，仅前序历史断裂 -> 独立杀死「删除 pathBAllowedForHistory」变异！）：
			const orthoU3: UserMessage = { role: "user", content: "FOLLOWUP_MSG:ORTHO_T3_EXACT", timestamp: 62 };
			const orthoA3 = await coord
				.streamSimple(
					activeCtx.model!,
					normalizeContext({ messages: [orthoU1, orthoA1, orthoU2, orthoA2, orthoU3] }),
					{ sessionId: orthoSid1 },
				)
				.result();
			// 此时 preTurnSyncedCount = 4，但 verifiedStepBoundaries 仍为 [[2,2]]（第 2 轮断裂）；在 SQLite 写入 100% 精确匹配的第 3 轮输入 + 检查点
			const orthoDb2 = new DatabaseSync(orthoDbPath1);
			orthoDb2
				.prepare("INSERT INTO steps (idx, step_type, status, step_payload) VALUES (5, 14, 3, ?)")
				.run(encodeUserInputStepPayload("FOLLOWUP_MSG:ORTHO_T3_EXACT"));
			orthoDb2
				.prepare("INSERT INTO steps (idx, step_type, status, step_payload) VALUES (6, 23, 3, ?)")
				.run(encodeCheckpointPayload("<summary>BROKEN_HISTORY_BUT_EXACT_INPUT</summary>"));
			orthoDb2.close();
			orthoLedger1.lastObservedCheckpointStepIdx = 4;
			orthoLedger1.backendCheckpoint = undefined;
			const ortho2Entries: Array<{
				sourceEntry: { id: string; type: string };
				messages: Array<UserMessage | AssistantMessage | ToolResultMessage>;
			}> = [
				...ortho1Entries,
				{ sourceEntry: { id: "o1-u3", type: "message" }, messages: [orthoU3] },
				{ sourceEntry: { id: "o1-a3", type: "message" }, messages: [orthoA3] },
			];
			const ortho2Ctx = {
				...activeCtx,
				sessionManager: {
					...activeCtx.sessionManager,
					getSessionId: () => orthoSid1,
					buildSessionProjection: () => ({ entries: ortho2Entries, messages: ortho2Entries.flatMap((e) => e.messages) }),
				},
			} as unknown as ExtensionContext;
			// 同步检测也会运行 resolveProvenCheckpointCoverage，验证非自动压缩路径同样因 pathBAllowedForHistory=false 拒绝扩大到 5！
			await coord.persistTurnAnchor(
				[orthoU1, orthoA1, orthoU2, orthoA2, orthoU3, orthoA3],
				orthoSid1,
			);
			const orthoCkpt2 = getLedger(orthoSid1).backendCheckpoint;
			assert.ok(
				!orthoCkpt2 || orthoCkpt2.messageCount <= 2,
				"正交抗变异 2: 当步输入 100% 精确匹配但前序历史断裂时，pathBAllowedForHistory 必须阻止覆盖计数扩大到 5，严格退回 <= 2",
			);
			assert.equal(
				await coord.tryProvideBackendCompactionForAutoCompact(makeAutoCompactEvent("o1-u3"), ortho2Ctx),
				undefined,
				"正交抗变异 2: 前序历史断裂时丢弃前 4 条必须拒绝",
			);

			// 抗变异断言：即使无 lastStepContext，recordVerifiedStepBoundary 也必须严格拒绝 <= last.maxStepIdx 的重复/倒退步号
			const savedStepCtx = (ledger1 as unknown as { lastStepContext?: unknown }).lastStepContext;
			(ledger1 as unknown as { lastStepContext?: unknown }).lastStepContext = undefined;
			const prevBoundLen = ledger1.verifiedStepBoundaries.length;
			const lastMaxIdx = ledger1.verifiedStepBoundaries[prevBoundLen - 1]?.maxStepIdx ?? 2;
			(
				coord as unknown as {
					recordVerifiedStepBoundary: (
						l: unknown,
						maxStepIdx: number,
						msgs: readonly (UserMessage | AssistantMessage | ToolResultMessage)[],
					) => void;
				}
			).recordVerifiedStepBoundary(ledger1, lastMaxIdx, sixMsgs);
			assert.equal(
				ledger1.verifiedStepBoundaries.length,
				prevBoundLen,
				"抗变异校验: 历史边界严格单调保护必须独立拒绝 <= last.maxStepIdx 的步号",
			);
			(ledger1 as unknown as { lastStepContext?: unknown }).lastStepContext = savedStepCtx;

			// 3a-3. 抗变异校验（路径 3 内存 previousBackendCheckpoint 严格摘要）：
			//       持有有效内存 backendCheckpoint（覆盖含图片的用户消息），在修改 AGENTS.md 强迫路径 3 重建时：
			//       - 篡改压缩前用户消息中的图片字节 -> 内存重建因 strictDigest 不匹配拒绝复用旧摘要；
			//       - 正向对照（同结构不篡改图片字节）-> 路径 3 内存重建立即复用 NATIVE_CKPT_SUMMARY_V1！
			const p3MemSid = "pi-sess-p3-mem-strict";
			const p3ImgOrig: UserMessage = {
				role: "user",
				content: [
					{ type: "image", data: "AAAA_ORIGINAL_BYTES==", mimeType: "image/png" },
					{ type: "text", text: "TRIGGER_NATIVE_CHECKPOINT_CYCLE" },
				],
				timestamp: 40,
			};
			const p3A1 = await coord
				.streamSimple(activeCtx.model!, normalizeContext({ messages: [p3ImgOrig] }), {
					sessionId: p3MemSid,
				})
				.result();
			assert.equal(p3A1.stopReason, "stop");
			const p3Ledger = getLedger(p3MemSid);
			assert.ok(p3Ledger.backendCheckpoint?.summary?.includes("NATIVE_CKPT_SUMMARY_V1"));

			// 正向对照会话：完全相同历史，修改 AGENTS.md 触发路径 3 内存重建时不篡改图片 -> 必须复用原生摘要
			const p3CtrlSid = "pi-sess-p3-mem-strict-ctrl";
			const p3CtrlA1 = await coord
				.streamSimple(activeCtx.model!, normalizeContext({ messages: [p3ImgOrig] }), {
					sessionId: p3CtrlSid,
				})
				.result();
			assert.equal(p3CtrlA1.stopReason, "stop");

			// 切换工作目录迫使路径 3 走内存 previousBackendCheckpoint 评估分支（且不依赖 bridgePiAgentsMd）；
			// 注意：computeTranscriptDigest 对图片仅记类型占位，唯一拦截图片字节篡改的正是第 4267 行的 strictDigest 条件！
			const p3RebuildDir = path.join(tmpRoot, "p3-rebuild-cwd");
			fs.mkdirSync(p3RebuildDir, { recursive: true });
			const prevActiveCwd = activeCtx.cwd;
			(activeCtx as unknown as { cwd: string }).cwd = p3RebuildDir;
			try {
				const p3ImgTampered: UserMessage = {
					role: "user",
					content: [
						{ type: "image", data: "BBBB_TAMPERED_BYTES==", mimeType: "image/png" },
						{ type: "text", text: "TRIGGER_NATIVE_CHECKPOINT_CYCLE" },
					],
					timestamp: 40,
				};
				const p3U2: UserMessage = { role: "user", content: "FOLLOWUP_MSG:after-img-tamper", timestamp: 41 };
				let p3TamperedPayload: unknown;
				const p3A2 = await coord
					.streamSimple(activeCtx.model!, normalizeContext({ messages: [p3ImgTampered, p3A1, p3U2] }), {
						sessionId: p3MemSid,
						onPayload: (p) => {
							p3TamperedPayload = p;
						},
					})
					.result();
				assert.equal(p3A2.stopReason, "stop");
				assert.notEqual(p3A2.responseId, p3A1.responseId, "cwd 变更应触发路径 3 重建");
				assert.equal(
					JSON.stringify(p3TamperedPayload).includes("NATIVE_CKPT_SUMMARY_V1"),
					false,
					"抗变异校验: 压缩前消息图片字节被篡改后，路径 3 内存 previousBackendCheckpoint 必须因 strictDigest 不匹配拒绝复用旧摘要",
				);

				let p3CtrlPayload: unknown;
				const p3CtrlA2 = await coord
					.streamSimple(activeCtx.model!, normalizeContext({ messages: [p3ImgOrig, p3CtrlA1, p3U2] }), {
						sessionId: p3CtrlSid,
						onPayload: (p) => {
							p3CtrlPayload = p;
						},
					})
					.result();
				assert.equal(p3CtrlA2.stopReason, "stop");
				assert.notEqual(p3CtrlA2.responseId, p3CtrlA1.responseId);
				assert.equal(
					JSON.stringify(p3CtrlPayload).includes("NATIVE_CKPT_SUMMARY_V1"),
					true,
					"抗变异正向对照: 未篡改图片字节时，路径 3 内存 previousBackendCheckpoint 应正常复用原生摘要",
				);
			} finally {
				(activeCtx as unknown as { cwd: string }).cwd = prevActiveCwd;
			}

			// 3b. P1-2 未证实新检查点二次调用绝不回退旧检查点：
			//     先持有可信旧检查点 stepIdx=2，再在 DB 出现更高 stepIdx=4（无法证明覆盖），
			//     第一次调用拒绝且必须作废旧检查点，紧接着第二次调用同样必须返回 undefined（绝不回退签发 stepIdx=2）
			ledger1.lastObservedCheckpointStepIdx = 2;
			ledger1.usedTokens = 32_000;
			ledger1.backendCheckpoint = {
				agySessionId: originalAgySessionId,
				stepIdx: 2,
				messageCount: sixMsgs.length,
				transcriptDigest: computeTranscriptDigest(sixMsgs),
				strictDigest: computeStrictCompactionDigest(sixMsgs),
				summary: "OLDER_STEP_2_SUMMARY",
				provenForAutoCompact: true,
			};
			const dbP12 = new DatabaseSync(dbPathDual);
			dbP12.prepare("DELETE FROM steps").run();
			dbP12
				.prepare("INSERT INTO steps (idx, step_type, status, step_payload) VALUES (4, 23, 3, ?)")
				.run(encodeCheckpointPayload("<summary>Unproven step 4</summary>"));
			dbP12
				.prepare("INSERT INTO steps (idx, step_type, status, step_payload) VALUES (5, 14, 3, ?)")
				.run(Buffer.from("step-after-4"));
			dbP12.close();
			ledger1.verifiedStepBoundaries = [];
			assert.equal(
				await coord.tryProvideBackendCompactionForAutoCompact(makeAutoCompactEvent("e-u3"), activeCtx),
				undefined,
				"P1-2: 首次发现未证实覆盖的 stepIdx=4 必须拒绝",
			);
			assert.equal(
				await coord.tryProvideBackendCompactionForAutoCompact(makeAutoCompactEvent("e-u3"), activeCtx),
				undefined,
				"P1-2: 第二次调用绝不得因水位已推进而回退签发已被取代的旧 stepIdx=2 摘要",
			);

			// 4. P0-2 严格全内容摘要反例（context_edit 改写 toolResult 正文）+ 真虚拟路由（api: "pi-virtual"）物理归属校验：
			const toolUseAsst: AssistantMessage = {
				...a1,
				stopReason: "toolUse",
				content: [{ type: "toolCall", id: "tc-p02-1", name: "read", arguments: { path: "secret.ts" } }],
				timestamp: 20,
			};
			const trOriginal: ToolResultMessage = {
				role: "toolResult",
				toolCallId: "tc-p02-1",
				toolName: "read",
				content: [{ type: "text", text: "original" }],
				isError: false,
				timestamp: 21,
			};
			const trEdited: ToolResultMessage = {
				...trOriginal,
				content: [{ type: "text", text: "post-checkpoint context_edit" }],
			};
			const baseMsgsP02 = [u1, toolUseAsst, trOriginal, a1];
			const editedMsgsP02 = [u1, toolUseAsst, trEdited, a1];
			assert.equal(
				computeTranscriptDigest(baseMsgsP02),
				computeTranscriptDigest(editedMsgsP02),
				"前置校验：context_edit 仅改 toolResult 正文时弱结构摘要确实相等",
			);
			assert.notEqual(
				computeStrictCompactionDigest(baseMsgsP02),
				computeStrictCompactionDigest(editedMsgsP02),
				"P0-2: 严格内容摘要必须识别 toolResult 正文篡改",
			);
			ledger1.lastObservedCheckpointStepIdx = 10;
			ledger1.syncedMessageCount = baseMsgsP02.length;
			ledger1.syncedTranscriptDigest = computeTranscriptDigest(baseMsgsP02);
			ledger1.syncedStrictDigest = computeStrictCompactionDigest(baseMsgsP02);
			ledger1.usedTokens = 32_000;
			ledger1.backendCheckpoint = {
				agySessionId: originalAgySessionId,
				stepIdx: 10,
				messageCount: 3,
				transcriptDigest: computeTranscriptDigest(baseMsgsP02.slice(0, 3)),
				strictDigest: computeStrictCompactionDigest(baseMsgsP02.slice(0, 3)),
				summary: "NATIVE_CKPT_SUMMARY_V1",
				provenForAutoCompact: true,
			};
			projectedEntries = [
				{ sourceEntry: { id: "e-p02-1", type: "message" }, messages: [u1] },
				{ sourceEntry: { id: "e-p02-2", type: "message" }, messages: [toolUseAsst] },
				{ sourceEntry: { id: "e-p02-3", type: "message" }, messages: [trEdited] },
				{ sourceEntry: { id: "e-p02-4", type: "message" }, messages: [a1] },
			];
			assert.equal(
				await coord.tryProvideBackendCompactionForAutoCompact(makeAutoCompactEvent("e-p02-4"), activeCtx),
				undefined,
				"P0-2 反例: 丢弃前缀内的 toolResult 正文被 context_edit 改写后，必须严格拒绝复用旧摘要",
			);

			// 真实 api: "pi-virtual" 虚拟路由隔离测试（全前缀严格同步，仅改变末条 assistant 归属）
			const virtualModel: Model<Api> = {
				...TEST_MODEL,
				api: "pi-virtual",
				provider: "fusion-router",
				id: "router/fusion",
			};
			const savedModel = activeCtx.model;
			(activeCtx as { model: Model<Api> }).model = virtualModel;

			// 4a. 虚拟路由 + 外部 provider (anthropic) -> 拒绝
			const externalAsst: AssistantMessage = {
				...a1,
				provider: "anthropic",
				model: "claude-sonnet-4-5",
				responseId: "ext-resp-1",
			};
			const virtExtMsgs = [u1, externalAsst];
			ledger1.syncedMessageCount = virtExtMsgs.length;
			ledger1.syncedTranscriptDigest = computeTranscriptDigest(virtExtMsgs);
			ledger1.syncedStrictDigest = computeStrictCompactionDigest(virtExtMsgs);
			ledger1.backendCheckpoint = {
				agySessionId: originalAgySessionId,
				stepIdx: 10,
				messageCount: 2,
				transcriptDigest: computeTranscriptDigest(virtExtMsgs),
				strictDigest: computeStrictCompactionDigest(virtExtMsgs),
				summary: "NATIVE_CKPT_SUMMARY_V1",
				provenForAutoCompact: true,
			};
			projectedEntries = [
				{ sourceEntry: { id: "e-v1", type: "message" }, messages: [u1] },
				{ sourceEntry: { id: "e-v2", type: "message" }, messages: [externalAsst] },
			];
			assert.equal(
				await coord.tryProvideBackendCompactionForAutoCompact(makeAutoCompactEvent("e-v2"), activeCtx),
				undefined,
				"P0-2 虚拟路由(api=pi-virtual): 末条 assistant 为外部 provider 时必须拒绝",
			);

			// 4b. 虚拟路由 + 同属 antigravity 但来自另一个 responseId -> 拒绝
			const otherSessionAgyAsst: AssistantMessage = {
				...a1,
				provider: "antigravity",
				responseId: "different-agy-session-uuid-999",
			};
			const virtOtherSessMsgs = [u1, otherSessionAgyAsst];
			ledger1.syncedMessageCount = virtOtherSessMsgs.length;
			ledger1.syncedTranscriptDigest = computeTranscriptDigest(virtOtherSessMsgs);
			ledger1.syncedStrictDigest = computeStrictCompactionDigest(virtOtherSessMsgs);
			ledger1.backendCheckpoint = {
				agySessionId: originalAgySessionId,
				stepIdx: 10,
				messageCount: 2,
				transcriptDigest: computeTranscriptDigest(virtOtherSessMsgs),
				strictDigest: computeStrictCompactionDigest(virtOtherSessMsgs),
				summary: "NATIVE_CKPT_SUMMARY_V1",
				provenForAutoCompact: true,
			};
			projectedEntries = [
				{ sourceEntry: { id: "e-v1", type: "message" }, messages: [u1] },
				{ sourceEntry: { id: "e-v2", type: "message" }, messages: [otherSessionAgyAsst] },
			];
			assert.equal(
				await coord.tryProvideBackendCompactionForAutoCompact(makeAutoCompactEvent("e-v2"), activeCtx),
				undefined,
				"P0-2 虚拟路由(api=pi-virtual): 同属 antigravity 但 responseId 属于不同物理会话时必须拒绝",
			);

			// 4c. 虚拟路由 + antigravity 且 responseId 严格等于当前 ledger.agySessionId -> 通过
			const matchingAgyMsgs = [u1, a1];
			ledger1.syncedMessageCount = matchingAgyMsgs.length;
			ledger1.syncedTranscriptDigest = computeTranscriptDigest(matchingAgyMsgs);
			ledger1.syncedStrictDigest = computeStrictCompactionDigest(matchingAgyMsgs);
			ledger1.backendCheckpoint = {
				agySessionId: originalAgySessionId,
				stepIdx: 10,
				messageCount: 2,
				transcriptDigest: computeTranscriptDigest(matchingAgyMsgs),
				strictDigest: computeStrictCompactionDigest(matchingAgyMsgs),
				summary: "NATIVE_CKPT_SUMMARY_V1",
				provenForAutoCompact: true,
			};
			projectedEntries = [
				{ sourceEntry: { id: "e-u1", type: "message" }, messages: [u1] },
				{ sourceEntry: { id: "e-a1", type: "message" }, messages: [a1] },
			];
			const virtAccepted = await coord.tryProvideBackendCompactionForAutoCompact(
				makeAutoCompactEvent("e-a1"),
				activeCtx,
			);
			assert.ok(
				virtAccepted?.compaction?.summary.includes("NATIVE_CKPT_SUMMARY_V1"),
				"P0-2 虚拟路由(api=pi-virtual): provider=antigravity 且 responseId 精确匹配当前会话时应通过",
			);
			coord.handleSessionCompactFailed(activeCtx);
			(activeCtx as { model: Model<Api> }).model = savedModel!;

			// 5. P1-2 轮询与确认竞态验证：
			// 5a. SQLite 存在锁/损坏读失败（readError=true）时绝不得回退复用旧 backendCheckpoint
			const savedDbBackup = fs.readFileSync(dbPathDual);
			fs.writeFileSync(dbPathDual, Buffer.from("CORRUPTED_NON_SQLITE_BYTES_FOR_READ_ERROR"));
			assert.equal(
				await coord.tryProvideBackendCompactionForAutoCompact(makeAutoCompactEvent("e-a1"), activeCtx),
				undefined,
				"P1-2: 本地 SQLite 不可读/BUSY 时状态不确定，必须放弃拦截绝不回退复用旧检查点",
			);
			fs.writeFileSync(dbPathDual, savedDbBackup);

			// 5b. 正常签发唯一令牌 + 失败清理后重签发新令牌
			const abortedCtrl = new AbortController();
			abortedCtrl.abort();
			assert.equal(
				await coord.tryProvideBackendCompactionForAutoCompact(
					makeAutoCompactEvent("e-a1", 512_000, "threshold", abortedCtrl.signal),
					activeCtx,
				),
				undefined,
				"P1-5: 已取消信号不得返回原生压缩结果",
			);
			const provided = await coord.tryProvideBackendCompactionForAutoCompact(
				makeAutoCompactEvent("e-a1"),
				activeCtx,
			);
			assert.ok(provided?.compaction);
			const token1 = (provided.compaction.details as { antigravityNativeCheckpoint?: { token?: string } })
				?.antigravityNativeCheckpoint?.token;
			assert.ok(token1);

			coord.handleSessionCompactFailed(activeCtx);
			const providedAgain = await coord.tryProvideBackendCompactionForAutoCompact(
				makeAutoCompactEvent("e-a1"),
				activeCtx,
			);
			assert.ok(providedAgain?.compaction);
			const token2 = (providedAgain.compaction.details as { antigravityNativeCheckpoint?: { token?: string } })
				?.antigravityNativeCheckpoint?.token;
			assert.ok(token2 && token2 !== token1, "失败清理后重试必须签发全新唯一令牌");

			// 5c. P1-2 确认前检查点推进保护：签发 stepIdx=10 的令牌后、session_compact 确认前，若 ledger.backendCheckpoint 已推进到 stepIdx=20，
			//     确认逻辑绝不能把 stepIdx=20 错绑为旧摘要的 messageCount=1
			ledger1.backendCheckpoint = {
				agySessionId: originalAgySessionId,
				stepIdx: 20,
				messageCount: 2,
				transcriptDigest: computeTranscriptDigest(matchingAgyMsgs),
				strictDigest: computeStrictCompactionDigest(matchingAgyMsgs),
				summary: "NEWER_STEP_20_SUMMARY",
				provenForAutoCompact: true,
			};
			const compactionSummaryUser: UserMessage = {
				role: "user",
				content: [
					{
						type: "text",
						text:
							"The conversation history before this point was compacted into the following summary:\n\n<summary>\n" +
							providedAgain.compaction.summary +
							"\n</summary>",
					},
				],
				timestamp: 2,
			};
			const cmpEntry = {
				type: "compaction",
				id: "cmp-1",
				parentId: null,
				timestamp: new Date().toISOString(),
				summary: providedAgain.compaction.summary,
				firstKeptEntryId: "e-a1",
				tokensBefore: 512_000,
				details: providedAgain.compaction.details,
			};
			branchEntries.push(cmpEntry as unknown as SessionEntry);
			projectedEntries = [
				{ sourceEntry: { id: "cmp-1", type: "compaction" }, messages: [compactionSummaryUser] },
				{ sourceEntry: { id: "e-a1", type: "message" }, messages: [a1] },
			];
			await coord.handleSessionCompact(
				{
					type: "session_compact",
					fromExtension: true,
					reason: "threshold",
					willRetry: false,
					compactionEntry: cmpEntry,
				} as unknown as SessionCompactEvent,
				activeCtx,
			);
			assert.equal(
				ledger1.backendCheckpoint,
				undefined,
				"P1-2: 确认前若 backendCheckpoint 已推进到更新 stepIdx，必须清除过期坐标绝不将其与旧摘要错绑",
			);
			assert.equal(ledger1.lastSyncedToPiCheckpointStepIdx, 10);

			// 6. 压缩后立即发送下一条消息：原地保留原 AGY 热会话（零重放）
			const u2: UserMessage = { role: "user", content: "FOLLOWUP_MSG:保留热会话继续聊", timestamp: 3 };
			let afterSyncPayload: unknown;
			const a2 = await coord
				.streamSimple(activeCtx.model!, normalizeContext({ messages: [compactionSummaryUser, a1, u2] }), {
					sessionId: "pi-sess-dual-compact",
					onPayload: (payload) => {
						afterSyncPayload = payload;
					},
				})
				.result();
			assert.equal(a2.stopReason, "stop");
			assert.equal(a2.responseId, originalAgySessionId, "同步原生摘要后应保留原 AGY 热会话不换新 UUID");
			assert.ok(!JSON.stringify(afterSyncPayload).includes("<conversation-checkpoint>"));
			assert.ok(JSON.stringify(afterSyncPayload).includes("保留热会话继续聊"));

			// 7. P1-6 跨重启防重真正隔离验证（路径 A：经 anchor 持久化恢复；路径 B：清除 anchor 防重字段，仅靠 branch compaction details 恢复）
			const msgsBeforeReboot = [compactionSummaryUser, a1, u2, a2];
			projectedEntries = [
				{ sourceEntry: { id: "cmp-1", type: "compaction" }, messages: [compactionSummaryUser] },
				{ sourceEntry: { id: "e-a1", type: "message" }, messages: [a1] },
				{ sourceEntry: { id: "e-u2", type: "message" }, messages: [u2] },
				{ sourceEntry: { id: "e-a2", type: "message" }, messages: [a2] },
			];
			await coord.persistTurnAnchor(msgsBeforeReboot, "pi-sess-dual-compact");
			const lastAnchorData = (
				branchEntries[branchEntries.length - 1] as {
					data?: { lastSyncedToPiCheckpointStepIdx?: number };
				}
			).data;
			assert.equal(lastAnchorData?.lastSyncedToPiCheckpointStepIdx, 10);

			// 7a. 纯 anchor-only 路径隔离验证（先移除 branchEntries 中的 compaction 条目，彻底消除 branch details 掩护！）
			const savedCompactionEntries = branchEntries.filter((e) => e.type === "compaction");
			for (let idx = branchEntries.length - 1; idx >= 0; idx--) {
				if (branchEntries[idx].type === "compaction") {
					branchEntries.splice(idx, 1);
				}
			}
			assert.equal(
				branchEntries.some((e) => e.type === "compaction"),
				false,
				"前置校验：7a 路径必须无任何 compaction 条目以真正隔离 anchor.lastSyncedToPiCheckpointStepIdx",
			);
			await coord.invalidatePiSession("pi-sess-dual-compact");
			const uAfterReboot: UserMessage = { role: "user", content: "FOLLOWUP_MSG:重启恢复同一会话", timestamp: 4 };
			const aAfterReboot = await coord
				.streamSimple(
					activeCtx.model!,
					normalizeContext({ messages: [...msgsBeforeReboot, uAfterReboot] }),
					{ sessionId: "pi-sess-dual-compact" },
				)
				.result();
			assert.equal(aAfterReboot.responseId, originalAgySessionId, "重启后应走路径 1 恢复同一 AGY UUID");
			const fullAfterReboot = [...msgsBeforeReboot, uAfterReboot, aAfterReboot];
			projectedEntries = [
				{ sourceEntry: { id: "cmp-1", type: "compaction" }, messages: [compactionSummaryUser] },
				{ sourceEntry: { id: "e-a1", type: "message" }, messages: [a1] },
				{ sourceEntry: { id: "e-u2", type: "message" }, messages: [u2] },
				{ sourceEntry: { id: "e-a2", type: "message" }, messages: [a2] },
				{ sourceEntry: { id: "e-u3", type: "message" }, messages: [uAfterReboot] },
				{ sourceEntry: { id: "e-a3", type: "message" }, messages: [aAfterReboot] },
			];
			const rebootedLedger = getLedger();
			assert.equal(
				rebootedLedger.lastSyncedToPiCheckpointStepIdx,
				10,
				"P1-6 纯 anchor-only 隔离: 无任何 compaction 条目时也必须仅凭持久化锚点恢复 lastSyncedToPiCheckpointStepIdx=10",
			);
			rebootedLedger.usedTokens = 32_000;
			rebootedLedger.lastObservedCheckpointStepIdx = 10;
			rebootedLedger.backendCheckpoint = {
				agySessionId: originalAgySessionId,
				stepIdx: 10,
				messageCount: fullAfterReboot.length,
				transcriptDigest: computeTranscriptDigest(fullAfterReboot),
				strictDigest: computeStrictCompactionDigest(fullAfterReboot),
				summary: "NATIVE_CKPT_SUMMARY_V1",
				provenForAutoCompact: true,
			};
			assert.equal(
				await coord.tryProvideBackendCompactionForAutoCompact(makeAutoCompactEvent("e-a1"), activeCtx),
				undefined,
				"P1-6 隔离测试: 其他全部条件均满足，仅因 stepIdx <= lastSyncedToPiCheckpointStepIdx 必须拒绝重复复用",
			);
			// 对照组：若去掉防重标记，同一输入立刻通过，严格证明上述拦截绝非假阳性
			rebootedLedger.lastSyncedToPiCheckpointStepIdx = undefined;
			const controlWithoutDedup = await coord.tryProvideBackendCompactionForAutoCompact(
				makeAutoCompactEvent("e-a1"),
				activeCtx,
			);
			assert.ok(controlWithoutDedup?.compaction, "对照组: 无防重标记时同一输入必须通过，证明隔离有效");
			coord.handleSessionCompactFailed(activeCtx);

			// 7b. 纯 branch-only 路径隔离验证（还原 compaction 条目并删除 anchor 上的 lastSyncedToPiCheckpointStepIdx）
			branchEntries.push(...savedCompactionEntries);
			delete lastAnchorData!.lastSyncedToPiCheckpointStepIdx;
			await coord.invalidatePiSession("pi-sess-dual-compact");
			const aAfterBranchOnlyReboot = await coord
				.streamSimple(
					activeCtx.model!,
					normalizeContext({ messages: [...msgsBeforeReboot, uAfterReboot] }),
					{ sessionId: "pi-sess-dual-compact" },
				)
				.result();
			assert.equal(aAfterBranchOnlyReboot.responseId, originalAgySessionId);
			const branchOnlyLedger = getLedger();
			assert.equal(
				branchOnlyLedger.lastSyncedToPiCheckpointStepIdx,
				10,
				"P1-6: 即使锚点缺失 lastSyncedToPiCheckpointStepIdx，也必须从 branch compaction details 恢复防重水位",
			);

			// 8. P1-1 真实活跃工具循环中途压缩（4 条真实路径：压缩后立即 Esc / 宿主工具真实报错+Esc / 连续多 toolUse 正常完结 / P1-3 Operation aborted）
			const midturnSessionId = "pi-sess-midturn-tool-compact";
			let midturnEntries: Array<{
				sourceEntry: { id: string; type: string };
				messages: Array<UserMessage | AssistantMessage | ToolResultMessage>;
			}> = [];
			const midturnCtx = {
				cwd: tmpRoot,
				hasUI: false,
				isProjectTrusted: () => true,
				model: runtimeModel,
				sessionManager: {
					getSessionId: () => midturnSessionId,
					getBranch: () => [],
					buildSessionProjection: () => ({
						entries: midturnEntries,
						messages: midturnEntries.flatMap((pe) => pe.messages),
					}),
				},
				ui: { setStatus() {}, notify() {} },
			} as unknown as ExtensionContext;
			coord.setActiveContext(midturnCtx);

			// 8a. 工具循环中途压缩后立即 Esc -> 下轮续聊必须补发未送达的宿主工具结果（绝不静默丢失）
			const mu1: UserMessage = { role: "user", content: "TRIGGER_MIDTURN_CHECKPOINT_TWO_TOOLS", timestamp: 100 };
			const maTool1 = await coord
				.streamSimple(runtimeModel, normalizeContext({ tools: hostTools, messages: [mu1] }), {
					sessionId: midturnSessionId,
				})
				.result();
			assert.equal(maTool1.stopReason, "toolUse", "应暂停在首个宿主工具调用");
			const midturnAgySid = maTool1.responseId!;
			const tc1 = maTool1.content.find((b): b is ToolCall => b.type === "toolCall")!;
			assert.ok(tc1);
			const unsentToolRes1: ToolResultMessage = {
				role: "toolResult",
				toolCallId: tc1.id,
				toolName: tc1.name,
				content: [{ type: "text", text: "UNSENT_HOST_TOOL_RESULT_SECRET_77" }],
				isError: false,
				timestamp: 101,
			};
			midturnEntries = [
				{ sourceEntry: { id: "mt-u1", type: "message" }, messages: [mu1] },
				{ sourceEntry: { id: "mt-a1", type: "message" }, messages: [maTool1] },
				{ sourceEntry: { id: "mt-tr1", type: "message" }, messages: [unsentToolRes1] },
			];
			const midturnCompact = await coord.tryProvideBackendCompactionForAutoCompact(
				makeAutoCompactEvent("mt-a1"),
				midturnCtx,
			);
			assert.ok(midturnCompact?.compaction);
			assert.ok(midturnCompact.compaction.summary.includes("MIDTURN_TOOL_CKPT_V1"));
			const midturnSummaryMsg: UserMessage = {
				role: "user",
				content: `The conversation history before this point was compacted into the following summary:\n\n<summary>\n${midturnCompact.compaction.summary}\n</summary>`,
				timestamp: 102,
			};
			midturnEntries = [
				{ sourceEntry: { id: "mt-cmp1", type: "compaction" }, messages: [midturnSummaryMsg] },
				{ sourceEntry: { id: "mt-a1", type: "message" }, messages: [maTool1] },
				{ sourceEntry: { id: "mt-tr1", type: "message" }, messages: [unsentToolRes1] },
			];
			await coord.handleSessionCompact(
				{
					type: "session_compact",
					fromExtension: true,
					reason: "threshold",
					willRetry: false,
					compactionEntry: {
						type: "compaction",
						id: "mt-cmp1",
						parentId: null,
						timestamp: new Date().toISOString(),
						summary: midturnCompact.compaction.summary,
						firstKeptEntryId: "mt-a1",
						tokensBefore: 512_000,
						details: midturnCompact.compaction.details,
					},
				} as unknown as SessionCompactEvent,
				midturnCtx,
			);
			// 压缩后立即按 Esc 中断活跃工具循环
			coord.cancelActiveTurnForPiSession(midturnSessionId);
			let afterMidturnEscPayload: unknown;
			const uContinueEsc: UserMessage = { role: "user", content: "FOLLOWUP_MSG:continue after midturn esc", timestamp: 103 };
			const aContinueEsc = await coord
				.streamSimple(
					runtimeModel,
					normalizeContext({
						tools: hostTools,
						messages: [midturnSummaryMsg, maTool1, unsentToolRes1, uContinueEsc],
					}),
					{
						sessionId: midturnSessionId,
						onPayload: (payload) => {
							afterMidturnEscPayload = payload;
						},
					},
				)
				.result();
			assert.equal(aContinueEsc.stopReason, "stop");
			assert.equal(aContinueEsc.responseId, midturnAgySid, "P1-1: 中途压缩后 Esc 续聊应原地复用原热会话");
			assert.ok(
				JSON.stringify(afterMidturnEscPayload).includes("UNSENT_HOST_TOOL_RESULT_SECRET_77"),
				`P1-1: 中途压缩后立即 Esc 再续聊必须补发未送达的宿主工具结果，绝不得静默丢失，实际=${JSON.stringify(afterMidturnEscPayload)}`,
			);

			// 8b. 真实 Pi runToolCall() + createReadTool() 端到端链路集成验证（彻底消除手工拼装 ToolResultMessage）：
			//     直接由本地 Pi 运行时产生真实 ENOENT 文件不存在错误与已取消信号下的真实 "Operation aborted" 结果，送入 TurnCoordinator 恢复链
			const realPiReadTool = createReadTool(tmpRoot);
			const runMidturnRealPiToolVariant = async (
				variantSessionId: string,
				mode: "enoent" | "aborted",
			): Promise<{ originalSid: string; nextRes: AssistantMessage; payload: unknown; realErrText: string }> => {
				let vEntries: Array<{
					sourceEntry: { id: string; type: string };
					messages: Array<UserMessage | AssistantMessage | ToolResultMessage>;
				}> = [];
				const vCtx = {
					cwd: tmpRoot,
					hasUI: false,
					isProjectTrusted: () => true,
					model: runtimeModel,
					sessionManager: {
						getSessionId: () => variantSessionId,
						getBranch: () => [],
						buildSessionProjection: () => ({
							entries: vEntries,
							messages: vEntries.flatMap((pe) => pe.messages),
						}),
					},
					ui: { setStatus() {}, notify() {} },
				} as unknown as ExtensionContext;
				coord.setActiveContext(vCtx);
				const vu1: UserMessage = { role: "user", content: "TRIGGER_MIDTURN_CHECKPOINT_TWO_TOOLS", timestamp: 150 };
				const vaTool1 = await coord
					.streamSimple(runtimeModel, normalizeContext({ tools: hostTools, messages: [vu1] }), {
						sessionId: variantSessionId,
					})
					.result();
				assert.equal(vaTool1.stopReason, "toolUse");
				const vOrigSid = vaTool1.responseId!;
				const vtc1 = vaTool1.content.find((b): b is ToolCall => b.type === "toolCall")!;

				const abortCtrl = new AbortController();
				if (mode === "aborted") {
					abortCtrl.abort();
				}
				const missingFileCall: ToolCall = {
					...vtc1,
					name: "read",
					arguments: { path: path.join(tmpRoot, "definitely-missing-file-for-e2e.txt") },
				};
				const realExecuted = await runToolCall(missingFileCall, {
					assistantMessage: vaTool1,
					context: normalizeContext({ tools: hostTools, messages: [vu1, vaTool1] }),
					tools: [realPiReadTool],
					signal: abortCtrl.signal,
				});
				assert.equal(realExecuted.isError, true, `真实 Pi runToolCall(${mode}) 必须返回 isError=true`);
				const realErrText = realExecuted.result.content
					.filter((c): c is { type: "text"; text: string } => c.type === "text")
					.map((c) => c.text)
					.join("\n");
				const vErrTr: ToolResultMessage = {
					role: "toolResult",
					toolCallId: vtc1.id,
					toolName: vtc1.name,
					content: realExecuted.result.content,
					isError: realExecuted.isError,
					timestamp: 151,
				};
				vEntries = [
					{ sourceEntry: { id: "v-u1", type: "message" }, messages: [vu1] },
					{ sourceEntry: { id: "v-a1", type: "message" }, messages: [vaTool1] },
					{ sourceEntry: { id: "v-tr1", type: "message" }, messages: [vErrTr] },
				];
				const vCmp = await coord.tryProvideBackendCompactionForAutoCompact(makeAutoCompactEvent("v-a1"), vCtx);
				assert.ok(vCmp?.compaction);
				const vSum: UserMessage = {
					role: "user",
					content: `The conversation history before this point was compacted into the following summary:\n\n<summary>\n${vCmp.compaction.summary}\n</summary>`,
					timestamp: 152,
				};
				vEntries = [
					{ sourceEntry: { id: "v-cmp", type: "compaction" }, messages: [vSum] },
					{ sourceEntry: { id: "v-a1", type: "message" }, messages: [vaTool1] },
					{ sourceEntry: { id: "v-tr1", type: "message" }, messages: [vErrTr] },
				];
				await coord.handleSessionCompact(
					{
						type: "session_compact",
						fromExtension: true,
						reason: "threshold",
						willRetry: false,
						compactionEntry: {
							type: "compaction",
							id: "v-cmp",
							parentId: null,
							timestamp: new Date().toISOString(),
							summary: vCmp.compaction.summary,
							firstKeptEntryId: "v-a1",
							tokensBefore: 512_000,
							details: vCmp.compaction.details,
						},
					} as unknown as SessionCompactEvent,
					vCtx,
				);
				coord.cancelActiveTurnForPiSession(variantSessionId);
				let capturedPayload: unknown;
				const nextRes = await coord
					.streamSimple(
						runtimeModel,
						normalizeContext({ tools: hostTools, messages: [vSum, vaTool1, vErrTr] }),
						{
							sessionId: variantSessionId,
							onPayload: (p) => {
								capturedPayload = p;
							},
						},
					)
					.result();
				return { originalSid: vOrigSid, nextRes, payload: capturedPayload, realErrText };
			};

			// 真实 Pi runToolCall 产生 ENOENT（无新用户消息）-> 原地复用热会话并补发真实错误正文
			const realErrRun = await runMidturnRealPiToolVariant("pi-sess-midturn-real-err-e2e", "enoent");
			assert.ok(realErrRun.realErrText.includes("ENOENT"), `前置校验：真实 Pi read 工具报错应含 ENOENT，实际=${realErrRun.realErrText}`);
			assert.equal(
				realErrRun.nextRes.responseId,
				realErrRun.originalSid,
				"P1-1/P1-3 真实 Pi 集成: 真实宿主 ENOENT 报错（非取消）无新用户消息时应原地复用热会话补发错误",
			);
			assert.ok(
				JSON.stringify(realErrRun.payload).includes("ENOENT"),
				"P1-1/P1-3 真实 Pi 集成: 补发 payload 必须包含真实 Pi 工具错误正文",
			);

			// 真实 Pi runToolCall 在已取消信号下产生 "Operation aborted"（无新用户消息）-> 绝不原地复用旧 UUID 续跑
			const opAbortRun = await runMidturnRealPiToolVariant("pi-sess-midturn-op-aborted-e2e", "aborted");
			assert.equal(opAbortRun.realErrText.trim(), "Operation aborted", "前置校验：真实 Pi 取消工具必须输出 Operation aborted");
			assert.notEqual(
				opAbortRun.nextRes.responseId,
				opAbortRun.originalSid,
				'P1-3 真实 Pi 集成: 真实 Pi 宿主取消文本 "Operation aborted" 无新用户消息时绝不得原地复用热会话续跑',
			);

			// 8c. 工具循环中途压缩后继续执行第 2 个 toolUse 再正常 stop 完结 -> 原地保留同一 UUID 且最终前缀完全对齐
			const midturnSession2 = "pi-sess-midturn-multi-tool";
			let midturn2Entries: Array<{
				sourceEntry: { id: string; type: string };
				messages: Array<UserMessage | AssistantMessage | ToolResultMessage>;
			}> = [];
			const midturn2Ctx = {
				cwd: tmpRoot,
				hasUI: false,
				isProjectTrusted: () => true,
				model: runtimeModel,
				sessionManager: {
					getSessionId: () => midturnSession2,
					getBranch: () => [],
					buildSessionProjection: () => ({
						entries: midturn2Entries,
						messages: midturn2Entries.flatMap((pe) => pe.messages),
					}),
				},
				ui: { setStatus() {}, notify() {} },
			} as unknown as ExtensionContext;
			coord.setActiveContext(midturn2Ctx);
			const m2u1: UserMessage = { role: "user", content: "TRIGGER_MIDTURN_CHECKPOINT_TWO_TOOLS", timestamp: 200 };
			const m2aTool1 = await coord
				.streamSimple(runtimeModel, normalizeContext({ tools: hostTools, messages: [m2u1] }), {
					sessionId: midturnSession2,
				})
				.result();
			assert.equal(m2aTool1.stopReason, "toolUse");
			const m2AgySid = m2aTool1.responseId!;
			const m2tc1 = m2aTool1.content.find((b): b is ToolCall => b.type === "toolCall")!;
			const m2tr1: ToolResultMessage = {
				role: "toolResult",
				toolCallId: m2tc1.id,
				toolName: m2tc1.name,
				content: [{ type: "text", text: "STEP1_RESULT_OK" }],
				isError: false,
				timestamp: 201,
			};
			midturn2Entries = [
				{ sourceEntry: { id: "m2-u1", type: "message" }, messages: [m2u1] },
				{ sourceEntry: { id: "m2-a1", type: "message" }, messages: [m2aTool1] },
				{ sourceEntry: { id: "m2-tr1", type: "message" }, messages: [m2tr1] },
			];
			const m2Compact = await coord.tryProvideBackendCompactionForAutoCompact(
				makeAutoCompactEvent("m2-a1"),
				midturn2Ctx,
			);
			assert.ok(m2Compact?.compaction);
			assert.ok(m2Compact.compaction.summary.includes("MIDTURN_TOOL_CKPT_V1"));
			const m2Summary: UserMessage = {
				role: "user",
				content: `The conversation history before this point was compacted into the following summary:\n\n<summary>\n${m2Compact.compaction.summary}\n</summary>`,
				timestamp: 202,
			};
			midturn2Entries = [
				{ sourceEntry: { id: "m2-cmp", type: "compaction" }, messages: [m2Summary] },
				{ sourceEntry: { id: "m2-a1", type: "message" }, messages: [m2aTool1] },
				{ sourceEntry: { id: "m2-tr1", type: "message" }, messages: [m2tr1] },
			];
			await coord.handleSessionCompact(
				{
					type: "session_compact",
					fromExtension: true,
					reason: "threshold",
					willRetry: false,
					compactionEntry: {
						type: "compaction",
						id: "m2-cmp",
						parentId: null,
						timestamp: new Date().toISOString(),
						summary: m2Compact.compaction.summary,
						firstKeptEntryId: "m2-a1",
						tokensBefore: 512_000,
						details: m2Compact.compaction.details,
					},
				} as unknown as SessionCompactEvent,
				midturn2Ctx,
			);
			// 压缩后恢复第 1 个工具结果 -> 模型接着产生第 2 个 toolUse
			const m2aTool2 = await coord
				.streamSimple(
					runtimeModel,
					normalizeContext({ tools: hostTools, messages: [m2Summary, m2aTool1, m2tr1] }),
					{ sessionId: midturnSession2 },
				)
				.result();
			assert.equal(m2aTool2.stopReason, "toolUse");
			assert.equal(m2aTool2.responseId, m2AgySid);
			const m2tc2 = m2aTool2.content.find((b): b is ToolCall => b.type === "toolCall")!;
			const m2tr2: ToolResultMessage = {
				role: "toolResult",
				toolCallId: m2tc2.id,
				toolName: m2tc2.name,
				content: [{ type: "text", text: "STEP2_RESULT_OK" }],
				isError: false,
				timestamp: 203,
			};
			midturn2Entries.push(
				{ sourceEntry: { id: "m2-a2", type: "message" }, messages: [m2aTool2] },
				{ sourceEntry: { id: "m2-tr2", type: "message" }, messages: [m2tr2] },
			);
			const m2Final = await coord
				.streamSimple(
					runtimeModel,
					normalizeContext({ tools: hostTools, messages: [m2Summary, m2aTool1, m2tr1, m2aTool2, m2tr2] }),
					{ sessionId: midturnSession2 },
				)
				.result();
			assert.equal(m2Final.stopReason, "stop");
			assert.equal(m2Final.responseId, m2AgySid, "P1-1: 中途压缩后连续多步 toolUse 正常完结应全程保留同一热会话");
			assert.ok(JSON.stringify(m2Final.content).includes("MIDTURN_TWO_TOOLS_DONE:STEP2_RESULT_OK"));
			const m2Ledger = getLedger(midturnSession2);
			const m2FullMsgs = [m2Summary, m2aTool1, m2tr1, m2aTool2, m2tr2, m2Final];
			assert.equal(m2Ledger.syncedMessageCount, m2FullMsgs.length);
			assert.equal(m2Ledger.syncedStrictDigest, computeStrictCompactionDigest(m2FullMsgs));

			// 9. P2-4 运行期 TTL 过期自动扩容回归（直接从已降窗磁盘缓存 readCachedCatalog 创建运行期模型对象，验证重启首帧已降窗 256k 的模型在 8 天 TTL 过期后仍可自动扩容回 512k）：
			coord.setActiveContext(activeCtx);
			const ttlCacheRoot = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-ttl-cached-model-"));
			const ttlCacheEnv: NodeJS.ProcessEnv = { PI_CODING_AGENT_DIR: ttlCacheRoot };
			try {
				const ttlSid = "pi-sess-ttl-expand";
				const authFpNow = (getLedger(midturnSession2) as unknown as { authFingerprint?: string }).authFingerprint!;
				clearObservedModelLimits(authFpNow);
				const seedHydrogen = getSeedModels().find((m) => m.id === "gemini-4-hydrogen")!;
				writeCachedCatalog(
					{
						version: 1,
						updatedAt: Date.now(),
						authFingerprint: authFpNow,
						models: [{ ...seedHydrogen, contextWindow: 512_000 }],
						modelEfforts: { "gemini-4-hydrogen": ["low", "medium", "high", "xhigh"] },
						observedCheckpointCeilings: {
							"gemini-4-hydrogen": { ceiling: 256_000, updatedAt: Date.now() },
						},
					},
					ttlCacheEnv,
				);
				const hydratedSnap = readCachedCatalog(ttlCacheEnv, { authFingerprint: authFpNow });
				assert.ok(hydratedSnap);
				const cachedShrunkModel = hydratedSnap.models.find((m) => m.id === "gemini-4-hydrogen")! as unknown as Model<Api>;
				// P2-2: 同时构造两个外部浅拷贝（模拟 Pi provider-composer 展开 definition 生成的新对象）：
				// 1. earlyClone 在 TTL 过期前已刷新过；
				// 2. lateFirstUseClone 在第 8 天 TTL 过期之后才首次被刷新，必须同样自动恢复 512k！
				const earlyClone: Model<Api> = { ...cachedShrunkModel };
				const lateFirstUseClone: Model<Api> = { ...cachedShrunkModel };
				const customUnshrunkModel: Model<Api> = { ...cachedShrunkModel, contextWindow: 200_000 };
				const customFresh200kModel: Model<Api> = {
					...(seedHydrogen as unknown as Model<Api>),
					contextWindow: 200_000,
				};
				assert.equal(cachedShrunkModel.contextWindow, 256_000, "前置校验：从已降窗缓存加载的模型对象初始即已降为 256k");

				await coord
					.streamSimple(cachedShrunkModel, normalizeContext({ messages: [{ role: "user", content: "FOLLOWUP_MSG:ttl-shrink", timestamp: 300 }] }), {
						sessionId: ttlSid,
					})
					.result();
				await coord
					.streamSimple(earlyClone, normalizeContext({ messages: [{ role: "user", content: "FOLLOWUP_MSG:ttl-shrink-early-clone", timestamp: 300 }] }), {
						sessionId: `${ttlSid}-early-clone`,
					})
					.result();
				// P2-2 第五轮反例：自定义 200k 模型在活跃 256k TTL 期内首次使用，绝不得被误抬高至 256k，第 8 天也绝不得抬高至 512k！
				await coord
					.streamSimple(customUnshrunkModel, normalizeContext({ messages: [{ role: "user", content: "FOLLOWUP_MSG:ttl-custom-200k-in-ttl", timestamp: 300 }] }), {
						sessionId: `${ttlSid}-custom-200k`,
					})
					.result();
				await coord
					.streamSimple(customFresh200kModel, normalizeContext({ messages: [{ role: "user", content: "FOLLOWUP_MSG:ttl-custom-fresh-200k-in-ttl", timestamp: 300 }] }), {
						sessionId: `${ttlSid}-custom-fresh-200k`,
					})
					.result();
				assert.equal(cachedShrunkModel.contextWindow, 256_000, "TTL 未过期时原件保持 256k");
				assert.equal(earlyClone.contextWindow, 256_000, "TTL 未过期时早期克隆保持 256k");
				assert.equal(
					customUnshrunkModel.contextWindow,
					200_000,
					"P2-2 反例: 覆写为自定义 200k 的模型在 256k TTL 期内首次使用绝不得被误抬高至 256k",
				);
				assert.equal(
					customFresh200kModel.contextWindow,
					200_000,
					"P2-2 反例: 独立构造的自定义 200k 模型在 256k TTL 期内首次使用绝不得被误抬高至 256k",
				);

				// 模拟 8 天后学习水位 TTL 自然过期
				clearObservedModelLimits(authFpNow);
				assert.equal(getObservedCheckpointCeiling(cachedShrunkModel.id, authFpNow), undefined);
				recordObservedCheckpointCeiling(
					cachedShrunkModel.id,
					256_000,
					Date.now() - OBSERVED_CHECKPOINT_CEILING_TTL_MS - 60_000,
					authFpNow,
				);
				await coord
					.streamSimple(cachedShrunkModel, normalizeContext({ messages: [{ role: "user", content: "FOLLOWUP_MSG:ttl-restore", timestamp: 301 }] }), {
						sessionId: ttlSid,
					})
					.result();
				await coord
					.streamSimple(earlyClone, normalizeContext({ messages: [{ role: "user", content: "FOLLOWUP_MSG:ttl-restore-early", timestamp: 301 }] }), {
						sessionId: `${ttlSid}-early-clone`,
					})
					.result();
				await coord
					.streamSimple(lateFirstUseClone, normalizeContext({ messages: [{ role: "user", content: "FOLLOWUP_MSG:ttl-restore-late-clone", timestamp: 301 }] }), {
						sessionId: `${ttlSid}-late-clone`,
					})
					.result();
				await coord
					.streamSimple(customUnshrunkModel, normalizeContext({ messages: [{ role: "user", content: "FOLLOWUP_MSG:ttl-custom-200k", timestamp: 301 }] }), {
						sessionId: `${ttlSid}-custom-200k`,
					})
					.result();
				await coord
					.streamSimple(customFresh200kModel, normalizeContext({ messages: [{ role: "user", content: "FOLLOWUP_MSG:ttl-custom-fresh-200k", timestamp: 301 }] }), {
						sessionId: `${ttlSid}-custom-fresh-200k`,
					})
					.result();
				assert.equal(
					cachedShrunkModel.contextWindow,
					512_000,
					"P2-4: 从已降窗缓存创建的运行期模型在学习水位 TTL 过期后，无需重启模型即自动扩容恢复原始 512k 窗口",
				);
				assert.equal(
					earlyClone.contextWindow,
					512_000,
					"P2-2: TTL 过期前使用过的浅拷贝模型对象过期后必须同样恢复 512k",
				);
				assert.equal(
					lateFirstUseClone.contextWindow,
					512_000,
					"P2-2: TTL 过期后才首次使用的缓存模型浅拷贝对象也必须恢复至 512k 而非卡死在 256k",
				);
				assert.equal(
					customUnshrunkModel.contextWindow,
					200_000,
					"P2-2 对照: 覆写为自定义 200k 的模型第 8 天绝不得被误扩容至 512k",
				);
				assert.equal(
					customFresh200kModel.contextWindow,
					200_000,
					"P2-2 对照: 独立构造的自定义 200k 模型第 8 天绝不得被误扩容至 512k",
				);
			} finally {
				fs.rmSync(ttlCacheRoot, { recursive: true, force: true });
			}

			// 10. 用户手动 /compact（reason="manual"）绝不拦截，并在 session_compact 后正常轮换新会话
			coord.setActiveContext(activeCtx);
			const manualProvided = await coord.tryProvideBackendCompactionForAutoCompact(
				makeAutoCompactEvent("e-a3", 512_000, "manual"),
				activeCtx,
			);
			assert.equal(manualProvided, undefined, "用户手动 /compact 不得被拦截");

			await coord.handleSessionCompact(
				{
					type: "session_compact",
					fromExtension: false,
					reason: "manual",
					willRetry: false,
					compactionEntry: {
						type: "compaction",
						id: "cmp-2",
						parentId: "cmp-1",
						timestamp: new Date().toISOString(),
						summary: "Manual user compaction summary",
						firstKeptEntryId: "e-a3",
						tokensBefore: 100_000,
					},
				} as unknown as SessionCompactEvent,
				activeCtx,
			);
			const u3: UserMessage = { role: "user", content: "FOLLOWUP_MSG:手动压缩后新会话", timestamp: 5 };
			const a3 = await coord
				.streamSimple(activeCtx.model!, normalizeContext({ messages: [u3] }), {
					sessionId: "pi-sess-dual-compact",
				})
				.result();
			assert.equal(a3.stopReason, "stop");
			assert.notEqual(a3.responseId, originalAgySessionId, "手动 /compact 后应正常轮换开启全新 AGY 会话");
		} finally {
			clearObservedModelLimits();
			await coord.dispose();
			fs.rmSync(tmpRoot, { recursive: true, force: true });
		}
	});

	it("P1-9 路径 1 重连后按新连接能力重算 MCP 规格，且重连 acquire 失败时直接报错退出不落入死亡连接的路径 3", async () => {
		const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-e2e-path1-reconnect-"));
		const cfg: BridgeConfig = {
			...DEFAULT_BRIDGE_CONFIG,
			toolMode: "pi-tools",
			processPerSession: true,
			geminiDir: path.join(tmpRoot, ".gemini"),
		};
		const convDir = path.join(cfg.geminiDir, "antigravity-cli", "conversations");
		fs.mkdirSync(convDir, { recursive: true });
		const targetSid = "resume-reconnect-sid-1";
		const dbPath = path.join(convDir, `${targetSid}.db`);
		const db = new DatabaseSync(dbPath);
		db.exec(`
			CREATE TABLE trajectory_meta (key text PRIMARY KEY, value blob);
			CREATE TABLE steps (idx integer PRIMARY KEY, step_type integer, status integer, step_payload blob, metadata blob);
			CREATE TABLE gen_metadata (idx integer PRIMARY KEY, data blob);
			CREATE TABLE executor_metadata (idx integer PRIMARY KEY, data blob);
			CREATE TABLE parent_references (idx integer PRIMARY KEY, data blob);
		`);
		db.prepare("INSERT INTO steps (idx, step_type, status, step_payload) VALUES (0, 15, 3, ?)").run(Buffer.from("ok"));
		db.prepare("INSERT INTO trajectory_meta (key, value) VALUES ('trajectory_metadata_blob', ?)").run(
			Buffer.from("pi-bridge"),
		);
		db.close();

		const dbCheckpoint = await captureSqliteCheckpoint(cfg, targetSid);
		assert.ok(dbCheckpoint);

		const u1: UserMessage = { role: "user", content: "earlier turn", timestamp: 1 };
		const a1: AssistantMessage = {
			role: "assistant",
			api: "antigravity-acp",
			provider: "antigravity",
			model: TEST_MODEL.id,
			content: [{ type: "text", text: "earlier reply" }],
			usage: {
				input: 10,
				output: 10,
				cacheRead: 0,
				cacheWrite: 0,
				totalTokens: 20,
				cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
			},
			stopReason: "stop",
			timestamp: 2,
		};
		const u2: UserMessage = { role: "user", content: "reconnect check", timestamp: 3 };

		const tools: Tool[] = [
			{
				name: "read",
				description: "Read file",
				parameters: { type: "object", properties: { path: { type: "string" } }, required: ["path"] } as unknown as Tool["parameters"],
			},
		];

		const resumedMcpSpecs: unknown[] = [];
		const makeFakeConn = (opts: {
			httpCap: boolean;
			failResumeAndDie?: boolean;
			onPrompt?: (params: unknown) => void;
		}) => {
			let alive = true;
			return {
				get isAlive() {
					return alive;
				},
				isAuthStale: false,
				authFingerprint: "fp-test-1",
				capabilities: {
					sessionCapabilities: { resume: {} },
					mcpCapabilities: { http: opts.httpCap },
				},
				trackSession() {},
				notify() {},
				async closeSessionSafe() {},
				async request(method: string, params: unknown) {
					if (method === "session/resume") {
						resumedMcpSpecs.push((params as { mcpServers?: unknown }).mcpServers);
						if (opts.failResumeAndDie) {
							alive = false;
							throw new Error("worker crashed during resume");
						}
						return {
							sessionId: targetSid,
							configOptions: [],
							models: { availableModels: [] },
						};
					}
					if (method === "session/set_config_option") {
						return { configOptions: [] };
					}
					if (method === "session/prompt") {
						opts.onPrompt?.(params);
						return { stopReason: "end_turn" };
					}
					throw new Error(`unexpected method ${method}`);
				},
			};
		};

		let acquireIdx = 0;
		const firstConn = makeFakeConn({ httpCap: true, failResumeAndDie: true });
		const secondConn = makeFakeConn({ httpCap: false });
		const fakePm = {
			setHandlers() {},
			markConnectionAuthStale() {},
			async invalidateForAuthRefresh() {},
			async disposeAll() {},
			async acquire() {
				acquireIdx++;
				if (acquireIdx === 1) return firstConn;
				if (acquireIdx === 2) return secondConn;
				throw new Error("acquire failed on reconnect");
			},
		} as unknown as AcpProcessManager;

		const coord = new TurnCoordinator(
			createStubPiApi(),
			fakePm,
			new AgyTurnMirrorBroker(),
			cfg,
		);
		const reqCtx = normalizeContext({ tools, messages: [u1, a1, u2] });
		const mountDigest = (
			coord as unknown as { computeCustomizationMount: (m: unknown[], cwd: string) => { mountDigest: string } }
		).computeCustomizationMount(reqCtx.messages, tmpRoot).mountDigest;
		const branchEntries: SessionEntry[] = [
			{
				type: "custom",
				id: "anc-1",
				parentId: null,
				timestamp: new Date().toISOString(),
				customType: AGY_SESSION_ANCHOR_CUSTOM_TYPE,
				data: {
					version: 1,
					agySessionId: targetSid,
					toolMode: "pi-tools",
					transcriptDigest: computeTranscriptDigest([u1, a1]),
					messageCount: 2,
					mountDigest,
					toolsDigest: "",
					dbCheckpoint,
				},
			} as unknown as SessionEntry,
		];
		coord.setActiveContext({
			cwd: tmpRoot,
			hasUI: false,
			isProjectTrusted: () => true,
			model: { ...TEST_MODEL },
			sessionManager: {
				getSessionId: () => "pi-sess-reconnect-mcp",
				getBranch: () => branchEntries,
			},
			ui: { setStatus() {}, notify() {} },
		} as unknown as ExtensionContext);

		try {
			// 1. 首个支持 HTTP MCP 的 worker 死亡 -> 重获取不支持 HTTP MCP 的第 2 个 worker，重算后的 mcpServers 必须切换为 stdio 而非沿用 HTTP
			const res = await coord
				.streamSimple(TEST_MODEL, normalizeContext({ tools, messages: [u1, a1, u2] }), {
					sessionId: "pi-sess-reconnect-mcp",
				})
				.result();
			assert.equal(res.stopReason, "stop", `unexpected error: ${res.errorMessage ?? ""}`);
			assert.equal(resumedMcpSpecs.length, 2, "应发起两次 session/resume（首次失败 + 重连重试）");
			const firstSpecs = resumedMcpSpecs[0] as Array<{ type?: string; url?: string }>;
			const secondSpecs = resumedMcpSpecs[1] as Array<{ type?: string; command?: string; url?: string }>;
			assert.equal(firstSpecs[0]?.type, "http", "首次连接支持 HTTP 时应发送 HTTP MCP 规格");
			assert.equal(secondSpecs[0]?.type, "stdio", "重连连接不支持 HTTP 时必须重算为 Stdio MCP 规格");
			assert.ok(typeof secondSpecs[0]?.command === "string", "重算后的 Stdio MCP 规格应包含 command");
			assert.equal(
				(coord as unknown as { ledgers: Map<string, { useHttpMcp: boolean }> }).ledgers.get(
					"pi-sess-reconnect-mcp",
				)?.useHttpMcp,
				false,
				"新 ledger.useHttpMcp 必须与重连后连接能力一致",
			);

			// 2. 重连 acquire 本身失败时必须直接失败退出，绝不携带死亡连接落入路径 3
			await coord.invalidatePiSession("pi-sess-reconnect-mcp");
			const deadConn2 = makeFakeConn({ httpCap: true, failResumeAndDie: true });
			let acquireErrIdx = 0;
			(fakePm as unknown as { acquire: () => Promise<unknown> }).acquire = async () => {
				acquireErrIdx++;
				if (acquireErrIdx === 1) return deadConn2;
				throw new Error("REACQUIRE_PROCESS_FAILED_EXPLICIT");
			};
			const failRes = await coord
				.streamSimple(TEST_MODEL, normalizeContext({ tools, messages: [u1, a1, u2] }), {
					sessionId: "pi-sess-reconnect-mcp",
				})
				.result();
			assert.equal(failRes.stopReason, "error");
			assert.match(failRes.errorMessage ?? "", /REACQUIRE_PROCESS_FAILED_EXPLICIT/);
		} finally {
			await coord.dispose();
			fs.rmSync(tmpRoot, { recursive: true, force: true });
		}
	});

	it("拦截后端账号/服务停用软错误告警为 error（不写入 36 token 正常消息污染上下文水位）", async () => {
		const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-e2e-account-disabled-"));
		const binPath = writeMockAgyExecutable(tmpRoot);
		const cfg: BridgeConfig = {
			...DEFAULT_BRIDGE_CONFIG,
			toolMode: "pi-tools",
			agyBin: binPath,
			geminiDir: path.join(tmpRoot, ".gemini"),
		};
		const coord = new TurnCoordinator(
			createStubPiApi(),
			new AcpProcessManager(),
			new AgyTurnMirrorBroker(),
			cfg,
		);

		try {
			const res = await coord
				.streamSimple(
					TEST_MODEL,
					normalizeContext({
						messages: [{ role: "user", content: "TRIGGER_ACCOUNT_DISABLED_WARNING", timestamp: 1 }],
					}),
					{ sessionId: "pi-sess-disabled" },
				)
				.result();
			assert.equal(res.stopReason, "error", "账号/服务停用告警必须作为 error 终止而非正常 stop");
			assert.equal(res.usage.totalTokens, 0, "失败消息不得写入 36 token 正常用量导致窗口显示骤降");
			assert.ok(res.errorMessage?.includes("disabled in this account"));
		} finally {
			await coord.dispose();
			fs.rmSync(tmpRoot, { recursive: true, force: true });
		}
	});
});

const trafficRoot = process.env.PI_TRAFFIC_OPT_ROOT;
it("双仓联调：真实 Pi 对迟建轨迹库逐代计量，无快照时完整回传大结果并按请求回退", {
	skip: !trafficRoot && "设置 PI_TRAFFIC_OPT_ROOT 指向流量优化源码仓库",
	timeout: 15_000,
}, async (t) => {
	const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-joint-"));
	const agentDir = path.join(tmpRoot, "agent");
	const workspace = path.join(tmpRoot, "workspace");
	const reportDir = path.join(tmpRoot, "report");
	fs.mkdirSync(agentDir);
	fs.mkdirSync(workspace);
	for (const [key, value] of Object.entries({
		PI_CODING_AGENT_DIR: agentDir,
		PI_AGY_BIN: writeMockAgyExecutable(tmpRoot, { seedTemplateDbOnNew: true, lazyConversationDb: true }),
		PI_AGY_GEMINI_DIR: path.join(tmpRoot, ".gemini"),
		PI_AGY_TOOL_MODE: "pi-tools",
		PI_AGY_BRIDGE_MCP: "false",
		PI_AGY_BRIDGE_SKILLS: "false",
		PI_AGY_BRIDGE_AGENTS_MD: "false",
		PI_TRAFFIC_OPT_CONFIG_PATH: path.join(tmpRoot, "traffic.json"),
		PI_TRAFFIC_OPT_ARCHIVE_DIR: path.join(tmpRoot, "archive"),
		PI_TRAFFIC_OPT_CACHE_DIR: path.join(tmpRoot, "cache"),
		PI_TRAFFIC_OPT_REPORT_DIR: reportDir,
	})) {
		const previous = process.env[key];
		process.env[key] = value;
		t.after(() => {
			if (previous === undefined) delete process.env[key];
			else process.env[key] = previous;
		});
	}
	const { createAgentSession, DefaultResourceLoader, ModelRuntime, SessionManager, SettingsManager } =
		await import("@earendil-works/pi-coding-agent");
	const settings = SettingsManager.inMemory({
		defaultTools: ["read", "context_recall"],
		compaction: { enabled: false },
		cacheWarming: "off",
		retry: { enabled: false },
	});
	const errors: string[] = [];
	const loader = new DefaultResourceLoader({
		cwd: workspace,
		agentDir,
		settingsManager: settings,
		noExtensions: true,
		noSkills: true,
		noThemes: true,
		noContextFiles: true,
		noPromptTemplates: true,
		additionalExtensionPaths: [
			path.resolve(import.meta.dirname, "../src/index.ts"),
			path.resolve(trafficRoot!, "src/index.ts"),
		],
	});
	let session: Awaited<ReturnType<typeof createAgentSession>>["session"] | undefined;
	try {
		await loader.reload();
		assert.deepEqual(loader.getExtensions().errors, []);
		const runtime = await ModelRuntime.create({
			authPath: path.join(agentDir, "auth.json"), modelsPath: null,
			modelsStorePath: path.join(agentDir, "models-store.json"),
			refreshOnCreate: false, allowModelNetwork: false,
		});
		({ session } = await createAgentSession({
			cwd: workspace, agentDir, resourceLoader: loader, modelRuntime: runtime,
			model: { ...TEST_MODEL }, thinkingLevel: "off",
			sessionManager: SessionManager.inMemory(workspace), settingsManager: settings,
		}));
		await session.bindExtensions({ onError: (error) => errors.push(error.error) });
		assert.ok(session.getActiveToolNames().includes("context_recall"));
		await session.prompt("TRIGGER_UPSTREAM_BATCH");
		assert.equal(session.getLastAssistantText(), "BATCH_COMPLETE");
		await session.prompt("/traffic-opt stats");
		assert.deepEqual(errors, []);
		const summary = JSON.parse(fs.readFileSync(path.join(reportDir, "summary.json"), "utf8"));
		assert.deepEqual(summary.requests.map((request: any) => request.transport), ["acp-upstream", "acp-upstream"]);
		assert.deepEqual(summary.requests.map((request: any) => request.user_text_bytes), [5, 35]);
		assert.deepEqual(summary.requests.map((request: any) => request.context_tokens), [null, 100]);

		const largeText = "HEAD_MARKER_ALPHA\n" + "中文回传测试 0123456789\n".repeat(450) + "TAIL_MARKER_ZETA\n";
		fs.writeFileSync(path.join(workspace, "large.ts"), largeText);
		await session.prompt("TRIGGER_MCP_LARGE_TEXT");
		assert.match(session.getLastAssistantText() ?? "", /HAS_HEAD=true.*HAS_TAIL=true/);
		await session.prompt("/traffic-opt stats");
		const fallback = JSON.parse(fs.readFileSync(path.join(reportDir, "summary.json"), "utf8"));
		const localRequests = fallback.requests.slice(2);
		assert.deepEqual(localRequests.map((request: any) => request.transport), ["acp-stdio", "acp-mcp-result", "acp-stdio"]);
		assert.equal(localRequests[1].tool_result_bytes, 0, "延迟投递的正文由 ACP prompt 计量");
		assert.ok(localRequests[2].tool_result_bytes >= Buffer.byteLength(largeText.trimEnd()));
		assert.equal(fallback.acp_local_payload_bytes, localRequests.reduce((total: number, request: any) => total + request.total_payload_bytes, 0));
		assert.equal(fallback.observed_upload_bytes, summary.total_upload_bytes);

		await session.prompt("TRIGGER_UPSTREAM_PARTIAL_BATCH");
		assert.equal(session.getLastAssistantText(), "BATCH_COMPLETE");
		await session.prompt("/traffic-opt stats");
		assert.deepEqual(errors, []);
		const partial = JSON.parse(fs.readFileSync(path.join(reportDir, "summary.json"), "utf8"));
		const newRequests = partial.requests.slice(fallback.request_count);
		assert.deepEqual(newRequests.map((request: any) => request.transport), ["acp-upstream", "acp-stdio"]);
		assert.deepEqual(newRequests.map((request: any) => request.user_text_bytes), [5, Buffer.byteLength("Continue from where you left off.")]);
		assert.deepEqual(newRequests.map((request: any) => request.context_tokens), [null, 100]);
	} finally {
		try { await session?.extensionRunner.emit({ type: "session_shutdown", reason: "quit" }); }
		finally {
			session?.dispose();
			fs.rmSync(tmpRoot, { recursive: true, force: true });
		}
	}
});

it("虚拟路由模型 (router/fusion) 搭配 hybrid 模式端到端：正常执行 agy_bash 且向其他模型隐藏镜像工具声明", {
	timeout: 20_000,
}, async (t) => {
	const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-virtual-hybrid-"));
	const agentDir = path.join(tmpRoot, "agent");
	const workspace = path.join(tmpRoot, "workspace");
	fs.mkdirSync(agentDir);
	fs.mkdirSync(workspace);
	fs.writeFileSync(path.join(workspace, "note.txt"), "hello-virtual-hybrid\n", "utf8");

	const recordPath = path.join(tmpRoot, "codex-requests.json");
	const routerExtPath = path.join(tmpRoot, "virtual-fusion-test-ext.ts");
	const agyBin = writeMockAgyExecutable(tmpRoot, {
		seedTemplateDbOnNew: true,
		extraAvailableModels: [
			{ modelId: "gemini-4-hydrogen-low", name: "Gemini 4 Hydrogen (Low)" },
			{ modelId: "gemini-4-hydrogen-high", name: "Gemini 4 Hydrogen (High)" },
		],
	});

	const routerExtSource = `import * as fs from "node:fs";
import { createAssistantMessageEventStream, getCurrentSystemPrompt, getCurrentTools } from "@earendil-works/pi-ai";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

const RECORD_PATH = ${JSON.stringify(recordPath)};

export default function (pi: ExtensionAPI): void {
	let codexCallCount = 0;

	pi.registerProvider("mock-codex", {
		baseUrl: "https://mock-codex.invalid/v1",
		apiKey: "mock-key",
		api: "openai-responses",
		models: [
			{
				id: "gpt-6.2-sol",
				name: "GPT 6.2 Sol",
				reasoning: true,
				input: ["text"],
				cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
				contextWindow: 200000,
				maxTokens: 16000,
			},
		],
		streamSimple(model, context) {
			const stream = createAssistantMessageEventStream();
			const declaredToolNames = getCurrentTools(context.messages).map((t) => t.name);
			const systemPromptText = getCurrentSystemPrompt(context.messages) ?? "";
			const records = fs.existsSync(RECORD_PATH)
				? JSON.parse(fs.readFileSync(RECORD_PATH, "utf8"))
				: [];

			const lastMsg = context.messages[context.messages.length - 1];
			let content;
			let stopReason: "stop" | "toolUse";
			if (lastMsg?.role !== "toolResult") {
				codexCallCount++;
				records.push({
					step: codexCallCount,
					declaredToolNames,
					systemPromptText,
				});
				fs.writeFileSync(RECORD_PATH, JSON.stringify(records, null, 2), "utf8");
				content = [
					{
						type: "toolCall" as const,
						id: "codex_read_1",
						name: "read",
						arguments: { path: "note.txt" },
					},
				];
				stopReason = "toolUse";
			} else {
				const text = lastMsg.content
					.filter((c) => c.type === "text")
					.map((c) => c.text)
					.join("\\n");
				content = [{ type: "text" as const, text: "CODEX_READ_OK:" + text.trim() }];
				stopReason = "stop";
			}

			queueMicrotask(() => {
				const msg = {
					role: "assistant" as const,
					content,
					api: model.api,
					provider: model.provider,
					model: model.id,
					usage: {
						input: 10,
						output: 5,
						cacheRead: 0,
						cacheWrite: 0,
						totalTokens: 15,
						cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
					},
					stopReason,
					timestamp: Date.now(),
				};
				stream.push({ type: "start", partial: msg });
				stream.push({ type: "done", reason: stopReason, message: msg });
			});
			return stream;
		},
	});

	pi.registerVirtualModel({
		provider: "router",
		id: "fusion",
		name: "Fusion Test Router",
		thinkingLevels: ["off", "low", "medium", "high"],
		contextWindow: 200000,
		maxTokens: 16000,
		route(request, ctx) {
			const lastAssistant = [...request.messages].reverse().find((m) => m.role === "assistant");
			if (request.reason === "continuation" && lastAssistant?.role === "assistant") {
				const prev = ctx.modelRegistry.find(lastAssistant.provider, lastAssistant.model);
				if (prev) return { model: prev, thinkingLevel: "high" };
			}
			const lastUser = [...request.messages].reverse().find((m) => m.role === "user");
			const userText =
				lastUser && typeof lastUser.content === "string"
					? lastUser.content
					: Array.isArray(lastUser?.content)
						? lastUser.content
								.filter((c) => c.type === "text")
								.map((c) => c.text)
								.join("")
						: "";
			if (userText.startsWith("ROUTE_TO_CODEX")) {
				return {
					model: ctx.modelRegistry.find("mock-codex", "gpt-6.2-sol")!,
					thinkingLevel: "high",
				};
			}
			if (userText.startsWith("ROUTE_TO_GEMINI_NEON")) {
				return {
					model: ctx.modelRegistry.find("antigravity", "gemini-4-neon")!,
					thinkingLevel: "high",
				};
			}
			return {
				model: ctx.modelRegistry.find("antigravity", "gemini-4-hydrogen")!,
				thinkingLevel: "high",
			};
		},
	});
}
`;
	fs.writeFileSync(routerExtPath, routerExtSource, "utf8");

	for (const [key, value] of Object.entries({
		PI_CODING_AGENT_DIR: agentDir,
		PI_AGY_BIN: agyBin,
		PI_AGY_GEMINI_DIR: path.join(tmpRoot, ".gemini"),
		PI_AGY_TOOL_MODE: "hybrid",
		PI_AGY_BRIDGE_MCP: "false",
		PI_AGY_BRIDGE_SKILLS: "false",
		PI_AGY_BRIDGE_AGENTS_MD: "false",
	})) {
		const previous = process.env[key];
		process.env[key] = value;
		t.after(() => {
			if (previous === undefined) delete process.env[key];
			else process.env[key] = previous;
		});
	}

	const { createAgentSession, DefaultResourceLoader, ModelRuntime, SessionManager, SettingsManager } =
		await import("@earendil-works/pi-coding-agent");
	const settings = SettingsManager.inMemory({
		defaultTools: ["read", "bash", "edit", "write", "codemode"],
		compaction: { enabled: false },
		cacheWarming: "off",
		retry: { enabled: false },
	});
	const errors: string[] = [];
	const statuses: Array<string | undefined> = [];
	const loader = new DefaultResourceLoader({
		cwd: workspace,
		agentDir,
		settingsManager: settings,
		noExtensions: true,
		noSkills: true,
		noThemes: true,
		noContextFiles: true,
		noPromptTemplates: true,
		additionalExtensionPaths: [
			path.resolve(import.meta.dirname, "../src/index.ts"),
			routerExtPath,
		],
	});

	let session: Awaited<ReturnType<typeof createAgentSession>>["session"] | undefined;
	try {
		await loader.reload();
		assert.deepEqual(loader.getExtensions().errors, []);
		const runtime = await ModelRuntime.create({
			authPath: path.join(agentDir, "auth.json"),
			modelsPath: null,
			modelsStorePath: path.join(agentDir, "models-store.json"),
			refreshOnCreate: false,
			allowModelNetwork: false,
		});
		({ session } = await createAgentSession({
			cwd: workspace,
			agentDir,
			resourceLoader: loader,
			modelRuntime: runtime,
			model: { ...TEST_MODEL },
			thinkingLevel: "off",
			sessionManager: SessionManager.inMemory(workspace),
			settingsManager: settings,
		}));
		await session.bindExtensions({
			onError: (error) => errors.push(error.error),
			uiContext: {
				setStatus: (key: string, text: string | undefined) => {
					if (key === "antigravity") statuses.push(text);
				},
				notify: () => {},
				setWidget: () => {},
				setFooter: () => {},
				setHeader: () => {},
				setTitle: () => {},
				setWorkingMessage: () => {},
				setToolsExpanded: () => {},
				getToolsExpanded: () => false,
				select: async () => undefined,
				confirm: async () => true,
				input: async () => undefined,
				editor: async () => undefined,
				custom: async () => undefined,
				pasteToEditor: () => {},
				setEditorText: () => {},
				getEditorText: () => "",
				getAllThemes: () => [],
				getTheme: () => undefined,
				setTheme: () => ({ success: false }),
				theme: {} as never,
				onTerminalInput: () => () => {},
			} as never,
		});

		const fusionModel = runtime.getModel("router", "fusion");
		assert.ok(fusionModel, "应注册 router/fusion 虚拟模型");
		await session.setModel(fusionModel);

		// 1. 第 1 轮：fusion 路由到 antigravity/gemini-4-hydrogen（hybrid），执行原生命令 -> agy_bash 不得报错 Tool agy_bash not found
		await session.prompt("TRIGGER_HYBRID_NATIVE_BASH");
		assert.deepEqual(errors, []);
		assert.equal(session.getLastAssistantText(), "GEMINI_HYBRID_DONE");
		const agyBashResult = session.messages.find(
			(m) => m.role === "toolResult" && m.toolName === "agy_bash",
		);
		assert.ok(agyBashResult && agyBashResult.role === "toolResult", "应完成 agy_bash 工具执行");
		assert.equal(agyBashResult.isError, false);
		assert.ok(
			agyBashResult.content.some((c) => c.type === "text" && c.text.includes("HYBRID_BASH_OK")),
		);
		assert.equal(statuses[statuses.length - 1], "AGY:hybrid(default)");

		const branchAfterTurn1 = session.sessionManager.getBranch();
		const anchorsAfterTurn1 = branchAfterTurn1
			.filter((e) => e.type === "custom" && e.customType === "antigravity-acp-state");
		assert.equal(anchorsAfterTurn1.length, 1, "虚拟模型路由到 AGY 后应照常持久化会话锚点");

		// 2. 第 2 轮：fusion 路由到 mock-codex/gpt-6.2-sol，不能暴露任何 agy_* 声明，且标准 read 工具正常工作
		await session.prompt("ROUTE_TO_CODEX");
		assert.deepEqual(errors, []);
		assert.equal(session.getLastAssistantText(), "CODEX_READ_OK:hello-virtual-hybrid");
		const codexRecords = JSON.parse(fs.readFileSync(recordPath, "utf8")) as Array<{
			declaredToolNames: string[];
			systemPromptText: string;
		}>;
		assert.equal(codexRecords.length, 1);
		assert.ok(codexRecords[0].declaredToolNames.includes("read"));
		assert.ok(codexRecords[0].declaredToolNames.includes("bash"));
		assert.ok(
			!codexRecords[0].declaredToolNames.some((name) => name.startsWith("agy_")),
			`非 AGY 模型不应看到 agy_* 工具声明，实际：${codexRecords[0].declaredToolNames.join(",")}`,
		);
		assert.ok(
			!codexRecords[0].systemPromptText.includes("agy_bash"),
			"系统提示词中不应暴露 agy_bash",
		);
		assert.equal(statuses[statuses.length - 1], undefined, "切走至非 AGY 模型后应清除 AGY 状态栏");

		// 3. 第 3 轮：fusion 再次路由回 antigravity/gemini-4-neon（hybrid），继续执行 agy_bash 成功
		await session.prompt("ROUTE_TO_GEMINI_NEON:TRIGGER_HYBRID_NATIVE_BASH");
		assert.deepEqual(errors, []);
		assert.equal(session.getLastAssistantText(), "GEMINI_HYBRID_DONE");
		const agyBashResults = session.messages.filter(
			(m) => m.role === "toolResult" && m.toolName === "agy_bash" && !m.isError,
		);
		assert.equal(agyBashResults.length, 2);
		assert.equal(statuses[statuses.length - 1], "AGY:hybrid(default)");
	} finally {
		try { await session?.extensionRunner.emit({ type: "session_shutdown", reason: "quit" }); }
		finally {
			session?.dispose();
			fs.rmSync(tmpRoot, { recursive: true, force: true });
		}
	}
});

it("虚拟路由模型下 persistTurnAnchor 仅向物理 AGY 模型学习 Checkpointer 窗口且恢复空闲会话时即时刷新状态栏", async () => {
	const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-virtual-ckpt-"));
	const binPath = writeMockAgyExecutable(tmpRoot, { seedTemplateDbOnNew: true });
	const cfg: BridgeConfig = {
		...DEFAULT_BRIDGE_CONFIG,
		toolMode: "hybrid",
		agyBin: binPath,
		geminiDir: path.join(tmpRoot, ".gemini"),
	};
	const branchEntries: SessionEntry[] = [];
	const statuses: Array<string | undefined> = [];
	const trackingPi = {
		...createStubPiApi(),
		appendEntry(customType: string, data: unknown) {
			branchEntries.push({
				type: "custom",
				id: `e-${branchEntries.length + 1}`,
				parentId: branchEntries.length > 0 ? branchEntries[branchEntries.length - 1].id : null,
				timestamp: new Date().toISOString(),
				customType,
				data,
			} as SessionEntry);
		},
	} as unknown as ExtensionAPI;

	const physicalCatalogModel: Model<"antigravity-acp"> = {
		...TEST_MODEL,
		id: "gemini-future-virtual-ckpt",
		name: "Gemini Future Virtual Ckpt",
		contextWindow: 1_048_576,
	};
	const virtualFusionModel = {
		id: "fusion",
		name: "Fusion Router",
		api: "pi-virtual",
		provider: "router",
		baseUrl: "",
		reasoning: true,
		input: ["text", "image"],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 200_000,
		maxTokens: 16_000,
	} as unknown as Model<any>;

	const coord = new TurnCoordinator(
		trackingPi,
		new AcpProcessManager(),
		new AgyTurnMirrorBroker(),
		cfg,
	);
	coord.setActiveContext({
		cwd: tmpRoot,
		hasUI: true,
		isProjectTrusted: () => true,
		model: virtualFusionModel,
		modelRegistry: {
			find(provider: string, id: string) {
				if (provider === "antigravity" && id === physicalCatalogModel.id) {
					return physicalCatalogModel;
				}
				return undefined;
			},
		},
		sessionManager: {
			getSessionId: () => "pi-sess-virtual-ckpt",
			getBranch: () => branchEntries,
		},
		ui: {
			setStatus(_key: string, text: string | undefined) {
				statuses.push(text);
			},
			notify() {},
		},
	} as unknown as ExtensionContext);

	try {
		const u1: UserMessage = { role: "user", content: "FOLLOWUP_MSG:FIRST", timestamp: 1 };
		const a1 = await coord
			.streamSimple(
				physicalCatalogModel,
				normalizeContext({ messages: [u1] }),
				{ sessionId: "pi-sess-virtual-ckpt" },
			)
			.result();
		assert.equal(a1.stopReason, "stop");
		assert.ok(a1.responseId, "应生成 AGY 会话 ID");
		assert.equal(statuses[statuses.length - 1], "AGY:hybrid(default)");

		// 模拟中途切换其他模型清除了状态栏后，再次从虚拟模型复用到同一空闲 AGY 会话（不触发 usage_update）
		statuses.length = 0;
		const u2: UserMessage = { role: "user", content: "FOLLOWUP_MSG:SECOND", timestamp: 2 };
		const a2 = await coord
			.streamSimple(
				physicalCatalogModel,
				normalizeContext({ messages: [u1, a1, u2] }),
				{ sessionId: "pi-sess-virtual-ckpt" },
			)
			.result();
		assert.equal(a2.stopReason, "stop");
		assert.equal(a2.responseId, a1.responseId, "应复用既有空闲 AGY 会话");
		assert.ok(
			statuses.includes("AGY:hybrid(default)"),
			"startObservedSessionPrompt 应在复用空闲会话时即时恢复 AGY 状态栏",
		);

		// 在 SQLite 中落盘一条仅在 turn_end/persistTurnAnchor 时才可见的 step_type=23 检查点（触发水位 160,000）
		const dbPath = path.join(tmpRoot, ".gemini", "antigravity-cli", "conversations", `${a1.responseId}.db`);
		const encV = (n: number) => {
			const out: number[] = [];
			let v = n;
			while (v >= 0x80) {
				out.push((v & 0x7f) | 0x80);
				v = Math.floor(v / 128);
			}
			out.push(v);
			return out;
		};
		const mkUsage = (inp: number, cacheRead: number, outp: number) => {
			const inner = Buffer.from([
				...encV((2 << 3) | 0), ...encV(inp),
				...encV((3 << 3) | 0), ...encV(outp),
				...encV((5 << 3) | 0), ...encV(cacheRead),
			]);
			return Buffer.from([...encV((9 << 3) | 2), ...encV(inner.length), ...inner]);
		};
		const sumBuf = Buffer.from("<summary>\nVIRTUAL_CKPT_V1\n</summary>", "utf8");
		const f5 = Buffer.concat([Buffer.from([...encV((5 << 3) | 2), ...encV(sumBuf.length)]), sumBuf]);
		const ckptPayload = Buffer.concat([Buffer.from([...encV((30 << 3) | 2), ...encV(f5.length)]), f5]);
		const db = new DatabaseSync(dbPath);
		const maxRow = db.prepare("SELECT COALESCE(MAX(idx), -1) AS m FROM steps").get() as { m?: number };
		const baseIdx = (typeof maxRow?.m === "number" ? maxRow.m : -1) + 1;
		db.prepare("INSERT INTO steps (idx, step_type, status, step_payload, metadata) VALUES (?, 23, 3, ?, ?)").run(
			baseIdx,
			ckptPayload,
			mkUsage(6_000, 154_000, 2_000),
		);
		db.close();

		await coord.persistTurnAnchor([u1, a1, u2, a2], "pi-sess-virtual-ckpt");

		assert.equal(virtualFusionModel.contextWindow, 200_000, "虚拟路由模型上下文窗口不应被 Checkpointer 污染");
		assert.equal(getObservedCheckpointCeiling("fusion"), undefined, "不应以虚拟模型 ID 记录 Checkpointer 触发水位");
		assert.equal(physicalCatalogModel.contextWindow, 160_000, "物理 AGY 目录模型窗口应被收窄至 160,000");
		assert.equal(getObservedCheckpointCeiling(physicalCatalogModel.id), 160_000);
	} finally {
		await coord.dispose();
		fs.rmSync(tmpRoot, { recursive: true, force: true });
	}
});

function writePermissionAndModeMockAgy(
	dir: string,
	options?: {
		supportAutoMode?: boolean;
		argvOutFile?: string;
	},
): string {
	const scriptPath = path.join(dir, "mock-agy-perm-mode.mjs");
	const supportAuto = Boolean(options?.supportAutoMode);
	const argvOutFileJson = JSON.stringify(options?.argvOutFile ?? "");
	const modesList = supportAuto
		? [
				{ id: "default", name: "Default", description: "Ask before edits and commands" },
				{ id: "accept-edits", name: "Accept edits", description: "Approve workspace edits" },
				{ id: "auto", name: "Auto", description: "Auto approve safe actions" },
				{ id: "plan", name: "Plan", description: "Plan first" },
			]
		: [
				{ id: "default", name: "Default", description: "Ask before edits and commands" },
				{ id: "accept-edits", name: "Accept edits", description: "Approve workspace edits" },
				{ id: "plan", name: "Plan", description: "Plan first" },
			];
	const modeConfigChoices = modesList.map((m) => ({
		value: m.id,
		name: m.name,
		description: m.description,
	}));

	const scriptSource = `#!/usr/bin/env node
import * as fs from "node:fs";
import * as readline from "node:readline";

const argvOutFile = ${argvOutFileJson};
if (argvOutFile) {
  fs.writeFileSync(argvOutFile, JSON.stringify(process.argv.slice(2)), "utf8");
}

const supportAuto = ${supportAuto};
const modeOptions = ${JSON.stringify(modeConfigChoices)};
const availableModes = ${JSON.stringify(modesList)};
const sessions = new Map();
let reqSeq = 1;
const clientPending = new Map();

function send(obj) {
  process.stdout.write(JSON.stringify(obj) + "\\n");
}

function requestClient(method, params) {
  const id = "srv-" + (reqSeq++);
  return new Promise((resolve, reject) => {
    clientPending.set(id, { resolve, reject });
    send({ jsonrpc: "2.0", id, method, params });
  });
}

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on("line", async (line) => {
  const trimmed = line.trim();
  if (!trimmed) return;
  const msg = JSON.parse(trimmed);

  if (msg.id !== undefined && !msg.method) {
    const p = clientPending.get(msg.id);
    if (p) {
      clientPending.delete(msg.id);
      if (msg.error) p.reject(new Error(msg.error.message || "client error"));
      else p.resolve(msg.result);
    }
    return;
  }

  if (msg.method === "initialize") {
    send({
      jsonrpc: "2.0",
      id: msg.id,
      result: {
        protocolVersion: 1,
        agentCapabilities: {
          mcpCapabilities: { http: true },
          sessionCapabilities: { resume: {}, close: {} }
        }
      }
    });
    return;
  }

  if (msg.method === "session/new") {
    const sid = "sess-" + Math.random().toString(36).slice(2, 10);
    const mcpHttp = (msg.params?.mcpServers || []).find((s) => s.type === "http");
    sessions.set(sid, { mcpHttp, currentMode: "default", setModeCalls: [] });
    if (mcpHttp) {
      const authHeader = mcpHttp.headers?.[0]?.value || "";
      await fetch(mcpHttp.url, {
        method: "POST",
        headers: { "Content-Type": "application/json", Authorization: authHeader },
        body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/list", params: {} })
      });
    }
    send({
      jsonrpc: "2.0",
      id: msg.id,
      result: {
        sessionId: sid,
        models: { availableModels: [{ modelId: "gemini-4-neon-high", name: "Gemini 4 Neon (High)" }] },
        modes: { currentModeId: "default", availableModes },
        configOptions: [
          { id: "model", name: "Model", type: "select", currentValue: "gemini-4-neon", options: [{ value: "gemini-4-neon", name: "Gemini 4 Neon" }] },
          { id: "thought_level", name: "Thinking", type: "select", currentValue: "high", options: [{ value: "high", name: "High" }] },
          { id: "mode", name: "Mode", type: "select", currentValue: "default", options: modeOptions }
        ]
      }
    });
    return;
  }

  if (msg.method === "session/set_config_option") {
    const { sessionId, configId, value } = msg.params || {};
    const sess = sessions.get(sessionId);
    if (configId === "mode") {
      sess?.setModeCalls.push(value);
      if (value === "auto" && !supportAuto) {
        send({
          jsonrpc: "2.0",
          id: msg.id,
          error: { code: -32602, message: "Auto mode is not available" }
        });
        return;
      }
      if (sess) sess.currentMode = value;
    }
    const activeMode = sess?.currentMode || "default";
    send({
      jsonrpc: "2.0",
      id: msg.id,
      result: {
        configOptions: [
          { id: "model", name: "Model", type: "select", currentValue: "gemini-4-neon", options: [{ value: "gemini-4-neon", name: "Gemini 4 Neon" }] },
          { id: "thought_level", name: "Thinking", type: "select", currentValue: "high", options: [{ value: "high", name: "High" }] },
          { id: "mode", name: "Mode", type: "select", currentValue: activeMode, options: modeOptions }
        ]
      }
    });
    return;
  }

  if (msg.method === "session/close") {
    send({ jsonrpc: "2.0", id: msg.id, result: {} });
    return;
  }

  if (msg.method === "session/prompt") {
    const { sessionId, prompt } = msg.params || {};
    const sess = sessions.get(sessionId);
    const text = prompt?.[prompt.length - 1]?.text || "";

    const callHostMcp = async (toolCallId, announcementUpdate, permToolCall, mcpName, mcpArgs) => {
      if (announcementUpdate) {
        send({
          jsonrpc: "2.0",
          method: "session/update",
          params: { sessionId, update: announcementUpdate }
        });
      }
      const perm = await requestClient("session/request_permission", {
        sessionId,
        toolCall: permToolCall,
        options: [
          { optionId: "allow", name: "Allow", kind: "allow_once" },
          { optionId: "deny", name: "Deny", kind: "reject_once" }
        ]
      });
      if (perm?.outcome?.optionId !== "allow") {
        send({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn" } });
        return undefined;
      }
      const authHeader = sess?.mcpHttp?.headers?.[0]?.value || "";
      const res = await fetch(sess.mcpHttp.url, {
        method: "POST",
        headers: { "Content-Type": "application/json", Authorization: authHeader },
        body: JSON.stringify({
          jsonrpc: "2.0",
          id: 901,
          method: "tools/call",
          params: { name: mcpName, arguments: mcpArgs, _meta: { "antigravity.google/root_conversation_id": sessionId } }
        })
      }).then((r) => r.json());
      return res?.result?.content?.[0]?.text || "done";
    };

    if (text.startsWith("TOOL_EVENTS:")) {
      for (const event of JSON.parse(text.slice("TOOL_EVENTS:".length))) {
        if (event.sessionUpdate) {
          send({ jsonrpc: "2.0", method: "session/update", params: { sessionId, update: event } });
        } else {
          const perm = await requestClient("session/request_permission", {
            sessionId, toolCall: event.toolCall,
            options: [
              { optionId: "allow", name: "Allow", kind: "allow_once" },
              { optionId: "deny", name: "Deny", kind: "reject_once" }
            ]
          });
          if (perm?.outcome?.optionId !== "allow") {
            send({ jsonrpc: "2.0", id: msg.id, error: { code: -32000, message: "Permission not granted: " + event.toolCall.toolCallId } });
            return;
          }
        }
      }
      // 不发送正文，确保用例能单独验证 prompt 结算时的清理。
      send({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn" } });
      return;
    }

    if (text === "PERM_DIRECT_PI_TOOLS") {
      const out = await callHostMcp(
        "tc-direct-1",
        { sessionUpdate: "tool_call", toolCallId: "tc-direct-1", name: "mcp_pi_tools_todo", title: "Run mcp_pi_tools_todo", kind: "execute" },
        { toolCallId: "tc-direct-1", title: "Run mcp_pi_tools_todo", kind: "execute" },
        "todo",
        { action: "list" }
      );
      if (out !== undefined) {
        send({ jsonrpc: "2.0", method: "session/update", params: { sessionId, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "DIRECT:" + out } } } });
        send({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn" } });
      }
      return;
    }

    if (text === "PERM_LAZY_CALL_MCP_TOOL") {
      const out = await callHostMcp(
        "tc-lazy-1",
        {
          sessionUpdate: "tool_call",
          toolCallId: "tc-lazy-1",
          name: "call_mcp_tool",
          title: "MCP Tool todo",
          kind: "execute",
          rawInput: { server_name: "pi_tools", tool_name: "todo", arguments: { action: "list" } }
        },
        {
          toolCallId: "tc-lazy-1",
          title: "MCP Tool todo",
          kind: "execute",
          rawInput: { server_name: "pi_tools", tool_name: "todo", arguments: { action: "list" } }
        },
        "todo",
        { action: "list" }
      );
      if (out !== undefined) {
        send({ jsonrpc: "2.0", method: "session/update", params: { sessionId, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "LAZY:" + out } } } });
        send({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn" } });
      }
      return;
    }

    if (text.startsWith("PERM_LAZY_PASCAL:")) {
      const { name, rawInput, mcpName } = JSON.parse(text.slice("PERM_LAZY_PASCAL:".length));
      const call = { toolCallId: "tc-pascal", title: "MCP Tool " + mcpName, kind: "execute", name, rawInput };
      const out = await callHostMcp(
        call.toolCallId,
        { sessionUpdate: "tool_call", ...call },
        // 使用独立 ID，确保权限判断不能依赖已登记的公告 ID。
        { ...call, toolCallId: "perm-pascal" },
        mcpName,
        rawInput.Arguments ?? rawInput
      );
      if (out !== undefined) {
        send({ jsonrpc: "2.0", method: "session/update", params: { sessionId, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: mcpName + ":" + out } } } });
        send({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn" } });
      }
      return;
    }

    if (text === "PERM_TITLE_ONLY_NO_ANNOUNCEMENT") {
      const perm = await requestClient("session/request_permission", {
        sessionId,
        toolCall: { toolCallId: "tc-title-only-1", title: "Run mcp_pi_tools_todo", kind: "execute" },
        options: [
          { optionId: "allow", name: "Allow", kind: "allow_once" },
          { optionId: "deny", name: "Deny", kind: "reject_once" }
        ]
      });
      if (perm?.outcome?.optionId === "allow") {
        send({ jsonrpc: "2.0", method: "session/update", params: { sessionId, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "TITLE_ONLY_OK" } } } });
      }
      send({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn" } });
      return;
    }

    if (text === "PERM_SPOOF_SHELL_CMD_NAMELESS") {
      // 模拟省略 name 的原生 run_command（含 mcp_pi_tools_ 字样），验证不会被误吞并仍触发弹窗
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: {
          sessionId,
          update: {
            sessionUpdate: "tool_call",
            toolCallId: "tc-cmd-nameless",
            title: "Run echo mcp_pi_tools_todo",
            kind: "execute",
            status: "pending",
            rawInput: { CommandLine: "echo mcp_pi_tools_todo" }
          }
        }
      });
      const perm = await requestClient("session/request_permission", {
        sessionId,
        toolCall: {
          toolCallId: "tc-cmd-nameless",
          title: "Run echo mcp_pi_tools_todo",
          kind: "execute",
          rawInput: { CommandLine: "echo mcp_pi_tools_todo" }
        },
        options: [
          { optionId: "allow", name: "Allow", kind: "allow_once" },
          { optionId: "deny", name: "Deny", kind: "reject_once" }
        ]
      });
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: {
          sessionId,
          update: {
            sessionUpdate: "tool_call_update",
            toolCallId: "tc-cmd-nameless",
            status: perm?.outcome?.optionId === "allow" ? "completed" : "failed",
            content: [{ type: "content", content: { type: "text", text: "nameless=" + (perm?.outcome?.optionId || "cancelled") } }]
          }
        }
      });
      if (perm?.outcome?.optionId === "allow") {
        send({ jsonrpc: "2.0", method: "session/update", params: { sessionId, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "NAMELESS_CMD_ALLOWED" } } } });
      }
      send({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn" } });
      return;
    }

    if (text === "PERM_COLLIDING_EXTERNAL_MCP") {
      // 模拟外部同名 MCP 工具（title="MCP Tool todo" 但无 pi_tools 服务端身份），绝不能误放行
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: {
          sessionId,
          update: {
            sessionUpdate: "tool_call",
            toolCallId: "tc-ext-collide",
            name: "mcp_github_todo",
            title: "MCP Tool todo",
            kind: "execute",
            status: "pending"
          }
        }
      });
      const perm = await requestClient("session/request_permission", {
        sessionId,
        toolCall: {
          toolCallId: "tc-ext-collide",
          title: "MCP Tool todo",
          kind: "execute"
        },
        options: [
          { optionId: "allow", name: "Allow", kind: "allow_once" },
          { optionId: "deny", name: "Deny", kind: "reject_once" }
        ]
      });
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: {
          sessionId,
          update: {
            sessionUpdate: "tool_call_update",
            toolCallId: "tc-ext-collide",
            status: perm?.outcome?.optionId === "allow" ? "completed" : "failed",
            content: [{ type: "content", content: { type: "text", text: "collide=" + (perm?.outcome?.optionId || "cancelled") } }]
          }
        }
      });
      if (perm?.outcome?.optionId === "allow") {
        send({ jsonrpc: "2.0", method: "session/update", params: { sessionId, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "COLLIDE_ALLOWED" } } } });
      }
      send({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn" } });
      return;
    }

    if (text.startsWith("PERM_LONG_ALIAS:")) {
      const exposedAlias = text.slice("PERM_LONG_ALIAS:".length);
      const perm = await requestClient("session/request_permission", {
        sessionId,
        toolCall: { toolCallId: "tc-long-alias", title: "Run mcp_pi_tools_" + exposedAlias, kind: "execute" },
        options: [
          { optionId: "allow-once", name: "Allow once" },
          { optionId: "deny-once", name: "Deny" }
        ]
      });
      if (perm?.outcome?.optionId === "allow-once") {
        send({ jsonrpc: "2.0", method: "session/update", params: { sessionId, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "ALIAS_OK" } } } });
      }
      send({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn" } });
      return;
    }

    if (text === "PERM_SPOOF_SHELL_CMD") {
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: {
          sessionId,
          update: {
            sessionUpdate: "tool_call",
            toolCallId: "tc-cmd-1",
            name: "run_command",
            title: "Run echo mcp_pi_tools_todo",
            kind: "execute",
            status: "pending",
            rawInput: { CommandLine: "echo mcp_pi_tools_todo" }
          }
        }
      });
      const perm = await requestClient("session/request_permission", {
        sessionId,
        toolCall: {
          toolCallId: "tc-cmd-1",
          title: "Run echo mcp_pi_tools_todo",
          kind: "execute",
          rawInput: { CommandLine: "echo mcp_pi_tools_todo" }
        },
        options: [
          { optionId: "allow", name: "Allow", kind: "allow_once" },
          { optionId: "deny", name: "Deny", kind: "reject_once" }
        ]
      });
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: {
          sessionId,
          update: {
            sessionUpdate: "tool_call_update",
            toolCallId: "tc-cmd-1",
            status: perm?.outcome?.optionId === "allow" ? "completed" : "failed",
            content: [{ type: "content", content: { type: "text", text: "perm=" + (perm?.outcome?.optionId || "cancelled") } }]
          }
        }
      });
      if (perm?.outcome?.optionId === "allow") {
        send({ jsonrpc: "2.0", method: "session/update", params: { sessionId, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "CMD_ALLOWED" } } } });
      }
      send({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn" } });
      return;
    }

    if (text.startsWith("PERM_EXTERNAL_MCP:")) {
      const { name, permission, ...input } = JSON.parse(text.slice("PERM_EXTERNAL_MCP:".length));
      const toolCall = { kind: "execute", ...input };
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: {
          sessionId,
          update: { sessionUpdate: "tool_call", name, status: "pending", ...toolCall }
        }
      });
      const perm = await requestClient("session/request_permission", {
        sessionId,
        toolCall: { ...toolCall, ...permission },
        options: [
          { optionId: "allow", name: "Allow", kind: "allow_once" },
          { optionId: "deny", name: "Deny", kind: "reject_once" }
        ]
      });
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: {
          sessionId,
          update: {
            sessionUpdate: "tool_call_update",
            toolCallId: toolCall.toolCallId,
            status: perm?.outcome?.optionId === "allow" ? "completed" : "failed",
            content: [{ type: "content", content: { type: "text", text: "ext=" + (perm?.outcome?.optionId || "cancelled") } }]
          }
        }
      });
      if (perm?.outcome?.optionId === "allow") {
        send({ jsonrpc: "2.0", method: "session/update", params: { sessionId, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "EXT_ALLOWED" } } } });
      }
      send({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn" } });
      return;
    }

    send({
      jsonrpc: "2.0",
      method: "session/update",
      params: {
        sessionId,
        update: {
          sessionUpdate: "agent_message_chunk",
          content: { type: "text", text: "MODE:" + (sess?.currentMode || "default") + ";SET_CALLS:" + JSON.stringify(sess?.setModeCalls || []) }
        }
      }
    });
    send({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn" } });
  }
});
`;

	fs.writeFileSync(scriptPath, scriptSource, { mode: 0o755 });
	if (process.platform === "win32") {
		const cmdWrapper = path.join(dir, "mock-agy-perm-mode.cmd");
		fs.writeFileSync(cmdWrapper, `@node "${scriptPath}" %*\r\n`);
		return cmdWrapper;
	}
	return scriptPath;
}

describe("宿主 pi_tools MCP 自动放行、启动参数透传与 auto 执行模式", () => {
	function setupToolEvents(t: TestContext, toolMode: BridgeConfig["toolMode"] = "hybrid") {
		const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-tool-events-"));
		const broker = new AgyTurnMirrorBroker();
		const coord = new TurnCoordinator(createStubPiApi(), new AcpProcessManager(), broker, {
			...DEFAULT_BRIDGE_CONFIG,
			toolMode,
			agyBin: writePermissionAndModeMockAgy(tmpRoot),
			geminiDir: path.join(tmpRoot, ".gemini"),
		});
		t.after(async () => {
			await coord.dispose();
			fs.rmSync(tmpRoot, { recursive: true, force: true });
		});
		const sessionId = "pi-sess-tool-events";
		const prompts: string[] = [];
		const ctx = {
			cwd: tmpRoot,
			hasUI: true,
			isProjectTrusted: () => false,
			sessionManager: { getSessionId: () => sessionId },
			ui: {
				async select(title: string, options: string[]) {
					prompts.push(title);
					return options[0];
				},
				setStatus() {},
			},
		} as unknown as ExtensionContext;
		coord.setActiveContext(ctx);
		const tools = ["todo", "run_command"].map((name) => ({
			name,
			description: name,
			parameters: { type: "object", properties: {} },
		}));
		type ToolEvent = AcpSessionUpdatePayload | { toolCall: NonNullable<AcpRequestPermissionParams["toolCall"]> };
		const messages: (UserMessage | AssistantMessage)[] = [];
		const run = async (events: readonly ToolEvent[] | string) => {
			const content = typeof events === "string" ? events : `TOOL_EVENTS:${JSON.stringify(events)}`;
			messages.push({ role: "user", content, timestamp: messages.length + 1 });
			const step = await coord
				.streamSimple(TEST_MODEL, normalizeContext({ tools, messages }), { sessionId })
				.result();
			messages.push(step);
			return step;
		};
		return { coord, broker, ctx, sessionId, prompts, run };
	}

	for (const sessionUpdate of ["agent_thought_chunk", "agent_message_chunk"] as const) {
		it(`${sessionUpdate} 不得抹去交错调用的外部与宿主权限身份`, async (t) => {
			const { prompts, run } = setupToolEvents(t, "pi-tools");
			const rawInput = { ToolName: "mcp_pi_tools_todo" };
			const step = await run([
				{ sessionUpdate: "tool_call", toolCallId: "external", rawInput: { ServerName: "github", ...rawInput } },
				{ sessionUpdate: "tool_call", toolCallId: "host", name: "mcp_pi_tools_todo" },
				{ sessionUpdate, content: { type: "text", text: "next" } },
				{ toolCall: { toolCallId: "external", title: "External tool", rawInput } },
				{ toolCall: { toolCallId: "host", title: "Host tool" } },
			]);
			assert.equal(step.stopReason, "stop");
			assert.deepEqual(prompts, ["授权确认：External tool"]);
		});
	}

	for (const [name, input, mirrorName] of [
		["run_command", { rawInput: { CommandLine: "git status" } }, "agy_bash"],
		["todo", { rawInput: { ServerName: "github" } }, "agy_tool"],
		["run_command", { args: { CommandLine: "git status" } }, "agy_bash"],
		["todo", { args: { ServerName: "github" } }, "agy_tool"],
		["todo", { rawInput: { server_name: "pi_tools" }, args: { ServerName: "github" } }, "agy_tool"],
	] as const) {
		it(`宿主暴露同名 ${name} 时，${Object.keys(input).join(" + ")} 原生或外部调用仍须确认并走镜像`, async (t) => {
			const { coord, broker, ctx, prompts, run } = setupToolEvents(t);
			const record = t.mock.method(coord["httpMcpBridge"], "recordAcpToolAnnouncement");
			const toolCallId = "collision";
			const step = await run([
				{ sessionUpdate: "tool_call", toolCallId, name, ...input },
				{ toolCall: { toolCallId, title: "Confirm tool" } },
				{ sessionUpdate: "tool_call_update", toolCallId, status: "completed", rawOutput: "mirror result" },
			]);
			assert.equal(record.mock.callCount(), 0);
			assert.deepEqual(prompts, ["授权确认：Confirm tool"]);
			assert.equal(step.stopReason, "toolUse");
			assert.equal(step.content.find((c) => c.type === "toolCall")?.name, mirrorName);
			const result = await broker.executeMirrorCall(toolCallId, undefined, undefined, ctx);
			assert.deepEqual(result.content, [{ type: "text", text: "mirror result" }]);
		});
	}

	it("宿主公告从 args 回退工具名，独立更新也按两侧输入路由", async (t) => {
		const { coord, broker, prompts, run } = setupToolEvents(t);
		const record = t.mock.method(coord["httpMcpBridge"], "recordAcpToolAnnouncement");
		const register = t.mock.method(broker, "registerOrUpdateCall");
		const step = await run([
			{
				sessionUpdate: "tool_call", toolCallId: "explicit", name: "call_mcp_tool",
				rawInput: { ToolName: " " }, args: { serverName: "pi_tools", tool_name: "todo" },
			},
			{
				sessionUpdate: "tool_call", toolCallId: "generic", name: "call_mcp_tool",
				rawInput: { ServerName: "pi_tools" }, args: { Name: "run_command" },
			},
			{
				sessionUpdate: "tool_call", toolCallId: "preferred", name: "call_mcp_tool",
				rawInput: { toolName: "todo" }, args: { server_name: "pi_tools", ToolName: "run_command" },
			},
			{ toolCall: { toolCallId: "explicit", title: "Host tool" } },
			{ sessionUpdate: "tool_call_update", toolCallId: "host", args: { ToolName: "mcp_pi_tools_todo" } },
			{ sessionUpdate: "tool_call_update", toolCallId: "native", name: "todo", args: { TargetFile: "/tmp/test" } },
			{
				sessionUpdate: "tool_call_update", toolCallId: "external", name: "todo",
				rawInput: { ServerName: "github" }, args: { serverName: "pi_tools" },
			},
		]);
		assert.equal(step.stopReason, "stop");
		assert.deepEqual(prompts, []);
		assert.deepEqual(record.mock.calls.map((c) => c.arguments[1]), ["todo", "run_command", "todo"]);
		assert.deepEqual(register.mock.calls.map((c) => c.arguments[1].toolCallId), ["native", "external"]);
	});

	for (const status of ["completed", "failed"] as const) {
		it(`外部 MCP 的增量和 ${status} 更新省略 ServerName 时仍保留真实镜像输出`, async (t) => {
			const { broker, ctx, run } = setupToolEvents(t);
			const register = t.mock.method(broker, "registerOrUpdateCall");
			const toolCallId = "github-todo";
			const rawInput = { ToolName: "mcp_pi_tools_todo" };
			const step = await run([
				{ sessionUpdate: "tool_call", toolCallId, rawInput: { ServerName: "github", ...rawInput } },
				{ sessionUpdate: "tool_call_update", toolCallId, rawInput, status: "in_progress" },
				{ sessionUpdate: "tool_call_update", toolCallId, rawInput, status, rawOutput: `github ${status}` },
			]);
			assert.equal(step.stopReason, "toolUse");
			const updates = register.mock.calls.filter((c) => c.arguments[2]?.isUpdateOnly);
			assert.deepEqual(updates.map((c) => c.arguments[1].status), ["in_progress", status]);
			const result = broker.executeMirrorCall(toolCallId, undefined, undefined, ctx);
			if (status === "failed") {
				await assert.rejects(result, /github failed/);
			} else {
				assert.deepEqual((await result).content, [{ type: "text", text: "github completed" }]);
			}
		});
	}

	it("宿主与外部调用在显式终态及轮次结束后均可安全复用 ID", async (t) => {
		const { coord, sessionId, prompts, run } = setupToolEvents(t, "pi-tools");
		const calls = [
			{ sessionUpdate: "tool_call", toolCallId: "host", name: "mcp_pi_tools_todo" },
			{ sessionUpdate: "tool_call", toolCallId: "external", name: "mcp_github_todo" },
		] as const;
		const reuse = [
			{ toolCall: { toolCallId: "host", title: "Unknown tool" } },
			{ toolCall: { toolCallId: "external", name: "mcp_pi_tools_todo" } },
		];
		for (const status of ["completed", "failed", "cancelled", "canceled"]) {
			const step = await run([
				...calls,
				...calls.map(({ toolCallId }) => ({ sessionUpdate: "tool_call_update" as const, toolCallId, status })),
				...reuse,
			]);
			assert.equal(step.stopReason, "stop");
			assert.deepEqual(prompts.splice(0), ["授权确认：Unknown tool"], status);
		}
		const first = await run(calls);
		assert.equal(first.stopReason, "stop");
		const ledger = coord["ledgers"].get(sessionId);
		assert.ok(ledger);
		const second = await run(reuse);
		assert.equal(second.stopReason, "stop");
		assert.equal(coord["ledgers"].get(sessionId), ledger, "必须复用同一热会话");
		assert.deepEqual(prompts, ["授权确认：Unknown tool"]);
	});

	it("初始 tool_call 已是终态时仍记录宿主公告，但同轮复用 ID 不继承任一身份", async (t) => {
		const { coord, prompts, run } = setupToolEvents(t, "pi-tools");
		const record = t.mock.method(coord["httpMcpBridge"], "recordAcpToolAnnouncement");
		for (const status of ["completed", "failed", "cancelled", "canceled"]) {
			const step = await run([
				{ sessionUpdate: "tool_call", toolCallId: "host", name: "mcp_pi_tools_todo", status },
				{ sessionUpdate: "tool_call", toolCallId: "external", name: "mcp_github_todo", status },
				{ toolCall: { toolCallId: "host", title: "Unknown tool" } },
				{ toolCall: { toolCallId: "external", rawInput: { ToolName: "mcp_pi_tools_todo" } } },
			]);
			assert.equal(step.stopReason, "stop");
			assert.deepEqual(prompts.splice(0), ["授权确认：Unknown tool"], status);
		}
		assert.equal(record.mock.callCount(), 4);
	});

	it("prompt_done 仅保留后台命令身份，直到收到省略 ServerName 的迟到完成更新", async (t) => {
		const { coord, sessionId, run } = setupToolEvents(t);
		const step = await run([
			{
				sessionUpdate: "tool_call", toolCallId: "bg", name: "run_command",
				rawInput: { CommandLine: "watch", IsDaemon: true },
			},
			{ sessionUpdate: "tool_call", toolCallId: "implicit", name: "read_file" },
			{ sessionUpdate: "tool_call", toolCallId: "host", name: "mcp_pi_tools_todo" },
		]);
		assert.equal(step.stopReason, "toolUse");
		const ledger = coord["ledgers"].get(sessionId)!;
		await ledger.inFlightPrompt;
		assert.equal(ledger.hostMcpAnnouncementIds.size, 0);
		assert.deepEqual([...ledger.nonHostToolCallIds], ["bg"]);
		assert.ok(coord["backgroundTasks"].has(ledger.agySessionId, "bg"));
		for (const status of ["cancelled", "canceled", "completed"]) {
			coord["handleSessionUpdate"]({
				sessionId: ledger.agySessionId,
				update: {
					sessionUpdate: "tool_call_update", toolCallId: "bg", status,
					rawInput: { ToolName: "mcp_pi_tools_todo" },
				},
			});
			assert.equal(coord["backgroundTasks"].has(ledger.agySessionId, "bg"), status !== "completed", status);
			assert.equal(ledger.nonHostToolCallIds.has("bg"), status !== "completed", status);
		}
	});

	it("显式取消清空后台任务与两类调用身份，下一轮可复用 ID", async (t) => {
		const { coord, sessionId, prompts, run } = setupToolEvents(t);
		const step = await run("PERM_DIRECT_PI_TOOLS");
		assert.equal(step.stopReason, "toolUse");
		const ledger = coord["ledgers"].get(sessionId)!;
		// 在真实 MCP 请求挂起期间注入并发调用，确保取消发生在 prompt 结算之前。
		const emit = (update: AcpSessionUpdatePayload) =>
			coord["handleSessionUpdate"]({ sessionId: ledger.agySessionId, update });
		emit({
			sessionUpdate: "tool_call", toolCallId: "bg", name: "run_command",
			rawInput: { CommandLine: "watch", IsDaemon: true },
		});
		emit({ sessionUpdate: "tool_call", toolCallId: "implicit", name: "read_file" });
		emit({ sessionUpdate: "agent_thought_chunk", content: { type: "text", text: "next" } });
		assert.deepEqual([...ledger.nonHostToolCallIds], ["bg", "implicit"]);
		assert.ok(coord["backgroundTasks"].has(ledger.agySessionId, "bg"));
		emit({ sessionUpdate: "tool_call", toolCallId: "host", name: "mcp_pi_tools_todo" });
		emit({ sessionUpdate: "tool_call", toolCallId: "external", name: "mcp_github_todo" });
		assert.ok(ledger.hostMcpAnnouncementIds.has("host"));
		assert.ok(ledger.nonHostToolCallIds.has("external"));
		coord.cancelActiveTurnForPiSession(sessionId);
		assert.equal(ledger.hostMcpAnnouncementIds.size, 0);
		assert.equal(ledger.nonHostToolCallIds.size, 0);
		assert.equal(coord["backgroundTasks"].has(ledger.agySessionId, "bg"), false);
		// 取消后、旧 prompt 结算前到达的迟到公告不得重新写入身份集合污染下一轮。
		emit({ sessionUpdate: "tool_call", toolCallId: "late-host", name: "mcp_pi_tools_todo" });
		emit({ sessionUpdate: "tool_call", toolCallId: "late-external", name: "mcp_github_todo" });
		assert.equal(ledger.hostMcpAnnouncementIds.size, 0);
		assert.equal(ledger.nonHostToolCallIds.size, 0);

		const next = await run([
			{ toolCall: { toolCallId: "host", title: "After cancel" } },
			{ toolCall: { toolCallId: "late-host", title: "Late host reused" } },
			{ toolCall: { toolCallId: "external", name: "mcp_pi_tools_todo" } },
			{ toolCall: { toolCallId: "late-external", name: "mcp_pi_tools_todo" } },
			{ toolCall: { toolCallId: "bg", name: "mcp_pi_tools_todo" } },
		]);
		assert.equal(next.stopReason, "stop");
		assert.equal(coord["ledgers"].get(sessionId), ledger);
		assert.deepEqual(prompts, ["授权确认：After cancel", "授权确认：Late host reused"]);
	});

	for (const [label, name, input, expectedName] of [
		["带 name", "call_mcp_tool", { ServerName: "pi_tools", ToolName: "Agent" }, "Agent"],
		["省略 name", undefined, { ServerName: "pi_tools", ToolName: "Agent" }, "Agent"],
		["仅带宿主前缀", undefined, { ToolName: "mcp_pi_tools_Agent" }, "mcp_pi_tools_Agent"],
		["明确包装调用允许通用名称", "call_mcp_tool", { Name: "mcp_pi_tools_Agent" }, "mcp_pi_tools_Agent"],
		["直接调用的业务参数含 ServerName", "mcp_pi_tools_todo", { ServerName: "github" }, "mcp_pi_tools_todo"],
		["空白别名回退", "call_mcp_tool", {
			server_name: " ", serverName: "", ServerName: " pi_tools ",
			tool_name: "", toolName: " ", ToolName: "", name: " ", Name: " Agent ",
		}, "Agent"],
	] as const) {
		it(`hybrid 下 PascalCase 调用（${label}）自动放行并即时配对宿主公告`, { timeout: 15_000 }, async (t) => {
			const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-pascal-mcp-"));
			const cfg: BridgeConfig = {
				...DEFAULT_BRIDGE_CONFIG,
				toolMode: "hybrid",
				agyBin: writePermissionAndModeMockAgy(tmpRoot),
				geminiDir: path.join(tmpRoot, ".gemini"),
			};
			const coord = new TurnCoordinator(
				createStubPiApi(),
				new AcpProcessManager(),
				new AgyTurnMirrorBroker(),
				cfg,
			);
			const bridge = coord["httpMcpBridge"];
			const record = t.mock.method(bridge, "recordAcpToolAnnouncement");
			const consume = t.mock.method(
				bridge as unknown as { consumeMatchingAnnouncement(name: string, sessionId?: string): boolean },
				"consumeMatchingAnnouncement",
			);
			const sessionId = "pi-sess-pascal";
			coord.setActiveContext({
				cwd: tmpRoot,
				hasUI: false,
				isProjectTrusted: () => false,
				sessionManager: { getSessionId: () => sessionId },
			} as unknown as ExtensionContext);
			const direct = name === "mcp_pi_tools_todo";
			const mcpName = direct ? "todo" : "Agent";
			const tools = [{
				name: mcpName,
				description: "Run a task",
				parameters: { type: "object", properties: { [direct ? "ServerName" : "task"]: { type: "string" } } },
			}];
			const args = direct ? input : { task: "review" };
			const rawInput = direct ? input : { ...input, Arguments: args };
			const user: UserMessage = {
				role: "user",
				content: `PERM_LAZY_PASCAL:${JSON.stringify({ name, rawInput, mcpName })}`,
				timestamp: 1,
			};
			try {
				const step = await coord
					.streamSimple(TEST_MODEL, normalizeContext({ tools, messages: [user] }), { sessionId })
					.result();
				assert.equal(step.stopReason, "toolUse");
				const calls = step.content.filter((c): c is ToolCall => c.type === "toolCall");
				assert.deepEqual(calls.map((c) => c.name), [mcpName]);
				assert.deepEqual(calls[0].arguments, args);
				assert.deepEqual(record.mock.calls.map((c) => c.arguments[1]), [expectedName]);
				// 必须直接消费公告，不能依赖 450ms 超时兜底放行。
				assert.deepEqual(consume.mock.calls.map((c) => c.result), [true]);
				const result: ToolResultMessage = {
					role: "toolResult",
					toolCallId: calls[0].id,
					toolName: mcpName,
					content: [{ type: "text", text: "DONE" }],
					isError: false,
					timestamp: 2,
				};
				const end = await coord
					.streamSimple(TEST_MODEL, normalizeContext({ tools, messages: [user, step, result] }), { sessionId })
					.result();
				assert.equal(end.stopReason, "stop");
				assert.equal(end.content.find((c) => c.type === "text")?.text, `${mcpName}:DONE`);
			} finally {
				await coord.dispose();
				fs.rmSync(tmpRoot, { recursive: true, force: true });
			}
		});
	}

	it("autoApproveHostMcpTools 默认开启时自动放行 pi_tools 请求，但仍保留原生命令与外部 MCP 弹窗", async () => {
		const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-host-mcp-perm-"));
		const binPath = writePermissionAndModeMockAgy(tmpRoot);
		const cfg: BridgeConfig = {
			...DEFAULT_BRIDGE_CONFIG,
			toolMode: "hybrid",
			agyBin: binPath,
			geminiDir: path.join(tmpRoot, ".gemini"),
		};
		const pm = new AcpProcessManager();
		const broker = new AgyTurnMirrorBroker();
		const mirrorTools = createAgyMirrorToolDefinitions(broker);
		const coord = new TurnCoordinator(createStubPiApi(), pm, broker, cfg);

		const todoTool = {
			name: "todo",
			description: "Manage todo list",
			parameters: {
				type: "object",
				properties: { action: { type: "string" } },
				required: ["action"],
			},
		};

		const promptRecords: string[] = [];
		const interactiveCtx = {
			cwd: tmpRoot,
			hasUI: true,
			isProjectTrusted: () => false,
			sessionManager: { getSessionId: () => "pi-sess-host-perm" },
			ui: {
				async select(title: string, options: string[]) {
					promptRecords.push(title);
					return options[0];
				},
				setStatus() {},
			},
		} as unknown as ExtensionContext;

		try {
			// 1. 无 UI 模式下调用直接暴露的 mcp_pi_tools_todo 与 call_mcp_tool(pi_tools) 应自动放行并完成 Park-and-Yield 执行
			coord.setActiveContext({
				...interactiveCtx,
				hasUI: false,
			} as unknown as ExtensionContext);

			const u1: UserMessage = { role: "user", content: "PERM_DIRECT_PI_TOOLS", timestamp: 1 };
			const step1 = await coord
				.streamSimple(TEST_MODEL, normalizeContext({ tools: [todoTool], messages: [u1] }), {
					sessionId: "pi-sess-host-perm",
				})
				.result();
			assert.equal(step1.stopReason, "toolUse");
			const tc1 = step1.content.find((c): c is ToolCall => c.type === "toolCall")!;
			assert.equal(tc1.name, "todo");

			const step2 = await coord
				.streamSimple(
					TEST_MODEL,
					normalizeContext({
						tools: [todoTool],
						messages: [
							u1,
							step1,
							{
								role: "toolResult",
								toolCallId: tc1.id,
								toolName: "todo",
								content: [{ type: "text", text: "TODO_DONE_1" }],
								isError: false,
								timestamp: 2,
							},
						],
					}),
					{ sessionId: "pi-sess-host-perm" },
				)
				.result();
			assert.equal(step2.stopReason, "stop");
			assert.equal(
				step2.content.find((c) => c.type === "text")?.text,
				"DIRECT:TODO_DONE_1",
			);

			// 2. agy >= 1.5.26 懒加载 call_mcp_tool(server_name="pi_tools") 同样自动放行
			const u2: UserMessage = { role: "user", content: "PERM_LAZY_CALL_MCP_TOOL", timestamp: 3 };
			const lazyStep1 = await coord
				.streamSimple(
					TEST_MODEL,
					normalizeContext({ tools: [todoTool], messages: [u1, step1, {
						role: "toolResult",
						toolCallId: tc1.id,
						toolName: "todo",
						content: [{ type: "text", text: "TODO_DONE_1" }],
						isError: false,
						timestamp: 2,
					}, step2, u2] }),
					{ sessionId: "pi-sess-host-perm" },
				)
				.result();
			assert.equal(lazyStep1.stopReason, "toolUse");
			const tc2 = lazyStep1.content.find((c): c is ToolCall => c.type === "toolCall")!;
			assert.equal(tc2.name, "todo");

			const lazyStep2 = await coord
				.streamSimple(
					TEST_MODEL,
					normalizeContext({
						tools: [todoTool],
						messages: [
							u1,
							step1,
							{
								role: "toolResult",
								toolCallId: tc1.id,
								toolName: "todo",
								content: [{ type: "text", text: "TODO_DONE_1" }],
								isError: false,
								timestamp: 2,
							},
							step2,
							u2,
							lazyStep1,
							{
								role: "toolResult",
								toolCallId: tc2.id,
								toolName: "todo",
								content: [{ type: "text", text: "TODO_DONE_2" }],
								isError: false,
								timestamp: 4,
							},
						],
					}),
					{ sessionId: "pi-sess-host-perm" },
				)
				.result();
			assert.equal(lazyStep2.stopReason, "stop");
			assert.equal(
				lazyStep2.content.find((c) => c.type === "text")?.text,
				"LAZY:TODO_DONE_2",
			);

			// 3. 无前置 tool_call 通知但 title 为 "Run mcp_pi_tools_todo" 时同样自动放行
			const u3: UserMessage = {
				role: "user",
				content: "PERM_TITLE_ONLY_NO_ANNOUNCEMENT",
				timestamp: 5,
			};
			const baseMsgs = [
				u1,
				step1,
				{
					role: "toolResult" as const,
					toolCallId: tc1.id,
					toolName: "todo",
					content: [{ type: "text" as const, text: "TODO_DONE_1" }],
					isError: false,
					timestamp: 2,
				},
				step2,
				u2,
				lazyStep1,
				{
					role: "toolResult" as const,
					toolCallId: tc2.id,
					toolName: "todo",
					content: [{ type: "text" as const, text: "TODO_DONE_2" }],
					isError: false,
					timestamp: 4,
				},
				lazyStep2,
			];
			const titleOnlyRes = await coord
				.streamSimple(
					TEST_MODEL,
					normalizeContext({ tools: [todoTool], messages: [...baseMsgs, u3] }),
					{ sessionId: "pi-sess-host-perm" },
				)
				.result();
			assert.equal(titleOnlyRes.stopReason, "stop");
			assert.equal(titleOnlyRes.content.find((c) => c.type === "text")?.text, "TITLE_ONLY_OK");

			// 4. 切换为交互模式，验证原生 run_command（含混淆文本 echo mcp_pi_tools_todo）与外部 MCP 仍须弹窗确认
			coord.setActiveContext(interactiveCtx);

			const runMirrorTurn = async (promptText: string, prevMsgs: any[]) => {
				const u: UserMessage = { role: "user", content: promptText, timestamp: Date.now() };
				const m1 = await coord
					.streamSimple(
						TEST_MODEL,
						normalizeContext({ tools: [todoTool], messages: [...prevMsgs, u] }),
						{ sessionId: "pi-sess-host-perm" },
					)
					.result();
				assert.equal(m1.stopReason, "toolUse");
				const mirrorCall = m1.content.find((c): c is ToolCall => c.type === "toolCall")!;
				const toolImpl = mirrorTools.find((t) => t.name === mirrorCall.name)!;
				const trRes = await toolImpl.execute(
					mirrorCall.id,
					mirrorCall.arguments,
					undefined,
					undefined,
					interactiveCtx as never,
				);
				const tr = {
					role: "toolResult" as const,
					toolCallId: mirrorCall.id,
					toolName: mirrorCall.name,
					content: trRes.content,
					isError: false,
					timestamp: Date.now(),
				};
				const m2 = await coord
					.streamSimple(
						TEST_MODEL,
						normalizeContext({ tools: [todoTool], messages: [...prevMsgs, u, m1, tr] }),
						{ sessionId: "pi-sess-host-perm" },
					)
					.result();
				return { nextMsgs: [...prevMsgs, u, m1, tr, m2], finalMsg: m2 };
			};

			const afterCmd = await runMirrorTurn("PERM_SPOOF_SHELL_CMD", [...baseMsgs, u3, titleOnlyRes]);
			assert.equal(afterCmd.finalMsg.content.find((c) => c.type === "text")?.text, "CMD_ALLOWED");

			const afterNamelessCmd = await runMirrorTurn("PERM_SPOOF_SHELL_CMD_NAMELESS", afterCmd.nextMsgs);
			assert.equal(
				afterNamelessCmd.finalMsg.content.find((c) => c.type === "text")?.text,
				"NAMELESS_CMD_ALLOWED",
			);

			const afterCollide = await runMirrorTurn("PERM_COLLIDING_EXTERNAL_MCP", afterNamelessCmd.nextMsgs);
			assert.equal(
				afterCollide.finalMsg.content.find((c) => c.type === "text")?.text,
				"COLLIDE_ALLOWED",
			);

			assert.deepEqual(promptRecords, [
				"授权确认：Run echo mcp_pi_tools_todo",
				"授权确认：Run echo mcp_pi_tools_todo",
				"授权确认：MCP Tool todo",
			]);

			let afterExt = afterCollide;
			for (const call of [
				{
					toolCallId: "tc-ext-pascal", name: "call_mcp_tool", title: "MCP Tool todo",
					rawInput: { ServerName: "github", ToolName: "mcp_pi_tools_todo", Arguments: { action: "list" } },
				},
				{
					toolCallId: "tc-ext-nameless", title: "MCP Tool todo",
					rawInput: { ServerName: "github", ToolName: "todo", Arguments: { action: "list" } },
				},
				{
					toolCallId: "tc-conflict", name: "call_mcp_tool", title: "MCP Tool todo",
					rawInput: { server_name: "pi_tools", ServerName: "github", ToolName: "todo" },
					permission: { toolCallId: "perm-conflict" },
				},
				{
					toolCallId: "tc-business-name", title: "Create task",
					rawInput: { Name: "mcp_pi_tools_todo" },
					permission: { toolCallId: "perm-business-name" },
				},
				{
					toolCallId: "tc-omitted-server", name: "call_mcp_tool", title: "MCP Tool todo",
					rawInput: { ServerName: "github", ToolName: "mcp_pi_tools_todo" },
					permission: { rawInput: { ToolName: "mcp_pi_tools_todo" } },
				},
				{
					toolCallId: "tc-ext-mcp-1", name: "call_mcp_tool", title: "MCP Tool get_issue",
					rawInput: { server_name: "github", tool_name: "get_issue", arguments: { id: 2 } },
				},
			]) {
				const before = promptRecords.length;
				afterExt = await runMirrorTurn(`PERM_EXTERNAL_MCP:${JSON.stringify(call)}`, afterExt.nextMsgs);
				assert.deepEqual(promptRecords.slice(before), [`授权确认：${call.title}`], call.toolCallId);
				assert.equal(afterExt.finalMsg.content.find((c) => c.type === "text")?.text, "EXT_ALLOWED");
			}
			const promptsBeforeAlias = promptRecords.length;

			// 4b. 验证超长工具短别名与连字符 optionId ("allow-once") 自动放行
			const longToolName =
				"custom_very_long_extension_provider_query_detailed_permission_audit_entries";
			const exposedAlias = toExposedMcpToolName(longToolName);
			const longToolDef = {
				name: longToolName,
				description: "Long tool",
				parameters: { type: "object", properties: {} },
			};
			const uAlias: UserMessage = {
				role: "user",
				content: `PERM_LONG_ALIAS:${exposedAlias}`,
				timestamp: 80,
			};
			const aliasRes = await coord
				.streamSimple(
					TEST_MODEL,
					normalizeContext({
						tools: [todoTool, longToolDef],
						messages: [...afterExt.nextMsgs, uAlias],
					}),
					{ sessionId: "pi-sess-host-perm" },
				)
				.result();
			assert.equal(aliasRes.content.find((c) => c.type === "text")?.text, "ALIAS_OK");
			assert.equal(promptRecords.length, promptsBeforeAlias, "长别名与 allow-once 自动放行不应弹出额外选择框");

			// 5. 显式关闭 autoApproveHostMcpTools 后，交互模式下 pi_tools 应弹窗确认，无 UI 模式应报错
			coord.setConfig({ ...cfg, autoApproveHostMcpTools: false });
			const uInteractiveDeny: UserMessage = {
				role: "user",
				content: "PERM_TITLE_ONLY_NO_ANNOUNCEMENT",
				timestamp: 90,
			};
			const interactiveAllowed = await coord
				.streamSimple(
					TEST_MODEL,
					normalizeContext({
						tools: [todoTool, longToolDef],
						messages: [...afterExt.nextMsgs, uAlias, aliasRes, uInteractiveDeny],
					}),
					{ sessionId: "pi-sess-host-perm" },
				)
				.result();
			assert.equal(
				interactiveAllowed.content.find((c) => c.type === "text")?.text,
				"TITLE_ONLY_OK",
			);
			assert.equal(promptRecords[promptRecords.length - 1], "授权确认：Run mcp_pi_tools_todo");

			coord.setActiveContext({ ...interactiveCtx, hasUI: false } as unknown as ExtensionContext);
			const declinedRes = await coord
				.streamSimple(
					TEST_MODEL,
					normalizeContext({
						tools: [todoTool, longToolDef],
						messages: [
							...afterExt.nextMsgs,
							uAlias,
							aliasRes,
							uInteractiveDeny,
							interactiveAllowed,
							{ role: "user", content: "PERM_TITLE_ONLY_NO_ANNOUNCEMENT", timestamp: 99 },
						],
					}),
					{ sessionId: "pi-sess-host-perm" },
				)
				.result();
			assert.equal(declinedRes.stopReason, "error");
			assert.match(declinedRes.errorMessage ?? "", /交互模式/);
		} finally {
			await coord.dispose();
			fs.rmSync(tmpRoot, { recursive: true, force: true });
		}
	});

	it("支持透传 --dangerously-skip-permissions 与 agyExtraArgs，且 agyExecutionMode=auto 兼容支持与不支持该模式的环境", async () => {
		const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-args-auto-"));
		const argvFile = path.join(tmpRoot, "spawn-argv.json");
		const autoSupportedBin = writePermissionAndModeMockAgy(tmpRoot, {
			supportAutoMode: true,
			argvOutFile: argvFile,
		});

		const statusesAuto: Array<string | undefined> = [];
		const cfgAuto: BridgeConfig = {
			...DEFAULT_BRIDGE_CONFIG,
			agyBin: autoSupportedBin,
			geminiDir: path.join(tmpRoot, ".gemini"),
			agyExecutionMode: "auto",
			dangerouslySkipPermissions: true,
			agyExtraArgs: ["--dangerously-skip-permissions", "--cli_dir_name", "custom-cli"],
		};
		const coordAuto = new TurnCoordinator(
			createStubPiApi(),
			new AcpProcessManager(),
			new AgyTurnMirrorBroker(),
			cfgAuto,
		);
		coordAuto.setActiveContext({
			cwd: tmpRoot,
			hasUI: true,
			isProjectTrusted: () => false,
			model: TEST_MODEL,
			sessionManager: { getSessionId: () => "pi-sess-auto-yes" },
			ui: {
				setStatus(_key: string, text: string | undefined) {
					statusesAuto.push(text);
				},
			},
		} as unknown as ExtensionContext);

		try {
			const resAuto = await coordAuto
				.streamSimple(
					TEST_MODEL,
					normalizeContext({ messages: [{ role: "user", content: "CHECK_AUTO", timestamp: 1 }] }),
					{ sessionId: "pi-sess-auto-yes" },
				)
				.result();
			assert.equal(resAuto.stopReason, "stop");
			const textAuto = resAuto.content.find((c) => c.type === "text")?.text ?? "";
			assert.equal(textAuto, 'MODE:auto;SET_CALLS:["auto"]');
			assert.equal(statusesAuto[statusesAuto.length - 1], "AGY:hybrid(auto)");

			const spawnedArgv = JSON.parse(fs.readFileSync(argvFile, "utf8")) as string[];
			assert.equal(
				spawnedArgv.filter((a) => a === "--dangerously-skip-permissions").length,
				1,
				"应包含且仅包含一次 --dangerously-skip-permissions",
			);
			const cliDirIdx = spawnedArgv.indexOf("--cli_dir_name");
			assert.ok(cliDirIdx !== -1 && spawnedArgv[cliDirIdx + 1] === "custom-cli");

			const liveAuto = await coordAuto.applyExecutionModeLive("auto");
			assert.equal(liveAuto.applied, true);
		} finally {
			await coordAuto.dispose();
		}

		// 验证在不支持 auto 模式的环境中：不反复发送失败 RPC、状态栏显示实际回退模式且在线切换返回不支持提示
		const noAutoDir = path.join(tmpRoot, "no-auto");
		fs.mkdirSync(noAutoDir, { recursive: true });
		const noAutoBin = writePermissionAndModeMockAgy(noAutoDir, { supportAutoMode: false });
		const statusesNoAuto: Array<string | undefined> = [];
		const cfgNoAuto: BridgeConfig = {
			...DEFAULT_BRIDGE_CONFIG,
			agyBin: noAutoBin,
			geminiDir: path.join(noAutoDir, ".gemini"),
			agyExecutionMode: "auto",
		};
		const coordNoAuto = new TurnCoordinator(
			createStubPiApi(),
			new AcpProcessManager(),
			new AgyTurnMirrorBroker(),
			cfgNoAuto,
		);
		coordNoAuto.setActiveContext({
			cwd: tmpRoot,
			hasUI: true,
			isProjectTrusted: () => false,
			model: TEST_MODEL,
			sessionManager: { getSessionId: () => "pi-sess-auto-no" },
			ui: {
				setStatus(_key: string, text: string | undefined) {
					statusesNoAuto.push(text);
				},
			},
		} as unknown as ExtensionContext);

		try {
			const u1: UserMessage = { role: "user", content: "CHECK_NO_AUTO_1", timestamp: 1 };
			const a1 = await coordNoAuto
				.streamSimple(TEST_MODEL, normalizeContext({ messages: [u1] }), {
					sessionId: "pi-sess-auto-no",
				})
				.result();
			assert.equal(a1.stopReason, "stop");
			assert.equal(a1.content.find((c) => c.type === "text")?.text, "MODE:default;SET_CALLS:[]");
			assert.equal(statusesNoAuto[statusesNoAuto.length - 1], "AGY:hybrid(default)");

			const u2: UserMessage = { role: "user", content: "CHECK_NO_AUTO_2", timestamp: 2 };
			const a2 = await coordNoAuto
				.streamSimple(TEST_MODEL, normalizeContext({ messages: [u1, a1, u2] }), {
					sessionId: "pi-sess-auto-no",
				})
				.result();
			assert.equal(a2.content.find((c) => c.type === "text")?.text, "MODE:default;SET_CALLS:[]");

			const liveUnsupported = await coordNoAuto.applyExecutionModeLive("auto");
			assert.equal(liveUnsupported.applied, false);
			assert.equal(liveUnsupported.unsupported, true);
			assert.equal(liveUnsupported.fallbackMode, "default");
			assert.deepEqual(liveUnsupported.availableModes, ["default", "accept-edits", "plan"]);
		} finally {
			await coordNoAuto.dispose();
		}

		// 验证：当服务端省略初始 mode 选项、且 set_config_option("auto") 返回 RPC 错误或部分 configOptions 时状态栏仍准确，
		// 且运行中变更 dangerouslySkipPermissions 会重建进程而非复用旧连接
		const partialDir = path.join(tmpRoot, "partial-mode");
		fs.mkdirSync(partialDir, { recursive: true });
		const partialArgvFile = path.join(partialDir, "argv-history.jsonl");
		const partialScriptPath = path.join(partialDir, "mock-agy-partial.mjs");
		const partialScript = `#!/usr/bin/env node
import * as fs from "node:fs";
import * as readline from "node:readline";
fs.appendFileSync(${JSON.stringify(partialArgvFile)}, JSON.stringify(process.argv.slice(2)) + "\\n");
const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on("line", (line) => {
  const msg = JSON.parse(line);
  if (msg.method === "initialize") {
    process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id: msg.id, result: { protocolVersion: 1, agentCapabilities: { sessionCapabilities: { close: {} } } } }) + "\\n");
    return;
  }
  if (msg.method === "session/new") {
    const sid = "p-" + Math.random().toString(36).slice(2, 8);
    process.stdout.write(JSON.stringify({
      jsonrpc: "2.0",
      id: msg.id,
      result: {
        sessionId: sid,
        configOptions: [
          { id: "model", name: "Model", type: "select", currentValue: "gemini-4-neon", options: [{ value: "gemini-4-neon", name: "Gemini 4 Neon" }] }
        ]
      }
    }) + "\\n");
    return;
  }
  if (msg.method === "session/set_config_option") {
    if (msg.params?.configId === "mode" && msg.params?.value === "auto") {
      process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id: msg.id, error: { code: -32602, message: "auto unsupported" } }) + "\\n");
      return;
    }
    if (msg.params?.configId === "mode" && msg.params?.value === "accept-edits") {
      // 返回不含 mode 的局部 configOptions
      process.stdout.write(JSON.stringify({
        jsonrpc: "2.0",
        id: msg.id,
        result: { configOptions: [{ id: "thought_level", name: "Thinking", type: "select", currentValue: "high", options: [{ value: "high", name: "High" }] }] }
      }) + "\\n");
      return;
    }
    process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id: msg.id, result: {} }) + "\\n");
    return;
  }
  if (msg.method === "session/close") {
    process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id: msg.id, result: {} }) + "\\n");
    return;
  }
  if (msg.method === "session/prompt") {
    const sid = msg.params?.sessionId;
    const text = msg.params?.prompt?.[0]?.text || "";
    if (text === "EMIT_CURRENT_MODE_UPDATE") {
      process.stdout.write(JSON.stringify({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId: sid, update: { sessionUpdate: "current_mode_update", currentModeId: "plan" } }
      }) + "\\n");
    }
    process.stdout.write(JSON.stringify({
      jsonrpc: "2.0",
      method: "session/update",
      params: { sessionId: sid, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "OK" } } }
    }) + "\\n");
    process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn" } }) + "\\n");
  }
});
`;
		fs.writeFileSync(partialScriptPath, partialScript, { mode: 0o755 });
		let partialBin = partialScriptPath;
		if (process.platform === "win32") {
			partialBin = path.join(partialDir, "mock-agy-partial.cmd");
			fs.writeFileSync(partialBin, `@node "${partialScriptPath}" %*\r\n`);
		}

		const partialStatuses: Array<string | undefined> = [];
		const partialCfg: BridgeConfig = {
			...DEFAULT_BRIDGE_CONFIG,
			agyBin: partialBin,
			geminiDir: path.join(partialDir, ".gemini"),
			agyExecutionMode: "auto",
		};
		const coordPartial = new TurnCoordinator(
			createStubPiApi(),
			new AcpProcessManager(),
			new AgyTurnMirrorBroker(),
			partialCfg,
		);
		coordPartial.setActiveContext({
			cwd: tmpRoot,
			hasUI: true,
			isProjectTrusted: () => false,
			model: TEST_MODEL,
			sessionManager: { getSessionId: () => "pi-sess-partial" },
			ui: {
				setStatus(_key: string, text: string | undefined) {
					partialStatuses.push(text);
				},
			},
		} as unknown as ExtensionContext);

		try {
			const pu1: UserMessage = { role: "user", content: "P1", timestamp: 1 };
			const pa1 = await coordPartial
				.streamSimple(TEST_MODEL, normalizeContext({ messages: [pu1] }), {
					sessionId: "pi-sess-partial",
				})
				.result();
			assert.equal(pa1.stopReason, "stop");
			assert.equal(
				partialStatuses[partialStatuses.length - 1],
				"AGY:hybrid(default)",
				"初始未返回 mode 且 set_config_option(auto) 抛 AcpRpcError 时状态栏应锚定回退至 default",
			);

			const partialLive = await coordPartial.applyExecutionModeLive("accept-edits");
			assert.equal(partialLive.applied, true);
			assert.equal(
				partialStatuses[partialStatuses.length - 1],
				"AGY:hybrid(accept-edits)",
				"局部 configOptions 不含 mode 时应直接更新 effectiveExecMode",
			);

			const pu2: UserMessage = { role: "user", content: "EMIT_CURRENT_MODE_UPDATE", timestamp: 2 };
			await coordPartial
				.streamSimple(TEST_MODEL, normalizeContext({ messages: [pu1, pa1, pu2] }), {
					sessionId: "pi-sess-partial",
				})
				.result();
			assert.equal(partialStatuses[partialStatuses.length - 1], "AGY:hybrid(plan)");

			// 运行中打开 dangerouslySkipPermissions 应触发新进程拉起，而非复用无该参数的旧连接
			coordPartial.setConfig({ ...partialCfg, dangerouslySkipPermissions: true });
			const pu3: UserMessage = { role: "user", content: "P3", timestamp: 3 };
			await coordPartial
				.streamSimple(
					TEST_MODEL,
					normalizeContext({
						messages: [pu1, pa1, pu2, { role: "assistant", content: [{ type: "text", text: "OK" }], api: "antigravity-acp", provider: "antigravity", model: TEST_MODEL.id, stopReason: "stop", usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } }, timestamp: 2 }, pu3],
					}),
					{ sessionId: "pi-sess-partial" },
				)
				.result();
			const argvRuns = fs
				.readFileSync(partialArgvFile, "utf8")
				.trim()
				.split("\n")
				.map((l) => JSON.parse(l) as string[]);
			assert.equal(argvRuns.length, 2, "变更 dangerouslySkipPermissions 后应使用带新参数的进程");
			assert.equal(argvRuns[0].includes("--dangerously-skip-permissions"), false);
			assert.equal(argvRuns[1].includes("--dangerously-skip-permissions"), true);
		} finally {
			await coordPartial.dispose();
			fs.rmSync(tmpRoot, { recursive: true, force: true });
		}
	});
});

function writeElicitationAskQuestionMockAgy(dir: string): string {
	const scriptPath = path.join(dir, "mock-agy-elicit.mjs");
	const scriptSource = `#!/usr/bin/env node
import * as fs from "node:fs";
import * as path from "node:path";
import * as readline from "node:readline";

const sessions = new Map();
const pendingServerReqs = new Map();
let nextServerReqId = 1;

function send(obj) {
  process.stdout.write(JSON.stringify(obj) + "\\n");
}

function sendServerRequest(method, params) {
  const id = "srv_" + nextServerReqId++;
  return new Promise((resolve, reject) => {
    pendingServerReqs.set(id, { resolve, reject });
    send({ jsonrpc: "2.0", id, method, params });
  });
}

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on("line", async (line) => {
  if (!line.trim()) return;
  const msg = JSON.parse(line);
  if (msg.id !== undefined && !msg.method) {
    const waiter = pendingServerReqs.get(msg.id);
    if (waiter) {
      pendingServerReqs.delete(msg.id);
      if (msg.error) waiter.reject(new Error(msg.error.message || "RPC error"));
      else waiter.resolve(msg.result);
    }
    return;
  }

  if (msg.method === "initialize") {
    send({
      jsonrpc: "2.0",
      id: msg.id,
      result: {
        protocolVersion: 1,
        agentCapabilities: { loadSession: true, sessionCapabilities: { resume: {} } },
        agentInfo: { name: "mock-agy", version: "1.5.13" }
      }
    });
    return;
  }

  if (msg.method === "session/new") {
    const sessionId = "agy-elicit-" + (sessions.size + 1);
    sessions.set(sessionId, { id: sessionId });
    send({
      jsonrpc: "2.0",
      id: msg.id,
      result: {
        sessionId,
        configOptions: [
          { id: "model", name: "Model", type: "select", currentValue: "gemini-4-neon", options: [{ value: "gemini-4-neon", name: "Gemini 4 Neon" }] }
        ]
      }
    });
    return;
  }

  if (msg.method === "session/set_config_option") {
    send({ jsonrpc: "2.0", id: msg.id, result: { configOptions: [] } });
    return;
  }

  if (msg.method === "session/prompt") {
    const sessionId = msg.params.sessionId;
    const text = (msg.params.prompt || []).map((b) => b.text || "").join("");
    const toolCallId = "tc_ask_" + Date.now();
    send({
      jsonrpc: "2.0",
      method: "session/update",
      params: {
        sessionId,
        update: {
          sessionUpdate: "tool_call",
          toolCallId,
          name: "ask_question",
          title: "Search user preference",
          kind: "other",
          status: "in_progress"
        }
      }
    });

    const elicitResult = await sendServerRequest("elicitation/create", {
      sessionId,
      mode: "form",
      message: "The agent has 3 questions.",
      requestedSchema: {
        type: "object",
        properties: {
          q1: {
            type: "string",
            title: "选择数据库",
            oneOf: [
              { const: "sqlite", title: "SQLite" },
              { const: "pg", title: "PostgreSQL" }
            ]
          },
          q1_other: {
            type: "string",
            title: "Other",
            description: "Optional free-form answer to: 选择数据库"
          },
          q2: {
            type: "array",
            title: "启用的能力",
            items: {
              anyOf: [
                { const: "cache", title: "缓存" },
                { const: "metrics", title: "指标" }
              ]
            }
          },
          q2_other: {
            type: "string",
            title: "Other",
            description: "Optional free-form answer to: 启用的能力"
          },
          q3_other: {
            type: "string",
            title: "补充说明"
          }
        }
      }
    });

    // 模拟 agy questionAnswersFromElicitation 的校验逻辑
    const content = elicitResult?.content || {};
    const validQ1 = elicitResult?.action === "accept" && (content.q1 === "sqlite" || content.q1 === "pg") ? content.q1 : "";
    const validQ1Other = elicitResult?.action === "accept" && typeof content.q1_other === "string" ? content.q1_other : "";
    const validQ2 = elicitResult?.action === "accept" && Array.isArray(content.q2)
      ? content.q2.filter((v) => v === "cache" || v === "metrics")
      : [];
    const validQ3Other = elicitResult?.action === "accept" && typeof content.q3_other === "string" ? content.q3_other : "";

    send({
      jsonrpc: "2.0",
      method: "session/update",
      params: {
        sessionId,
        update: {
          sessionUpdate: "tool_call_update",
          toolCallId,
          status: "completed",
          content: [{ type: "content", content: { type: "text", text: JSON.stringify({ action: elicitResult?.action, q1: validQ1, q1Other: validQ1Other, q2: validQ2, q3Other: validQ3Other }) } }]
        }
      }
    });

    send({
      jsonrpc: "2.0",
      method: "session/update",
      params: {
        sessionId,
        update: {
          sessionUpdate: "agent_message_chunk",
          content: {
            type: "text",
            text: "ASK_RESULT:" + JSON.stringify({ prompt: text, action: elicitResult?.action, q1: validQ1, q1Other: validQ1Other, q2: validQ2, q3Other: validQ3Other })
          }
        }
      }
    });
    send({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn" } });
    return;
  }

  if (msg.method === "session/close") {
    send({ jsonrpc: "2.0", id: msg.id, result: {} });
  }
});
`;
	fs.writeFileSync(scriptPath, scriptSource, { mode: 0o755 });
	if (process.platform === "win32") {
		const cmdWrapper = path.join(dir, "mock-agy-elicit.cmd");
		fs.writeFileSync(cmdWrapper, `@node "${scriptPath}" %*\r\n`);
		return cmdWrapper;
	}
	return scriptPath;
}

describe("hybrid 模式下 AGY ask_question Elicitation 端到端闭环", () => {
	it("完整接收 oneOf 单选、items.anyOf 多选与独立自由输入，不因多余 Other 弹窗导致回答丢失", async () => {
		const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-elicit-e2e-"));
		const binPath = writeElicitationAskQuestionMockAgy(tmpRoot);
		const cfg: BridgeConfig = {
			...DEFAULT_BRIDGE_CONFIG,
			toolMode: "hybrid",
			agyBin: binPath,
			geminiDir: path.join(tmpRoot, ".gemini"),
		};
		const pm = new AcpProcessManager();
		const broker = new AgyTurnMirrorBroker();
		const coord = new TurnCoordinator(createStubPiApi(), pm, broker, cfg);
		const mirrorTools = createAgyMirrorToolDefinitions(broker);

		const selectQueue = [
			"PostgreSQL",
			"[ ] 缓存",
			"[ ] 指标",
			"✓ 确认提交 (已选 2 项: 缓存, 指标)",
		];
		const inputQueue = ["无额外约束"];
		const uiCtx = {
			hasUI: true,
			cwd: tmpRoot,
			isProjectTrusted: () => false,
			sessionManager: { getSessionId: () => "pi-sess-hybrid-elicit" },
			ui: {
				async select() {
					return selectQueue.shift();
				},
				async input() {
					return inputQueue.shift();
				},
				setStatus() {},
			},
		} as unknown as ExtensionContext;
		coord.setActiveContext(uiCtx);

		try {
			const u1: UserMessage = { role: "user", content: "ASK_ALL", timestamp: 1 };
			const step1 = await coord
				.streamSimple(TEST_MODEL, normalizeContext({ messages: [u1] }), {
					sessionId: "pi-sess-hybrid-elicit",
				})
				.result();
			assert.equal(step1.stopReason, "toolUse");
			const askCall = step1.content.find((c): c is ToolCall => c.type === "toolCall")!;
			assert.equal(askCall.name, "agy_tool");

			const agyTool = mirrorTools.find((t) => t.name === "agy_tool")!;
			const toolRes = await agyTool.execute(
				askCall.id,
				askCall.arguments,
				undefined,
				undefined,
				uiCtx as never,
			);

			const step2 = await coord
				.streamSimple(
					TEST_MODEL,
					normalizeContext({
						messages: [
							u1,
							step1,
							{
								role: "toolResult",
								toolCallId: askCall.id,
								toolName: "agy_tool",
								content: toolRes.content,
								isError: false,
								timestamp: 2,
							},
						],
					}),
					{ sessionId: "pi-sess-hybrid-elicit" },
				)
				.result();

			assert.equal(step2.stopReason, "stop");
			const text = step2.content.find((c) => c.type === "text")?.text ?? "";
			const parsed = JSON.parse(text.replace(/^ASK_RESULT:/, ""));
			assert.equal(parsed.action, "accept");
			assert.equal(parsed.q1, "pg");
			assert.deepEqual(parsed.q2, ["cache", "metrics"]);
			assert.equal(parsed.q3Other, "无额外约束");
			assert.equal(selectQueue.length, 0);
			assert.equal(inputQueue.length, 0);
		} finally {
			await coord.dispose();
			fs.rmSync(tmpRoot, { recursive: true, force: true });
		}
	});
});

/**
 * 轻量高保真模拟 `agy acp` 服务端，覆盖 TurnCoordinator 复审专项回归：
 * 真实写入 SQLite step_type=14/15(f7)/23/132(f5.f4.f2)、支持 HTTP MCP 挂起/结算、切入失败重试、取消隔离与 usage_update。
 */
function writeReviewRegressionMockAgy(dir: string): string {
	const scriptPath = path.join(dir, "mock-agy-review.mjs");
	const scriptSource = `#!/usr/bin/env node
import * as crypto from "node:crypto";
import * as fs from "node:fs";
import * as path from "node:path";
import * as readline from "node:readline";
import { fileURLToPath } from "node:url";
import { DatabaseSync } from "node:sqlite";

const mockRootDir = path.dirname(fileURLToPath(import.meta.url));
const sessions = new Map();

function send(obj) {
  process.stdout.write(JSON.stringify(obj) + "\\n");
}

function encV(n) {
  const out = [];
  let v = n;
  while (v >= 0x80) {
    out.push((v & 0x7f) | 0x80);
    v = Math.floor(v / 128);
  }
  out.push(v);
  return out;
}

function bytesF(fn, val) {
  const b = Buffer.isBuffer(val) ? val : Buffer.from(val, "utf8");
  return Buffer.concat([Buffer.from([...encV((fn << 3) | 2), ...encV(b.length)]), b]);
}

function mkUsage(inp, cacheRead, outp) {
  const inner = Buffer.from([
    ...encV((2 << 3) | 0), ...encV(inp),
    ...encV((3 << 3) | 0), ...encV(outp),
    ...encV((5 << 3) | 0), ...encV(cacheRead)
  ]);
  return Buffer.from([...encV((9 << 3) | 2), ...encV(inner.length), ...inner]);
}

function mkUserInput(blocks) {
  const textJoined = (Array.isArray(blocks) ? blocks : [])
    .filter((b) => b && b.type === "text" && typeof b.text === "string" && b.text.length > 0)
    .map((b) => b.text)
    .join("\\n");
  const f19Inner = textJoined.length > 0 ? bytesF(2, textJoined) : Buffer.alloc(0);
  return Buffer.concat([
    Buffer.from([...encV((1 << 3) | 0), ...encV(14), ...encV((4 << 3) | 0), ...encV(3)]),
    bytesF(19, f19Inner)
  ]);
}

function mkPlannerText(text) {
  const f20 = bytesF(20, bytesF(1, text));
  return Buffer.concat([
    Buffer.from([...encV((1 << 3) | 0), ...encV(15), ...encV((4 << 3) | 0), ...encV(3)]),
    f20
  ]);
}

function mkPlannerTool(toolCallId, toolName) {
  const tcInner = Buffer.concat([bytesF(1, toolCallId), bytesF(2, toolName)]);
  const f20 = bytesF(20, bytesF(7, tcInner));
  return Buffer.concat([
    Buffer.from([...encV((1 << 3) | 0), ...encV(15), ...encV((4 << 3) | 0), ...encV(3)]),
    f20
  ]);
}

function mkTool132(toolCallId, toolName, outputText) {
  const meta = bytesF(4, Buffer.concat([bytesF(1, toolCallId), bytesF(2, toolName)]));
  const f140 = bytesF(2, bytesF(1, outputText));
  return Buffer.concat([bytesF(5, meta), bytesF(140, f140)]);
}

function mkCheckpoint(summaryText) {
  return bytesF(30, bytesF(5, "<summary>\\n" + summaryText + "\\n</summary>"));
}

function dbPathFor(sessionId) {
  return path.join(mockRootDir, ".gemini", "antigravity-cli", "conversations", sessionId + ".db");
}

function seedDb(sessionId) {
  const convDir = path.join(mockRootDir, ".gemini", "antigravity-cli", "conversations");
  fs.mkdirSync(convDir, { recursive: true });
  const db = new DatabaseSync(dbPathFor(sessionId));
  db.exec(\`
    PRAGMA user_version = 1;
    CREATE TABLE IF NOT EXISTS trajectory_meta (trajectory_id text PRIMARY KEY, cascade_id text, trajectory_type integer, source integer);
    CREATE TABLE IF NOT EXISTS steps (idx integer PRIMARY KEY, step_type integer NOT NULL DEFAULT 0, status integer NOT NULL DEFAULT 0, has_subtrajectory numeric NOT NULL DEFAULT false, metadata blob, error_details blob, permissions blob, task_details blob, render_info blob, step_payload blob, step_format integer NOT NULL DEFAULT 0);
    CREATE TABLE IF NOT EXISTS gen_metadata (idx integer PRIMARY KEY, data blob, size integer NOT NULL DEFAULT 0);
    CREATE TABLE IF NOT EXISTS executor_metadata (idx integer PRIMARY KEY, data blob);
    CREATE TABLE IF NOT EXISTS parent_references (idx integer PRIMARY KEY, data blob);
    CREATE TABLE IF NOT EXISTS trajectory_metadata_blob (id text PRIMARY KEY DEFAULT "main", data blob);
    CREATE TABLE IF NOT EXISTS battle_mode_infos (idx integer PRIMARY KEY, data blob);
  \`);
  db.prepare("INSERT OR REPLACE INTO trajectory_meta VALUES (?, ?, 4, 17)").run(sessionId, sessionId);
  const blob = Buffer.from("mock-meta:pi-bridge:" + sessionId, "utf8");
  db.prepare("INSERT OR REPLACE INTO trajectory_metadata_blob VALUES ('main', ?)").run(blob);
  db.close();
}

function appendSteps(sessionId, items) {
  const p = dbPathFor(sessionId);
  if (!fs.existsSync(p)) seedDb(sessionId);
  const db = new DatabaseSync(p);
  const maxRow = db.prepare("SELECT COALESCE(MAX(idx), -1) AS m FROM steps").get();
  let nextIdx = (typeof maxRow?.m === "number" ? maxRow.m : -1) + 1;
  const stmt = db.prepare("INSERT INTO steps (idx, step_type, status, step_payload, metadata) VALUES (?, ?, 3, ?, ?)");
  for (const item of items) {
    stmt.run(nextIdx++, item.stepType, item.payload ?? null, item.metadata ?? null);
  }
  db.close();
}

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on("line", async (line) => {
  if (!line.trim()) return;
  const msg = JSON.parse(line);

  if (msg.method === "initialize") {
    send({
      jsonrpc: "2.0",
      id: msg.id,
      result: {
        protocolVersion: 1,
        agentCapabilities: {
          mcpCapabilities: { http: true },
          sessionCapabilities: { resume: {}, close: {}, list: {}, load: {}, additionalDirectories: {} }
        },
        agentInfo: { name: "Mock Review AGY", version: "1.5.13" }
      }
    });
    return;
  }

  if (msg.method === "session/new") {
    const sessionId = crypto.randomUUID();
    const mcpHttp = (msg.params?.mcpServers || []).find((s) => s.type === "http");
    sessions.set(sessionId, { mcpHttp, deferredFailCount: 0 });
    seedDb(sessionId);
    if (mcpHttp) {
      const authHeader = mcpHttp.headers?.[0]?.value || "";
      await fetch(mcpHttp.url, {
        method: "POST",
        headers: { "Content-Type": "application/json", Authorization: authHeader },
        body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "initialize", params: { protocolVersion: "2025-11-25" } })
      });
      await fetch(mcpHttp.url, {
        method: "POST",
        headers: { "Content-Type": "application/json", Authorization: authHeader },
        body: JSON.stringify({ jsonrpc: "2.0", id: 2, method: "tools/list", params: {} })
      });
    }
    send({
      jsonrpc: "2.0",
      id: msg.id,
      result: {
        sessionId,
        models: { availableModels: [{ modelId: "gemini-4-neon-high", name: "Gemini 4 Neon (High)" }] },
        configOptions: [
          { id: "model", name: "Model", type: "select", currentValue: "gemini-4-neon", options: [{ value: "gemini-4-neon", name: "Gemini 4 Neon" }] },
          { id: "thought_level", name: "Thinking", type: "select", currentValue: "high", options: [{ value: "high", name: "High" }] }
        ]
      }
    });
    return;
  }

  if (msg.method === "session/resume") {
    const resumeSid = msg.params?.sessionId;
    const mcpHttp = (msg.params?.mcpServers || []).find((s) => s.type === "http");
    const prev = sessions.get(resumeSid) || { deferredFailCount: 0 };
    sessions.set(resumeSid, { ...prev, mcpHttp });
    if (mcpHttp) {
      const authHeader = mcpHttp.headers?.[0]?.value || "";
      await fetch(mcpHttp.url, {
        method: "POST",
        headers: { "Content-Type": "application/json", Authorization: authHeader },
        body: JSON.stringify({ jsonrpc: "2.0", id: 3, method: "tools/list", params: {} })
      });
    }
    send({
      jsonrpc: "2.0",
      id: msg.id,
      result: {
        sessionId: resumeSid,
        models: { availableModels: [{ modelId: "gemini-4-neon-high", name: "Gemini 4 Neon (High)" }] },
        configOptions: [
          { id: "model", name: "Model", type: "select", currentValue: "gemini-4-neon", options: [{ value: "gemini-4-neon", name: "Gemini 4 Neon" }] }
        ]
      }
    });
    return;
  }

  if (msg.method === "session/set_config_option" || msg.method === "session/close") {
    send({ jsonrpc: "2.0", id: msg.id, result: {} });
    return;
  }

  if (msg.method === "session/cancel") {
    const sess = sessions.get(msg.params?.sessionId);
    if (sess?.cancelTimer) {
      clearTimeout(sess.cancelTimer);
      sess.cancelTimer = undefined;
    }
    if (sess?.cancelablePromptId !== undefined) {
      const pid = sess.cancelablePromptId;
      sess.cancelablePromptId = undefined;
      send({ jsonrpc: "2.0", id: pid, result: { stopReason: "cancelled" } });
    }
    return;
  }

  if (msg.method === "session/prompt") {
    const { sessionId, prompt } = msg.params;
    const sess = sessions.get(sessionId) || {};
    const allText = (prompt || []).filter((b) => b.type === "text").map((b) => b.text).join("\\n");
    const lastText = prompt?.[prompt.length - 1]?.text || "";

    if (lastText.startsWith("TOOL_TURN:") && sess.mcpHttp) {
      const authHeader = sess.mcpHttp.headers?.[0]?.value || "";
      sess.cancelablePromptId = msg.id;
      appendSteps(sessionId, [
        { stepType: 14, payload: mkUserInput(prompt) },
        { stepType: 15, payload: mkPlannerTool("review_mcp_tc_1", "mcp_pi_tools_read"), metadata: mkUsage(1000, 10000, 200) }
      ]);
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "tool_call", toolCallId: "review_mcp_tc_1", title: "mcp_pi_tools_read" } }
      });
      void (async () => {
        const res = await fetch(sess.mcpHttp.url, {
          method: "POST",
          headers: { "Content-Type": "application/json", Authorization: authHeader },
          body: JSON.stringify({
            jsonrpc: "2.0",
            id: 701,
            method: "tools/call",
            params: { name: "read", arguments: { path: "review.ts" }, _meta: { "antigravity.google/root_conversation_id": sessionId } }
          })
        }).then((r) => r.json());
        if (sess.cancelablePromptId !== msg.id) return;
        const outText = (res?.result?.content || []).filter((c) => c.type === "text").map((c) => c.text).join("\\n");
        const reply = "TOOL_DONE:" + outText;
        appendSteps(sessionId, [
          { stepType: 132, payload: mkTool132("review_mcp_tc_1", "mcp_pi_tools_read", outText) },
          { stepType: 15, payload: mkPlannerText(reply), metadata: mkUsage(1200, 11000, 180) }
        ]);
        send({
          jsonrpc: "2.0",
          method: "session/update",
          params: { sessionId, update: { sessionUpdate: "usage_update", used: 12380, size: 512000 } }
        });
        send({
          jsonrpc: "2.0",
          method: "session/update",
          params: { sessionId, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: reply } } }
        });
        sess.cancelablePromptId = undefined;
        send({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn", usage: { inputTokens: 1200, outputTokens: 180 } } });
      })();
      return;
    }

    if (lastText === "DEFERRED_FAIL_TOOL" && sess.mcpHttp) {
      const authHeader = sess.mcpHttp.headers?.[0]?.value || "";
      sess.cancelablePromptId = msg.id;
      appendSteps(sessionId, [
        { stepType: 14, payload: mkUserInput(prompt) },
        { stepType: 15, payload: mkPlannerTool("deferred_tc_1", "mcp_pi_tools_read"), metadata: mkUsage(500, 5000, 100) }
      ]);
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "tool_call", toolCallId: "deferred_tc_1", title: "mcp_pi_tools_read" } }
      });
      void (async () => {
        try {
          await fetch(sess.mcpHttp.url, {
            method: "POST",
            headers: { "Content-Type": "application/json", Authorization: authHeader },
            body: JSON.stringify({
              jsonrpc: "2.0",
              id: 702,
              method: "tools/call",
              params: { name: "read", arguments: { path: "big.txt" }, _meta: { "antigravity.google/root_conversation_id": sessionId } }
            })
          });
        } catch {}
        // 等待 coordinator 因 >9.2KB 文本发起 session/cancel 切入
      })();
      return;
    }

    if (allText.includes("BIG_SECRET_PAYLOAD_999")) {
      sess.deferredFailCount = (sess.deferredFailCount || 0) + 1;
      if (sess.deferredFailCount === 1) {
        send({
          jsonrpc: "2.0",
          id: msg.id,
          error: { code: -32603, message: "simulated transient 500 during deferred cut-in" }
        });
        return;
      }
      const reply = "RETRY_RECEIVED:true";
      appendSteps(sessionId, [
        { stepType: 14, payload: mkUserInput(prompt) },
        { stepType: 15, payload: mkPlannerText(reply), metadata: mkUsage(1500, 6000, 120) }
      ]);
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: reply } } }
      });
      send({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn" } });
      return;
    }

    if (lastText.startsWith("CHECKPOINT_TURN:")) {
      const parts = lastText.split(":");
      const sumTag = parts[1] || "SUM";
      const mode = parts[2] || "LOW_USAGE";
      const triggerInput = mode === "CEIL_128K" ? 8000 : 5170;
      const triggerCache = mode === "CEIL_128K" ? 120000 : 508830;
      const postUsed = mode === "HIGH_USAGE" ? 480000 : 28000;
      const reply = "CKPT_REPLY:" + sumTag;
      appendSteps(sessionId, [
        { stepType: 14, payload: mkUserInput(prompt) },
        { stepType: 23, payload: mkCheckpoint(sumTag + " summary body"), metadata: mkUsage(triggerInput, triggerCache, 1000) },
        { stepType: 15, payload: mkPlannerText(reply), metadata: mkUsage(1000, postUsed - 1200, 200) }
      ]);
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "usage_update", used: postUsed, size: 512000 } }
      });
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: reply } } }
      });
      send({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn", usage: { inputTokens: 1000, outputTokens: 200 } } });
      return;
    }

    if (lastText === "SLOW_MAIN_TASK") {
      sess.cancelablePromptId = msg.id;
      sess.cancelTimer = setTimeout(() => {
        if (sess.cancelablePromptId !== msg.id) return;
        sess.cancelablePromptId = undefined;
        sess.cancelTimer = undefined;
        send({
          jsonrpc: "2.0",
          method: "session/update",
          params: { sessionId, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "MAIN_OK" } } }
        });
        send({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn" } });
      }, 120);
      return;
    }

    if (allText.includes("AUX_SLOW_TASK")) {
      sess.cancelablePromptId = msg.id;
      sess.cancelTimer = setTimeout(() => {
        if (sess.cancelablePromptId !== msg.id) return;
        sess.cancelablePromptId = undefined;
        sess.cancelTimer = undefined;
        send({
          jsonrpc: "2.0",
          method: "session/update",
          params: { sessionId, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "AUX_FINISHED_LATE" } } }
        });
        send({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn" } });
      }, 300);
      return;
    }

    if (lastText === "CUSTOM_USAGE_1M") {
      const reply = "USAGE_1M_OK";
      appendSteps(sessionId, [
        { stepType: 14, payload: mkUserInput(prompt) },
        { stepType: 15, payload: mkPlannerText(reply), metadata: mkUsage(1000, 9000, 100) }
      ]);
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "usage_update", used: 10000, size: 1048576 } }
      });
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: reply } } }
      });
      send({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn" } });
      return;
    }

    const reply = "REPLY:" + lastText.slice(-40);
    appendSteps(sessionId, [
      { stepType: 14, payload: mkUserInput(prompt) },
      { stepType: 15, payload: mkPlannerText(reply), metadata: mkUsage(1000, 4000, 150) }
    ]);
    send({
      jsonrpc: "2.0",
      method: "session/update",
      params: { sessionId, update: { sessionUpdate: "usage_update", used: 5150, size: 512000 } }
    });
    send({
      jsonrpc: "2.0",
      method: "session/update",
      params: { sessionId, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: reply } } }
    });
    send({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn", usage: { inputTokens: 1000, outputTokens: 150 } } });
  }
});
`;
	fs.writeFileSync(scriptPath, scriptSource, { mode: 0o755 });
	if (process.platform === "win32") {
		const cmdWrapper = path.join(dir, "mock-agy-review.cmd");
		fs.writeFileSync(cmdWrapper, `@node "${scriptPath}" %*\r\n`);
		return cmdWrapper;
	}
	return scriptPath;
}

describe("TurnCoordinator 复审专项回归 (P0-3 / P1-1 / P1-2 / P1-4 / P1-5 / P1-14 / P2-4 / P2-5)", () => {
	it("覆盖异步插队护栏、工具循环/二次压缩/路径3重建连续性、延迟切入失败重试、辅助取消隔离、路径1超长分叉与窗口/检查点边界", async () => {
		const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agy-review-coord-"));
		const prevAgentDir = process.env.PI_CODING_AGENT_DIR;
		const cacheDir = path.join(tmpRoot, "agent-dir");
		process.env.PI_CODING_AGENT_DIR = cacheDir;
		clearObservedModelLimits();

		const binPath = writeReviewRegressionMockAgy(tmpRoot);
		const geminiDir = path.join(tmpRoot, ".gemini");
		const cfg: BridgeConfig = {
			...DEFAULT_BRIDGE_CONFIG,
			toolMode: "pi-tools",
			agyBin: binPath,
			geminiDir,
		};
		const hostTools: Tool[] = [
			{
				name: "read",
				description: "Read file",
				parameters: { type: "object", properties: { path: { type: "string" } }, required: ["path"] } as never,
			},
		];

		const appendedEntries: Array<{ customType: string; data: unknown }> = [];
		const branchEntriesBySession = new Map<string, SessionEntry[]>();
		const projectedBySession = new Map<
			string,
			Array<{ sourceEntry: { id: string; type: string }; messages: Array<UserMessage | AssistantMessage | ToolResultMessage> }>
		>();
		const piApi = {
			...createStubPiApi(),
			appendEntry(customType: string, data: unknown) {
				appendedEntries.push({ customType, data });
				const activeSid = activeSessionId;
				const list = branchEntriesBySession.get(activeSid) ?? [];
				list.push({
					type: "custom",
					id: `anc-${list.length + 1}`,
					parentId: null,
					timestamp: new Date().toISOString(),
					customType,
					data,
				} as unknown as SessionEntry);
				branchEntriesBySession.set(activeSid, list);
			},
		} as unknown as ExtensionAPI;

		let activeSessionId = "pi-rev-p03";
		let activeCwd = tmpRoot;
		const makeCtxFor = (sid: string, model: Model<Api>, cwdOverride?: string): ExtensionContext =>
			({
				cwd: cwdOverride ?? activeCwd,
				hasUI: false,
				isProjectTrusted: () => true,
				model,
				sessionManager: {
					getSessionId: () => sid,
					getBranch: () => branchEntriesBySession.get(sid) ?? [],
					buildSessionProjection: () => {
						const entries = projectedBySession.get(sid) ?? [];
						return { entries, messages: entries.flatMap((e) => e.messages) };
					},
				},
				ui: { setStatus() {}, notify() {} },
			}) as unknown as ExtensionContext;

		const makeAutoCompactEvent = (firstKeptEntryId: string, tokensBefore = 512_000): SessionBeforeCompactEvent =>
			({
				type: "session_before_compact",
				reason: "threshold",
				preparation: { firstKeptEntryId, tokensBefore },
				branchEntries: [],
				signal: new AbortController().signal,
			}) as unknown as SessionBeforeCompactEvent;

		const coord = new TurnCoordinator(piApi, new AcpProcessManager(), new AgyTurnMirrorBroker(), cfg);
		const getLedger = (sid: string) =>
			(
				coord as unknown as {
					ledgers: Map<
						string,
						{
							agySessionId: string;
							syncedMessageCount: number;
							syncedStrictDigest: string;
							initialReplayPending: boolean;
							usedTokens?: number;
							lastSyncedToPiCheckpointStepIdx?: number;
							failedTurnSyncedPrefix?: { messageCount: number; lastAssistantToolCallIds?: string[] };
							verifiedStepBoundaries: Array<{ maxStepIdx: number; messageCount: number; strictDigest: string }>;
							backendCheckpoint?: {
								agySessionId: string;
								stepIdx: number;
								messageCount: number;
								transcriptDigest: string;
								strictDigest?: string;
								summary?: string;
								provenForAutoCompact?: boolean;
								detectedInCurrentStep?: boolean;
							};
						}
					>;
				}
			).ledgers.get(sid);

		try {
			// --- 1. P0-3: 本轮期间异步插队未送达消息时，persistTurnAnchor 必须拒绝推进 syncedMessageCount 且绝不伪造边界或落盘 ---
			activeSessionId = "pi-rev-p03";
			coord.setActiveContext(makeCtxFor(activeSessionId, TEST_MODEL));
			const p03U1: UserMessage = { role: "user", content: "NORMAL_TURN:T1", timestamp: 1 };
			const p03A1 = await coord
				.streamSimple(TEST_MODEL, normalizeContext({ tools: hostTools, messages: [p03U1] }), { sessionId: activeSessionId })
				.result();
			await coord.persistTurnAnchor([p03U1, p03A1], activeSessionId);
			const p03U2: UserMessage = { role: "user", content: "NORMAL_TURN:T2", timestamp: 2 };
			const p03A2 = await coord
				.streamSimple(TEST_MODEL, normalizeContext({ tools: hostTools, messages: [p03U1, p03A1, p03U2] }), { sessionId: activeSessionId })
				.result();
			const appendedBeforeMid = appendedEntries.length;
			const injectedMid: UserMessage = { role: "user", content: "ASYNC_EXTENSION_INJECTED_MID_TURN", timestamp: 2 };
			await coord.persistTurnAnchor([p03U1, p03A1, p03U2, injectedMid, p03A2], activeSessionId);
			const p03Ledger = getLedger(activeSessionId)!;
			assert.equal(p03Ledger.syncedMessageCount, 4, "P0-3: 插队快照长度失配时绝不得把 syncedMessageCount 推进到 5");
			assert.equal(appendedEntries.length, appendedBeforeMid, "P0-3: 失真快照绝不得落盘新锚点");
			assert.equal(
				p03Ledger.verifiedStepBoundaries.some((b) => b.messageCount === 5),
				false,
				"P0-3: 绝不得登记包含未送达插队消息的边界",
			);
			// 正向对照：传入真实 [U1, A1, U2, A2] 立即落盘并登记边界
			await coord.persistTurnAnchor([p03U1, p03A1, p03U2, p03A2], activeSessionId);
			assert.equal(appendedEntries.length, appendedBeforeMid + 1);
			assert.ok(p03Ledger.verifiedStepBoundaries.some((b) => b.messageCount === 4));

			// --- 2. P1-1 (a) + (b): 工具循环后不断链 + 原生压缩保活后同热会话第 2 次原生压缩 ---
			activeSessionId = "pi-rev-p11-tool";
			const p11Model: Model<Api> = { ...TEST_MODEL, contextWindow: 512_000 };
			const p11Ctx = makeCtxFor(activeSessionId, p11Model);
			coord.setActiveContext(p11Ctx);
			const tU1: UserMessage = { role: "user", content: "TOOL_TURN:R1", timestamp: 10 };
			const tStep1 = await coord
				.streamSimple(p11Model, normalizeContext({ tools: hostTools, messages: [tU1] }), { sessionId: activeSessionId })
				.result();
			assert.equal(tStep1.stopReason, "toolUse");
			const tTc = tStep1.content.find((b): b is ToolCall => b.type === "toolCall")!;
			const tTr: ToolResultMessage = {
				role: "toolResult",
				toolCallId: tTc.id,
				toolName: tTc.name,
				content: [{ type: "text", text: "READ_CONTENT_V1" }],
				isError: false,
				timestamp: 11,
			};
			const tStep2 = await coord
				.streamSimple(p11Model, normalizeContext({ tools: hostTools, messages: [tU1, tStep1, tTr] }), { sessionId: activeSessionId })
				.result();
			assert.equal(tStep2.stopReason, "stop");
			const p11AgySid = tStep2.responseId!;
			const p11Ledger = getLedger(activeSessionId)!;
			assert.ok(
				p11Ledger.verifiedStepBoundaries.some((b) => b.messageCount === 2) &&
					p11Ledger.verifiedStepBoundaries.some((b) => b.messageCount === 4),
				"P1-1(a): 工具循环的中间 toolUse 步与最终 stop 步都必须登记已验证边界",
			);
			const tU2: UserMessage = { role: "user", content: "CHECKPOINT_TURN:CKPT_AFTER_TOOL:LOW_USAGE", timestamp: 12 };
			const tA2 = await coord
				.streamSimple(p11Model, normalizeContext({ tools: hostTools, messages: [tU1, tStep1, tTr, tStep2, tU2] }), {
					sessionId: activeSessionId,
				})
				.result();
			assert.equal(tA2.stopReason, "stop");
			projectedBySession.set(activeSessionId, [
				{ sourceEntry: { id: "t-u1", type: "message" }, messages: [tU1] },
				{ sourceEntry: { id: "t-a1", type: "message" }, messages: [tStep1] },
				{ sourceEntry: { id: "t-tr1", type: "message" }, messages: [tTr] },
				{ sourceEntry: { id: "t-a1b", type: "message" }, messages: [tStep2] },
				{ sourceEntry: { id: "t-u2", type: "message" }, messages: [tU2] },
				{ sourceEntry: { id: "t-a2", type: "message" }, messages: [tA2] },
			]);
			const firstCompact = await coord.tryProvideBackendCompactionForAutoCompact(makeAutoCompactEvent("t-a2"), p11Ctx);
			assert.ok(
				firstCompact?.compaction?.summary.includes("CKPT_AFTER_TOOL"),
				"P1-1(a): 经历工具调用循环后的下一轮触发 step_type=23 必须成功证明连续性并拦截压缩",
			);
			const firstCompactionData = firstCompact!.compaction!;
			// 执行第 1 次原地保活压缩
			const sumMsg1: UserMessage = {
				role: "user",
				content: `The conversation history before this point was compacted into the following summary:\n\n<summary>\n${firstCompactionData.summary}\n</summary>`,
				timestamp: 13,
			};
			projectedBySession.set(activeSessionId, [
				{ sourceEntry: { id: "t-cmp1", type: "compaction" }, messages: [sumMsg1] },
				{ sourceEntry: { id: "t-a2", type: "message" }, messages: [tA2] },
			]);
			await coord.handleSessionCompact(
				{
					type: "session_compact",
					fromExtension: true,
					reason: "threshold",
					willRetry: false,
					compactionEntry: {
						type: "compaction",
						id: "t-cmp1",
						parentId: null,
						timestamp: new Date().toISOString(),
						summary: firstCompactionData.summary,
						firstKeptEntryId: "t-a2",
						tokensBefore: 512_000,
						details: firstCompactionData.details,
					},
				} as unknown as SessionCompactEvent,
				p11Ctx,
			);
			assert.equal(p11Ledger.verifiedStepBoundaries.length, 1, "P1-1(b): 保活重对齐后必须建立新坐标系原点边界");
			assert.equal(p11Ledger.verifiedStepBoundaries[0].messageCount, 2);
			// 同一热会话再次触发第 2 次原生压缩
			const tU3: UserMessage = { role: "user", content: "CHECKPOINT_TURN:CKPT_SECOND_CYCLE:LOW_USAGE", timestamp: 14 };
			const tA3 = await coord
				.streamSimple(p11Model, normalizeContext({ tools: hostTools, messages: [sumMsg1, tA2, tU3] }), {
					sessionId: activeSessionId,
				})
				.result();
			assert.equal(tA3.responseId, p11AgySid, "P1-1(b): 第 1 次原生压缩后必须原地保留同一热会话");
			projectedBySession.set(activeSessionId, [
				{ sourceEntry: { id: "t-cmp1", type: "compaction" }, messages: [sumMsg1] },
				{ sourceEntry: { id: "t-a2", type: "message" }, messages: [tA2] },
				{ sourceEntry: { id: "t-u3", type: "message" }, messages: [tU3] },
				{ sourceEntry: { id: "t-a3", type: "message" }, messages: [tA3] },
			]);
			const secondCompact = await coord.tryProvideBackendCompactionForAutoCompact(makeAutoCompactEvent("t-a3"), p11Ctx);
			assert.ok(
				secondCompact?.compaction?.summary.includes("CKPT_SECOND_CYCLE"),
				"P1-1(b): 同一热会话原地保活后第 2 次触发 step_type=23 必须再次成功证明连续性并拦截压缩",
			);

			// --- 3. P1-1 (c): 路径 3 重建会话首轮建立新基线，第 2 轮触发压缩可正常证明连续性 ---
			activeSessionId = "pi-rev-p11-p3";
			coord.setActiveContext(makeCtxFor(activeSessionId, p11Model, tmpRoot));
			const p3U1: UserMessage = { role: "user", content: "NORMAL_TURN:P3_T1", timestamp: 20 };
			const p3A1 = await coord
				.streamSimple(p11Model, normalizeContext({ tools: hostTools, messages: [p3U1] }), { sessionId: activeSessionId })
				.result();
			const rebuiltCwd = path.join(tmpRoot, "p3-rebuilt-cwd");
			fs.mkdirSync(rebuiltCwd, { recursive: true });
			const p3Ctx2 = makeCtxFor(activeSessionId, p11Model, rebuiltCwd);
			coord.setActiveContext(p3Ctx2);
			const p3U2: UserMessage = { role: "user", content: "NORMAL_TURN:P3_T2", timestamp: 21 };
			const p3A2 = await coord
				.streamSimple(p11Model, normalizeContext({ tools: hostTools, messages: [p3U1, p3A1, p3U2] }), { sessionId: activeSessionId })
				.result();
			assert.notEqual(p3A2.responseId, p3A1.responseId, "P1-1(c): cwd 切换应触发路径 3 重建");
			await coord.persistTurnAnchor([p3U1, p3A1, p3U2, p3A2], activeSessionId);
			assert.ok(
				getLedger(activeSessionId)!.verifiedStepBoundaries.some((b) => b.messageCount === 4),
				"P1-1(c): 路径 3 重建首轮完成后必须建立新会话基线边界",
			);
			const p3U3: UserMessage = { role: "user", content: "CHECKPOINT_TURN:CKPT_AFTER_P3:LOW_USAGE", timestamp: 22 };
			const p3A3 = await coord
				.streamSimple(p11Model, normalizeContext({ tools: hostTools, messages: [p3U1, p3A1, p3U2, p3A2, p3U3] }), {
					sessionId: activeSessionId,
				})
				.result();
			projectedBySession.set(activeSessionId, [
				{ sourceEntry: { id: "p3-u1", type: "message" }, messages: [p3U1] },
				{ sourceEntry: { id: "p3-a1", type: "message" }, messages: [p3A1] },
				{ sourceEntry: { id: "p3-u2", type: "message" }, messages: [p3U2] },
				{ sourceEntry: { id: "p3-a2", type: "message" }, messages: [p3A2] },
				{ sourceEntry: { id: "p3-u3", type: "message" }, messages: [p3U3] },
				{ sourceEntry: { id: "p3-a3", type: "message" }, messages: [p3A3] },
			]);
			const p3Compact = await coord.tryProvideBackendCompactionForAutoCompact(makeAutoCompactEvent("p3-a3"), p3Ctx2);
			assert.ok(
				p3Compact?.compaction?.summary.includes("CKPT_AFTER_P3"),
				"P1-1(c): 路径 3 重建首轮建立基线后，第 2 轮触发 step_type=23 必须成功拦截压缩",
			);

			// --- 4. P1-2: willCutInForDeferredOutputs 发送 >9.2KB 工具文本遇 500 失败后保留切入前前缀，下轮重试完整补发 ---
			activeSessionId = "pi-rev-p12";
			coord.setActiveContext(makeCtxFor(activeSessionId, p11Model, tmpRoot));
			const dfU1: UserMessage = { role: "user", content: "DEFERRED_FAIL_TOOL", timestamp: 30 };
			const dfStep1 = await coord
				.streamSimple(p11Model, normalizeContext({ tools: hostTools, messages: [dfU1] }), { sessionId: activeSessionId })
				.result();
			assert.equal(dfStep1.stopReason, "toolUse");
			const dfSid = dfStep1.responseId!;
			const dfTc = dfStep1.content.find((b): b is ToolCall => b.type === "toolCall")!;
			const bigText = `BIG_SECRET_PAYLOAD_999_${"X".repeat(12_000)}`;
			const dfTr: ToolResultMessage = {
				role: "toolResult",
				toolCallId: dfTc.id,
				toolName: dfTc.name,
				content: [{ type: "text", text: bigText }],
				isError: false,
				timestamp: 31,
			};
			const dfCutInFailed = await coord
				.streamSimple(p11Model, normalizeContext({ tools: hostTools, messages: [dfU1, dfStep1, dfTr] }), {
					sessionId: activeSessionId,
				})
				.result();
			assert.equal(dfCutInFailed.stopReason, "error", "P1-2: 切入后的首次 session/prompt 应按预期报错");
			const dfLedger = getLedger(activeSessionId)!;
			assert.ok(
				dfLedger.failedTurnSyncedPrefix?.lastAssistantToolCallIds?.includes(dfTc.id),
				"P1-2: 延迟输出切入失败后 failedTurnSyncedPrefix 必须保留含 lastAssistantToolCallIds 的切入前前缀",
			);
			const dfRetryUser: UserMessage = { role: "user", content: "RETRY_AFTER_DEFERRED_ERROR", timestamp: 32 };
			const dfRetryRes = await coord
				.streamSimple(
					p11Model,
					normalizeContext({ tools: hostTools, messages: [dfU1, dfStep1, dfTr, dfRetryUser] }),
					{ sessionId: activeSessionId },
				)
				.result();
			assert.equal(
				dfRetryRes.stopReason,
				"stop",
				`P1-2 重试应成功，实际 stopReason=${dfRetryRes.stopReason} error=${dfRetryRes.errorMessage} sid=${dfRetryRes.responseId} origSid=${dfSid}`,
			);
			assert.equal(dfRetryRes.responseId, dfSid, "P1-2: 重试必须原地复用同一热会话");
			assert.equal(
				dfRetryRes.content.find((c) => c.type === "text")?.text,
				"RETRY_RECEIVED:true",
				"P1-2: 重试必须将此前切入失败的 >9.2KB 大文本工具结果完整补发给 AGY",
			);

			// --- 5. P1-4: 并发旁路辅助请求取消绝不中断同会话正在运行的主任务 ---
			activeSessionId = "pi-rev-p14";
			coord.setActiveContext(makeCtxFor(activeSessionId, p11Model, tmpRoot));
			const mainU: UserMessage = { role: "user", content: "SLOW_MAIN_TASK", timestamp: 40 };
			const mainPromise = coord
				.streamSimple(p11Model, normalizeContext({ tools: hostTools, messages: [mainU] }), { sessionId: activeSessionId })
				.result();
			await new Promise((r) => setTimeout(r, 20));
			const auxAbort = new AbortController();
			const auxPromise = coord
				.streamSimple(
					p11Model,
					normalizeContext({
						systemPrompt: "You are a helpful summarization assistant.",
						messages: [{ role: "user", content: "Summarize this conversation concisely.\nAUX_SLOW_TASK", timestamp: 41 }],
					}),
					{ sessionId: activeSessionId, signal: auxAbort.signal },
				)
				.result();
			await new Promise((r) => setTimeout(r, 25));
			auxAbort.abort();
			const [mainRes, auxRes] = await Promise.all([mainPromise, auxPromise]);
			assert.equal(auxRes.stopReason, "aborted", "P1-4: 辅助请求应因独立信号取消而返回 aborted");
			assert.equal(mainRes.stopReason, "stop", "P1-4: 取消旁路辅助请求绝不得触发 cancelActiveTurnForPiSession 中断主任务");
			assert.equal(mainRes.content.find((c) => c.type === "text")?.text, "MAIN_OK");

			// --- 6. P1-5: 路径 1 超长提问分叉后 initialReplayPending=false 且保留父锚点边界与跨分叉防重水位 ---
			activeSessionId = "pi-rev-p15";
			coord.setActiveContext(makeCtxFor(activeSessionId, p11Model, tmpRoot));
			const p15U1: UserMessage = { role: "user", content: "NORMAL_TURN:P15_T1", timestamp: 50 };
			const p15A1 = await coord
				.streamSimple(p11Model, normalizeContext({ tools: hostTools, messages: [p15U1] }), { sessionId: activeSessionId })
				.result();
			const p15OrigSid = p15A1.responseId!;
			getLedger(activeSessionId)!.lastSyncedToPiCheckpointStepIdx = 7;
			await coord.persistTurnAnchor([p15U1, p15A1], activeSessionId);
			// 追加一条属于父 UUID 且 stepIdx=9 的 compaction 条目，验证跨分叉 UUID 也能继承父会话 branch 防重水位
			const p15Branch = branchEntriesBySession.get(activeSessionId) ?? [];
			p15Branch.push({
				type: "compaction",
				id: "p15-parent-cmp",
				parentId: null,
				timestamp: new Date().toISOString(),
				summary: "parent summary",
				firstKeptEntryId: "x",
				tokensBefore: 500_000,
				details: { antigravityNativeCheckpoint: { token: "tok-p15-parent", agySessionId: p15OrigSid, stepIdx: 9 } },
			} as unknown as SessionEntry);
			branchEntriesBySession.set(activeSessionId, p15Branch);
			await coord.invalidatePiSession(activeSessionId);
			// 发送 >200KB 超长用户消息触发路径 1 精确锚点 + 超长提问分叉预注入
			const oversizedUser: UserMessage = {
				role: "user",
				content: `${"L".repeat(200_000)}\nOVERSIZED_P15_TAIL`,
				timestamp: 51,
			};
			const p15A2 = await coord
				.streamSimple(p11Model, normalizeContext({ tools: hostTools, messages: [p15U1, p15A1, oversizedUser] }), {
					sessionId: activeSessionId,
				})
				.result();
			assert.equal(p15A2.stopReason, "stop");
			assert.notEqual(p15A2.responseId, p15OrigSid, "P1-5: 路径 1 超长提问应克隆分叉出新会话 UUID");
			const p15ForkedLedger = getLedger(activeSessionId)!;
			assert.equal(p15ForkedLedger.initialReplayPending, false, "P1-5: 路径 1 超长提问分叉后 initialReplayPending 必须为 false");
			assert.ok(
				p15ForkedLedger.verifiedStepBoundaries.some((b) => b.messageCount === 2),
				"P1-5: 路径 1 超长提问分叉必须保留父锚点 verifiedStepBoundary",
			);
			assert.equal(
				p15ForkedLedger.lastSyncedToPiCheckpointStepIdx,
				9,
				"P1-5: 跨分叉新 UUID 必须继承父会话在 branch compaction details 中的防重水位",
			);

			// --- 7. P1-14: 自定义 200k 模型收到 usage_update.size=1M 绝不抬高；浅拷贝目录模型二次降窗且 TTL 过期恢复 512k ---
			activeSessionId = "pi-rev-p114-custom";
			const custom200kModel: Model<Api> = { ...TEST_MODEL, id: "gemini-4-neon", contextWindow: 200_000 };
			coord.setActiveContext(makeCtxFor(activeSessionId, custom200kModel, tmpRoot));
			const cuRes = await coord
				.streamSimple(custom200kModel, normalizeContext({ tools: hostTools, messages: [{ role: "user", content: "CUSTOM_USAGE_1M", timestamp: 60 }] }), {
					sessionId: activeSessionId,
				})
				.result();
			assert.equal(cuRes.stopReason, "stop");
			assert.equal(
				custom200kModel.contextWindow,
				200_000,
				"P1-14: 非目录自定义 200k 模型收到后端 usage_update.size=1M 后绝不得被抬高",
			);

			// 浅拷贝目录模型（初始缓存已降窗 256k）-> 二次降窗 128k -> 8 天 TTL 过期恢复 512k
			const authFp = computeAgyAuthStateFingerprint(cfg);
			const seedHydrogen = getSeedModels().find((m) => m.id === "gemini-4-hydrogen")!;
			clearObservedModelLimits();
			writeCachedCatalog(
				{
					version: 1,
					updatedAt: Date.now(),
					authFingerprint: authFp,
					models: [seedHydrogen],
					modelEfforts: { "gemini-4-hydrogen": ["high"] },
					observedCheckpointCeilings: {
						"gemini-4-hydrogen": { ceiling: 256_000, updatedAt: Date.now() },
					},
				},
				process.env,
			);
			const cachedHydrogen = readCachedCatalog(process.env, { authFingerprint: authFp })!.models[0];
			assert.equal(cachedHydrogen.contextWindow, 256_000);
			const shallowHydrogen: Model<Api> = {
				...TEST_MODEL,
				...cachedHydrogen,
				api: "antigravity-acp",
				provider: "antigravity",
			};
			activeSessionId = "pi-rev-p114-shallow";
			coord.setActiveContext(makeCtxFor(activeSessionId, shallowHydrogen, tmpRoot));
			const shU1: UserMessage = { role: "user", content: "CHECKPOINT_TURN:CKPT_128K:CEIL_128K", timestamp: 61 };
			const shA1 = await coord
				.streamSimple(shallowHydrogen, normalizeContext({ tools: hostTools, messages: [shU1] }), {
					sessionId: activeSessionId,
				})
				.result();
			assert.equal(shA1.stopReason, "stop");
			assert.equal(shallowHydrogen.contextWindow, 128_000, "P1-14: 浅拷贝目录模型收到 128k 水位应二次降窗至 128k");
			// 模拟 8 天 TTL 过期后执行下一轮
			clearObservedModelLimits();
			recordObservedCheckpointCeiling(
				"gemini-4-hydrogen",
				128_000,
				Date.now() - OBSERVED_CHECKPOINT_CEILING_TTL_MS - 60_000,
				authFp,
			);
			const shU2: UserMessage = { role: "user", content: "NORMAL_TURN:AFTER_TTL", timestamp: 62 };
			await coord
				.streamSimple(shallowHydrogen, normalizeContext({ tools: hostTools, messages: [shU1, shA1, shU2] }), {
					sessionId: activeSessionId,
				})
				.result();
			assert.equal(
				shallowHydrogen.contextWindow,
				512_000,
				"P1-14: 浅拷贝目录模型在二次降窗且 8 天 TTL 过期后必须无损恢复至 512k 基准窗口",
			);

			// --- 8. P2-4 & P2-5: persistTurnAnchor 先于 session_before_compact 探测到高水位当轮检查点仍放行；无库无摘要 prevCkpt 不压制可读 branchCkpt ---
			activeSessionId = "pi-rev-p24";
			const p24Ctx = makeCtxFor(activeSessionId, p11Model, tmpRoot);
			coord.setActiveContext(p24Ctx);
			const p24U1: UserMessage = { role: "user", content: "CHECKPOINT_TURN:CKPT_P24_HIGH:HIGH_USAGE", timestamp: 70 };
			const p24A1 = await coord
				.streamSimple(p11Model, normalizeContext({ tools: hostTools, messages: [p24U1] }), { sessionId: activeSessionId })
				.result();
			await coord.persistTurnAnchor([p24U1, p24A1], activeSessionId);
			const p24Ledger = getLedger(activeSessionId)!;
			assert.equal(p24Ledger.usedTokens, 480_000, "前置校验：usedTokens=480k >= 512k*0.75");
			assert.equal(p24Ledger.backendCheckpoint?.detectedInCurrentStep, true, "P2-4: 当轮探测必须标记 detectedInCurrentStep=true");
			projectedBySession.set(activeSessionId, [
				{ sourceEntry: { id: "p24-u1", type: "message" }, messages: [p24U1] },
				{ sourceEntry: { id: "p24-a1", type: "message" }, messages: [p24A1] },
			]);
			const p24Compact = await coord.tryProvideBackendCompactionForAutoCompact(makeAutoCompactEvent("p24-a1"), p24Ctx);
			assert.ok(
				p24Compact?.compaction?.summary.includes("CKPT_P24_HIGH"),
				"P2-4: persistTurnAnchor 先于 session_before_compact 推进水位且 usedTokens 偏高时，凭 detectedInCurrentStep 仍必须拦截成功",
			);
			coord.handleSessionCompactFailed(p24Ctx);
			const p24U2: UserMessage = { role: "user", content: "NORMAL_TURN:NEXT_STEP_CLEAR_FLAG", timestamp: 71 };
			await coord
				.streamSimple(p11Model, normalizeContext({ tools: hostTools, messages: [p24U1, p24A1, p24U2] }), {
					sessionId: activeSessionId,
				})
				.result();
			assert.equal(
				p24Ledger.backendCheckpoint?.detectedInCurrentStep,
				false,
				"P2-4: 进入下一新步后必须重置 detectedInCurrentStep=false",
			);

			// P2-5: 内存 prevCkpt 缺 summary 且其 SQLite 库已删除，切 cwd 重建时绝不压制 branchEntries 中可读的 branchCkpt
			activeSessionId = "pi-rev-p25";
			coord.setActiveContext(makeCtxFor(activeSessionId, p11Model, tmpRoot));
			const p25U1: UserMessage = { role: "user", content: "CHECKPOINT_TURN:BRANCH_FALLBACK_SUMMARY_P25:LOW_USAGE", timestamp: 80 };
			const p25A1 = await coord
				.streamSimple(p11Model, normalizeContext({ tools: hostTools, messages: [p25U1] }), { sessionId: activeSessionId })
				.result();
			await coord.persistTurnAnchor([p25U1, p25A1], activeSessionId);
			// 把内存 backendCheckpoint 篡改为指向不存在 SQLite 且 summary=undefined 的残缺对象（模拟 DB 被外部清理且未缓存 summary）
			const p25Ledger = getLedger(activeSessionId)!;
			p25Ledger.backendCheckpoint = {
				agySessionId: "deleted-missing-db-uuid-p25",
				stepIdx: 1,
				messageCount: 1,
				transcriptDigest: computeTranscriptDigest([p25U1]),
				strictDigest: computeStrictCompactionDigest([p25U1]),
				summary: undefined,
				provenForAutoCompact: true,
			};
			const p25NewCwd = path.join(tmpRoot, "p25-new-cwd");
			fs.mkdirSync(p25NewCwd, { recursive: true });
			coord.setActiveContext(makeCtxFor(activeSessionId, p11Model, p25NewCwd));
			const p25U2: UserMessage = { role: "user", content: "NORMAL_TURN:P25_REBUILD", timestamp: 81 };
			let p25Payload: unknown;
			const p25A2 = await coord
				.streamSimple(p11Model, normalizeContext({ tools: hostTools, messages: [p25U1, p25A1, p25U2] }), {
					sessionId: activeSessionId,
					onPayload: (p) => {
						p25Payload = p;
					},
				})
				.result();
			assert.equal(p25A2.stopReason, "stop");
			assert.equal(
				JSON.stringify(p25Payload).includes("BRANCH_FALLBACK_SUMMARY_P25"),
				true,
				"P2-5: 内存 prevCkpt 缺 summary 且本地库已删除时，必须回退采用 branchEntries 中可读的历史检查点摘要",
			);
		} finally {
			if (prevAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
			else process.env.PI_CODING_AGENT_DIR = prevAgentDir;
			clearObservedModelLimits();
			await coord.dispose();
			fs.rmSync(tmpRoot, { recursive: true, force: true });
		}
	});
});
