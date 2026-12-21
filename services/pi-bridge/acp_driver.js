/**
 * ACP (Agent Client Protocol) Provider Driver for VisionHarness.
 *
 * Inspired by t3code's ACP driver architecture: spawns an official ACP-compatible
 * CLI harness (such as Google Antigravity `agy acp --stdio`, or any local ACP binary),
 * attaches VisionHarness's VisionOps MCP server on `session/new`, and translates ACP
 * `session/update` notifications into VisionHarness SSE events (`thinking`, `text`,
 * `tool_call`, `tool_result`, `done`, `error`).
 */

import { spawn, execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import readline from "node:readline";

export function findAgyBinary() {
  const candidates = [];
  if (process.env.VISIONHARNESS_AGY_BIN) {
    candidates.push(process.env.VISIONHARNESS_AGY_BIN);
  }
  if (process.platform === "win32") {
    const localAppData = process.env.LOCALAPPDATA || path.join(os.homedir(), "AppData", "Local");
    candidates.push(path.join(localAppData, "agy", "bin", "agy.exe"));
    try {
      const found = execFileSync("where.exe", ["agy"], { encoding: "utf8", timeout: 3000 })
        .split(/\r?\n/)
        .map((s) => s.trim())
        .filter(Boolean);
      candidates.push(...found);
    } catch {}
  } else {
    try {
      const found = execFileSync("which", ["agy"], { encoding: "utf8", timeout: 3000 }).trim();
      if (found) candidates.push(found);
    } catch {}
    candidates.push(path.join(os.homedir(), ".local", "bin", "agy"));
  }

  for (const c of candidates) {
    if (c && fs.existsSync(c)) {
      return c;
    }
  }
  return null;
}

let _agyStatusCache = { at: 0, value: null };

export function clearAgyStatusCache() {
  _agyStatusCache = { at: 0, value: null };
}

export function detectAgyStatus(forceRefresh = false) {
  const now = Date.now();
  if (!forceRefresh && _agyStatusCache.value && now - _agyStatusCache.at < 15000) {
    return _agyStatusCache.value;
  }

  const bin = findAgyBinary();
  if (!bin) {
    const res = {
      installed: false,
      authenticated: false,
      binary: null,
      version: null,
      auth_message: "Antigravity CLI (agy) not found on PATH.",
    };
    _agyStatusCache = { at: now, value: res };
    return res;
  }

  let version = null;
  try {
    version = execFileSync(bin, ["--version"], { encoding: "utf8", timeout: 4000 }).trim();
  } catch {}

  let authenticated = false;
  let auth_message = "Sign in required.";
  let models = [];
  try {
    const out = execFileSync(bin, ["models"], {
      encoding: "utf8",
      timeout: 12000,
      stdio: ["ignore", "pipe", "pipe"],
    }).trim();
    authenticated = true;
    const lines = out.split(/\r?\n/).filter((l) => l.trim());
    models = lines.map((line) => {
      const parts = line.split(/\t+/);
      const id = (parts[0] || "").trim();
      const name = (parts[1] || parts[0] || "").trim();
      return { id, name };
    }).filter((m) => m.id);
    auth_message = models.length > 0 ? `Authenticated · ${models.length} models available` : "Authenticated · Google account (ACP)";
  } catch (err) {
    const stderr = String(err?.stderr || err?.stdout || err?.message || "").trim();
    const firstLine = stderr.split(/\r?\n/).find((l) => l.trim()) || "Not signed in";
    authenticated = false;
    auth_message = firstLine.replace(/^Error:\s*/i, "").slice(0, 200);
  }

  const res = { installed: true, authenticated, binary: bin, version, auth_message, models };
  _agyStatusCache = { at: now, value: res };
  return res;
}

export function triggerAgyLogin() {
  clearAgyStatusCache();
  const bin = findAgyBinary();
  if (!bin) {
    throw new Error("Antigravity CLI (agy) not found on this machine.");
  }
  if (process.platform === "win32") {
    // Open an interactive console window so the user sees the Google OAuth prompt/status cleanly
    const child = spawn("cmd.exe", ["/c", "start", "Antigravity Sign In", bin, "acp", "--login"], {
      detached: true,
      stdio: "ignore",
    });
    child.unref();
  } else {
    const child = spawn(bin, ["acp", "--login"], {
      detached: true,
      stdio: "ignore",
    });
    child.unref();
  }
  return { status: "login_started", binary: bin };
}

function resolveVisionOpsMcpServer(projectRoot, pythonApiUrl, sessionId) {
  // 1. Packaged desktop sidecar: visionharness-server.exe --mcp
  if (process.env.VISIONHARNESS_BACKEND_BIN && fs.existsSync(process.env.VISIONHARNESS_BACKEND_BIN)) {
    return {
      name: "visionops",
      command: process.env.VISIONHARNESS_BACKEND_BIN,
      args: ["--mcp"],
      env: [
        { name: "VISIONHARNESS_API_URL", value: pythonApiUrl },
        { name: "VISIONHARNESS_SESSION_ID", value: sessionId },
      ],
    };
  }

  // 2. Repo checkout venv python: python -m visionharness.mcp_server
  const venvPy =
    process.platform === "win32"
      ? path.join(projectRoot, "venv", "Scripts", "python.exe")
      : path.join(projectRoot, "venv", "bin", "python");
  const command = fs.existsSync(venvPy) ? venvPy : process.platform === "win32" ? "python" : "python3";

  return {
    name: "visionops",
    command,
    args: ["-m", "visionharness.mcp_server"],
    env: [
      { name: "VISIONHARNESS_API_URL", value: pythonApiUrl },
      { name: "VISIONHARNESS_SESSION_ID", value: sessionId },
      { name: "PYTHONPATH", value: projectRoot },
    ],
  };
}

class AcpSessionClient {
  constructor({ command, args, cwd, mcpServers, systemPrompt, decisionChecks }) {
    this.command = command;
    this.args = args;
    this.cwd = cwd;
    this.mcpServers = mcpServers;
    this.systemPrompt = systemPrompt;
    this.decisionChecks = decisionChecks;
    this.proc = null;
    this.rl = null;
    this.nextId = 1;
    this.pending = new Map();
    this.acpSessionId = null;
    this.activeListener = null;
    this.isFirstTurn = true;
  }

  async ensureStarted() {
    if (this.proc && !this.proc.killed && this.acpSessionId) {
      return;
    }

    this.proc = spawn(this.command, this.args, {
      cwd: this.cwd,
      stdio: ["pipe", "pipe", "pipe"],
      env: { ...process.env },
    });

    this.proc.stderr.on("data", (chunk) => {
      const txt = chunk.toString("utf8").trim();
      if (txt) console.error(`[acp-stderr] ${txt}`);
    });

    this.proc.on("exit", (code, signal) => {
      for (const [, p] of this.pending) {
        p.reject(new Error(`ACP process exited (code=${code}, signal=${signal})`));
      }
      this.pending.clear();
      this.proc = null;
      this.acpSessionId = null;
    });

    this.rl = readline.createInterface({ input: this.proc.stdout });
    this.rl.on("line", (line) => this._handleLine(line));

    await this.request("initialize", {
      protocolVersion: 1,
      clientCapabilities: {
        fs: { readTextFile: false, writeTextFile: false },
        terminal: false,
      },
      clientInfo: { name: "visionharness", version: "0.1.0" },
    });

    const newRes = await this.request("session/new", {
      cwd: this.cwd,
      mcpServers: this.mcpServers,
    });
    this.acpSessionId = newRes?.sessionId;
    if (!this.acpSessionId) {
      throw new Error("ACP session/new did not return a sessionId");
    }
    const desiredModel = (process.env.VISIONHARNESS_AGY_MODEL || "").trim();
    if (desiredModel) {
      try {
        await this.request("session/set_model", {
          sessionId: this.acpSessionId,
          modelId: desiredModel,
        });
      } catch {}
    }
  }

  _send(obj) {
    if (!this.proc || !this.proc.stdin.writable) {
      throw new Error("ACP process stdin is not writable");
    }
    this.proc.stdin.write(JSON.stringify(obj) + "\n");
  }

  request(method, params) {
    return new Promise((resolve, reject) => {
      const id = this.nextId++;
      this.pending.set(id, { resolve, reject });
      try {
        this._send({ jsonrpc: "2.0", id, method, params });
      } catch (err) {
        this.pending.delete(id);
        reject(err);
      }
    });
  }

  notify(method, params) {
    try {
      this._send({ jsonrpc: "2.0", method, params });
    } catch {}
  }

  _handleLine(rawLine) {
    const line = rawLine.trim();
    if (!line || !line.startsWith("{")) return;
    let msg;
    try {
      msg = JSON.parse(line);
    } catch {
      return;
    }

    // Response to our request
    if (msg.id !== undefined && !msg.method) {
      const p = this.pending.get(msg.id);
      if (p) {
        this.pending.delete(msg.id);
        if (msg.error) {
          p.reject(new Error(msg.error.message || JSON.stringify(msg.error)));
        } else {
          p.resolve(msg.result);
        }
      }
      return;
    }

    // Agent-initiated permission request
    if (msg.id !== undefined && msg.method === "session/request_permission") {
      const options = msg.params?.options || [];
      const allowOpt =
        options.find((o) => o.kind === "allow_once" || o.kind === "allow_always") || options[0];
      this._send({
        jsonrpc: "2.0",
        id: msg.id,
        result: {
          outcome: allowOpt
            ? { outcome: "selected", optionId: allowOpt.optionId }
            : { outcome: "cancelled" },
        },
      });
      return;
    }

    // Streaming session/update notification
    if (msg.method === "session/update" && this.activeListener) {
      this.activeListener(msg.params?.update || msg.params);
    }
  }

  async prompt(userPrompt, workspace, onSse) {
    await this.ensureStarted();

    const wsContext =
      workspace && Object.keys(workspace).length
        ? `\n\n[ACTIVE WORKSPACE STATE]\n${JSON.stringify(workspace)}\n`
        : "";
    const instructions = this.isFirstTurn ? this.systemPrompt : this.decisionChecks;
    const prefix = instructions ? `${instructions}\n\n---\n\n` : "";
    this.isFirstTurn = false;

    const fullText = `${prefix}${userPrompt}${wsContext}`;
    const seenToolCalls = new Map();

    this.activeListener = (update) => {
      if (!update || typeof update !== "object") return;
      const kind = update.sessionUpdate || update.type;

      if (kind === "agent_message_chunk") {
        let text = "";
        if (typeof update.content === "string") {
          text = update.content;
        } else if (Array.isArray(update.content)) {
          text = update.content.map((c) => c?.text || c?.content?.text || "").join("");
        } else {
          text = update.content?.text ?? update.text ?? "";
        }
        if (text) onSse({ type: "text", delta: text });
      } else if (kind === "agent_thought_chunk") {
        let text = "";
        if (typeof update.content === "string") {
          text = update.content;
        } else if (Array.isArray(update.content)) {
          text = update.content.map((c) => c?.text || c?.content?.text || "").join("");
        } else {
          text = update.content?.text ?? update.text ?? "";
        }
        if (text) onSse({ type: "thinking", delta: text });
      } else if (kind === "tool_call") {
        const id = update.toolCallId || `tc_${Date.now()}`;
        const rawName = update.title || update.name || "tool";
        const cleanName = rawName.replace(/^mcp__visionops__|^visionops[.:/]/i, "");
        seenToolCalls.set(id, cleanName);
        onSse({
          type: "tool_call",
          id,
          name: cleanName,
          input: update.rawInput || {},
          status: "calling",
        });
      } else if (kind === "tool_call_update") {
        const id = update.toolCallId;
        const status = update.status;
        if (status === "completed" || status === "failed") {
          const name = seenToolCalls.get(id) || update.title || "tool";
          let output = update.rawOutput;
          if (output === undefined && Array.isArray(update.content)) {
            const firstText = update.content.find((c) => c?.content?.text || c?.text);
            const rawStr = firstText?.content?.text || firstText?.text;
            if (rawStr) {
              try {
                output = JSON.parse(rawStr);
              } catch {
                output = rawStr;
              }
            }
          }
          onSse({
            type: "tool_result",
            id,
            name,
            output: output ?? { status },
            status: status === "failed" ? "error" : "completed",
          });
        }
      }
    };

    try {
      await this.request("session/prompt", {
        sessionId: this.acpSessionId,
        prompt: [{ type: "text", text: fullText }],
      });
    } finally {
      this.activeListener = null;
    }
  }

  cancel() {
    if (this.acpSessionId) {
      this.notify("session/cancel", { sessionId: this.acpSessionId });
    }
  }

  kill() {
    try {
      if (this.rl) this.rl.close();
    } catch {}
    try {
      if (this.proc && !this.proc.killed) this.proc.kill();
    } catch {}
    this.proc = null;
    this.acpSessionId = null;
  }
}

export class AcpDriverManager {
  constructor({ projectRoot, workspaceCwd, pythonApiUrl, systemPrompt, decisionChecks }) {
    this.projectRoot = projectRoot;
    this.workspaceCwd = workspaceCwd;
    this.pythonApiUrl = pythonApiUrl;
    this.systemPrompt = systemPrompt;
    this.decisionChecks = decisionChecks;
    this.sessions = new Map();
  }

  getOrCreate(sessionId, provider = "antigravity") {
    const key = `${provider}:${sessionId}`;
    let client = this.sessions.get(key);
    if (client) return client;

    let command;
    let args;
    if (provider === "antigravity") {
      command = findAgyBinary();
      if (!command) {
        throw new Error(
          "Antigravity CLI (agy) is not installed. Install agy or switch provider to Pi (BYOK) in Settings."
        );
      }
      args = ["acp", "--stdio", "--dangerously-skip-permissions"];
    } else {
      throw new Error(`Unsupported ACP provider: ${provider}`);
    }

    const mcpServers = [resolveVisionOpsMcpServer(this.projectRoot, this.pythonApiUrl, sessionId)];
    client = new AcpSessionClient({
      command,
      args,
      cwd: this.workspaceCwd,
      mcpServers,
      systemPrompt: this.systemPrompt,
      decisionChecks: this.decisionChecks,
    });
    this.sessions.set(key, client);
    return client;
  }

  reset(sessionId) {
    for (const [key, client] of this.sessions.entries()) {
      if (key.endsWith(`:${sessionId}`)) {
        client.kill();
        this.sessions.delete(key);
      }
    }
  }

  shutdownAll() {
    for (const client of this.sessions.values()) {
      client.kill();
    }
    this.sessions.clear();
  }
}
