import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { randomBytes } from "node:crypto";
import { mkdir, rm, symlink } from "node:fs/promises";
import { join } from "node:path";
import test from "node:test";
import { PiAgentRuntime } from "../src/agent-runtime.js";
import type { JsonObject } from "../src/protocol.js";
import { AgentSandbox } from "../src/sandbox-agent.js";
import { SandboxEndpointSession, type SandboxEndpointRequest } from "../src/sandbox-operations.js";
import { LazySandboxTerminalOperations, SandboxTerminalExecutionError } from "../src/sandbox-terminal.js";
import { fixture } from "./fixtures/no-spin.js";

test("agent endpoint uses SDK exec for commands and chunked binary files without terminal credentials", async t => {
  const { config, peer, root } = await fixture(t, () => assert.fail("no model needed"));
  const workspace = join(root, "storage/.pyromind-agent/chat");
  await mkdir(workspace, { recursive: true });
  const runtime = new PiAgentRuntime(peer);
  t.after(() => rm(root, { recursive: true, force: true }));
  let interrupted = false;
  const calls: string[] = [];
  t.mock.method(peer, "request", async (method: string, params: JsonObject) => {
    calls.push(method);
    if (method === "sandbox.ensure") return {
      sandbox_type: "agent", base_url: "https://example.invalid", sandbox_id: "sb-1",
      workspace_path: workspace, storage_path: join(root, "storage"), idle_pause_seconds: 600,
    };
    assert.equal(method, "sandbox.exec");
    assert.equal(params.sandbox_id, "sb-1");
    assert.equal(params.cwd, workspace);
    assert.equal(params.track, undefined);
    if (interrupted) return {};
    const result = spawnSync("/bin/bash", ["-c", String(params.command)], {
      cwd: workspace, env: { PATH: process.env.PATH, ...params.env as Record<string, string> },
    });
    if (result.error) throw result.error;
    for (const bytes of [result.stdout, result.stderr]) {
      for (let i = 0; i < bytes.length; i += 16384) {
        assert.deepEqual(await runtime.handle("sandbox.output", {
          execution_id: params.execution_id, data: bytes.subarray(i, i + 16384).toString("base64"),
        }), { accepted: true });
      }
    }
    return { exit_code: result.status };
  });
  await runtime.handle("start", { ...config, terminal_environment: { MODE: "test" } });
  assert.deepEqual(calls, []);
  let now = 0;
  t.mock.method(performance, "now", () => now);
  const path = "public_data/a 'quoted'/file.bin";
  const content = randomBytes(65537).toString("base64");
  await runtime.handle("execution.write", { path, content });
  assert.deepEqual(calls, ["sandbox.ensure", "sandbox.exec", "sandbox.exec"]);
  now = 600_000;
  assert.deepEqual(await runtime.handle("execution.read", { path, limit: 65537 }), { content });
  assert.deepEqual(calls.slice(3), ["sandbox.ensure", "sandbox.exec"]);
  await assert.rejects(runtime.handle("execution.read", { path, limit: 65536 }), /size limit/);
  const read = (path: string) => runtime.handle("execution.read", { path, limit: 32 });
  calls.length = 0;
  await assert.rejects(read("public_data/a 'quoted'/new.txt"), { code: "ENOENT" });
  assert.deepEqual(calls, ["sandbox.exec"]);
  await assert.rejects(read(path + "/child"), /sandbox read failed/);
  await symlink("missing-target", join(workspace, "public_data/dangling"));
  await assert.rejects(read("public_data/dangling"), /sandbox read failed/);
  await runtime.handle("execution.write", { path, content: "" });
  assert.deepEqual(await runtime.handle("execution.read", { path, limit: 1 }), { content: "" });
  const run = await runtime.handle("execution.run", {
    id: "run", command: 'printf "%s" "$MODE"; printf err >&2; exit 7',
  }) as JsonObject;
  assert.equal(run.rc, 7);
  assert.equal(run.stdout, "testerr");

  interrupted = true;
  calls.length = 0;
  await assert.rejects(runtime.handle("execution.write", { path: "public_data/workflowPLAN.json", content }), /unconfirmed/);
  assert.deepEqual(calls, ["sandbox.exec"]);
});

test("concurrent agent executions route chunks by ID and never replay an interrupted command", async () => {
  const requests: SandboxEndpointRequest[] = [];
  const calls: string[] = [];
  const started = Promise.withResolvers<string>();
  const abort = new AbortController();
  const agent = new AgentSandbox({
    async request(method, params, signal) {
      calls.push(method);
      if (method === "sandbox.cancel") {
        assert.equal(params.execution_id, await started.promise);
        return {};
      }
      if (params.command === "wait") {
        started.resolve(String(params.execution_id));
        return new Promise((_, reject) => signal?.addEventListener("abort", () => reject(signal.reason)));
      }
      agent.output({ execution_id: await started.promise, data: "YQ==" });
      agent.output({ execution_id: params.execution_id, data: "Yg==" });
      return { exit_code: 0 };
    },
  });
  const endpoints = new SandboxEndpointSession(async request => {
    requests.push(request);
    return { agent, sandboxId: "sb-1", baseUrl: "https://example.invalid", workspacePath: "/workspace/chat", storagePath: "/workspace" };
  });
  const a = new LazySandboxTerminalOperations(endpoints);
  const b = new LazySandboxTerminalOperations(endpoints);
  let first = "", second = "";
  await assert.rejects(a.exec("测".repeat(44000), ".", { onData() {} }), /128 KiB/);
  await assert.rejects(a.exec("unpack", ".", { timeout: 3601, onData() {} }), error =>
    error instanceof SandboxTerminalExecutionError && !error.execution.started &&
    error.execution.error_code === "invalid_timeout");
  const pending = a.exec("wait", ".", { signal: abort.signal, onData: bytes => { first += bytes; } });
  await b.exec("echo", ".", { onData: bytes => { second += bytes; } });
  abort.abort();
  await assert.rejects(pending, error => error instanceof SandboxTerminalExecutionError &&
    error.execution.started && !error.execution.stopped && error.execution.error_code === "aborted");
  assert.equal(first, "a");
  assert.equal(second, "b");
  const execution_id = await started.promise;
  assert.throws(() => agent.output({ execution_id, data: "Yw==" }), /unexpected/);
  await endpoints.resolve();
  assert.deepEqual(requests, [{ refresh: false }, { refresh: true, replace: true, replaceSandboxId: "sb-1" }]);
  assert.deepEqual(calls, ["sandbox.exec", "sandbox.exec", "sandbox.cancel"]);
});

test("agent execution errors distinguish command deadlines from missing acknowledgements", async t => {
  const timer = t.mock.method(AbortSignal, "timeout");
  for (const code of ["execution_timeout", "connection_lost", "execution_unconfirmed", "rpc_deadline",
    "stale_sandbox_endpoint", "preparation_failed"]) {
    const requests: SandboxEndpointRequest[] = [];
    const commands: string[] = [];
    const deadline = new AbortController();
    if (code === "rpc_deadline") timer.mock.mockImplementationOnce(() => deadline.signal);
    const agent = new AgentSandbox({
      async request(method, params, signal): Promise<JsonObject> {
        if (method === "sandbox.cancel") return { cancelled: true };
        assert.equal(method, "sandbox.exec");
        commands.push(String(params.command));
        if (params.command === "inspect") return { exit_code: 0 };
        if (code === "rpc_deadline") {
          deadline.abort();
          signal?.throwIfAborted();
        }
        if (code === "execution_unconfirmed") return {};
        throw Object.assign(new Error("private gateway payload"), { code });
      },
    });
    const endpoints = new SandboxEndpointSession(async request => {
      requests.push(request);
      return { agent, sandboxId: "sb-1", baseUrl: "https://example.invalid", workspacePath: "/workspace/chat", storagePath: "/workspace" };
    });
    const terminal = new LazySandboxTerminalOperations(endpoints);
    const run = (command: string) => terminal.exec(command, ".", { onData() {}, timeout: 60 });
    const beforeLaunch = code === "stale_sandbox_endpoint" || code === "preparation_failed";
    await assert.rejects(run("long-job"), error => {
      assert.ok(error instanceof SandboxTerminalExecutionError);
      assert.equal(error.execution.error_code, code === "rpc_deadline" ? "execution_unconfirmed" : code);
      assert.equal(error.execution.sandbox_id, "sb-1");
      assert.match(error.message, /^sandbox_id=sb-1 execution_id=/);
      assert.equal(error.execution.started, !beforeLaunch);
      assert.equal(error.execution.stopped, beforeLaunch);
      assert.doesNotMatch(error.message, /private gateway payload/);
      if (code === "execution_timeout") assert.match(error.message, /60s.*may still be running/);
      if (code === "rpc_deadline") assert.match(error.message, /RPC deadline.*Do not replay/);
      return true;
    });
    await run("inspect");
    assert.deepEqual(commands, ["long-job", "inspect"]);
    const expected: SandboxEndpointRequest[] = [{ refresh: false }];
    if (code !== "execution_timeout") expected.push({ refresh: true });
    assert.deepEqual(requests, expected);
  }
});

test("an explicit handshake rejection identifies the sandbox without replaying", async () => {
  let calls = 0;
  const agent = new AgentSandbox({
    async request() {
      calls++;
      return { error_code: "preparation_failed", connection_reason: "handshake",
        channel: "rift", elapsed_ms: 12, output_bytes: 0, message: "hidden-secret" };
    },
  });
  const endpoints = new SandboxEndpointSession(async () => ({
    agent, sandboxId: "sb-test", baseUrl: "https://example.invalid", workspacePath: "/workspace", storagePath: "/workspace",
  }));
  const terminal = new LazySandboxTerminalOperations(endpoints);
  await assert.rejects(terminal.exec("run", ".", { onData() {} }), error => {
    assert.ok(error instanceof SandboxTerminalExecutionError);
    assert.match(error.message, /^sandbox_id=sb-test .*\n.*握手失败.*命令未启动/);
    assert.doesNotMatch(error.message, /hidden-secret/);
    assert.equal(error.execution.started, false);
    assert.equal(error.execution.stopped, true);
    assert.equal(error.execution.phase, "connecting");
    return true;
  });
  assert.equal(calls, 1);
});

test("idle agent rechecks are shared and finish before short command deadlines begin", async t => {
  let now = 0;
  t.mock.method(performance, "now", () => now);
  const timer = t.mock.method(AbortSignal, "timeout");
  const requests: SandboxEndpointRequest[] = [];
  const resume = Promise.withResolvers<void>();
  const resuming = Promise.withResolvers<void>();
  const agent = new AgentSandbox({
    async request(method, params) {
      assert.equal(method, "sandbox.exec");
      assert.equal(params.timeout, 1);
      return { exit_code: 0 };
    },
  });
  const endpoints = new SandboxEndpointSession(async request => {
    requests.push(request);
    if (requests.length === 2) {
      resuming.resolve();
      await resume.promise;
    }
    return { agent, sandboxId: "sb-1", baseUrl: "https://example.invalid", workspacePath: "/workspace/chat",
      storagePath: "/workspace", idlePauseSeconds: requests.length < 3 ? 600 : 0 };
  });
  const run = () => new LazySandboxTerminalOperations(endpoints).exec("pwd", ".", { timeout: 1, onData() {} });
  await endpoints.resolve();
  now += 600_000;
  const both = Promise.all([run(), run()]);
  await resuming.promise;
  assert.equal(timer.mock.callCount(), 0);
  now += 610_000;
  resume.resolve();
  await both;
  assert.equal(timer.mock.callCount(), 2);
  assert.deepEqual(requests, [{ refresh: false }, { refresh: false }]);

  await run();
  now += 600_000;
  await run();
  assert.equal(requests.length, 3);
});

test("agent sandbox provisioning errors are not retried", async () => {
  let attempts = 0;
  const terminal = new LazySandboxTerminalOperations(new SandboxEndpointSession(async () => {
    if (++attempts > 1) throw Object.assign(new Error("retried"), { code: "fixed_actor_unavailable" });
    throw Object.assign(new Error("unsupported cluster"), { code: "agent_sandbox_unavailable" });
  }));
  await assert.rejects(terminal.exec("pwd", ".", { onData() {} }),
    error => error instanceof SandboxTerminalExecutionError && error.execution.error_code === "agent_sandbox_unavailable");
  assert.equal(attempts, 1);
});

test("a tracked terminal reports the original scan after a disconnect", async () => {
  const { createTerminalTool } = await import("../src/terminal-tool.js");
  const ids: string[] = [];
  const agent = new AgentSandbox({
    async request(method, params) {
      assert.equal(method, "sandbox.exec");
      assert.equal(params.track, true);
      ids.push(String(params.execution_id));
      return { error_code: "connection_lost", pid: 177, progress: "checked 42000 errors 0" };
    },
  });
  const endpoints = new SandboxEndpointSession(async () => ({
    agent, sandboxId: "sb-1", baseUrl: "https://example.invalid", workspacePath: "/workspace/chat", storagePath: "/workspace",
  }));
  const terminal = createTerminalTool(".", { operations: new LazySandboxTerminalOperations(endpoints) });
  const result = await terminal.execute("scan", { command: "python scan.py" });
  const directory = "/workspace/chat/.agent_tmp/terminal/" + ids[0];
  assert.equal(ids.length, 1);
  assert.equal(result.details.execution?.remote_run_dir, directory);
  assert.match(JSON.stringify(result.content), /PID 177.*checked 42000/);
  assert.ok(JSON.stringify(result.content).includes(directory + "/status.json"));
});

test("a returned command timeout keeps the sandbox and never replays the command", async () => {
  const { createTerminalTool } = await import("../src/terminal-tool.js");
  const order: string[] = [];
  let id = "old";
  const agent = new AgentSandbox({
    async request(method, params) {
      assert.equal(method, "sandbox.exec");
      assert.equal(params.timeout, 55);
      assert.equal(params.track, undefined);
      order.push("exec:" + params.sandbox_id);
      if (params.command === "python prepare.py") return { error_code: "execution_timeout" };
      return { exit_code: 0 };
    },
  });
  const endpoints = new SandboxEndpointSession(async request => {
    if (request.replace) {
      assert.equal(request.replaceSandboxId, "old");
      id = "new";
    }
    order.push("attach:" + id);
    return { agent, sandboxId: id, baseUrl: "https://example.invalid", workspacePath: "/workspace/chat", storagePath: "/workspace" };
  });
  const tool = createTerminalTool(".", {
    operations: new LazySandboxTerminalOperations(endpoints),
    environmentProvider: async () => {
      order.push("sdk:" + id);
      return { PYROMIND_API_KEY: "fake" };
    },
  });
  const first = await tool.execute("first", { command: "python prepare.py", timeout: 55 });
  assert.equal(first.details.timedOut, true);
  assert.equal(first.details.error_code, "execution_timeout");
  assert.equal(first.details.execution?.stopped, false);
  assert.equal(first.details.resultCategory, "failure");
  assert.match(JSON.stringify(first.content), /55s/);
  const second = await tool.execute("second", { command: "python check.py", timeout: 55 });
  assert.equal(second.details.resultCategory, "success");
  assert.deepEqual(order, ["attach:old", "sdk:old", "exec:old", "sdk:old", "exec:old"]);
});
