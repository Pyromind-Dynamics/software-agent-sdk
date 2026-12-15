import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtemp, readdir, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { runActorCommand } from "../src/sandbox-actor.js";

import {
  createSandboxFileOperations,
  FallbackSandboxFileClient,
  SandboxEndpointSession,
  SandboxFileClient,
  SandboxFileError,
  type SandboxEndpointRequest,
} from "../src/sandbox-operations.js";
import { LazySandboxTerminalOperations, SandboxTerminalExecutionError } from "../src/sandbox-terminal.js";

const endpoint = {
  baseUrl: "http://router.example/proxy/",
  actorTarget: "dev/alice", sandboxId: "dev/alice",
  workspacePath: "/workspace/.pyromind-agent/chat", storagePath: "/workspace",
};

function runState(run_id: string, status = "running", stdout = Buffer.alloc(0), offset = stdout.length) {
  return Response.json({
    run_id, status, exit_code: status === "failed" ? 7 : 0,
    stdout: stdout.toString("base64"), stdout_offset: offset,
    stderr: "", stderr_offset: 0, stdout_truncated: false, stderr_truncated: false,
  });
}

function actorUrl(input: RequestInfo | URL, init?: RequestInit): URL {
  const url = new URL(String(input));
  assert.equal(url.origin, "http://router.example");
  assert.equal(new Headers(init?.headers).get("ate-target-actor"), endpoint.actorTarget);
  assert.equal(new Headers(init?.headers).has("authorization"), false);
  assert.equal(init?.redirect, "error");
  return url;
}

test("large execution context is staged privately while each exec stays below the request limit", async (t) => {
  const env = { PYROMIND_PROJECT_EXECUTIONS: "任务'\"$()".repeat(12_000) };
  const argv = ["/bin/bash", "-c", "printf done"];
  const commands: string[][] = [];
  let staged: unknown;
  let stagedPath = "";
  t.mock.method(globalThis, "fetch", async (input: URL, init: RequestInit) => {
    const url = actorUrl(input, init);
    if (url.pathname === "/proxy/files") {
      assert.equal(init.method, "PUT");
      stagedPath = url.searchParams.get("path")!;
      staged = JSON.parse(Buffer.from(init.body as Uint8Array).toString());
      return new Response(null, {status: 204});
    }
    assert.equal(Buffer.byteLength(String(init.body)) < 64 * 1024, true);
    const request = JSON.parse(String(init.body));
    commands.push(request.command);
    return runState(request.run_id, "succeeded",
      Buffer.from(request.command[0] === "python3" ? "done" : ""));
  });
  const output: Buffer[] = [];
  const result = await runActorCommand(endpoint, argv, endpoint.workspacePath, {
    env, timeout: 20, onData: chunk => output.push(chunk),
  });
  assert.equal(result.exitCode, 0);
  assert.deepEqual(staged, {argv, env});
  assert.match(stagedPath, /\/\.actor-exec-[\w-]+\/request\.json$/);
  assert.deepEqual(commands[0], ["mkdir", "-m", "700", "--", stagedPath.slice(0, -13)]);
  assert.equal(commands.filter(command => command[0] === "python3").length, 1);
  assert.equal(commands[1].at(-1), stagedPath);
  assert.match(commands[1][2], /os\.execvpe/);
  assert.deepEqual(commands.slice(2), [["rm", "-f", "--", stagedPath], ["rmdir", "--", stagedPath.slice(0, -13)]]);
  assert.equal(Buffer.concat(output).toString(), "done");
});

test("failed context upload cleans staged files and never launches the original command", async (t) => {
  const commands: string[][] = [];
  t.mock.method(globalThis, "fetch", async (input: URL, init: RequestInit) => {
    const url = actorUrl(input, init);
    if (url.pathname === "/proxy/files") return new Response(null, {status: 413});
    const request = JSON.parse(String(init.body));
    commands.push(request.command);
    return runState(request.run_id, "succeeded");
  });
  await assert.rejects(runActorCommand(endpoint, ["/bin/bash", "-c", "submit"], endpoint.workspacePath, {
    env: {CONTEXT: "x".repeat(70_000)}, onData() {},
  }), /HTTP 413/);
  assert.deepEqual(commands.map(command => command[0]), ["mkdir", "rm", "rmdir"]);
});

test("staged launcher actually executes with the complete Unicode environment and removes its files", async (t) => {
  const cwd = await mkdtemp(join(tmpdir(), "actor-context-"));
  const value = "测试'\"$()".repeat(8000);
  t.mock.method(globalThis, "fetch", async (input: URL, init: RequestInit) => {
    const url = actorUrl(input, init);
    if (url.pathname === "/proxy/files") {
      await writeFile(url.searchParams.get("path")!, Buffer.from(init.body as Uint8Array));
      return new Response(null, {status: 204});
    }
    assert.ok(Buffer.byteLength(String(init.body)) < 64 * 1024);
    const request = JSON.parse(String(init.body));
    const result = spawnSync(request.command[0], request.command.slice(1), {cwd: request.cwd});
    assert.ifError(result.error);
    return Response.json({run_id: request.run_id, status: result.status === 0 ? "succeeded" : "failed",
      exit_code: result.status, stdout: result.stdout.toString("base64"), stdout_offset: result.stdout.length,
      stderr: result.stderr.toString("base64"), stderr_offset: result.stderr.length});
  });
  try {
    const output: Buffer[] = [];
    const result = await runActorCommand(endpoint, ["python3", "-c", "import os; print(os.environ['TEST_CONTEXT'], end='')"], cwd, {
      env: {TEST_CONTEXT: value}, timeout: 20, onData: chunk => output.push(chunk),
    });
    assert.equal(result.exitCode, 0);
    assert.equal(Buffer.concat(output).toString(), value);
    assert.deepEqual(await readdir(cwd), []);
  } finally {
    await rm(cwd, {recursive: true, force: true});
  }
});

test("terminal passes SDK env as data, reads all final pages and preserves nonzero exit", async (t) => {
  const page = Buffer.alloc(64 * 1024, "a");
  let id = "";
  t.mock.method(globalThis, "fetch", async (input: URL, init: RequestInit) => {
    const url = actorUrl(input, init);
    if (url.pathname === "/proxy/exec") {
      assert.equal(init.method, "POST");
      const request = JSON.parse(String(init.body));
      assert.deepEqual(request.command, ["/usr/bin/env", "PYROMIND_API_KEY=key with ' quotes", "/bin/bash", "-c", "run"]);
      assert.equal(request.cwd, endpoint.workspacePath + "/public_data/project");
      assert.equal(request.timeout_seconds, 20);
      id = request.run_id;
      return runState(id, "failed", page);
    }
    assert.equal(url.pathname, "/proxy/exec/" + id);
    assert.equal(url.searchParams.get("stdout_offset"), String(page.length));
    assert.equal(url.searchParams.get("stderr_offset"), "0");
    return runState(id, "failed", Buffer.from("tail"), page.length + 4);
  });
  const output: Buffer[] = [];
  const terminal = new LazySandboxTerminalOperations(new SandboxEndpointSession(async () => endpoint));
  const result = await terminal.exec("run", "public_data/project", {
    env: { PYROMIND_API_KEY: "key with ' quotes" }, timeout: 20, onData: (chunk) => output.push(chunk),
  });
  assert.deepEqual(Buffer.concat(output), Buffer.concat([page, Buffer.from("tail")]));
  assert.equal(result.exitCode, 7);
  assert.equal(result.execution.execution_id, id);
  assert.equal(result.execution.stopped, true);
});

test("oversized timeout explains seconds before any Actor command is sent", async (t) => {
  const fetch = t.mock.method(globalThis, "fetch", async () => assert.fail("unexpected request"));
  const terminal = new LazySandboxTerminalOperations(new SandboxEndpointSession(async () => endpoint));
  await assert.rejects(terminal.exec("run", ".", { timeout: 120_000, onData() {} }),
    /not started.*120000 seconds.*300-second default.*3600 seconds/);
  assert.equal(fetch.mock.callCount(), 0);
});

test("aborting an Actor command confirms remote cancellation using the same run ID", async (t) => {
  const controller = new AbortController();
  const routes: string[] = [];
  let id = "";
  t.mock.method(globalThis, "fetch", async (input: URL, init: RequestInit) => {
    const url = actorUrl(input, init);
    routes.push(url.pathname);
    if (url.pathname === "/proxy/readyz") return new Response(null);
    if (url.pathname === "/proxy/exec") {
      id = JSON.parse(String(init.body)).run_id;
      controller.abort();
      return runState(id);
    }
    return runState(id, url.pathname.endsWith("/cancel") ? "running" : "canceled");
  });
  const terminal = new LazySandboxTerminalOperations(new SandboxEndpointSession(async () => endpoint));
  await assert.rejects(terminal.exec("sleep 30", ".", { signal: controller.signal, onData() {} }),
    (error: unknown) => error instanceof SandboxTerminalExecutionError &&
      error.execution.error_code === "aborted" && error.execution.stopped);
  assert.deepEqual(routes, ["/proxy/exec", "/proxy/exec/" + id + "/cancel", "/proxy/exec/" + id]);
});

test("workflow plan files use the Actor file API, creating missing parents and preserving bytes", async (t) => {
  const path = endpoint.workspacePath + "/public_data/lane/public_data/workflowPLAN.json";
  const bytes = Buffer.from('{"plan":"测试"}');
  const requests: string[] = [];
  t.mock.method(globalThis, "fetch", async (input: URL, init: RequestInit) => {
    const url = actorUrl(input, init);
    requests.push((init.method ?? "GET") + " " + url.pathname);
    if (url.pathname === "/proxy/readyz") return new Response(null);
    if (url.pathname === "/proxy/exec") {
      const request = JSON.parse(String(init.body));
      assert.deepEqual(request.command, ["mkdir", "-p", "--", endpoint.workspacePath + "/public_data/lane/public_data"]);
      return runState(request.run_id, "succeeded");
    }
    assert.equal(url.searchParams.get("path"), path);
    if (init.method === "PUT") {
      assert.deepEqual(Buffer.from(init.body as Uint8Array), bytes);
      return new Response(null, { status: requests.length === 1 ? 404 : 204 });
    }
    return new Response(bytes);
  });
  const endpoints = new SandboxEndpointSession(async () => endpoint);
  const unexpected = async (): Promise<never> => { throw new Error("unexpected platform terminal fallback"); };
  const files = new FallbackSandboxFileClient(new SandboxFileClient(endpoints),
    { read: unexpected, access: unexpected, write: unexpected }, { endpoints });
  await files.write(path, bytes);
  assert.deepEqual(await files.read(path), bytes);
  assert.deepEqual(requests, ["PUT /proxy/files", "POST /proxy/exec", "PUT /proxy/files", "GET /proxy/files"]);
});

test("Actor file reads retry the current endpoint before refreshing it", async (t) => {
  for (const failures of [1, 2]) {
    let requests = 0;
    const fetch = t.mock.method(globalThis, "fetch", async (input: URL, init: RequestInit) => {
      assert.equal(actorUrl(input, init).pathname, "/proxy/files");
      if (requests++ < failures) throw new TypeError("fetch failed");
      return new Response("recovered");
    });
    const resolves: SandboxEndpointRequest[] = [];
    const endpoints = new SandboxEndpointSession(async (request) => {
      resolves.push(request);
      return endpoint;
    });
    assert.equal((await new SandboxFileClient(endpoints).read("/workspace/file")).toString(), "recovered");
    assert.equal(requests, failures + 1);
    assert.deepEqual(resolves, failures === 1 ? [{ refresh: false }] : [{ refresh: false }, { refresh: true }]);
    fetch.mock.restore();
  }
});

test("Actor file failures retain their transport cause without disclosing the file query", async (t) => {
  let requests = 0;
  t.mock.method(globalThis, "fetch", async () => {
    requests++;
    throw new TypeError("fetch failed", {
      cause: Object.assign(new Error("socket reset"), { code: "ECONNRESET" }),
    });
  });
  const client = new SandboxFileClient(new SandboxEndpointSession(async () => endpoint));
  await assert.rejects(client.read("/workspace/private?token=sensitive"), (error: unknown) => {
    assert.ok(error instanceof SandboxFileError);
    assert.equal(error.status, undefined);
    assert.match(error.message, /GET \/proxy\/files -> fetch failed <- socket reset \[ECONNRESET\]/);
    assert.match(error.message, /retried with a refreshed sandbox endpoint/);
    assert.doesNotMatch(error.message, /private|sensitive|router\.example|dev\/alice/);
    return true;
  });
  assert.equal(requests, 3);
});

test("Actor PUT recovery confirms committed bytes and retries partial writes with the same payload", async (t) => {
  const bytes = Buffer.from("测试\n\0payload");
  for (const committed of [true, false]) {
    let persisted = Buffer.alloc(0);
    let puts = 0;
    let reads = 0;
    const fetch = t.mock.method(globalThis, "fetch", async (input: URL, init: RequestInit) => {
      assert.equal(actorUrl(input, init).pathname, "/proxy/files");
      if (init.method === "PUT") {
        puts++;
        const body = Buffer.from(init.body as Uint8Array);
        assert.deepEqual(body, bytes);
        persisted = puts === 1 && !committed ? body.subarray(0, 2) : body;
        if (puts === 1) throw new TypeError("fetch failed");
        return new Response(null, { status: 204 });
      }
      reads++;
      return new Response(persisted);
    });
    const client = new SandboxFileClient(new SandboxEndpointSession(async () => endpoint));
    await client.write("/workspace/file", bytes);
    assert.deepEqual(persisted, bytes);
    assert.equal(puts, committed ? 1 : 2);
    assert.equal(reads, 1);
    fetch.mock.restore();
  }
});

test("Actor plan fallback preserves host validation and verifies the written bytes", async (t) => {
  const path = endpoint.workspacePath + "/public_data/workflowPLAN.json";
  const intended = '{"阶段":"训练完成"}';
  let puts = 0;
  let persisted = Buffer.from("{}");
  let writes = 0;
  let reads = 0;
  t.mock.method(globalThis, "fetch", async (input: URL, init: RequestInit) => {
    const url = actorUrl(input, init);
    assert.equal(url.pathname, "/proxy/files");
    assert.equal(url.searchParams.get("path"), path);
    if (init.method === "PUT") {
      puts++;
      assert.equal(Buffer.from(init.body as Uint8Array).toString(), intended);
      throw new TypeError("fetch failed");
    }
    return new Response(persisted);
  });
  const endpoints = new SandboxEndpointSession(async () => endpoint);
  const files = new FallbackSandboxFileClient(new SandboxFileClient(endpoints), {
    read: async (target) => { assert.equal(target, path); reads++; return persisted; },
    access: async () => {},
    write: async (target, content) => {
      assert.equal(target, path);
      writes++;
      persisted = Buffer.from(content);
    },
  }, { endpoints });
  const operations = createSandboxFileOperations(files, undefined, undefined, async (content) => {
    if (content !== intended) throw new Error("plan rejected");
  });
  await assert.rejects(operations.write.writeFile(path, "{}"), /plan rejected/);
  assert.equal(puts, 0);
  assert.equal(writes, 0);
  await operations.write.writeFile(path, intended);
  assert.equal(puts, 3);
  assert.equal(writes, 1);
  assert.equal(reads, 1);
  assert.equal(persisted.toString(), intended);
});

test("Actor file permission errors and cancellation do not retry or fall back", async (t) => {
  for (const status of [401, 403, 404]) {
    let requests = 0;
    const fetch = t.mock.method(globalThis, "fetch", async () => {
      requests++;
      return new Response(null, { status });
    });
    const endpoints = new SandboxEndpointSession(async () => endpoint);
    const unexpected = async (): Promise<never> => { throw new Error("unexpected terminal fallback"); };
    const files = new FallbackSandboxFileClient(new SandboxFileClient(endpoints),
      { read: unexpected, access: unexpected, write: unexpected }, { endpoints });
    await assert.rejects(files.read("/workspace/file"), (error: unknown) =>
      error instanceof SandboxFileError && error.status === status);
    assert.equal(requests, 1);
    fetch.mock.restore();
  }
  const controller = new AbortController();
  let requests = 0;
  t.mock.method(globalThis, "fetch", async () => {
    requests++;
    controller.abort();
    throw new TypeError("fetch failed");
  });
  const endpoints = new SandboxEndpointSession(async () => endpoint);
  const unexpected = async (): Promise<never> => { throw new Error("unexpected terminal fallback"); };
  const files = new FallbackSandboxFileClient(new SandboxFileClient(endpoints),
    { read: unexpected, access: unexpected, write: unexpected }, { endpoints });
  await assert.rejects(files.write("/workspace/file", "content", controller.signal), /aborted/);
  assert.equal(requests, 1);
});

test("an unavailable fixed Actor fails this call and resolves again on the next one", async () => {
  let requests = 0;
  const terminal = new LazySandboxTerminalOperations(new SandboxEndpointSession(async () => {
    if (++requests === 1) throw Object.assign(new Error("Actor is not ready"), { code: "fixed_actor_unavailable" });
    return endpoint;
  }));
  await assert.rejects(terminal.exec("echo hello", ".", { onData() {} }),
    (error: unknown) => error instanceof SandboxTerminalExecutionError &&
      error.execution.error_code === "fixed_actor_unavailable" && !error.execution.started);
  assert.equal(requests, 1);
  assert.deepEqual(await terminal.endpoint(), endpoint);
  assert.equal(requests, 2);
});

test("a lost Actor launch response is recovered by run ID without a second launch", async (t) => {
  let id = "";
  let launches = 0;
  let polls = 0;
  t.mock.method(globalThis, "fetch", async (input: URL, init: RequestInit) => {
    const url = actorUrl(input, init);
    if (url.pathname === "/proxy/readyz") return new Response(null);
    if (init.method === "POST") {
      launches++;
      id = JSON.parse(String(init.body)).run_id;
      throw new TypeError("fetch failed");
    }
    assert.equal(url.pathname, "/proxy/exec/" + id);
    if (++polls === 1) return new Response(null, { status: 404 });
    if (polls === 2) throw new TypeError("fetch failed");
    return runState(id, "succeeded");
  });
  const terminal = new LazySandboxTerminalOperations(new SandboxEndpointSession(async () => endpoint));
  const result = await terminal.exec("echo one", ".", { onData() {} });
  assert.equal(result.exitCode, 0);
  assert.equal(launches, 1);
  assert.equal(polls, 3);
});

test("Actor launch retries connection failures with one run ID and no readiness probes", async (t) => {
  let attempts = 0;
  let launches = 0;
  const ids = new Set<string>();
  t.mock.method(globalThis, "fetch", async (input: URL, init: RequestInit) => {
    const url = actorUrl(input, init);
    assert.equal(url.pathname, "/proxy/exec");
    const id = JSON.parse(String(init.body)).run_id;
    ids.add(id);
    if (++attempts < 4) {
      throw new TypeError("fetch failed", { cause: { code: "ECONNREFUSED" } });
    }
    launches++;
    return runState(id, "succeeded");
  });
  const terminal = new LazySandboxTerminalOperations(new SandboxEndpointSession(async () => endpoint));
  assert.equal((await terminal.exec("echo one", ".", { onData() {} })).exitCode, 0);
  assert.equal(attempts, 4);
  assert.equal(launches, 1);
  assert.equal(ids.size, 1);
});

test("polling survives repeated outages without replaying output or the command", async (t) => {
  let id = "";
  let launches = 0;
  let polls = 0;
  t.mock.method(globalThis, "fetch", async (input: URL, init: RequestInit) => {
    const url = actorUrl(input, init);
    if (url.pathname === "/proxy/readyz") return new Response(null);
    if (url.pathname === "/proxy/exec") {
      launches++;
      id = JSON.parse(String(init.body)).run_id;
      return runState(id, "running", Buffer.from("first"));
    }
    assert.equal(url.pathname, "/proxy/exec/" + id);
    assert.equal(url.searchParams.get("stdout_offset"), "5");
    assert.equal(url.searchParams.get("stderr_offset"), "0");
    polls++;
    if (polls === 1) throw new TypeError("fetch failed");
    if (polls === 2) return new Response(null, { status: 502 });
    if (polls === 3) return new Response(null, { status: 429 });
    if (polls === 4) return new Response(new ReadableStream({
      start(controller) { controller.error(new TypeError("terminated")); },
    }));
    return runState(id, "succeeded", Buffer.from("last"), 9);
  });
  const terminal = new LazySandboxTerminalOperations(new SandboxEndpointSession(async () => endpoint));
  const output: Buffer[] = [];
  const result = await terminal.exec("run", ".", { onData: (chunk) => output.push(chunk) });
  assert.equal(result.exitCode, 0);
  assert.equal(Buffer.concat(output).toString(), "firstlast");
  assert.equal(launches, 1);
  assert.equal(polls, 5);
});

test("cancellation interrupts Actor recovery before any command is launched", async (t) => {
  const controller = new AbortController();
  let requests = 0;
  t.mock.method(globalThis, "fetch", async (input: URL, init: RequestInit) => {
    assert.equal(actorUrl(input, init).pathname, "/proxy/exec");
    requests++;
    setImmediate(() => controller.abort());
    throw new TypeError("fetch failed", { cause: { code: "ECONNREFUSED" } });
  });
  const terminal = new LazySandboxTerminalOperations(new SandboxEndpointSession(async () => endpoint));
  await assert.rejects(terminal.exec("run", ".", { signal: controller.signal, onData() {} }),
    (error: unknown) => error instanceof SandboxTerminalExecutionError &&
      error.execution.error_code === "aborted" && !error.execution.started && error.execution.stopped);
  assert.equal(requests, 1);
});

test("a rejected Actor launch fails without retrying or canceling a run", async (t) => {
  for (const status of [401, 403, 404]) {
    let requests = 0;
    const fetch = t.mock.method(globalThis, "fetch", async (input: URL, init: RequestInit) => {
      assert.equal(actorUrl(input, init).pathname, "/proxy/exec");
      requests++;
      return new Response(null, { status });
    });
    const terminal = new LazySandboxTerminalOperations(new SandboxEndpointSession(async () => endpoint));
    await assert.rejects(terminal.exec("run", ".", { onData() {} }),
      (error: unknown) => error instanceof SandboxTerminalExecutionError &&
        !error.execution.started && error.execution.stopped);
    assert.equal(requests, 1);
    fetch.mock.restore();
  }
});

test("authorization failures during launch recovery fail immediately without claiming rejection", async (t) => {
  for (const status of [401, 403]) {
    let id = "";
    const routes: string[] = [];
    const fetch = t.mock.method(globalThis, "fetch", async (input: URL, init: RequestInit) => {
      const url = actorUrl(input, init);
      routes.push(url.pathname);
      if (init.method === "POST") {
        id = JSON.parse(String(init.body)).run_id;
        throw new TypeError("fetch failed");
      }
      return new Response(null, { status });
    });
    const terminal = new LazySandboxTerminalOperations(new SandboxEndpointSession(async () => endpoint));
    await assert.rejects(terminal.exec("run", ".", { onData() {} }), (error: unknown) => {
      assert.ok(error instanceof SandboxTerminalExecutionError);
      assert.match(error.message, new RegExp(`HTTP ${status}`));
      assert.equal(error.execution.started, true);
      assert.equal(error.execution.stopped, false);
      return true;
    });
    assert.deepEqual(routes, ["/proxy/exec", "/proxy/exec/" + id]);
    fetch.mock.restore();
  }
});

test("a run missing after its first receipt fails without registration retries", async (t) => {
  let id = "";
  const routes: string[] = [];
  t.mock.method(globalThis, "fetch", async (input: URL, init: RequestInit) => {
    const url = actorUrl(input, init);
    routes.push(url.pathname);
    if (url.pathname === "/proxy/exec") {
      id = JSON.parse(String(init.body)).run_id;
      return runState(id);
    }
    return url.pathname.endsWith("/cancel") ? runState(id, "canceled") : new Response(null, { status: 404 });
  });
  const terminal = new LazySandboxTerminalOperations(new SandboxEndpointSession(async () => endpoint));
  await assert.rejects(terminal.exec("run", ".", { onData() {} }), (error: unknown) => {
    assert.ok(error instanceof SandboxTerminalExecutionError);
    assert.match(error.message, /HTTP 404/);
    assert.equal(error.execution.error_code, "actor_execution_failed");
    return true;
  });
  assert.deepEqual(routes, ["/proxy/exec", "/proxy/exec/" + id, "/proxy/exec/" + id + "/cancel"]);
});

test("a persistent Actor outage exhausts recovery without starting a command", async (t) => {
  const timeout = AbortSignal.timeout.bind(AbortSignal);
  t.mock.method(AbortSignal, "timeout", (ms: number) => timeout(ms === 30_000 ? 30 : ms));
  let requests = 0;
  t.mock.method(globalThis, "fetch", async (input: URL, init: RequestInit) => {
    assert.equal(actorUrl(input, init).pathname, "/proxy/exec");
    requests++;
    throw new TypeError("fetch failed", { cause: { code: "ECONNREFUSED" } });
  });
  const terminal = new LazySandboxTerminalOperations(new SandboxEndpointSession(async () => endpoint));
  await assert.rejects(terminal.exec("run", ".", { onData() {} }),
    (error: unknown) => error instanceof SandboxTerminalExecutionError &&
      !error.execution.started && error.execution.stopped);
  assert.equal(requests, 1);
});

test("an uncertain launch is canceled when its run cannot be recovered", async (t) => {
  const timeout = AbortSignal.timeout.bind(AbortSignal);
  t.mock.method(AbortSignal, "timeout", (ms: number) => timeout(ms === 30_000 ? 30 : ms));
  let id = "";
  const routes: string[] = [];
  t.mock.method(globalThis, "fetch", async (input: URL, init: RequestInit) => {
    const url = actorUrl(input, init);
    routes.push(url.pathname);
    if (url.pathname === "/proxy/readyz") return new Response(null);
    if (url.pathname === "/proxy/exec") {
      id = JSON.parse(String(init.body)).run_id;
      return new Response(null, { status: 408 });
    }
    return url.pathname.endsWith("/cancel") ? runState(id, "canceled") : new Response(null, { status: 404 });
  });
  const terminal = new LazySandboxTerminalOperations(new SandboxEndpointSession(async () => endpoint));
  await assert.rejects(terminal.exec("run", ".", { onData() {} }),
    (error: unknown) => error instanceof SandboxTerminalExecutionError &&
      error.execution.error_code === "actor_start_unconfirmed" &&
      /startup is unconfirmed/.test(error.message) && error.execution.started && error.execution.stopped);
  assert.deepEqual(routes, ["/proxy/exec", "/proxy/exec/" + id, "/proxy/exec/" + id + "/cancel"]);
});

test("unconfirmed launch recovery also stops at the command deadline", async (t) => {
  const timeout = AbortSignal.timeout.bind(AbortSignal);
  t.mock.method(AbortSignal, "timeout", (ms: number) => timeout(ms === 6_000 ? 10 : ms));
  let launches = 0;
  t.mock.method(globalThis, "fetch", async (input: URL, init: RequestInit) => {
    const url = actorUrl(input, init);
    if (url.pathname === "/proxy/exec") {
      launches++;
      throw new TypeError("fetch failed");
    }
    return new Response(null, { status: 404 });
  });
  const terminal = new LazySandboxTerminalOperations(new SandboxEndpointSession(async () => endpoint));
  await assert.rejects(terminal.exec("run", ".", { timeout: 1, onData() {} }), (error: unknown) =>
    error instanceof SandboxTerminalExecutionError &&
    error.execution.error_code === "actor_start_unconfirmed" && !error.execution.stopped);
  assert.equal(launches, 1);
});
