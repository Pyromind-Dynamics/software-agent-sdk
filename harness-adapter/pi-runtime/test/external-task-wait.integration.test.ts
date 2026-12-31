import assert from "node:assert/strict";
import { rm } from "node:fs/promises";
import type { ServerResponse } from "node:http";
import test, { type TestContext } from "node:test";
import type { AgentSession } from "@earendil-works/pi-coding-agent";
import { PiAgentRuntime } from "../src/agent-runtime.js";
import type { JsonObject } from "../src/protocol.js";
import { eventually, fixture, frame, text } from "./fixtures/no-spin.js";

function commands(response: ServerResponse, ...values: (string | JsonObject)[]): void {
  response.writeHead(200, { "content-type": "text/event-stream" });
  frame(response, { role: "assistant", tool_calls: values.map((command, index) => ({
    index, id: `terminal-${index}`, type: "function",
    function: typeof command === "string"
      ? { name: "terminal", arguments: JSON.stringify({ command }) }
      : { name: "record_plan_task", arguments: JSON.stringify(command) },
  })) });
  frame(response, {}, "tool_calls");
  response.end("data: [DONE]\n\n");
}

async function setup(t: TestContext, respond: (count: number, response: ServerResponse) => void,
  enabled = true, dialogue?: "project" | "preparation") {
  t.mock.method(process, "exit", () => undefined);
  let count = 0;
  const f = await fixture(t, (_body, response) => respond(++count, response));
  const state = { pending: false, owner: "main", queries: [] as string[], executed: [] as string[],
    updates: [] as JsonObject[] };
  t.mock.method(f.peer, "request", async (method: string, params: JsonObject) => {
    if (method === "tool.execute") {
      assert.equal(params.tool_name, "record_plan_task");
      state.updates.push(params.arguments as JsonObject);
      return { is_error: false, content: [{ type: "text", text: "Recorded." }], details: params.arguments };
    }
    assert.equal(method, "external_task.waiting");
    const runId = String(params.run_id);
    state.queries.push(runId);
    return { task_ids: state.pending && runId === state.owner ? ["task-1"] : [] };
  });
  const runtime = new PiAgentRuntime(f.peer);
  t.after(async () => {
    await runtime.handle("close", {});
    await new Promise<void>(resolve => setImmediate(resolve));
    await rm(f.root, { recursive: true, force: true });
  });
  await runtime.handle("start", {
    ...f.config, await_external_tasks: enabled, tool_allowlist: ["terminal"],
    ...(dialogue === "project" && {
      tool_allowlist: ["terminal", "record_plan_task"],
      tools: [{ name: "record_plan_task", description: "Record progress.", input_schema: { type: "object" } }],
    }),
    queue_user_messages: dialogue === "project", project_dialogue: dialogue === "project",
    preparation_dialogue: dialogue === "preparation",
  });
  const session = (runtime as unknown as { session: AgentSession }).session;
  const terminal = session.agent.state.tools.find(tool => tool.name === "terminal")!;
  t.mock.method(terminal, "execute", async (_id: string, args: { command: string }) => {
    state.executed.push(args.command);
    if (args.command === "submit-sdk") state.pending = true;
    return { content: [{ type: "text" as const, text: "SDK task receipt persisted" }], details: {} };
  });
  const run = async (runId: string) => {
    await runtime.handle("prompt", { run_id: runId, content: [{ type: "text", text: "Continue." }] });
    await eventually(() => f.events.some(e => e.kind === "run.finished" && e.runId === runId));
  };
  return { ...f, runtime, session, state, run };
}

test("native wait ends after SDK submission, blocks a same-batch sleep, and callback resumes", { timeout: 15_000 }, async t => {
  const f = await setup(t, (count, response) => {
    if (count === 1) commands(response, "submit-sdk", "sleep 240");
    else if (count === 2) commands(response, "inspect-result");
    else text(response, "Result verified.");
  });
  assert.equal(f.session.agent.state.tools.find(tool => tool.name === "terminal")!.executionMode, "sequential");
  await f.run("main");
  assert.equal(f.requests.length, 1);
  assert.deepEqual(f.state.executed, ["submit-sdk"]);
  assert.equal((f.events.find(e => e.kind === "run.finished")!.payload.outcome as JsonObject).status, "completed");
  assert.equal(f.events.some(e => e.kind === "execution.policy.updated"), false);
  assert.equal((f.runtime as unknown as { executionSuspended: boolean }).executionSuspended, false);
  assert.equal(f.session.messages.filter(message => message.role === "toolResult").length, 2);
  f.state.pending = false;
  await f.runtime.handle("notify", {
    run_id: "task-1:succeeded", content: "Platform task succeeded.",
    details: { task_id: "task-1", run_id: "main" },
  });
  await eventually(() => f.events.filter(e => e.kind === "run.finished").length === 2);
  assert.equal(f.requests.length, 3);
  assert.deepEqual(f.state.executed, ["submit-sdk", "inspect-result"]);
});

for (const mode of ["progress", "other", "completed", "queued"] as const) {
  test(`pending submission permits only progress on the open plan attempt: ${mode}`, { timeout: 15_000 }, async t => {
    const opened = { task_id: "train", attempt: 1, plan_sequence: 3, business_status: "in_progress" };
    const update = { ...opened, decision: "Independent check submitted.", evidence_paths: ["public_data/probe.json"],
      ...(mode === "other" && { task_id: "eval" }), ...(mode === "completed" && { business_status: "completed" }) };
    const f = await setup(t, async (count, response) => {
      if (count === 1) return commands(response, opened);
      if (count > 2) return text(response, "Callback handled.");
      // Acceptance arrives while the next tool batch is being generated.
      if (mode === "queued") {
        await f.runtime.handle("notify", {
          run_id: "terminal", content: "Already succeeded.", details: { task_id: "task-1", run_id: "main" },
        });
      } else f.state.pending = true;
      commands(response, update, "resubmit");
    }, true, "project");
    await f.run("main");
    if (mode === "queued") await eventually(() => f.events.filter(e => e.kind === "run.finished").length === 2);
    assert.deepEqual(f.state.updates, mode === "progress" ? [opened, update] : [opened]);
    assert.deepEqual(f.state.executed, []);
    if (mode === "queued") assert.match(JSON.stringify(f.requests[2]), /Already succeeded/);
    else assert.equal(f.requests.length, 2);
  });
}

test("Prepare can reconcile an uncertain Init but cannot poll once registered", { timeout: 15_000 }, async t => {
  const f = await setup(t, (count, response) => {
    if (count === 1) commands(response, "submit-init");
    else if (count === 2) commands(response, "check-original-receipt");
    else if (count === 3) {
      // Registration can arrive while the next model response is in flight.
      f.state.pending = true;
      commands(response, "poll-task");
    } else if (count === 4) commands(response, "read-result");
    else if (count === 5) text(response, "Result verified.");
    else text(response, '{"continue":false,"next_action":""}');
  }, true, "preparation");
  await f.run("main");
  assert.equal(f.requests.length, 3);
  assert.deepEqual(f.state.executed, ["submit-init", "check-original-receipt"]);
  f.state.pending = false;
  await f.runtime.handle("notify", {
    run_id: "task-1:succeeded", content: "Init complete.",
    details: { task_id: "task-1", run_id: "main" },
  });
  await eventually(() => f.events.filter(e => e.kind === "run.finished").length === 2);
  assert.deepEqual(f.state.executed, ["submit-init", "check-original-receipt", "read-result"]);
  assert.match(JSON.stringify(f.requests[3]), /Init complete/);
});

test("a terminal callback queued before the submit tool returns owns the continuation", { timeout: 15_000 }, async t => {
  const f = await setup(t, (count, response) => {
    if (count === 1) commands(response, "submit-sdk");
    else text(response, "Callback handled.");
  });
  const terminal = f.session.agent.state.tools.find(tool => tool.name === "terminal")!;
  t.mock.method(terminal, "execute", async () => {
    await f.runtime.handle("notify", {
      run_id: "early-terminal", content: "Already succeeded.",
      details: { task_id: "task-1", run_id: "main" },
    });
    return { content: [{ type: "text" as const, text: "Task receipt and registration complete" }], details: {} };
  });
  await f.run("main");
  await eventually(() => f.events.filter(e => e.kind === "run.finished").length === 2);
  assert.equal(f.requests.length, 2);
  assert.match(JSON.stringify(f.requests[1]), /Already succeeded/);
  assert.ok(f.events.filter(e => e.kind === "run.finished")
    .every(e => (e.payload.outcome as JsonObject).status === "completed"));
});

test("a project task callback leaves the origin free to deliver another node", { timeout: 15_000 }, async t => {
  const f = await setup(t, (count, response) => {
    if (count === 1) commands(response, "submit-train");
    else if (count === 2) commands(response, "deliver-init");
    else text(response, count === 3 ? "Init report delivered." : "Training callback handled.");
  });
  const terminal = f.session.agent.state.tools.find(tool => tool.name === "terminal")!;
  t.mock.method(terminal, "execute", async (_id: string, args: { command: string }) => {
    f.state.executed.push(args.command);
    if (args.command === "submit-train") {
      await f.runtime.handle("notify", {
        run_id: "train-terminal", content: "Training succeeded.",
        details: { task_id: "training-1", run_id: "main", blocks_origin_turn: false },
      });
    }
    return { content: [{ type: "text" as const, text: "Operation complete" }], details: {} };
  });
  await f.run("main");
  await eventually(() => f.events.filter(e => e.kind === "run.finished").length === 2);
  assert.deepEqual(f.state.executed, ["submit-train", "deliver-init"]);
  assert.match(JSON.stringify(f.requests[3]), /Training succeeded/);
});

test("queued user progress requests bypass the wait without losing the user turn", { timeout: 15_000 }, async t => {
  const f = await setup(t, (count, response) => {
    if (count === 1) commands(response, "submit-sdk");
    else if (count === 2) commands(response, "inspect-progress");
    else text(response, "Still running.");
  });
  const terminal = f.session.agent.state.tools.find(tool => tool.name === "terminal")!;
  t.mock.method(terminal, "execute", async (_id: string, args: { command: string }) => {
    f.state.executed.push(args.command);
    if (args.command === "submit-sdk") {
      f.state.pending = true;
      await f.runtime.handle("steer", { run_id: "user-progress", content: [{ type: "text", text: "Show progress." }] });
    }
    return { content: [{ type: "text" as const, text: "Progress available" }], details: {} };
  });
  await f.run("main");
  assert.deepEqual(f.state.executed, ["submit-sdk", "inspect-progress"]);
  assert.equal(f.requests.length, 3);
  assert.match(JSON.stringify(f.requests[1]), /Show progress/);
});

test("steering while a submission is being generated still delivers the user request", { timeout: 15_000 }, async t => {
  const f = await setup(t, async (count, response) => {
    if (count === 1) {
      await f.runtime.handle("steer", { run_id: "progress", content: [{ type: "text", text: "Show progress." }] });
      commands(response, "submit-sdk");
    } else if (count === 2) commands(response, "inspect-progress");
    else text(response, "Running.");
  });
  await f.run("main");
  assert.deepEqual(f.state.executed, ["submit-sdk", "inspect-progress"]);
  assert.match(JSON.stringify(f.requests[1]), /Show progress/);
});

for (const mode of ["steer", "queued", "immediate"] as const) {
  test(`${mode} allows the user to act without bypassing a later Init wait`, { timeout: 15_000 }, async t => {
    const f = await setup(t, async (count, response) => {
      if (count === 1) {
        await f.runtime.handle(mode === "steer" ? "steer" : "prompt", {
          run_id: "user-init", immediate: mode === "immediate",
          content: [{ type: "text", text: "Run Init." }],
        });
        text(response, "Ready.");
      } else if (count === 2) commands(response, "submit-sdk", "poll-task");
      else text(response, "Done.");
    }, true, mode === "steer" ? "preparation" : "project");
    await f.run("main");
    assert.match(JSON.stringify(f.requests[1]), /Run Init/);
    assert.deepEqual(f.state.executed, ["submit-sdk"]);
    assert.equal(f.requests.length, 2);
  });
}

test("immediate project guidance overtakes follow-ups and skips unstarted tools from the old decision", { timeout: 15_000 }, async t => {
  const f = await setup(t, (count, response) => {
    if (count === 1) commands(response, "check-config", "submit-with-old-config");
    else text(response, "Processed.");
  }, true, "project");
  const content = [{ type: "text", text: "Use corrected configuration." }];
  const terminal = f.session.agent.state.tools.find(tool => tool.name === "terminal")!;
  t.mock.method(terminal, "execute", async (_id: string, args: { command: string }) => {
    f.state.executed.push(args.command);
    await f.runtime.handle("prompt", { run_id: "ordinary", content });
    await f.runtime.handle("prompt", { run_id: "urgent", immediate: true, content });
    assert.ok(!f.events.some(e => e.payload.command_id === "urgent"));
    return { content: [{ type: "text" as const, text: "Checked." }], details: {} };
  });
  await f.run("main");
  assert.deepEqual(f.state.executed, ["check-config"]);
  assert.match(JSON.stringify(f.requests[1]), /Use corrected configuration/);
  const received = () => f.events.filter(e => e.kind === "message.started" && e.payload.role === "user")
    .map(e => e.payload.command_id);
  assert.deepEqual(received(), ["main", "urgent", "ordinary"]);
  assert.deepEqual(f.events.filter(e => e.payload.command_id === "urgent").map(e => e.payload.message_id),
    ["immediate:urgent", "immediate:urgent"]);
  await f.runtime.handle("prompt", { run_id: "idle", immediate: true, content });
  await eventually(() => f.events.some(e => e.kind === "run.finished" && e.runId === "idle"));
  assert.deepEqual(received(), ["main", "urgent", "ordinary", "idle"]);
});

test("without the opt-in native tool continuations never query external waits", { timeout: 15_000 }, async t => {
  const f = await setup(t, (count, response) => {
    if (count === 1) commands(response, "submit-sdk");
    else text(response, "Submitted.");
  }, false);
  await f.run("main");
  assert.equal(f.requests.length, 2);
  assert.deepEqual(f.state.queries, []);
});

test("the wait boundary preserves native policy blocks and finish-turn decisions", { timeout: 15_000 }, async t => {
  const f = await setup(t, (count, response) => {
    if (count === 1) commands(response, "blocked-by-policy");
    else text(response, "Existing policy preserved.");
  }, false);
  const before = f.session.agent.beforeToolCall;
  const finish = f.session.agent.finishTurn;
  let beforeCalls = 0, finishCalls = 0;
  f.session.agent.beforeToolCall = async (call, signal) => {
    await before?.(call, signal);
    beforeCalls++;
    return { block: true, reason: "Existing policy", terminate: true };
  };
  f.session.agent.finishTurn = async (turn, signal) => {
    await finish?.(turn, signal);
    return ++finishCalls === 1 ? { action: "continue" } : undefined;
  };
  (f.runtime as unknown as { installExternalTaskWaitBoundary(session: AgentSession): void })
    .installExternalTaskWaitBoundary(f.session);
  await f.run("main");
  assert.equal(beforeCalls, 1);
  assert.equal(finishCalls, 2);
  assert.equal(f.state.queries.length, 2);
  assert.deepEqual(f.state.executed, []);
  assert.match(JSON.stringify(f.session.messages), /Existing policy/);
});

for (const mode of ["pending", "queued", "during-read", "other", "live"] as const) {
  test(`Studio status during registration: ${mode}`, { timeout: 15_000 }, async t => {
    t.mock.method(process, "exit", () => undefined);
    let queries = 0;
    let registered = false;
    const f = await fixture(t, (_body, response) => {
      if (f.requests.length > 1) return text(response, "Handled.");
      // Registration can win the race while the model generates a status call.
      registered = mode !== "live";
      response.writeHead(200, { "content-type": "text/event-stream" });
      frame(response, { role: "assistant", tool_calls: [{
        index: 0, id: "status-1", type: "function",
        function: { name: "studio_task_status", arguments: '{"studio_task_id":"3788"}' },
      }] });
      frame(response, {}, "tool_calls");
      response.end("data: [DONE]\n\n");
    });
    t.mock.method(f.peer, "request", async (method: string, params: JsonObject) => {
      if (method === "external_task.waiting") {
        if (mode === "during-read" && registered && params.run_id === "main") {
          registered = false;
          await notify();
        }
        return { task_ids: registered && params.run_id === "main" ? [mode === "other" ? "other-id" : "3788"] : [] };
      }
      assert.equal(method, "tool.execute");
      assert.equal(params.tool_name, "studio_task_status");
      queries++;
      return { is_error: false, details: { status: "Running" }, content: [{ type: "text", text: "Running" }] };
    });
    const runtime = new PiAgentRuntime(f.peer);
    t.after(async () => {
      await runtime.handle("close", {});
      await new Promise<void>(resolve => setImmediate(resolve));
      await rm(f.root, { recursive: true, force: true });
    });
    const names = ["sdk_query", "studio_task_status"];
    await runtime.handle("start", { ...f.config, await_external_tasks: true, tool_catalog: "focused",
      tool_allowlist: names, tools: names.map(name => ({
        name, description: name, input_schema: { type: "object", properties: { studio_task_id: { type: "string" } } },
      })) });
    const session = (runtime as unknown as { session: AgentSession }).session;
    const notify = () => runtime.handle("notify", { run_id: "3788:succeeded", content: "Callback delivered.",
      details: { task_id: "3788", run_id: "main" } });
    if (mode === "queued") {
      const before = session.agent.beforeToolCall;
      session.agent.beforeToolCall = async (call, signal) => {
        await notify();
        return before?.(call, signal);
      };
    }
    await runtime.handle("prompt", { run_id: "main", content: [{ type: "text", text: "Continue." }] });
    await eventually(() => f.events.some(e => e.kind === "run.finished" && e.runId === "main"));
    const result = session.messages.find(m => m.role === "toolResult");
    assert.ok(result?.role === "toolResult" && !result.isError);
    assert.equal(f.events.some(e => e.kind === "tool.failed"), false);
    assert.equal(queries, mode === "live" ? 1 : 0);
    if (mode === "live") return;
    const details = result.details as { status: string; data: { queried: boolean; task_id?: string } };
    const hasCallback = mode === "queued" || mode === "during-read";
    assert.equal(details.status, hasCallback ? "callback_queued" : "waiting_for_callback");
    assert.equal(details.data.queried, false);
    assert.equal(details.data.task_id, mode === "other" ? undefined : "3788");
    assert.doesNotMatch(JSON.stringify(result), /other-id/);
    if (!hasCallback) assert.equal(f.requests.length, 1);
    if (mode === "pending") { registered = false; await notify(); }
    if (mode !== "other") {
      await eventually(() => f.events.filter(e => e.kind === "run.finished").length === 2);
      assert.equal(f.requests.length, 2);
      assert.match(JSON.stringify(f.requests[1]), /Callback delivered/);
    }
  });
}

test("a real scheduler wait starts one incremental summary and a new turn cancels it", { timeout: 20000 }, async t => {
  let background: ServerResponse | undefined;
  const f = await setup(t, (count, response) => {
    if (count === 1) commands(response, "submit-sdk");
    else if (count === 2) background = response;
    else text(response, count === 3 ? "Result noted." : '{"continue":false,"next_action":""}');
  }, true, "project");
  for (let i = 0; i < 4; i++) {
    f.session.sessionManager.appendMessage({ role: "user", content: "closed requirement " + i, timestamp: Date.now() });
  }
  const keep = f.session.settingsManager.getCompactionKeepRecentTokens(f.session.model);
  f.session.sessionManager.appendMessage({ role: "user", content: "kept tail".padEnd(keep * 4), timestamp: Date.now() });
  t.mock.method(f.session, "getContextUsage", () => ({ tokens: 85000, contextWindow: 128000, percent: 66 }));
  await f.run("main");
  await eventually(() => !!background);
  assert.match(JSON.stringify(f.requests[1]), /closed requirement 0/);
  assert.doesNotMatch(JSON.stringify(f.requests[1]), /kept tail|SDK task receipt persisted/);
  assert.deepEqual(f.state.executed, ["submit-sdk"]);
  f.state.pending = false;
  await f.runtime.handle("notify", { run_id: "callback", content: "Finished", details: { task_id: "task-1", run_id: "main" } });
  await eventually(() => background!.destroyed && f.events.filter(e => e.kind === "run.finished").length === 2);
  assert.deepEqual(f.state.executed, ["submit-sdk"]);
  assert.match(JSON.stringify(f.requests[2]), /Finished/);
});
