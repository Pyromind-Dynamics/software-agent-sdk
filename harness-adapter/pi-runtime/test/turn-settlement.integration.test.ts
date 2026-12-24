import assert from "node:assert/strict";
import { rm } from "node:fs/promises";
import test, { type TestContext } from "node:test";
import type { AgentSession } from "@earendil-works/pi-coding-agent";
import { PiAgentRuntime, notificationSettled } from "../src/agent-runtime.js";
import type { JsonObject } from "../src/protocol.js";
import { eventually, fixture, frame, text } from "./fixtures/no-spin.js";

async function verifyPlanHandoff(t: TestContext, source: "prompt" | "notify", iteration = false) {
  const tool = iteration ? "set_iteration_plan" : "set_preparation_plan";
  t.mock.method(process, "exit", () => undefined);
  let submissions = 0;
  const f = await fixture(t, (_body, response) => {
    if (f.requests.length > 2) return text(response, '{"continue":false,"next_action":""}');
    response.writeHead(200, { "content-type": "text/event-stream" });
    frame(response, { role: "assistant", tool_calls: [{
      index: 0, id: `plan-${submissions}`, type: "function",
      function: { name: tool, arguments: JSON.stringify({ start_execution: !iteration }) },
    }] });
    frame(response, {}, "tool_calls");
    response.end("data: [DONE]\n\n");
  });
  t.mock.method(f.peer, "request", async (method: string, params: JsonObject) => {
    if (method === "preparation.version") return submissions;
    assert.equal(method, "tool.execute");
    assert.equal(params.tool_name, tool);
    const details = ++submissions === 1
      ? { message: "Correct an invalid field." }
      : { phase: "ready", revision: 1, approval_required: true };
    return { is_error: submissions === 1, details, content: [{ type: "text", text: JSON.stringify(details) }] };
  });
  const runtime = new PiAgentRuntime(f.peer);
  t.after(async () => {
    await runtime.handle("close", {});
    await new Promise<void>(resolve => setImmediate(resolve));
    await rm(f.root, { recursive: true, force: true });
  });
  await runtime.handle("start", {
    ...f.config, preparation_dialogue: !iteration, project_dialogue: iteration, tool_allowlist: [tool],
    tools: [{ name: tool, description: "Submit a plan", input_schema: {
      type: "object", properties: { start_execution: { type: "boolean" } },
    } }],
  });
  const notification = {
    run_id: "callback:preparation-evidence:init:succeeded", content: "Baseline ready.",
    details: { task_id: "preparation-evidence:init" }, resume_interrupted: true,
  };
  await runtime.handle(source, source === "notify" ? notification : {
    run_id: "prepare", content: [{ type: "text", text: "Start the project." }],
  });
  await eventually(() => f.events.some(e => e.kind === "run.finished"));
  if (source === "notify") {
    assert.deepEqual(await runtime.handle("notify", notification),
      { accepted: true, duplicate: true, completed: true, settled_status: "completed" });
  }
  assert.equal(submissions, 2);
  assert.equal(f.requests.length, 2, "no tool continuation or completion review while awaiting plan confirmation");
  assert.equal(f.events.filter(e => e.kind === "tool.completed").length, 1);
  assert.equal(f.events.filter(e => e.kind === "tool.failed").length, 1);
  assert.deepEqual(f.events.find(e => e.kind === "run.finished")?.payload.outcome,
    { status: "completed", stop_reason: "toolUse" });
  assert.equal(await runtime.handle("session.has_pending_work", {}), false);
}

for (const source of ["prompt", "notify"] as const) {
  test(`preparation ${source} stops at a saved draft after a rejected submission`,
    { timeout: 15_000 }, t => verifyPlanHandoff(t, source));
  test(`iteration ${source} stops only after a successful save requiring confirmation`,
    { timeout: 15_000 }, t => verifyPlanHandoff(t, source, true));
}

async function setup(t: TestContext, submit = false) {
  t.mock.method(process, "exit", () => undefined);
  const state = { handedOff: false, queries: [] as JsonObject[] };
  const f = await fixture(t, (body, response) => {
    if (body.messages[0]?.content?.includes("Review whether")) {
      text(response, JSON.stringify({ continue: false, next_action: "" }));
    } else if (submit && !state.handedOff) {
      response.writeHead(200, { "content-type": "text/event-stream" });
      frame(response, { role: "assistant", tool_calls: [{
        index: 0, id: "submit", type: "function",
        function: { name: "terminal", arguments: JSON.stringify({ command: "submit" }) },
      }] });
      frame(response, {}, "tool_calls");
      response.end("data: [DONE]\n\n");
    } else text(response, "Task submitted. Waiting for its callback.");
  });
  t.mock.method(f.peer, "request", async (method: string, params: JsonObject) => {
    if (method === "external_task.waiting") return { task_ids: [] };
    assert.equal(method, "execution.can_settle_turn");
    state.queries.push(params);
    return { can_settle: state.handedOff };
  });
  const runtime = new PiAgentRuntime(f.peer);
  t.after(async () => {
    await runtime.handle("close", {});
    await new Promise<void>(resolve => setImmediate(resolve));
    await rm(f.root, { recursive: true, force: true });
  });
  await runtime.handle("start", {
    ...f.config, turn_settlement_enabled: true, await_external_tasks: true,
    queue_user_messages: true, project_dialogue: true, tool_allowlist: ["terminal"],
  });
  const session = (runtime as unknown as { session: AgentSession }).session;
  const terminal = session.agent.state.tools.find(tool => tool.name === "terminal")!;
  t.mock.method(terminal, "execute", async () => {
    state.handedOff = true;
    return { content: [{ type: "text" as const, text: '{"task_id":"training-1","status":"Pending"}' }], details: {} };
  });
  return { ...f, runtime, session, state };
}

test("a project submission keeps its final reply and skips the model completion review", { timeout: 15_000 }, async t => {
  const f = await setup(t, true);
  await f.runtime.handle("prompt", { run_id: "user-submit", content: [{ type: "text", text: "Submit training." }] });
  await eventually(() => f.events.some(e => e.kind === "run.finished"));
  assert.equal(f.requests.length, 2);
  assert.ok(f.state.queries.some(q => q.run_id === "user-submit"));
  assert.equal(await f.runtime.handle("session.has_pending_work", {}), false);
});

for (const handedOff of [true, false]) {
  test(`an interrupted project-start ${handedOff ? "settles without a model call after a later handoff" : "still resumes when its work has not been submitted"}`, { timeout: 15_000 }, async t => {
    const f = await setup(t);
    f.state.handedOff = handedOff;
    const runId = "callback:project-start:project:succeeded";
    const details = { notification_run_id: runId, task_id: "project-start:project", resume_interrupted: true };
    f.session.sessionManager.appendCustomEntry("pyromind.notification", {
      runId, message: { content: "Start approved project.", details },
    });
    f.session.sessionManager.appendCustomMessageEntry("pyromind.external_task", "Start approved project.", false, details);
    (f.runtime as unknown as { notificationIds: Set<string> }).notificationIds.add(runId);
    await f.runtime.handle("notify", {
      run_id: runId, content: "Start approved project.", resume_interrupted: true, details,
    });
    await eventually(() => notificationSettled(f.session.sessionManager.getBranch(), runId) === "completed");
    assert.equal(f.requests.length, handedOff ? 0 : 2);
    assert.ok(f.state.queries.some(q => q.task_id === "project-start:project"));
    assert.equal(await f.runtime.handle("session.has_pending_work", {}), false);
    assert.deepEqual(await f.runtime.handle("notify", {
      run_id: runId, content: "Start approved project.", resume_interrupted: true, details,
    }), { accepted: true, duplicate: true, completed: true, settled_status: "completed" });
  });
}

test("report handoff sends only evidence tools to the model and the next user turn restores tools",
  { timeout: 20_000 }, async t => {
    t.mock.method(process, "exit", () => undefined);
    const f = await fixture(t, (body, response) => text(response,
      body.messages[0]?.content?.includes("Review whether") ? '{"continue":false,"next_action":""}' : "Report ready."));
    const runtime = new PiAgentRuntime(f.peer);
    t.after(async () => {
      await runtime.handle("close", {});
      await new Promise<void>(resolve => setImmediate(resolve));
      await rm(f.root, { recursive: true, force: true });
    });
    await runtime.handle("start", { ...f.config, project_dialogue: true,
      tool_allowlist: ["read", "terminal", "write", "edit"] });
    await runtime.handle("notify", { run_id: "callback:report-handoff:v1:succeeded",
      content: "Show only the registered report.", details: { kind: "report_handoff", task_id: "report-handoff:v1" } });
    await eventually(() => f.events.some(e => e.kind === "run.finished"));
    const names = (request: any) => request.tools.map((tool: any) => tool.function.name);
    assert.deepEqual(names(f.requests[0]), ["read"]);
    const offset = f.requests.length;
    await runtime.handle("prompt", { run_id: "user", content: [{ type: "text", text: "Check my data" }] });
    await eventually(() => f.events.filter(e => e.kind === "run.finished").length === 2);
    assert.deepEqual(new Set(names(f.requests[offset])), new Set(["read", "terminal", "write", "edit"]));
  });

test("the model sees only preflight on request and only the plan writer on the next turn",
  { timeout: 20_000 }, async t => {
    t.mock.method(process, "exit", () => undefined);
    const f = await fixture(t, (body, response) => text(response,
      body.messages[0]?.content?.includes("Review whether") ? '{"continue":false,"next_action":""}' : "Done."));
    t.mock.method(f.peer, "request", async (method: string) => {
      if (method === "preparation.version") return 7;
      if (method === "execution.can_settle_turn") return true;
      throw new Error(method);
    });
    const runtime = new PiAgentRuntime(f.peer);
    t.after(async () => {
      await runtime.handle("close", {});
      await new Promise<void>(resolve => setImmediate(resolve));
      await rm(f.root, { recursive: true, force: true });
    });
    const tools = ["plan_validate", "set_preparation_plan"];
    await runtime.handle("start", { ...f.config, preparation_dialogue: true, tool_allowlist: tools,
      tools: tools.map(name => ({ name, description: name, input_schema: { type: "object", properties: {} } })) });
    for (const [index, prompt] of ["仅预检计划", "保存计划"].entries()) {
      const offset = f.requests.length;
      await runtime.handle("prompt", { run_id: "turn-" + index, content: [{ type: "text", text: prompt }] });
      await eventually(() => f.events.filter(e => e.kind === "run.finished").length === index + 1);
      assert.deepEqual(f.requests[offset].tools.map((t: any) => t.function.name), [tools[index]]);
    }
  });

for (const handled of [true, false]) {
  test(`queued preparation evidence checks whether Init already activated the project: ${handled}`, async t => {
    const f = await setup(t);
    f.state.handedOff = handled;
    const taskId = "preparation-evidence:baseline";
    const runId = "callback:" + taskId + ":succeeded";
    await f.runtime.handle("notify", { run_id: runId, content: "Verified Init", resume_interrupted: true,
      details: { kind: "preparation_evidence", task_id: taskId } });
    await eventually(() => notificationSettled(f.session.sessionManager.getBranch(), runId) === "completed");
    assert.equal(f.requests.length, handled ? 0 : 2);
    assert.ok(f.state.queries.some(q => q.task_id === taskId));
  });
}

for (const scenario of ["waiting", "ended", "independent", "user"] as const) {
  test(`a recorded training submission ends only a confirmed scheduler handoff: ${scenario}`, async t => {
    t.mock.method(process, "exit", () => undefined);
    const f = await fixture(t, (_body, response) => {
      if (f.requests.length > 1) return text(response, "Acknowledged.");
      response.writeHead(200, { "content-type": "text/event-stream" });
      frame(response, { role: "assistant", tool_calls: [{ index: 0, id: "record", type: "function",
        function: { name: "record_plan_task", arguments: "{}" } }] });
      frame(response, {}, "tool_calls");
      response.end("data: [DONE]\n\n");
    });
    t.mock.method(f.peer, "request", async (method: string) => {
      if (method === "external_task.waiting") return { task_ids: [] };
      if (method === "execution.can_settle_turn") return { can_settle: scenario !== "ended" };
      assert.equal(method, "tool.execute");
      return { is_error: false, content: [{ type: "text", text: "Recorded" }],
        details: { await_training_callback: scenario !== "independent" } };
    });
    const runtime = new PiAgentRuntime(f.peer);
    t.after(async () => {
      await runtime.handle("close", {});
      await new Promise<void>(resolve => setImmediate(resolve));
      await rm(f.root, { recursive: true, force: true });
    });
    await runtime.handle("start", { ...f.config, project_dialogue: true, turn_settlement_enabled: true,
      await_external_tasks: true, tool_allowlist: ["record_plan_task"],
      tools: [{name:"record_plan_task",description:"Record a task",input_schema:{type:"object",properties:{}}}] });
    if (scenario === "user") await runtime.handle("prompt", {run_id:"user", content:[{type:"text", text:"Train."}]});
    else await runtime.handle("notify", { run_id: "callback:project-start:project:succeeded", content:"Train.",
      details: { task_id:"project-start:project",kind:"project_start",stage_kind:"train" } });
    await eventually(() => f.events.some(e => e.kind === "run.finished"));
    if (scenario === "waiting") assert.equal(f.requests.length, 1);
    else assert.ok(f.requests.length >= 2);
    assert.equal(f.events.some(e => e.kind === "tool.failed"), false);
  });
}
