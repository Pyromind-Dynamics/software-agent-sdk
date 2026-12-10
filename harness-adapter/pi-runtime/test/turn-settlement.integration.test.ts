import assert from "node:assert/strict";
import { rm } from "node:fs/promises";
import test, { type TestContext } from "node:test";
import type { AgentSession } from "@earendil-works/pi-coding-agent";
import { PiAgentRuntime, notificationSettled } from "../src/agent-runtime.js";
import type { JsonObject } from "../src/protocol.js";
import { eventually, fixture, frame, text } from "./fixtures/no-spin.js";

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
