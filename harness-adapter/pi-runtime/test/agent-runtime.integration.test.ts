import assert from "node:assert/strict";
import { mkdir, mkdtemp, readFile, realpath, rm, symlink, writeFile } from "node:fs/promises";
import { createServer, type IncomingMessage, type ServerResponse } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test, { type TestContext } from "node:test";
import type { AddressInfo } from "node:net";
import type { JsonObject, JsonValue, RunnerEvent } from "../src/protocol.js";
import type { JsonlRpcPeer } from "../src/rpc-peer.js";
import { PiAgentRuntime } from "../src/agent-runtime.js";
import { applyScoringEdit, evaluateCheckpoint, scoringStreamIssue } from "../src/checkpoint-evaluation.js";
import type { ObservationRecorder } from "../src/observability/recorder.js";

// os-sandbox redirects the runner's temp files into the conversation. The
// next case must not inherit a workspace that its predecessor has removed.
const originalTemp = new Map(["TMPDIR", "TMP", "TEMP"].map(key => [key, process.env[key]]));
test.afterEach(() => {
  for (const [key, value] of originalTemp) {
    if (value === undefined) delete process.env[key];
    else process.env[key] = value;
  }
});

// close schedules an exit for the next event-loop turn. Let it run under the
// mock so it cannot terminate the test file halfway through the next case.
function closeAfterTest(context: TestContext, runtime: PiAgentRuntime) {
  context.mock.method(process, "exit", () => undefined);
  context.after(async () => {
    await runtime.handle("close", {});
    await new Promise<void>(resolve => setImmediate(resolve));
  });
}

test("a failed workflow callback runs the read-only child before the Main Agent", {timeout: 30000}, async (context) => {
  const temporaryEnvironment = new Map<string, string | undefined>();
  const root = await realpath(await mkdtemp(join(tmpdir(), "pi-workflow-diagnosis-")));
  const skills = join(root, "skills");
  await Promise.all([
    mkdir(skills), mkdir(join(root, "public_data")),
    mkdir(join(root, "pi", "terminal-output"), {recursive: true}),
  ]);
  const requests: JsonObject[] = [];
  const calls: JsonObject[] = [];
  const events: RunnerEvent[] = [];
  let diagnosisResponses = 0;
  const spans: Array<{name: string; traceId: string; spanId: string; parentSpanId: string; attributes: unknown}> = [];
  const server = createServer(async (request, response) => {
    const body = await readJson(request);
    if (request.url === "/api/public/otel/v1/traces") {
      for (const resource of body.resourceSpans as Array<{scopeSpans: Array<{spans: typeof spans}>}>) {
        for (const scope of resource.scopeSpans) spans.push(...scope.spans);
      }
      response.writeHead(200, {"content-type": "application/json"}).end("{}");
      return;
    }
    const messages = body.messages as JsonObject[];
    if (String(messages[0]?.content).startsWith("Review whether the assistant can end")) {
      sendText(response, JSON.stringify({continue: false, next_action: ""}));
      return;
    }
    requests.push(body);
    if ((body.tools as JsonObject[] | undefined)?.some(tool =>
      (tool.function as JsonObject).name === "inspect_workflow_task")) {
      if (messages.some(message => message.role === "tool")) {
        if (++diagnosisResponses === 1) {
          response.writeHead(200, {"content-type": "text/event-stream"});
          response.end(`data: ${JSON.stringify({error: {message: "Upstream service temporarily unavailable"}})}\n\n`);
          return;
        }
        sendText(response, "The verified failure was in node train.");
      } else {
        sendToolCall(response, "inspect_workflow_task", {task_id: "task-42"}, "inspect");
      }
      return;
    }
    if (messages.at(-1)?.role === "user" && JSON.stringify(messages.at(-1)?.content).includes("Review.")) {
      sendToolCall(response, "read", {path: "public_data/diagnosis.txt"}, "read-diagnosis");
      return;
    }
    sendText(response, "Main reviewed the diagnosis.");
  });
  await new Promise<void>(resolve => server.listen(0, "127.0.0.1", resolve));
  const endpoint = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
  const traceEnv = {
    LANGFUSE_PUBLIC_KEY: "pk-lf-failure-test", LANGFUSE_SECRET_KEY: "sk-lf-failure-test",
    LANGFUSE_BASE_URL: endpoint, LANGFUSE_TRACING_ENABLED: "true",
  };
  for (const [key, value] of Object.entries(traceEnv)) {
    temporaryEnvironment.set(key, process.env[key]);
    process.env[key] = value;
  }
  const runtime = new PiAgentRuntime({
    emit: (event: RunnerEvent) => events.push(event),
    request: async (method: string, params: JsonObject) => {
      if (method !== "role.tool.execute") return {allow: true};
      calls.push(params);
      return {content: [{type: "text", text: "train failed"}], details: {}, is_error: false};
    },
  } as unknown as JsonlRpcPeer);
  const role = "workflow_failure_diagnosis";
  const path = join(root, "session.jsonl");
  context.after(async () => {
    context.mock.method(process, "exit", () => undefined);
    await runtime.handle("close", {}).catch(() => {});
    await new Promise<void>(resolve => setImmediate(resolve));
    server.close();
    for (const [key, value] of temporaryEnvironment) {
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
    await rm(root, {recursive: true, force: true});
  });
  await runtime.handle("start", {
    session_id: "workflow-diagnosis", project_dialogue: true, workspace_root: root, terminal_backend: "os-sandbox",
    session_path: path, skills_directory: skills, skill_roots: [], tools: [],
    tool_allowlist: ["read", "write", "subagent"],
    delegated_roles: [{name: role, tools: ["inspect_workflow_task"]}],
    delegated_tool_specs: {[role]: [{
      name: "inspect_workflow_task", description: "Read task state",
      input_schema: {type: "object", properties: {task_id: {type: "string"}}},
    }]},
    system_prompt: "Main does not have access to task logs.",
    model: {provider: "openai", id: "custom-chat-model", api_key: "test",
      base_url: `${endpoint}/v1`},
  });
  const callback = {
    run_id: "callback:task-42:failed", content: "Platform workflow failed.",
    details: {
      task_id: "task-42", stage_kind: "train", status: "failed", kind: "workflow_run", diagnosis_role: role,
      error_summary: "train crashed", callback_receipt: {message_id: "msg-42", topic: "workflow_monitor_topic", received_at_ms: Date.now() - 25},
      callback_recorded_at: new Date().toISOString(),
    },
  };
  assert.deepEqual(await runtime.handle("notify", callback), {accepted: true, queued: false});
  assert.deepEqual(await runtime.handle("notify", callback), {accepted: true, duplicate: true});
  const deadline = Date.now() + 15000;
  while (!events.some(event => event.kind === "run.finished" && event.runId?.startsWith(callback.run_id))) {
    assert.ok(Date.now() < deadline, "callback turn did not finish");
    await new Promise(resolve => setTimeout(resolve, 20));
  }
  assert.deepEqual(calls.map(call => [call.role, call.arguments]), [[role, {task_id: "task-42"}]]);
  assert.equal(diagnosisResponses, 2);
  assert.match(JSON.stringify(requests[0]?.messages), /train crashed/);
  assert.match(JSON.stringify(requests.at(-1)?.messages), /verified failure was in node train/);
  assert.doesNotMatch(JSON.stringify(requests.at(-1)?.tools), /inspect_workflow_task/);
  while (!spans.some(span => span.name === "Train · Failure Callback")) {
    assert.ok(Date.now() < deadline, "callback trace was not exported");
    await new Promise(resolve => setTimeout(resolve, 20));
  }
  const callbackSpan = spans.find(span => span.name === "Train · Failure Callback")!;
  assert.equal(spans.filter(span => span.name === callbackSpan.name).length, 1);
  assert.match(JSON.stringify(callbackSpan.attributes), /msg-42/);
  for (const key of ["input", "output"]) {
    assert.ok(JSON.stringify(callbackSpan.attributes).includes("langfuse.trace." + key));
    assert.ok(JSON.stringify(callbackSpan.attributes).includes("langfuse.observation." + key));
  }
  const childOf = (name: string, parent: typeof callbackSpan) => {
    const span = spans.find(span => span.name === name && span.parentSpanId === parent.spanId);
    assert.ok(span, `${name} was not exported under ${parent.name}`);
    assert.equal(span.traceId, parent.traceId);
    return span;
  };
  const kafka = childOf("Train · Persist Kafka Callback", callbackSpan);
  assert.match(JSON.stringify(kafka.attributes), /msg-42/);
  const dispatch = childOf("Train · Diagnose Platform Failure", callbackSpan);
  const child = childOf("Train · Investigate Failure", dispatch);
  childOf("Train · Diagnose Workflow Decision", child);
  const attr = (span: typeof callbackSpan, key: string) =>
    (span.attributes as Array<{key: string; value: {stringValue?: string}}>)
      .find(entry => entry.key === "langfuse.observation." + key)?.value.stringValue;
  const inspection = childOf("inspect_workflow_task", child);
  assert.equal(attr(dispatch, "type"), "span");
  assert.equal(attr(inspection, "type"), "tool");
  assert.equal(attr(inspection, "metadata.tool_name"), inspection.name);
  assert.equal(attr(inspection, "metadata.action"), "Train · Diagnose Workflow");
  childOf("Train · Compose Response", childOf("Train · Failure Callback Handler", callbackSpan));

  const parent = { trace_id: "a".repeat(32), parent_span_id: "b".repeat(16), stage_kind: "eval" };
  await writeFile(join(root, "public_data/diagnosis.txt"), "Verified failure");
  await runtime.handle("prompt", {
    run_id: "parent-turn", content: [{type: "text", text: "Review."}], trace_context: parent,
  });
  const waitForRun = async (id: string) => {
    while (!events.some(event => event.kind === "run.finished" && event.runId?.startsWith(id))) {
      assert.ok(Date.now() < deadline, "trace turn did not finish");
      await new Promise(resolve => setTimeout(resolve, 20));
    }
  };
  await waitForRun("parent-turn");
  await runtime.handle("notify", {
    run_id: "eval-handoff", content: "Explain the new report.",
    details: { kind: "report_handoff", stage_kind: "eval", task_id: "a-private-id" },
  });
  await waitForRun("eval-handoff");
  const productChild = spans.find(span => span.parentSpanId === parent.parent_span_id);
  assert.equal(productChild?.name, "Eval · Main Conversation");
  assert.equal(productChild.traceId, parent.trace_id);
  const read = childOf("read", productChild);
  assert.equal(attr(read, "type"), "tool");
  assert.equal(attr(read, "metadata.tool_name"), read.name);
  const completed = events.find(event => event.kind === "tool.completed" && event.payload.tool_name === "read");
  assert.equal(completed?.payload.observed_tool, read.name);
  assert.match(attr(read, "input")!, /diagnosis\.txt/);
  for (const span of spans.filter(span => span.traceId === parent.trace_id)) {
    assert.doesNotMatch(JSON.stringify(span.attributes), /langfuse.trace.name/);
  }
  const handoff = spans.find(span => span.name === "Eval · Report Interpretation");
  assert.ok(handoff && !handoff.parentSpanId);
  assert.notEqual(handoff.traceId, parent.trace_id);
  assert.match(JSON.stringify(handoff.attributes), /langfuse.trace.name.*Eval · Report Interpretation/);
  assert.match(JSON.stringify(handoff.attributes), /"session\.id".*workflow-diagnosis/);

  const workflow = { trace_id: "c".repeat(32), parent_span_id: "d".repeat(16),
    stage_kind: "eval", trace_name: "Eval · Evaluation Workflow" };
  await runtime.handle("notify", {
    run_id: "eval-in-workflow", content: "Interpret selection.",
    details: { kind: "report_handoff", stage_kind: "eval", task_id: "private" },
    trace_context: workflow,
  });
  await waitForRun("eval-in-workflow");
  const grouped = spans.filter(span => span.traceId === workflow.trace_id);
  const linked = grouped.find(span => span.name === "Eval · Report Interpretation");
  assert.ok(linked && linked.parentSpanId === workflow.parent_span_id);
  assert.equal(grouped.filter(span => !span.parentSpanId).length, 0);
  for (const span of grouped) {
    assert.match(JSON.stringify(span.attributes), /langfuse.trace.name.*Eval · Evaluation Workflow/);
    assert.doesNotMatch(JSON.stringify(span.attributes), /langfuse.trace.(input|output)/);
  }
  assert.ok(!JSON.stringify(requests.at(-1)?.messages).includes(workflow.trace_id));
  assert.ok(!(await readFile(path, "utf8")).includes(workflow.trace_id));
  const recorder = Reflect.get(runtime, "recorder") as ObservationRecorder;
  context.mock.method(recorder, "startWorkflowCallback", () => ({
    traceContext: undefined,
    async diagnose(_role: string, work: () => Promise<unknown>) {
      await work();
      throw new Error("diagnosis span could not be recorded");
    },
    finish() {},
  }));
  const secondCallback = {...callback, run_id: "callback:task-43:failed"};
  assert.deepEqual(await runtime.handle("notify", secondCallback), {accepted: true, queued: false});
  while (!events.some(event => event.kind === "run.finished" && event.runId?.startsWith(secondCallback.run_id))) {
    assert.ok(Date.now() < deadline, "callback turn did not finish after a telemetry error");
    await new Promise(resolve => setTimeout(resolve, 20));
  }
  assert.equal(calls.length, 2);
  assert.match(JSON.stringify(requests.at(-1)?.messages), /verified failure was in node train/);
  assert.doesNotMatch(JSON.stringify(requests.at(-1)?.tools), /inspect_workflow_task/);
});

test("checkpoint stream issues distinguish reconnects without leaking provider text", () => {
  const timeout = "Model stream idle timeout: no generation progress for 120000ms";
  assert.equal(scoringStreamIssue("error", timeout), "model_idle");
  assert.equal(scoringStreamIssue("error", "read ECONNRESET key=private"), "model_disconnected");
  assert.equal(scoringStreamIssue("error", "429 retry-after: 80 connection reset"), "model_rejected");
  assert.equal(scoringStreamIssue("error", "403 Forbidden"), "model_rejected");
  assert.equal(scoringStreamIssue("aborted", "connection reset"), "model_aborted");
  assert.equal(scoringStreamIssue("error", "provider rejected key=private"), "model_interrupted");
});

test("a scoring edit must match exactly one complete block and keep surrounding code untouched", () => {
  const edit = (before: string, after: string[]) =>
    ["<<<<<<< SEARCH", before, "=======", ...after, ">>>>>>> REPLACE"].join("\n");
  assert.equal(applyScoringEdit("a\nb\nc", edit("b", ["  $&", "c"])), "a\n  $&\nc\nc");
  assert.equal(applyScoringEdit("a\nb\nc", edit("a\nb", ["x"])), "x\nc");
  assert.equal(applyScoringEdit("a\nb\nc", edit("c", [])), "a\nb");
  assert.equal(applyScoringEdit("a\nb\nc\n", edit("b", [])), "a\nc\n");
  for (const [previous, bad] of [
    ["a\nb\nb", edit("b", ["x"])],
    ["ab\nc", edit("b", ["x"])],
    ["a", edit("a", ["a"])],
    ["a", edit("a", [])],
    ["a", edit("b", ["x"])],
    ["a", edit("a", ["x"]) + "\nextra"],
    ["a", edit("a", ["x", "======="])],
    ["a", "<<<<<<< SEARCH\na\n=======\nb"],
  ] as const) assert.equal(applyScoringEdit(previous, bad), undefined);
});

test("only a first preflight repair can submit an exact edit for full validation", async context => {
  const previous = "def load_references(samples):\n    unexpected()\n    return {}";
  let calls = 0;
  const server = createServer(async (request, response) => {
    const body = JSON.stringify(await readJson(request));
    const enabled = ++calls <= 2;
    assert.equal(body.includes("shortest UNIQUE old block"), enabled);
    sendText(response, calls === 2 ? "<<<<<<< SEARCH\nmissing\n=======\n>>>>>>> REPLACE" :
      "<<<<<<< SEARCH\n    unexpected()\n=======\n>>>>>>> REPLACE");
  });
  await new Promise<void>(resolve => server.listen(0, "127.0.0.1", resolve));
  context.after(() => server.close());
  const address = server.address() as AddressInfo;
  const submitted: JsonObject[] = [];
  const peer = {
    request: async (method: string, params: JsonObject) => {
      assert.equal(method, "submit_checkpoint");
      submitted.push(params);
      return { phase: "preflight_ready" };
    },
  } as unknown as JsonlRpcPeer;
  const run = (round: number, script: string) => evaluateCheckpoint({
    role: "checkpoint_evaluation",
    model: { provider: "openai", id: "custom-chat-model", api_key: "test-key",
      base_url: `http://127.0.0.1:${address.port}/v1` },
    evidence: { preflight: true, repair_round: round, previous_script: script },
  }, peer);
  assert.deepEqual(await run(1, previous), { phase: "preflight_ready", repair_mode: "edit" });
  assert.equal((await run(1, previous)).repair_mode, "edit_rejected");
  assert.equal((await run(2, previous)).reason, "script_validation_failed");
  assert.equal((await run(1, previous.padEnd(128000))).reason, "script_validation_failed");
  assert.deepEqual(submitted, [{script_content: "def load_references(samples):\n    return {}"}]);
});

test("preflight yields the first rejection to the durable repair loop, including STOP", async context => {
  let calls = 0;
  let submissions = 0;
  const server = createServer(async (request, response) => {
    const body = JSON.stringify(await readJson(request));
    calls++;
    if (calls <= 3) {
      assert.match(body, /parity_sources/);
      assert.match(body, /Higher is better by default .*f1, precision, recall/);
      assert.match(body, /lower-is-better metrics with a minus sign/);
      assert.match(body, /is_template=False/);
      assert.match(body, /annotation metadata unless the approved rubric/);
      assert.match(body, /validate unique ID joins, ordered media when shared/);
      assert.match(body, /previous_failure and previous_script/);
      assert.doesNotMatch(body, /Check all shared prompt/);
    } else {
      assert.match(body, /self-contained Python scoring script/);
    }
    if (calls <= 2) sendText(response, calls === 1 ? "def bad(): pass" : "STOP");
    else sendText(response, "def incomplete(", "length");
  });
  await new Promise<void>(resolve => server.listen(0, "127.0.0.1", resolve));
  context.after(() => server.close());
  const address = server.address() as AddressInfo;
  const peer = {
    request: async (method: string, params: JsonObject) => {
      assert.equal(method, "submit_checkpoint");
      assert.equal(params.script_content, "def bad(): pass");
      submissions++;
      return {phase: "script_validation_failed", error: "adapter rejected"};
    },
  } as unknown as JsonlRpcPeer;
  const request = {
    role: "checkpoint_evaluation",
    model: {
      provider: "openai", id: "custom-chat-model", api_key: "test-key",
      base_url: `http://127.0.0.1:${address.port}/v1`,
    },
    evidence: {script_exists: false, preflight: true},
  };
  assert.deepEqual(await evaluateCheckpoint(request, peer), {
    phase: "script_validation_failed", error: "adapter rejected",
  });
  assert.equal(calls, 1);
  const stopped = await evaluateCheckpoint(request, peer);
  assert.equal(stopped.phase, "failed");
  assert.equal(stopped.reason, "script_validation_failed");
  assert.equal(stopped.generation_issue, "model_stopped");
  assert.match(String(stopped.error), /No complete adapter/);
  const truncated = await evaluateCheckpoint(request, peer);
  assert.equal(truncated.phase, "failed");
  assert.equal(truncated.reason, "script_validation_failed");
  assert.match(String(truncated.error), /shorter complete/);
  const legacy = await evaluateCheckpoint({ ...request, evidence: {} }, peer);
  assert.equal(legacy.phase, "waiting_submission");
  assert.equal(calls, 4);
  assert.equal(submissions, 1);
});

for (const mode of ["stop", "repeat", "revise"]) {
  const stop = mode === "stop";
  const repeat = mode === "repeat";
  test(`Eval scorer handles ${mode} after validation errors`, async (context) => {
    let calls = 0;
    const server = createServer(async (request, response) => {
      const body = await readJson(request);
      calls++;
      assert.match(JSON.stringify(body), /Local inference supports requests without credentials/);
      assert.match(JSON.stringify(body), /For test jobs the runner may supply no generation settings/);
      assert.match(JSON.stringify(body), /workers, timeout_seconds, max_retries = echomind_checkpoint_options\(config, len\(samples\), approved_generation\)/);
      assert.match(JSON.stringify(body), /ATIF-relative path without parent segments/);
      assert.ok(JSON.stringify(body).includes(
        "/evaluations/runs/{id}/atif and /evaluations/runs/{id}/atifs accept at most 50 ATIF files"
      ));
      if (calls > 1) assert.match(JSON.stringify(body), /STOP/);
      sendText(response, stop && calls > 1 ? "STOP" : `print(${repeat ? 1 : calls})`);
    });
    await new Promise<void>(resolve => server.listen(0, "127.0.0.1", resolve));
    context.after(() => server.close());
    const address = server.address() as AddressInfo;
    let scripts = 0;
    const peer = {
      request: async (method: string, params: JsonObject) => {
        assert.equal(method, "submit_checkpoint");
        assert.match(String(params.script_content), /^print/);
        return ++scripts < 4 ? { phase: "script_validation_failed", error: "invalid" } : { phase: "submitted" };
      },
    } as unknown as JsonlRpcPeer;
    const result = await evaluateCheckpoint({
      role: "checkpoint_evaluation",
      model: {
        provider: "openai", id: "custom-chat-model", api_key: "test-key",
        base_url: `http://127.0.0.1:${address.port}/v1`,
      },
      evidence: { script_exists: false },
    }, peer);
    assert.equal(result.phase, stop || repeat ? "failed" : "submitted");
    assert.equal(scripts, stop ? 1 : repeat ? 2 : 4);
    assert.equal(calls, stop || repeat ? 2 : 4);
  });
}

test("execution notice uses the configured model without starting a chat turn", async (context) => {
  const tempEnvironment = new Map(["TMPDIR", "TMP", "TEMP"].map(key => [key, process.env[key]]));
  context.after(() => {
    for (const [key, value] of tempEnvironment) {
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
  });
  const root = await realpath(await mkdtemp(join(tmpdir(), "pi-execution-notice-")));
  const skills = join(root, "skills");
  await Promise.all([mkdir(skills), mkdir(join(root, "public_data")), mkdir(join(root, "pi", "terminal-output"), { recursive: true })]);
  context.after(() => rm(root, { recursive: true, force: true }));
  const requests: JsonObject[] = [];
  const server = createServer(async (request, response) => {
    requests.push(await readJson(request));
    sendText(response, '{"message":"The report is ready."}');
  });
  await new Promise<void>(resolve => server.listen(0, "127.0.0.1", resolve));
  context.after(() => server.close());
  const address = server.address() as AddressInfo;
  const events: RunnerEvent[] = [];
  let historyAvailable = true;
  const peer = {
    request: async (method: string) => {
      if (method !== "chat.turn_history" || !historyAvailable) throw new Error("history unavailable");
      return [{ question: "Original question", answer: "Late result" }];
    },
    emit: (event: RunnerEvent) => { events.push(event); },
  } as unknown as JsonlRpcPeer;
  const runtime = new PiAgentRuntime(peer);
  await runtime.handle("start", {
    session_id: "notification-test",
    chat_turn_history: true,
    workspace_root: root,
    terminal_backend: "os-sandbox",
    session_path: join(root, "session.jsonl"),
    skills_directory: skills,
    skill_roots: [],
    tools: [],
    tool_allowlist: [],
    system_prompt: "Answer ordinary chats.",
    model: {
      provider: "openai",
      id: "configured-notice-model",
      api_key: "test-key",
      base_url: `http://127.0.0.1:${address.port}/v1`,
    },
  });
  const baseline = events.length;
  assert.equal(await runtime.handle("chat.compose_execution_notice", {
    milestone: "report_ready", language: "English", notification_required: true,
  }), '{"message":"The report is ready."}');
  assert.equal(events.length, baseline);
  assert.equal(requests[0]?.model, "configured-notice-model");
  assert.equal(requests[0]?.tools, undefined);
  assert.equal(JSON.stringify(requests[0]).includes("Answer ordinary chats."), false);
  for (const runId of ["follow-up", "unavailable"]) {
    historyAvailable = runId === "follow-up";
    await runtime.handle("prompt", { run_id: runId, content: [{ type: "text", text: runId }] });
    const deadline = Date.now() + 5000;
    while (!events.some(event => event.kind === "run.finished" && event.runId === runId)) {
      assert.ok(Date.now() < deadline, "prompt did not finish");
      await new Promise(resolve => setTimeout(resolve, 10));
    }
    const messages = requests.at(-1)!.messages as Array<{ role: string; content: string }>;
    assert.deepEqual(messages.filter(m => ["user", "assistant"].includes(m.role)).map(m => m.content),
      historyAvailable ? ["Original question", "Late result", [{ type: "text", text: runId }]] : [[{ type: "text", text: runId }]]);
  }
  context.mock.method(process, "exit", () => undefined);
  await runtime.handle("close", {});
  await new Promise<void>(resolve => setImmediate(resolve));
});

test("AgentSession resolves an uncovered workflow node through the knowledge index without terminal", async (context) => {
  const root = await realpath(await mkdtemp(join(tmpdir(), "pi-runtime-test-")));
  const workspace = join(root, "conversation");
  const skillsDirectory = join(root, "configured-skills");
  const skill = join(skillsDirectory, "custom-workflow");
  const extraSkill = join(root, "extra-skill");
  const knowledge = join(root, "knowledge-resource");
  await mkdir(join(workspace, "public_data"), { recursive: true });
  await mkdir(join(workspace, "pi", "terminal-output"), { recursive: true });
  await mkdir(join(skill, "references"), { recursive: true });
  await mkdir(join(knowledge, "nodes", "CustomCommandNode"), { recursive: true });
  await writeFile(join(knowledge, "index.md"), "[CustomCommandNode](nodes/CustomCommandNode/CustomCommandNode.md)\n", "utf8");
  await writeFile(join(knowledge, "nodes", "CustomCommandNode", "CustomCommandNode.md"),
    "CustomCommandNode runs a shell command on the platform; required input: command.\n", "utf8");
  await mkdir(extraSkill);
  await writeFile(join(extraSkill, "SKILL.md"), "---\nname: extra-skill\ndescription: An explicitly configured skill.\n---\nExtra skill.\n");
  const shadowedSkill = join(skillsDirectory, "extra-skill");
  await mkdir(shadowedSkill);
  await writeFile(join(shadowedSkill, "SKILL.md"), "---\nname: extra-skill\ndescription: base-shadowed-description\n---\nBase skill.\n");
  const escapedSkill = join(root, "escaped-skill");
  await mkdir(escapedSkill);
  await writeFile(join(escapedSkill, "SKILL.md"), "---\nname: escaped-skill\ndescription: escaped-skill-description\n---\nOutside skill.\n");
  await symlink(escapedSkill, join(skillsDirectory, "escaped-skill"));
  await writeFile(join(skill, "SKILL.md"), [
    "---",
    "name: custom-workflow",
    "description: Generate and validate a workflow DSL.",
    "---",
    "Read references/workflow-contracts.md first. If the node is absent, read knowledge/index.md and its linked node page.",
    "Generate and validate the workflow. Do not use terminal to discover resources or execute the node command.",
    "",
  ].join("\n"), "utf8");
  await writeFile(join(skill, "references", "workflow-contracts.md"), "Common training nodes only.\n", "utf8");

  const workflowDsl = 'custom = CustomCommandNode(command=\'echo "hello world"\', cpu=1, memory=1, gpu_count=1, gpu_product="NVIDIA-H100-80GB-HBM3")\n';

  const requests: Array<{ url: string; body: JsonObject }> = [];
  const server = createServer(async (request, response) => {
    const body = await readJson(request);
    requests.push({ url: request.url ?? "", body });
    if (requests.length === 1) sendToolCall(response, "read", { path: ".agents/skills/custom-workflow/SKILL.md" }, "call-skill");
    else if (requests.length === 2) sendToolCall(response, "read", { path: "./.agents/skills/custom-workflow/references/workflow-contracts.md" }, "call-contract");
    else if (requests.length === 3) sendToolCall(response, "read", { path: "knowledge/index.md" }, "call-index");
    else if (requests.length === 4) sendToolCall(response, "read", {
      path: "knowledge/nodes/CustomCommandNode/CustomCommandNode.md",
    }, "call-node");
    else if (requests.length === 5) sendToolCall(response, "write", {
      path: "public_data/workflow_canvas/workflow.py",
      content: workflowDsl,
    }, "call-write");
    else if (requests.length === 6) sendToolCall(response, "validate_workflow_dsl", {
      dsl_path: "public_data/workflow_canvas/workflow.py",
    }, "call-validate");
    else sendEvents(response, [
      chunk({ role: "assistant" }, null),
      chunk({ content: "CustomCommandNode workflow generated and validated." }, null),
      chunk({}, "stop"),
      { ...chunk({}, null), choices: [], usage: { prompt_tokens: 4300, completion_tokens: 20, total_tokens: 4320 } },
    ]);
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  context.after(() => server.close());
  const address = server.address() as AddressInfo;

  const events: RunnerEvent[] = [];
  const toolRequests: JsonObject[] = [];
  let resolveFinished: (() => void) | undefined;
  const finished = new Promise<void>((resolve) => { resolveFinished = resolve; });
  const peer = {
    request: async (method: string, params: JsonObject): Promise<JsonValue> => {
      assert.equal(method, "tool.execute");
      toolRequests.push(params);
      return {
        is_error: false,
        content: [{ type: "text", text: "workflow valid" }],
        details: { valid: true },
      };
    },
    emit: (event: RunnerEvent): void => {
      events.push(event);
      if (event.kind === "run.finished") resolveFinished?.();
    },
  } as unknown as JsonlRpcPeer;
  const runtime = new PiAgentRuntime(peer);

  await runtime.handle("start", {
    session_id: "integration-session",
    workspace_root: workspace,
    terminal_backend: "os-sandbox",
    session_path: join(workspace, "pi", "session.jsonl"),
    skills_directory: skillsDirectory,
    skill_roots: [{ name: "extra-skill", path: extraSkill }],
    knowledge_root: knowledge,
    system_prompt: "Generate a single-node CustomCommandNode workflow by following the skill, then validate it.",
    model: {
      provider: "openai",
      id: "custom-chat-model",
      context_window: 128000,
      api_key: "test-key",
      base_url: `http://127.0.0.1:${address.port}/v1`,
    },
    tools: [{
      name: "validate_workflow_dsl",
      description: "Validate a workflow DSL file.",
      input_schema: {
        type: "object",
        properties: { dsl_path: { type: "string" } },
        required: ["dsl_path"],
        additionalProperties: false,
      },
    }],
  });
  await runtime.handle("prompt", {
    run_id: "run-1",
    content: [{ type: "text", text: "Generate a CustomCommandNode workflow that runs echo hello world." }],
  });

  let timeout: NodeJS.Timeout | undefined;
  await Promise.race([
    finished,
    new Promise<never>((_resolve, reject) => {
      timeout = setTimeout(() => reject(new Error("runner timed out")), 5_000);
      timeout.unref();
    }),
  ]).finally(() => clearTimeout(timeout));

  const finishedEvents = events.filter((event) => event.kind === "run.finished");
  assert.equal(finishedEvents.length, 1, JSON.stringify({ events, requests }, null, 2));
  assert.equal(requests[0]?.body.reasoning_effort, "high");
  assert.equal(finishedEvents[0]!.payload.workflow_dsl, workflowDsl);
  assert.equal(typeof finishedEvents[0]!.payload.checkpoint_entry_id, "string");
  const assistantStarts = events.filter((event) => event.kind === "message.started" && event.payload.role === "assistant");
  assert.equal(new Set(assistantStarts.map((event) => event.payload.message_id)).size, assistantStarts.length);
  const lastAssistant = events.findLast(event => event.kind === "message.completed" && event.payload.role === "assistant");
  assert.deepEqual(lastAssistant?.payload.context_usage, { context_window: 128000, tokens: 4320 });
  for (const start of assistantStarts) {
    const deltas = events.filter((event) => event.kind === "message.delta" && event.payload.message_id === start.payload.message_id);
    const completed = events.find((event) => event.kind === "message.completed" && event.payload.message_id === start.payload.message_id);
    assert.ok(completed);
    const blocks = completed.payload.content as Array<{ type: string; text?: string }>;
    assert.equal(deltas.map((event) => event.payload.text).join(""), blocks.filter((block) => block.type === "text").map((block) => block.text).join(""));
  }
  assert.equal(finishedEvents[0]!.payload.outcome &&
    typeof finishedEvents[0]!.payload.outcome === "object" &&
    !Array.isArray(finishedEvents[0]!.payload.outcome)
      ? finishedEvents[0]!.payload.outcome.status
      : undefined, "completed");
  assert.equal(events.some((event) => event.kind === "tool.completed"), true);
  assert.equal(events.some((event) => event.kind === "tool.started" && event.payload.tool_name === "terminal"), false);
  const writeCompleted = events.find((event) =>
    event.kind === "tool.completed" && event.payload.tool_name === "write"
  );
  assert.equal(
    writeCompleted?.payload.arguments &&
      typeof writeCompleted.payload.arguments === "object" &&
      !Array.isArray(writeCompleted.payload.arguments)
      ? writeCompleted.payload.arguments.path
      : undefined,
    "public_data/workflow_canvas/workflow.py",
  );
  assert.equal(requests.length, 7);
  assert.deepEqual(requests.map((request) => request.url), Array(7).fill("/v1/chat/completions"));
  for (const request of requests) {
    assert.equal(request.body.max_tokens ?? request.body.max_completion_tokens, undefined);
  }
  assert.equal(JSON.stringify(requests[1]!.body).includes("output_text"), false);
  const messages = requests[1]!.body.messages;
  assert.equal(Array.isArray(messages), true);
  assert.equal((messages as JsonValue[]).some((message) => (
    typeof message === "object" && message !== null && !Array.isArray(message) && message.role === "tool"
  )), true);
  assert.equal(toolRequests.length, 1);
  assert.equal(toolRequests[0]!.tool_name, "validate_workflow_dsl");
  assert.equal(
    await readFile(join(workspace, "public_data", "workflow_canvas", "workflow.py"), "utf8"),
    workflowDsl,
  );
  const sessionLog = await readFile(join(workspace, "pi", "session.jsonl"), "utf8");
  assert.equal(sessionLog.includes("CustomCommandNode workflow generated and validated."), true);
  const firstRequest = JSON.stringify(requests[0]!.body);
  assert.equal(firstRequest.includes("<available_skills>"), true);
  assert.equal(firstRequest.includes(join(skill, "SKILL.md")), true);
  assert.equal(firstRequest.includes(join(extraSkill, "SKILL.md")), true);
  assert.equal(firstRequest.includes("base-shadowed-description"), false);
  assert.equal(firstRequest.includes("escaped-skill-description"), false);
  assert.equal(JSON.stringify(requests[1]!.body).includes("Read references/workflow-contracts.md"), true);
  assert.equal(JSON.stringify(requests[2]!.body).includes("Common training nodes only."), true);
  assert.equal(JSON.stringify(requests[3]!.body).includes("[CustomCommandNode](nodes/CustomCommandNode/CustomCommandNode.md)"), true);
  assert.equal(JSON.stringify(requests[4]!.body).includes("CustomCommandNode runs a shell command on the platform"), true);

  const secondFinished = new Promise<void>((resolve) => { resolveFinished = resolve; });
  await runtime.handle("prompt", {
    run_id: "run-2",
    content: [{ type: "text", text: "Confirm the workflow is ready." }],
  });
  await Promise.race([
    secondFinished,
    new Promise<never>((_resolve, reject) => {
      timeout = setTimeout(() => reject(new Error("second turn timed out")), 5_000);
      timeout.unref();
    }),
  ]).finally(() => clearTimeout(timeout));
  assert.equal(requests.length, 8);
  for (const request of requests) {
    const messages = request.body.messages as Array<{ role: string; content: string }>;
    const system = messages.find((message) => message.role === "system" || message.role === "developer");
    assert.ok(system);
    assert.ok(system.content.includes("Generate a single-node CustomCommandNode workflow by following the skill, then validate it."));
    assert.ok(system.content.includes("<available_skills>"));
    assert.ok(system.content.includes("When a skill file references a relative path, resolve it against the skill directory"));
    assert.ok(!system.content.includes("Paths starting with knowledge/ or .agents/skills/ are runtime resource aliases"));
  }
});

for (const workflowsEnabled of [false, true]) {
  test(`native skill commands load sandbox resources with legacy workflow flag ${workflowsEnabled}`, async (context) => {
    const root = await realpath(await mkdtemp(join(tmpdir(), "pi-native-skill-")));
    const workspace = join(root, "conversation");
    const skillsDirectory = join(root, "skills");
    const skill = join(skillsDirectory, "custom-workflow");
    await mkdir(join(workspace, "public_data"), { recursive: true });
    await mkdir(join(skill, "references"), { recursive: true });
    await writeFile(join(skill, "SKILL.md"), [
      "---",
      "name: custom-workflow",
      "description: Generate a workflow using its node contracts.",
      "---",
      "Read references/workflow-contracts.md before generating the workflow.",
    ].join("\n"));
    await writeFile(join(skill, "references", "workflow-contracts.md"), "Native skill reference loaded.\n");

    const requests: JsonObject[] = [];
    const server = createServer(async (request, response) => {
      requests.push(await readJson(request));
      if (requests.length === 1) {
        sendToolCall(response, "read", {
          path: ".agents/skills/custom-workflow/references/workflow-contracts.md",
        }, "call-native-reference");
      } else {
        sendText(response, "Skill and reference loaded.");
      }
    });
    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
    context.after(() => server.close());
    const address = server.address() as AddressInfo;
    const events: RunnerEvent[] = [];
    let finish!: () => void;
    const finished = new Promise<void>((resolve) => { finish = resolve; });
    const peer = {
      request: async (): Promise<JsonValue> => {
        throw new Error("Skill reads must not create a sandbox or invoke a business tool");
      },
      emit: (event: RunnerEvent): void => {
        events.push(event);
        if (event.kind === "run.finished") finish();
      },
    } as unknown as JsonlRpcPeer;
    const runtime = new PiAgentRuntime(peer);
    await runtime.handle("start", {
      session_id: "native-skill-session",
      workspace_root: workspace,
      terminal_backend: "sandbox",
      session_path: join(workspace, "pi", "session.jsonl"),
      skills_directory: skillsDirectory,
      skill_roots: [],
      workflows_enabled: workflowsEnabled,
      system_prompt: "Follow the selected skill.",
      model: {
        provider: "openai",
        id: "custom-chat-model",
        api_key: "test-key",
        base_url: `http://127.0.0.1:${address.port}/v1`,
      },
      tools: [],
    });
    await runtime.handle("prompt", {
      run_id: "native-skill-run",
      content: [{ type: "text", text: "/skill:custom-workflow Generate the requested workflow." }],
    });
    let timeout: NodeJS.Timeout | undefined;
    await Promise.race([
      finished,
      new Promise<never>((_resolve, reject) => {
        timeout = setTimeout(() => reject(new Error("native skill turn timed out")), 5_000);
        timeout.unref();
      }),
    ]).finally(() => clearTimeout(timeout));

    assert.equal(requests.length, 2);
    const messages = requests[0]!.messages as Array<{ role: string; content: string }>;
    const system = messages.filter((message) => message.role === "system" || message.role === "developer")
      .map((message) => message.content).join("\n");
    const user = JSON.stringify(messages.filter((message) => message.role === "user"));
    assert.match(system, /<location>\.agents\/skills\/custom-workflow\/SKILL\.md<\/location>/);
    assert.match(system, /<cwd>\n\.\n<\/cwd>/);
    assert.match(system, /When a skill file references a relative path, resolve it against the skill directory/);
    assert.equal(JSON.stringify(messages).includes(root), false);
    assert.ok(user.includes('<skill name=\\"custom-workflow\\"'));
    assert.ok(user.includes("References are relative to .agents/skills/custom-workflow."));
    assert.ok(user.includes("Read references/workflow-contracts.md before generating the workflow."));
    assert.ok(user.includes("Generate the requested workflow."));
    assert.ok(!user.includes("/skill:custom-workflow"));
    assert.ok(JSON.stringify(requests[1]!.messages).includes("Native skill reference loaded."));
    assert.equal(events.some((event) => event.kind === "tool.failed"), false);
    const tools = requests[0]!.tools as Array<{ function: { name: string } }>;
    assert.equal(tools.some((tool) => tool.function.name.startsWith("genome_")), false);
    assert.equal(system.includes("genome_"), false);
  });
}

test("a persistent length stop finishes as output_truncated, never completed", async (context) => {
  const requests: JsonObject[] = [];
  const server = createServer(async (request, response) => {
    requests.push(await readJson(request));
    sendText(response, "I", "length");
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  context.after(() => server.close());
  const address = server.address() as AddressInfo;
  const root = await mkdtemp(join(tmpdir(), "pi-runtime-length-"));
  const workspace = join(root, "conversation");
  const skill = join(root, "skill");
  await mkdir(join(workspace, "public_data"), { recursive: true });
  await mkdir(join(workspace, "pi", "terminal-output"), { recursive: true });
  await mkdir(skill);
  await writeFile(join(skill, "SKILL.md"), [
    "---",
    "name: test-skill",
    "description: Test skill.",
    "---",
    "Test instructions.",
    "",
  ].join("\n"), "utf8");
  const events: RunnerEvent[] = [];
  let resolveFinished: (() => void) | undefined;
  const finished = new Promise<void>((resolve) => { resolveFinished = resolve; });
  const peer = {
    request: async (): Promise<JsonValue> => { throw new Error("unexpected Python request"); },
    emit: (event: RunnerEvent): void => {
      events.push(event);
      if (event.kind === "run.finished") resolveFinished?.();
    },
  } as unknown as JsonlRpcPeer;
  const runtime = new PiAgentRuntime(peer);

  await runtime.handle("start", {
    session_id: "length-session",
    workspace_root: workspace,
    terminal_backend: "os-sandbox",
    session_path: join(workspace, "pi", "session.jsonl"),
    skill_root: skill,
    system_prompt: "Answer the user.",
    model: {
      provider: "openai",
      id: "deepseek-v4-flash-0731",
      api_key: "test-key",
      base_url: `http://127.0.0.1:${address.port}/v1`,
    },
    tools: [],
  });
  await runtime.handle("prompt", {
    run_id: "run-length",
    content: [{ type: "text", text: "Give a complete answer." }],
  });
  let timeout: NodeJS.Timeout | undefined;
  await Promise.race([
    finished,
    new Promise<never>((_resolve, reject) => {
      timeout = setTimeout(() => reject(new Error("length runner timed out")), 5_000);
      timeout.unref();
    }),
  ]).finally(() => clearTimeout(timeout));

  const terminal = events.filter((event) => event.kind === "run.finished");
  assert.equal(terminal.length, 1);
  const outcome = terminal[0]!.payload.outcome as JsonObject;
  assert.equal(outcome.status, "failed");
  assert.equal(outcome.stop_reason, "length");
  assert.equal(outcome.error_code, "output_truncated");
  assert.equal(requests[0]?.max_tokens, 256_000);
  assert.equal(requests[0]?.reasoning_effort, "high");
  assert.deepEqual(requests[0]?.thinking, { type: "enabled" });
});

test("model receives a preview and can page a custom tool result without a sandbox round trip", { timeout: 15000 }, async t => {
  const root = await realpath(await mkdtemp(join(tmpdir(), "pi-output-session-")));
  t.after(() => rm(root, { recursive: true, force: true }));
  await mkdir(join(root, "skills"));
  const rows = ["first", ...Array.from({ length: 300 }, (_, i) => "sample number " + i + " 图片"), "last"];
  const replies: string[] = [];
  const server = createServer(async (request, response) => {
    const messages = (await readJson(request)).messages as JsonObject[];
    const result = messages.at(-1)!;
    if (result.role !== "tool") return sendToolCall(response, "query_rows", {}, "query");
    replies.push(String(result.content));
    const path = replies[0].match(/Full output: (\S+)/)?.[1];
    if (replies.length === 1 && path) {
      return sendToolCall(response, "read", { path, offset: 152, limit: 1 }, "page");
    }
    sendText(response, "Done");
  });
  await new Promise<void>(resolve => server.listen(0, "127.0.0.1", resolve));
  t.after(() => server.close());
  const finished = Promise.withResolvers<void>();
  const calls: string[] = [];
  const runtime = new PiAgentRuntime({
    async request(method: string) {
      calls.push(method);
      if (method === "tool.execute") return {
        is_error: false, content: [{ type: "text", text: rows.join("\n") }], details: {},
      };
      return { allow: true };
    },
    emit(event: RunnerEvent) { if (event.kind === "run.finished") finished.resolve(); },
  } as unknown as JsonlRpcPeer);
  closeAfterTest(t, runtime);
  await runtime.handle("start", {
    session_id: "tool-output", workspace_root: root, terminal_backend: "sandbox",
    session_path: join(root, "pi/session.jsonl"), skills_directory: join(root, "skills"), skill_roots: [],
    system_prompt: "Look up a row.",
    model: { provider: "openai", id: "custom-chat-model", api_key: "test-key",
      base_url: "http://127.0.0.1:" + (server.address() as AddressInfo).port + "/v1" },
    tools: [{ name: "query_rows", description: "List rows.", input_schema: { type: "object", properties: {} } }],
    tool_allowlist: ["query_rows", "read"],
  });
  await runtime.handle("prompt", { run_id: "lookup", content: [{ type: "text", text: "Look up." }] });
  await finished.promise;
  assert.equal(replies.length, 2, JSON.stringify(replies).slice(0, 250));
  assert.match(replies[0], /^first[\s\S]+302 lines[\s\S]+last$/);
  assert.doesNotMatch(replies[0], /sample number 150/);
  assert.match(replies[1], /^sample number 150 图片/);
  assert.ok(!calls.some(name => name.startsWith("sandbox.")));
});

test("business failures retain details through real hooks, events, persistence and legacy resume", async (context) => {
  // The runner exits on close; this test reopens it in the same process.
  context.mock.method(process, "exit", () => undefined);
  const workspace = await realpath(await mkdtemp(join(tmpdir(), "pi-result-session-")));
  context.after(() => rm(workspace, { recursive: true, force: true }));
  await mkdir(join(workspace, "skills"));
  const sessionPath = join(workspace, "pi/session.jsonl");
  const requests: JsonObject[] = [];
  const calls = ["invalid", "invalid", "valid", "rpc", "malformed"];
  const server = createServer(async (request, response) => {
    requests.push(await readJson(request));
    const value = calls[requests.length - 1];
    if (value) sendToolCall(response, "test_tool", { value }, `call-${requests.length}`);
    else sendText(response, "Finished checking tools.");
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  context.after(() => server.close());
  const address = server.address() as AddressInfo;
  const events: RunnerEvent[] = [];
  let completion = Promise.withResolvers<void>();
  const failureDetails = {
    error_code: "ENUM_VALUE_INVALID", failure_stage: "platform_schema", retryable: false,
    errors: [{ field: "gpu_product", allowed_values: ["available-gpu"] }],
    output_truncation: { path: "public_data/tool-output.txt", truncated: true },
  };
  const peer = {
    async request(method: string, params: JsonObject): Promise<JsonValue> {
      assert.equal(method, "tool.execute");
      const args = params.arguments as JsonObject;
      if (args.value === "rpc") throw new Error("RPC unavailable");
      if (args.value === "malformed") return { is_error: "wrong type", content: [] };
      const failed = args.value === "invalid";
      return {
        is_error: failed,
        content: [{ type: "text", text: failed ? "GPU is unsupported" : "accepted" }],
        details: failed ? failureDetails : { accepted: true },
      };
    },
    emit(event: RunnerEvent) {
      events.push(event);
      if (event.kind === "run.finished") completion.resolve();
    },
  } as unknown as JsonlRpcPeer;
  const start: JsonObject = {
    session_id: "result-session", workspace_root: workspace, terminal_backend: "sandbox",
    session_path: sessionPath, skills_directory: join(workspace, "skills"), skill_roots: [],
    system_prompt: "Check the supplied tool.",
    model: { provider: "openai", id: "custom-chat-model", api_key: "test-key", base_url: `http://127.0.0.1:${address.port}/v1` },
    tools: [{
      name: "test_tool", description: "Test a value.",
      input_schema: { type: "object", properties: { value: { type: "string" } }, required: ["value"] },
    }],
  };
  let runtime = new PiAgentRuntime(peer);
  const close = async () => {
    await runtime.handle("close", {});
    await new Promise<void>((resolve) => setImmediate(resolve));
  };
  context.after(close);
  const run = async (id: string) => {
    completion = Promise.withResolvers<void>();
    await runtime.handle("prompt", { run_id: id, content: [{ type: "text", text: "Check tools." }] });
    let timeout: NodeJS.Timeout | undefined;
    await Promise.race([
      completion.promise,
      new Promise<never>((_resolve, reject) => {
        timeout = setTimeout(() => reject(new Error("result session timed out")), 10_000);
      }),
    ]).finally(() => clearTimeout(timeout));
  };
  await runtime.handle("start", start);
  await run("run-1");

  const outcomes = events.filter((event) => event.kind === "tool.failed" || event.kind === "tool.completed");
  assert.deepEqual(outcomes.map((event) => event.kind), [
    "tool.failed", "tool.failed", "tool.completed", "tool.failed", "tool.failed",
  ]);
  for (const event of outcomes.slice(0, 2)) {
    assert.equal(event.payload.error_code, "ENUM_VALUE_INVALID");
    assert.deepEqual(event.payload.details, { ...failureDetails, resultCategory: "failure" });
  }
  assert.match(JSON.stringify(outcomes[1]!.payload.content), /no new information/);
  assert.deepEqual(outcomes[2]!.payload.details, { accepted: true, resultCategory: "success" });
  assert.equal(outcomes[2]!.payload.error_code, undefined);
  for (const event of outcomes.slice(3)) {
    assert.equal(event.payload.error_code, "tool_execution_failed");
    assert.deepEqual(event.payload.details, {});
  }
  assert.match(JSON.stringify(outcomes[3]!.payload.content), /RPC unavailable/);
  assert.match(JSON.stringify(outcomes[4]!.payload.content), /invalid Python tool response/);

  const records = (await readFile(sessionPath, "utf8")).trim().split("\n").map((line) => JSON.parse(line));
  const messages = records.filter((record) => record.message?.role === "toolResult").map((record) => record.message);
  assert.deepEqual(messages.map((message) => message.isError), [true, true, false, true, true]);
  assert.deepEqual(messages[0].details, { ...failureDetails, resultCategory: "failure" });
  assert.match(JSON.stringify(messages[1].content), /no new information/);
  assert.match(JSON.stringify(requests.at(-1)), /GPU is unsupported/);
  await close();

  // Pre-extension transcripts have no category; their recorded status is authoritative.
  for (const message of messages) delete message.details.resultCategory;
  await writeFile(sessionPath, records.map((record) => JSON.stringify(record)).join("\n") + "\n");
  runtime = new PiAgentRuntime(peer);
  await runtime.handle("start", start);
  await run("run-2");
  const restored = (await readFile(sessionPath, "utf8")).trim().split("\n")
    .map((line) => JSON.parse(line)).filter((record) => record.message?.role === "toolResult");
  assert.deepEqual(restored.map((record) => record.message.isError), messages.map((message) => message.isError));
  assert.deepEqual(restored[0].message.details, failureDetails);
});

test("only a published registered report can settle a read-only handoff without model review", { timeout: 30000 }, async (context) => {
  const root = await realpath(await mkdtemp(join(tmpdir(), "pi-report-handoff-")));
  await Promise.all([mkdir(join(root, "public_data")), mkdir(join(root, "skills")),
    mkdir(join(root, "pi", "terminal-output"), { recursive: true })]);
  context.after(() => rm(root, { recursive: true, force: true }));
  let reply = "";
  let reviews = 0;
  const server = createServer(async (request, response) => {
    const body = await readJson(request);
    if (JSON.stringify(body.messages).includes("Review whether the assistant can end the current work.")) {
      reviews++;
      sendText(response, JSON.stringify({ continue: false, next_action: "" }));
    } else sendText(response, reply);
  });
  await new Promise<void>(resolve => server.listen(0, "127.0.0.1", resolve));
  context.after(() => server.close());
  const address = server.address() as AddressInfo;
  let finish!: (event: RunnerEvent) => void;
  const runtime = new PiAgentRuntime({
    emit(event: RunnerEvent) {
      if (event.kind === "run.finished") finish(event);
    },
    request: async () => ({}),
  } as unknown as JsonlRpcPeer);
  closeAfterTest(context, runtime);
  await runtime.handle("start", {
    session_id: "project-handoff", workspace_root: root, project_dialogue: true,
    terminal_backend: "os-sandbox", session_path: join(root, "session.jsonl"),
    system_prompt: "Explain the report.", skill_root: join(root, "skills"), tool_allowlist: [], tools: [],
    model: { provider: "openai", id: "custom-chat-model", api_key: "test-key",
      base_url: `http://127.0.0.1:${address.port}/v1` },
  });
  const marker = "[[echomind:reply]]";
  const link = "[Eval report](#echomind-report=v1438)";
  const cases = [
    ["report_handoff", "succeeded", marker + "See " + link, 0],
    ["project_continue", "succeeded", marker + link, 1],
    ["report_handoff", "failed", marker + link, 1],
    ["report_handoff", "succeeded", marker + link.replace("1438", "1439"), 1],
    ["report_handoff", "succeeded", marker + link.replace("1438", "1438&file=v1439"), 1],
    ["report_handoff", "succeeded", marker + "`" + link + "`", 1],
    ["report_handoff", "succeeded", link, 1],
  ] as const;
  for (const [index, [kind, status, answer, expected]] of cases.entries()) {
    reply = answer;
    const before = reviews;
    const finished = new Promise<RunnerEvent>(resolve => { finish = resolve; });
    await runtime.handle("notify", { run_id: "callback:report:" + index, content: "Share this report.",
      details: { kind, stage_kind: "eval", task_id: "report-handoff:v1438", status } });
    const end = await finished;
    assert.equal((end.payload.outcome as { status: string }).status, "completed");
    assert.equal(reviews - before, expected, "review calls for case " + index);
  }
});

test("completion review carries unfinished work through tools in the same run", { timeout: 15000 }, async (context) => {
  const root = await realpath(await mkdtemp(join(tmpdir(), "pi-completion-review-")));
  await Promise.all([mkdir(join(root, "public_data")), mkdir(join(root, "skills")),
    mkdir(join(root, "pi", "terminal-output"), { recursive: true })]);
  context.after(() => rm(root, { recursive: true, force: true }));
  let mainCalls = 0;
  let reviewCalls = 0;
  const server = createServer(async (request, response) => {
    const body = await readJson(request);
    if (JSON.stringify(body.messages).includes("Review whether the assistant can end the current work.")) {
      reviewCalls++;
      sendText(response, JSON.stringify({
        continue: mainCalls === 1,
        next_action: "Write public_data/result.txt with the verified result.",
      }));
    } else if (++mainCalls === 1) {
      sendText(response, "[[echomind:reply]]I will create the requested result.");
    } else if (mainCalls === 2) {
      sendToolCall(response, "write", { path: "public_data/result.txt", content: "verified" }, "write-result");
    } else {
      sendText(response, "[[echomind:reply]]Created and verified the requested result.");
    }
  });
  await new Promise<void>(resolve => server.listen(0, "127.0.0.1", resolve));
  context.after(() => server.close());
  const address = server.address() as AddressInfo;
  const events: RunnerEvent[] = [];
  let finish!: () => void;
  const finished = new Promise<void>(resolve => { finish = resolve; });
  const peer = {
    emit(event: RunnerEvent) {
      events.push(event);
      if (event.kind === "run.finished") finish();
    },
    request: async () => ({}),
  } as unknown as JsonlRpcPeer;
  const runtime = new PiAgentRuntime(peer);
  closeAfterTest(context, runtime);
  await runtime.handle("start", {
    session_id: "completion-review", workspace_root: root,
    session_path: join(root, "session.jsonl"), terminal_backend: "os-sandbox",
    preparation_dialogue: true, system_prompt: "Complete the requested work.",
    skill_root: join(root, "skills"),
    model: { provider: "openai", id: "custom-chat-model", api_key: "test-key",
      base_url: `http://127.0.0.1:${address.port}/v1` },
    tool_allowlist: ["write"], tools: [],
  });
  await runtime.handle("prompt", {
    run_id: "long-task", content: [{ type: "text", text: "Create the result file." }],
  });
  await finished;
  assert.equal(reviewCalls, 2, JSON.stringify({ mainCalls, reviewCalls, events }));
  assert.equal(await readFile(join(root, "public_data/result.txt"), "utf8"), "verified");
  assert.equal(mainCalls, 3);
  assert.equal(reviewCalls, 2);
  assert.equal(events.filter(event => event.kind === "run.finished").length, 1);
  assert.equal(events.filter(event => event.kind === "message.started" && event.payload.role === "user").length, 1);
});

test("a platform callback in project preparation publishes its marked reply", { timeout: 15000 }, async (context) => {
  const root = await realpath(await mkdtemp(join(tmpdir(), "pi-project-callback-")));
  await Promise.all([mkdir(join(root, "public_data")), mkdir(join(root, "skills")),
    mkdir(join(root, "pi", "terminal-output"), { recursive: true })]);
  context.after(() => rm(root, { recursive: true, force: true }));
  const answer = "评测失败，已修正输入并提交新任务 2352。";
  const server = createServer(async (request, response) => {
    await readJson(request);
    sendText(response, `[[echomind:reply]]${answer}`);
  });
  await new Promise<void>(resolve => server.listen(0, "127.0.0.1", resolve));
  context.after(() => server.close());
  const address = server.address() as AddressInfo;
  const events: RunnerEvent[] = [];
  let finish!: () => void;
  const finished = new Promise<void>(resolve => { finish = resolve; });
  const runtime = new PiAgentRuntime({
    emit(event: RunnerEvent) {
      events.push(event);
      if (event.kind === "run.finished") finish();
    },
    request: async () => ({}),
  } as unknown as JsonlRpcPeer);
  closeAfterTest(context, runtime);
  await runtime.handle("start", {
    session_id: "project-preparation", workspace_root: root,
    terminal_backend: "os-sandbox", session_path: join(root, "session.jsonl"),
    preparation_dialogue: true, project_dialogue: false, system_prompt: "Report the result.",
    skill_root: join(root, "skills"), tool_allowlist: [], tools: [],
    model: { provider: "openai", id: "custom-chat-model", api_key: "test-key",
      base_url: `http://127.0.0.1:${address.port}/v1` },
  });
  await runtime.handle("notify", {
    run_id: "callback:2351:failed", content: "The evaluation failed.",
    details: { task_id: "2351", public_project_reply: true },
  });
  await finished;
  const published = events.filter(event => event.kind === "message.completed" && event.payload.project_reply);
  assert.deepEqual(published.map(event => [event.taskId, event.payload.project_reply]), [["2351", answer]]);
});

async function readJson(request: IncomingMessage): Promise<JsonObject> {
  let body = "";
  for await (const chunk of request) body += String(chunk);
  return JSON.parse(body) as JsonObject;
}

function sendToolCall(response: ServerResponse, name: string, args: JsonObject, id: string): void {
  sendEvents(response, [
    chunk({ role: "assistant" }, null),
    chunk({ tool_calls: [{ index: 0, id, type: "function", function: { name, arguments: "" } }] }, null),
    chunk({ tool_calls: [{ index: 0, function: { arguments: JSON.stringify(args) } }] }, null),
    chunk({}, "tool_calls"),
  ]);
}

function sendText(response: ServerResponse, text: string, finishReason: JsonValue = "stop"): void {
  sendEvents(response, [chunk({ role: "assistant" }, null), chunk({ content: text }, null), chunk({}, finishReason)]);
}

function chunk(delta: JsonObject, finishReason: JsonValue): JsonObject {
  return {
    id: "chatcmpl-test",
    object: "chat.completion.chunk",
    created: 1,
    model: "custom-chat-model",
    choices: [{ index: 0, delta, finish_reason: finishReason }],
  };
}

function sendEvents(response: ServerResponse, events: JsonObject[]): void {
  response.writeHead(200, { "content-type": "text/event-stream" });
  for (const event of events) response.write(`data: ${JSON.stringify(event)}\n\n`);
  response.end("data: [DONE]\n\n");
}

test("a gateway failure mid tool call retries the model without replaying a tool", { timeout: 15000 }, async context => {
  const workspace = await realpath(await mkdtemp(join(tmpdir(), "pi-stream-retry-")));
  context.after(() => rm(workspace, { recursive: true, force: true }));
  await mkdir(join(workspace, "skills"));
  const requests: JsonObject[] = [];
  const server = createServer(async (request, response) => {
    requests.push(await readJson(request));
    if (requests.length === 1) {
      sendToolCall(response, "check_batch", {}, "completed-check");
    } else if (requests.length === 2) {
      sendEvents(response, [
        chunk({ role: "assistant" }, null),
        chunk({ tool_calls: [{ index: 0, id: "unfinished-call", type: "function",
          function: { name: "check_batch", arguments: '{"batch":"incomplete' } }] }, null),
        { error: { message: "Upstream request failed" } },
      ]);
    } else {
      sendText(response, "Recovered using the original evidence.");
    }
  });
  await new Promise<void>(resolve => server.listen(0, "127.0.0.1", resolve));
  context.after(() => server.close());
  const calls: JsonObject[] = [];
  const finished = Promise.withResolvers<JsonObject>();
  const runtime = new PiAgentRuntime({
    request: async (method: string, params: JsonObject) => {
      assert.equal(method, "tool.execute");
      calls.push(params);
      return { is_error: true, content: [{ type: "text", text: "Use the Init batch" }], details: {} };
    },
    emit(event: RunnerEvent) {
      if (event.kind === "run.finished") finished.resolve(event.payload.outcome as JsonObject);
    },
  } as unknown as JsonlRpcPeer);
  closeAfterTest(context, runtime);
  await runtime.handle("start", {
    session_id: "retry-session", workspace_root: workspace, terminal_backend: "sandbox",
    session_path: join(workspace, "pi/session.jsonl"), skills_directory: join(workspace, "skills"), skill_roots: [],
    system_prompt: "Check a batch.",
    model: { provider: "openai", id: "custom-chat-model", api_key: "test",
      base_url: `http://127.0.0.1:${(server.address() as AddressInfo).port}/v1` },
    tools: [{ name: "check_batch", description: "Check evidence.", input_schema: { type: "object", properties: {} } }],
  });
  await runtime.handle("prompt", { run_id: "review", content: [{ type: "text", text: "Check." }] });
  assert.equal((await finished.promise).status, "completed");
  assert.equal(calls.length, 1);
  assert.equal(requests.length, 3);
  const recovered = JSON.stringify(requests.at(-1)?.messages);
  assert.match(recovered, /Use the Init batch/);
  assert.doesNotMatch(recovered, /unfinished-call|incomplete/);
});
