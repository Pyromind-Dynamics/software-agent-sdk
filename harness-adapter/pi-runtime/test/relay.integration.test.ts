import assert from "node:assert/strict";
import { rm } from "node:fs/promises";
import type { ServerResponse } from "node:http";
import test, { type TestContext } from "node:test";
import type { AgentSession } from "@earendil-works/pi-coding-agent";
import { PiAgentRuntime } from "../src/agent-runtime.js";
import type { JsonObject } from "../src/protocol.js";
import { eventually, fixture, frame, text } from "./fixtures/no-spin.js";

function call(response: ServerResponse, name: string, args: object, publicText?: string) {
  response.writeHead(200, { "content-type": "text/event-stream" });
  frame(response, { role: "assistant", content: publicText, tool_calls: [{
    index: 0, id: name, type: "function", function: { name, arguments: JSON.stringify(args) },
  }] });
  frame(response, {}, "tool_calls");
  response.end("data: [DONE]\n\n");
}

async function pair(t: TestContext, next: (step: number, response: ServerResponse) => void,
  businessTools: Record<string, (args: JsonObject) => string> = {}, focused = false) {
  t.mock.method(process, "exit", () => undefined);
  const turns: string[] = [];
  let reviews = 0;
  const f = await fixture(t, (body, response) => {
    if (JSON.stringify(body.messages[0]).includes("Review whether the assistant")) {
      reviews++;
      return text(response, '{"continue":false,"next_action":""}');
    }
    turns.push(JSON.stringify(body));
    next(turns.length, response);
  });
  const jobs: string[] = [];
  const pending = new Set<string>();
  const projectRuns = new Set<string>();
  const artifacts = new Map<string, string>();
  t.mock.method(f.peer, "request", async (method: string, params: JsonObject) => {
    if ((focused || businessTools.record_plan_task) && method === "preparation.version") return 7;
    if (method === "tool.execute") {
      if (params.tool_name === "plan_validate") assert.equal(params.preparation_revision, 7);
      const result = businessTools[String(params.tool_name)](params.arguments as JsonObject);
      return { is_error: false, content: [{ type: "text", text: result }],
        ...(params.tool_name === "record_plan_task" && {details: JSON.parse(result)}) };
    }
    if (method === "external_task.waiting") return { task_ids: [...pending] };
    if (method === "execution.can_settle_turn") return { can_settle: projectRuns.has(String(params.run_id)) ||
      (projectRuns.has("train-start") && String(params.run_id).startsWith("callback:start:succeeded:")) };
    if (method === "input.request") return {
      status: "answered", answers: [{ question_id: "measure", option_id: "recall" }],
    };
    throw new Error(method);
  });
  let runtime: PiAgentRuntime;
  async function start(development: boolean, defer = false) {
    runtime = new PiAgentRuntime(f.peer);
    await runtime.handle("start", {
      ...f.config, system_prompt: "PLATFORM_PRIVATE", tool_catalog: focused ? "focused" : "legacy",
      tools: Object.keys(businessTools).map(name => ({ name, description: name, input_schema: { type: "object" } })),
      tool_allowlist: ["read", "terminal", "ask_user", ...Object.keys(businessTools)],
      user_input: { enabled: true, tool: { input_schema: {
        type: "object", properties: { questions: { type: "array", items: { type: "object" } } },
      } } },
      session_relay: { system_prompt: "MAIN_PRIVATE",
        tool_allowlist: focused ? ["read", "ask_user", "write", "edit", "terminal"] : ["read", "ask_user"],
        skill_allowlist: [] },
      preparation_dialogue: !development, project_dialogue: development, queue_user_messages: development,
      await_external_tasks: true, turn_settlement_enabled: development,
      defer_automatic_turns: defer,
    });
    const { main, session: platform } = runtime as unknown as { main: AgentSession; session: AgentSession };
    const read = main.agent.state.tools.find(tool => tool.name === "read")!;
    t.mock.method(read, "execute", async (_id: string, args: { path: string }) => {
      const content = artifacts.get(args.path);
      if (!content) throw new Error("Missing test artifact " + args.path);
      return { content: [{ type: "text", text: content }], details: {} };
    });
    const terminal = platform.agent.state.tools.find(tool => tool.name === "terminal")!;
    t.mock.method(terminal, "execute", async (_id: string, args: { command: string }) => {
      jobs.push(args.command);
      pending.add(args.command);
      return { content: [{ type: "text", text: "PRIVATE_SDK_LOG" }], details: {} };
    });
  }
  t.after(async () => {
    await runtime.handle("close", {});
    await new Promise<void>(done => setImmediate(done));
    await rm(f.root, { recursive: true, force: true });
  });
  await start(false);
  return {
    ...f, turns, jobs, pending, projectRuns, artifacts, reviews: () => reviews,
    get sessions() { return runtime as unknown as { main: AgentSession; session: AgentSession }; },
    busy: () => runtime.handle("session.has_pending_work", {}),
    restart: async (defer = false) => {
      await runtime.handle("close", {});
      await new Promise<void>(done => setImmediate(done));
      await start(true, defer);
    },
    recover: (root: string, params: JsonObject) => runtime.handle("turn.recover", {
      run_id: "recovery:1", recovery_id: "repair", root_run_id: root, previous_run_id: root,
      project: true, ...params,
    }),
    cancel: () => runtime.handle("cancel", {}),
    prompt: (id: string, value: string, immediate = false) => runtime.handle("prompt",
      { run_id: id, content: [{ type: "text", text: value }], immediate }),
    notify: (id: string, details: JsonObject, content: string) => runtime.handle("notify",
      { run_id: "callback:" + id + ":succeeded", content, resume_interrupted: true,
        details: { task_id: id, resume_interrupted: true, ...details } }),
    settled: (n: number) => eventually(() => f.events.filter(e => e.kind === "run.finished").length === n),
  };
}

test("Main delivers a reply when old assistants retained after compaction lack usage", async t => {
  const f = await pair(t, (_, response) => text(response, "[[echomind:reply]]Still active."));
  const log = f.sessions.main.sessionManager;
  const tail = log.appendMessage({
    role: "assistant", content: [{ type: "text", text: "Legacy turn" }], stopReason: "stop", timestamp: 1,
  } as import("@earendil-works/pi-ai").AssistantMessage);
  log.appendCompaction("Earlier context", tail, 100_000);
  await f.prompt("continue", "Continue.");
  await f.settled(1);
  assert.ok(f.events.some(e => e.kind === "message.completed" && e.payload.preparation_reply === "Still active."));
  assert.equal((f.events.find(e => e.kind === "run.finished")?.payload.outcome as JsonObject).status, "completed");
});

test("a user turn in Main cancels Platform's pending idle summary", async t => {
  let background: ServerResponse | undefined;
  const f = await pair(t, (step, response) => {
    if (step === 1) return call(response, "handoff_to_platform", { objective: "Run baseline" });
    if (step === 2) return call(response, "terminal", { command: "init" });
    if (step === 3) { background = response; return; }
    text(response, "[[echomind:reply]]No further training.");
  });
  const platform = f.sessions.session;
  for (let i = 0; i < 4; i++) {
    platform.sessionManager.appendMessage({ role: "user", content: "Private execution " + i, timestamp: i });
  }
  const keep = platform.settingsManager.getCompactionKeepRecentTokens(platform.model);
  platform.sessionManager.appendCustomMessageEntry("pyromind.handoff", "Recent delegation".padEnd(4 * keep), false);
  t.mock.method(platform, "getContextUsage", () => ({ tokens: 85_000, contextWindow: 128_000, percent: 66 }));
  await f.prompt("request", "Study the baseline");
  await f.settled(1);
  await eventually(() => !!background);
  assert.match(f.turns[2], /Private execution 3/);
  assert.doesNotMatch(f.turns[2], /Recent delegation|PRIVATE_SDK_LOG/);
  await f.prompt("limit", "No further training.");
  await f.settled(2);
  await eventually(() => !!background?.destroyed);
  assert.doesNotMatch(f.turns[3], /Private execution|PRIVATE_SDK_LOG/);
  assert.deepEqual(f.jobs, ["init"]);
});

test("a delegated Init yields for Studio, returns to Main once, and survives phase restart", async t => {
  const f = await pair(t, (step, response) => {
    if (step === 1) return call(response, "handoff_to_platform", { objective: "Run baseline" }, "[[echomind:reply]]Compare recall.");
    if (step === 2) return call(response, "terminal", { command: "init" }, "[[echomind:reply]]Checking the inputs.");
    if (step === 3) return call(response, "handoff_to_main", { summary: "Recall 0.7", artifacts: ["results/report.json"] });
    if (step === 4) return text(response, "[[echomind:reply]]Review the missed samples.");
    if (step === 5) return call(response, "terminal", { command: "train" });
    if (step === 6) return call(response, "terminal", { command: "eval" }, "[[echomind:reply]]Comparing the new results.");
    if (step === 7) return call(response, "handoff_to_main", { summary: "Recall 0.9" });
    text(response, "[[echomind:reply]]Recall improved.");
  });
  await f.prompt("request", "Study difficult samples.");
  await f.settled(1);
  assert.deepEqual(f.jobs, ["init"]);
  assert.equal(f.reviews(), 0);
  assert.match(f.turns[0], /MAIN_PRIVATE/);
  assert.doesNotMatch(f.turns[0], /PLATFORM_PRIVATE|handoff_to_main/);
  const handoff = f.sessions.main.getToolDefinition("handoff_to_platform")!;
  assert.match(handoff.description, /Transfer control.*context is shared automatically/);
  assert.doesNotMatch(handoff.description, /GPU jobs|constraints|engineer|owns implementation/i);
  const back = f.sessions.session.getToolDefinition("handoff_to_main")!;
  assert.deepEqual(back.parameters.required, ["summary"]);
  assert.deepEqual(Object.keys(back.parameters.properties).sort(), ["artifacts", "question", "summary"]);
  assert.match(f.turns[1], /Study difficult samples/);
  assert.doesNotMatch(f.turns[1], /MAIN_PRIVATE/);
  const updates = () => f.events.filter(e => e.kind === "message.completed" && e.payload.intermediate);
  assert.deepEqual(updates().map(e => e.payload.preparation_reply), ["Compare recall.", "Checking the inputs."]);
  assert.ok(f.events.indexOf(updates()[1]) < f.events.findIndex(e =>
    e.kind === "tool.started" && e.payload.tool_name === "terminal"));
  f.pending.clear();
  const init = () => f.notify("preparation-evidence:01", {kind: "preparation_evidence"}, "Init verified.");
  await init();
  await f.settled(2);
  assert.match(f.turns[2], /Init verified/);
  assert.match(f.turns[3], /results\/report.json/);
  assert.doesNotMatch(f.turns[3], /PRIVATE_SDK_LOG|Init verified/);
  assert.equal(f.reviews(), 1);
  await f.restart();
  await init();
  await f.notify("start", {kind: "project_start", stage_kind: "train"}, "Start approved plan");
  await f.settled(3);
  assert.match(f.turns[4], /PRIVATE_SDK_LOG/);
  f.pending.clear();
  await f.notify("train", {kind: "workflow_run", stage_kind: "train"}, "Training done");
  await f.settled(4);
  f.pending.clear();
  await f.notify("eval", {kind: "evaluation", stage_kind: "eval"}, "Checkpoint done");
  await f.settled(5);
  assert.deepEqual(f.jobs, ["init", "train", "eval"]);
  assert.deepEqual(updates().map(e => e.payload.project_reply).filter(Boolean), ["Comparing the new results."]);
  assert.equal(f.events.filter(e => e.payload.project_reply === "Recall improved.").length, 1);
  assert.equal(f.turns.length, 8);
  assert.match(f.turns[7], /Recall 0.7/);
  assert.match(f.turns[7], /Recall 0.9/);
  assert.doesNotMatch(f.turns[7], /PRIVATE_SDK_LOG|Training done|Checkpoint done/);
  assert.equal(f.events.filter(e => e.kind === "agent.started").length, 5);
  assert.equal(f.reviews(), 2);
});

for (const phase of ["preparation", "project"] as const) {
  test(`${phase} Dataset returns the review link and resumes the same project after human review`, async t => {
    const url = "https://portal.example/label_studio/sso?target=/projects/42/data";
    const link = `[Open review](${url})`;
    const create = { operation: "create", adapter: "jsonl", dataset_path: "/workspace/prelabels/processed.jsonl",
      label_config_path: "public_data/labels.xml" };
    const review = { operation: "export", project_ref: "ref-42", include_review_evidence: true };
    const operations: JsonObject[] = [];
    const f = await pair(t, (step, response) => {
      if (step === 1) return call(response, "handoff_to_platform", { objective: "Prelabel and open human review" });
      if (step === 2) return call(response, "terminal", { command: "prelabel" });
      if (step === 3) return call(response, "label_studio_project", create);
      if (step === 4) return call(response, "handoff_to_main", { summary: `Review two samples at ${url}` });
      if (step === 5) return text(response, "[[echomind:reply]]" + link);
      if (step === 6) return call(response, "handoff_to_platform", { objective: "Check the reviewed labels" });
      if (step === 7) return call(response, "label_studio_project", review);
      if (step === 8) return call(response, "handoff_to_main", { summary: "One unresolved sample" });
      text(response, "[[echomind:reply]]One unresolved sample");
    }, { label_studio_project: args => {
      operations.push(args);
      return args.operation === "create" ? `project_ref=ref-42 open_url=${url}` : "PRIVATE_REVIEW_EVIDENCE";
    } });
    if (phase === "project") await f.restart();
    await f.prompt("request", "Prepare labels for review");
    await f.settled(1);
    assert.deepEqual(operations, []);
    f.pending.clear();
    await f.notify("819", { kind: "data_preparation", public_project_reply: true,
      ...(phase === "project" && { stage_kind: "dataset" }) }, "Prelabels ready.");
    await f.settled(2);
    assert.deepEqual(operations, [create]);
    assert.ok(f.turns[4].includes(url));
    const published = f.events.filter(e => e.taskId === "819" && e.payload.project_reply);
    assert.deepEqual(published.map(e => e.payload.project_reply), [link]);
    assert.equal(f.events.filter(e => e.payload.message_id === published[0].payload.message_id)
      .map(e => e.payload.project_reply_delta).join(""), link);
    if (phase === "project") await f.restart();
    await f.prompt("review", "Review submitted. Sync the results.");
    await f.settled(3);
    assert.deepEqual(operations, [create, review]);
    assert.deepEqual(f.jobs, ["prelabel"]);
    assert.match(f.turns[6], /project_ref=ref-42/);
    assert.match(f.turns[7], /PRIVATE_REVIEW_EVIDENCE/);
    assert.doesNotMatch(f.turns[8], /PRIVATE_REVIEW_EVIDENCE|label_studio_project|PRIVATE_SDK_LOG/);
    assert.ok(f.events.some(e => e.payload[`${phase}_reply`] === "One unresolved sample"));
  });
}

test("a registered report stays read-only; the scheduler returns the completed round to Main exactly once", async t => {
  const f = await pair(t, (step, response) => {
    if (step === 1) return text(response, "[[echomind:reply]][Evaluation](#echomind-report=v9)");
    if (step === 2) return call(response, "handoff_to_platform",
      { objective: "Prepare a revised comparison for review" }, "[[echomind:reply]]The original hypothesis failed.");
    return text(response, "[[echomind:reply]]Draft ready for confirmation.");
  });
  await f.restart();
  await f.notify("report-handoff:v9", { kind: "report_handoff", status: "succeeded",
    origin: "scheduler", stage_kind: "eval" }, "Publish the registered evaluation");
  await f.settled(1);
  assert.match(f.turns[0], /PLATFORM_PRIVATE/);
  assert.doesNotMatch(f.turns[0], /handoff_to_main|handoff_to_platform/);
  const review = () => f.notify("iteration-review:project:3", {
    kind: "iteration_review", origin: "scheduler", recipient: "dialogue",
  }, "Registered results: recall fell from 0.8 to 0.7");
  await review();
  await f.settled(2);
  assert.match(f.turns[1], /MAIN_PRIVATE/);
  assert.match(f.turns[1], /recall fell from 0.8 to 0.7/);
  assert.doesNotMatch(f.turns[1], /PLATFORM_PRIVATE|Publish the registered evaluation/);
  assert.match(f.turns[2], /PLATFORM_PRIVATE/);
  assert.match(f.turns[2], /Prepare a revised comparison for review/);
  assert.equal(f.events.filter(e => e.payload.project_reply === "The original hypothesis failed.").length, 1);
  assert.equal(f.events.filter(e => e.kind === "message.completed" && e.payload.role === "user").length, 0);
  await f.restart();
  assert.equal((await review() as JsonObject).duplicate, true);
  assert.equal(f.turns.length, 3);
  assert.deepEqual(f.jobs, []);
});

test("a validity concern interrupts execution; Main can keep or replace the approach before work resumes", async t => {
  for (const decision of ["Keep the approved method", "Revise the method for review"]) {
    await t.test(decision, async t => {
      const f = await pair(t, (step, response) => {
        if (step === 1) return call(response, "handoff_to_main", {
          summary: "The control and trial use different sampling units.",
          artifacts: ["public_data/audit.json"],
          question: "The scores may not be comparable. How should we proceed?",
        });
        if (step === 2) return call(response, "handoff_to_platform", { objective: decision });
        return text(response, "[[echomind:reply]]Decision received.");
      });
      await f.restart();
      await f.notify("check-inputs", { kind: "project_continue", stage_kind: "train" }, "Verify the inputs");
      await f.settled(1);
      assert.match(f.turns[0], /PLATFORM_PRIVATE/);
      assert.match(f.turns[1], /MAIN_PRIVATE/);
      assert.match(f.turns[1], /different sampling units/);
      assert.match(f.turns[1], /audit.json/);
      assert.match(f.turns[1], /may not be comparable/);
      assert.match(f.turns[2], /PLATFORM_PRIVATE/);
      assert.ok(f.turns[2].includes(decision));
      assert.equal(f.turns.length, 3);
      assert.deepEqual(f.jobs, []);
    });
  }
});

test("an experiment can revisit its baseline and analyze new data across rounds", async t => {
  const report = "public_data/round-two.jsonl";
  const f = await pair(t, (step, response) => {
    if (step === 1) return call(response, "handoff_to_main", { summary: "Round one recall 0.80" });
    if (step === 2) return text(response, "[[echomind:reply]]Review rare classes.");
    if (step === 3) return call(response, "handoff_to_platform", { objective: "Recheck baseline on split B" });
    if (step === 4) return call(response, "terminal", { command: "init-split-B" });
    if (step === 5) return call(response, "handoff_to_main", { summary: "Split B verified", artifacts: [report] });
    if (step === 6) return call(response, "read", { path: report }, "[[echomind:reply]]Checking the new split.");
    text(response, "[[echomind:reply]]Rare classes need more coverage.");
  });
  await f.restart();
  await f.notify("round-1", { kind: "evaluation", stage_kind: "eval" }, "First checkpoint receipt");
  await f.settled(1);
  await f.restart();
  await f.notify("requirement:round-2", { kind: "requirement", origin: "user" }, "Reassess the base model.");
  await f.settled(2);
  assert.deepEqual(f.jobs, ["init-split-B"]);
  assert.match(f.turns[3], /First checkpoint receipt/);
  assert.match(f.turns[3], /Reassess the base model/);
  f.pending.clear();
  f.artifacts.set(report, '{"rare_class_misses":7}');
  await f.notify("round-2", { kind: "evaluation", stage_kind: "init" }, "Second baseline receipt");
  await f.settled(3);
  assert.equal(f.turns.length, 7);
  assert.match(f.turns[6], /Round one recall 0.80/);
  assert.match(f.turns[6], /Split B verified/);
  assert.match(f.turns[6], /rare_class_misses/);
  assert.doesNotMatch(f.turns[6], /PRIVATE_SDK_LOG|checkpoint receipt|baseline receipt/);
  assert.equal(f.events.filter(e => e.kind === "message.completed" && e.payload.project_reply === "Checking the new split.").length, 1);
  assert.equal(f.events.filter(e => e.payload.project_reply === "Rare classes need more coverage.").length, 1);
});

test("an immediate correction preempts a stale platform call, queued user requirements reach Main", async t => {
  let delayed: ServerResponse | undefined;
  const f = await pair(t, (step, response) => {
    if (step === 1) return call(response, "handoff_to_platform", { objective: "Evaluate" });
    if (step === 2) { delayed = response; return; }
    text(response, "[[echomind:reply]]Understood");
  });
  await f.prompt("request", "Check accuracy");
  await eventually(() => !!delayed);
  await f.prompt("adjust", "Do not run inference", true);
  call(delayed!, "terminal", { command: "stale" });
  await f.settled(1);
  assert.deepEqual(f.jobs, []);
  assert.deepEqual(f.events.filter(e => e.payload.message_id === "immediate:adjust").map(e => e.kind),
    ["message.started", "message.completed"]);
  assert.match(f.turns[2], /Do not run inference/);
  assert.match(f.turns[2], /MAIN_PRIVATE/);
  await f.notify("requirement:more", {kind: "requirement", origin: "user"}, "Review recall");
  await f.settled(2);
  assert.match(f.turns[3], /MAIN_PRIVATE/);
  await f.notify("requirement:extension", {kind: "requirement", origin: "scheduler"}, "Plan extended");
  await f.settled(3);
  assert.match(f.turns[4], /PLATFORM_PRIVATE/);
  assert.match(f.turns[4], /Review recall/);
});

test("both sessions resume ask_user and distinguish proposed options from selected answers", async t => {
  const questions = [{ id: "measure", prompt: "Optimize which metric?", options: [
    { id: "recall", label: "Selected metric" }, { id: "cost", label: "Alternative metric" },
  ] }];
  const f = await pair(t, (step, response) => {
    if (step === 1 || step === 3) return call(response, "ask_user", { questions });
    if (step === 2) return call(response, "handoff_to_platform", { objective: "Inspect predictions" });
    if (step === 4) return call(response, "handoff_to_main", { summary: "Measured recall" });
    text(response, "[[echomind:reply]]Done");
  });
  await f.prompt("input", "Check metrics");
  await f.settled(1);
  assert.equal(f.turns.length, 5);
  assert.match(f.turns[1], /MAIN_PRIVATE/);
  assert.match(f.turns[2], /Selected metric/);
  const content = JSON.parse(f.turns[2]).messages.at(-1).content;
  const changes = JSON.parse((typeof content === "string" ? content : content[0].text).split("\n")[1]);
  const question = changes.find(item => item.type === "toolCall");
  const answer = changes.find(item => item.type === "toolResult");
  assert.deepEqual(question.arguments.questions, questions);
  assert.equal(question.id, answer.toolCallId);
  assert.match(answer.content[0].text, /Selected metric/);
  assert.doesNotMatch(answer.content[0].text, /Alternative metric/);
  assert.match(f.turns[3], /PLATFORM_PRIVATE/);
  assert.match(f.turns[4], /Measured recall/);
  assert.equal(f.reviews(), 1);
});

test("empty handoffs share Main tool history once in both phases, never in reverse", async t => {
  const f = await pair(t, (step, response) => {
    if (step === 1) return call(response, "read", { path: "public_data/source" });
    if (step === 2) return call(response, "handoff_to_platform", {});
    if (step === 3) return call(response, "terminal", { command: "init" });
    if (step === 4) return call(response, "handoff_to_main", { summary: "Baseline ready" });
    if (step === 5) return call(response, "read", { path: "public_data/audit" });
    if (step === 6) return text(response, "[[echomind:reply]]Plan ready.");
    if (step === 7) return call(response, "handoff_to_main", { summary: "Check split" });
    if (step === 8) return call(response, "read", { path: "public_data/split" });
    if (step === 9) return call(response, "handoff_to_platform", {});
    if (step === 10) return call(response, "handoff_to_main", { summary: "Split verified" });
    text(response, "[[echomind:reply]]Done.");
  });
  const schema = "SOURCE_SCHEMA\n" + "row\n".repeat(1500) + "END_OF_SCHEMA";
  const credential = String((f.config.model as JsonObject).api_key);
  f.artifacts.set("public_data/source", schema + "\n" + credential);
  f.artifacts.set("public_data/audit", "AUDIT_RESULT");
  f.artifacts.set("public_data/split", "SPLIT_RESULT");
  await f.prompt("request", "Inspect the data and train.");
  await f.settled(1);
  assert.match(f.turns[2], /public_data\/source.*SOURCE_SCHEMA.*END_OF_SCHEMA/);
  assert.equal(f.turns[2].includes(credential), false);
  f.pending.clear();
  await f.notify("baseline", { kind: "preparation_evidence" }, "PRIVATE_BASELINE_CALLBACK");
  await f.settled(2);
  await f.restart();
  await f.notify("approval", { kind: "project_start", stage_kind: "train" }, "PRIVATE_START_CALLBACK");
  await f.settled(3);
  assert.equal(f.turns.length, 11);
  for (const turn of [2, 9]) {
    const content = JSON.parse(f.turns[turn]).messages.at(-1).content;
    const handoff = typeof content === "string" ? content : content[0].text;
    assert.match(handoff, /Main's conversation updates/);
    assert.doesNotMatch(handoff, /"objective"|"references"|\n\{\}$/);
  }
  assert.match(f.turns[6], /AUDIT_RESULT.*PRIVATE_START_CALLBACK/);
  for (const value of ["SOURCE_SCHEMA", "AUDIT_RESULT", "SPLIT_RESULT"]) {
    assert.equal(f.turns[9].split(value).length, 2, value);
  }
  assert.match(f.turns[10], /Baseline ready.*Split verified/);
  assert.doesNotMatch(f.turns[10], /PRIVATE_SDK_LOG|PRIVATE_BASELINE_CALLBACK|PRIVATE_START_CALLBACK/);
  assert.deepEqual(f.jobs, ["init"]);
});

test("cancellation stops an active Platform loop without replaying the goal on attach", async t => {
  const f = await pair(t, (step, response) => {
    if (step === 1) return call(response, "handoff_to_platform", { objective: "Inspect data" });
    if (step !== 2) text(response, "[[echomind:reply]]New request");
  });
  await f.prompt("cancelled", "Inspect my data");
  await eventually(() => f.turns.length === 2);
  await f.cancel();
  await f.settled(1);
  await f.restart();
  await f.prompt("other", "What can we learn?");
  await f.settled(2);
  assert.equal(f.turns.length, 3);
  assert.match(f.turns[2], /MAIN_PRIVATE/);
  assert.equal((f.events.find(e => e.kind === "run.finished")?.payload.outcome as JsonObject).status, "cancelled");
});

test("an interrupted callback resumes on the receiving session and settles once", async t => {
  const f = await pair(t, (step, response) => {
    if (step === 1) return call(response, "handoff_to_main", { summary: "Verified baseline receipt" });
    if (step !== 2) text(response, "[[echomind:reply]]Recovered analysis");
  });
  const callback = () => f.notify("preparation-evidence:02", {kind: "preparation_evidence"}, "Private callback");
  await callback();
  await eventually(() => f.turns.length === 2);
  await f.restart();
  await eventually(() => f.events.some(e => e.payload.project_reply === "Recovered analysis"));
  await f.settled(2);
  assert.match(f.turns[2], /MAIN_PRIVATE/);
  assert.equal(f.turns[2].split("Verified baseline receipt").length, 2);
  assert.doesNotMatch(f.turns[2], /Private callback/);
  assert.equal((await callback() as JsonObject).completed, true);
  assert.equal(f.turns.length, 3);
});

test("supervised recovery continues the original user turn in Main without replaying it", async t => {
  const f = await pair(t, (step, response) => {
    if (step > 1) text(response, "[[echomind:reply]]Analysis resumed");
  });
  await f.prompt("request", "Inspect the baseline");
  await eventually(() => f.turns.length === 1);
  await f.restart(true);
  assert.equal(await f.recover("request", {
    commands: [{ command_id: "request", content: [{ type: "text", text: "Inspect the baseline" }] }],
    user_recorded: true,
  }), "accepted");
  await eventually(() => f.events.some(e => e.runId === "recovery:1" && e.kind === "run.finished"));
  assert.equal(f.turns.length, 2);
  assert.match(f.turns[1], /MAIN_PRIVATE/);
  assert.equal(f.turns[1].split("Inspect the baseline").length, 2);
  assert.ok(f.events.some(e => e.payload.project_reply === "Analysis resumed"));
});

test("a deferred callback handoff waits for turn recovery and settles only once", async t => {
  const f = await pair(t, (step, response) => {
    if (step === 1) return call(response, "handoff_to_main", { summary: "Verified result" });
    if (step > 2) text(response, "[[echomind:reply]]Resumed once");
  });
  const task = "preparation-evidence:03";
  const callback = () => f.notify(task, { kind: "preparation_evidence" }, "Private callback");
  await callback();
  await eventually(() => f.turns.length === 2);
  const root = f.events.find(e => e.kind === "agent.started")!.runId;
  await f.restart(true);
  await new Promise<void>(done => setImmediate(done));
  assert.equal(f.turns.length, 2);
  assert.equal(await f.recover(root, { task_id: task, completed_operations: ["handoff_to_main"] }), "accepted");
  await eventually(() => f.events.some(e => e.runId === "recovery:1" && e.kind === "run.finished"));
  assert.match(f.turns[2], /MAIN_PRIVATE/);
  assert.doesNotMatch(f.turns[2], /Private callback/);
  assert.equal(f.turns[2].split("Verified result").length, 2);
  assert.equal((await callback() as JsonObject).completed, true);
  assert.equal(f.turns.length, 3);
});

test("a transient delivery failure recovers in the same run before draining an unrelated callback", async t => {
  const f = await pair(t, (step, response) => {
    if (step === 1) return call(response, "handoff_to_platform", { objective: "Inspect the baseline" });
    text(response, "[[echomind:reply]]Verified");
  });
  const notify = () => f.notify("other", { kind: "evaluation", run_id: "earlier" }, "Other evaluation done");
  t.mock.method(f.sessions.session, "sendCustomMessage", async () => {
    await notify();
    throw new Error("Delivery interrupted");
  }, { times: 1 });
  await f.prompt("first", "Check baseline");
  await f.settled(2);
  const [first, second] = f.events.filter(e => e.kind === "run.finished");
  assert.equal((first.payload.outcome as JsonObject).status, "completed");
  assert.equal(first.runId, "first");
  assert.equal(second.taskId, "other");
  assert.match(f.turns[1], /Inspect the baseline/);
  assert.doesNotMatch(f.turns[1], /Other evaluation done/);
  assert.match(f.turns[2], /Other evaluation done/);
  assert.equal((await notify() as JsonObject).settled_status, "completed");
  assert.equal(await f.busy(), false);
});

for (const receipt of ["running", "callback"]) {
  test(`lost delivery acknowledgement after submission defers to the project's ${receipt} receipt`, async t => {
    const f = await pair(t, (step, response) => {
      if (step === 1) return call(response, "handoff_to_platform", { objective: "Train once" });
      if (step === 2) return call(response, "terminal", { command: "train" });
      text(response, "[[echomind:reply]]Training finished");
    });
    await f.restart();
    const { session } = f.sessions;
    const send = session.sendCustomMessage.bind(session);
    const callback = () => f.notify("train", {
      kind: "workflow_run", run_id: "first", blocks_origin_turn: false,
    }, "Training succeeded");
    t.mock.method(session, "sendCustomMessage", async (...args: Parameters<typeof send>) => {
      await send(...args);
      f.pending.clear();
      if (receipt === "running") f.projectRuns.add("first");
      else await callback();
      throw new Error("Acknowledgement lost");
    }, { times: 1 });
    await f.prompt("first", "Run the experiment");
    if (receipt === "running") {
      await f.settled(1);
      await callback();
    }
    await f.settled(2);
    assert.equal((f.events.find(e => e.kind === "run.finished")!.payload.outcome as JsonObject).status, "completed");
    assert.deepEqual(f.jobs, ["train"]);
    assert.equal(f.turns.length, 3);
    assert.match(f.turns[2], /Training succeeded/);
    assert.equal(await f.busy(), false);
  });
}

test("a failed return transfer preserves the findings and a concurrent user correction", async t => {
  const f = await pair(t, (step, response) => {
    if (step === 1) return call(response, "handoff_to_main", { summary: "Verified result" });
    text(response, "[[echomind:reply]]Understood");
  });
  t.mock.method(f.sessions.main, "sendCustomMessage", async () => {
    await f.prompt("correction", "Only summarize", true);
    throw new Error("Interrupted");
  }, { times: 1 });
  const notify = () => f.notify("baseline", { kind: "preparation_evidence" }, "Baseline complete");
  await notify();
  await f.settled(1);
  assert.equal((await notify() as JsonObject).settled_status, "completed");
  assert.equal(f.turns.length, 2);
  assert.match(f.turns[1], /MAIN_PRIVATE/);
  assert.match(f.turns[1], /Verified result/);
  assert.match(f.turns[1], /Only summarize/);
  assert.equal(f.events.filter(e => e.kind === "message.completed" && e.payload.message_id === "immediate:correction").length, 1);
  assert.equal(await f.busy(), false);
});

test("repeated delivery failures leave the runner idle and do not strand a queued callback", async t => {
  const f = await pair(t, (step, response) => {
    if (step === 1) return call(response, "handoff_to_platform", { objective: "Analyze metrics" });
    text(response, "[[echomind:reply]]Done");
  });
  const { session } = f.sessions;
  const send = session.sendCustomMessage.bind(session);
  let attempts = 0;
  t.mock.method(session, "sendCustomMessage", async (...args: Parameters<typeof send>) => {
    if (args[0].customType !== "pyromind.handoff") return send(...args);
    if (++attempts === 1) {
      await send(args[0], { triggerTurn: false });
      await f.notify("eval", { kind: "evaluation", run_id: "other" }, "Queued result");
    }
    throw new Error("Unavailable");
  });
  await f.prompt("first", "Check metrics");
  await f.settled(2);
  assert.equal(attempts, 2);
  assert.deepEqual(f.events.filter(e => e.kind === "run.finished").map(e => (e.payload.outcome as JsonObject).status),
    ["failed", "completed"]);
  assert.match(f.turns[1], /Queued result/);
  assert.equal(await f.busy(), false);
  await f.restart();
  await f.settled(3);
  assert.match(f.turns[2], /Resume the interrupted handoff/);
  assert.equal(f.turns[2].split("Analyze metrics").length, 2);
  assert.equal(await f.busy(), false);
});

test("an existing Studio registration takes precedence over an interrupted transfer", async t => {
  const f = await pair(t, (step, response) => {
    if (step === 1) return call(response, "handoff_to_platform", { objective: "Run baseline" });
    if (step === 3) return call(response, "handoff_to_main", { summary: "Existing baseline verified" });
    if (step !== 2) text(response, "[[echomind:reply]]Verified");
  });
  await f.prompt("first", "Compare predictions");
  await eventually(() => f.turns.length === 2);
  f.pending.add("existing");
  await f.restart();
  await f.settled(2);
  assert.equal(f.turns.length, 2);
  f.pending.clear();
  await f.notify("existing", { kind: "evaluation", stage_kind: "init" }, "Finished existing job");
  await f.settled(3);
  assert.match(f.turns[2], /Finished existing job/);
  assert.match(f.turns[3], /Existing baseline verified/);
  assert.deepEqual(f.jobs, []);
});


test("Main searches workspace tools only and temporary definitions expire on handoff", async t => {
  const f = await pair(t, (step, response) => {
    if (step === 1) return call(response, "tool_search", { query: "training_analysis" });
    if (step === 2) return call(response, "tool_search", { query: "编辑" });
    if (step === 3) return call(response, "handoff_to_platform", { objective: "Review metrics" });
    if (step === 4) return call(response, "tool_search", { query: "training_analysis" });
    if (step === 5) return call(response, "handoff_to_main", { summary: "Reviewed" });
    text(response, "[[echomind:reply]]Reviewed.");
  }, {
    get_project_assets: () => assert.fail(), run_checkpoint_eval: () => assert.fail(),
    eval_inspect: () => assert.fail(), training_analysis: () => assert.fail(),
  }, true);
  await f.restart();
  await f.prompt("review", "Review the evaluation receipt");
  await f.settled(1);
  const schemas = f.turns.map(body => JSON.parse(body).tools.map(
    (tool: { function: { name: string } }) => tool.function.name));
  assert.deepEqual(schemas.map(names => names.includes("training_analysis")),
    [false, false, false, false, true, false]);
  assert.deepEqual(schemas.map(names => names.includes("edit")),
    [false, false, true, false, false, false]);
  for (const index of [0, 1, 2, 5]) {
    assert.ok(schemas[index].includes("tool_search"));
    assert.ok(!schemas[index].includes("run_checkpoint_eval") && !schemas[index].includes("eval_inspect"));
  }
});

for (const queued of [false, true]) test("Main delegates read-only preflight to Platform, queued=" + queued, async t => {
  let checked = false;
  const f = await pair(t, (step, response) => {
    if (step === 1) return call(response, "handoff_to_platform", { objective: "Validate only" });
    if (step === 2) return call(response, "plan_validate", { plan: {} });
    text(response, "[[echomind:reply]]Checked.");
  }, {
    set_iteration_plan: () => assert.fail(), plan_validate: () => { checked = true; return "valid_static"; },
    product_versions: () => assert.fail(), artifact_read: () => assert.fail(),
    sdk_query: () => assert.fail(), studio_task_status: () => assert.fail(),
  }, true);
  await f.restart();
  if (queued) await f.notify("requirement:preview", { kind: "requirement", origin: "user", visible_text: "只校验计划" },
    "Queued requirement");
  else await f.prompt("check", "只预检计划");
  await f.settled(1);
  assert.equal(checked, true);
  assert.deepEqual(f.sessions.main.getActiveToolNames().sort(), ["handoff_to_platform", "read"]);
  assert.deepEqual(f.sessions.session.getActiveToolNames().sort(), ["artifact_read", "plan_validate", "read", "sdk_query"]);
  await f.notify("report-handoff:v21", { kind: "report_handoff", status: "succeeded", origin: "scheduler" },
    "Publish report");
  await f.settled(2);
  assert.deepEqual(f.sessions.session.getActiveToolNames().sort(), ["artifact_read", "read"]);
});

for (const mode of ["waiting", "question", "settled", "independent"]) {
  test("scheduler training progress and return in one batch: " + mode, async t => {
    const f = await pair(t, (step, response) => {
      if (step !== 1) return text(response, "[[echomind:reply]]Main checked");
      response.writeHead(200, {"content-type": "text/event-stream"});
      frame(response, {role: "assistant", tool_calls: [
        {index: 0, id: "record", type: "function", function: {name: "record_plan_task", arguments: "{}"}},
        {index: 1, id: "return", type: "function", function: {name: "handoff_to_main",
          arguments: JSON.stringify({summary: "Training submitted", ...(mode === "question" && {question: "Confirm?"})})}},
      ]});
      frame(response, {}, "tool_calls");
      response.end("data: [DONE]\n\n");
    }, {record_plan_task: () => JSON.stringify({await_training_callback: mode !== "independent"})});
    await f.restart();
    if (mode !== "settled") f.projectRuns.add("train-start");
    await f.notify("start", {kind: "project_start", stage_kind: "train"}, "Start approved plan");
    await f.settled(1);
    assert.equal((f.events.find(e => e.kind === "run.finished")?.payload.outcome as JsonObject).status, "completed");
    assert.equal(f.turns.length, mode === "waiting" ? 1 : 2);
    assert.match(JSON.stringify(f.sessions.main.sessionManager.getBranch()), /Training submitted/);
    if (mode === "waiting") {
      await f.notify("train", {kind: "workflow_run", stage_kind: "train"}, "Training done");
      await f.settled(2);
      assert.equal(f.turns.length, 2);
      assert.match(f.turns[1], /Training done/);
    }
  });
}
