import assert from "node:assert/strict";
import { mkdir, readFile, rm, stat, writeFile } from "node:fs/promises";
import { join } from "node:path";
import test from "node:test";
import { SessionManager } from "@earendil-works/pi-coding-agent";
import { PiAgentRuntime } from "../src/agent-runtime.js";
import type { JsonObject } from "../src/protocol.js";
import { eventually, fixture, frame, text } from "./fixtures/no-spin.js";

test("researcher sees verified results, owns analysis and hands off only the proposal", { timeout: 20_000 }, async t => {
  t.mock.method(process, "exit", () => undefined);
  const analysis = "Recall is low on rare classes. Rebalance the SFT examples.";
  const research = {
    hypotheses: [{ claim: "Balancing improves recall.", status: "untested" }],
    open_questions: ["Does precision hold?"],
  };
  const submissions: JsonObject[] = [];
  let verified = 0;
  const f = await fixture(t, (_, response) => {
    const call = (name: string, input: JsonObject) => {
      response.writeHead(200, { "content-type": "text/event-stream" });
      frame(response, { role: "assistant", tool_calls: [{
        index: 0, id: "call-" + f.requests.length, type: "function",
        function: { name, arguments: JSON.stringify(input) },
      }] });
      frame(response, {}, "tool_calls");
      response.end("data: [DONE]\n\n");
    };
    const draft = { scope: "training", training_method: "sft", analysis, evidence_id: "score-2", ...research };
    switch (f.requests.length) {
      case 1: return call("platform_agent", { task: "SFT", draft });
      case 2: return call("platform_agent", { task: "Evaluate 40 diagnostic images" });
      case 3: return call("validate_workflow_dsl", {});
      case 4: return text(response, "Evaluation complete.");
      case 5: return call("platform_agent", { task: "SFT", draft: { ...draft, evidence_id: "score-1" } });
      case 6: return call("platform_agent", { task: "Evaluate on 94 new validation images" });
      case 7: return call("validate_workflow_dsl", {});
      case 8: return text(response, "New evaluation complete.");
      case 9: return call("platform_agent", { task: "SFT", draft: { ...draft, evidence_id: "score-1" } });
      case 10: return call("platform_agent", { task: "Balanced SFT", draft });
      case 11: return text(response, "Check whether the split prevents data leakage.");
      case 12: return call("platform_agent", { task: "Balanced SFT with a disjoint evaluation set", draft });
      case 13: return call("set_preparation_plan", { entry_task_id: "invalid" });
      case 14: return call("sdk_query", {});
      case 15: return call("set_preparation_plan", {
        plan: { goal: "Balanced SFT" },
        entry_task_id: "first", training_method: "rule_rl", baseline_run_id: "wrong", route_evidence: "invented",
      });
      case 16: return text(response, "Please review the draft.");
      default: return text(response, '{"continue":false,"next_action":""}');
    }
  });
  t.mock.method(f.peer, "request", async (method: string, params: JsonObject) => {
    if (method === "preparation.version") return verified;
    if (method === "preparation.evidence") return verified
      ? { status: "verified", revision: verified, baseline_run_id: "baseline-" + verified, evidence_id: "score-" + verified,
          purpose: verified === 1 ? "evaluation_only" : "training_plan",
          predictions: "/workspace/out/predictions.jsonl", mean_overall_score: 0.63,
          ...(params.include_plan ? { previous_plan: { plan: "PRIVATE_PLAN" } } : {}) }
      : { status: "missing_evidence", revision: 0 };
    assert.equal(method, "tool.execute");
    if (params.tool_name === "validate_workflow_dsl") {
      verified++;
      return { is_error: false, details: { valid: true }, content: [{ type: "text", text: "PRIVATE_RECEIPT" }] };
    }
    if (params.tool_name === "sdk_query") {
      return { is_error: false, content: [{ type: "text", text: "PRIVATE_RECOVERY: first" }] };
    }
    assert.equal(params.tool_name, "set_preparation_plan");
    if ((params.arguments as JsonObject).entry_task_id === "invalid") {
      return { is_error: true, content: [{ type: "text", text: "PRIVATE_INVALID_ENTRY" }] };
    }
    submissions.push(params);
    return { is_error: false, details: { phase: "ready", revision: 2, approval_required: true },
      content: [{ type: "text", text: "ready" }] };
  });
  const runtime = new PiAgentRuntime(f.peer);
  t.after(async () => {
    await runtime.handle("close", {});
    await new Promise<void>(resolve => setImmediate(resolve));
    await rm(f.root, { recursive: true, force: true });
  });
  const skill = join(f.root, "skills", "platform-private");
  await mkdir(skill);
  await writeFile(join(skill, "SKILL.md"), "---\nname: platform-private\ndescription: Platform manual\n---\nPrivate");
  const delegated = ["validate_workflow_dsl", "set_preparation_plan", "get_storage_url", "sdk_query"];
  const identity = "You are EchoMind, a senior algorithm engineer.";
  await runtime.handle("start", {
    ...f.config, preparation_dialogue: true, platform_instructions: "PRIVATE_INSTRUCTIONS",
    system_prompt: identity + "\nPRIVATE_RESEARCH",
    tool_allowlist: ["read", "write", "edit", "terminal", "subagent", "platform_agent", ...delegated],
    tools: delegated.map(name => ({ name, description: name, input_schema: {
      type: "object", properties: { entry_task_id: { type: "string" }, training_method: { type: "string" }, baseline_run_id: { type: "string" },
        route_evidence: { type: "string" }, plan: { type: "object" } },
    } })),
  });
  await runtime.handle("prompt", {
    run_id: "prepare", content: [{ type: "text", text: "PRIVATE_CONVERSATION. Evaluate and plan." }],
  });
  await eventually(() => f.events.some(e => e.kind === "run.finished"));
  const tools = (index: number) => f.requests[index - 1].tools.map((t: any) => t.function.name);
  const messages = (index: number) => JSON.stringify(f.requests[index - 1].messages);
  assert.equal(f.requests.length, 16);
  for (const request of f.requests) assert.ok(request.messages[0].content.startsWith(identity));
  const platform = f.requests[0].tools.find((t: any) => t.function.name === "platform_agent").function;
  assert.match(platform.description, /evaluation/);
  assert.match(platform.parameters.properties.draft.properties.analysis.description, /limitations/);
  for (const i of [1, 2, 5, 6, 9, 10, 12, 16]) {
    assert.doesNotMatch(messages(i), /PRIVATE_INSTRUCTIONS|PRIVATE_RECEIPT|PRIVATE_PLAN|PRIVATE_INVALID_ENTRY|PRIVATE_RECOVERY|platform-private/);
    assert.deepEqual(tools(i).sort(), ["edit", "platform_agent", "read", "terminal", "write"]);
    assert.ok(!tools(i).includes("set_preparation_plan") && !tools(i).includes("validate_workflow_dsl"));
  }
  assert.match(messages(2), /missing_evidence/);
  for (const i of [3, 4, 7, 8, 11, 13, 14, 15]) {
    assert.deepEqual(tools(i).sort(), ["edit", "read", "terminal", "write", "tool_search",
      "validate_workflow_dsl", "set_preparation_plan", "sdk_query"].sort());
  }
  assert.match(messages(3), /PRIVATE_INSTRUCTIONS/);
  assert.match(messages(3), /platform-private/);
  assert.doesNotMatch(messages(3), /PRIVATE_CONVERSATION|PRIVATE_RESEARCH/);
  assert.match(messages(4), /PRIVATE_RECEIPT/);
  assert.match(messages(5), /predictions.jsonl/);
  assert.match(messages(5), /0\.63/);
  assert.match(messages(6), /training baseline/);
  assert.match(messages(7), /94 new validation images/);
  assert.match(messages(7), /PRIVATE_RECEIPT/);
  assert.match(messages(9), /score-2/);
  assert.match(messages(10), /analyze the latest/);
  assert.doesNotMatch(messages(11), /PRIVATE_CONVERSATION/);
  assert.match(messages(11), /PRIVATE_PLAN/);
  assert.ok(messages(11).includes(analysis));
  assert.match(messages(12), /needs_review/);
  assert.match(messages(12), /data leakage/);
  assert.doesNotMatch(messages(12), /approval_required/);
  assert.match(messages(13), /disjoint evaluation set/);
  assert.match(messages(14), /PRIVATE_INVALID_ENTRY/);
  assert.match(messages(15), /PRIVATE_RECOVERY: first/);
  assert.deepEqual(f.events.filter(e => e.kind === "tool.started" && e.payload.parent_operation_id === "call-12")
    .map(e => e.payload.tool_name), ["set_preparation_plan", "sdk_query", "set_preparation_plan"]);
  assert.equal(verified, 2);
  assert.deepEqual(f.events.filter(e => e.kind === "tool.started" && e.payload.tool_name === "validate_workflow_dsl")
    .map(e => e.payload.parent_operation_id), ["call-2", "call-6"]);
  assert.equal(submissions.length, 1);
  assert.equal(submissions[0].preparation_revision, 2);
  assert.deepEqual(submissions[0].arguments, {
    plan: { goal: "Balanced SFT", ...research },
    entry_task_id: "first", training_method: "sft", baseline_run_id: "baseline-2", route_evidence: analysis,
  });
  assert.ok(f.events.some(e => e.kind === "tool.completed" && JSON.stringify(e.payload).includes("PRIVATE_RECEIPT")));
  assert.match(messages(16), /approval_required/);
  assert.equal(await runtime.handle("session.has_pending_work", {}), false);
});

test("platform resumes its own Pi history across runners while current project permissions apply", { timeout: 25_000 }, async t => {
  t.mock.method(process, "exit", () => undefined);
  const f = await fixture(t, (body, response) => {
    if (!body.tools) return text(response, '{"continue":false,"next_action":""}');
    const delegated = body.tools.some((tool: any) => tool.function.name === "tool_search");
    const loaded = body.tools.some((tool: any) => tool.function.name === "get_available_gpu");
    if (body.messages.at(-1).role === "tool" && (!delegated || loaded &&
        body.messages.at(-1).content.includes("PRIVATE_CAPACITY"))) {
      return text(response, delegated ? "Capacity checked for task-42." : "Report ready.");
    }
    const name = !delegated ? "platform_agent" : loaded ? "get_available_gpu" : "tool_search";
    const args = !delegated ? { task: "Check capacity for the current task" }
      : loaded ? {} : { query: "get_available_gpu" };
    response.writeHead(200, { "content-type": "text/event-stream" });
    frame(response, { role: "assistant", tool_calls: [{
      index: 0, id: "call-" + f.requests.length, type: "function",
      function: { name, arguments: JSON.stringify(args) },
    }] });
    frame(response, {}, "tool_calls");
    response.end("data: [DONE]\n\n");
  });
  const calls: string[] = [];
  t.mock.method(f.peer, "request", async (method: string, params: JsonObject) => {
    if (method === "preparation.version") return 2;
    assert.equal(method, "tool.execute");
    calls.push(String(params.tool_name));
    return { is_error: calls.length === 1, content: [{ type: "text",
      text: "PRIVATE_CAPACITY_" + calls.length + "\nAuthorization: Bearer fake-credential-in-receipt\nhttps://example.org/output?X-Amz-Signature=private-url" }] };
  });
  const names = ["get_available_gpu", "submit_workflow", "record_plan_task", "df_submit_pipeline", "set_iteration_plan"];
  t.after(() => rm(f.root, { recursive: true, force: true }));
  const file = join(f.root, "pi", "platform.jsonl");
  for (const [stage, first, last] of [["train", 1, 5], ["dataset", 6, 6], ["train", 7, 7]] as const) {
    if (first === 7) {
      // Seed a real Pi compaction with the previous assignment as its retained tail.
      const history = SessionManager.open(file);
      const kept = history.getBranch().findLast(e => e.type === "message" && e.message.role === "user");
      assert.ok(kept);
      history.appendCompaction("PRIVATE_SUMMARY", kept.id, 100_000);
    }
    const runtime = new PiAgentRuntime(f.peer);
    try {
      await runtime.handle("start", {
        ...f.config, project_dialogue: true, platform_instructions: "PRIVATE_MANUAL",
        tool_allowlist: ["read", "terminal", "platform_agent", ...names],
        tools: names.map(name => ({ name, description: name, input_schema: { type: "object", properties: {} } })),
      });
      const run = async (id: number) => {
        await runtime.handle("notify", {
          run_id: "callback:" + id, content: "Run task " + id,
          details: { task_id: String(id), stage_kind: stage, kind: "project_continue", delegated_instructions: "PRIVATE_JOB_" + id },
        });
        await eventually(() => f.events.filter(e => e.kind === "run.finished").length === id);
      };
      const start = f.requests.length;
      await run(first);
      const requests = f.requests.slice(start).filter(r => r.tools?.length);
      const tools = (request: any) => request.tools.map((t: any) => t.function.name);
      assert.equal(requests.length, 5);
      for (const r of [requests[0], requests[4]]) {
        assert.deepEqual(tools(r).sort(), ["platform_agent", "read", "terminal"]);
        assert.doesNotMatch(JSON.stringify(r), /PRIVATE_|\.agents\/skills/);
      }
      const platform = requests[1];
      assert.match(JSON.stringify(platform.messages.at(-1)), new RegExp("PRIVATE_JOB_" + first));
      assert.ok(tools(platform).includes("record_plan_task") && tools(platform).includes("submit_workflow"));
      assert.equal(tools(platform).includes("df_submit_pipeline"), stage === "dataset");
      assert.ok(tools(platform).includes("tool_search"));
      assert.ok(!tools(platform).includes("platform_agent") && !tools(platform).includes("set_iteration_plan"));
      assert.ok(!tools(platform).includes("get_available_gpu"));
      assert.ok(tools(requests[2]).includes("get_available_gpu"));
      assert.ok(!tools(requests[2]).includes("set_iteration_plan"));
      if (first === 7) {
        assert.match(JSON.stringify(platform), /PRIVATE_SUMMARY/);
        assert.match(JSON.stringify(platform), /PRIVATE_CAPACITY_6/);
        assert.doesNotMatch(JSON.stringify(platform), /PRIVATE_CAPACITY_1|PRIVATE_JOB_1/);
      } else if (first === 6) {
        assert.match(JSON.stringify(platform), /Capacity checked for task-42/);
        assert.match(JSON.stringify(platform), /PRIVATE_CAPACITY_1/);
        assert.match(JSON.stringify(platform), /PRIVATE_JOB_1/);
        assert.doesNotMatch(JSON.stringify(platform), /handoffs|fake-credential-in-receipt|private-url/);
      } else {
        for (let id = first + 1; id <= last; id++) await run(id);
        const transcript = await readFile(file, "utf8");
        assert.equal((await stat(file)).mode & 0o777, 0o600);
        assert.match(transcript, /PRIVATE_CAPACITY_1/);
        assert.doesNotMatch(transcript, /fake-credential-in-receipt|private-url/);
        // The scheduler records its own job metadata in the parent. The platform's
        // tool results belong only to its own transcript.
        assert.doesNotMatch(await readFile(join(f.root, "pi", "session.jsonl"), "utf8"), /PRIVATE_CAPACITY|PRIVATE_MANUAL/);
      }
    } finally {
      await runtime.handle("close", {});
      await new Promise<void>(resolve => setImmediate(resolve));
    }
  }
  assert.deepEqual(calls, Array(7).fill("get_available_gpu"));
});
