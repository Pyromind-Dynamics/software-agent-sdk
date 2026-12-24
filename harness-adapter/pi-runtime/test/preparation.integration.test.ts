import assert from "node:assert/strict";
import { mkdir, rm, writeFile } from "node:fs/promises";
import { join } from "node:path";
import test from "node:test";
import { PiAgentRuntime } from "../src/agent-runtime.js";
import type { JsonObject } from "../src/protocol.js";
import { eventually, fixture, frame, text } from "./fixtures/no-spin.js";

test("researcher sees verified results, owns analysis and hands off only the proposal", { timeout: 20_000 }, async t => {
  t.mock.method(process, "exit", () => undefined);
  const analysis = "Recall is low on rare classes. Rebalance the SFT examples.";
  const submissions: JsonObject[] = [];
  let verified = false;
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
    switch (f.requests.length) {
      case 1: return call("prepare_experiment", { proposal: "SFT" });
      case 2: return call("platform_agent", { operation: "baseline", task: "Evaluate on the held-out set" });
      case 3: return call("validate_workflow_dsl", {});
      case 4: return text(response, "Evaluation complete.");
      case 5: return call("prepare_experiment", { proposal: "SFT", analysis, evidence_id: "old-result" });
      case 6: return call("tool_search", { query: "get_storage_url" });
      case 7: return call("prepare_experiment", { proposal: "Balanced SFT", training_method: "sft", analysis, evidence_id: "score-1" });
      case 8: return text(response, "Check whether the split prevents data leakage.");
      case 9: return call("prepare_experiment", {
        proposal: "Balanced SFT with a disjoint evaluation set", training_method: "sft",
        analysis, evidence_id: "score-1",
      });
      case 10: return call("set_preparation_plan", {
        entry_task_id: "first", training_method: "rule_rl", baseline_run_id: "wrong", route_evidence: "invented",
      });
      case 11: return text(response, "Please review the draft.");
      default: return text(response, '{"continue":false,"next_action":""}');
    }
  });
  t.mock.method(f.peer, "request", async (method: string, params: JsonObject) => {
    if (method === "preparation.version") return verified ? 1 : 0;
    if (method === "preparation.evidence") return verified
      ? { status: "verified", revision: 1, baseline_run_id: "baseline-1", evidence_id: "score-1",
          predictions: "/workspace/out/predictions.jsonl", mean_overall_score: 0.63,
          ...(params.include_draft ? { previous_draft: { plan: "PRIVATE_DRAFT" } } : {}) }
      : { status: "missing_evidence", revision: 0 };
    assert.equal(method, "tool.execute");
    if (params.tool_name === "validate_workflow_dsl") {
      verified = true;
      return { is_error: false, details: { valid: true }, content: [{ type: "text", text: "PRIVATE_RECEIPT" }] };
    }
    assert.equal(params.tool_name, "set_preparation_plan");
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
  const delegated = ["validate_workflow_dsl", "set_preparation_plan", "get_storage_url"];
  await runtime.handle("start", {
    ...f.config, preparation_dialogue: true, platform_instructions: "PRIVATE_INSTRUCTIONS",
    tool_allowlist: ["read", "terminal", "subagent", "platform_agent", "prepare_experiment", "tool_search", ...delegated],
    tools: delegated.map(name => ({ name, description: name, input_schema: {
      type: "object", properties: { entry_task_id: { type: "string" }, training_method: { type: "string" }, baseline_run_id: { type: "string" },
        route_evidence: { type: "string" } },
    } })),
  });
  await runtime.handle("prompt", {
    run_id: "prepare", content: [{ type: "text", text: "PRIVATE_CONVERSATION. Evaluate and plan." }],
  });
  await eventually(() => f.events.some(e => e.kind === "run.finished"));
  const tools = (index: number) => f.requests[index - 1].tools.map((t: any) => t.function.name);
  const messages = (index: number) => JSON.stringify(f.requests[index - 1].messages);
  assert.equal(f.requests.length, 11);
  for (const i of [1, 2, 5, 6, 7, 9, 11]) {
    assert.doesNotMatch(messages(i), /PRIVATE_INSTRUCTIONS|PRIVATE_RECEIPT|PRIVATE_DRAFT|platform-private/);
    assert.ok(!tools(i).includes("subagent"));
    assert.ok(!tools(i).includes("set_preparation_plan") && !tools(i).includes("validate_workflow_dsl"));
  }
  assert.match(messages(2), /missing_evidence/);
  assert.ok(tools(3).includes("validate_workflow_dsl") && !tools(3).includes("set_preparation_plan"));
  assert.match(messages(3), /PRIVATE_INSTRUCTIONS/);
  assert.match(messages(3), /platform-private/);
  assert.doesNotMatch(messages(3), /PRIVATE_CONVERSATION/);
  assert.match(messages(4), /PRIVATE_RECEIPT/);
  assert.match(messages(5), /predictions.jsonl/);
  assert.match(messages(5), /0\.63/);
  assert.match(messages(6), /Analyze the latest/);
  assert.ok(!tools(1).includes("get_storage_url") && tools(7).includes("get_storage_url"));
  assert.ok(tools(8).includes("set_preparation_plan") && !tools(8).includes("terminal"));
  assert.doesNotMatch(messages(8), /PRIVATE_CONVERSATION|PRIVATE_RECEIPT/);
  assert.match(messages(8), /PRIVATE_DRAFT/);
  assert.ok(messages(8).includes(analysis));
  assert.match(messages(9), /needs_review/);
  assert.match(messages(9), /data leakage/);
  assert.doesNotMatch(messages(9), /approval_required/);
  assert.match(messages(10), /disjoint evaluation set/);
  assert.equal(submissions.length, 1);
  assert.equal(submissions[0].preparation_revision, 1);
  assert.deepEqual(submissions[0].arguments, {
    entry_task_id: "first", training_method: "sft", baseline_run_id: "baseline-1", route_evidence: analysis,
  });
  assert.ok(f.events.some(e => e.kind === "tool.completed" && JSON.stringify(e.payload).includes("PRIVATE_RECEIPT")));
  assert.match(messages(11), /approval_required/);
  assert.equal(await runtime.handle("session.has_pending_work", {}), false);
});
