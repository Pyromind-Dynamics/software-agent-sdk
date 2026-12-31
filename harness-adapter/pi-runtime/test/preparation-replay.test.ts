import assert from "node:assert/strict";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { replayPreparation } from "../scripts/replay-preparation.js";

type Event = [string, Record<string, unknown>?];
const at = (second: number) => new Date(second * 1000).toISOString();
const jsonl = (rows: object[]) => rows.map(row => JSON.stringify(row)).join("\n") + "\n";

async function fixture(t: test.TestContext, events: Event[], pi = false) {
  const dir = await mkdtemp(join(tmpdir(), "preparation-replay-"));
  t.after(() => rm(dir, { recursive: true, force: true }));
  await mkdir(join(dir, "product"));
  await writeFile(join(dir, "product/events.jsonl"), jsonl(events.map(([type, payload = {}], i) =>
    ({ seq: i + 1, occurred_at: at(i), type, payload }))));
  if (pi) {
    await mkdir(join(dir, "pi"));
    for (const [file, ids] of [["main-session", ["a"]], ["session", ["b", "c", "d"]]] as const) {
      await writeFile(join(dir, "pi", file + ".jsonl"), jsonl(ids.map(toolCallId =>
        ({ timestamp: at(1), message: { role: "toolResult", toolCallId } }))));
    }
  }
  return replayPreparation(dir);
}

test("preparation replay distinguishes warnings, rejected plans and handoff before the first saved plan", async t => {
  const report = await fixture(t, [
    ["conversation.created"],
    ["operation.started", { name: "terminal", operation_id: "a", arguments: { command: "PRIVATE" } }],
    ["operation.completed", { operation_id: "a", details: { warning_code: "python_traceback" } }],
    ["input.resolved", { outcome: "answered", answers: ["PRIVATE"] }],
    ["external_task.submitted", { kind: "data_preparation" }],
    ["external_task.completed", { kind: "data_preparation", status: "succeeded" }],
    ["operation.started", { name: "handoff_to_main", operation_id: "b" }],
    ["operation.completed", { operation_id: "b" }],
    ["operation.started", { name: "set_preparation_plan", operation_id: "c" }],
    ["operation.failed", { operation_id: "c", error_code: "invalid_tool_arguments", output: ["PRIVATE"] }],
    ["operation.started", { name: "set_preparation_plan", operation_id: "d" }],
    ["operation.completed", { operation_id: "d" }],
    ["external_task.submitted", { kind: "workflow_run" }],
  ], true);
  assert.equal(report.calls, 4);
  assert.equal(report.submissions, 1);
  assert.equal(report.answers, 1);
  assert.equal(report.roles.main.warnings, 1);
  assert.equal(report.roles.platform.failed, 1);
  assert.equal(report.failures[0].seq, 10);
  assert.equal(report.milestones.baseline_returned.seq, 8);
  assert.equal(report.milestones.plan_saved.elapsed_ms, 11000);
  assert.doesNotMatch(JSON.stringify(report), /PRIVATE/);
});

test("analysis-only and interrupted sessions keep missing milestones and owners explicit", async t => {
  const analysis = await fixture(t, [["conversation.created"], ["message.completed", { role: "user" }]]);
  assert.equal(analysis.submissions, 0);
  assert.equal(analysis.plan_saved, false);
  const interrupted = await fixture(t, [
    ["conversation.created"],
    ["input.resolved", { outcome: "cancelled" }],
    ["operation.started", { name: "read", operation_id: "pending" }],
  ]);
  assert.equal(interrupted.pending, 1);
  assert.equal(interrupted.roles.unknown.calls, 1);
  assert.equal(interrupted.answers, 0);
  assert.equal(interrupted.failed, 0);
});
