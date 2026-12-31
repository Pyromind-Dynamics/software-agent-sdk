import test from "node:test";
import assert from "node:assert/strict";
import { inspectInputs } from "../src/inspect-inputs.js";
import { ToolCoordinator } from "../src/tool-coordinator.js";
import { useSummary, prefixDigest } from "../src/idle-summary.js";

test("inspect_inputs keeps order, checks every distinct path and bounds parallel work", async () => {
  let current = 0, max = 0, calls = 0;
  const read = { async execute(id, { path }) {
    calls++;
    current++; max = Math.max(max, current);
    await new Promise(resolve => setTimeout(resolve, path === "a" ? 12 : 1));
    current--;
    if (path === "deny") throw new Error("private path");
    return {content:[{ type:"text", text:path.repeat(5000) }]};
  } };
  const tool = inspectInputs(read, new ToolCoordinator());
  const files = ["a","b","deny","a","c","d","e"].map(path => ({ path }));
  const result = await tool.execute("call", { files });
  const rows = JSON.parse(result.content[0].text);
  assert.deepEqual(rows.map(r => r.path),files.map(f => f.path));
  assert.equal(rows[0].text.length,4096);
  assert.equal(rows[2].error,"read_failed");
  assert.deepEqual(rows[0],rows[3]);
  assert.equal(max,4);
  assert.equal(calls,6);
  await assert.rejects(tool.execute("too_many",{files: [...files,...files]}));
  await assert.rejects(tool.execute("bad",{files: [{path:"a",limit:5000}]}));
  await assert.rejects(tool.execute("abort",{files},AbortSignal.abort()));
  assert.equal(calls,6);
});

test("inspect_inputs caps requested lines before validating and deduplicating", async () => {
  const reads = [];
  const read = { async execute(id, file) {
    reads.push(file);
    return { content: [{type: "text", text: "data"}] };
  } };
  const tool = inspectInputs(read, new ToolCoordinator());
  const input = { files: [220, 200].map(limit => ({ path: "guide", offset: 180, limit })) };
  const args = tool.prepareArguments(input);
  const result = await tool.execute("batch", args);
  assert.equal(input.files[0].limit, 220);
  assert.deepEqual(reads, [{ path: "guide", offset: 180, limit: 200 }]);
  assert.equal(JSON.parse(result.content[0].text)[0].limit, 200);
  for (const limit of [-1, 0, 220.5, "220"]) {
    await assert.rejects(tool.execute("bad", tool.prepareArguments({ files: [{path: "guide", limit}] })));
  }
});

test("incremental compaction preserves tail and rejects changed branches or summary history", () => {
  const messages = [{role:"user", content:"first"}, {role:"assistant", content:"done"}];
  const tail = {role:"user",content:"don't forget"};
  const candidate = { count:2, boundary:"next",digest:prefixDigest(messages,"old"),summary:"new" };
  const event = () => ({ reason:"threshold",signal:new AbortController().signal,branchEntries:[{id:"next"}],
    preparation: { previousSummary:"old",messagesToSummarize:[...messages,tail],turnPrefixMessages:[] } });
  const valid=event();
  assert(useSummary(valid,candidate));
  assert.deepEqual(valid.preparation.messagesToSummarize,[tail]);
  assert.equal(valid.preparation.previousSummary,"new");
  const edited=event(); edited.preparation.previousSummary="changed";
  assert(!useSummary(edited,candidate));
  assert(!useSummary({...event(),reason:"manual"},candidate));
  assert(!useSummary({...event(),branchEntries:[]},candidate));
  assert(!useSummary({...event(),signal:AbortSignal.abort()},candidate));
});

test("inspect_inputs batches reports with schema-only JSONL reads without sharing values across modes", async () => {
  const calls = [];
  const reader = (mode, text) => ({ async execute(_id, file) {
    calls.push([mode, file]);
    return { content: [{ type: "text", text }] };
  } });
  const tool = inspectInputs(reader("text", "report"), new ToolCoordinator(),
    reader("schema", '{"prediction":"private sample"}'));
  const files = [{ path: "report.json", limit: 120 }, { path: "predictions.jsonl", mode: "schema" },
    { path: "predictions.jsonl", mode: "text", limit: 8 }, { path: "predictions.jsonl", mode: "schema", limit: 8 }];
  const result = await tool.execute("batch", { files });
  const rows = JSON.parse(result.content[0].text);
  assert.equal(result.details.unique, 3);
  assert.equal(rows[0].text, "report");
  assert.equal(rows[1].sampled_rows, 1);
  assert.equal(rows[1].text, undefined);
  assert.equal(rows[2].text, "report");
  assert.deepEqual(rows[1], rows[3]);
  assert(!result.content[0].text.includes("private sample"));
  assert.deepEqual(calls[1], ["schema", { path: "predictions.jsonl", offset: 1, limit: 8 }]);
  await assert.rejects(tool.execute("bad", { mode: "schema", files }), /Omit batch/);
  await assert.rejects(tool.execute("bad", { files: [{path: "a", mode: "other"}] }), /file mode/);
  assert.equal(calls.length, 3);
});
