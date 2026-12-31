import assert from "node:assert/strict";
import { mkdir, mkdtemp, realpath, rm, writeFile } from "node:fs/promises";
import { join } from "node:path";
import test from "node:test";
import { createReadTool } from "@earendil-works/pi-coding-agent";
import { inspectInputs } from "../src/inspect-inputs.js";
import type { JsonlRpcPeer } from "../src/rpc-peer.js";
import { ToolCoordinator } from "../src/tool-coordinator.js";
import { TOOL_PREVIEW_BYTES } from "../src/tool-output.js";
import { createTools } from "../src/tools.js";

async function fixture(t: test.TestContext, lines: string[]) {
  const root = await realpath(await mkdtemp("/tmp/pi-inspect-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  await mkdir(join(root, "public_data"));
  await mkdir(join(root, "pi/terminal-output"), { recursive: true });
  const path = "public_data/input.jsonl";
  await writeFile(join(root, path), lines.join("\n"));
  await writeFile(join(root, "pi/private.jsonl"), '{"private":true}');
  const tools = await createTools({} as JsonlRpcPeer, root, "os-sandbox", [], undefined, undefined, []);
  const read = tools.find(tool => tool.name === "read")!;
  const inspect = inspectInputs(read, new ToolCoordinator());
  return async (...pages: { offset?: number; limit?: number; path?: string }[]) => {
    const files = pages.map(page => ({ path, ...page }));
    const result = await inspect.execute("sample", { mode: "schema", files });
    assert.doesNotMatch(JSON.stringify(result), /HIDDEN/);
    assert.equal(result.content[0].type, "text");
    return JSON.parse(result.content[0].text);
  };
}

test("mixed inspection keys deduplication by effective mode and limits encoded text safely", async t => {
  const read = createReadTool(".");
  const payload = JSON.stringify({ result: "测试🙂".repeat(1200) });
  const execute = t.mock.method(read, "execute", async () => ({ content: [{ type: "text", text: payload }] }));
  const tool = inspectInputs(read, new ToolCoordinator());
  const file = { path: "same.jsonl", limit: 1 };
  const response = await tool.execute("mixed", {
    mode: "schema", files: [file, { ...file, mode: "text" }, { ...file, mode: "schema" }],
  });
  assert.equal(execute.mock.callCount(), 2);
  assert.deepEqual(execute.mock.calls.map(call => call.arguments[1]), Array(2).fill({ ...file, offset: 1 }));
  assert.equal(response.content[0].type, "text");
  assert(Buffer.byteLength(response.content[0].text) <= TOOL_PREVIEW_BYTES);
  const [schema, text, copy] = JSON.parse(response.content[0].text);
  assert.deepEqual(schema.fields.result.types, ["string"]);
  assert.equal(schema.text, undefined);
  assert.deepEqual(schema, copy);
  assert(text.text.includes("测试🙂") && payload.startsWith(text.text));
  assert.equal(text.truncated, true);
  await assert.rejects(tool.execute("invalid", { files: [{ ...file, mode: "other" }] }), /mode/);
  assert.equal(execute.mock.callCount(), 2);
});

test("schema reports observed JSONL paths and counts rows once across array elements", async t => {
  const sample = await fixture(t, [
    '{"ignored":true}',
    JSON.stringify({ prediction: "HIDDEN".repeat(1000), images: [],
      messages: [{ content: "HIDDEN" }, { content: [{ type: "HIDDEN" }] }] }),
    '{"prediction":null,"images":["HIDDEN"],"messages.content":1,"__proto__":true}',
    '{"not_in_page":true}',
  ]);
  const [page, denied] = await sample({ offset: 2, limit: 2 }, { path: "pi/private.jsonl" });
  assert.equal(page.sampled_rows, 2);
  assert.equal(page.truncated, true);
  assert.equal(page.invalid_rows, undefined);
  assert.deepEqual(page.fields.prediction, { types: ["string", "null"], rows: 2 });
  assert.deepEqual(page.fields.images.array_length, [0, 1]);
  assert.deepEqual(page.fields["images[]"], { types: ["string"], rows: 1 });
  assert.deepEqual(page.fields["messages[].content"], { types: ["string", "array"], rows: 1, array_length: [1, 1] });
  assert.deepEqual(page.fields["messages[].content[].type"].types, ["string"]);
  assert.deepEqual(page.fields['["messages.content"]'].types, ["number"]);
  assert.deepEqual(page.fields.__proto__.types, ["boolean"]);
  assert(!page.fields.output && !page.fields.ignored && !page.fields.not_in_page);
  assert.equal(denied.error, "read_failed");
});

test("schema separates malformed records, EOF and native read limits without echoing values", async t => {
  const sample = await fixture(t, [
    '{"ok":true}', '{"HIDDEN":', '["HIDDEN"]', '{"long":"' + "HIDDEN".repeat(10000) + '"}',
  ]);
  const [partial, long, eof] = await sample({}, { offset: 4 }, { offset: 9 });
  assert.equal(partial.limit, 8);
  assert.equal(partial.sampled_rows, 1);
  assert.equal(partial.invalid_rows, 1);
  assert.equal(partial.first_invalid_line, 2);
  assert.equal(partial.non_object_rows, 1);
  assert.equal(partial.truncated, true);
  assert.equal(long.error, "line_too_long");
  assert.equal(eof.eof, true);
  assert.equal(eof.sampled_rows, 0);
});

test("a wide nested object cannot hide top-level fields or break the batch preview", async t => {
  const wide = Object.fromEntries(Array.from({ length: 500 }, (_, i) => ["字段" + i, i]));
  const sample = await fixture(t, [JSON.stringify({ wide, prediction: "HIDDEN" }),
    '{"deep":' + "[".repeat(2000) + "]".repeat(2000) + "}"]);
  const pages = await sample(...Array(8).fill({ path: "public_data/" + "./".repeat(150) + "input.jsonl" }));
  assert(Buffer.byteLength(JSON.stringify(pages)) <= TOOL_PREVIEW_BYTES);
  for (const [index, page] of pages.entries()) {
    assert.equal(page.file_index, index);
    assert.equal(page.sampled_rows, 2);
    assert.equal(page.fields_truncated, true);
    assert.equal(page.fields.prediction.rows, 1);
    assert.equal(page.fields.deep.rows, 1);
  }
});
