import assert from "node:assert/strict";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test, { type TestContext } from "node:test";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import { ContextFolding, foldingSettings } from "../src/context-folding.js";
import { inputBreakdown } from "../src/observability/recorder.js";
import { createPiSession } from "../src/pi-session.js";
import { withOutputReads } from "../src/tool-output.js";
import { fixture, frame, text } from "./fixtures/no-spin.js";

const body = "样本 A：验证集记录已核对。🌟".repeat(120);

const testRoot = tmpdir();
async function workspace(t: TestContext) {
  const root = await mkdtemp(join(testRoot, "echomind-context-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  return root;
}

function round(id: string, path: string, name = "read", value = body) {
  return [
    { role: "assistant", content: [{ type: "toolCall", id, name, arguments: { path } }] },
    { role: "toolResult", toolName: name, toolCallId: id, content: [{ type: "text", text: value }], isError: false },
  ] as AgentMessage[];
}

const recent = Array.from({ length: 10 }, (_, i) => round("c" + i, "file" + i)).flat();

test("project only old tool results and read the exact snapshot after the source changed", async t => {
  const root = await workspace(t);
  const folder = new ContextFolding(root, [], { mode: "read", keep: 10 });
  const older = round("x", "a");
  const parallel = round("y", "b", "read", body + "v2");
  const first = older[0], second = parallel[0];
  assert.ok(first.role === "assistant" && second.role === "assistant");
  first.content.push(...second.content);
  const history = [first, older[1], parallel[1], ...recent];
  const original = structuredClone(history);
  assert.equal((await folder.project(history.slice(0, -2))).stats.folded, 0);
  const { messages, stats } = await folder.project(history);
  assert.deepEqual(history, original);
  assert.deepEqual(messages.slice(3), recent);
  assert.equal(stats.folded, 2);
  assert.strictEqual(messages[0], first);
  const refs = messages.slice(1, 3).map(m => {
    assert.ok(m.role === "toolResult" && m.content[0].type === "text");
    const excerpt = m.content[0].text;
    assert.ok([...excerpt].length <= 300);
    return excerpt.match(/read (pi\/terminal-output\/\S+) /)![1];
  });
  assert.notEqual(refs[0], refs[1]);
  await writeFile(join(root, "a"), "overwritten");
  const reader = withOutputReads({ name: "read" } as any, root, {} as any);
  const fetched = await reader.execute("fetch", { path: refs[0] });
  assert.equal(fetched.content[0].text, body);
  assert.equal((await folder.project([...history, ...round("r", refs[0])])).stats.retrieved, 1);
  await writeFile(join(root, refs[0]), "corrupt");
  const fallback = await folder.project(history);
  assert.equal(fallback.stats.unavailable, 1);
  assert.strictEqual(fallback.messages[1], history[1]);
});

test("preserve errors, receipts, active sources, media, secrets, ambiguous calls and live rules", async t => {
  const root = await workspace(t);
  const folder = new ContextFolding(root, ["private-example"], { mode: "all", keep: 10 });
  const failed = round("error", "trace");
  const media = round("image", "photo");
  assert.ok(failed[1].role === "toolResult" && media[1].role === "toolResult");
  failed[1].isError = true;
  media[1].content.push({ type: "image", data: "aQ==", mimeType: "image/png" });
  const history = [
    ...failed, ...media, ...round("receipt", "r", "sdk_query", body + ' {"task_id":"T42"}'),
    ...round("active", "file1"), ...round("secret", "d", "read", body + "private-example"),
    ...round("rules", ".agents/skills/plan/SKILL.md"), ...round("other", "p", "submit_workflow"),
    ...round("same", "first"), ...round("same", "second"), ...round("missing", "missing").slice(1),
    ...recent,
  ];
  const projected = await folder.project(history);
  assert.equal(projected.stats.candidates, 0);
  assert.deepEqual(projected.messages, history);
});

test("shadow is read-only, expansion is opt-in and missing storage fails open", async t => {
  const root = await workspace(t);
  assert.deepEqual(foldingSettings({}), { mode: "read", keep: 10 });
  assert.equal(foldingSettings({ PYROMIND_PI_CONTEXT_KEEP_ROUNDS: "-1" }).mode, "off");
  const history = [...round("a", "old"), ...round("b", "logs", "terminal"), ...recent];
  for (const mode of ["shadow", "off"] as const) {
    const result = await new ContextFolding(root, [], { mode, keep: 10 }).project(history);
    assert.equal(result.stats.shadow_chars > 0, mode === "shadow");
    assert.deepEqual(result.messages, history);
  }
  await mkdir(join(root, "pi"));
  const all = new ContextFolding(root, [], { mode: "all", keep: 10 });
  await writeFile(join(root, "pi/terminal-output"), "blocked");
  assert.equal((await all.project(history)).stats.unavailable, 2);
  await rm(join(root, "pi/terminal-output"));
  assert.equal((await all.project(history)).stats.folded, 2);
});

test("small requests switch views on scheduler and user boundaries, never persist projections", async t => {
  const { config, peer, requests, root } = await fixture(t, (request, response) =>
    text(response, JSON.stringify(request.messages).includes("Review whether the assistant can end")
      ? '{"continue":false,"next_action":""}' : "Done."));
  t.after(() => rm(root, { recursive: true, force: true }));
  const views: unknown[] = [];
  t.mock.method(peer, "request", async (method: string, args: Record<string, unknown>) => {
    if (method === "preparation.version") return 7;
    assert.equal(method, "project.memory");
    views.push(args.view);
    if (views.length === 3) throw new Error("memory unavailable");
    return "VIEW-" + args.view + "-" + views.length;
  });
  const { session } = await createPiSession({ ...config, project_memory: true, project_dialogue: true,
    tool_allowlist: ["set_iteration_plan"], tools: [{ name: "set_iteration_plan", description: "draft",
      input_schema: { type: "object", properties: {} } }] }, peer);
  t.after(() => session.dispose());
  await session.sendCustomMessage({ customType: "pyromind.external_task", display: false,
    details: { task_id: "plan-2", kind: "project_start" }, content: "PRIVATE-EXECUTION-DISPATCH" }, { triggerTurn: true });
  await session.prompt("Review metrics only. Do not run.");
  await session.prompt("Show the sample.");
  const models = requests.map(r => JSON.stringify(r.messages)).filter(s => !s.includes("Review whether the assistant can end"));
  assert.deepEqual(views, ["execution", "decision", "decision"]);
  assert.match(models[0], /VIEW-execution-1/);
  assert.match(models[1], /VIEW-decision-2/);
  assert.doesNotMatch(models[1], /PRIVATE-EXECUTION-DISPATCH|VIEW-execution/);
  assert.match(models[1], /Review metrics only/);
  assert.doesNotMatch(models[2], /VIEW-/);
  assert.match(models[2], /PRIVATE-EXECUTION-DISPATCH/);
  const transcript = await readFile(join(root, "pi/session.jsonl"), "utf8");
  assert.doesNotMatch(transcript, /VIEW-/);
  assert.match(transcript, /PRIVATE-EXECUTION-DISPATCH/);
});

test("input accounting counts unicode, tool definitions and argument payloads once", () => {
  const tools = [{ name: "read" }];
  const messages = [{ role: "system", content: "系统🌟" }, { role: "assistant", tool_calls: [{ id: "a" }] },
    { role: "tool", content: "data" }];
  const counts = inputBreakdown(messages, tools)!;
  assert.equal(counts.total, [...JSON.stringify(messages)].length + JSON.stringify(tools).length);
  const { total, ...parts } = counts;
  assert.equal(Object.values(parts).reduce((a, b) => a + b, 0), total);
  assert.ok(counts.tool_calls && counts.tool_results && counts.tool_definitions);
});

test("an EchoMind session can recover old evidence from a projected model request", async t => {
  let step = 0;
  let projected = "";
  let recovered = "";
  const { config, peer, root } = await fixture(t, (request, response) => {
    if (JSON.stringify(request.messages).includes("Review whether the assistant can end")) {
      return text(response, '{"continue":false,"next_action":""}');
    }
    let path = "public_data/data-" + step + ".txt";
    if (step === 11) {
      projected = request.messages.find((m: any) => m.tool_call_id === "lookup-0")?.content;
      path = projected.match(/read (pi\/terminal-output\/\S+) /)?.[1] ?? "";
      if (!path) return text(response, "Missing snapshot");
    } else if (step === 12) {
      recovered = request.messages.at(-1).content;
      return text(response, "Verified.");
    }
    response.writeHead(200, { "content-type": "text/event-stream" });
    frame(response, { role: "assistant", tool_calls: [{ index: 0, id: "lookup-" + step++, type: "function",
      function: { name: "read", arguments: JSON.stringify({ path }) } }] });
    frame(response, {}, "tool_calls");
    response.end("data: [DONE]\n\n");
  });
  t.after(() => rm(root, { recursive: true, force: true }));
  await mkdir(join(root, "pi/terminal-output"), { recursive: true });
  const evidence = "first observation ".repeat(50) + "sample-912";
  for (let i = 0; i < 11; i++) {
    await writeFile(join(root, "public_data/data-" + i + ".txt"), i === 0 ? evidence : "result " + i);
  }
  const { session } = await createPiSession({ ...config, terminal_backend: "os-sandbox",
    project_dialogue: true, tool_allowlist: ["read"] }, peer);
  t.after(() => session.dispose());
  await session.prompt("Compare the observations.");
  assert.match(projected, /for snapshot/);
  assert.doesNotMatch(projected, /sample-912/);
  assert.equal(recovered, evidence);
  const first = session.messages.find(m => m.role === "toolResult" && m.toolCallId === "lookup-0");
  assert.ok(first?.role === "toolResult" && first.content[0].type === "text");
  assert.equal(first.content[0].text, evidence);
});

test("repeated reads need identical bytes and range, and a replaced snapshot cannot be read", async t => {
  const root = await workspace(t);
  const folder = new ContextFolding(root, [], { mode: "read", keep: 1 });
  const old = round("before", "probe.txt");
  const changed = round("after", "probe.txt", "read", body + "changed");
  assert.equal((await folder.project([...old, ...changed])).stats.folded, 0);
  const repeat = round("again", "probe.txt");
  const last = round("latest", "unrelated.txt");
  assert.equal((await folder.project([...old, ...changed, ...last])).stats.duplicate_reads, 0);
  const projection = await folder.project([...old, ...repeat, ...last]);
  assert.equal(projection.stats.duplicate_reads, 1);
  assert.deepEqual(projection.messages.slice(4), last);
  const call = repeat[0];
  assert(call.role === "assistant" && call.content[0].type === "toolCall");
  call.content[0].arguments.offset = 2;
  assert.equal((await folder.project([...old, ...repeat, ...last])).stats.duplicate_reads, 0);
  const m = projection.messages[1];
  assert(m.role === "toolResult" && m.content[0].type === "text");
  const path = m.content[0].text.match(/read (pi\/terminal-output\/\S+) /)![1];
  const reader = withOutputReads({ name: "read" } as any, root, {} as any);
  assert.equal((await reader.execute("a", { path })).content[0].text, body);
  await writeFile(join(root, path), "wrong");
  await assert.rejects(reader.execute("b", { path }), /Cannot read tool output/);
});
