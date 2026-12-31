import assert from "node:assert/strict";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test, { type TestContext } from "node:test";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import { ContextFolding, foldingSettings } from "../src/context-folding.js";
import { projectContext } from "../src/project-context.js";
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
  const folder = new ContextFolding(root, [], { mode: "read", keep: 10, minChars: 0 });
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
  const folder = new ContextFolding(root, ["private-example"], { mode: "all", keep: 10, minChars: 0 });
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
  assert.deepEqual(foldingSettings({}), { mode: "stage", keep: 10, minChars: 8192 });
  assert.equal(foldingSettings({ PYROMIND_PI_CONTEXT_KEEP_ROUNDS: "-1" }).mode, "off");
  const history = [...round("a", "old"), ...round("b", "logs", "terminal"), ...recent];
  for (const mode of ["shadow", "off"] as const) {
    const result = await new ContextFolding(root, [], { mode, keep: 10, minChars: 0 }).project(history);
    assert.equal(result.stats.shadow_chars > 0, mode === "shadow");
    assert.deepEqual(result.messages, history);
  }
  await mkdir(join(root, "pi"));
  const all = new ContextFolding(root, [], { mode: "all", keep: 10, minChars: 0 });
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
    if (step === 12) {
      projected = request.messages.find((m: any) => m.tool_call_id === "lookup-0")?.content;
      path = projected.match(/read (pi\/terminal-output\/\S+) /)?.[1] ?? "";
      if (!path) return text(response, "Missing snapshot");
    } else if (step === 13) {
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
  const evidence = "first observation ".repeat(255) + "sample-912";
  for (let i = 0; i < 12; i++) {
    await writeFile(join(root, "public_data/data-" + i + ".txt"), i < 2 ? evidence : "result " + i);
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
  const folder = new ContextFolding(root, [], { mode: "read", keep: 1, minChars: 0 });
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

test("only batch new savings and preserve verified references across small updates", async t => {
  const root = await workspace(t);
  await mkdir(join(root, "pi/terminal-output"), { recursive: true });
  const folder = new ContextFolding(root, [], { mode: "read", keep: 1, minChars: 1000 });
  const first = round("a", "chapter1", "read", "A".repeat(800));
  const next = round("b", "chapter2", "read", "B".repeat(800));
  const history = [...first, ...next, ...round("c", "chapter3", "read", "C".repeat(800))];
  const small = await folder.project(history.slice(0, 4));
  assert.equal(small.stats.pending_chars, 500);
  assert.equal(small.stats.folded, 0);
  const batch = await folder.project(history);
  assert.equal(batch.stats.folded, 2);
  const active = [...history, ...round("d", "chapter1")];
  const held = await folder.project(active);
  assert.deepEqual(held.messages.slice(0, 4), batch.messages.slice(0, 4));
  assert.equal(held.stats.pending_chars, 500);
  assert.equal((await folder.project(active, true)).stats.folded, 3);
  const changed = [...round("a", "chapter1", "read", "x".repeat(800)), ...active.slice(2)];
  assert.equal((await folder.project(changed)).messages[1], changed[1]);
  assert.equal(foldingSettings({ PYROMIND_PI_CONTEXT_FOLD_MIN_CHARS: "-1" }).mode, "off");
});

test("append bounded evidence updates after complete batches and refresh sensitive state immediately", async () => {
  const handlers = new Map<string, Function>();
  const base = "# EchoMind Decision Context\n## Constraints & approvals\n- read only\n## Evidence\n- ";
  let revision = 0;
  let memory = base + "A";
  const history: AgentMessage[] = [{ role: "user", content: "check", timestamp: 1 }];
  projectContext({
    memory: true, incremental: true, revision: () => revision, restored: () => false,
    peer: { request: async () => memory } as any,
    recorder: { gap: () => assert.fail(), contextProjection() {} },
  })({ on: (name: string, handler: Function) => handlers.set(name, handler) } as any);
  const render = async () => (await handlers.get("context")!({ messages: history }, {})).messages;
  const start = await render();
  for (const letter of ["B", "C", "D"]) {
    revision++;
    memory = base + letter;
    history.push(...round(letter, "evidence"));
    const result = await render();
    assert.deepEqual(result.slice(0, 2), start);
    assert.equal(result.at(-2).toolCallId, letter);
    assert.equal(result.at(-1).customType, "pyromind.project_memory_update");
    assert(result.at(-1).content.endsWith("- " + letter));
    assert.deepEqual(await render(), result);
  }
  const refresh = async (value: string) => {
    memory = value;
    history.push(...round(String(++revision), "evidence"));
    const result = await render();
    assert.equal(result.length, history.length + 1);
    assert.equal(result[0].content, memory);
  };
  await refresh(base + "E");
  await refresh(base.replace("read only", "stop") + "F");
  await refresh(base + "G");
  await refresh(base + "x".repeat(6001));
  await refresh(base + "H");
  const [assistant] = round("parallel", "evidence");
  assert.ok(assistant.role === "assistant");
  assistant.content.push({ type: "toolCall", id: "other", name: "read", arguments: {} });
  history.push(assistant, round("parallel", "evidence")[1]);
  revision++;
  memory = base + "I";
  assert.equal((await render())[0].content, memory);
  history.push(round("other", "evidence")[1]);
  revision++;
  memory = base + "J";
  assert.equal((await render()).at(-1).customType, "pyromind.project_memory_update");
  handlers.get("session_compact")!({});
  assert.equal((await render())[0].content, memory);
  assert(!history.some(m => m.role === "custom"));
});

test("only a successful stage handoff ages prior evidence and preserves the last two batches", async t => {
  const root = await workspace(t);
  const folder = new ContextFolding(root, [], foldingSettings({}));
  const term = (id: string, sdk: boolean, value = body) => {
    const pair = round(id, "", "terminal", value);
    Object.assign(pair[1], { details: { resultCategory: "success", exitCode: 0, sdk_requested: sdk } });
    return pair;
  };
  const prior = [
    ...term("inspect", false), ...term("sdk", true), ...term("receipt", false, body + " run_id=123"),
    ...round("evidence", "old.txt"), ...round("one", "one"), ...round("two", "two"),
  ];
  const handoff = (kind: string, status: string): AgentMessage => ({
    role: "custom", customType: "pyromind.external_task", display: false, content: "event",
    details: { task_id: "x", kind, status }, timestamp: 0,
  });
  for (const event of [handoff("project_start", "failed"), handoff("workflow_run", "succeeded")]) {
    assert.equal((await folder.project([...prior, event])).stats.folded, 0);
  }
  const input = [...prior, handoff("project_start", "succeeded")];
  const result = await folder.project(input);
  assert.equal(result.stats.stage_folded, 2);
  assert.equal(result.stats.pending_chars, 0);
  assert.deepEqual(result.messages.slice(2, 7), prior.slice(2, 7));
  assert.deepEqual(result.messages.slice(8), input.slice(8));
  assert.deepEqual((await folder.project(input)).messages, result.messages);
  const legacy = new ContextFolding(root, [], { mode: "read", minChars: 0, keep: 10 });
  assert.deepEqual((await legacy.project(input)).messages, input);
});

test("batch small results aging out after a handoff without rewriting a stable prefix", async t => {
  const folder = new ContextFolding(await workspace(t), [], foldingSettings({}));
  const boundary: AgentMessage = {
    role: "custom", customType: "pyromind.external_task", display: false, content: "event",
    details: { task_id: "x", kind: "report_handoff", status: "succeeded" }, timestamp: 0,
  };
  const before = [...round("early", "early.txt"), ...round("late", "late.txt"), ...round("last", "last.txt"), boundary];
  const first = await folder.project(before);
  assert.equal(first.stats.stage_folded, 1);
  const next = [...before, ...recent];
  const later = await folder.project(next);
  assert.deepEqual(later.messages.slice(0, before.length), first.messages);
  assert.ok(later.stats.pending_chars > 0 && later.stats.pending_chars < 8192);
  assert.equal((await folder.project(next, true)).stats.stage_folded, 3);
});

test("folded snapshots use exact short names shared with session reads", async t => {
  const root = await workspace(t);
  const aliases = new Map<string, string>();
  const folder = new ContextFolding(root, [], { mode: "stage", keep: 10, minChars: 0 }, aliases);
  const history = [...round("old", "source.txt"), ...recent];
  const result = (await folder.project(history)).messages[1];
  assert.ok(result.role === "toolResult" && result.content[0].type === "text");
  assert.match(result.content[0].text, /read tool only, no shell/);
  const path = result.content[0].text.match(/read (pi\/terminal-output\/result-[a-f0-9]{16}\.txt) for snapshot/)![1];
  const canonical = aliases.get(path)!;
  assert.match(canonical, /business-tool-[a-f0-9]{64}\.txt$/);
  const reader = withOutputReads({ name: "read" } as any, root, {} as any, aliases);
  assert.equal((await reader.execute("fetch", { path })).content[0].text, body);
  assert.equal((await folder.project([...history, ...round("fetch", path)])).stats.retrieved, 1);
  await writeFile(join(root, canonical), "corrupt");
  await assert.rejects(reader.execute("again", { path }), /Cannot read tool output/);
});
