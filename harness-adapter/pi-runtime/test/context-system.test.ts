import assert from "node:assert/strict";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { join } from "node:path";
import test from "node:test";
import { ContextMetrics, contextSettings, ExecutionCatalog } from "../src/context-system.js";
import { withEvidenceAnalysis } from "../src/evidence-analysis.js";
import { capabilityCeiling } from "../src/session-policy.js";
import { createPiSession } from "../src/pi-session.js";
import { fixture, frame, text } from "./fixtures/no-spin.js";

test("EchoMind enables the five-method path only where available and accepts independent opt-outs", () => {
  assert.deepEqual(contextSettings(true, true, {}), { progressive: true, analysis: true, idle: true });
  assert.equal(contextSettings(true, false, {}).idle, false);
  assert.deepEqual(contextSettings(false, true, {}), { progressive: false, analysis: false, idle: false });
  assert.deepEqual(contextSettings(true, true, {
    PYROMIND_PI_IDLE_SUMMARY: "0", PYROMIND_PI_PROGRESSIVE_TOOLS: "0", PYROMIND_PI_EVIDENCE_ANALYSIS: "0",
  }), { progressive: false, analysis: false, idle: false });
});

test("search never widens the current stage and loaded definitions expire on the next task", async () => {
  const grants = ["read", "inspect_inputs", "get_project_assets", "tool_search", "training_analysis", "get_storage_url"];
  const events = new Map<string, Function>();
  let active: string[] = [], lookup: any;
  const metrics = new ContextMetrics(100000);
  const search = new ExecutionCatalog(metrics);
  capabilityCeiling(grants, true, undefined, "legacy", undefined, search)({
    on: (key: string, fn: Function) => events.set(key, fn),
    registerTool: (tool: any) => { lookup = tool; },
    getAllTools: () => [...grants, "df_stop_task", "ungranted"].map(name => ({ name })),
    getActiveTools: () => active,
    setActiveTools: (tools: string[]) => { active = tools; },
  } as any);
  const start = events.get("before_agent_start")!;
  const call = events.get("tool_call")!;
  start({ messageType: "user", prompt: "check", systemPrompt: "policy" });
  assert.equal(call({ toolName: "training_analysis", input: {} }).block, true);
  await lookup.execute("id", { query: "训练曲线" });
  assert(active.includes("training_analysis"));
  assert.equal(call({ toolName: "training_analysis", input: {} }), undefined);
  start({ messageType: "custom", message: { customType: "pyromind.external_task", details: {
    kind: "project_continue", stage_kind: "dataset",
  } } });
  const result = await lookup.execute("id", { query: "training_analysis" });
  assert.deepEqual(result.details.searchable, ["get_storage_url"]);
  assert(!active.includes("training_analysis"));
  assert.deepEqual(metrics.searches, { calls: 2, loaded: 1, misses: 1 });
  start({ messageType: "custom", message: { customType: "pyromind.external_task",
    details: { kind: "echomind_debug_repair" } } });
  assert.equal(call({ toolName: "inspect_inputs", input: { analysis: {} } }).block, true);
  assert.equal(call({ toolName: "inspect_inputs", input: { files: [] } }), undefined);
  start({ messageType: "custom", message: { customType: "pyromind.external_task",
    details: { kind: "report_handoff" } } });
  assert(!active.includes("tool_search"));
  assert(!active.includes("get_storage_url"));
  assert.equal(call({ toolName: "get_storage_url", input: { paths: ["#echomind-report=v1"] } }).block, true);
  assert(active.includes("read"));
  assert.equal(call({ toolName: "tool_search", input: {} }).block, true);
});

test("isolated analysis rejects unknown citations, excludes protected rows and uses no tools", async t => {
  const root = await mkdtemp("/tmp/echo-analysis-");
  t.after(() => rm(root, { recursive: true, force: true }));
  const metrics = new ContextMetrics(100000);
  const rows = [{ text: "A small distribution sample", path: "allowed", offset: 5, limit: 4 },
    { text: "password=not-for-inference", path: "private" }, { path: "missing", error: "read_failed" }];
  const inspect = { parameters: { properties: {} }, execute: async () => ({
    content: [{ type: "text", text: JSON.stringify(rows) }],
  }) } as any;
  let calls = 0;
  const tool = withEvidenceAnalysis(inspect, root, [], {} as any, ((_model: unknown, input: any) => {
    calls++;
    assert(!input.tools);
    assert.doesNotMatch(JSON.stringify(input), /private|password|not-for-inference/);
    return { result: async () => ({ stopReason: "stop", content: [{ type: "text", text:
      JSON.stringify({ findings: [{ text: "unsupported", sources: [2] }], limitations: "" }) }] }) };
  }) as any, metrics);
  const args = { analysis: { kind: "distribution", question: "Which classes?" }, files: [] };
  const answer = await tool.execute("x", args);
  assert.equal(answer.details.status, "unavailable");
  assert.deepEqual(answer.details.skipped, [2, 3]);
  assert.doesNotMatch(JSON.stringify(answer), /unsupported|small distribution|private/);
  assert.equal(await readFile(join(root, answer.details.sources[0].snapshot), "utf8"), rows[0].text);
  rows.shift();
  assert.equal((await tool.execute("y", args)).details.status, "unavailable");
  assert.equal(calls, 1);
  assert.equal(metrics.analysis.failed, 2);
  await assert.rejects(tool.execute("a", args, AbortSignal.abort()));
});

test("one session searches, isolates evidence, refreshes state, folds and reuses the verified idle prefix", { timeout: 20000 }, async t => {
  let step = 0;
  const mains: any[] = [], child: any[] = [], summaries: any[] = [];
  const { root, config, peer } = await fixture(t, (request, response) => {
    const messages = JSON.stringify(request.messages);
    if (messages.includes("Review whether the assistant can end")) return text(response, '{"continue":false,"next_action":""}');
    if (messages.includes("isolated read-only evidence analyst")) {
      child.push(request);
      return text(response, JSON.stringify({ findings: [{ text: "Failed sample A", sources: [1] }], limitations: "sample" }));
    }
    if (messages.includes("EchoMind handoff. Preserve")) {
      summaries.push(request);
      return text(response, "CANDIDATE: keep task A and the failed sample reference");
    }
    mains.push(request);
    const call = (name: string, args: any) => {
      response.writeHead(200, { "content-type": "text/event-stream" });
      frame(response, { role: "assistant", tool_calls: [{ index: 0, id: "t" + step, type: "function",
        function: { name, arguments: JSON.stringify(args) } }] });
      frame(response, {}, "tool_calls");
      response.end("data: [DONE]\n\n");
    };
    step++;
    if (step === 1) return call("tool_search", { query: "training_analysis" });
    if (step === 2) return call("training_analysis", {});
    if (step === 3) return call("inspect_inputs", { files: [{ path: "public_data/failures.jsonl" }],
      analysis: { kind: "failures", question: "Find a failure mode" } });
    if (step <= 14) return call("read", { path: "public_data/part" + step });
    return text(response, "Done.");
  });
  t.after(() => rm(root, { recursive: true, force: true }));
  await mkdir(join(root, "pi/terminal-output"), { recursive: true });
  await writeFile(join(root, "public_data/failures.jsonl"), "CHILD_RAW_DATA example A");
  for (let i = 4; i <= 14; i++) await writeFile(join(root, "public_data/part" + i), "content " + i + " ".repeat(450) + "END" + i);
  const views: string[] = [];
  t.mock.method(peer, "request", async (method: string, args: any) => {
    if (method === "preparation.version") return 6;
    if (method === "project.memory") { views.push(args.view); return "PROJECT_MEMORY_" + views.length; }
    assert.equal(method, "tool.execute");
    assert.equal(args.tool_name, "training_analysis");
    return { is_error: false, content: [{ type: "text", text: "RECEIPT_A" }] };
  });
  const business = ["training_analysis", "get_project_assets", "set_iteration_plan"];
  const { session, idleSummary, recorder, subagents } = await createPiSession({ ...config, project_dialogue: true,
    project_memory: true, await_external_tasks: true, terminal_backend: "os-sandbox",
    tool_allowlist: ["read", "inspect_inputs", "subagent", ...business],
    tools: business.map(name => ({ name, description: name, input_schema: { type: "object", properties: {} } })) }, peer);
  t.after(async () => { session.dispose(); await subagents?.close(); });
  const observations: any[] = [];
  t.mock.method(recorder, "contextProjection", (o: unknown) => observations.push(o));
  await session.sendCustomMessage({ customType: "pyromind.external_task", display: false,
    details: { task_id: "A", kind: "project_start", stage_kind: "train" }, content: "PRIVATE_TASK_A" }, { triggerTurn: true });
  const names = (r: any) => r.tools.map((tool: any) => tool.function.name);
  assert(names(mains[0]).includes("tool_search"));
  assert(!names(mains[0]).includes("training_analysis"));
  assert(names(mains[1]).includes("training_analysis"));
  assert.equal(child.length, 1);
  assert.match(JSON.stringify(child), /CHILD_RAW_DATA/);
  assert.doesNotMatch(JSON.stringify(child), /PRIVATE_TASK_A|PROJECT_MEMORY_|RECEIPT_A/);
  assert(!child[0].tools?.length);
  assert.doesNotMatch(JSON.stringify(mains), /CHILD_RAW_DATA/);
  assert.match(JSON.stringify(mains.at(-1)), /Failed sample A/);
  assert.equal(observations.at(-1).folding.folded, 1);
  assert.equal(observations.at(-1).analysis.completed, 1);
  assert.deepEqual(views.slice(0, 2), ["execution", "decision"]);
  assert(idleSummary);
  await session.prompt("NEW_FOREGROUND_TURN");
  assert(!names(mains.at(-1)).includes("training_analysis"));
  const projection = session.sessionManager.buildSessionProjection();
  const messages = projection.entries.flatMap(e => e.messages).filter(m => m.role !== "system");
  const getUsage = t.mock.method(session, "getContextUsage", () => ({ tokens: 1000, contextWindow: 128000, percent: 1 }));
  await idleSummary.prepare(session);
  assert.equal(summaries.length, 0);
  getUsage.mock.mockImplementation(() => ({ tokens: 89000, contextWindow: 128000, percent: 70 }));
  await idleSummary.prepare(session);
  await idleSummary.prepare(session);
  assert.equal(summaries.length, 1);
  assert.doesNotMatch(JSON.stringify(summaries), /NEW_FOREGROUND_TURN|CHILD_RAW_DATA/);
  const preparation = { messagesToSummarize: [...messages], turnPrefixMessages: [], settings: { reserveTokens: 16384 } };
  await session.extensionRunner.emit({ type: "session_before_compact", reason: "threshold",
    signal: new AbortController().signal, preparation, branchEntries: session.sessionManager.getBranch() } as any);
  assert.match((preparation as any).previousSummary, /CANDIDATE/);
  assert.equal(preparation.messagesToSummarize.length, 2);
  assert.match(JSON.stringify(preparation.messagesToSummarize), /NEW_FOREGROUND_TURN/);
  const original = await readFile(join(root, "pi/session.jsonl"), "utf8");
  assert.doesNotMatch(original, /CHILD_RAW_DATA|PROJECT_MEMORY_|CANDIDATE/);
  assert.match(original, /END4/);
});
