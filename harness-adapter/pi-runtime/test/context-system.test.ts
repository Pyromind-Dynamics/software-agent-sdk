import assert from "node:assert/strict";
import { mkdir, mkdtemp, readdir, readFile, rm, writeFile } from "node:fs/promises";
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

test("iteration handoffs preload only the granted plan tool for this turn", () => {
  const plan = "set_iteration_plan";
  for (const granted of [true, false]) {
    const grants = ["read", "tool_search", "plan_validate", "training_analysis", ...(granted ? [plan] : [])];
    const events = new Map<string, Function>();
    let active: string[] = [];
    const search = new ExecutionCatalog(new ContextMetrics(100000), true);
    capabilityCeiling(grants, true, undefined, "focused", undefined, search)({
      on: (key: string, fn: Function) => events.set(key, fn), registerTool: () => {},
      getAllTools: () => [...new Set([...grants, plan])].map(name => ({ name })),
      setActiveTools: (tools: string[]) => { active = tools; },
    } as any);
    const start = (details: object) => events.get("before_agent_start")!({
      messageType: "custom", message: { customType: "pyromind.handoff", details },
    });
    start({ iteration_plan: true });
    assert.equal(active.includes(plan), granted);
    assert(!active.includes("training_analysis"));
    assert.equal(!!events.get("tool_call")!({ toolName: plan, input: {} })?.block, !granted);
    start({ iteration_plan: true, plan_preflight: true });
    assert(!active.includes(plan));
    start({});
    assert(!active.includes(plan));
  }
});

test("search identifies active primary tools without granting them to later tasks", async () => {
  const metrics = new ContextMetrics(100000);
  const catalog = new ExecutionCatalog(metrics, false);
  let active = catalog.reset(["run_checkpoint_eval", "get_available_gpu", "tool_search"]);
  let lookup: any;
  let changes = 0;
  catalog.install({
    registerTool: (tool: any) => { lookup = tool; },
    getAllTools: () => active.map(name => ({ name })),
    getActiveTools: () => active,
    setActiveTools: (tools: string[]) => { changes++; active = tools; },
  } as any);
  const find = async (query: string) => (await lookup.execute("id", { query })).details;
  assert.deepEqual(await find("run_checkpoint_eval watch operation"), { available_now: ["run_checkpoint_eval"] });
  assert.equal(changes, 0);
  assert.deepEqual(await find("run_checkpoint_eval get_available_gpu"),
    { available_now: ["get_available_gpu", "run_checkpoint_eval"] });
  assert.equal(changes, 1);
  active = catalog.reset(["read", "edit", "write", "terminal", "get_available_gpu", "tool_search"]);
  const mixed = await find("get_available_gpu read edit write terminal");
  assert(mixed.available_now.includes("get_available_gpu"));
  assert(active.includes("get_available_gpu"));
  active = catalog.reset(["read", "tool_search", "get_storage_url"]);
  assert.deepEqual(await find("run_checkpoint_eval"), { searchable: ["get_storage_url"] });
  assert.deepEqual(await find("*"), { searchable: ["get_storage_url"] });
  assert.deepEqual(metrics.searches, { calls: 5, loaded: 2, misses: 1 });
});

test("search discovers only active names and visible SDK operations and parameters", async () => {
  const metrics = new ContextMetrics(100000);
  const catalog = new ExecutionCatalog(metrics, true);
  const grants = ["tool_search", "sdk_query", "sdk_describe", "run_checkpoint_eval", "get_storage_url"];
  const active = catalog.reset(grants);
  assert.deepEqual(active, ["run_checkpoint_eval", "sdk_describe", "sdk_query", "tool_search"]);
  assert(!new ExecutionCatalog(metrics, false).reset(grants).includes("sdk_describe"));
  let lookup: any;
  catalog.install({
    registerTool: (tool: any) => { lookup = tool; },
    getActiveTools: () => active,
    getAllTools: () => [
      { name: "sdk_query", description: "get_task", parameters: { properties: {
        operation: { enum: ["get_node_info", "checkpoint_status"] }, out_id: { type: "string" },
      } } },
      { name: "run_checkpoint_eval", parameters: { properties: { operation: { enum: ["watch"] } } } },
      { name: "ungranted", parameters: { properties: { operation: { enum: ["watch", "get_task"] } } } },
    ],
    setActiveTools: () => assert.fail("discovering an active tool must not change grants"),
  } as any);
  const find = async (query: string) => (await lookup.execute("id", { query })).details;
  assert.deepEqual(await find("checkpoint/watch"), { available_now: ["run_checkpoint_eval", "sdk_query"] });
  assert.deepEqual(await find("watch"), { available_now: ["run_checkpoint_eval"] });
  assert.deepEqual(await find("GET_NODE_INFO"), { available_now: ["sdk_query"] });
  assert.deepEqual(await find("接口参数"), { available_now: ["sdk_describe"] });
  assert.deepEqual(await find("out_id"), { available_now: ["sdk_query"] });
  assert.deepEqual(await find("get_task"), { searchable: ["get_storage_url"] });
  assert.deepEqual(await find("*"), { searchable: ["get_storage_url"] });
  assert.equal(metrics.searches.loaded, 0);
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
  await assert.rejects(tool.execute("schema", { ...args, mode: "schema" }), /without analysis/);
  assert.equal(calls, 0);
  const answer = await tool.execute("x", args);
  assert.equal(answer.details.status, "unavailable");
  assert.deepEqual(answer.details.skipped, [2, 3]);
  assert.doesNotMatch(JSON.stringify(answer), /unsupported|small distribution|private/);
  assert.equal(await readFile(join(root, answer.details.sources[0].snapshot), "utf8"), rows[0].text);
  rows.shift();
  for (const value of ['{"token":"private"}', "{'password':'private'}", "token=private"]) {
    rows.push({ path: "private", text: value });
  }
  assert.equal((await tool.execute("y", args)).details.status, "unavailable");
  assert.equal((await readdir(join(root, "pi/terminal-output"))).length, 1);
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
    if (step === 14) return call("inspect_inputs", { mode: "schema", files: [{ path: "public_data/input.jsonl" }] });
    if (step <= 14) return call("read", { path: "public_data/part" + step });
    return text(response, "Done.");
  });
  t.after(() => rm(root, { recursive: true, force: true }));
  await mkdir(join(root, "pi/terminal-output"), { recursive: true });
  await writeFile(join(root, "public_data/failures.jsonl"), "CHILD_RAW_DATA example A");
  await writeFile(join(root, "public_data/input.jsonl"), '{"prediction":"SCHEMA_RAW_DATA"}');
  for (let i = 4; i < 14; i++) await writeFile(join(root, "public_data/part" + i), "content " + i + " ".repeat(i === 4 ? 8800 : 450) + "END" + i);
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
  const captured: string[] = [];
  t.mock.method(recorder, "captureFile", async (path: string) => { captured.push(path); });
  const observations: any[] = [];
  t.mock.method(recorder, "contextProjection", (o: unknown) => observations.push(o));
  await session.sendCustomMessage({ customType: "pyromind.external_task", display: false,
    details: { task_id: "A", kind: "project_start", stage_kind: "train" }, content: "PRIVATE_TASK_A" }, { triggerTurn: true });
  const names = (r: any) => r.tools.map((tool: any) => tool.function.name);
  assert(names(mains[0]).includes("tool_search"));
  assert(!names(mains[0]).includes("training_analysis"));
  assert(names(mains[1]).includes("training_analysis"));
  assert.equal(child.length, 1);
  assert(!captured.includes("public_data/input.jsonl"));
  assert.match(JSON.stringify(mains.at(-1).messages), /prediction/);
  assert.doesNotMatch(JSON.stringify([mains, child]), /SCHEMA_RAW_DATA/);
  assert(!captured.includes("public_data/failures.jsonl"));
  assert(captured.includes("public_data/part4"));
  assert.match(JSON.stringify(child), /CHILD_RAW_DATA/);
  assert.doesNotMatch(JSON.stringify(child), /PRIVATE_TASK_A|PROJECT_MEMORY_|RECEIPT_A/);
  assert(!child[0].tools?.length);
  assert.doesNotMatch(JSON.stringify(mains), /CHILD_RAW_DATA/);
  assert.match(JSON.stringify(mains.at(-1)), /Failed sample A/);
  assert.equal(observations.at(-1).folding.folded, 1);
  assert(observations.every(o => o.projection_ms >= o.memory_fetch_ms && o.memory_fetch_ms >= 0));
  assert.equal(observations.at(-1).analysis.completed, 1);
  assert.deepEqual(views.slice(0, 2), ["execution", "decision"]);
  assert(idleSummary);
  const settings = session.settingsManager.getCompactionSettings(session.model);
  await session.prompt("NEW_FOREGROUND_TURN".padEnd(settings.keepRecentTokens * 4, "x"));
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
  const preparation = { messagesToSummarize: [...messages], turnPrefixMessages: [], settings };
  await session.extensionRunner.emit({ type: "session_before_compact", reason: "threshold",
    signal: new AbortController().signal, preparation, branchEntries: session.sessionManager.getBranch() } as any);
  assert.match((preparation as any).previousSummary, /CANDIDATE/);
  assert.equal(preparation.messagesToSummarize.length, 2);
  assert.match(JSON.stringify(preparation.messagesToSummarize), /NEW_FOREGROUND_TURN/);
  const original = await readFile(join(root, "pi/session.jsonl"), "utf8");
  assert.doesNotMatch(original, /CHILD_RAW_DATA|PROJECT_MEMORY_|CANDIDATE/);
  assert.match(original, /END4/);
});

test("v0 preparation keeps its plan tool and live Init, hiding optional tools again on preflight", async t => {
  const mains: any[] = [];
  const { root, config, peer } = await fixture(t, (request, response) => {
    if (JSON.stringify(request.messages).includes("Review whether the assistant can end")) {
      return text(response, '{"continue":false,"next_action":""}');
    }
    mains.push(request);
    if (mains.length > 1) return text(response, "Done.");
    response.writeHead(200, { "content-type": "text/event-stream" });
    frame(response, { role: "assistant", tool_calls: [{ index: 0, id: "gpu", type: "function",
      function: { name: "tool_search", arguments: '{"query":"get_available_gpu"}' } }] });
    frame(response, {}, "tool_calls");
    response.end("data: [DONE]\n\n");
  });
  t.after(() => rm(root, { recursive: true, force: true }));
  await mkdir(join(root, "pi/terminal-output"), { recursive: true });
  let revision = 4;
  t.mock.method(peer, "request", async (method: string, args: any) => {
    if (method === "preparation.version") {
      assert.equal(args.include_training_init, true);
      return { revision, training_init: { next_action: "KEEP_INIT_" + revision } };
    }
    assert.equal(method, "project.memory");
    assert.equal(args.view, "decision");
    return "LATEST_PLAN_" + revision;
  });
  const names = ["get_available_gpu", "get_project_reward", "get_storage_url", "set_preparation_plan", "plan_validate"];
  const { session } = await createPiSession({ ...config, preparation_dialogue: true, project_memory: true,
    terminal_backend: "os-sandbox", tool_allowlist: ["read", ...names],
    tools: names.map(name => ({ name, description: name, input_schema: { type: "object", properties: {} } })) }, peer);
  t.after(() => session.dispose());
  const toolsAt = (i: number) => mains[i].tools.map((t: any) => t.function.name);
  await session.prompt("准备训练计划");
  assert(toolsAt(0).includes("set_preparation_plan"));
  assert(toolsAt(0).includes("tool_search"));
  assert(toolsAt(0).includes("get_available_gpu"));
  assert(toolsAt(0).includes("get_project_reward"));
  assert(!toolsAt(0).includes("get_storage_url"));
  assert.deepEqual(mains[0].tools, mains[1].tools);
  assert(toolsAt(1).includes("get_available_gpu"));
  assert.match(JSON.stringify(mains[1].messages), /KEEP_INIT_4/);
  revision++;
  await session.prompt("只预检计划");
  assert(toolsAt(2).includes("plan_validate"));
  for (const name of ["tool_search", "set_preparation_plan", "get_available_gpu", "get_project_reward"]) assert(!toolsAt(2).includes(name));
  const messages = JSON.stringify(mains[2].messages);
  assert.match(messages, /KEEP_INIT_5/);
  assert.match(messages, /LATEST_PLAN_5/);
  assert.doesNotMatch(messages, /KEEP_INIT_4|LATEST_PLAN_4/);
  await session.sendCustomMessage({ customType: "pyromind.recovery", display: false,
    details: { plan_preflight: true }, content: "Resume preflight." }, { triggerTurn: true });
  assert.deepEqual(toolsAt(3), toolsAt(2));
  assert.match(JSON.stringify(mains[3].messages), /LATEST_PLAN_5/);
});

test("a user steering an execution refreshes memory and cannot inherit temporary tools", async t => {
  const mains: any[] = [];
  const { root, config, peer } = await fixture(t, (request, response) => {
    if (JSON.stringify(request.messages).includes("Review whether the assistant can end")) {
      return text(response, '{"continue":false,"next_action":""}');
    }
    mains.push(request);
    if (mains.length === 2) session.agent.steer({ role: "user", content: "只预检计划，不要保存", timestamp: Date.now() });
    if (mains.length > 1) return text(response, "Done.");
    response.writeHead(200, { "content-type": "text/event-stream" });
    frame(response, { role: "assistant", tool_calls: [{ index: 0, id: "gpu", type: "function",
      function: { name: "tool_search", arguments: '{"query":"training_analysis"}' } }] });
    frame(response, {}, "tool_calls");
    response.end("data: [DONE]\n\n");
  });
  t.after(() => rm(root, { recursive: true, force: true }));
  t.mock.method(peer, "request", async (method: string, args: any) => {
    if (method === "preparation.version") return 7;
    assert.equal(method, "project.memory");
    return "CONTEXT_" + args.view;
  });
  const names = ["get_project_assets", "set_iteration_plan", "training_analysis", "plan_validate"];
  const { session } = await createPiSession({ ...config, project_dialogue: true, project_memory: true,
    tool_allowlist: ["read", "write", ...names],
    tools: names.map(name => ({ name, description: name, input_schema: { type: "object", properties: {} } })) }, peer);
  t.after(() => session.dispose());
  await session.sendCustomMessage({ customType: "pyromind.external_task", display: false,
    details: { kind: "project_continue", task_id: "t", stage_kind: "train" },
    content: "EXECUTE_OLD_REQUEST" }, { triggerTurn: true });
  assert.match(JSON.stringify(mains[1].messages), /CONTEXT_execution/);
  assert(mains[1].tools.some((t: any) => t.function.name === "training_analysis"));
  const latest = JSON.stringify(mains[2].messages);
  assert.match(latest, /CONTEXT_decision/);
  assert.match(latest, /只预检计划/);
  assert.doesNotMatch(latest, /EXECUTE_OLD_REQUEST|CONTEXT_execution/);
  const tools = mains[2].tools.map((t: any) => t.function.name);
  assert(tools.includes("read"));
  for (const name of ["tool_search", "write", "set_iteration_plan", "training_analysis", "plan_validate"]) {
    assert(!tools.includes(name), name);
  }
});

test("Main routes plan saves to an active handoff without enabling workspace writes", async () => {
  const metrics = new ContextMetrics(100000);
  const search = new ExecutionCatalog(metrics, true, true);
  let lookup: any;
  let active = search.reset(["handoff_to_platform", "tool_search", "write"]);
  search.install({
    registerTool: (tool: unknown) => { lookup = tool; },
    getAllTools: () => active.map(name => ({name})),
    getActiveTools: () => active,
    setActiveTools: (next: string[]) => { active = next; },
  } as any);
  const find = async (query: string) => (await lookup.execute("id", {query})).details;
  for (const query of ["set_preparation_plan", "plan save draft preparation", "set_iteration_plan"]) {
    assert.deepEqual((await find(query)).available_now, ["handoff_to_platform"]);
    assert(search.hidden("write"));
  }
  assert.equal(metrics.searches.loaded, 0);
  assert.deepEqual((await find("save draft plan file")).available_now, ["write"]);
  active = search.reset(["tool_search", "write"]);
  assert.deepEqual(await find("set_preparation_plan"), {searchable: ["write"]});
});
