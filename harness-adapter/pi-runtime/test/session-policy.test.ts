import assert from "node:assert/strict";
import { mkdtemp, mkdir, writeFile, symlink, rm } from "node:fs/promises";
import { realpathSync } from "node:fs";
import { join } from "node:path";
import test from "node:test";
import type { AgentTool } from "@earendil-works/pi-agent-core";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { capabilityCeiling, restrictSkillReads } from "../src/session-policy.js";

test("conversation capability ceiling hides plugin tools and rejects direct calls", () => {
  const handlers = new Map<string, (...args: any[]) => any>();
  let active: string[] = [];
  const pi = {
    on: (name: string, handler: any) => handlers.set(name, handler),
    getAllTools: () => ["read", "create_experiment_plan", "terminal", "subagent", "genome_run"].map(name => ({ name })),
    setActiveTools: (names: string[]) => { active = names; },
  } as unknown as ExtensionAPI;
  capabilityCeiling(["read", "create_experiment_plan"])(pi);
  handlers.get("session_start")!();
  assert.deepEqual(active, ["read", "create_experiment_plan"]);
  assert.equal(handlers.get("tool_call")!({ toolName: "subagent" }).block, true);
  assert.equal(handlers.get("tool_call")!({ toolName: "read" }), undefined);
  active.push("terminal");
  handlers.get("before_agent_start")!();
  assert.deepEqual(active, ["read", "create_experiment_plan"]);
});

test("skill capability ceiling enforces reads through aliases, absolute paths and symlinks", async t => {
  const root = realpathSync(await mkdtemp("/tmp/pi-skill-policy-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const skills = join(root, "skills"), allowed = join(skills, "selected"), denied = join(skills, "other");
  await mkdir(allowed, { recursive: true }); await mkdir(denied);
  await writeFile(join(allowed, "SKILL.md"), "selected");
  await writeFile(join(denied, "SKILL.md"), "other");
  await symlink(denied, join(allowed, "escape"));
  let calls = 0;
  const tool = { name: "read", execute: async () => { calls++; return { content: [{ type: "text", text: "read" }], details: {} }; } } as unknown as AgentTool;
  const restricted = restrictSkillReads(tool, root, [skills], [allowed], skills);
  await restricted.execute("allowed", { path: ".agents/skills/selected/SKILL.md" });
  for (const path of [".agents/skills/other/SKILL.md", join(denied, "SKILL.md"), ".agents/skills/selected/escape/SKILL.md", ".agents/skills"]) {
    await assert.rejects(() => restricted.execute("denied", { path }), /not enabled.*Available skills: selected/);
  }
  assert.equal(calls, 1);

  const sandboxRestricted = restrictSkillReads(
    tool,
    root,
    [skills],
    [allowed],
    skills,
    { canonicalizeWorkspacePaths: false },
  );
  await assert.rejects(
    () => sandboxRestricted.execute("remote-denied", {
      path: "/target-workspace/.pyromind-agent/conv-1/.agents/skills/other/SKILL.md",
    }),
    /not enabled.*Available skills: selected/,
  );
  await sandboxRestricted.execute("remote-allowed", {
    path: "/target-workspace/.pyromind-agent/conv-1/.agents/skills/selected/SKILL.md",
  });
  assert.equal(calls, 2);
});

test("searches of the skill catalog project only the conversation or role's grants", async t => {
  const workspace = realpathSync(await mkdtemp("/tmp/pi-skill-catalog-"));
  t.after(() => rm(workspace, { recursive: true, force: true }));
  const skills = join(workspace, "skills");
  const names = ["inference-evaluation", "model-evaluation-preparation"];
  const roots = names.map(name => join(skills, name));
  const hidden = join(skills, "hidden");
  for (const dir of [...roots, hidden]) {
    await mkdir(dir, { recursive: true });
    await writeFile(join(dir, "SKILL.md"), "stage_prediction_init\n");
  }
  await writeFile(join(skills, "root.md"), "stage_prediction_init\n");
  await symlink(join(hidden, "SKILL.md"), join(roots[0], "alias.md"));
  await symlink(hidden, join(roots[1], "other"));
  const guard = (name: string, grants = roots, allowed = names) => restrictSkillReads(
    { name, execute: async () => { throw new Error("must not search the whole root"); } } as unknown as AgentTool,
    workspace, [skills], grants, skills, { canonicalizeWorkspacePaths: false, allowedSkillNames: allowed },
  );
  const request = { path: ".agents/skills", glob: "*.md", pattern: "bbox_iou|stage_prediction_init|xyxy", limit: 100 };
  const matches = await guard("grep").execute("grep", request);
  assert.deepEqual(matches.content, [{ type: "text", text: names.map(
    name => `.agents/skills/${name}/SKILL.md:1:stage_prediction_init`,
  ).join("\n") }]);
  const first = await guard("grep").execute("limit", { ...request, limit: 1 });
  assert.deepEqual(first.details, { truncated: true });
  assert.doesNotMatch(JSON.stringify(first.content), /model-evaluation-preparation/);
  const files = await guard("find").execute("find", { path: "./.agents/skills/", glob: "inference-*/SKILL.md" });
  assert.deepEqual(files.content, [{ type: "text", text: ".agents/skills/inference-evaluation/SKILL.md" }]);
  const list = await guard("ls", roots.slice(1), names.slice(1)).execute("list", { path: request.path });
  assert.deepEqual(list.content, [{ type: "text", text: "model-evaluation-preparation/" }]);
  const none = await guard("grep", [], []).execute("empty", { ...request, catalog: ["hidden"], allowedRoots: [hidden] });
  assert.deepEqual(none.content, [{ type: "text", text: "" }]);
  await assert.rejects(guard("grep").execute("denied", { ...request, path: ".agents/skills/hidden" }), /not enabled/);
  await assert.rejects(guard("read").execute("root", { path: request.path }), /not enabled/);
  await assert.rejects(guard("find").execute("unavailable", { path: "./.agents//skills/./hidden" }), /not enabled/);
});

test("sandbox reads leave remote and workspace paths to the execution plane", async () => {
  let calls = 0;
  const seen: string[] = [];
  const tool = { name: "read", execute: async (_id: string, args: { path: string }) => {
    calls++;
    seen.push(args.path);
    return { content: [{ type: "text", text: "remote" }], details: {} };
  } } as unknown as AgentTool;
  const restricted = restrictSkillReads(
    tool,
    "/tmp/pi-skill-policy-conversation",
    ["/tmp/pi-skill-policy-resources"],
    ["/tmp/pi-skill-policy-resources/allowed"],
    "/tmp/pi-skill-policy-resources",
    { canonicalizeWorkspacePaths: false },
  );

  for (const path of [
    "/target-workspace/datasets/demo/avi/train.jsonl",
    "public_data/generated/output.jsonl",
  ]) {
    await restricted.execute("remote", { path });
  }

  assert.equal(calls, 2);
  assert.deepEqual(seen, [
    "/target-workspace/datasets/demo/avi/train.jsonl",
    "public_data/generated/output.jsonl",
  ]);
});

test("sandbox skill entry reads prefer existing files and recover only exact granted aliases", async t => {
  const workspace = realpathSync(await mkdtemp("/tmp/pi-skill-entry-"));
  t.after(() => rm(workspace, { recursive: true, force: true }));
  const skills = join(workspace, "skills");
  const names = ["avi-baseline-evaluation", "dataset-labeling"];
  const allowed = names.map(name => join(skills, name));
  for (const root of [...allowed, join(skills, "other")]) {
    await mkdir(root, { recursive: true });
    await writeFile(join(root, "SKILL.md"), "entry");
  }
  const calls: string[] = [];
  const tool = { name: "read", execute: async (_id: string, { path, offset }: { path: string; offset?: number }) => {
    calls.push(path);
    if (path.startsWith(".agents/skills/") || offset === 2) {
      return { content: [{ type: "text", text: path }], details: { offset } };
    }
    if (offset === 3) throw Object.assign(new Error("access denied"), { code: "EACCES" });
    const requested = path.startsWith("/") ? path : "/workspace/.pyromind-agent/current/" + path;
    throw new Error("sandbox read failed (1): " + requested);
  } } as unknown as AgentTool;
  const guard = (grants = allowed, labels = names) => restrictSkillReads(tool, workspace, [skills], grants, skills,
    { canonicalizeWorkspacePaths: false, allowedSkillNames: labels });
  const read = guard();
  for (const path of [
    "/workspace/.agents/skills/avi-baseline-evaluation/SKILL.md",
    "avi-baseline-evaluation/SKILL.md", "dataset-labeling/SKILL.md",
  ]) {
    const expected = path.startsWith("/") ? path.slice("/workspace/".length) : ".agents/skills/" + path;
    const result = await read.execute("missing", { path, offset: 1 });
    assert.deepEqual(calls.splice(0), [path, expected]);
    assert.deepEqual(result.details, { offset: 1 });
    await read.execute("existing", { path, offset: 2 });
    assert.deepEqual(calls.splice(0), [path]);
    await assert.rejects(read.execute("forbidden", { path, offset: 3 }), /access denied/);
    assert.deepEqual(calls.splice(0), [path]);
  }
  await assert.rejects(guard(allowed.slice(0, 1), names.slice(0, 1)).execute("denied", {
    path: "/workspace/.pyromind-agent/current/.agents/skills/other/SKILL.md",
  }), (error: Error) => {
    assert.match(error.message, /\.agents\/skills\/avi-baseline-evaluation\/SKILL\.md/);
    assert.doesNotMatch(error.message, /dataset-labeling|other|pi-skill-entry/);
    return true;
  });
  assert.deepEqual(calls, []);
  for (const path of ["other/SKILL.md", "public_data/dataset-labeling/SKILL.md",
    "dataset-labeling/references/guide.md", "../dataset-labeling/SKILL.md"]) {
    await assert.rejects(read.execute("unrelated", { path }), /sandbox read failed/);
    assert.deepEqual(calls.splice(0), [path]);
  }
  const path = "avi-baseline-evaluation/SKILL.md";
  const ambiguous = guard(allowed, [names[0], names[0]]);
  await assert.rejects(ambiguous.execute("ambiguous", { path }), /sandbox read failed/);
  assert.deepEqual(calls.splice(0), [path]);
  await rm(join(allowed[0], "SKILL.md"));
  await symlink(join(skills, "other", "SKILL.md"), join(allowed[0], "SKILL.md"));
  await assert.rejects(read.execute("escape", { path }), /sandbox read failed/);
  assert.deepEqual(calls.splice(0), [path]);
});

test("EchoMind scopes notifications, retries and direct tool calls to the granted stage", () => {
  const handlers = new Map<string, (...args: any[]) => any>();
  let active: string[] = [];
  const allowed = ["read", "terminal", "edit", "record_plan_task", "run_checkpoint_eval", "get_storage_url",
    "product_versions", "graph_repair_proposal", "propose_runtime_resources",
    "training_analysis", "set_iteration_plan", "set_preparation_plan", "review_iteration_reward", "label_studio_project"];
  const pi = {
    on: (name: string, handler: any) => handlers.set(name, handler),
    getAllTools: () => [...allowed, "subagent"].map(name => ({ name })),
    setActiveTools: (names: string[]) => { active = names; },
  } as unknown as ExtensionAPI;
  capabilityCeiling(allowed, true)(pi);
  const start = handlers.get("before_agent_start")!;
  const notify = (kind: string, stage_kind?: string, customType = "pyromind.external_task") => {
    start({ messageType: "custom", message: { customType, details: { kind, stage_kind } } });
    assert(!active.includes("subagent"));
    for (const toolName of allowed) assert.equal(!!handlers.get("tool_call")!({ toolName, input: { action: "read" } })?.block, !active.includes(toolName));
  };
  notify("project_start", "dataset");
  assert(!active.includes("run_checkpoint_eval") && active.includes("record_plan_task"));
  assert(active.includes("label_studio_project"));
  notify("project_continue", "train");
  assert(active.includes("run_checkpoint_eval") && active.includes("set_iteration_plan"));
  assert(!active.includes("label_studio_project"));
  notify("workflow_run", "dataset");
  assert(!active.includes("run_checkpoint_eval") && active.includes("label_studio_project"));
  notify("preparation_evidence");
  assert(active.includes("set_preparation_plan") && !active.includes("training_analysis"));
  assert(active.includes("label_studio_project"));
  notify("data_preparation", "dataset", "pyromind.recovery");
  assert(active.includes("label_studio_project"));
  notify("preparation_review", undefined, "pyromind.recovery");
  assert(active.includes("label_studio_project"));
  for (const stage of ["init", "eval"]) {
    notify("evaluation", stage);
    assert(!active.includes("label_studio_project"));
  }
  notify("evaluation_failure");
  assert(active.includes("run_checkpoint_eval") && !active.includes("set_iteration_plan"));
  assert(active.includes("get_storage_url"));
  notify("report_handoff", "eval");
  assert.deepEqual(active, ["read", "product_versions"]);
  assert(handlers.get("tool_call")!({
    toolName: "get_storage_url", input: { paths: ["#echomind-report=v1477"] },
  }).block);
  notify("report_handoff", "train", "pyromind.recovery");
  assert.deepEqual(active, ["read", "product_versions"]);
  assert(handlers.get("tool_call")!({ toolName: "product_versions", input: { action: "save" } }).block);
  notify("echomind_resource_repair");
  assert(active.includes("propose_runtime_resources") && !active.includes("terminal"));
  notify("echomind_debug_repair");
  assert(active.includes("graph_repair_proposal") && !active.includes("propose_runtime_resources"));
  start({ messageType: "user", prompt: "report_handoff" });
  assert.equal(handlers.get("tool_call")!({
    toolName: "get_storage_url", input: { paths: ["public_data/report.html"] },
  }), undefined);
  assert.deepEqual(active, allowed);
  notify("project_start", "unknown");
  assert.deepEqual(active, allowed);
});

test("a relay preserves restricted notices and keeps experiment operations available for new outcomes", () => {
  const handlers = new Map<string, (...args: any[]) => any>();
  const relayTool = "handoff_to_main";
  const experiment = ["read", "terminal", "sdk_query", "validate_workflow_dsl", "get_available_gpu",
    "submit_workflow", "set_iteration_plan", "run_checkpoint_eval", "training_analysis", "label_studio_project", relayTool];
  const granted = [...experiment, "plan_validate"];
  let active: string[] = [];
  capabilityCeiling(granted, true, undefined, "focused", relayTool)({
    on: (name: string, handler: any) => handlers.set(name, handler),
    getAllTools: () => granted.map(name => ({ name })),
    setActiveTools: (names: string[]) => { active = names; },
  } as unknown as ExtensionAPI);
  const start = (customType: string, details: object) =>
    handlers.get("before_agent_start")!({ messageType: "custom", message: { customType, details } });
  const call = (toolName: string) => handlers.get("tool_call")!({ toolName, input: {} });
  for (const kind of ["report_handoff", "echomind_resource_repair", "echomind_debug_repair"]) {
    start("pyromind.recovery", { kind });
    assert(!active.includes(relayTool));
    assert.equal(call(relayTool).block, true);
    assert.equal(call("submit_workflow").block, true);
    assert.equal(call("label_studio_project").block, true);
  }
  start("pyromind.handoff", { plan_preflight: true });
  assert.deepEqual(active, ["read", "sdk_query", "plan_validate"]);
  assert.equal(call(relayTool).block, true);
  start("pyromind.handoff", {});
  assert.deepEqual(active, experiment);
  for (const name of experiment) assert.equal(call(name), undefined);
});

test("focused reads replace only the granted operation in the current turn", () => {
  const handlers = new Map<string, (...args: any[]) => any>();
  let active: string[] = [];
  const names = ["read", "terminal", "product_versions", "artifact_read", "plan_validate",
    "set_preparation_plan", "studio_task_status", "sdk_query", "run_checkpoint_eval", "eval_inspect"];
  const pi = {
    on: (name: string, handler: any) => handlers.set(name, handler),
    getAllTools: () => names.map(name => ({ name })),
    setActiveTools: (names: string[]) => { active = names; },
  } as unknown as ExtensionAPI;
  capabilityCeiling(names, true)(pi);
  const start = handlers.get("before_agent_start")!;
  const call = handlers.get("tool_call")!;
  start({ messageType: "custom", message: { customType: "pyromind.recovery", details: { kind: "report_handoff" } } });
  assert.deepEqual(active, ["read", "artifact_read"]);
  assert.equal(call({ toolName: "product_versions", input: { action: "read" } }).block, true);
  start({ messageType: "user", prompt: "只预检当前计划，不要保存" });
  assert.deepEqual(active, ["read", "artifact_read", "plan_validate", "sdk_query"]);
  assert.equal(call({ toolName: "set_preparation_plan", input: {} }).block, true);
  for (const [kind, lookups] of [
    ["project_start", []], ["project_continue", []],
    ["workflow_run", ["studio_task_status", "eval_inspect"]], ["evaluation_failure", ["eval_inspect"]],
  ] as const) {
    start({ messageType: "custom", message: { customType: "pyromind.external_task", details: { kind, stage_kind: "train" } } });
    assert.deepEqual(active.filter(name => ["studio_task_status", "eval_inspect"].includes(name)), lookups);
  }
  start({ messageType: "user", prompt: "校验计划并保存" });
  assert.ok(active.includes("set_preparation_plan") && active.includes("eval_inspect"));
  assert.ok(!active.includes("plan_validate") && !active.includes("artifact_read"));
  assert.equal(call({ toolName: "sdk_query", input: { operation: "get_task" } }).block, true);
  assert.equal(call({ toolName: "run_checkpoint_eval", input: { operation: "inspect" } }).block, true);
  assert.equal(call({ toolName: "run_checkpoint_eval", input: { operation: "retry" } }), undefined);
});

test("preflight aliases do not grant missing parent operations", () => {
  const handlers = new Map<string, (...args: any[]) => any>();
  let active: string[] = [];
  const names = ["read", "studio_task_status", "eval_inspect", "plan_validate", "artifact_read"];
  const pi = {
    on: (name: string, handler: any) => handlers.set(name, handler),
    getAllTools: () => names.map(name => ({ name })),
    setActiveTools: (names: string[]) => { active = names; },
  } as unknown as ExtensionAPI;
  capabilityCeiling(names, true)(pi);
  handlers.get("before_agent_start")!({ messageType: "user", prompt: "只预检计划" });
  assert.deepEqual(active, ["read"]);
});
