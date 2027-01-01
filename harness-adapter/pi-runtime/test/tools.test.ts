import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { createServer } from "node:http";
import { mkdtemp, mkdir, readFile, realpath, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import type { AgentTool } from "@earendil-works/pi-agent-core";
import { SandboxManager } from "@anthropic-ai/sandbox-runtime";
import { validateToolArguments } from "@earendil-works/pi-ai";
import type { JsonlRpcPeer } from "../src/rpc-peer.js";
import { restrictSkillReads } from "../src/session-policy.js";
import {
  businessTool,
  createTools,
  normalizeBusinessToolContent,
  safePath,
  type SandboxTools,
} from "../src/tools.js";
import { outputPreview, withOutputReads } from "../src/tool-output.js";
import { WorkspaceAccessPolicy } from "../src/workspace-policy.js";
import { AgentSandbox } from "../src/sandbox-agent.js";
import { isRecord } from "../src/protocol.js";

for (const name of ["set_preparation_plan", "set_iteration_plan"])
test(`business tool ${name} carries trusted context separately from model arguments`, async () => {
  let request: unknown;
  const peer = { request: async (_method: string, params: unknown) => {
    request = params; return {content: [], details: {}, is_error: false};
  } } as unknown as JsonlRpcPeer;
  const config = { name, description: "", inputSchema: {} };
  const tool = businessTool(peer, config, undefined, () => ({preparation_revision: 5}));
  const args = {entry_task_id: "first", plan: {}};
  assert.ok(tool.prepareArguments);
  assert.equal(tool.prepareArguments(args), args);
  const tasks = ["record", "media", "other"].map(split_unit => ({ training_data: {split_unit, train_fields: {q: "prompt"}} }));
  const expected = [{training_data: {train_fields: {q: "prompt"}}}, ...tasks.slice(1)];
  for (const plan of [{tasks}, JSON.stringify({tasks})]) {
    assert.deepEqual(tool.prepareArguments({...args, plan}), {...args, plan: {tasks: expected}});
  }
  assert.equal(tasks[0]?.training_data.split_unit, "record");
  for (const plan of ["[]", "null", "incomplete {"]) {
    const invalid = { ...args, plan };
    assert.equal(tool.prepareArguments(invalid), invalid);
  }
  const fields = { goal: "finetune", tasks: [{ id: "first" }], stages: [], resources: [] };
  const options = { entry_task_id: "first", start_execution: false };
  for (const input of [
    { ...options, ...fields },
    { ...options, goal: fields.goal, plan: { tasks: fields.tasks, stages: [], resources: [] } },
  ]) {
    const original = structuredClone(input);
    assert.deepEqual(tool.prepareArguments(input), { ...options, plan: fields });
    assert.deepEqual(input, original);
  }
  const conflict = { ...options, goal: "other", plan: fields };
  assert.equal(tool.prepareArguments(conflict), conflict);
  assert.deepEqual(tool.prepareArguments({ ...fields, unknown: true }), { plan: fields, unknown: true });
  const prepared = tool.prepareArguments({ ...args, plan: JSON.stringify(args.plan) });
  await tool.execute("call", prepared, undefined);
  assert.deepEqual(request, {
    preparation_revision: 5, tool_call_id: "call",
    tool_name: name, arguments: args,
  });
});

test("GPU preflight keeps the same tool call open until capacity returns", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const responses = [
    [],
    { stage: "gpu", error: "PyroMindAPIError", http_status: null },
    { stage: "gpu", http_status: 503 },
    [],
    ["NVIDIA-H20"],
  ];
  const request = t.mock.fn(async () => ({
    content: [], details: { gpu: responses.shift() }, is_error: false,
  }));
  const update = t.mock.fn();
  const tool = businessTool({ request } as unknown as JsonlRpcPeer, {
    name: "get_available_gpu", description: "", inputSchema: {},
  });
  const args = { expected_cluster: "cn-east-1#pre2" };
  const result = tool.execute("preflight", args, undefined, update);
  for (let probes = 1; probes <= 4; probes++) {
    await new Promise(setImmediate);
    t.mock.timers.tick(4_999);
    await new Promise(setImmediate);
    assert.equal(request.mock.callCount(), probes);
    t.mock.timers.tick(1);
  }
  const { timings_ms, ...ready } = (await result).details;
  assert.ok(timings_ms.gpu_wait >= 0 && timings_ms.gpu_probe >= 0);
  assert.deepEqual(ready, {
    gpu: ["NVIDIA-H20"], resultCategory: "success", gpu_probes: 5,
  });
  assert.equal(update.mock.callCount(), 1);
  assert.deepEqual(request.mock.calls.map(call => call.arguments), Array(5).fill([
    "tool.execute", { tool_call_id: "preflight", tool_name: "get_available_gpu", arguments: args },
    undefined,
  ]));
});

test("GPU preflight returns authorization failures encountered while polling", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const forbidden = { stage: "gpu", http_status: 403 };
  const responses = [[], forbidden];
  const request = t.mock.fn(async () => ({
    content: [], details: { gpu: responses.shift() }, is_error: false,
  }));
  const tool = businessTool({ request } as unknown as JsonlRpcPeer, {
    name: "get_available_gpu", description: "", inputSchema: {},
  });
  const result = tool.execute("preflight", {});
  await new Promise(setImmediate);
  t.mock.timers.tick(5_000);
  const { timings_ms, ...denied } = (await result).details;
  assert.deepEqual(denied, { gpu: forbidden, resultCategory: "success", gpu_probes: 2 });
  assert.equal(request.mock.callCount(), 2);
});

test("GPU preflight supports snapshots and stops polling on cancellation", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const request = t.mock.fn(async () => ({ content: [], details: { gpu: [] }, is_error: false }));
  const tool = businessTool({ request } as unknown as JsonlRpcPeer, {
    name: "get_available_gpu", description: "", inputSchema: {},
  });
  const { timings_ms, ...snapshot } = (await tool.execute("snapshot", { wait_for_available: false })).details;
  assert.equal(timings_ms.gpu_wait, 0);
  assert.deepEqual(snapshot, { gpu: [], resultCategory: "success", gpu_probes: 1 });
  const controller = new AbortController();
  const update = t.mock.fn(() => controller.abort());
  await assert.rejects(tool.execute("cancelled", {}, controller.signal, update), { name: "AbortError" });
  t.mock.timers.tick(5_000);
  assert.equal(request.mock.callCount(), 2);
});

test("encoded preparation plans still require a single object matching the tool schema", () => {
  const tool = businessTool({} as JsonlRpcPeer, {
    name: "set_preparation_plan", description: "",
    inputSchema: { type: "object", properties: {
      plan: { type: "object", properties: { goal: { type: "string" } }, required: ["goal"] },
    }, required: ["plan"] },
  });
  for (const plan of ["{", "[]", "null", JSON.stringify('{"goal":"PCB"}'), '{"wrong":"field"}']) {
    const args = tool.prepareArguments!({ plan });
    assert.deepEqual(args, { plan: plan === '{"wrong":"field"}' ? { wrong: "field" } : plan });
    assert.throws(() => validateToolArguments(tool, {
      type: "toolCall", id: "plan", name: tool.name, arguments: args,
    }), /Validation failed/);
  }
});

test("business tool content converts inline image URLs for Pi", () => {
  assert.deepEqual(normalizeBusinessToolContent([
    { type: "text", text: "preview" },
    {
      type: "image",
      image_urls: [
        "data:image/png;base64,aGVsbG8=",
        "data:image/jpeg;base64,d29ybGQ=",
      ],
    },
  ]), [
    { type: "text", text: "preview" },
    { type: "image", data: "aGVsbG8=", mimeType: "image/png" },
    { type: "image", data: "d29ybGQ=", mimeType: "image/jpeg" },
  ]);
});

test("business tool content accepts Pi MIME aliases", () => {
  assert.deepEqual(normalizeBusinessToolContent([
    { type: "image", data: "aGVsbG8=", mime_type: "image/png" },
    { type: "image", data: "d29ybGQ=", mimeType: "image/jpeg" },
  ]), [
    { type: "image", data: "aGVsbG8=", mimeType: "image/png" },
    { type: "image", data: "d29ybGQ=", mimeType: "image/jpeg" },
  ]);
});

test("business tool content makes unsupported image URLs visible", () => {
  assert.deepEqual(normalizeBusinessToolContent([
    {
      type: "image",
      image_urls: [
        "https://example.com/image.png",
        "data:image/png;base64,not base64",
      ],
    },
  ]), [
    { type: "text", text: "[Image omitted: Pi only accepts inline base64 image data.]" },
    { type: "text", text: "[Image omitted: Pi only accepts inline base64 image data.]" },
  ]);
});

test("workspace write and edit results report mutations while reads do not", async (context) => {
  const root = await realpath(await mkdtemp(join(tmpdir(), "pi-file-mutation-")));
  context.after(() => rm(root, { recursive: true, force: true }));
  let persisted = Buffer.alloc(0);
  context.mock.method(globalThis, "fetch", async (input: URL, init: RequestInit) => {
    assert.equal(new URL(String(input)).pathname, "/files");
    if (init.method === "PUT") {
      persisted = Buffer.from(init.body as Uint8Array);
      return new Response(null, { status: 204 });
    }
    return new Response(persisted);
  });
  const tools = await createTools({} as JsonlRpcPeer, root, "sandbox", [], undefined, undefined, [], {
    sandbox: async () => ({
      baseUrl: "http://actor.test", actorTarget: "dev/test", sandboxId: "dev/test",
      workspacePath: "/workspace/.pyromind-agent/current", storagePath: "/workspace",
    }),
  });
  const write = tools.find(tool => tool.name === "write")!;
  const edit = tools.find(tool => tool.name === "edit")!;
  const read = tools.find(tool => tool.name === "read")!;
  const path = "public_data/workflow.py";
  const written = await write.execute("write", { path, content: "before" });
  assert.equal(written.details.workspace_changed, true);
  const edited = await edit.execute("edit", { path, edits: [{ oldText: "before", newText: "after" }] });
  assert.equal(edited.details.workspace_changed, true);
  assert.equal(typeof edited.details.diff, "string");
  assert.match(JSON.stringify(read.parameters), /activity_title/);
  assert.doesNotMatch(JSON.stringify(write.parameters), /activity_title/);
  const raw = { path, activity_title: "核对工作流" };
  const input = read.prepareArguments!(raw);
  assert.deepEqual(input, { path });
  assert.equal(raw.activity_title, "核对工作流");
  assert.deepEqual(read.prepareArguments!({ path, offset: 2, limit: 4, activity_title: 42 }), { path, offset: 2, limit: 4 });
  const observed = await read.execute("read", input);
  assert.doesNotMatch(JSON.stringify(observed), /核对工作流/);
  assert.equal(observed.details?.workspace_changed, undefined);
  assert.equal(persisted.toString(), "after");
  persisted = Buffer.from("line\n".repeat(202));
  const eof = await read.execute("read", { path, offset: 210, limit: 180 });
  assert.deepEqual(eof.details, { eof: true, totalLines: 203 });
  assert.match(JSON.stringify(eof.content), /End of file.*203.*210/);
  const page = await read.execute("read", { path, offset: 1, limit: 3 });
  assert.match(JSON.stringify(page.content), /Use offset=4/);
  await assert.rejects(read.execute("read", { path: "../outside", offset: 210 }), /PATH_SCOPE_ERROR/);
});

test("sandbox read resolves the remote endpoint for Storage paths", async (context) => {
  const root = await realpath(await mkdtemp(join(tmpdir(), "pi-tools-sandbox-read-")));
  context.after(() => rm(root, { recursive: true, force: true }));
  const requested: string[] = [];
  const fileApi = createServer((request, response) => {
    const url = new URL(request.url ?? "/", "http://localhost");
    requested.push(url.searchParams.get("path") ?? "");
    response.end("sample");
  });
  await new Promise<void>((resolve) => fileApi.listen(0, "127.0.0.1", resolve));
  context.after(() => fileApi.close());
  const endpointUrl = `http://127.0.0.1:${(fileApi.address() as { port: number }).port}`;
  let ensures = 0;
  const tools = await createTools(
    {} as JsonlRpcPeer,
    root,
    "sandbox",
    [],
    undefined,
    undefined,
    [],
    {
      sandbox: async () => {
        ensures++;
        return {
          baseUrl: endpointUrl,
          wsBaseUrl: endpointUrl,
          sandboxId: "sandbox-1",
          apiKey: "key",
          workspacePath: "/workspace/.pyromind-agent/conv-1",
          storagePath: "/workspace",
        };
      },
    },
  );
  const read = tools.find((tool) => tool.name === "read")!;
  const restricted = restrictSkillReads(
    read,
    root,
    [],
    [],
    undefined,
    { canonicalizeWorkspacePaths: false },
  );

  await restricted.execute("remote-read", {
    path: "/workspace/datasets/demo/avi/train.jsonl",
  });

  assert.equal(ensures, 1);
  assert.deepEqual(requested, ["/workspace/datasets/demo/avi/train.jsonl"]);
});

test("sandbox lanes resolve logical task paths without changing Storage paths", async (context) => {
  const root = await realpath(await mkdtemp(join(tmpdir(), "pi-tools-lane-")));
  context.after(() => rm(root, { recursive: true, force: true }));
  const fileApi = createServer((_request, response) => response.end("sample"));
  await new Promise<void>((resolve) => fileApi.listen(0, "127.0.0.1", resolve));
  context.after(() => fileApi.close());
  const endpointUrl = `http://127.0.0.1:${(fileApi.address() as { port: number }).port}`;
  let sandbox!: SandboxTools;
  await createTools(
    {} as JsonlRpcPeer,
    root,
    "sandbox",
    [],
    undefined,
    undefined,
    [],
    {
      sandbox: async () => ({
        baseUrl: endpointUrl,
        wsBaseUrl: endpointUrl,
        sandboxId: "sandbox-1",
        apiKey: "key",
        workspacePath: "/workspace/.pyromind-agent/conv-1",
        storagePath: "/workspace",
      }),
      onSandboxToolsReady: (tools) => { sandbox = tools; },
    },
  );

  for (const path of ["../escape", "/absolute"]) {
    assert.throws(() => sandbox.createLane("child", path), /inside the conversation root/);
  }
  const lane = sandbox.createLane("child", "public_data/experiment-runs/run-1");
  assert.equal(lane.access.cwd, "public_data/experiment-runs/run-1");
  assert.equal(
    await lane.access.resolvePath("public_data/output.txt", "write"),
    "/workspace/.pyromind-agent/conv-1/public_data/experiment-runs/run-1/public_data/output.txt",
  );
  assert.equal(
    await lane.access.resolvePath("/workspace/datasets/input.jsonl", "read"),
    "/workspace/datasets/input.jsonl",
  );
  await assert.rejects(
    () => lane.access.resolvePath(
      "/workspace/.pyromind-agent/conv-1/public_data/experiment-runs/run-2/public_data/output.txt",
      "write",
    ),
    /PATH_SCOPE_ERROR/,
  );
});

test("only the main Sandbox terminal receives dynamic platform SDK credentials", async (context) => {
  const root = await realpath(await mkdtemp(join(tmpdir(), "pi-sdk-lanes-")));
  context.after(() => rm(root, { recursive: true, force: true }));
  const sdkKeys: unknown[] = [];
  const agent = new AgentSandbox({
    async request(method, params) {
      assert.equal(method, "sandbox.exec");
      assert(isRecord(params.env));
      sdkKeys.push(params.env.PYROMIND_API_KEY);
      return { exit_code: 0 };
    },
  });
  let sandbox!: SandboxTools;
  let contexts = 0;
  await createTools(
    {} as JsonlRpcPeer,
    root, "sandbox", [], undefined, undefined, [],
    {
      sandbox: async () => ({
        agent, sandboxId: "sb-1", baseUrl: "https://example.invalid",
        workspacePath: "/workspace/chat", storagePath: "/workspace",
      }),
      platformSdkEnvironment: async () => {
        contexts++;
        return { PYROMIND_API_KEY: "main-sdk-key" };
      },
      onSandboxToolsReady: (tools) => { sandbox = tools; },
    },
  );
  for (const lane of [sandbox.main, sandbox.workflow, sandbox.createLane("child-worker")]) {
    const terminal = lane.tools.find((tool) => tool.name === "terminal");
    assert(terminal);
    const result = await terminal.execute("call", { command: "echo ok" });
    assert.equal(result.details.resultCategory, "success");
    assert.equal(lane.access.env?.PYROMIND_API_KEY, undefined);
  }
  const mainTerminal = sandbox.main.tools.find((tool) => tool.name === "terminal");
  assert(mainTerminal);
  assert.match(mainTerminal.description, /checkpoint_status .*test_attempts/);
  assert.match(mainTerminal.description, /Prepare Init only through the SDK receipt in prepare-init\.json/);
  assert.match(mainTerminal.description, /validated_workflow_path from validate_workflow_dsl unchanged to submit_validated_workflow/);
  assert.doesNotMatch(mainTerminal.description, /workflowPLAN\.json/);
  const misplaced = await mainTerminal.execute("misplaced-plan", {
    command: "cd /workspace && cp /tmp/plan.json public_data/workflowPLAN.json",
  });
  assert.equal(misplaced.details.resultCategory, "failure");
  assert.match(JSON.stringify(misplaced.content), /Only active Project tasks/);
  assert.match(JSON.stringify(misplaced.content), /conversation read\/write\/edit tools/);
  assert.equal(contexts, 1);
  assert.deepEqual(sdkKeys, ["main-sdk-key", undefined, undefined]);
  const mixedSubmission = await mainTerminal.execute("submit-and-write-plan", {
    command: "python3 - <<'PY'\np = Path('public_data/workflowPLAN.json'); submit_validated_workflow(); p.write_text('{}')\nPY",
  });
  assert.equal(mixedSubmission.details.resultCategory, "failure");
  assert.match(JSON.stringify(mixedSubmission.content), /Command was blocked before execution/);
  assert.match(JSON.stringify(mixedSubmission.content), /submit in a terminal command that does not write the plan/);
  assert.equal(sdkKeys.length, 3);
  for (const command of [
    "cat public_data/workflowPLAN.json",
    "cat public_data/workflowPLAN.json > /tmp/plan-copy.json",
    "cp public_data/workflowPLAN.json /tmp/plan-copy.json",
    "python3 - <<'PY'\nplan_path = 'public_data/workflowPLAN.json'\nprint(open('public_data/inference_dataset_config.json').read())\nPY",
    "python3 - <<'PY'\np = root/'public_data/workflowPLAN.json'\nprint(p.read_text())\nreceipt.write_text('{}')\nPY",
  ]) {
    const result = await mainTerminal.execute("read-plan", { command });
    assert.equal(result.details.resultCategory, "success", command);
  }
  for (const command of [
    "printf '{}' > public_data/workflowPLAN.json",
    "cat /tmp/plan.json | tee public_data/workflowPLAN.json",
    "sed -i 's/pending/running/' public_data/workflowPLAN.json",
    "python3 - <<'PY'\np = root/'public_data/workflowPLAN.json'; plan = json.loads(p.read_text()); p.write_text(json.dumps(plan))\nPY",
    "python3 -c 'Path(\"public_data/workflowPLAN.json\").write_bytes(b\"{}\")'",
  ]) {
    const result = await mainTerminal.execute("write-plan", { command });
    assert.equal(result.details.resultCategory, "failure", command);
    assert.match(JSON.stringify(result.content), /conversation read\/write\/edit tools/);
  }
});

test("OS child terminals do not reuse the main SDK environment provider", {
  skip: process.platform === "darwin"
    ? !existsSync("/usr/bin/sandbox-exec") : !SandboxManager.checkDependencies(),
}, async (context) => {
  const { root, workspace } = await workspaceLayout("pi-sdk-os-");
  context.after(() => rm(root, { recursive: true, force: true }));
  const previous = { TMPDIR: process.env.TMPDIR, TMP: process.env.TMP, TEMP: process.env.TEMP };
  context.after(() => {
    for (const [name, value] of Object.entries(previous)) {
      if (value === undefined) delete process.env[name]; else process.env[name] = value;
    }
  });
  let child: AgentTool | undefined;
  let contexts = 0;
  const tools = await createTools(
    {} as JsonlRpcPeer,
    workspace, "os-sandbox", [], undefined, undefined, [], {
      platformSdkEnvironment: async () => {
        contexts++;
        return {
          PYROMIND_API_KEY: "main-only-sdk-key",
          PYROMIND_BASE_URL: "https://sdk.example/api/v1",
          PYROMIND_SDK_PYTHON: process.execPath,
        };
      },
      onChildTerminalReady: (tool) => { child = tool; },
    },
  );
  assert(child);
  const childResult = await child.execute("child", { command: "test -z \"$PYROMIND_API_KEY\"" });
  assert.equal(childResult.details.resultCategory, "success");
  assert.equal(contexts, 0);
  const main = tools.find((tool) => tool.name === "terminal");
  assert(main);
  const result = await main.execute("main", { command: "printf '%s' \"$PYROMIND_API_KEY\"" });
  assert.equal(result.details.resultCategory, "success");
  assert.equal(contexts, 1);
  assert(JSON.stringify(result).includes("[REDACTED]"));
  assert(!JSON.stringify(result).includes("main-only-sdk-key"));
});

async function workspaceLayout(prefix = "pi-tools-") {
  const root = await mkdtemp(join(tmpdir(), prefix));
  const workspace = join(root, "conversation");
  const skill = join(root, "skill");
  const knowledge = join(root, "knowledge");
  await mkdir(join(workspace, "public_data"), { recursive: true });
  await mkdir(join(workspace, "pi", "terminal-output"), { recursive: true });
  await mkdir(join(skill, "references"), { recursive: true });
  await mkdir(join(knowledge, "nodes", "InputNode"), { recursive: true });
  await writeFile(join(skill, "SKILL.md"), "skill");
  await writeFile(join(skill, "references", "workflow-contracts.md"), "contracts");
  await writeFile(join(knowledge, "nodes", "InputNode", "InputNode.md"), "node");
  const canonicalRoot = await realpath(root);
  return {
    root: canonicalRoot,
    workspace: join(canonicalRoot, "conversation"),
    skill: join(canonicalRoot, "skill"),
    knowledge: join(canonicalRoot, "knowledge"),
  };
}

test("relay staging and private logs cannot be redirected into shared data", async t => {
  const { root, workspace } = await workspaceLayout();
  t.after(() => rm(root, { recursive: true, force: true }));
  const create = () => createTools({} as JsonlRpcPeer, workspace, "os-sandbox", [], undefined, undefined, [],
    { workspaceOnly: true });
  for (const name of ["main-terminal-output", "relay-staging", "pi"]) {
    const target = name === "pi" ? join(workspace, name) : join(workspace, "pi", name);
    await rm(target, { recursive: true, force: true });
    await symlink(join(workspace, "public_data"), target);
    await assert.rejects(create(), /PI_WORKSPACE_INVALID/);
    assert.ok(!existsSync(join(workspace, "public_data/genome-verification")));
    await rm(target);
  }
});

test("after Main attaches, each OS terminal can only read back its own native long output", {
  skip: process.platform === "darwin"
    ? !existsSync("/usr/bin/sandbox-exec") : !SandboxManager.checkDependencies(),
}, async t => {
  const { root, workspace } = await workspaceLayout();
  const previous = { TMPDIR: process.env.TMPDIR, TMP: process.env.TMP, TEMP: process.env.TEMP };
  t.after(async () => {
    for (const [key, value] of Object.entries(previous)) {
      if (value === undefined) delete process.env[key]; else process.env[key] = value;
    }
    await rm(root, { recursive: true, force: true });
  });
  async function side(workspaceOnly: boolean) {
    const owner = { workspaceRoot: workspace, workspaceOnly };
    const tools = await createTools({} as JsonlRpcPeer, workspace, "os-sandbox", [], undefined, undefined, [], owner);
    const terminal = tools.find(tool => tool.name === "terminal")!;
    const read = withOutputReads(tools.find(tool => tool.name === "read")!, owner, {} as any);
    const hooks: Record<string, any> = {};
    outputPreview(owner, [], [])({ on(name: string, handler: unknown) { hooks[name] = handler; } } as any);
    return {
      read: (path: string) => read.execute("read", { path, offset: 1, limit: 1 }),
      canOpen: async (path: string) => {
        const result = await terminal.execute("check", { command: `cat '${path}' >/dev/null` });
        return result.details.exitCode === 0;
      },
      spill: async (marker: string) => {
        const result = await terminal.execute("spill", { command: `printf '${marker}\\n%070000d\\n' 0` });
        assert.equal(result.details.resultCategory, "success");
        assert.ok(result.details.fullOutputPath.startsWith(join(workspace, "pi/relay-staging/")));
        const preview = await hooks.tool_result({ ...result, toolName: "terminal" });
        const path = /Full output: (\S+) /.exec(preview.content[0].text)?.[1];
        assert.ok(path);
        return path;
      },
    };
  }
  const platform = await side(false);
  const main = await side(true);
  for (const [name, owner, other] of [["Platform", platform, main], ["Main", main, platform]] as const) {
    const path = await owner.spill(name);
    assert.match(JSON.stringify((await owner.read(path)).content), new RegExp(name));
    await assert.rejects(other.read(path), /Cannot read tool output/);
    const realPath = name === "Main" ? path.replace("terminal-output", "main-terminal-output") : path;
    assert.equal(await owner.canOpen(realPath), true);
    assert.equal(await other.canOpen(realPath), false);
    assert.equal(await owner.canOpen(path.replace("terminal-output", "relay-staging")), false);
  }
});

test("skills directory grants recursive read access independently of skill discovery", async (context) => {
  const { root, workspace, skill, knowledge } = await workspaceLayout();
  context.after(() => rm(root, { recursive: true, force: true }));
  const skills = join(root, "all-skills");
  await mkdir(skills);
  const policy = await WorkspaceAccessPolicy.create({
    workspaceRoot: workspace,
    readOnlyRoots: [skill],
    skillsDirectory: skills,
    knowledgeRoot: knowledge,
  });
  // New files inherit the directory rule without recreating the policy.
  for (const suffix of [
    "inference-evaluation/SKILL.md",
    "inference-evaluation/references/deep/contracts.md",
    "ordinary/scripts/helper.py",
    ".hidden/config.txt",
  ]) {
    const target = join(skills, suffix);
    await mkdir(join(target, ".."), { recursive: true });
    await writeFile(target, suffix);
    for (const input of [target, `.agents/skills/${suffix}`, `./.agents/skills/${suffix}`]) {
      assert.equal(await readFile(await policy.resolvePath(input, "read"), "utf8"), suffix);
      await assert.rejects(() => policy.resolvePath(input, "write"), /PATH_SCOPE_ERROR/);
    }
  }
  assert.equal(await policy.resolvePath(".agents/skills/", "read"), skills);
  assert.equal(await policy.resolvePath(join(skill, "SKILL.md"), "read"), join(skill, "SKILL.md"));
  assert(policy.terminalReadRoots.includes(skills));
  assert(!policy.terminalWriteRoots.includes(skills));
  await assert.rejects(
    async () => readFile(await policy.resolvePath(".agents/skills/missing/SKILL.md", "read")),
    { code: "ENOENT" },
  );

  const outside = join(root, "all-skills-private");
  await mkdir(outside);
  await writeFile(join(outside, "private.txt"), "private");
  await symlink(outside, join(skills, "escape"));
  await symlink(join(skills, "ordinary"), join(skills, "contained"));
  assert.equal(
    await policy.resolvePath(".agents/skills/contained/scripts/helper.py", "read"),
    join(skills, "ordinary/scripts/helper.py"),
  );
  for (const path of [
    join(outside, "private.txt"),
    ".agents/skills/../all-skills-private/private.txt",
    "./.agents/skills/escape/private.txt",
    ".agents/skills/escape/missing.txt",
    "pi/session.jsonl",
    "../other-conversation/public_data/data.txt",
  ]) {
    await assert.rejects(() => policy.resolvePath(path, "read"), /PATH_SCOPE_ERROR/);
  }
});

test("safePath resolves relative, absolute, normalized, and missing public paths", async () => {
  const { workspace, skill, knowledge } = await workspaceLayout();
  const workflow = join(workspace, "public_data", "workflow.py");

  assert.equal(
    await safePath("public_data/workflow.py", workspace, skill, knowledge, false),
    workflow,
  );
  assert.equal(
    await safePath(workflow, workspace, skill, knowledge, false),
    workflow,
  );
  assert.equal(
    await safePath(
      "public_data/generated/../workflow.py",
      workspace,
      skill,
      knowledge,
      true,
    ),
    workflow,
  );
  assert.equal(
    await safePath(
      "public_data/new/nested/output.jsonl",
      workspace,
      skill,
      knowledge,
      false,
    ),
    join(workspace, "public_data", "new", "nested", "output.jsonl"),
  );
  assert.equal(
    await safePath(join(skill, "SKILL.md"), workspace, skill, knowledge, true),
    join(skill, "SKILL.md"),
  );
  assert.equal(
    await safePath(
      "knowledge/nodes/InputNode/InputNode.md",
      workspace,
      skill,
      knowledge,
      true,
    ),
    join(knowledge, "nodes", "InputNode", "InputNode.md"),
  );
});

test("terminal output logs are read-only and scoped to their conversation", async (t) => {
  const { root, workspace } = await workspaceLayout();
  t.after(() => rm(root, { recursive: true, force: true }));
  const policy = await WorkspaceAccessPolicy.create({ workspaceRoot: workspace, readOnlyRoots: [] });
  const log = join(policy.terminalTempRoot, "pi-bash-0123456789abcdef.log");
  await writeFile(log, "output");
  assert.equal(await policy.resolvePath(log, "read"), log);
  await assert.rejects(policy.resolvePath(log, "write"), /PATH_SCOPE_ERROR/);
  const foreign = join(root, "other", "pi", "terminal-output", "pi-bash-fedcba9876543210.log");
  await mkdir(join(foreign, ".."), { recursive: true });
  await writeFile(foreign, "other output");
  const link = join(policy.terminalTempRoot, "pi-bash-aaaaaaaaaaaaaaaa.log");
  await symlink(foreign, link);
  await assert.rejects(policy.resolvePath(link, "read"), /PATH_SCOPE_ERROR/);
  await assert.rejects(policy.resolvePath(foreign, "read"), /PATH_SCOPE_ERROR/);
});

test("safePath denies private, read-only, and out-of-scope paths", async () => {
  const { root, workspace, skill, knowledge } = await workspaceLayout();
  await assert.rejects(
    () => safePath("pi/session.jsonl", workspace, skill, knowledge, true),
    /PATH_SCOPE_ERROR/,
  );
  await assert.rejects(
    () => safePath("product/snapshot.json", workspace, skill, knowledge, true),
    /PATH_SCOPE_ERROR/,
  );
  await assert.rejects(
    () => safePath(join(skill, "SKILL.md"), workspace, skill, knowledge, false),
    /public_data/,
  );
  await assert.rejects(
    () => safePath("knowledge/nodes/InputNode/InputNode.md", workspace, skill, knowledge, false),
    /public_data/,
  );
  await assert.rejects(
    () => safePath(join(root, "unknown.md"), workspace, skill, knowledge, true),
    /PATH_SCOPE_ERROR/,
  );
  await assert.rejects(
    () => safePath("../escape", workspace, skill, knowledge, false),
    /PATH_SCOPE_ERROR/,
  );
  await assert.rejects(
    () => safePath("knowledge/file.md", workspace, skill, undefined, true),
    /knowledge\/ is not configured/,
  );
});

test("safePath permits contained symlinks and rejects canonical escapes", async () => {
  const { root, workspace, skill, knowledge } = await workspaceLayout();
  const contained = join(workspace, "public_data", "contained");
  const outside = join(root, "outside");
  await mkdir(contained);
  await mkdir(outside);
  await symlink(contained, join(workspace, "public_data", "inside-link"));
  await symlink(outside, join(workspace, "public_data", "escape-link"));

  assert.equal(
    await safePath(
      "public_data/inside-link/new.txt",
      workspace,
      skill,
      knowledge,
      false,
    ),
    join(contained, "new.txt"),
  );
  await assert.rejects(
    () => safePath(
      "public_data/escape-link/new.txt",
      workspace,
      skill,
      knowledge,
      false,
    ),
    /PATH_SCOPE_ERROR/,
  );
});

test("safePath accepts each named skill root but keeps them read-only", async () => {
  const { root, workspace } = await workspaceLayout("pi-tools-skills-");
  const cleaning = join(root, "data-cleaning");
  const preparation = join(root, "data-preparation");
  await mkdir(cleaning);
  await mkdir(preparation);
  await writeFile(join(cleaning, "SKILL.md"), "cleaning");
  await writeFile(join(preparation, "SKILL.md"), "preparation");
  const skills = [
    { name: "data-cleaning", path: cleaning },
    { name: "data-preparation", path: preparation },
  ];
  assert.equal(
    await safePath(join(preparation, "SKILL.md"), workspace, skills, undefined, true),
    join(preparation, "SKILL.md"),
  );
  await assert.rejects(
    () => safePath(join(cleaning, "SKILL.md"), workspace, skills, undefined, false),
    /public_data/,
  );
});

test("planning GPU snapshots preserve an explicit wait before submission", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const responses = [[], [], ["H20"]];
  const request = t.mock.fn(async () => ({
    content: [], details: { gpu: responses.shift() }, is_error: false,
  }));
  const tool = businessTool({ request } as unknown as JsonlRpcPeer, {
    name: "get_available_gpu", description: "",
    inputSchema: { properties: { wait_for_available: { default: false } } },
  });
  const snapshot = await tool.execute("plan", {});
  assert.deepEqual(snapshot.details.gpu, []);
  const run = tool.execute("submit", { wait_for_available: true });
  await new Promise(setImmediate);
  t.mock.timers.tick(5_000);
  assert.deepEqual((await run).details.gpu, ["H20"]);
  assert.equal(request.mock.callCount(), 3);
});

test("normalize an explicit nested training method without inferring routing or approvals", () => {
  for (const name of ["set_preparation_plan", "set_iteration_plan", "plan_validate"]) {
    const prepare = businessTool({} as JsonlRpcPeer,
      {name, description: "", inputSchema: {}}).prepareArguments!;
    const fields = {entry_task_id: "train_sft", route_evidence: "SFT after baseline"};
    const plan = {tasks: [{id: "train_sft"}]};
    const nested = {...plan, training_method: "sft"};
    const expected = {...fields, plan, training_method: "sft"};
    assert.deepEqual(prepare({...fields, plan: nested}), expected);
    assert.deepEqual(prepare({...fields, plan: JSON.stringify(nested)}), expected);
    assert.deepEqual(prepare({...fields, plan}), {...fields, plan});
    const conflict = {...fields, plan: nested, training_method: "rule_rl"};
    assert.deepEqual(prepare(conflict), conflict);
    const repair = {...fields, repair_id: "ref"};
    assert.deepEqual(prepare({...repair, plan: {training_method: "rule_rl"}}),
      {...repair, plan: {}, training_method: "rule_rl"});
    const invalid = {plan: {training_method: "grpo", start_execution: true}};
    assert.deepEqual(prepare(invalid), {training_method: "grpo", plan: {start_execution: true}});
    assert.equal(nested.training_method, "sft");
  }
});

test("normalize only empty stage link lists before plan schema validation", () => {
  for (const name of ["set_preparation_plan", "set_iteration_plan", "plan_validate"]) {
    const prepare = businessTool({} as JsonlRpcPeer,
      { name, description: "", inputSchema: {} }).prepareArguments!;
    const plan = {tasks: [{id: "train"}], stages: [{id: "rl"}], stage_executions: []};
    const expected = {plan: {...plan, stage_executions: {}}};
    assert.deepEqual(prepare({plan}), expected);
    assert.deepEqual(prepare({plan: JSON.stringify(plan)}), expected);
    assert.deepEqual(plan.stage_executions, []);
    for (const stage_executions of [null, ["train"], [{}], "rl"]) {
      const raw = {plan: {...plan, stage_executions}};
      assert.deepEqual(prepare(structuredClone(raw)), raw);
    }
  }
});

test("iteration drops stale display links without rewriting receipts or dependencies", () => {
  const prepare = (name: string) => businessTool({} as JsonlRpcPeer,
    { name, description: "", inputSchema: {} }).prepareArguments!;
  const plan = {stages: [{id: "rl"}], tasks: [{stage_id: "rl"}], edges: [{source: "eval", target: "rl"}],
    stage_executions: {eval: ["project:select_checkpoint:1"], rl: ["current"], invalid: [null]}};
  const before = structuredClone(plan);
  assert.deepEqual(prepare("set_iteration_plan")({plan}), {plan: {...plan,
    stage_executions: {rl: ["current"], invalid: [null]}}});
  assert.deepEqual(plan, before);
  for (const name of ["plan_validate", "set_preparation_plan"]) {
    assert.deepEqual(prepare(name)({plan}), {plan});
  }
});

test("workflow receipts and submissions wait for earlier canvas edits in the same Pi turn", () => {
  const mode = (name: string) => businessTool({} as JsonlRpcPeer,
    { name, description: "", inputSchema: {} }).executionMode;
  assert.equal(mode("validate_workflow_dsl"), "sequential");
  assert.equal(mode("submit_workflow"), "sequential");
  assert.equal(mode("sdk_query"), undefined);
});

test("recover a single missing completion array terminator before the next task", () => {
  const tool = businessTool({} as JsonlRpcPeer,
    { name: "set_preparation_plan", description: "", inputSchema: {} });
  const plan = {tasks:[{id:"train", completion_conditions:[{kind:"artifact",description:'验证 "ckpt" 路径'}]}, {id:"eval"}]};
  const malformed = JSON.stringify(plan).replace('}]}', '}}');
  assert.deepEqual(tool.prepareArguments!({plan:malformed}), {plan});
  for (const broken of [malformed.slice(0,-2), malformed.replace("completion_conditions","inputs")]) {
    assert.deepEqual(tool.prepareArguments!({plan:broken}), {plan:broken});
  }
});
