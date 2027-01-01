import assert from "node:assert/strict";
import test from "node:test";
import { mkdtemp, mkdir, writeFile, rm, realpath } from "node:fs/promises";
import { join } from "node:path";
import { Type } from "typebox";
import { createMainSessionParams, createPiSession, modelRetrySettings } from "../src/pi-session.js";
import { ToolSnapshots } from "../src/tool-output.js";
import { AgentSandbox } from "../src/sandbox-agent.js";
import type { JsonlRpcPeer } from "../src/rpc-peer.js";
import { fixture, frame, text } from "./fixtures/no-spin.js";

test("Main and Platform request titles for read and terminal without changing execution requirements", async t => {
  const { config, peer, requests, root } = await fixture(t, (_, response) => text(response, "Done."));
  t.after(() => rm(root, { recursive: true, force: true }));
  const tool_allowlist = ["read", "terminal"];
  const params = { ...config, preparation_dialogue: true, tool_allowlist,
    session_relay: { system_prompt: "Explore", tool_allowlist, skill_allowlist: [] } };
  for (const input of [params, createMainSessionParams(params)]) {
    const { session } = await createPiSession(input, peer);
    try {
      const start = requests.length;
      await session.prompt("Inspect the input.");
      const request = requests.slice(start).find(body => body.tools);
      assert.ok(request);
      for (const name of tool_allowlist) {
        const schema = request.tools.find((tool: {function: {name: string}}) => tool.function.name === name).function.parameters;
        assert.deepEqual(schema.required, [name === "read" ? "path" : "command", "activity_title"]);
        assert.equal(schema.properties.activity_title.type, "string");
      }
    } finally { session.dispose(); }
  }
});

test("native compaction uses the session's own retention instructions", async t => {
  const { config, peer, requests, root } = await fixture(t, (_, response) => text(response, "Summary."));
  t.after(() => rm(root, { recursive: true, force: true }));
  const params = {
    ...config, preparation_dialogue: true, tool_allowlist: ["read"],
    session_relay: { system_prompt: "Explore", tool_allowlist: ["read"], skill_allowlist: [],
      compaction_instructions: "Keep hypotheses", execution_compaction_instructions: "Keep receipts" },
  };
  for (const [input, hint] of [[params, "Keep receipts"], [createMainSessionParams(params), "Keep hypotheses"]] as const) {
    const { session } = await createPiSession(input, peer);
    try {
      for (const content of ["Early findings", "Latest evidence. ".repeat(8_000)]) {
        session.sessionManager.appendMessage({ role: "user", content, timestamp: Date.now() });
      }
      await session.compact();
      const guidance = requests.at(-1).messages[0].content;
      assert.equal(guidance.includes("Keep receipts"), hint === "Keep receipts");
      assert.equal(guidance.includes("Keep hypotheses"), hint === "Keep hypotheses");
    } finally { session.dispose(); }
  }
});

test("platform idle compaction honors its own instructions and retains a recent relay handoff", async t => {
  const { config, peer, requests, root } = await fixture(t, (_, response) => text(response, "Summary."));
  t.after(() => rm(root, { recursive: true, force: true }));
  const params = {
    ...config, project_dialogue: true, await_external_tasks: true, tool_allowlist: ["read"],
    session_relay: { system_prompt: "Explore", tool_allowlist: ["read"], skill_allowlist: [],
      compaction_instructions: "Keep hypotheses", execution_compaction_instructions: "Keep receipts" },
  };
  const { session, idleSummary } = await createPiSession(params, peer);
  t.after(() => session.dispose());
  assert.ok(idleSummary);
  const log = session.sessionManager;
  for (let i = 0; i < 4; i++) log.appendMessage({ role: "user", content: "Earlier input " + i, timestamp: i });
  const keep = session.settingsManager.getCompactionKeepRecentTokens(session.model);
  log.appendCustomMessageEntry("pyromind.handoff", "Recent delegation".padEnd(keep * 4), false);
  t.mock.method(session, "getContextUsage", () => ({ tokens: 85_000, contextWindow: 128_000, percent: 66 }));
  await idleSummary.prepare(session);
  assert.equal(requests.length, 1);
  const prompt = JSON.stringify(requests[0].messages);
  assert.match(prompt, /Keep receipts/);
  assert.match(prompt, /Earlier input 3/);
  assert.doesNotMatch(prompt, /Keep hypotheses|Recent delegation|EchoMind handoff/);
});

test("a split turn updates the previous summary without losing recent tool receipts", async t => {
  const stale = "Waiting for the draft to start.";
  const active = "Plan activated. Continue the approved work.";
  const { config, peer, requests, root } = await fixture(t, (_, response) => text(response, active));
  t.after(() => rm(root, { recursive: true, force: true }));
  const { session } = await createPiSession({
    ...config, tool_allowlist: ["evidence"], project_memory: true,
    session_relay: { execution_compaction_instructions: "Keep the current decision." },
  }, peer);
  t.mock.method(peer, "request", async (method: string) => {
    assert.equal(method, "project.memory");
    return "Active plan from current records";
  });
  try {
    const log = session.sessionManager;
    log.appendMessage({ role: "user", content: "Prepare a draft.", timestamp: 1 });
    const start = log.appendCustomMessageEntry("pyromind.external_task", active, false, { kind: "project_start" });
    log.appendCompaction(stale, start, 100000);
    const tail = log.appendMessage({
      role: "assistant", content: [
        { type: "text", text: "Recent work. ".repeat(8000) },
        { type: "toolCall", id: "recent", name: "evidence", arguments: {} },
      ], stopReason: "toolUse", timestamp: 2,
    } as import("@earendil-works/pi-ai").AssistantMessage);
    log.appendMessage({ role: "toolResult", toolCallId: "recent", toolName: "evidence",
      content: [{ type: "text", text: "VALIDATED_RECEIPT" }], isError: false, timestamp: 3 });
    const result = await session.compact();
    assert.equal(result.firstKeptEntryId, tail);
    assert.equal(requests.length, 1);
    const input = JSON.stringify(requests[0].messages);
    assert.ok(input.includes(stale) && input.includes(active));
    assert.ok(!input.includes("VALIDATED_RECEIPT"));
    assert.ok(!result.summary.includes(stale));
    await session.prompt("Continue.");
    const messages = JSON.stringify(requests.at(-1).messages);
    assert.ok(messages.includes(active) && !messages.includes(stale));
    assert.ok(messages.indexOf("Active plan from current records") > messages.indexOf(active));
    assert.ok(messages.includes("VALIDATED_RECEIPT"));
    assert.ok(!JSON.stringify(log.getEntries()).includes("Active plan from current records"));
  } finally { session.dispose(); }
});

test("relay sessions keep separate histories, callback permissions and terminal credentials", async t => {
  const { config, peer, requests, root } = await fixture(t, (_, response) => text(response, "Ready."));
  t.after(() => rm(root, { recursive: true, force: true }));
  const params = {
    ...config, preparation_dialogue: true, project_memory: true, platform_sdk_enabled: true, sdk_local: true,
    supervise_retries: true,
    terminal_environment: { PRIVATE_ENV: "executor-only" }, system_prompt: "EXECUTION_ONLY",
    tool_allowlist: ["read", "terminal", "evidence"],
    session_relay: { system_prompt: "ANALYSIS_ONLY", tool_allowlist: ["read", "terminal"], skill_allowlist: [] },
  };
  const calls: string[] = [];
  const views: string[] = [];
  t.mock.method(peer, "request", async (method: string, args: { view: string }) => {
    calls.push(method);
    if (method === "project.memory") {
      views.push(args.view);
      return "PRIVATE_MEMORY_" + args.view;
    }
    if (method === "permission.check") return { allow: true };
    if (method === "sandbox.ensure") return {
      sandbox_type: "agent", sandbox_id: "test", base_url: "https://example.invalid",
      workspace_path: "/workspace/test", storage_path: "/workspace",
    };
    throw new Error(method);
  });
  const agentSandbox = new AgentSandbox({
    async request(method, args) {
      assert.equal(method, "sandbox.exec");
      assert.doesNotMatch(JSON.stringify(args.env), /PRIVATE_ENV|PYROMIND_API_KEY/);
      return { exit_code: 0 };
    },
  });
  const options = (name: string) => ({
    agentSandbox, completionReviewAllowed: async () => false,
    relayTool: { name, label: name, description: name, parameters: Type.Object({}),
      execute: async () => ({ content: [], details: {} }) },
  });
  const main = createMainSessionParams(params);
  assert.equal(main.supervise_retries, true);
  const executor = await createPiSession(params, peer, options("handoff_to_main"));
  const analyst = await createPiSession(main, peer, options("handoff_to_platform"));
  const close = async ({ session }: typeof analyst) => {
    await session.extensionRunner.emit({ type: "session_shutdown", reason: "quit" });
    session.dispose();
  };
  try {
    assert.notEqual(analyst.session.sessionManager.getSessionFile(), executor.session.sessionManager.getSessionFile());
    await analyst.session.prompt("User data");
    assert.deepEqual(analyst.session.getActiveToolNames().sort(), ["handoff_to_platform", "read", "terminal"]);
    assert.doesNotMatch(JSON.stringify(requests.at(-1)), /EXECUTION_ONLY|sdk_local|platform submissions|prepare-init/);
    const terminal = analyst.session.getToolDefinition("terminal")!;
    const result = await terminal.execute("check", { command: "python3 analysis.py" }, undefined, undefined,
      analyst.session.extensionRunner.createContext());
    assert.equal(result.details.resultCategory, "success");
    assert.deepEqual(calls, ["permission.check", "sandbox.ensure"]);
    assert.match(executor.session.getToolDefinition("terminal")!.description, /prepare-init/);
    assert.match(executor.session.getToolDefinition("terminal")!.description,
      /uniform nonempty training system_prompt.+absent validation system_prompt.+--select-images 2 --copy-train-system/);
    assert.doesNotMatch(terminal.description, /--copy-train-system/);
    const snapshot = await new ToolSnapshots(root).save("Private platform output");
    const read = (side: typeof analyst) => side.session.getToolDefinition("read")!.execute(
      "lookup", { path: snapshot }, undefined, undefined, side.session.extensionRunner.createContext());
    assert.match(JSON.stringify(await read(executor)), /Private platform output/);
    await assert.rejects(read(analyst), /Cannot read tool output/);
    for (const [customType, details, expected] of [
      ["pyromind.handoff", {}, "execution"],
      ["pyromind.handoff", { plan_preflight: true }, "decision"],
      ["pyromind.context_delta", {}, "execution"],
      ["pyromind.recovery", { plan_preflight: true }, "decision"],
    ] as const) {
      const current = "DELEGATION_" + views.length;
      await executor.session.sendCustomMessage({ customType, display: false, content: current, details }, { triggerTurn: true });
      const input = JSON.stringify(requests.at(-1).messages);
      assert.equal(views.at(-1), expected);
      assert(input.includes("PRIVATE_MEMORY_" + expected));
      assert(input.indexOf("PRIVATE_MEMORY_") < input.indexOf(current));
    }
    assert.deepEqual(views, ["execution", "decision", "execution", "decision"]);
    for (const details of [{ kind: "preparation_evidence" }, { kind: "workflow_run", stage_kind: "train" },
      { kind: "evaluation", stage_kind: "eval" }]) {
      await executor.session.sendCustomMessage({
        customType: "pyromind.external_task", display: false, content: "Private callback", details,
      }, { triggerTurn: true });
      assert.deepEqual(executor.session.getActiveToolNames().sort(), ["handoff_to_main", "read", "terminal"]);
      assert.doesNotMatch(JSON.stringify(requests.at(-1)), /ANALYSIS_ONLY|User data/);
    }
    assert.equal(views.length, 7);
    assert.doesNotMatch(JSON.stringify(executor.session.sessionManager.getEntries()), /PRIVATE_MEMORY_/);
  } finally { await close(executor); await close(analyst); }
  calls.length = 0;
  const restored = await createPiSession(main, peer, options("handoff_to_platform"));
  try {
    await restored.session.prompt("Continue");
    const resumed = JSON.stringify(requests.at(-1).messages);
    assert.match(resumed, /User data/);
    assert.doesNotMatch(resumed, /Private callback|PRIVATE_MEMORY_|DELEGATION_/);
    assert.ok(!calls.includes("project.memory"));
  } finally { await close(restored); }
});

for (const [window, configured, threshold] of [
  [1_000_000, undefined, 100_000],
  [1_000_000, "32000", 32_000],
  [64_000, "100000", 47_616],
] as const) {
  test(`native compaction continues tool execution at ${threshold} tokens within a ${window} window`, async (t) => {
    const previous = process.env.PYROMIND_PI_COMPACTION_THRESHOLD_TOKENS;
    if (configured === undefined) delete process.env.PYROMIND_PI_COMPACTION_THRESHOLD_TOKENS;
    else process.env.PYROMIND_PI_COMPACTION_THRESHOLD_TOKENS = configured;
    t.after(() => {
      if (previous === undefined) delete process.env.PYROMIND_PI_COMPACTION_THRESHOLD_TOKENS;
      else process.env.PYROMIND_PI_COMPACTION_THRESHOLD_TOKENS = previous;
    });
    let responses = 0;
    let summaries = 0;
    const summary = "Goal: inspect both inputs. Constraint: CPU only. Task: task-42.";
    const isReview = (body: { messages: unknown }) =>
      JSON.stringify(body.messages).includes("Review whether the assistant can end");
    const { config, peer, requests, root } = await fixture(t, (body, response) => {
      const budget = body.max_tokens ?? body.max_completion_tokens;
      if (isReview(body)) return text(response, '{"continue":false,"next_action":""}');
      if (budget <= 16_384) {
        assert.ok(budget > 0);
        summaries++;
        return text(response, summary);
      }
      if (++responses > 2) return text(response, "Completed.");
      response.writeHead(200, { "content-type": "text/event-stream" });
      // Build context pressure in conversation text. Tool transcripts now
      // contain bounded previews, even for very large evidence files.
      const content = Array.from({ length: Math.ceil(threshold * (responses === 1 ? 2 : 2.6) / 8) },
        (_, index) => String(index).padStart(7, "0")).join(" ");
      frame(response, { role: "assistant", content, tool_calls: [{ index: 0,
        id: `call-${responses}`, type: "function",
        function: { name: "evidence", arguments: "{}" },
      }] });
      frame(response, {}, "tool_calls");
      response.end("data: [DONE]\n\n");
    });
    t.after(() => rm(root, { recursive: true, force: true }));
    let executions = 0;
    let memoryReads = 0;
    const withMemory = configured === "32000";
    t.mock.method(peer, "request", async (method: string) => {
      if (method === "project.memory" && withMemory) {
        memoryReads++;
        return memoryReads === 1 ? "PROJECT: evaluate task-42 only" : "PROJECT: report task-42, no inference";
      }
      assert.equal(method, "tool.execute");
      const evidence = ++executions === 1 ? "EARLY_EVIDENCE\n" : "RECENT_EVIDENCE\n";
      return { is_error: false, content: [{ type: "text",
        text: evidence.repeat(Math.ceil(threshold * (executions === 1 ? 2 : 2.6) / evidence.length)),
      }] };
    });
    const params = { ...config, project_dialogue: withMemory, project_memory: withMemory, tool_allowlist: ["evidence"],
      model: { ...(config.model as object), context_window: window },
    };
    const mainRequests = () => requests.filter(body => !isReview(body));
    const { session } = await createPiSession(params, peer);
    try {
      assert.equal(session.model?.contextWindow, window);
      await session.prompt("Inspect both inputs. CPU only. Task: task-42.");
      assert.equal(executions, 2);
      assert.equal(summaries, 1, JSON.stringify({ usage: session.getContextUsage(),
        requests: requests.map(body => [body.max_tokens ?? body.max_completion_tokens, JSON.stringify(body.messages).length]),
      }));
      assert.equal(responses, 3);
      for (const body of requests) {
        const budget = body.max_tokens ?? body.max_completion_tokens;
        const compact = !isReview(body) && budget <= 16_384;
        assert.equal(JSON.stringify(body.messages).includes("Keep the EchoMind handoff compact"), withMemory && compact);
      }
      assert.ok(session.sessionManager.getEntries().some(entry => entry.type === "compaction"));
      const messages = mainRequests().at(-1).messages;
      assert.ok(JSON.stringify(messages).includes(summary));
      const call = messages.find((message: { tool_calls?: unknown[] }) => message.tool_calls?.length);
      assert.equal(call.tool_calls[0].id, "call-2");
      assert.equal(messages.find((message: { role: string }) => message.role === "tool").tool_call_id, "call-2");
      assert.ok(JSON.stringify(messages).includes("RECENT_EVIDENCE"));
      assert.ok(JSON.stringify(messages).includes("Full output: pi/terminal-output/"));
      assert.ok(!JSON.stringify(messages).includes("EARLY_EVIDENCE"));
      assert.equal(memoryReads, withMemory ? 1 : 0);
      assert.ok(mainRequests().slice(0, -1).every(request => !JSON.stringify(request.messages).includes("PROJECT:")));
      if (withMemory) {
        assert.equal(JSON.stringify(messages).split("PROJECT: evaluate task-42 only").length, 2);
        assert.ok(!JSON.stringify(session.sessionManager.getEntries()).includes("PROJECT:"));
      }
    } finally { session.dispose(); }
    const restored = await createPiSession(params, peer);
    try {
      await restored.session.prompt("Continue using the same task.");
      assert.ok(JSON.stringify(mainRequests().at(-1).messages).includes(summary));
      if (withMemory) {
        const sent = JSON.stringify(mainRequests().at(-1).messages);
        assert.ok(sent.includes("PROJECT: report task-42, no inference"));
        assert.ok(!sent.includes("PROJECT: evaluate"));
      }
      assert.equal(executions, 2);
    } finally { restored.session.dispose(); }
  });
}

test("invalid compaction thresholds fail before any model request", async (t) => {
  const previous = process.env.PYROMIND_PI_COMPACTION_THRESHOLD_TOKENS;
  t.after(() => {
    if (previous === undefined) delete process.env.PYROMIND_PI_COMPACTION_THRESHOLD_TOKENS;
    else process.env.PYROMIND_PI_COMPACTION_THRESHOLD_TOKENS = previous;
  });
  const { config, peer, requests, root } = await fixture(t, (_, response) => text(response, "Ready."));
  t.after(() => rm(root, { recursive: true, force: true }));
  for (const value of ["0", "-1", "1.5", "NaN", "Infinity", "9007199254740992"]) {
    process.env.PYROMIND_PI_COMPACTION_THRESHOLD_TOKENS = value;
    await assert.rejects(createPiSession(config, peer), /must be a positive safe integer/);
  }
  assert.equal(requests.length, 0);
});

test("the first notification of each phase uses its prompt and skills without touching the sandbox", async (t) => {
  const { config, peer, requests, root } = await fixture(t, (_, response) => text(response, "Ready."));
  t.after(() => rm(root, { recursive: true, force: true }));
  for (const name of ["planning", "execution"]) {
    await mkdir(join(root, "skills", name));
    await writeFile(join(root, "skills", name, "SKILL.md"), `---\nname: ${name}\ndescription: A test skill.\n---\n`);
  }
  const rpc = t.mock.method(peer, "request");
  for (const [enabled, disabled] of [["planning", "execution"], ["execution", "planning"]]) {
    const prompt = `Use the ${enabled} contract. Storage is mounted at /workspace.`;
    const { session } = await createPiSession({
      ...config, tool_allowlist: ["read", "terminal", "evidence"],
      skill_allowlist: [enabled], system_prompt: prompt,
    }, peer);
    try {
      await session.sendCustomMessage({
        customType: "pyromind.external_task", content: "Requirement queued.", display: false,
      }, { triggerTurn: true });
      const request = requests.at(-1);
      assert.deepEqual(request.tools.map((tool: { function: { name: string } }) => tool.function.name).sort(),
        ["evidence", "read", "terminal"]);
      const system = request.messages[0].content;
      assert.ok(system.includes(prompt));
      assert.ok(system.includes(`<location>.agents/skills/${enabled}/SKILL.md</location>`));
      assert.ok(!system.includes(disabled));
      assert.doesNotMatch(system, /\/tmp\/pi-no-spin-/);
    } finally {
      session.dispose();
    }
  }
  assert.equal(requests.length, 2);
  assert.ok(!rpc.mock.calls.some(call => call.arguments[0].startsWith("sandbox.")));
});

test("model retries default to a small budget on both layers", () => {
  assert.deepEqual(modelRetrySettings({}), {
    enabled: true,
    maxRetries: 2,
    baseDelayMs: 2_000,
    provider: { maxRetries: 2 },
  });
});

test("model retries come from the environment when configured", () => {
  assert.deepEqual(modelRetrySettings({
    PYROMIND_PI_MODEL_MAX_RETRIES: " 4 ",
    PYROMIND_PI_MODEL_RETRY_BASE_DELAY_MS: "500",
  }), {
    enabled: true,
    maxRetries: 4,
    baseDelayMs: 500,
    provider: { maxRetries: 4 },
  });
  assert.equal(modelRetrySettings({ PYROMIND_PI_MODEL_MAX_RETRIES: "0" }).enabled, false);
  assert.throws(() => modelRetrySettings({ PYROMIND_PI_MODEL_MAX_RETRIES: "many" }),
    /must be a non-negative integer/);
  assert.throws(() => modelRetrySettings({ PYROMIND_PI_MODEL_RETRY_BASE_DELAY_MS: "-1" }),
    /must be a non-negative integer/);
});

test("manager retrieval uses resource mirrors and the sandbox, never the host workspace", async (t) => {
  const root = await realpath(await mkdtemp("/tmp/pi-manager-retrieval-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  await mkdir(join(root, "pi", "terminal-output"), { recursive: true });
  const skills = join(root, "skills");
  for (const name of ["allowed", "denied"]) {
    await mkdir(join(skills, name), { recursive: true });
    await writeFile(join(skills, name, "SKILL.md"),
      `---\nname: ${name}\ndescription: Test resource\n---\nRESOURCE_EVIDENCE\n`);
  }
  let ensures = 0;
  const peer = {
    emit: () => {},
    request: async (method: string) => {
      assert.equal(method, "sandbox.ensure");
      ensures++;
      throw new Error("REMOTE_STORAGE_REACHED");
    },
  } as unknown as JsonlRpcPeer;
  const { session, subagents } = await createPiSession({
    session_id: "manager-retrieval", workspace_root: root, terminal_backend: "sandbox",
    session_path: join(root, "pi", "session.jsonl"), system_prompt: "Inspect resources",
    skills_directory: skills, skill_roots: [], skill_allowlist: ["allowed"], tools: [],
    tool_allowlist: ["read", "write", "edit", "terminal", "grep", "find", "ls"],
    model: { provider: "openai", id: "custom-chat-model", api_key: "test",
      base_url: "http://127.0.0.1:1/v1" },
  }, peer);
  t.after(async () => {
    await session.extensionRunner.emit({ type: "session_shutdown", reason: "quit" });
    session.dispose();
  });
  assert.equal(subagents, undefined);
  assert.equal(session.getToolDefinition("subagent"), undefined);
  const context = session.extensionRunner.createContext();
  for (const name of ["grep", "find", "ls"]) {
    const tool = session.getToolDefinition(name)!;
    assert.match(tool.description, /authorized Storage/);
    const result = await tool.execute(name, {
      path: ".agents/skills/allowed", ...(name === "grep" ? { pattern: "RESOURCE_EVIDENCE" } : {}),
    }, undefined, undefined, context);
    assert.match(JSON.stringify(result.content), name === "grep" ? /RESOURCE_EVIDENCE/ : /SKILL.md/);
    await assert.rejects(() => tool.execute("denied", {
      path: ".agents/skills/denied", ...(name === "grep" ? { pattern: "RESOURCE_EVIDENCE" } : {}),
    }, undefined, undefined, context), /not enabled/);
  }
  assert.ok(session.getToolDefinition("terminal"));
  assert.equal(ensures, 0);
  await assert.rejects(() => session.getToolDefinition("ls")!.execute("storage", {
    path: "/target-workspace/datasets",
  }, undefined, undefined, context), /REMOTE_STORAGE_REACHED/);
  assert.equal(ensures, 1);
});

test("Main receives no Platform schemas even with focused reads enabled", () => {
  const names = ["sdk_query", "studio_task_status", "eval_inspect", "artifact_read", "plan_validate"];
  for (const tool_catalog of ["shadow", "legacy", "focused"]) {
    const main = createMainSessionParams({
      workspace_root: "/workspace", session_relay: { system_prompt: "Review", tool_allowlist: ["read"] },
      tools: names.map(name => ({ name })), tool_allowlist: names, tool_catalog,
    });
    assert.deepEqual(main.tool_allowlist, ["read"]);
    assert.deepEqual(main.tools, []);
    assert.equal(main.relay_preflight, tool_catalog === "focused");
  }
});
