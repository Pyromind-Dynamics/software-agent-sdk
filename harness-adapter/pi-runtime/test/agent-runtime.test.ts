import assert from "node:assert/strict";
import test from "node:test";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import type { Api, AssistantMessage, Model, Models } from "@earendil-works/pi-ai";
import { SessionManager, type AgentSession } from "@earendil-works/pi-coding-agent";
import { PiAgentRuntime, notificationWasDelivered } from "../src/agent-runtime.js";
import { resolveModel } from "../src/pi-model.js";
import { normalizePiOutcome } from "../src/pi-outcome.js";
import type { JsonObject, JsonValue, RunnerEvent } from "../src/protocol.js";
import type { JsonlRpcPeer } from "../src/rpc-peer.js";

function model(id: string, api: Api = "openai-responses"): Model<Api> {
  return {
    id,
    name: id,
    api,
    provider: "openai",
    baseUrl: "https://api.openai.com/v1",
    reasoning: false,
    input: ["text"],
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    contextWindow: 128_000,
    maxTokens: 16_384,
  };
}

function models(catalog: Model<Api> | undefined, templates: Model<Api>[]): Models {
  return {
    getModel: () => catalog,
    getModels: () => templates,
  } as unknown as Models;
}

test("unknown model on a custom OpenAI-compatible URL defaults to chat completions", () => {
  const resolved = resolveModel(models(undefined, [model("gpt-5")]), {
    provider: "openai",
    modelId: "custom-deepseek-v4-flash",
    baseUrl: "http://localhost:8000/v1",
    contextWindow: 200_000,
  });

  assert.equal(resolved.api, "openai-completions");
  assert.equal(resolved.provider, "openai");
  assert.equal(resolved.id, "custom-deepseek-v4-flash");
  assert.equal(resolved.baseUrl, "http://localhost:8000/v1");
  assert.equal(resolved.contextWindow, 200_000);
  assert.equal(resolved.maxTokens, 200_000);
  assert.deepEqual(resolved.cost, { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 });
});

test("explicit API overrides catalog and fallback protocols", () => {
  const catalog = model("gpt-5", "openai-responses");
  assert.equal(resolveModel(models(catalog, [catalog]), {
    provider: "openai",
    modelId: "gpt-5",
    api: "openai-completions",
  }).api, "openai-completions");

  assert.equal(resolveModel(models(undefined, [catalog]), {
    provider: "openai",
    modelId: "custom-responses-model",
    baseUrl: "http://localhost:8000/v1",
    api: "openai-responses",
  }).api, "openai-responses");
});

test("legacy catalog sessions on custom URLs also default to chat completions", () => {
  const catalog = model("custom-model", "openai-responses");
  const resolved = resolveModel(models(catalog, [catalog]), {
    provider: "openai",
    modelId: "custom-model",
    baseUrl: "http://localhost:8000/v1",
  });

  assert.equal(resolved.api, "openai-completions");
});

test("official OpenAI URL preserves the catalog template protocol", () => {
  const resolved = resolveModel(models(undefined, [model("gpt-5")]), {
    provider: "openai",
    modelId: "future-openai-model",
    baseUrl: "https://api.openai.com/v1",
  });

  assert.equal(resolved.api, "openai-responses");
});

test("unknown model without a base URL remains an error", () => {
  assert.throws(
    () => resolveModel(models(undefined, [model("gpt-5")]), {
      provider: "openai",
      modelId: "unknown-model",
    }),
    /unknown Pi model: openai\/unknown-model/,
  );
});

test("known models retain catalog metadata while accepting an explicit context window", () => {
  const catalog = model("known-model");
  const resolved = resolveModel(models(catalog, [catalog]), {
    provider: "openai",
    modelId: "known-model",
    contextWindow: 200_000,
  });

  assert.equal(resolved.contextWindow, 200_000);
  assert.equal(resolved.maxTokens, 16_384);
});

test("final Pi stop reasons normalize without treating length as success", () => {
  assert.deepEqual(normalizePiOutcome([assistant("stop")]), {
    status: "completed", stop_reason: "stop",
  });
  assert.deepEqual(normalizePiOutcome([assistant("toolUse")]), {
    status: "completed", stop_reason: "toolUse",
  });
  assert.deepEqual(normalizePiOutcome([assistant("length")]), {
    status: "failed",
    stop_reason: "length",
    error_code: "output_truncated",
    message: "Model output was truncated",
  });
  assert.equal(normalizePiOutcome([assistant("aborted")]).status, "cancelled");
  assert.equal(normalizePiOutcome([assistant("deferred")]).status, "suspended");
  assert.equal(normalizePiOutcome([assistant("error")]).status, "failed");
  assert.equal(
    normalizePiOutcome(
      [assistant("stop")],
      assistant("length") as AssistantMessage,
    ).error_code,
    "output_truncated",
  );
});

test("thinking-only and blank final responses fail without hiding genuine cancellations", () => {
  for (const content of [[], [{ type: "thinking", thinking: "Internal analysis only." }], [{ type: "text", text: "  " }]]) {
    const message = { ...assistant("stop"), content } as AssistantMessage;
    assert.equal(normalizePiOutcome([message]).error_code, "model_empty_response");
    assert.equal(normalizePiOutcome([{ ...message, stopReason: "aborted" }]).status, "cancelled");
  }
});

test("idle external notification triggers an independent hidden Pi turn", async () => {
  const events: RunnerEvent[] = [];
  const peer = {
    emit: (event: RunnerEvent) => events.push(event),
    request: async (): Promise<JsonValue> => ({}),
  } as unknown as JsonlRpcPeer;
  const runtime = new PiAgentRuntime(peer);
  const calls: Array<{ message: unknown; options: unknown }> = [];
  const session = {
    sessionManager: SessionManager.inMemory(),
    isStreaming: false,
    messages: [assistant("stop")],
    sendCustomMessage: async (message: unknown, options: unknown) => {
      calls.push({ message, options });
    },
  } as unknown as AgentSession;
  const state = runtime as unknown as {
    session: AgentSession;
    sessionId: string;
  };
  state.session = session;
  state.sessionId = "session-1";

  const result = await runtime.handle("notify", {
    run_id: "callback:task-1:succeeded",
    content: "<system_reminder>done</system_reminder>",
    details: { task_id: "task-1" } as JsonObject,
  });
  await new Promise((resolve) => setImmediate(resolve));

  assert.deepEqual(result, { accepted: true, queued: false });
  assert.equal(calls.length, 1);
  assert.deepEqual(await runtime.handle("notify", {
    run_id: "callback:task-1:succeeded", content: "done", details: {},
  }), { accepted: true, duplicate: true });
  assert.equal(session.sessionManager.getBranch().filter((entry) => entry.type === "custom" && entry.customType === "pyromind.notification").length, 1);
  assert.deepEqual(calls[0]!.options, { triggerTurn: true });
  assert.equal(events.at(-1)?.kind, "run.finished");
});

function assistant(stopReason: AssistantMessage["stopReason"]): AgentMessage {
  return {
    role: "assistant",
    content: [{ type: "text", text: "A completed response." }],
    api: "openai-completions",
    provider: "openai",
    model: "test-model",
    stopReason,
    usage: {
      input: 0, output: 0, cacheRead: 0, cacheWrite: 0,
      totalTokens: 0,
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
    },
    timestamp: Date.now(),
  } as AssistantMessage;
}

test("notifications arriving during a reply are durable, deduplicated and drained later", async () => {
  const manager = SessionManager.inMemory();
  let calls = 0;
  const session = {
    sessionManager: manager, isStreaming: true, messages: [assistant("stop")],
    sendCustomMessage: async () => { calls++; },
  };
  const runtime = new PiAgentRuntime({ emit: () => {} } as unknown as JsonlRpcPeer);
  const state = runtime as unknown as { session: AgentSession; sessionId: string; drainNotifications(): void };
  state.session = session as unknown as AgentSession;
  state.sessionId = "s";
  const params = { run_id: "callback:graph-1:succeeded", content: "result", details: {} };
  assert.deepEqual(await runtime.handle("notify", params), { accepted: true, queued: true });
  assert.deepEqual(await runtime.handle("notify", params), { accepted: true, duplicate: true });
  assert.equal(calls, 0);
  assert.equal(manager.getBranch().filter((entry) => entry.type === "custom" && entry.customType === "pyromind.notification").length, 1);
  session.isStreaming = false;
  state.drainNotifications();
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(calls, 1);
});


test("recovery identifies callback delivery by its notification run ID", () => {
  const runId = "callback:graph-1:succeeded";
  const manager = SessionManager.inMemory();
  manager.appendCustomEntry("pyromind.notification", { runId, message: { content: "result" } });
  assert.equal(notificationWasDelivered(manager.getBranch(), runId), false);
  manager.appendCustomMessageEntry("pyromind.external_task", "result", false, { notification_run_id: runId });
  assert.equal(notificationWasDelivered(manager.getBranch(), runId), true);
  assert.equal(notificationWasDelivered(manager.getBranch(), "callback:other:succeeded"), false);
  const completed = SessionManager.inMemory();
  completed.appendCustomEntry("pyromind.notification.finished", { runId, status: "completed" });
  assert.equal(notificationWasDelivered(completed.getBranch(), runId), true);
});

test("cancel publishes a terminal outcome before an interrupted prompt finishes unwinding", async () => {
  const events: RunnerEvent[] = [];
  const pending: Array<() => void> = [];
  const session = {
    sessionManager: SessionManager.inMemory(), isStreaming: false, messages: [assistant("stop")],
    prompt: async () => { await new Promise<void>(resolve => pending.push(resolve)); },
    abort: async () => {},
  };
  const runtime = new PiAgentRuntime({ emit: (event: RunnerEvent) => events.push(event) } as unknown as JsonlRpcPeer);
  const state = runtime as unknown as { session: AgentSession; sessionId: string; terminalBackend: string };
  state.session = session as unknown as AgentSession;
  state.sessionId = "s";
  state.terminalBackend = "sandbox";
  const prompt = (id: string) => runtime.handle("prompt", { run_id: id, content: [{ type: "text", text: id }] });
  const tick = () => new Promise<void>(resolve => setImmediate(resolve));
  await prompt("interrupted");
  await tick();
  assert.equal(pending.length, 1);
  assert.deepEqual(await runtime.handle("cancel", {}), { cancelled: true });
  assert.equal(events.length, 1);
  assert.equal(events[0].kind, "run.finished");
  assert.equal(events[0].runId, "interrupted");
  assert.deepEqual(events[0].payload.outcome, { status: "cancelled", stop_reason: "aborted" });
  assert.equal(await runtime.handle("session.has_pending_work", {}), false);

  await prompt("next");
  await tick();
  pending[0]();
  await tick();
  assert.equal(events.length, 1);
  assert.equal(await runtime.handle("session.has_pending_work", {}), true);
  pending[1]();
  await tick();
  assert.deepEqual(events.map(event => event.runId), ["interrupted", "next"]);
});

test("cancel drains queued notifications when automatic work stays enabled", async () => {
  let finishPrompt!: () => void;
  let delivered = 0;
  const session = {
    sessionManager: SessionManager.inMemory(), isStreaming: false, messages: [assistant("stop")],
    prompt: async () => { await new Promise<void>(resolve => { finishPrompt = resolve; }); },
    abort: async () => {},
    sendCustomMessage: async () => { delivered++; },
  };
  const runtime = new PiAgentRuntime({ emit: () => {} } as unknown as JsonlRpcPeer);
  const state = runtime as unknown as { session: AgentSession; sessionId: string; terminalBackend: string };
  state.session = session as unknown as AgentSession;
  state.sessionId = "s";
  state.terminalBackend = "sandbox";
  const tick = () => new Promise<void>(resolve => setImmediate(resolve));

  await runtime.handle("prompt", { run_id: "interrupted", content: [{ type: "text", text: "work" }] });
  await tick();
  assert.deepEqual(await runtime.handle("notify", { run_id: "callback:result", content: "ready" }),
    { accepted: true, queued: true });
  assert.deepEqual(await runtime.handle("cancel", {}), { cancelled: true });
  await tick();
  finishPrompt();
  await tick();
  assert.equal(delivered, 1);

  assert.deepEqual(await runtime.handle("notify", { run_id: "callback:next", content: "ready" }),
    { accepted: true, queued: false });
  await runtime.handle("cancel", {});
  await tick();
  await tick();
  assert.equal(delivered, 2);
});

test("stage tasks queue behind replies, wait for their exact round, and cancel only their own work", async () => {
  let calls = 0, aborts = 0;
  let finish!: () => void;
  const events: RunnerEvent[] = [];
  const session = {
    sessionManager: SessionManager.inMemory(), isStreaming: true, messages: [assistant("stop")],
    sendCustomMessage: async () => { calls++; await new Promise<void>((resolve) => { finish = resolve; }); },
    abort: async () => { aborts++; finish?.(); },
  };
  const runtime = new PiAgentRuntime({ emit: (event: RunnerEvent) => events.push(event) } as unknown as JsonlRpcPeer);
  const state = runtime as unknown as { session: AgentSession; sessionId: string; drainNotifications(): void };
  state.session = session as unknown as AgentSession;
  state.sessionId = "s";
  const queued = runtime.handle("stage.execute", { request_id: "cancel-before-start", prompt: "write report" });
  await runtime.handle("stage.cancel", { request_id: "cancel-before-start" });
  assert.equal((await queued as JsonObject).status, "cancelled");
  assert.equal(aborts, 0);
  const request = { request_id: "report", prompt: "write report" };
  const running = runtime.handle("stage.execute", request);
  let settled = false;
  void running.then(() => { settled = true; });
  session.isStreaming = false;
  state.drainNotifications();
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(calls, 1);
  assert.equal(settled, false);
  finish();
  const result = await running as JsonObject;
  assert.equal(result.status, "completed");
  assert.equal(result.execution_id, events.at(-1)?.runId);
  assert.deepEqual(await runtime.handle("stage.execute", request), result);
  assert.equal(calls, 1);
  await runtime.handle("stage.cancel", { request_id: "report" });
  assert.equal(aborts, 0);
});

function interruptedTurn(prompt = "once", notification?: string) {
  const events: RunnerEvent[] = [];
  const runtime = new PiAgentRuntime({
    emit: (event: RunnerEvent) => events.push(event),
  } as unknown as JsonlRpcPeer);
  const manager = SessionManager.inMemory();
  if (notification) manager.appendCustomEntry("pyromind.notification", {
    runId: notification, message: { details: { kind: "report_handoff" } },
  });
  manager.appendCustomEntry("pyromind.turn", { runId: "original", ...(notification && { notification }) });
  manager.appendMessage({role: "user", content: prompt, timestamp: 1});
  const sent: unknown[] = [];
  Object.assign(runtime, {
    sessionId: "session",
    session: {
      sessionManager: manager, messages: [assistant("stop")], isStreaming: false,
      agent: { state: {} },
      sendCustomMessage: async (message: unknown) => sent.push(message),
    },
  });
  const request = {
    run_id: "recovery:1", root_run_id: "original", recovery_id: "repair",
    commands: [{command_id: "original", content: [{type:"text", text:prompt}]}],
    user_recorded: true,
  };
  return { runtime, manager, events, sent, request };
}

test("missing write receipts prevent dispatch even with the original prompt available", async () => {
  const {runtime, manager, request, events, sent} = interruptedTurn();
  Object.assign(runtime, {localToolSearch: true});
  manager.appendMessage({...assistant("toolUse") as AssistantMessage,
    content: [{type:"toolCall", id:"call-1", name:"write", arguments:{path:"output"}}]});
  assert.equal(await runtime.handle("turn.recover", {...request,open_operations:["call-1"]}), "submission_unknown");
  assert.equal(sent.length, 0);
  assert.equal(events.length, 0);
});

test("recovery ignores an aborted generation's unissued write without replaying it", async () => {
  const { runtime, manager, request, sent } = interruptedTurn("continue", "deferred");
  manager.appendMessage({ ...assistant("toolUse") as AssistantMessage,
    content: [{ type: "toolCall", id: "saved", name: "write", arguments: {path: "ready"} }] });
  manager.appendMessage({ role: "toolResult", toolCallId: "saved", toolName: "write",
    content: [{ type: "text", text: "ok" }], isError: false, timestamp: 2 });
  manager.appendMessage({ ...assistant("aborted") as AssistantMessage,
    content: [{ type: "toolCall", id: "draft", name: "write", arguments: {path: "partial"} }] });
  assert.equal(await runtime.handle("turn.recover", {
    ...request, commands: [], completed_operations: ["saved"],
  }), "accepted");
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(sent.length, 1);
  assert.equal((sent[0] as JsonObject).customType, "pyromind.recovery");
  assert.equal(manager.getBranch().filter(e => e.type === "message" && e.message.role === "toolResult").length, 1);
});

test("aborted drafts cannot hide an unacknowledged write or contradictory execution evidence", async () => {
  for (const evidence of ["open", "completed", "other", "duplicate", "receipt"]) {
    const {runtime, manager, request, sent} = interruptedTurn();
    if (evidence === "other" || evidence === "duplicate") {
      manager.appendMessage({ ...assistant("toolUse") as AssistantMessage,
        content: [{ type: "toolCall", id: evidence === "other" ? "other" : "draft", name: "write", arguments: {} }] });
    }
    manager.appendMessage({ ...assistant("aborted") as AssistantMessage,
      content: [{ type: "toolCall", id: "draft", name: "write", arguments: {} }] });
    if (evidence === "receipt") manager.appendMessage({
      role: "toolResult", toolCallId: "draft", toolName: "write",
      content: [{ type: "text", text: "ok" }], isError: false, timestamp: 3,
    });
    assert.equal(await runtime.handle("turn.recover", {
      ...request,
      open_operations: evidence === "open" ? ["draft"] : [],
      completed_operations: evidence === "completed" ? ['turn:["original","draft"]'] : [],
    }), "submission_unknown", evidence);
    assert.equal(sent.length, 0);
  }
});

test("only a session-local tool_search can recover without a receipt", async () => {
  for (const localToolSearch of [false, true]) {
    const { runtime, manager, request, sent } = interruptedTurn();
    Object.assign(runtime, { localToolSearch });
    manager.appendMessage({ ...assistant("toolUse") as AssistantMessage,
      content: [{ type: "toolCall", id: "lookup", name: "tool_search", arguments: { query: "get_available_gpu" } }] });
    const outcome = await runtime.handle("turn.recover", { ...request, open_operations: ["lookup"] });
    assert.equal(outcome, localToolSearch ? "accepted" : "submission_unknown");
    await new Promise(resolve => setImmediate(resolve));
    assert.equal(sent.length, localToolSearch ? 1 : 0);
    const interrupted = manager.getBranch().filter(e => e.type === "message" && e.message.role === "toolResult" &&
      e.message.toolCallId === "lookup" && e.message.toolName === "tool_search" && e.message.isError);
    assert.equal(interrupted.length, localToolSearch ? 1 : 0);
  }
});

test("recovery preserves user preflight scope without copying prompts or replacing notification scope", async () => {
  for (const [prompt, notification, expected] of [
    ["只预检当前计划，不要保存", undefined, { plan_preflight: true }],
    ["校验计划并保存", undefined, {}],
    ["只预检当前计划，不要保存", "report", { kind: "report_handoff" }],
  ] as const) {
    const { runtime, manager, request, sent } = interruptedTurn(prompt, notification);
    manager.appendMessage({ ...assistant("toolUse") as AssistantMessage,
      content: [{ type: "toolCall", id: "read-1", name: "read", arguments: { path: "input" } }] });
    assert.equal(await runtime.handle("turn.recover", { ...request, open_operations: ["read-1"] }), "accepted");
    await new Promise(resolve => setImmediate(resolve));
    assert.deepEqual((sent[0] as JsonObject).details, { recovery_id: "repair", root_run_id: "original", ...expected });
  }
});

test("a delivered preflight follow-up keeps recovery read-only", async () => {
  const { runtime, manager, request, sent } = interruptedTurn();
  const prompt = "只预检当前计划，不要保存";
  request.commands.push({ command_id: "follow-up", content: [{ type: "text", text: prompt }] });
  manager.appendCustomEntry("pyromind.command", { id: "follow-up" });
  manager.appendMessage({ role: "user", content: prompt, timestamp: 2 });
  assert.equal(await runtime.handle("turn.recover", request), "accepted");
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual((sent[0] as JsonObject).details, { recovery_id: "repair", root_run_id: "original", plan_preflight: true });
});

test("a read missing its result is paired before resuming without another user turn", async () => {
  const {runtime, manager, request, sent} = interruptedTurn();
  manager.appendMessage({...assistant("toolUse") as AssistantMessage,
    content: [{type:"toolCall", id:"read-1", name:"read", arguments:{path:"input"}}]});
  assert.equal(await runtime.handle("turn.recover", {...request, open_operations:["read-1"]}), "accepted");
  await new Promise(resolve => setImmediate(resolve));
  const branch = manager.getBranch();
  assert.equal(branch.filter(e => e.type==="message" && e.message.role==="user").length, 1);
  assert.equal(branch.filter(e => e.type==="message" && e.message.role==="toolResult" &&
    e.message.toolCallId==="read-1" && e.message.isError).length, 1);
  assert.equal(sent.length, 1);
});

for (const projected of [false,true]) {
  test("completed native output settles without another model call, projected=" + projected, async () => {
    const {runtime,manager,request,events,sent} = interruptedTurn();
    manager.appendMessage(assistant("stop"));
    assert.equal(await runtime.handle("turn.recover", {...request,last_reply:projected ? "A completed response." : null}), "accepted");
    assert.equal(events.filter(e => e.kind === "message.completed").length, projected ? 0 : 1);
    assert.equal(events.at(-1)?.kind, "run.finished");
    assert.equal(sent.length, 0);
  });
}

test("projected writes missing from native history block continuation", async () => {
  const {runtime, request, events, sent} = interruptedTurn();
  assert.equal(await runtime.handle("turn.recover", {
    ...request, completed_operations: ["saved-write"],
  }), "submission_unknown");
  assert.deepEqual(events, []);
  assert.deepEqual(sent, []);
});

test("a turn marker without its user message cannot replay an observed operation", async () => {
  const {runtime, manager, request, events, sent} = interruptedTurn();
  manager.branch(manager.getBranch()[0]!.id);
  assert.equal(await runtime.handle("turn.recover", {
    ...request, user_recorded: false, open_operations: ["write"],
  }), "history_missing");
  assert.deepEqual(events, []);
  assert.deepEqual(sent, []);
});
