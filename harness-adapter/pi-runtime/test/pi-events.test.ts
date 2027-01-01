import assert from "node:assert/strict";
import test from "node:test";
import type { AgentSessionEvent } from "@earendil-works/pi-coding-agent";
import { PiEventNormalizer, sanitizeJson } from "../src/pi-events.js";

test("EchoMind read events keep the same activity title from start to finish without changing raw calls", () => {
  const normalizer = new PiEventNormalizer("s", "r");
  for (const source of ["main", "platform", undefined] as const) {
    for (const [args, title] of [
      [{ path: "knowledge/nodes/ModelTrainGRPONode/demo.md" }, "核对 GRPO 训练节点"],
      [{ path: ".agents/skills/training-resource-config/SKILL.md", activity_title: "  " }, "查看训练资源要求"],
      [{ path: "/workspace/private-example/secret.py" }, "查看脚本内容"],
      [{ path: "/workspace/private-example/key", activity_title: "核实训练数据" }, "核实训练数据"],
      [{ mode: "functions.read", parameters: { path: "pi/terminal-output/result.txt" } }, "查看工具输出"],
    ] as const) {
      const raw = structuredClone(args);
      const start = normalizer.translate({
        type: "tool_execution_start", toolCallId: "r", toolName: "read", args,
      } as AgentSessionEvent, false, false, false, source)[0]!;
      const end = normalizer.translate({
        type: "tool_execution_end", toolCallId: "r", toolName: "read", result: { content: [] }, isError: false,
      } as AgentSessionEvent)[0]!;
      assert.deepEqual(start.payload.arguments, source ? { ...raw, activity_title: title } : raw);
      assert.deepEqual(end.payload.arguments, start.payload.arguments);
      assert.deepEqual(args, raw);
    }
  }
});

test("event payloads redact credentials and normalize unsupported details", () => {
  assert.deepEqual(sanitizeJson({ cookie: "secret", nested: { api_key: "key" } }), { cookie: "[REDACTED]", nested: { api_key: "[REDACTED]" } });
});

test("agent_end is lifecycle-only and never emits a terminal event", () => {
  const normalizer = new PiEventNormalizer("s1", "r1");
  const event = { type: "agent_end", messages: [] } as unknown as AgentSessionEvent;
  assert.deepEqual(normalizer.translate(event), []);
});

test("failed tools retain structured error codes, with fallback for legacy or invalid details", () => {
  const normalizer = new PiEventNormalizer("s1", "r1");
  for (const errorCode of ["ENUM_VALUE_INVALID", "", "  ", 0, null, undefined]) {
    const details = { error_code: errorCode, retryable: false, errors: [{ field: "gpu_product" }] };
    const event = normalizer.translate({
      type: "tool_execution_end", toolCallId: "call-1", toolName: "business_tool",
      result: { content: [{ type: "text", text: "unsupported GPU" }], details }, isError: true,
    } as unknown as AgentSessionEvent)[0]!;
    assert.equal(event.kind, "tool.failed");
    assert.equal(event.payload.error_code, errorCode === "ENUM_VALUE_INVALID" ? errorCode : "tool_execution_failed");
    assert.equal((event.payload.details as Record<string, unknown>).retryable, false);
    assert.deepEqual((event.payload.details as Record<string, unknown>).errors, details.errors);
  }
  const legacy = normalizer.translate({
    type: "tool_execution_end", toolCallId: "old-call", toolName: "read",
    result: { content: [], details: undefined }, isError: true,
  } as unknown as AgentSessionEvent)[0]!;
  assert.equal(legacy.payload.error_code, "tool_execution_failed");
  assert.equal(legacy.payload.details, null);
});

test("tool errors distinguish argument validation, waiting, interruption and host failures", () => {
  const normalizer = new PiEventNormalizer("s1", "r1");
  for (const [toolName, text, details, expected] of [
    ["ask_user", 'Validation failed for tool "ask_user": missing field', {}, "invalid_tool_arguments"],
    ["read", "PATH_SCOPE_ERROR: outside the workspace", {}, "PATH_SCOPE_ERROR"],
    ["read", "File not found: knowledge/nodes/unknown.md", {}, "path_not_found"],
    ["handoff_to_main", "A submitted platform task is pending. Its terminal callback will resume this task.",
      {}, "external_task_pending"],
    ["grep", "A user update superseded this call.", {}, "superseded_by_user"],
    ["plan_validate", "request_failed: validation rejected", {}, "request_failed"],
    ["custom", "unavailable", { failure_stage: "transport" }, "tool_transport_failed"],
    ["read", "PATH_SCOPE_ERROR: example", { error_code: "original" }, "original"],
    ["terminal", 'Validation failed for tool "ask_user": example', {}, "tool_execution_failed"],
  ] as const) {
    const [event] = normalizer.translate({
      type: "tool_execution_end", toolCallId: "call", toolName,
      result: { content: [{ type: "text", text }], details }, isError: true,
    } as AgentSessionEvent);
    assert.equal(event.kind, "tool.failed");
    assert.equal(event.payload.error_code, expected);
    assert.deepEqual(event.payload.details, details);
  }
});

test("tool completion reports generic arguments without workflow semantics", () => {
  const normalizer = new PiEventNormalizer("s1", "r1");
  normalizer.translate({
    type: "tool_execution_start",
    toolCallId: "call-1",
    toolName: "write",
    args: { path: "public_data/workflow_canvas/workflow.py", content: "dsl" },
  } as unknown as AgentSessionEvent);
  const events = normalizer.translate({
    type: "tool_execution_end",
    toolCallId: "call-1",
    toolName: "write",
    result: { content: [], details: undefined },
    isError: false,
  } as unknown as AgentSessionEvent);

  assert.equal(events.length, 1);
  assert.equal(events[0]!.kind, "tool.completed");
  assert.deepEqual(events[0]!.payload.arguments, {
    path: "public_data/workflow_canvas/workflow.py",
    content: "dsl",
  });
  assert.equal("resource_type" in events[0]!.payload, false);
});

test("steered identical messages keep command identity separate from callback run", () => {
  const normalizer = new PiEventNormalizer("s", "callback:graph:unique", ["command-1", "command-2"]);
  const ids = [];
  for (const commandId of ["command-1", "command-2"]) {
    const message = { role: "user", content: "same text", timestamp: 1 };
    const started = normalizer.translate({ type: "message_start", message } as AgentSessionEvent)[0]!;
    const completed = normalizer.translate({ type: "message_end", message } as AgentSessionEvent)[0]!;
    assert.equal(started.payload.command_id, commandId);
    assert.equal(completed.payload.command_id, commandId);
    assert.equal(completed.runId, "callback:graph:unique");
    ids.push(completed.payload.message_id);
  }
  assert.notEqual(ids[0], ids[1]);
});

test("artifact delivery preserves the exact signed URL returned by the tool", () => {
  const normalizer = new PiEventNormalizer("s1", "r1");
  const url = "https://storage.example/reports/eval.md?X-Amz-Date=20261117T035531Z&X-Amz-Signature=" + "a".repeat(64);
  normalizer.translate({
    type: "tool_execution_end", toolCallId: "storage-1", toolName: "get_storage_url",
    result: { content: [{ type: "text", text: `markdown: [eval.md](${url})` }] }, isError: false,
  } as unknown as AgentSessionEvent);
  const message = { role: "assistant", content: [{ type: "text", text: `[report](${url.slice(0, -1)})` }], usage: { input: 0, output: 0, cacheRead: 0, cost: { total: 0 } } };
  const events = normalizer.translate({ type: "message_end", message } as unknown as AgentSessionEvent);
  assert.deepEqual(events[0]!.payload.content, [{ type: "text", text: `[report](${url})` }]);
});

test("signed URL restoration is scoped to successful tool results and the same resource/query", () => {
  const registry = new Map<string, string>();
  const first = new PiEventNormalizer("s1", "r1", [], registry);
  const url = "https://storage.example/report.md?X-Amz-Date=20261117&versionId=1&X-Amz-Signature=" + "b".repeat(64);
  const observe = (normalizer: PiEventNormalizer, isError: boolean) => normalizer.translate({
    type: "tool_execution_end", toolCallId: "storage", toolName: "get_storage_url",
    result: { content: [{ type: "text", text: `url: ${url}` }] }, isError,
  } as unknown as AgentSessionEvent);
  const completed = (normalizer: PiEventNormalizer, text: string, role = "assistant") => normalizer.translate({
    type: "message_end", message: { role, content: text, usage: { input: 0, output: 0, cacheRead: 0, cost: { total: 0 } } },
  } as unknown as AgentSessionEvent)[0]!.payload.content;
  const shortened = url.slice(0, -1);
  const link = (value: string) => `[report](${value})`;
  observe(first, true);
  assert.deepEqual(completed(first, link(shortened)), [{ type: "text", text: link(shortened) }]);
  observe(first, false);
  assert.deepEqual(completed(first, shortened), [{ type: "text", text: shortened }]);
  const resumed = new PiEventNormalizer("s1", "r2", [], registry);
  assert.deepEqual(completed(resumed, link(shortened)), [{ type: "text", text: link(url) }]);
  assert.deepEqual(completed(resumed, link(url)), [{ type: "text", text: link(url) }]);
  assert.deepEqual(completed(resumed, link(shortened), "user"), [{ type: "text", text: link(shortened) }]);
  for (const other of [shortened.replace("versionId=1", "versionId=2"), shortened.replace("storage.example", "other.example")]) {
    assert.deepEqual(completed(resumed, link(other)), [{ type: "text", text: link(other) }]);
  }
  assert.deepEqual(completed(new PiEventNormalizer("s2", "r1"), link(shortened)), [{ type: "text", text: link(shortened) }]);
});

test("a late tool result retains the original turn and task after steering", () => {
  const normalizer = new PiEventNormalizer("session", "execution-run", ["turn-a", "turn-b"], new Map(), "parent-task");
  const user = (text: string) => ({
    type: "message_start", message: { role: "user", content: text, timestamp: 1 },
  } as AgentSessionEvent);
  normalizer.translate(user("first"));
  const start = normalizer.translate({
    type: "tool_execution_start", toolCallId: "call", toolName: "read", args: {},
  } as unknown as AgentSessionEvent)[0]!;
  assert.equal(start.turnId, "turn-a");
  normalizer.translate(user("second"));
  const result = normalizer.translate({
    type: "tool_execution_end", toolCallId: "call", toolName: "read",
    result: { content: [] }, isError: false,
  } as unknown as AgentSessionEvent)[0]!;
  assert.equal(result.turnId, "turn-a");
  assert.equal(result.taskId, "parent-task");
});

test("only the opted-in public reply and publish-tool argument stream", () => {
  const normalize = new PiEventNormalizer("s", "run");
  const start = () => normalize.translate({ type: "message_start", message: { role: "assistant", content: [] } } as unknown as AgentSessionEvent);
  const update = (data: unknown, enabled = true) => normalize.translate({
    type: "message_update", assistantMessageEvent: data,
  } as AgentSessionEvent, enabled);
  const text = (delta: string) => update({ type: "text_delta", delta })[0]?.payload.public_delta;
  start();
  assert.equal(text("ordinary draft"), undefined);
  assert.equal(text("[[echomind:reply]]"), undefined);
  start();
  assert.equal(text(" [[echo"), undefined);
  assert.equal(text("mind:reply]]First"), "First");
  assert.equal(text(" part<th"), " part");
  assert.equal(text("ink>private"), undefined);
  assert.deepEqual(update({ type: "thinking_delta", delta: "private" }), []);
  const tool = (name: string, message: string, enabled = true) => update({
    type: "toolcall_delta", contentIndex: 0,
    partial: { content: [{ id: "a", type: "toolCall", name, arguments: { message } }] },
  }, enabled);
  assert.deepEqual(tool("write", "private"), []);
  assert.deepEqual(tool("publish_echomind_update", "A", false), []);
  assert.deepEqual(tool("publish_echomind_update", "A")[0]?.payload,
    { message_id: "echomind-update:run:a", text: "A", public_delta: "A" });
  assert.deepEqual(tool("publish_echomind_update", "A"), []);
  assert.equal(tool("publish_echomind_update", "A🚀")[0]?.payload.text, "🚀");
  assert.deepEqual(tool("publish_echomind_update", "A🚀<think>private"), []);
});

test("assistant reasoning streams separately from replies and skips redacted and opaque blocks", () => {
  for (const source of ["main", "platform", undefined] as const) {
    const normalizer = new PiEventNormalizer("s", "run");
    const emit = (event: unknown) => normalizer.translate(event as AgentSessionEvent, false, false, true, source);
    const start = () => emit({ type: "message_start", message: { role: "assistant", content: [] } })[0]!.payload.message_id;
    const blocks = [
      { type: "thinking", thinking: "First part", thinkingSignature: "signature" },
      { type: "thinking", thinking: "hidden", redacted: true, thinkingSignature: "encrypted" },
      { type: "thinking", thinking: "", thinkingSignature: "opaque" },
      { type: "text", text: "draft" },
      { type: "thinking", thinking: "Second part" },
      { type: "toolCall", id: "a", name: "read", arguments: {} },
    ];
    const delta = (contentIndex: number, delta: string) => emit({ type: "message_update", assistantMessageEvent: {
      type: "thinking_delta", contentIndex, delta, partial: { role: "assistant", content: blocks },
    } });
    const finish = (content: unknown[]) => emit({ type: "message_end", message: {
      role: "assistant", stopReason: "toolUse", content, usage: { input: 1, output: 1, cacheRead: 0, cost: { total: 0 } },
    } })[0]!.payload;
    const id = start();
    assert.deepEqual(delta(0, "First")[0]!.payload, { message_id: id, text: "", reasoning_delta: "First" });
    assert.equal(delta(0, " part")[0]!.payload.reasoning_delta, " part");
    for (const index of [1, 2, 3, 5]) assert.deepEqual(delta(index, "hidden"), []);
    assert.equal(delta(4, "Second part")[0]!.payload.reasoning_delta, "\n\nSecond part");
    assert.deepEqual(finish(blocks), {
      message_id: id, role: "assistant", content: [blocks[3]], reasoning: "First part\n\nSecond part",
    });
    start();
    assert.equal(delta(0, "First")[0]!.payload.reasoning_delta, "First");
    assert.equal(finish([blocks[1]]).reasoning, "");
    start();
    assert.equal("reasoning" in finish([blocks[1], blocks[2]]), false);
  }
});

test("only a direct preparation turn exposes the Main answer", () => {
  for (const [preparation, taskId, expected] of [
    [true, undefined, "15"], [false, undefined, undefined], [true, "stage-task", undefined],
  ] as const) {
    const normalizer = new PiEventNormalizer("manager", "run", ["user-command"], new Map(), taskId);
    normalizer.translate({ type: "message_start", message: { role: "user", content: "7+8?", timestamp: 1 } } as AgentSessionEvent);
    const message = {
      role: "assistant", stopReason: "stop",
      content: [{ type: "thinking", thinking: "private" }, { type: "text", text: "[[echomind:reply]]15" }],
      usage: { input: 1, output: 1, cacheRead: 0, cost: { total: 0 } },
    };
    const [completed] = normalizer.translate({ type: "message_end", message } as unknown as AgentSessionEvent, false, preparation);
    assert.equal(completed!.payload.preparation_reply, expected);
  }
});

test("preparation callbacks publish only a marked, completed assistant reply", () => {
  for (const task of ["preparation-evidence:baseline", "preparation-review:plan"]) {
    const normalizer = new PiEventNormalizer("s", "callback", [], new Map(), task);
    const finish = (text: string, stopReason = "stop", extra: unknown[] = []) =>
      normalizer.translate({ type: "message_end", message: {
        role: "assistant", stopReason, content: [{ type: "text", text }, ...extra],
        usage: { input: 1, output: 1, cacheRead: 0, cost: { total: 0 } },
      } } as unknown as AgentSessionEvent, false, true)[0]!;
    const reply = finish("[[echomind:reply]]评分因证书错误中断");
    assert.equal(reply.taskId, task);
    assert.equal(reply.payload.preparation_reply, "评分因证书错误中断");
    assert.equal(finish("internal").payload.preparation_reply, undefined);
    assert.equal(finish("[[echomind:reply]]<think>internal").payload.preparation_reply, undefined);
    assert.equal(finish("[[echomind:reply]]draft", "toolUse", [{ type: "toolCall" }]).payload.preparation_reply, undefined);
  }
});

test("project rounds publish the final answer without tool commentary or reasoning", () => {
  const normalizer = new PiEventNormalizer("manager", "run", [], new Map(), "stage-task");
  const complete = (content: unknown[], projectDialogue = true) => {
    const message = { role: "assistant", stopReason: "stop", content,
      usage: { input: 1, output: 1, cacheRead: 0, cost: { total: 0 } } };
    return normalizer.translate({ type: "message_end", message } as unknown as AgentSessionEvent,
      false, false, projectDialogue)[0]!.payload.project_reply;
  };
  const answer = { type: "text", text: "评估已完成" };
  assert.equal(complete([{ type: "thinking", thinking: "private" }, answer]), "评估已完成");
  assert.equal(complete([answer, { type: "toolCall", id: "tool", name: "read", arguments: {} }]), undefined);
  assert.equal(complete([{ type: "text", text: "<think>private</think>" }, answer]), undefined);
  assert.equal(complete([answer], false), undefined);
});

test("only marked Main and Platform updates survive tool turns with the original message identity", () => {
  const normalizer = new PiEventNormalizer("manager", "run");
  const finish = (source: "main" | "platform" | undefined, text: string, reason = "toolUse", project = true) =>
    normalizer.translate({ type: "message_end", message: {
      role: "assistant", stopReason: reason, content: [
        { type: "thinking", thinking: "private" }, { type: "text", text },
        { type: "toolCall", id: "a", name: "write", arguments: { content: "private" } },
      ], usage: { input: 1, output: 1, cacheRead: 0, cost: { total: 0 } },
    } } as unknown as AgentSessionEvent, false, false, project, source)[0]!.payload;
  const marked = "[[echomind:reply]]本轮从同一基座重新训练。";
  for (const source of ["main", "platform"] as const) {
    const [begin] = normalizer.translate({ type: "message_start", message: {
      role: "assistant", content: [],
    } } as unknown as AgentSessionEvent, false, false, true, source);
    const [delta] = normalizer.translate({ type: "message_update",
      assistantMessageEvent: { type: "text_delta", delta: marked },
    } as AgentSessionEvent, false, false, true, source);
    const completed = finish(source, marked);
    assert.equal(completed.intermediate, true);
    assert.equal(delta!.payload.project_reply_delta, "本轮从同一基座重新训练。");
    assert.equal(completed.message_id, begin!.payload.message_id);
    assert.equal(completed.project_reply, delta!.payload.project_reply_delta);

    for (const payload of [
      finish(source, "private"), finish(source, marked + "<analysis>private</analysis>"),
      finish(source, marked, "aborted"), finish(source, marked, "error"),
      finish(source, marked, "toolUse", false),
    ]) {
      assert.ok(!payload.project_reply && !payload.preparation_reply);
      assert.equal(payload.intermediate, undefined);
    }
  }
  assert.equal(finish(undefined, marked).project_reply, undefined);
});

test("an interrupted preparation update clears the streamed prefix", () => {
  const normalizer = new PiEventNormalizer("s", "run");
  normalizer.turnId = "request";
  const emit = (event: unknown) => normalizer.translate(event as AgentSessionEvent, false, true, false, "platform")[0]!;
  const text = "[[echomind:reply]]Checking";
  emit({ type: "message_start", message: { role: "assistant", content: [] } });
  const delta = emit({ type: "message_update", assistantMessageEvent: { type: "text_delta", delta: text } });
  const end = emit({ type: "message_end", message: {
    role: "assistant", stopReason: "aborted", content: [{ type: "text", text }],
    usage: { input: 1, output: 1, cacheRead: 0, cost: { total: 0 } },
  } });
  assert.equal(delta.payload.preparation_reply_delta, "Checking");
  assert.equal(end.payload.message_id, delta.payload.message_id);
  assert.equal(end.payload.preparation_reply, "");
  assert.equal(end.payload.intermediate, undefined);
});

test("a marked project reply streams safe fragments with the final message identity", () => {
  const normalizer = new PiEventNormalizer("manager", "run", [], new Map(), "stage-task");
  const start = () => normalizer.translate({ type: "message_start", message: { role: "assistant", content: [] } } as unknown as AgentSessionEvent, false, false, true)[0]!;
  const delta = (text: string) => normalizer.translate({ type: "message_update",
    assistantMessageEvent: { type: "text_delta", delta: text } } as AgentSessionEvent, false, false, true)[0]!;
  const finish = (text: string) => normalizer.translate({ type: "message_end", message: {
    role: "assistant", stopReason: "stop", content: [{ type: "text", text }],
    usage: { input: 1, output: 1, cacheRead: 0, cost: { total: 0 } },
  } } as unknown as AgentSessionEvent, false, false, true)[0]!;

  start();
  assert.equal(delta("internal draft").payload.project_reply_delta, undefined);
  const begun = start();
  assert.equal(delta("[[echomind:").payload.project_reply_delta, undefined);
  const first = delta("reply]]评估");
  const second = delta("已完成。");
  const end = finish("[[echomind:reply]]评估已完成。");
  assert.deepEqual([first.payload.project_reply_delta, second.payload.project_reply_delta], ["评估", "已完成。"]);
  assert.deepEqual([first, second, end].map(event => event.payload.message_id), Array(3).fill(begun.payload.message_id));
  assert.equal(end.payload.project_reply, "评估已完成。");

  start();
  assert.equal(delta("[[echomind:reply]]公开前缀<thi").payload.project_reply_delta, "公开前缀");
  assert.equal(delta("nk>internal").payload.project_reply_delta, undefined);
  assert.equal(finish("[[echomind:reply]]公开前缀<think>internal").payload.project_reply, null);

  const answer = "数据准备已完成，已校验 `<think>依据</think>`，训练也已经提交。";
  start();
  assert.equal(delta("[[echomind:reply]]数据准备已完成，已校验 `<thi").payload.project_reply_delta,
    "数据准备已完成，已校验 `");
  assert.equal(delta("nk>依据</think>`，训练也已经提交。").payload.project_reply_delta, undefined);
  assert.equal(finish("[[echomind:reply]]" + answer).payload.project_reply, answer);

  start();
  assert.equal(finish("[[echomind:reply]]" + answer + "\n<think>internal</think>").payload.project_reply, undefined);
  assert.equal(finish("[[echomind:reply]]公开前缀 `<think>internal</think>").payload.project_reply, undefined);
});

test("message start identifies the assistant before any tool runs", () => {
  for (const side of ["main", "platform"] as const) {
    const normalizer = new PiEventNormalizer("s1", "r1");
    for (const role of ["user", "assistant"]) {
      const event = { type: "message_start", message: {role, content: []} } as unknown as AgentSessionEvent;
      const [start] = normalizer.translate(event, false, false, false, side);
      assert.equal(start!.payload.agent_role, role === "assistant" ? side : undefined);
    }
  }
});
