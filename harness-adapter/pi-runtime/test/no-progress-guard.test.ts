import assert from "node:assert/strict";
import test from "node:test";
import type {
  ExtensionAPI,
  ToolCallEvent,
  ToolCallEventResult,
  ToolResultEvent,
  ToolResultEventResult,
} from "@earendil-works/pi-coding-agent";
import type { ObservationRecorder } from "../src/observability/recorder.js";
import { createNoProgressGuardExtension, type CallCorrections } from "../src/no-progress-guard.js";
import { preparationCorrections } from "../src/preparation-recovery.js";

type CallHandler = (event: ToolCallEvent) => ToolCallEventResult | undefined;
type ResultHandler = (event: ToolResultEvent) => ToolResultEventResult | undefined;

function guardHandlers(corrections?: CallCorrections) {
  const handlers: Record<string, unknown> = {};
  const pi = {
    on(event: string, handler: unknown) {
      handlers[event] = handler;
    },
  } as unknown as ExtensionAPI;
  const extension = createNoProgressGuardExtension(undefined, corrections);
  const factory = typeof extension === "function" ? extension : extension.factory;
  factory(pi);
  return {
    recover(branch: unknown[], root = "root") {
      const before = handlers.before_agent_start as (
        event: unknown, ctx: unknown,
      ) => { systemPrompt: string } | undefined;
      const hint = before?.({
        systemPrompt: "base",
        messageType: "custom",
        message: { customType: "pyromind.recovery", details: { root_run_id: root } },
      }, { sessionManager: { getBranch: () => branch } });
      (handlers.agent_start as () => void)();
      return hint?.systemPrompt;
    },
    start: handlers.agent_start as () => void,
    call: handlers.tool_call as CallHandler,
    result: handlers.tool_result as ResultHandler,
  };
}

const FIND = { command: "find storage/ -name workflow.py" };

function callEvent(
  toolCallId: string,
  input: Record<string, unknown> = FIND,
  toolName = "terminal",
): ToolCallEvent {
  return { type: "tool_call", toolCallId, toolName, input };
}

function resultEvent(
  toolCallId: string,
  text: string,
  input: Record<string, unknown> = FIND,
  toolName = "terminal",
  isError = false,
): ToolResultEvent {
  return {
    type: "tool_result",
    toolCallId,
    toolName,
    input,
    content: [{ type: "text", text }],
    isError,
    details: undefined,
  };
}

function textOf(result: ToolResultEventResult | undefined): string {
  return (result?.content ?? [])
    .map((block) => (block.type === "text" ? block.text : ""))
    .join("");
}

test("an identical call with an identical result is warned, then blocked", () => {
  const guard = guardHandlers();
  assert.equal(guard.call(callEvent("c1")), undefined);
  assert.equal(guard.result(resultEvent("c1", "")), undefined);

  assert.equal(guard.call(callEvent("c2")), undefined);
  assert.match(textOf(guard.result(resultEvent("c2", ""))), /no new information/);

  assert.equal(guard.call(callEvent("c3")), undefined);
  assert.equal(guard.result(resultEvent("c3", "")), undefined);

  const blocked = guard.call(callEvent("c4"));
  assert.equal(blocked?.block, true);
  assert.match(blocked?.reason ?? "", /already returned the same result/);
});

test("a call that keeps producing new results is never blocked", () => {
  const guard = guardHandlers();
  for (let index = 1; index <= 6; index += 1) {
    const toolCallId = `c${index}`;
    assert.equal(guard.call(callEvent(toolCallId)), undefined);
    assert.equal(
      guard.result(resultEvent(toolCallId, `processed ${index}/6`)),
      undefined,
    );
  }
});

test("polling tools keep their repeat budget", () => {
  const guard = guardHandlers();
  const input = { output_dir: "public_data/runs/1" };
  for (let index = 1; index <= 6; index += 1) {
    const toolCallId = `c${index}`;
    assert.equal(guard.call(callEvent(toolCallId, input, "df_check_progress")), undefined);
    assert.equal(
      guard.result(resultEvent(toolCallId, "running 30%", input, "df_check_progress")),
      undefined,
    );
  }
});

test("argument key order does not create a new call", () => {
  const guard = guardHandlers();
  assert.equal(guard.call(callEvent("c1", { command: "ls", cwd: "." })), undefined);
  assert.equal(guard.result(resultEvent("c1", "", { command: "ls", cwd: "." })), undefined);
  assert.equal(guard.call(callEvent("c2", { cwd: ".", command: "ls" })), undefined);
  assert.match(
    textOf(guard.result(resultEvent("c2", "", { cwd: ".", command: "ls" }))),
    /no new information/,
  );
});

test("a blocked call does not count as another observation", () => {
  const guard = guardHandlers();
  for (let index = 1; index <= 3; index += 1) {
    const toolCallId = `c${index}`;
    guard.call(callEvent(toolCallId));
    guard.result(resultEvent(toolCallId, ""));
  }
  assert.equal(guard.call(callEvent("c4"))?.block, true);
  assert.equal(guard.result(resultEvent("c4", "")), undefined);
  assert.equal(guard.call(callEvent("c5"))?.block, true);
});

type HookRecord = { name: string; event: string; input: Record<string, unknown> };

function recordingGuardHandlers(): {
  call: CallHandler;
  result: ResultHandler;
  records: HookRecord[];
} {
  const records: HookRecord[] = [];
  const recorder = {
    hook(
      name: string,
      event: string,
      input: Record<string, unknown>,
      _callId: string,
      invoke: () => unknown,
    ) {
      records.push({ name, event, input });
      return invoke();
    },
  } as unknown as ObservationRecorder;
  const handlers: Record<string, unknown> = {};
  const pi = {
    on(event: string, handler: unknown) {
      handlers[event] = handler;
    },
  } as unknown as ExtensionAPI;
  const extension = createNoProgressGuardExtension(recorder);
  const factory = typeof extension === "function" ? extension : extension.factory;
  factory(pi);
  return {
    call: handlers.tool_call as CallHandler,
    result: handlers.tool_result as ResultHandler,
    records,
  };
}

test("guard records the decision basis and block without changing it", () => {
  const guard = recordingGuardHandlers();
  guard.call(callEvent("c1"));
  guard.result(resultEvent("c1", ""));
  guard.call(callEvent("c2"));
  guard.result(resultEvent("c2", ""));
  guard.call(callEvent("c3"));
  guard.result(resultEvent("c3", ""));
  const blocked = guard.call(callEvent("c4"));

  assert.equal(blocked?.block, true);
  const blockRecord = guard.records.find(
    (record) => record.name === "no-progress-guard" &&
      record.event === "tool_call" &&
      record.input.tool_call_id === "c4",
  );
  assert.equal(blockRecord?.input.prior_repeats, 3);
  assert.equal(blockRecord?.input.block_at, 3);
  const noticeRecord = guard.records.find(
    (record) => record.event === "tool_result" &&
      record.input.tool_call_id === "c2",
  );
  assert.match(String(noticeRecord?.input.added_text), /no new information/);
});

test("invalid arguments block the exact repeat and allow corrected arguments", () => {
  const guard = guardHandlers();
  const invalid = { operation: "create", output_path: "config.xml" };
  const corrected = {
    operation: "create",
    dataset_path: "/datasets/samples.jsonl",
    label_config_path: "config.xml",
  };
  assert.equal(
    guard.call(callEvent("c1", invalid, "label_studio_project")),
    undefined,
  );
  assert.equal(
    guard.result(
      resultEvent(
        "c1",
        "dataset_path is required for operation='create'",
        invalid,
        "label_studio_project",
        true,
      ),
    ),
    undefined,
  );
  assert.match(
    guard.call(callEvent("c2", invalid, "label_studio_project"))?.reason ?? "",
    /Correct the missing or invalid fields/,
  );
  assert.equal(
    guard.call(callEvent("c3", corrected, "label_studio_project")),
    undefined,
  );
});

test("transient errors can be retried", () => {
  const guard = guardHandlers();
  assert.equal(guard.call(callEvent("c1")), undefined);
  assert.equal(guard.result(resultEvent("c1", "HTTP 503", FIND, "terminal", true)), undefined);
  assert.equal(guard.call(callEvent("c2")), undefined);
});

test("a bad Storage path blocks an exact retry even when the other links succeed", () => {
  const guard = guardHandlers();
  const tool = "get_storage_url";
  const input = { paths: ["/workspace/datasets/report.json", "/workspace/public_data/workflowPLAN.json"] };
  assert.equal(guard.call(callEvent("c1", input, tool)), undefined);
  guard.result({
    ...resultEvent("c1", "One path was invalid.", input, tool),
    details: { invalid_arguments: true },
  });
  assert.match(guard.call(callEvent("c2", input, tool))?.reason ?? "", /invalid fields/);
  assert.equal(guard.call(callEvent("c3", { paths: ["/workspace/datasets/report.json"] }, tool)), undefined);
});

for (const history of ["repeated", "invalid"]) {
  test(`retryable publication failures clear prior ${history} state without warnings`, () => {
    const guard = guardHandlers();
    const tool = "validate_workflow_dsl";
    const input = { dsl_path: "public_data/workflow.py" };
    assert.equal(guard.call(callEvent("inflight", input, tool)), undefined);
    if (history === "invalid") {
      guard.result({
        ...resultEvent("old", "invalid", input, tool, true),
        details: { invalid_arguments: true },
      });
    } else {
      for (let index = 0; index < 3; index++) {
        guard.result(resultEvent(`old-${index}`, "unchanged", input, tool));
      }
    }
    assert.equal(guard.call(callEvent("blocked", input, tool))?.block, true);
    for (let index = 0; index < 6; index++) {
      const id = index === 0 ? "inflight" : `retry-${index}`;
      if (index) assert.equal(guard.call(callEvent(id, input, tool)), undefined);
      assert.equal(guard.result({
        ...resultEvent(id, "Validation failed for tool: artifact publication unavailable", input, tool, true),
        details: { valid: true, failure_stage: "publish_validated_graph", retryable: true },
      }), undefined);
    }
    for (let index = 0; index < 3; index++) {
      const id = `stable-${index}`;
      assert.equal(guard.call(callEvent(id, input, tool)), undefined);
      const result = guard.result(resultEvent(id, "stable", input, tool));
      assert.equal(Boolean(result), index === 1);
    }
    assert.equal(guard.call(callEvent("stable-blocked", input, tool))?.block, true);
  });
}

for (const retryable of [false, "true"]) {
  test(`a ${JSON.stringify(retryable)} retry flag does not exempt deterministic failures`, () => {
    const guard = guardHandlers();
    for (let index = 0; index < 3; index++) {
      const id = `c${index}`;
      assert.equal(guard.call(callEvent(id)), undefined);
      guard.result({ ...resultEvent(id, "same failure", FIND, "terminal", true), details: { retryable } });
    }
    assert.equal(guard.call(callEvent("blocked"))?.block, true);
  });
}

test("a success cannot bypass repetition by carrying a retryable flag", () => {
  const guard = guardHandlers();
  for (let index = 0; index < 3; index++) {
    guard.result({ ...resultEvent(`c${index}`, "same"), details: { retryable: true } });
  }
  assert.equal(guard.call(callEvent("blocked"))?.block, true);
});

test("structured business failures stay retryable and recorder does not invent warnings", () => {
  const guard = recordingGuardHandlers();
  guard.result(resultEvent("old", "unavailable"));
  for (let index = 0; index < 4; index++) {
    const id = `c${index}`;
    assert.equal(guard.call(callEvent(id)), undefined);
    assert.equal(guard.result({
      ...resultEvent(id, "unavailable"),
      details: { resultCategory: "failure", retryable: true },
    }), undefined);
  }
  assert(guard.records.filter(record => record.event === "tool_result")
    .every(record => record.input.added_text === undefined));
});

for (const toolName of ["write", "edit"]) {
  for (const failed of [false, true]) {
    test(`${failed ? "failed" : "successful"} ${toolName} invalidates only the appropriate guard state`, () => {
      const guard = guardHandlers();
      const input = { dsl_path: "public_data/workflow.py" };
      for (let index = 0; index < 3; index++) {
        guard.result(resultEvent(`v${index}`, "Workflow DSL is invalid.", input, "validate_workflow_dsl", true));
      }
      guard.result({
        ...resultEvent("invalid", "missing field", {}, "other_tool", true),
        details: { invalid_arguments: true },
      });
      assert.equal(guard.call(callEvent("before", input, "validate_workflow_dsl"))?.block, true);
      guard.result({
        ...resultEvent("mutation", "file operation", { path: input.dsl_path }, toolName, failed),
        details: { workspace_changed: true },
      });
      const next = guard.call(callEvent("after", input, "validate_workflow_dsl"));
      assert.equal(next?.block, failed ? true : undefined);
      assert.equal(guard.call(callEvent("still-invalid", {}, "other_tool"))?.block, true);
      if (!failed) {
        assert.equal(guard.result(resultEvent("after", "Workflow DSL is invalid.", input, "validate_workflow_dsl", true)), undefined);
      }
    });
  }
}

for (const tool of ["set_preparation_plan", "set_iteration_plan", "plan_validate"]) {
  test(`${tool} uses the generic repeat guard without adding business advice`, () => {
    const guard = guardHandlers();
    const input = { plan: { goal: "run" } };
    const error = (id: string, args = input) => resultEvent(id, "missing label", args, tool, true);
    assert.equal(guard.result(error("1", { plan: { goal: "old" } })), undefined);
    assert.equal(guard.result(error("2")), undefined);
    assert.equal(guard.call(callEvent("3", input, tool)), undefined);
    assert.equal(textOf(guard.result(error("3"))), "missing label[no new information: identical call and result]");
    assert.equal(guard.call(callEvent("4", input, tool)), undefined);
    guard.result(error("4"));
    assert.equal(guard.call(callEvent("5", input, tool))?.block, true);
    assert.equal(guard.call(callEvent("6", { ...input, entry_task_id: "train" }, tool)), undefined);
    guard.start();
    assert.equal(guard.call(callEvent("7", input, tool)), undefined);
  });
}

test("unchanged successful status reads can be polled but failed lookups are guarded", () => {
  for (const [name, operation] of [
    ["studio_task_status", ""], ["eval_inspect", ""], ["sdk_query", "get_task"],
    ["sdk_query", "inspect_workflow_task"], ["sdk_query", "checkpoint_status"],
    ["run_checkpoint_eval", "inspect"],
  ]) {
    const guard = guardHandlers();
    const input = { operation, task_id: "123" };
    for (let i = 0; i < 5; i++) {
      assert.equal(guard.call(callEvent(String(i), input, name)), undefined);
      assert.equal(guard.result(resultEvent(String(i), "running", input, name)), undefined);
    }
    for (let i = 5; i < 8; i++) {
      assert.equal(guard.call(callEvent(String(i), input, name)), undefined);
      const result = guard.result(resultEvent(String(i), "not bound", input, name, true));
      assert.equal(Boolean(result), i === 6);
      assert.doesNotMatch(textOf(result), /Studio task IDs|checkpoint_status/);
    }
    assert.equal(guard.call(callEvent("8", input, name))?.block, true);
    assert.equal(guard.call(callEvent("9", { ...input, task_id: "456" }, name)), undefined);
  }
});

test("read timestamps do not reset repeat counts, but receipt changes do", () => {
  const h = guardHandlers();
  const input = { plan_task_id: "train" };
  const name = "artifact_read";
  function emit(id: string, status: string) {
    const details = { status, observed_at: id, data: { task_id: "7" } };
    return h.result({ ...resultEvent(id, JSON.stringify(details), input, name), details });
  }
  emit("1", "running");
  assert.match(textOf(emit("2", "running")), /no new information/);
  emit("3", "failed");
  assert.equal(h.call(callEvent("4", input, name)), undefined);
  emit("4", "failed");
  emit("5", "failed");
  assert.equal(h.call(callEvent("6", input, name))?.block, true);
  h.start();
  assert.equal(h.call(callEvent("7", input, name)), undefined);
});

test("a rejected plan keeps its tool diagnostics without adding recovery policy", () => {
  const tool = "set_preparation_plan";
  const args = { entry_task_id: "train", plan: { goal: "train" } };
  const fixed = { ...args, training_method: "sft" };
  for (const text of [
    "request_failed: Select a training method for the plan",
    "request_failed: Training files for train must belong to its input resources or declared Dataset outputs.",
    "request_failed: repair_id=secret. Correct the plan fields: " + JSON.stringify([
      { field: "training_method", code: "missing", correction: "untrusted" },
      { field: "plan.tasks[0].inputs", code: "training_input_binding" },
    ]),
  ]) {
    const guard = guardHandlers();
    const error = resultEvent("save", text, args, tool, true);
    assert.equal(guard.result({ ...error, details: { retryable: true } }), undefined);
    assert.equal(guard.call(callEvent("retry", args, tool)), undefined);
    assert.equal(guard.result(error), undefined);
    assert.equal(guard.call(callEvent("repeat", args, tool)), undefined);
    assert.equal(textOf(guard.result({ ...error, toolCallId: "repeat" })),
      text + "[no new information: identical call and result]");
    guard.result({ ...error, toolCallId: "third" });
    assert.equal(guard.call(callEvent("blocked", args, tool))?.block, true);
    assert.equal(guard.call(callEvent("corrected", fixed, tool)), undefined);

    const branch = [
      { type: "custom", customType: "pyromind.turn", data: { runId: "root" } },
      { type: "message", message: { role: "assistant", content: [
        { type: "toolCall", id: "save", name: tool, arguments: args },
      ] } },
      { type: "message", message: { ...error, role: "toolResult" } },
    ];
    assert.equal(guard.recover(branch), undefined);
    assert.equal(guard.call(callEvent("resumed", args, tool)), undefined);
    assert.equal(guard.call(callEvent("fixed", fixed, tool)), undefined);
  }
});

test("EchoMind blocks only unchanged training errors, including after interrupted plan saves", () => {
  const tool = "set_preparation_plan";
  const args = { entry_task_id: "train", plan: { goal: "train" } };
  const fixed = { ...args, training_method: "sft" };
  const errors = [
    ["request_failed: Select a training method for the plan", /training_method/],
    ["request_failed: Training files for train must belong to its input resources or declared Dataset outputs.", /training_split/],
    ["request_failed: repair_id=secret. Correct the plan fields: " + JSON.stringify([
      { field: "training_method", code: "missing", correction: "untrusted" },
      { field: "plan.tasks[0].inputs", code: "training_input_binding" },
    ]), /training_method.*training_split/],
  ] as const;
  for (const [text, expected] of errors) {
    const guard = guardHandlers(preparationCorrections);
    const error = resultEvent("save", text, args, tool, true);
    guard.result({ ...error, details: { retryable: true } });
    assert.equal(guard.call(callEvent("retry", args, tool)), undefined);
    guard.result(error);
    assert.match(guard.call(callEvent("repeat", args, tool))?.reason ?? "", expected);
    assert.equal(guard.call(callEvent("corrected", fixed, tool)), undefined);

    const branch = [
      { type: "custom", customType: "pyromind.turn", data: { runId: "root" } },
      { type: "message", message: { role: "assistant", content: [
        { type: "toolCall", id: "save", name: tool, arguments: args },
      ] } },
      { type: "message", message: { ...error, role: "toolResult" } },
    ];
    const fresh = guardHandlers(preparationCorrections);
    const hint = fresh.recover(branch) ?? "";
    assert.match(hint, expected);
    assert.doesNotMatch(hint, /secret|untrusted/);
    const rejected = fresh.call(callEvent("repeat", args, tool));
    assert.equal(rejected?.block, true);
    const blocked = resultEvent("save", rejected?.reason ?? "", args, tool, true);
    assert.match(fresh.recover([
      ...branch.slice(0, -1), { type: "message", message: { ...blocked, role: "toolResult" } },
    ]) ?? "", expected);
    assert.equal(fresh.call(callEvent("fixed", fixed, tool)), undefined);
    fresh.start();
    assert.equal(fresh.call(callEvent("new", args, tool)), undefined);
    assert.equal(fresh.recover(branch, "other"), undefined);
    for (const message of [
      { role: "user" },
      { ...error, role: "toolResult", isError: false },
      { ...error, role: "toolResult", details: { retryable: true } },
    ]) {
      assert.equal(fresh.recover([...branch, { type: "message", message }]), undefined);
      assert.equal(fresh.call(callEvent("later", args, tool)), undefined);
    }
  }
});

test("repeated snapshot pages give an exit path and leave other offsets available", () => {
  const guard = guardHandlers();
  const input = { path: "pi/terminal-output/result-0123456789abcdef.txt", offset: 1, limit: 1 };
  for (const id of ["a", "b", "c"]) {
    assert.equal(guard.call(callEvent(id, input, "read")), undefined);
    const result = guard.result(resultEvent(id, "page", input, "read"));
    if (id === "b") assert.match(textOf(result), /Do not repeat this page/);
  }
  const blocked = guard.call(callEvent("d", input, "read"));
  assert.equal(blocked?.block, true);
  assert.match(blocked?.reason ?? "", /return the precise gap/);
  assert.equal(guard.call(callEvent("e", { ...input, offset: 2 }, "read")), undefined);
});
