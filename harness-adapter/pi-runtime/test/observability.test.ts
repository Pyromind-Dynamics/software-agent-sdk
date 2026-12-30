import assert from "node:assert/strict";
import test from "node:test";
import { execFileSync } from "node:child_process";
import { mkdtemp, readFile, readdir } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { InMemorySpanExporter, NodeTracerProvider, SimpleSpanProcessor } from "@opentelemetry/sdk-trace-node";
import { setLangfuseTracerProvider, startObservation } from "@langfuse/tracing";
import {
  ObservationRecorder,
  classifyHookResult,
  redact,
} from "../src/observability/recorder.js";
import { reportLabel, turnLabel, workflowToolMetrics } from "../src/observability/echomind-names.js";
import { recordFinalProviderPayload } from "../src/pi-session.js";
import { createSecretRedactor, generationOutput } from "../src/observability/langfuse-plugin.js";

const exporter = new InMemorySpanExporter();
setLangfuseTracerProvider(new NodeTracerProvider({ spanProcessors: [new SimpleSpanProcessor(exporter)] }));

test("generation output preserves reasoning and replayable tool arguments without exposing keys", () => {
  const content = [
    { type: "thinking", thinking: "Read the input before computing the result." },
    { type: "text", text: "Checking the input." },
    { type: "toolCall", id: "call-read", name: "read", arguments: { path: "public_data/input.txt", api_key: "private-test-credential" } },
  ];
  const before = JSON.stringify(content);
  const output = generationOutput(content);
  assert.equal(output.reasoning_content, content[0].thinking);
  assert.equal(output.content, "Checking the input.");
  assert.deepEqual(output.tool_calls, [{ id: "call-read", type: "function", function: {
    name: "read", arguments: JSON.stringify(content[2].arguments),
  } }]);
  const clean = redact(createSecretRedactor("private-test-credential")(output));
  assert.ok(!JSON.stringify(clean).includes("private-test-credential"));
  assert.equal(JSON.stringify(content), before);
});

test("tracing stays disabled without an explicit endpoint", async () => {
  const directory = await mkdtemp(join(tmpdir(), "pi-langfuse-config-"));
  const env = { ...process.env, PI_CODING_AGENT_DIR: directory,
    LANGFUSE_PUBLIC_KEY: "local-test-public", LANGFUSE_SECRET_KEY: "local-test-secret" };
  delete env.LANGFUSE_BASE_URL;
  delete env.LANGFUSE_HOST;
  delete env.LANGFUSE_TRACING_ENABLED;
  const module = new URL("../src/observability/langfuse-plugin.ts", import.meta.url).href;
  execFileSync(process.execPath, ["--import", "tsx", "--input-type=module", "-e",
    `const {loadConfig}=await import(${JSON.stringify(module)}); if(loadConfig()!==undefined) process.exit(1);`,
  ], { env, stdio: "pipe" });
});

async function recorder(id: string, directory?: string) {
  return new ObservationRecorder({ conversationId: id,
    directory: directory ?? await mkdtemp(join(tmpdir(), "pi-observability-")),
    secrets: ["private-model-credential"], snapshot: { harness: "pi" },
  });
}

test("observation copies redact credentials without changing execution payload", () => {
  const payload = { messages: [{ content: "Bearer secret-token-1234567890 and private-model-credential" }],
    authorization: "private", api_key: "private", nested: { cookie: "private" }, model: "test" };
  const original = JSON.stringify(payload);
  const clean = JSON.stringify(redact(payload, ["private-model-credential"]));
  assert.equal(JSON.stringify(payload), original);
  for (const secret of ["secret-token-1234567890", "private-model-credential", '"private"']) assert.ok(!clean.includes(secret));
  assert.ok(clean.includes('"model":"test"'));
});

test("redaction keeps tool schema property definitions comparable", () => {
  const tools = [{
    type: "object",
    properties: {
      api_key: { type: "string", description: "credential for the gateway" },
      authorization: { type: "string" },
    },
  }];
  const clean = redact({ tools, api_key: "actual-secret-value" }) as {
    tools: unknown;
    api_key: string;
  };
  assert.deepEqual(clean.tools, tools);
  assert.equal(clean.api_key, "[REDACTED]");
});

test("hook results classify no-op, modification and blocking", () => {
  assert.equal(classifyHookResult(undefined), "no_operation");
  assert.equal(classifyHookResult(null), "no_operation");
  assert.equal(classifyHookResult({ isError: true }), "modified");
  assert.equal(classifyHookResult({ block: true, reason: "repeat" }), "blocked");
});

test("completion review spans preserve stage, timing and outcome without replaying the transcript", async () => {
  const capture = await recorder("review");
  const root = startObservation("review-root");
  capture.begin("notification");
  capture.attach(root, "eval");
  const finish = capture.beginCompletionReview("model", 27);
  finish("continue");
  finish("error");
  capture.beginCompletionReview("registered_report")("settle");
  capture.beginCompletionReview("model", 28)("error");
  await capture.finish();
  root.end();
  const spans = exporter.getFinishedSpans().filter(span =>
    span.parentSpanContext?.spanId === root.otelSpan.spanContext().spanId && span.name === "Eval · Completion Review");
  assert.equal(spans.length, 3);
  assert.deepEqual(spans.map(span => JSON.parse(String(span.attributes["langfuse.observation.input"]))), [
    { source: "model", message_count: 27 }, { source: "registered_report" }, { source: "model", message_count: 28 },
  ]);
  assert.deepEqual(spans.map(span => {
    const output = JSON.parse(String(span.attributes["langfuse.observation.output"]));
    assert.ok(output.elapsed_ms >= 0);
    return output.decision;
  }), ["continue", "settle", "error"]);
});

test("hook wrappers preserve results, execution count and original exceptions", async () => {
  const capture = await recorder("hooks");
  const root = startObservation("hook-test"); capture.attach(root);
  let calls = 0;
  assert.equal(capture.hook("test", "tool_call", {}, "id", () => { calls++; return undefined; }), undefined);
  const result = { block: true, reason: "unchanged" };
  assert.equal(capture.hook("test", "tool_call", {}, "id", () => { calls++; return result; }), result);
  const failure = new Error("original hook failure");
  assert.throws(() => capture.hook("test", "tool_result", {}, "id", () => { calls++; throw failure; }), (error) => error === failure);
  assert.equal(calls, 3); await capture.finish(); root.end();
});

test("recorders save immutable redacted requests and isolate conversations", async () => {
  const directoryA = await mkdtemp(join(tmpdir(), "pi-evidence-a-"));
  const directoryB = await mkdtemp(join(tmpdir(), "pi-evidence-b-"));
  const a = await recorder("a", directoryA), b = await recorder("b", directoryB);
  const rootA = startObservation("root-a"), rootB = startObservation("root-b");
  a.begin("run-a"); b.begin("run-b"); a.attach(rootA); b.attach(rootB);
  a.generation = rootA.startObservation("model-a", {}, { asType: "generation" });
  b.generation = rootB.startObservation("model-b", {}, { asType: "generation" });
  const request = { messages: [{ content: "private-model-credential " + "x".repeat(25000) }] };
  a.request(request); b.request({ messages: [{ content: "conversation-b" }] });
  request.messages[0].content = "changed-after-request";
  await Promise.all([a.finish(), b.finish()]);
  const contentsA = await Promise.all((await readdir(directoryA)).map(p => readFile(join(directoryA, p), "utf8")));
  const contentsB = await Promise.all((await readdir(directoryB)).map(p => readFile(join(directoryB, p), "utf8")));
  assert.ok(contentsA.some(text => text.includes("x".repeat(25000))));
  assert.ok(contentsA.every(text => !text.includes("private-model-credential") && !text.includes("changed-after-request")));
  assert.ok(contentsB.some(text => text.includes("conversation-b")));
  assert.ok(contentsA.every(text => !text.includes("conversation-b")));
  rootA.end(); rootB.end();
});

test("content storage failure does not fail execution", async () => {
  const capture = await recorder("failure", "\u0000");
  capture.attach(startObservation("storage-failure"));
  capture.fact("unavailable", { value: "safe" });
  await capture.finish();
});

test("evidence links require an explicitly configured agent endpoint", async () => {
  for (const base of ["", "https://agent.example.test/"]) {
    const directory = await mkdtemp(join(tmpdir(), "pi-evidence-url-"));
    const capture = new ObservationRecorder({
      conversationId: "url-test", directory, snapshot: {}, secrets: [],
      evidenceBaseUrl: base,
    });
    const root = startObservation("url-root");
    capture.begin("run"); capture.attach(root);
    capture.fact("URL evidence", { value: "saved" });
    await capture.finish(); root.end();
    const span = exporter.getFinishedSpans().find(item =>
      item.name === "URL evidence" && item.spanContext().traceId === root.otelSpan.spanContext().traceId);
    assert.ok(span);
    const evidence = JSON.parse(String(span.attributes["langfuse.observation.metadata.evidence"]));
    assert.equal(evidence.status, "saved");
    assert.equal(JSON.parse(await readFile(join(directory, `${evidence.sha256}.json`), "utf8")).value, "saved");
    if (base) {
      assert.equal(evidence.url, `https://agent.example.test/api/v2/pyromind/conversations/url-test/execution-evidence/${evidence.sha256}`);
    } else {
      assert.equal(evidence.url, undefined);
    }
  }
});

test("final request is recorded after later payload transformations", async () => {
  const directory = await mkdtemp(join(tmpdir(), "pi-transform-"));
  const capture = new ObservationRecorder({
    conversationId: "transform",
    directory,
    secrets: [],
    snapshot: {},
  });
  const root = startObservation("transform-root");
  capture.begin("run");
  capture.attach(root);
  capture.generation = root.startObservation("model", {}, { asType: "generation" });

  type Runtime = Parameters<typeof recordFinalProviderPayload>[0];
  let captured: { onPayload?: (payload: unknown, model: unknown) => Promise<unknown> };
  const runtime = {
    streamSimple: (
      _model: unknown,
      _context: unknown,
      options: { onPayload?: (payload: unknown, model: unknown) => Promise<unknown> },
    ) => {
      captured = options;
      return "sent";
    },
  } as unknown as Runtime;
  recordFinalProviderPayload(runtime, capture);

  const result = (runtime as unknown as {
    streamSimple: (model: unknown, context: unknown, options: unknown) => unknown;
  }).streamSimple(null, null, {
    onPayload: async (payload: { messages: unknown[] }) => ({
      ...payload,
      messages: [{ role: "user", content: "post-processed" }],
    }),
  });
  assert.equal(result, "sent");
  await captured!.onPayload!({ messages: [{ role: "user", content: "original" }] }, null);
  await capture.finish();
  root.end();

  const contents = await Promise.all(
    (await readdir(directory)).map((name) => readFile(join(directory, name), "utf8")),
  );
  assert.ok(contents.some((text) => text.includes("post-processed")));
  assert.ok(contents.every((text) => !text.includes('"original"')));
});

test("credential text is redacted in tool messages, JSON and header arrays", () => {
  const payload = {
    messages: [{ content: 'Cookie: session=DEMO_COOKIE_12345\nAuthorization: Basic ZGVtbzpwYXNzd29yZA==\n{"auth_token":"DEMO_AUTH_TOKEN"}' }],
    authorization: ["Basic ZGVtbzpwYXNzd29yZA=="],
  };
  const original = JSON.stringify(payload);
  const clean = JSON.stringify(redact(payload));
  for (const secret of ["DEMO_COOKIE_12345", "ZGVtbzpwYXNzd29yZA==", "DEMO_AUTH_TOKEN"]) assert.ok(!clean.includes(secret));
  assert.equal(JSON.stringify(payload), original);
});

test("large fact input stays complete and refused evidence marks the turn partial", async () => {
  const capture = await recorder("large-fact");
  const root = startObservation("large-root");
  capture.begin("large-run"); capture.attach(root);
  const text = "x".repeat(2 * 1024 * 1024 + 1);
  capture.fact("oversized", { content: text });
  await capture.finish();
  const span = root.otelSpan as unknown as { attributes: Record<string, string> };
  assert.equal(span.attributes["langfuse.observation.metadata.capture_state"], "partial");
  assert.ok(span.attributes["langfuse.observation.metadata.gap_reasons"].includes("content_budget"));
  root.end();
  const recorded = exporter.getFinishedSpans().find(span =>
    span.name === "oversized" && span.spanContext().traceId === root.otelSpan.spanContext().traceId)!;
  assert.deepEqual(JSON.parse(String(recorded.attributes["langfuse.observation.input"])), { content: text });
});

test("tool evidence and normal hook checks stay on their tool while snapshots remain children", async () => {
  const directory = await mkdtemp(join(tmpdir(), "pi-tool-evidence-"));
  const capture = new ObservationRecorder({
    conversationId: "tool-evidence", directory, snapshot: {}, secrets: [],
    readFile: async () => Buffer.from("original file"),
  });
  const root = startObservation("evidence-root");
  capture.begin("run"); capture.attach(root);
  capture.hook("no-progress-guard", "tool_call", { prior_repeats: 0 }, "read-id", () => undefined);
  const tool = root.startObservation("read", {}, { asType: "tool" });
  capture.toolStarted("read-id", tool);
  await capture.captureFile("public_data/input.txt", "initial", "read-id");
  capture.hook("tool-result-status", "tool_result", {}, "read-id", () => undefined);
  capture.toolResult("read", { path: "public_data/input.txt" }, [{ type: "text", text: "original file" }], false, "read-id");
  capture.toolEnded("read-id"); capture.endObservation(tool);
  await capture.finish(); root.end();
  const spans = exporter.getFinishedSpans().filter(span => span.spanContext().traceId === root.otelSpan.spanContext().traceId);
  assert.deepEqual(spans.map(span => span.name).sort(), ["Artifact snapshot: before", "Harness snapshot", "read", "Turn outcome", "evidence-root"].sort());
  const snapshot = spans.find(span => span.name === "Artifact snapshot: before")!;
  assert.equal(snapshot.parentSpanContext?.spanId, tool.otelSpan.spanContext().spanId);
  const recordedTool = spans.find(span => span.name === "read")!;
  for (const field of ["file_evidence", "hook_checks_evidence"]) {
    const evidence = JSON.parse(String(recordedTool.attributes[`langfuse.observation.metadata.${field}`]));
    assert.equal(evidence.status, "saved");
    const saved = JSON.parse(await readFile(join(directory, `${evidence.sha256}.json`), "utf8"));
    if (field === "file_evidence") assert.equal(saved.returned_content[0].text, "original file");
    else assert.equal(saved.hook_checks.length, 2);
  }
});

test("long model inputs preserve replayable messages, redaction and evidence references", async () => {
  const directory = await mkdtemp(join(tmpdir(), "pi-request-evidence-"));
  const capture = await recorder("request", directory);
  const root = startObservation("request-root");
  capture.begin("run"); capture.attach(root);
  const tool = root.startObservation("read", {}, { asType: "tool" });
  capture.toolStarted("skill-id", tool);
  capture.toolResult("read", { path: ".agents/skills/example/SKILL.md" }, [{ type: "text", text: "skill instructions" }], false, "skill-id");
  capture.toolEnded("skill-id"); capture.endObservation(tool);
  const generation = root.startObservation("LLM Call", {}, { asType: "generation" });
  capture.generation = generation;
  const payload = { model: "example", messages: [
    { role: "system", content: "skill instructions" },
    { role: "user", content: "x".repeat(21_000) + "private-model-credential" },
    { role: "assistant", content: null, tool_calls: [{ id: "call-read", type: "function",
      function: { name: "read", arguments: JSON.stringify({ path: "public_data/input.txt" }) } }] },
    { role: "tool", content: "file contents", tool_call_id: "call-read" },
  ], tools: [{ name: "read" }] };
  const before = JSON.stringify(payload);
  capture.request(payload); capture.endObservation(generation);
  await capture.finish(); root.end();
  const spans = exporter.getFinishedSpans().filter(span => span.spanContext().traceId === root.otelSpan.spanContext().traceId);
  assert.ok(!spans.some(span => ["Evidence storage", "Skill read", "Skill request evidence", "File operation evidence"].includes(span.name)));
  const recorded = spans.find(span => span.name === "LLM Call")!;
  assert.deepEqual(JSON.parse(String(recorded.attributes["langfuse.observation.input"])), redact(payload.messages, ["private-model-credential"]));
  assert.equal(JSON.stringify(payload), before);
  const matches = JSON.parse(String(recorded.attributes["langfuse.observation.metadata.skill_context"]));
  assert.equal(matches[0].returned_text_present, true);
  assert.equal(matches[0].read_evidence.tool_call_id, "skill-id");
  const evidence = JSON.parse(String(recorded.attributes["langfuse.observation.metadata.request_evidence"]));
  assert.equal(evidence.status, "saved");
  assert.deepEqual(JSON.parse(await readFile(join(directory, `${evidence.sha256}.json`), "utf8")), redact(payload, ["private-model-credential"]));
});

test("artifact snapshots distinguish missing files and unsupported binary content", async () => {
  const directory = await mkdtemp(join(tmpdir(), "pi-artifact-"));
  const capture = new ObservationRecorder({
    conversationId: "artifacts", directory, secrets: [], snapshot: {},
    readFile: async (path) => {
      if (path.endsWith("missing")) {
        throw Object.assign(new Error("missing"), { code: "ENOENT" });
      }
      return Buffer.from([0xff, 0x00]);
    },
  });
  const root = startObservation("artifacts");
  capture.begin("run"); capture.attach(root);
  await capture.captureFile("public_data/missing", "final", "one");
  await capture.captureFile("public_data/binary", "final", "two");
  await capture.finish(); root.end();
  const saved = await Promise.all((await readdir(directory)).map(p => readFile(join(directory, p), "utf8")));
  assert.ok(saved.some(text => text.includes('"exists":false')));
  assert.ok(saved.some(text => text.includes('"content_omitted":"unsupported_binary_or_partial_utf8"')));
  assert.ok(saved.some(text => text.includes('"gap_reasons":["artifact_content_unsupported"]')));
});

test("EchoMind labels distinguish stages, handoffs and Eval recovery without including free text", () => {
  const cases = [
    ["baseline_analysis", "init", "Init", "Baseline Report"], ["dataset_analysis", "dataset", "Dataset", "Data Quality Report"],
    ["train_analysis", "train", "Train", "Training Report"], ["evaluation_analysis", "eval", "Eval", "Evaluation Report"],
  ];
  for (const [role, stage_kind, stage, report] of cases) {
    assert.deepEqual(reportLabel(role, "private-id"), { stage_kind, name: `${stage} · ${report}` });
    for (const [kind, action] of [["project_start", "Start Task"], ["project_continue", "Continue Task"],
      ["report_handoff", "Report Interpretation"], ["workflow_run", "Completion Callback"]]) {
      const details = { kind, stage_kind, status: "succeeded", task_id: "secret" };
      assert.equal(turnLabel("manager", details).name, `${stage} · ${action}`);
    }
  }
  assert.equal(reportLabel("checkpoint_summary", "train").name, "Eval · Checkpoint Comparison");
  assert.equal(turnLabel("manager", {kind: "preparation_eval_failure"}).stage_kind, "init");
  assert.equal(turnLabel("manager", {kind: "evaluation_failure"}).stage_kind, "eval");
  assert.equal(turnLabel("manager", {kind: "preparation_review"}).stage_kind, "preparation");
  assert.equal(turnLabel("manager", {stage_kind: "train"}, true).name, "Train · Resume Interrupted Turn");
  assert.equal(turnLabel("chat", undefined).stage_kind, "chat");
  assert.equal(reportLabel("__proto__", "secret").name, "Experiment · Stage Report");
  assert.equal(turnLabel("manager", {kind: "secret", stage_kind: "__proto__"}).name, "Project · Task Notification");
});

test("EchoMind workflow actions are bounded and report their own stage", async () => {
  const { toolLabel, generationLabel } = await import("../src/observability/echomind-names.js");
  const cases = [
    ["terminal", {command: "from x import submit_validated_workflow; submit_validated_workflow(secret)"}, "Preparation · Submit Platform Workflow"],
    ["terminal", {command: "python public_data/private/submit_init.py"}, "Init · Submit Platform Workflow"],
    ["terminal", {command: "python -m pyromind_common.platform.dataset_scan folder --preview"}, "Dataset · Preview Dataset Manifests"],
    ["terminal", {command: "print(preview_jsonl_schemas(root, files))"}, "Dataset · Preview Dataset Manifests"],
    ["terminal", {command: "inspect_training_model('/workspace/private/init/base')"}, "Train · Inspect Base Model Weights"],
    ["terminal", {command: "audit_image_splits(private_arguments)"}, "Dataset · Audit Data Splits"],
    ["terminal", {command: "python -m pyromind_common.platform.dataset_scan t --validation v"}, "Dataset · Audit Data Splits"],
    ["grep", {path:".agents/skills", pattern:"secret"}, "Preparation · Search Skill Guides"],
    ["ls", {path:".agents/skills/"}, "Preparation · List Skill Files"],
    ["find", {path:"knowledge/nodes"}, "Preparation · Discover Workflow Nodes"],
    ["read", {path:"knowledge/nodes/LoraConfigBuilderNode/LoraConfigBuilderNode.md"}, "Preparation · Read LoRA Configuration Schema"],
    ["read", {path:"knowledge/nodes/secret/a.md"}, "Preparation · Read Workflow Node Schema"],
    ["read", {path:".agents/skills/training-resource-config/references/decision-rules.md"}, "Preparation · Read Resource Selection Rules"],
    ["read", {path:".agents/skills/inference-evaluation/references/rubric-authoring.md"}, "Preparation · Read Scoring Rules"],
    ["read", {path:".agents/skills/model-evaluation-preparation/references/reward-review.md"}, "Reward · Load Scoring Guidance"],
    ["read", {path:"/workspace/.agents/skills/inference-evaluation/references/reward-rescoring.md"}, "Reward · Load Scoring Guidance"],
    ["read", {path:".agents/skills/model-evaluation-preparation/scripts/review_cards.py"}, "Reward · Load Scoring Guidance"],
    ["read", {path:"public_data/private/reward-review.md"}, "Preparation · Read Reference"],
    ["read", {path:"public_data/init/runs/private/evaluation_config.json"}, "Init · Read Inference Configuration"],
    ["read", {path:"public_data/init/runs/private/report.json"}, "Init · Read Baseline Report"],
    ["read", {path:"public_data/init/runs/private/predictions.jsonl"}, "Init · Inspect Baseline Predictions"],
    ["ask_user", {questions:[{id:"task_base_model"}]}, "Preparation · Select Base Model"],
    ["set_preparation_plan", {}, "Plan · Save Training Plan"],
    ["sdk_query", {operation:"get_node_info"}, "Preparation · Inspect Workflow Nodes"],
    ["sdk_query", {operation:"iteration_baseline"}, "Reward · Check Baseline Binding"],
    ["sdk_query", {operation:"checkpoint_status"}, "Eval · Check Checkpoint Progress"],
    ["terminal", {command:"stage_prediction_init(credential)"}, "Init · Build Evaluation Workflow"],
    ["terminal", {command:"submit_prediction_init(receipt, declaration)"}, "Init · Submit Platform Workflow"],
    ["get_available_gpu", {purpose:"eval"}, "Eval · Check GPU Availability"],
    ["get_available_gpu", {purpose:"evaluation"}, "Eval · Check GPU Availability"],
    ["run_checkpoint_eval", {operation:"watch"}, "Eval · Register Checkpoint Watch"],
    ["training_analysis", {}, "Train · Inspect Training Metrics"],
    ["training_analysis", {operation:"artifacts"}, "Train · Inspect Training Artifacts"],
    ["record_plan_task", {business_status:"pending"}, "Plan · Record Pending Task"],
    ["record_plan_task", {business_status:"completed"}, "Preparation · Record Task Completion"],
    ["terminal", {command:"cat public_data/workflowPLAN.json"}, "Plan · Read Task Ledger"],
    ["review_iteration_reward", {}, "Reward · Review Iteration Examples"],
    ["record_plan_task", {business_status:"waiting_platform"}, "Preparation · Register Platform Task"],
    ["__proto__", {path:"/private/SECRET"}, "Preparation · Run Project Tool"],
  ] as const;
  for (const [name, args, expected] of cases) {
    assert.equal(toolLabel("preparation", name, args).name, expected);
    assert.equal(generationLabel("preparation", [{type:"toolCall", name, arguments:args}]).name, expected+" Decision");
  }
  assert.equal(generationLabel("train", [], "error").name, "Train · Model Request Failure");
  assert.equal(generationLabel("chat", [], "stop").name, "Chat · Compose Response");
});


test("only recorded EchoMind tools mark their own product event, in either subscriber order", async () => {
  const directory = await mkdtemp(join(tmpdir(), "pi-observed-"));
  const capture = new ObservationRecorder({
    conversationId: "product", directory, snapshot: {}, secrets: [], echoMindProfile: "manager",
  });
  const root = startObservation("Train · Start Task");
  const name = "validate_workflow_dsl";
  capture.begin("r1"); capture.attach(root);
  for (const after of [true, false]) {
    const tool = root.startObservation(name, {}, { asType: "tool" });
    capture.toolStarted("id", tool, name);
    assert.equal(capture.takeRecordedToolName("other"), undefined);
    if (after) capture.toolEnded("id");
    assert.equal(capture.takeRecordedToolName("id"), name);
    if (!after) capture.toolEnded("id");
    assert.equal(capture.takeRecordedToolName("id"), undefined);
    tool.end();
    capture.toolStarted("closed", tool, name);
    assert.equal(capture.takeRecordedToolName("closed"), undefined);
  }
  const old = root.startObservation(name, {}, { asType: "tool" });
  capture.toolStarted("old", old, name);
  capture.begin("r2");
  assert.equal(capture.takeRecordedToolName("old"), undefined);
  old.end(); root.end();
});
test("workflow tool metrics retain counters without raw prompts, exit text or unrelated timings", () => {
  const counters = workflowToolMetrics("terminal", {}, {exitCode:1, password:"private"},
    "Workflow submission: platform_create completed in 2.7s\nWorkflow submission: training_data_validation failed after 8.2s\nprivate",true);
  assert.deepEqual(counters,{exit_code:1, platform_create_ms:2700,training_data_validation_ms:8200, failed_phase:"training_data_validation"});
  assert.deepEqual(workflowToolMetrics("ask_user", {questions:[{options:["private","B"]}]},
    {user_input:{status:"answered",answer:"private"}}, "",false),{question_count:1,option_count:2,answered:true});
  assert.deepEqual(workflowToolMetrics("validate_workflow_dsl", {}, {errors:["private"],warnings:[],valid:false}, "",false),
    {error_count:1,warning_count:0,valid:false});
  assert.deepEqual(workflowToolMetrics("run_checkpoint_eval", {operation:"watch",gpu_count:1},
    {managed:true}, "",false), {gpu_count:1,managed:true});
  assert.deepEqual(workflowToolMetrics("get_available_gpu", {wait_for_available:true},
    {gpu_probes:1}, "",false), {probe_count:1,wait_for_available:true});
  assert.deepEqual(workflowToolMetrics("set_preparation_plan", {plan:{tasks:[{},{}],stages:[{}]}},
    {revision:3,approval_required:true},"",false), {task_count:2,stage_count:1,revision:3,approval_required:true});
});
