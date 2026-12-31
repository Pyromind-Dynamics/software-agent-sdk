import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { randomBytes } from "node:crypto";
import { createServer, type ServerResponse } from "node:http";
import { createInterface } from "node:readline";
import test from "node:test";
import { deliverStage } from "../src/stage-delivery.js";
import { analyzeStage, stageModel, StageAnalysisStreamError } from "../src/stage-analysis.js";
import { fixture, frame, text } from "./fixtures/no-spin.js";

function toolBatch(response: ServerResponse, ...names: string[]) {
  response.writeHead(200, { "content-type": "text/event-stream" });
  frame(response, { role: "assistant", tool_calls: names.map((name, index) => ({
    index, id: `${name}-${index}`, type: "function",
    function: { name, arguments: JSON.stringify(name === "read_evidence"
      ? { path: "/workspace/metrics.json" }
      : { report: { schema_version: 1 } }) },
  })) });
  frame(response, {}, "tool_calls");
  response.end("data: [DONE]\n\n");
}

test("stage child reads evidence and submits with its own tool set", async t => {
  const calls: string[] = [];
  const { config, peer, requests } = await fixture(t, (body, response) => {
    assert.deepEqual(body.tools.map((v: any) => v.function.name).sort(),
      ["list_evidence", "read_evidence", "submit_report"]);
    assert.match(JSON.stringify(body.messages[0]), /Configuration proves architecture, not optimization steps/);
    const submission = body.tools.find((v: any) => v.function.name === "submit_report").function;
    const report = submission.parameters.properties.report;
    assert.equal(report.type, "object");
    assert.equal(report.additionalProperties, true);
    assert.equal(report.properties.checks.type, "object");
    assert.equal(report.properties.checks.maxProperties, 32);
    assert.equal((Object.values(report.properties.checks.patternProperties)[0] as { type: string }).type, "boolean");
    assert.equal(report.properties.findings.items.type, "string");
    if (calls.length === 0) return toolBatch(response, "read_evidence");
    if (calls.length === 1) return toolBatch(response, "submit_report", "read_evidence");
    return text(response, "Delivered");
  });
  peer.request = async (name) => {
    calls.push(name);
    return name === "submit_report" ? { accepted: true } : { text: "score=0.5" };
  };
  assert.deepEqual(await deliverStage({ model: config.model, role: "train_analysis", evidence: {} }, peer),
    { accepted: true, outcome: "completed" });
  assert.deepEqual(calls, ["read_evidence", "submit_report"]);
  assert.equal(requests.length, 2);
});

for (const scenario of [
  { name: "submits HTML together with its report", presentation: { html: "<html>Project view</html>", sdk_version: "rsi-html-v1", metrics: [] } },
  { name: "expands inline Train edits before validation", stage: "train",
    presentation: { html: { base: "reference", edits: [{ find: "trusted", replace: "revised" }] } },
    expected: { html: "revised reference" } },
  { name: "keeps the report when an inline edit cannot match", stage: "train",
    presentation: { html: { base: "reference", edits: [{ find: "absent", replace: "revised" }] } },
    expected: { html: "" } },
  { name: "finishes its report when the HTML draft is invalid", presentation: { html: 17 } },
  { name: "finishes its report when no HTML draft is submitted", presentation: undefined },
]) {
  test(`stage child ${scenario.name}`, async t => {
    const calls: string[] = [];
    const { config, peer, requests } = await fixture(t, (body, response) => {
      assert.deepEqual(body.tools.map((tool: any) => tool.function.name).sort(),
        ["list_evidence", "read_evidence", "submit_report"]);
      assert.match(body.messages[0].content, /same Stage Report turn/);
      const submission = body.tools.find((tool: any) => tool.function.name === "submit_report").function;
      assert.ok(!submission.parameters.required.includes("presentation"));
      if (calls.length === 0) return toolBatch(response, "read_evidence");
      response.writeHead(200, { "content-type": "text/event-stream" });
      const args = { report: { schema_version: 1 }, ...(scenario.presentation !== undefined
        ? { presentation: scenario.presentation } : {}) };
      frame(response, { role: "assistant", tool_calls: [{ index: 0, id: "joint-report", type: "function",
        function: { name: "submit_report", arguments: JSON.stringify(args) },
      }] });
      frame(response, {}, "tool_calls");
      response.end("data: [DONE]\n\n");
    });
    peer.request = async (name, args) => {
      calls.push(name);
      if (name === "read_evidence") return { text: "verified evidence" };
      assert.deepEqual(args.report, { schema_version: 1 });
      assert.deepEqual(args.presentation, scenario.expected ?? scenario.presentation);
      return { accepted: true, presentation_error: scenario.presentation?.html === 17 ? "invalid_html" : null };
    };

    assert.deepEqual(await deliverStage({ model: config.model, role: scenario.stage ? "train_analysis" : "dataset_analysis", evidence: {
      presentation: { context: { stage_type: scenario.stage ?? "dataset" }, catalog: {}, references: { html: "trusted reference" } },
    } }, peer), { accepted: true, outcome: "completed" });
    assert.deepEqual(calls, ["read_evidence", "submit_report"]);
    assert.equal(requests.length, 2);
  });
}

test("stage child reminds an unfinished report once using the existing evidence", async t => {
  const calls: string[] = [];
  const { config, peer, requests } = await fixture(t, (body, response) => {
    if (requests.length === 1) return toolBatch(response, "read_evidence");
    if (requests.length === 2) return text(response, "The evidence is ready.");
    assert.equal(requests.length, 3);
    assert.match(body.messages.at(-1).content[0].text, /call submit_report now/);
    assert.ok(body.messages.some((message: { role: string, content: string }) =>
      message.role === "tool" && message.content.includes("score=0.5")));
    return toolBatch(response, "submit_report");
  });
  peer.request = async name => {
    calls.push(name);
    return name === "submit_report" ? { accepted: true } : { text: "score=0.5" };
  };

  assert.deepEqual(await deliverStage({ model: config.model, role: "train_analysis", evidence: {} }, peer),
    { accepted: true, outcome: "completed" });
  assert.deepEqual(calls, ["read_evidence", "submit_report"]);
  assert.equal(requests.length, 3);
});

test("stage child stops when its one submission reminder remains unfinished", async t => {
  const { config, peer, requests } = await fixture(t, (_body, response) => text(response, "Report pending."));
  peer.request = async () => assert.fail("No report tool was called");

  assert.deepEqual(await deliverStage({ model: config.model, role: "train_analysis", evidence: {} }, peer),
    { accepted: false, outcome: "error", errorCode: "delivery_incomplete" });
  assert.equal(requests.length, 2);
  assert.match(requests[1].messages.at(-1).content[0].text, /call submit_report now/);
});

for (const scenario of [
  { stop: "stop", errorCode: "delivery_incomplete", requests: 2 },
  { stop: "error", errorCode: "model_error", requests: 1 },
  { stop: "length", errorCode: "model_output_limit", requests: 1 },
]) {
  test(`delivery RPC preserves ${scenario.errorCode}`, async t => {
    const { config, requests } = await fixture(t, (_body, response) => {
      if (scenario.stop === "error") {
        response.writeHead(400, { "content-type": "application/json" });
        return response.end(JSON.stringify({ error: { message: "fixture provider failure", type: "invalid_request_error" } }));
      }
      response.writeHead(200, { "content-type": "text/event-stream" });
      frame(response, { role: "assistant", content: "Report unfinished." });
      frame(response, {}, scenario.stop);
      response.end("data: [DONE]\n\n");
    });
    const runner = spawn(process.execPath, ["dist/index.js"], {
      env: { ...process.env, LANGFUSE_TRACING_ENABLED: "false" },
    });
    t.after(() => runner.kill());
    const lines = createInterface({ input: runner.stdout })[Symbol.asyncIterator]();
    runner.stdin.write(JSON.stringify({ protocolVersion: 2, type: "request", method: "start", requestId: "delivery",
      params: { mode: "stage_delivery", role: "dataset_analysis", conversation_id: "delivery-rpc-test",
        model: config.model, evidence: {} },
    }) + "\n");
    const line = await lines.next();
    assert.equal(line.done, false);
    assert.deepEqual(JSON.parse(line.value), {
      protocolVersion: 2, type: "response", requestId: "delivery",
      result: { accepted: false, outcome: "error", errorCode: scenario.errorCode },
    });
    assert.equal(requests.length, scenario.requests);
    runner.stdin.end();
    await lines.return?.();
  });
}

for (const scenario of [
  { name: "allows a corrected report", limit: 2, accepted: true, errors: ["metrics", null] },
  { name: "stops after three identical rejections", limit: 3, accepted: false, errors: ["metrics"] },
  { name: "stops after five different rejections", limit: 5, accepted: false,
    errors: ["metrics", "summary", "metrics", "summary", "metrics"] },
]) {
  test(`stage child ${scenario.name}`, async t => {
    let submissions = 0;
    const { config, peer, requests } = await fixture(t, (_body, response) => {
      if (submissions > scenario.limit) return text(response, "Unexpected continuation");
      return toolBatch(response, "submit_report");
    });
    peer.request = async () => {
      const field = scenario.errors[submissions % scenario.errors.length];
      submissions++;
      return field === null ? { accepted: true } : { error: "invalid_report", field };
    };
    assert.deepEqual(
      await deliverStage({ model: config.model, role: "evaluation_analysis", evidence: {} }, peer),
      scenario.accepted ? { accepted: true, outcome: "completed" }
        : { accepted: false, outcome: "error", errorCode: "invalid_report" },
    );
    assert.equal(submissions, scenario.limit);
    assert.equal(requests.length, scenario.limit);
  });
}

test("stage child stops before another tool when the host supersedes delivery", async t => {
  const calls: string[] = [];
  const { config, peer, requests } = await fixture(t, (_body, response) => {
    if (calls.length > 0) return text(response, "Unexpected continuation");
    return toolBatch(response, "read_evidence", "submit_report");
  });
  peer.request = async name => {
    calls.push(name);
    return { error: "delivery_superseded" };
  };
  assert.deepEqual(
    await deliverStage({ model: config.model, role: "evaluation_analysis", evidence: {} }, peer),
    { accepted: false, outcome: "superseded", errorCode: "delivery_superseded" },
  );
  assert.deepEqual(calls, ["read_evidence"]);
  assert.equal(requests.length, 1);
});

test("expired upload authorization ends delivery without another model turn", async t => {
  const { config, peer, requests } = await fixture(t, (_body, response) => {
    return toolBatch(response, "submit_report");
  });
  let submissions = 0;
  peer.request = async () => {
    submissions++;
    return { error: "credentials_required" };
  };
  assert.deepEqual(
    await deliverStage({ model: config.model, role: "evaluation_analysis", evidence: {} }, peer),
    { accepted: false, outcome: "error", errorCode: "credentials_required" },
  );
  assert.equal(submissions, 1);
  assert.equal(requests.length, 1);
});

test("a model failure after a report rejection becomes the delivery terminal cause", async t => {
  let submissions = 0;
  const { config, peer, requests } = await fixture(t, (_body, response) => {
    if (submissions === 0) return toolBatch(response, "submit_report");
    response.writeHead(400, { "content-type": "application/json" });
    response.end(JSON.stringify({ error: { message: "fixture provider failure", type: "invalid_request_error" } }));
  });
  peer.request = async () => {
    submissions++;
    return { error: "missing_output", field: "checkpoint" };
  };
  assert.deepEqual(
    await deliverStage({ model: config.model, role: "train_analysis", evidence: {} }, peer),
    { accepted: false, outcome: "error", errorCode: "model_error" },
  );
  assert.equal(submissions, 1);
  assert.equal(requests.length, 2);
});

test("stage failures log provider diagnostics without the model credential", async t => {
  const logs: unknown[][] = [];
  t.mock.method(console, "error", (...args: unknown[]) => logs.push(args));
  const { config, peer } = await fixture(t, (_body, response) => {
    response.writeHead(400, { "content-type": "application/json" });
    response.end(JSON.stringify({ error: { message: "provider rejected private-fixture-credential" } }));
  });
  const model = { ...(config.model as object), api_key: "private-fixture-credential" };
  assert.deepEqual(await deliverStage({ model, role: "train_analysis", evidence: {} }, peer),
    { accepted: false, outcome: "error", errorCode: "model_error" });
  const logged = JSON.stringify(logs);
  assert.match(logged, /provider rejected/);
  assert.match(logged, /REDACTED/);
  assert.doesNotMatch(logged, /private-fixture-credential/);
});

for (const nested of [false, true]) test(
  `stage runners share one ${nested ? "workflow" : "report"} and keep retries inside their phase`, async t => {
  const parentId = randomBytes(8).toString("hex");
  const workflowName = "Dataset · Data Preparation";
  const batches: string[] = [];
  let analysisCollectorResponded = false;
  const collector = createServer(async (request, response) => {
    assert.equal(request.url, "/api/public/otel/v1/traces");
    let body = "";
    for await (const chunk of request) body += chunk;
    batches.push(body);
    const reply = () => response.writeHead(200, { "content-type": "application/json" }).end("{}");
    if (body.includes('"name":"Dataset · Report Analysis Attempt"')) {
      setTimeout(() => {
        analysisCollectorResponded = true;
        reply();
      }, 3500);
    } else {
      reply();
    }
  });
  await new Promise<void>(resolve => collector.listen(0, "127.0.0.1", resolve));
  t.after(() => { collector.closeAllConnections(); collector.close(); });
  const address = collector.address() as { port: number };
  const modelSecret = "CREDENTIAL_stage_report_test";
  const { config } = await fixture(t, (body, response) => {
    response.setHeader("x-request-id", "stage-test-request, upstream-test-request");
    response.setHeader("x-client-request-id", "stage-test-client");
    if (!body.tools?.length) return text(response, '{"summary":"Ready","findings":[]}');
    const priorTools = body.messages.filter((message: { role: string }) => message.role === "tool").length;
    const call = priorTools === 0
      ? { name: "read_evidence", arguments: '{"path":"/workspace/metrics.json","offset":24}' }
      : { name: "submit_report", arguments: '{"report":{"schema_version":1,"summary":"Verified metrics"},"outputs":{}}' };
    response.writeHead(200, { "content-type": "text/event-stream" });
    frame(response, { role: "assistant", tool_calls: [{ index: 0, id: `delivery-${priorTools}`, type: "function",
      function: call }] });
    frame(response, {}, "tool_calls");
    response.end("data: [DONE]\n\n");
  });
  const evidence = { project_id: "stage-project", plan_sequence: 1, stage_id: "data", job_id: "stage-job",
    text: `bound stage evidence ${modelSecret}`, authorization: "separate-test-authorization" };
  const traceId = randomBytes(16).toString("hex");
  const reportId = randomBytes(8).toString("hex");
  const timings = {
    Analysis: { name: "Analysis", role: "dataset_analysis", span_id: randomBytes(8).toString("hex"), start_ms: Infinity, end_ms: 0, runners: [] as object[], steps: [] as object[], outcomes: [{ job_id: "analysis-job", outcome: "completed" }] },
    Delivery: { name: "Delivery", role: "dataset_analysis", span_id: randomBytes(8).toString("hex"), start_ms: Infinity, end_ms: 0, runners: [] as object[], steps: [] as object[], outcomes: [{ job_id: "delivery-job", outcome: "completed" }] },
  };
  const evidenceKey = "stage-observation-evidence-version";
  function runRunner() {
    const runner = spawn(process.execPath, ["dist/index.js"], { env: { ...process.env,
      LANGFUSE_PUBLIC_KEY: "pk-lf-stage-test", LANGFUSE_SECRET_KEY: "sk-lf-stage-test",
      LANGFUSE_BASE_URL: `http://127.0.0.1:${address.port}`, LANGFUSE_TRACING_ENABLED: "true",
    } });
    t.after(() => runner.kill());
    return runner;
  }
  async function runStage(mode: "stage_delivery" | "stage_analysis", blockEvidence = false) {
    const runner = runRunner();
    const phase = mode === "stage_delivery" ? timings.Delivery : timings.Analysis;
    const lines = createInterface({ input: runner.stdout });
    let submissions = 0;
    let attemptSpanId: string | undefined;
    const analysis = mode === "stage_analysis";
    const attemptId = randomBytes(8).toString("hex");
    runner.stdin.write(JSON.stringify({ protocolVersion: 2, type: "request", method: "start", requestId: "stage",
      params: { mode, role: phase.role, conversation_id: "stage-observation-test", model: { ...config.model, api_key: modelSecret },
        stage_observation_grouped: true, runner_attempt_id: attemptId, report_evidence_key: evidenceKey, evidence },
    }) + "\n");
    for await (const line of lines) {
      const frame = JSON.parse(line);
      if (frame.type === "request") {
        assert.ok(["read_evidence", "submit_report", "stage.observation.begin", "stage.observation.end", "stage.observation.export"].includes(frame.method));
        let result = {};
        if (frame.method === "stage.observation.begin") {
          phase.start_ms = Math.min(phase.start_ms, Date.now());
          result = { traceId, spanId: phase.span_id, ...(nested ? { traceName: workflowName } : {}) };
        } else if (frame.method === "stage.observation.end") {
          assert.equal(frame.params.outcome, "completed");
          assert.match(frame.params.attempt_span_id, /^[0-9a-f]{16}$/);
          assert.equal(frame.params.model_call_count, analysis ? 1 : 3);
          assert.equal(frame.params.tool_call_count, analysis ? 0 : 3);
          attemptSpanId = frame.params.attempt_span_id;
          phase.end_ms = Math.max(phase.end_ms, Date.now());
        } else if (frame.method === "stage.observation.export") {
          assert.deepEqual(frame.params, { status: analysis ? "budget_exceeded" : "flushed" });
        } else if (frame.method === "read_evidence") {
          result = blockEvidence ? {
            error: "Path outside the current task evidence.",
            _stage_observation: { error_code: "evidence_path_out_of_scope", bytes_read: 0, storage_request_count: 0, cache_hit: false },
          } : { text: `verified source rows ${modelSecret}`, next_offset: null, _stage_observation: {
            bytes_read: 36, storage_request_count: 1, cache_hit: false,
          } };
        } else {
          result = ++submissions === 1 ? { error: "invalid_report", field: "files" } : { accepted: true };
        }
        runner.stdin.write(JSON.stringify({ protocolVersion: 2, type: "response", requestId: frame.requestId,
          result,
        }) + "\n");
      } else {
        assert.equal(frame.error, undefined);
        if (frame.requestId === "drain") {
          assert.deepEqual(frame.result, { status: "flushed" });
          assert.equal(analysisCollectorResponded, true);
          break;
        }
        assert.deepEqual(frame.result, mode === "stage_delivery" ? { accepted: true, outcome: "completed" } : { summary: "Ready", findings: [] });
        if (analysis) {
          assert.equal(analysisCollectorResponded, false);
          runner.stdin.write(JSON.stringify({ protocolVersion: 2, type: "request", method: "stage.observation.drain",
            requestId: "drain", params: {} }) + "\n");
          continue;
        }
        break;
      }
    }
    runner.stdin.end();
    assert.ok(attemptSpanId);
    return { attemptId, attemptSpanId };
  }
  const [, analysisRun] = await Promise.all([runStage("stage_delivery"), runStage("stage_analysis"), runStage("stage_delivery", true)]);
  timings.Analysis.runners.push({
    start_ms: timings.Analysis.start_ms, ready_ms: timings.Analysis.start_ms,
    end_ms: timings.Analysis.end_ms, runner_attempt_id: analysisRun.attemptId, attempt_span_id: analysisRun.attemptSpanId,
    model_call_count: 1, tool_call_count: 0, export_result: "budget_exceeded", background_export_status: "flushed",
    background_export_wait_ms: 500, background_cleanup_ms: 2, outcome: "completed",
  });
  const host = timings.Delivery;
  host.start_ms = Math.min(host.start_ms, timings.Analysis.start_ms) - 10;
  host.runners.push({
    start_ms: host.start_ms, end_ms: host.end_ms, ready_ms: host.start_ms + 1,
    outcome: "completed", export_result: "flushed", export_wait_ms: 5, evidence_key: evidenceKey,
    observation_done_ms: host.start_ms + 2, response_ms: host.start_ms + 7,
    cleanup_start_ms: host.start_ms + 7, execute_duration_ms: 1,
    cleanup_duration_ms: host.end_ms - host.start_ms - 7,
    runner_attempt_id: "started-runner",
  }, {
    start_ms: host.start_ms, end_ms: host.end_ms, startup_end_ms: host.end_ms - 1,
    outcome: "error", timeout_source: "runner_deadline", evidence_key: evidenceKey,
    runner_attempt_id: "unready-runner",
  });
  for (const phase of Object.values(timings)) {
    const names = phase.name === "Delivery"
      ? ["delivery.queue_wait", "delivery.prepare_evidence", "delivery.register_artifacts", "delivery.publish_artifacts"]
      : ["analysis.recheck", "analysis.plan_lock_wait", "analysis.stage_ready", "analysis.queue_wait", "analysis.prepare_evidence", "analysis.persist_result", "checkpoint.claim", "checkpoint.retry_wait", "checkpoint.publish"];
    for (const name of names) phase.steps.push({
      name, start_ms: phase.start_ms, end_ms: phase.start_ms + 1,
      duration_ms: 1, output: { outcome: "completed",
        ...(name === "analysis.stage_ready" ? { upstream_run_ids: ["upstream", "other-upstream"] } : {}) },
      ...(name === "delivery.publish_artifacts" ? { run_id: "upstream" } : {}),
      job_id: `${phase.name.toLowerCase()}-job`,
      parent: name === "analysis.plan_lock_wait" ? "analysis.recheck" : undefined,
    });
  }
  host.steps.push({
    name: "delivery.publish_artifacts", run_id: "other-upstream", job_id: "other-delivery-job",
    start_ms: host.start_ms + 4, end_ms: host.start_ms + 5,
    duration_ms: 1, output: { outcome: "completed" },
  });
  const exporter = runRunner();
  const results = createInterface({ input: exporter.stdout })[Symbol.asyncIterator]();
  exporter.stdin.end(JSON.stringify({ protocolVersion: 2, type: "request", method: "start", requestId: "report",
    params: { mode: "stage_report_observations", ...evidence, conversation_id: "stage-observation-test",
      trace_id: traceId, span_id: reportId, phases: Object.values(timings),
      ...(nested ? { parent_span_id: parentId, trace_name: workflowName } : {}) },
  }) + "\n");
  assert.deepEqual(JSON.parse((await results.next()).value), {
    protocolVersion: 2, type: "response", requestId: "report", result: { flushed: true },
  });
  await results.return?.();
  const spans = batches.flatMap(body => JSON.parse(body).resourceSpans.flatMap((resource: any) =>
    resource.scopeSpans.flatMap((scope: any) => scope.spans)));
  const reportRoots = spans.filter(span => !span.parentSpanId);
  assert.deepEqual(reportRoots.map(span => span.name), nested ? [] : ["Dataset · Data Quality Report"]);
  const [report] = spans.filter(span => span.name === "Dataset · Data Quality Report");
  assert.equal(report.spanId, reportId);
  assert.equal(report.traceId, traceId);
  if (nested) {
    assert.equal(report.parentSpanId, parentId);
    assert.equal(spans.filter(span => span.parentSpanId === parentId).length, 1);
  }
  const attribute = (span: any, key: string) =>
    span.attributes.find((entry: any) => entry.key === key)?.value;
  for (const span of spans) {
    if (attribute(span, "langfuse.observation.type")?.stringValue === "tool") {
      assert.equal(span.name, attribute(span, "langfuse.observation.metadata.tool_name")?.stringValue);
      assert.match(attribute(span, "langfuse.observation.metadata.action")?.stringValue, /^Dataset · /);
    } else {
      assert.match(span.name, /^Dataset · [A-Z][A-Za-z ]+$/);
    }
    assert.equal(attribute(span, "langfuse.trace.name")?.stringValue, nested ? workflowName : report.name);
    assert.equal(attribute(span, "langfuse.trace.metadata.stage_kind")?.stringValue, nested ? undefined : "dataset");
    if (nested) {
      assert.equal(attribute(span, "langfuse.trace.input"), undefined);
      assert.equal(attribute(span, "langfuse.trace.output"), undefined);
    }
  }
  const io = (span: any, key: "input" | "output") => {
    const attr = span.attributes.find((entry: any) => entry.key === `langfuse.observation.${key}`);
    assert.ok(attr?.value?.stringValue, `${span.name} ${key}`);
    return JSON.parse(attr.value.stringValue);
  };
  const millis = (nanos: string) => Number(BigInt(nanos) / 1_000_000n);
  assert.equal(millis(report.startTimeUnixNano), Math.min(...Object.values(timings).map(phase => phase.start_ms)));
  assert.equal(millis(report.endTimeUnixNano), Math.max(...Object.values(timings).map(phase => phase.end_ms)));
  assert.deepEqual(io(report, "output").phase_observation_types, ["Analysis", "Delivery"]);
  assert.equal(io(report, "output").outcome, "completed");
  for (const key of ["input", "output"] as const) {
    if (!nested) assert.deepEqual(JSON.parse(attribute(report, "langfuse.trace." + key).stringValue), io(report, key));
  }
  assert.equal(io(report, "output").sampled_job_count, 2);
  assert.equal(io(report, "output").timing_dropped_count, 0);
  assert.equal(io(report, "output").handoff_linked_count, 1);
  assert.equal(io(report, "output").attempt_expected_count, 2);
  assert.equal(io(report, "output").attempt_capture_missing_count, 1);
  assert.equal(io(report, "output").attempt_export_unconfirmed_count, 1);
  assert.equal(io(report, "output").attempt_background_flushed_count, 1);
  const linked = spans.filter(span => span.parentSpanId === report.spanId &&
    ["Dataset · Wait for Analysis Prerequisites", "Dataset · Analysis Handoff Wait"].includes(span.name));
  assert.equal(linked.length, 2);
  assert.deepEqual(io(linked[0], "input").upstream_run_ids, ["upstream", "other-upstream"]);
  assert.equal(io(linked.find(span => span.name === "Dataset · Wait for Analysis Prerequisites"), "output").duration_ms, 4);
  assert.equal(io(report, "input").timing_scope, "business");
  const phases = spans.filter(span => span.parentSpanId === report.spanId && ["Dataset · Report Analysis", "Dataset · Report Delivery"].includes(span.name));
  assert.deepEqual(phases.map(span => span.name).sort(), ["Dataset · Report Analysis", "Dataset · Report Delivery"]);
  for (const phase of phases) {
    assert.ok(millis(phase.endTimeUnixNano) > millis(phase.startTimeUnixNano));
    assert.equal(io(phase, "input").role, "dataset_analysis");
    assert.equal(io(phase, "output").attempt_observation, `${phase.name} Attempt`);
    const runner = phase.name.replace("Report ", "") + " Runner";
    const hostSpans = spans.filter(span => span.parentSpanId === phase.spanId && span.name === runner);
    assert.equal(hostSpans.length, phase.name === "Dataset · Report Delivery" ? 2 : 1);
    for (const hostSpan of hostSpans) {
      const startup = spans.find(span => span.parentSpanId === hostSpan.spanId && span.name === runner + " Startup");
      assert.ok(startup);
      const runnerId = io(hostSpan, "input").runner_attempt_id;
      assert.equal(io(startup, "input").runner_attempt_id, runnerId);
      if (runnerId === "unready-runner") {
        assert.equal(io(hostSpan, "output").timeout_source, "runner_deadline");
        assert.equal(io(startup, "output").outcome, "handshake_missing");
      } else if (runnerId === analysisRun.attemptId) {
        assert.equal(io(hostSpan, "output").export_status, "budget_exceeded");
        assert.equal(io(hostSpan, "output").background_export_status, "flushed");
        assert.equal(io(hostSpan, "output").attempt_span_id, analysisRun.attemptSpanId);
        assert.equal(io(hostSpan, "output").model_call_count, 1);
      } else {
        assert.equal(io(hostSpan, "output").export_status, "flushed");
        assert.equal(io(startup, "output").outcome, "ready");
        const segments = spans.filter(span => span.parentSpanId === hostSpan.spanId);
        assert.deepEqual(segments.map(span => span.name).sort(),
          ["Dataset · Delivery Runner Cleanup", "Dataset · Delivery Runner Execution", "Dataset · Delivery Runner Startup", "Dataset · Delivery Trace Export Wait"]);
        assert.equal(io(segments.find(span => span.name === "Dataset · Delivery Trace Export Wait"), "output").duration_ms, 5);
      }
    }
    const attempts = spans.filter(span => span.parentSpanId === phase.spanId && span.name.endsWith(" Attempt"));
    assert.equal(attempts.length, phase.name === "Dataset · Report Delivery" ? 2 : 1);
    for (const attempt of attempts) {
      assert.ok(millis(attempt.startTimeUnixNano) >= millis(phase.startTimeUnixNano));
      assert.ok(millis(attempt.endTimeUnixNano) <= millis(phase.endTimeUnixNano));
      assert.equal(attempt.name, `${phase.name} Attempt`);
      const children = spans.filter(span => span.parentSpanId === attempt.spanId);
      const generations = children.filter(span => span.name === (phase.name === "Dataset · Report Delivery" ? "Dataset · Draft Report" : "Dataset · Analyze Results"));
      const tools = children.filter(span => attribute(span, "langfuse.observation.type")?.stringValue === "tool");
      assert.equal(generations.length, phase.name === "Dataset · Report Delivery" ? 3 : 1);
      assert.equal(tools.length, phase.name === "Dataset · Report Delivery" ? 3 : 0);
      for (const generation of generations) {
        assert.ok(io(generation, "input").messages.length);
        assert.ok(attribute(generation, "langfuse.observation.completion_start_time"), phase.name);
        assert.ok(attribute(generation, "langfuse.observation.metadata.first_response_ms"));
        assert.ok(attribute(generation, "langfuse.observation.metadata.deadline_ms"));
        assert.equal(attribute(generation, "langfuse.observation.metadata.provider_request_id")?.stringValue,
          "stage-test-request");
        assert.equal(attribute(generation, "langfuse.observation.metadata.provider_client_request_id")?.stringValue,
          "stage-test-client");
        assert.ok(attribute(generation, "langfuse.observation.metadata.response_headers_ms"));
        if (phase.name === "Dataset · Report Analysis") {
          assert.ok(attribute(generation, "langfuse.observation.metadata.first_text_delta_ms"));
        }
      }
      assert.equal(attribute(attempt, "langfuse.observation.metadata.evidence_key").stringValue, evidenceKey);
      assert.equal(io(attempt, "input").evidence.project_id, "stage-project");
      if (phase.name === "Dataset · Report Delivery") {
        const read = tools.find(span => span.name === "read_evidence");
        assert.equal(io(read, "input").offset, 24);
        const readOutput = io(read, "output");
        assert.equal(readOutput._stage_observation, undefined);
        const bytes = attribute(read, "langfuse.observation.metadata.bytes_read");
        if (readOutput.error) {
          assert.equal(readOutput.error, "Path outside the current task evidence.");
          assert.equal(attribute(read, "langfuse.observation.metadata.error_code").stringValue, "evidence_path_out_of_scope");
          assert.equal(Number(bytes.intValue ?? bytes.doubleValue ?? bytes.stringValue), 0);
        } else {
          assert.match(readOutput.text, /verified source rows/);
          assert.equal(Number(bytes.intValue ?? bytes.doubleValue ?? bytes.stringValue), 36);
        }
        const submissions = tools.filter(span => span.name === "submit_report");
        assert.equal(submissions.length, 2);
        assert.ok(submissions.every(span => io(span, "input").report.summary === "Verified metrics"));
        assert.ok(submissions.some(span => io(span, "output").field === "files"));
        assert.ok(submissions.some(span => io(span, "output").accepted === true));
        assert.ok(generations.some(span => io(span, "output").content.some(
          (part: any) => part.name === "read_evidence" && part.arguments.offset === 24,
        )));
        assert.equal(io(attempt, "output").accepted, true);
      } else {
        assert.match(io(generations[0], "output").content[0].text, /Ready/);
        assert.equal(io(attempt, "output").summary, "Ready");
      }
    }
  }
  const recheck = spans.find(span => span.name === "Dataset · Recheck Analysis Readiness");
  const lock = spans.find(span => span.name === "Dataset · Wait for Plan Lock");
  assert.equal(lock.parentSpanId, recheck.spanId);
  const byId = new Map(spans.map(span => [span.spanId, span]));
  for (const span of spans) {
    const parent = byId.get(span.parentSpanId);
    if (!parent) continue;
    assert.ok(BigInt(parent.startTimeUnixNano) <= BigInt(span.startTimeUnixNano), span.name);
    assert.ok(BigInt(span.endTimeUnixNano) <= BigInt(parent.endTimeUnixNano), span.name);
  }
  for (const phase of Object.values(timings)) {
    for (const step of phase.steps as { name: string }[]) {
      const span = spans.find(span => attribute(span, "langfuse.observation.metadata.step_name")?.stringValue === step.name);
      assert.equal(io(span, "output").duration_ms, 1);
    }
  }
  assert.ok(spans.every(span => span.traceId === report.traceId));
  const exported = batches.join("\n");
  for (const expected of ["stage-observation-test", "stage-project", "stage-job", "dataset_analysis"]) {
    assert.ok(exported.includes(expected), expected);
  }
  assert.match(exported, /bound stage evidence/);
  assert.ok(!exported.includes(modelSecret));
  assert.ok(!exported.includes("separate-test-authorization"));

  const evaluation = "Eval · Evaluation Workflow";
  if (nested) {
    const draft = runRunner();
    const events = createInterface({ input: draft.stdout })[Symbol.asyncIterator]();
    const { start_ms, end_ms } = host;
    draft.stdin.end(JSON.stringify({ protocolVersion: 2, type: "request", method: "start", requestId: "draft",
      params: { mode: "stage_report_observations", ...evidence, conversation_id: "stage-observation-test",
        trace_id: randomBytes(16).toString("hex"), span_id: randomBytes(8).toString("hex"),
        parent_span_id: parentId, trace_name: evaluation,
        phases: [{ name: "Analysis", role: "checkpoint_summary", span_id: randomBytes(8).toString("hex"),
          start_ms, end_ms, runners: [], outcomes: [{ outcome: "completed" }], steps: [
            { name: "checkpoint.draft", start_ms, end_ms, output: { outcome: "drafted", candidate_count: 4 } },
          ] }],
      },
    }) + "\n");
    assert.equal(JSON.parse((await events.next()).value).result.flushed, true);
    await events.return?.();
    const draftSpans = batches.flatMap(body => JSON.parse(body).resourceSpans.flatMap((resource: any) =>
      resource.scopeSpans.flatMap((scope: any) => scope.spans)));
    const draftRoot = draftSpans.find(span => span.name === "Eval · Checkpoint Comparison Draft");
    assert.equal(draftRoot.parentSpanId, parentId);
    assert.equal(io(draftRoot, "output").selected_step, undefined);
    assert.equal(io(draftRoot, "output").report_type, "checkpoint_draft");
    const analysis = draftSpans.find(span => span.name === "Eval · Draft Checkpoint Analysis");
    assert.equal(io(analysis, "output").candidate_count, 4);
  }
  const comparison = runRunner();
  const lines = createInterface({ input: comparison.stdout })[Symbol.asyncIterator]();
  const selected = { selected_step: 396, candidate_count: 6, failed_step_count: 0, draft_used: true };
  const { start_ms, end_ms } = host;
  comparison.stdin.end(JSON.stringify({ protocolVersion: 2, type: "request", method: "start", requestId: "compare",
    params: { mode: "stage_report_observations", ...evidence, conversation_id: "stage-observation-test",
      trace_id: randomBytes(16).toString("hex"), span_id: randomBytes(8).toString("hex"),
      ...(nested ? { parent_span_id: parentId, trace_name: evaluation } : {}),
      phases: [{ name: "Analysis", role: "checkpoint_summary", span_id: randomBytes(8).toString("hex"),
        start_ms, end_ms, runners: [], outcomes: [{ outcome: "completed" }], steps: [
          { name: "checkpoint.publish", start_ms, end_ms, output: { outcome: "completed", ...selected } },
        ] }],
    },
  }) + "\n");
  assert.equal(JSON.parse((await lines.next()).value).result.flushed, true);
  await lines.return?.();
  const root = batches.flatMap(body => JSON.parse(body).resourceSpans.flatMap((resource: any) =>
    resource.scopeSpans.flatMap((scope: any) => scope.spans))).find(span => span.name === "Eval · Checkpoint Comparison");
  for (const [key, value] of Object.entries(selected)) {
    assert.equal(io(root, "output")[key], value);
    if (nested) {
      assert.equal(root.parentSpanId, parentId);
      assert.equal(attribute(root, "langfuse.trace.name").stringValue, evaluation);
      assert.equal(attribute(root, "langfuse.trace.output"), undefined);
    } else {
      assert.equal(JSON.parse(attribute(root, "langfuse.trace.output").stringValue)[key], value);
    }
    assert.equal(io(report, "output")[key], undefined);
  }
});

test("train analysis separates observed, preparing and ready checkpoints before Eval selection", async t => {
  const { config } = await fixture(t, (_body, response) => text(response, ""));
  const { instruction } = await stageModel({ model: config.model, role: "train_analysis" });
  assert.match(instruction, /submission_to_observation_ms.*platform waits/);
  assert.match(instruction, /snapshot at Train analysis time/);
  assert.match(instruction, /observed_checkpoints.+observed_ready_checkpoints.+observed_preparing_checkpoints/);
  assert.match(instruction, /Only name steps in ready_steps as ready/);
  assert.match(instruction, /Leave ranking and current progress to Eval/);
});

test("preflight separates malformed predictions from transport failures without changing the rubric", async t => {
  const { config } = await fixture(t, (_body, response) => text(response, ""));
  const { instruction } = await stageModel({ model: config.model, role: "checkpoint_preflight" });
  assert.match(instruction, /run_scorer inside score_predictions.*small probe/);
  assert.match(instruction, /field names read by each loader separately/);
  assert.match(instruction, /format_error_count.+once per sample/);
  assert.match(instruction, /transport failures separately/);
  assert.match(instruction, /echomind_score_xyxy\(cases, classes, iou_threshold=threshold\)/);
  assert.match(instruction, /unless the rubric counts invalid detections as FP/);
  assert.match(instruction, /Preserve the approved scoring and ranking rules/);
});

test("checkpoint replay takes precedence over the original unscored Init status", async t => {
  const { config, requests } = await fixture(t, (_body, response) =>
    text(response, JSON.stringify({ summary: "Selected", findings: [], selected_step: 42, ranking_order: ["box_f1"] })));
  for (const replay of [true, false]) {
    await analyzeStage({
      model: config.model, role: "checkpoint_summary",
      evidence: {
        approved_comparison: { selection: "Init scoring_status=unscored. Rank by F1." },
        baseline: replay ? { scoring_status: "scored", scoring_source: "checkpoint_replay",
          metrics: [{ label: "box_f1", value: 0 }] } : { scoring_status: "unscored" },
      },
    });
    const prompt = JSON.stringify(requests.at(-1));
    assert.equal(prompt.includes("Zero is a measured result"), replay);
    assert.equal(prompt.includes("Compare candidates with the supplied baseline"), !replay);
  }
});

test("stage analysis reports a retryable gateway response without an SDK retry", async t => {
  const { config, requests } = await fixture(t, (_body, response) => {
    response.writeHead(503, { "content-type": "application/json", "retry-after": "2" });
    response.end(JSON.stringify({ error: { message: "Synthetic unavailable" } }));
  });
  await assert.rejects(
    analyzeStage({ model: config.model, role: "dataset_analysis", evidence: {} }),
    (error: unknown) => {
      assert.ok(error instanceof StageAnalysisStreamError);
      assert.deepEqual(error.failure, {
        reason: "provider", first_response_received: false, deadline_ms: 45000,
        provider_status: 503, retry_after_ms: 2000,
      });
      return true;
    },
  );
  assert.equal(requests.length, 1);
});

test("checkpoint comparison accepts a single JSON fence and validates its payload", async t => {
  const result = { summary: "Selected", findings: ["Verified"], selected_step: 165, ranking_order: ["mean_overall_score"] };
  let reply = "";
  const { config } = await fixture(t, (_body, response) => text(response, reply));
  const analyze = () => analyzeStage({ model: config.model, role: "checkpoint_summary", evidence: { approved_comparison: {} } });
  const json = JSON.stringify(result);
  const fence = "```json\n" + json + "\n```";
  for (reply of [json, fence, "  ```JSON\r\n" + json + "\r\n```  ", "```\n" + json + "\n```"]) {
    assert.deepEqual(await analyze(), result);
  }
  for (reply of ["prefix\n" + fence, fence + "\nextra", fence + "\n" + fence,
    "```json\n" + json, fence.replace("165", '"165"'), fence.replace("ranking_order", "other"),
    fence.replace('"Verified"', '{"text":"Verified"}')]) {
    await assert.rejects(analyze(), (error: unknown) =>
      error instanceof StageAnalysisStreamError && error.failure.reason === "invalid_response");
  }
});

test("training analysis accepts one complete JSON block and rejects partial or malformed evidence", async t => {
  const result = { summary: "Done", findings: ["Verified"] };
  let reply = "";
  let end = "stop";
  const { config } = await fixture(t, (_body, response) => {
    response.writeHead(200, { "content-type": "text/event-stream" });
    frame(response, { role: "assistant", content: reply });
    frame(response, {}, end);
    response.end("data: [DONE]\n\n");
  });
  const call = () => analyzeStage({ model: config.model, role: "train_analysis", evidence: {} });
  const json = JSON.stringify(result);
  const fence = "```json\n" + json + "\n```";
  for (reply of [json, fence]) assert.deepEqual(await call(), result);
  for (reply of ["prefix " + fence, json.slice(1), fence + fence, json.replace("Done", " "),
    json.replace("Verified", "x".repeat(301)), json.replace('["Verified"]', '[{}]')]) {
    await assert.rejects(call(), (e: unknown) => e instanceof StageAnalysisStreamError && e.failure.reason === "invalid_response");
  }
  reply = json;
  end = "length";
  await assert.rejects(call(), (e: unknown) => e instanceof StageAnalysisStreamError && e.failure.reason === "output_limit");
});

test("stage analysis requests qualitative prose after an unverified quantity", async t => {
  const { config } = await fixture(t, (body, response) => {
    assert.match(JSON.stringify(body.messages[0]), /without digits, IDs, filenames/);
    response.writeHead(200, { "content-type": "text/event-stream" });
    frame(response, { role: "assistant", content: JSON.stringify({ summary: "Stable", findings: [] }) });
    frame(response, {}, "stop");
    response.end("data: [DONE]\n\n");
  });
  const result = await analyzeStage({
    model: config.model, role: "train_analysis", evidence: { qualitative_retry: true },
  });
  assert.deepEqual(result, { summary: "Stable", findings: [] });
});
