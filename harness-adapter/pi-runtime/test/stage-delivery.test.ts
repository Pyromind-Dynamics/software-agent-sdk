import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { randomBytes } from "node:crypto";
import { createServer, type ServerResponse } from "node:http";
import { createInterface } from "node:readline";
import test from "node:test";
import { deliverStage } from "../src/stage-delivery.js";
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

test("stage runners share one report and keep retries inside their phase", async t => {
  const batches: string[] = [];
  const collector = createServer(async (request, response) => {
    assert.equal(request.url, "/api/public/otel/v1/traces");
    let body = "";
    for await (const chunk of request) body += chunk;
    batches.push(body);
    response.writeHead(200, { "content-type": "application/json" }).end("{}");
  });
  await new Promise<void>(resolve => collector.listen(0, "127.0.0.1", resolve));
  t.after(() => { collector.closeAllConnections(); collector.close(); });
  const address = collector.address() as { port: number };
  const modelSecret = "CREDENTIAL_stage_report_test";
  const { config } = await fixture(t, (body, response) => {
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
    Analysis: { name: "Analysis", role: "dataset_analysis", span_id: randomBytes(8).toString("hex"), start_ms: Infinity, end_ms: 0, runners: [] as object[] },
    Delivery: { name: "Delivery", role: "dataset_analysis", span_id: randomBytes(8).toString("hex"), start_ms: Infinity, end_ms: 0, runners: [] as object[] },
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
  async function runStage(mode: "stage_delivery" | "stage_analysis") {
    const runner = runRunner();
    const phase = mode === "stage_delivery" ? timings.Delivery : timings.Analysis;
    const lines = createInterface({ input: runner.stdout });
    let submissions = 0;
    const attemptId = randomBytes(8).toString("hex");
    runner.stdin.write(JSON.stringify({ protocolVersion: 2, type: "request", method: "start", requestId: "stage",
      params: { mode, role: phase.role, conversation_id: "stage-observation-test", model: { ...config.model, api_key: modelSecret },
        stage_observation_grouped: true, runner_attempt_id: attemptId, report_evidence_key: evidenceKey, evidence },
    }) + "\n");
    for await (const line of lines) {
      const frame = JSON.parse(line);
      if (frame.type === "request") {
        assert.ok(["read_evidence", "submit_report", "stage.observation.begin", "stage.observation.end"].includes(frame.method));
        let result = {};
        if (frame.method === "stage.observation.begin") {
          phase.start_ms = Math.min(phase.start_ms, Date.now());
          result = { traceId, spanId: phase.span_id };
        } else if (frame.method === "stage.observation.end") {
          assert.deepEqual(frame.params, { outcome: "completed" });
          phase.end_ms = Math.max(phase.end_ms, Date.now());
        } else if (frame.method === "read_evidence") {
          result = { text: `verified source rows ${modelSecret}`, next_offset: null };
        } else {
          result = ++submissions === 1 ? { error: "invalid_report", field: "files" } : { accepted: true };
        }
        runner.stdin.write(JSON.stringify({ protocolVersion: 2, type: "response", requestId: frame.requestId,
          result,
        }) + "\n");
      } else {
        assert.equal(frame.error, undefined);
        assert.deepEqual(frame.result, mode === "stage_delivery" ? { accepted: true } : { summary: "Ready", findings: [] });
        break;
      }
    }
    runner.stdin.end();
  }
  await Promise.all([runStage("stage_delivery"), runStage("stage_analysis"), runStage("stage_delivery")]);
  const host = timings.Delivery;
  host.runners.push({
    start_ms: host.start_ms, end_ms: host.end_ms, ready_ms: host.start_ms + 1,
    outcome: "error", timeout_source: "runner_deadline", evidence_key: evidenceKey,
  });
  const exporter = runRunner();
  const results = createInterface({ input: exporter.stdout })[Symbol.asyncIterator]();
  exporter.stdin.end(JSON.stringify({ protocolVersion: 2, type: "request", method: "start", requestId: "report",
    params: { mode: "stage_report_observations", ...evidence, conversation_id: "stage-observation-test",
      trace_id: traceId, span_id: reportId, phases: Object.values(timings) },
  }) + "\n");
  assert.deepEqual(JSON.parse((await results.next()).value), {
    protocolVersion: 2, type: "response", requestId: "report", result: {},
  });
  await results.return?.();
  const spans = batches.flatMap(body => JSON.parse(body).resourceSpans.flatMap((resource: any) =>
    resource.scopeSpans.flatMap((scope: any) => scope.spans)));
  const reportRoots = spans.filter(span => !span.parentSpanId);
  assert.deepEqual(reportRoots.map(span => span.name), ["Stage Report"]);
  const [report] = reportRoots;
  const attribute = (span: any, key: string) =>
    span.attributes.find((entry: any) => entry.key === key)?.value;
  const io = (span: any, key: "input" | "output") => {
    const attr = span.attributes.find((entry: any) => entry.key === `langfuse.observation.${key}`);
    assert.ok(attr?.value?.stringValue, `${span.name} ${key}`);
    return JSON.parse(attr.value.stringValue);
  };
  const millis = (nanos: string) => Number(BigInt(nanos) / 1_000_000n);
  assert.equal(millis(report.startTimeUnixNano), Math.min(...Object.values(timings).map(phase => phase.start_ms)));
  assert.equal(millis(report.endTimeUnixNano), Math.max(...Object.values(timings).map(phase => phase.end_ms)));
  assert.deepEqual(io(report, "output"), { phase_observation_types: ["Analysis", "Delivery"] });
  const phases = spans.filter(span => span.parentSpanId === report.spanId);
  assert.deepEqual(phases.map(span => span.name).sort(), ["Analysis", "Delivery"]);
  for (const phase of phases) {
    assert.ok(millis(phase.endTimeUnixNano) > millis(phase.startTimeUnixNano));
    assert.equal(io(phase, "input").role, "dataset_analysis");
    assert.equal(io(phase, "output").attempt_observation, `${phase.name} attempt`);
    const hostSpans = spans.filter(span => span.parentSpanId === phase.spanId && span.name === "runner.host");
    assert.equal(hostSpans.length, phase.name === "Delivery" ? 1 : 0);
    for (const hostSpan of hostSpans) {
      assert.equal(attribute(hostSpan, "langfuse.observation.metadata.timeout_source").stringValue, "runner_deadline");
      assert.ok(spans.some(span => span.parentSpanId === hostSpan.spanId && span.name === "runner.startup"));
    }
    const attempts = spans.filter(span => span.parentSpanId === phase.spanId && span.name.endsWith(" attempt"));
    assert.equal(attempts.length, phase.name === "Delivery" ? 2 : 1);
    for (const attempt of attempts) {
      assert.ok(millis(attempt.startTimeUnixNano) >= millis(phase.startTimeUnixNano));
      assert.ok(millis(attempt.endTimeUnixNano) <= millis(phase.endTimeUnixNano));
      assert.equal(attempt.name, `${phase.name} attempt`);
      const children = spans.filter(span => span.parentSpanId === attempt.spanId);
      const generations = children.filter(span => span.name === "LLM Call");
      const tools = children.filter(span => span.name.startsWith("Tool: "));
      assert.equal(generations.length, phase.name === "Delivery" ? 3 : 1);
      assert.equal(tools.length, phase.name === "Delivery" ? 3 : 0);
      for (const generation of generations) {
        assert.ok(io(generation, "input").messages.length);
        assert.ok(attribute(generation, "langfuse.observation.completion_start_time"), phase.name);
        if (phase.name === "Analysis") {
          assert.ok(attribute(generation, "langfuse.observation.metadata.first_text_delta_ms"));
        }
      }
      assert.equal(attribute(attempt, "langfuse.observation.metadata.evidence_key").stringValue, evidenceKey);
      assert.equal(io(attempt, "input").evidence.project_id, "stage-project");
      if (phase.name === "Delivery") {
        const read = tools.find(span => span.name === "Tool: read_evidence");
        assert.equal(io(read, "input").offset, 24);
        assert.match(io(read, "output").text, /verified source rows/);
        const submissions = tools.filter(span => span.name === "Tool: submit_report");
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
  assert.ok(spans.every(span => span.traceId === report.traceId));
  const exported = batches.join("\n");
  for (const expected of ["stage-observation-test", "stage-project", "stage-job", "dataset_analysis"]) {
    assert.ok(exported.includes(expected), expected);
  }
  assert.match(exported, /bound stage evidence/);
  assert.ok(!exported.includes(modelSecret));
  assert.ok(!exported.includes("separate-test-authorization"));
});
