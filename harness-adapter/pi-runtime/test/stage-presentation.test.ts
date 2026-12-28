import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import type { ServerResponse } from "node:http";
import { createInterface } from "node:readline";
import test from "node:test";
import { deliverPresentation } from "../src/stage-delivery.js";
import { fixture, frame, repeat, text } from "./fixtures/no-spin.js";

function tools(response: ServerResponse, ...names: string[]) {
  response.writeHead(200, { "content-type": "text/event-stream" });
  frame(response, { role: "assistant", tool_calls: names.map((name, index) => ({
    index, id: `${name}-${index}`, type: "function",
    function: { name, arguments: JSON.stringify(name === "inspect_dashboard" ? {}
      : { html: "<html><body>Stage content</body></html>" }) },
  })) });
  frame(response, {}, "tool_calls");
  response.end("data: [DONE]\n\n");
}

test("presentation child exposes only scope-free display tools and stops after acceptance", async t => {
  const calls: string[] = [];
  const { config, peer, requests } = await fixture(t, (body, response) => {
    assert.deepEqual(body.tools.map((tool: any) => tool.function.name).sort(),
      ["inspect_dashboard", "register_dashboard"]);
    const inspection = body.tools.find((tool: any) => tool.function.name === "inspect_dashboard").function;
    assert.deepEqual(inspection.parameters.properties, {});
    assert.equal(inspection.parameters.additionalProperties, false);
    const registration = body.tools.find((tool: any) => tool.function.name === "register_dashboard").function;
    assert.deepEqual(Object.keys(registration.parameters.properties).sort(), ["html", "metrics"]);
    assert.equal(registration.parameters.additionalProperties, false);
    if (calls.length === 0) return tools(response, "inspect_dashboard");
    return tools(response, "register_dashboard", "inspect_dashboard");
  });
  peer.request = async (name, args) => {
    calls.push(name);
    assert.equal(args.project_node_id, undefined);
    return name === "register_dashboard" ? { accepted: true }
      : { context: { stage_type: "train" }, catalog: {}, current_template: null };
  };

  const evidence = { context: { stage_type: "train" } };
  assert.deepEqual(await deliverPresentation({ model: config.model, role: "stage_presentation", evidence }, peer),
    { accepted: true });
  assert.deepEqual(calls, ["inspect_dashboard", "register_dashboard"]);
  assert.equal(requests.length, 2);
});

for (const scenario of [
  { name: "repairs rejected HTML before acceptance", limit: 2, accepted: true },
  { name: "stops after three failed registrations", limit: 3, accepted: false },
  { name: "counts the host's rejected draft against the limit", limit: 2, accepted: false, remaining: 2 },
]) {
  test(`presentation child ${scenario.name}`, async t => {
    let inspected = false;
    let registrations = 0;
    const { config, peer, requests } = await fixture(t, (_body, response) =>
      tools(response, inspected ? "register_dashboard" : "inspect_dashboard"));
    peer.request = async name => {
      if (name === "inspect_dashboard") { inspected = true; return { catalog: {} }; }
      registrations++;
      assert.ok(registrations <= scenario.limit);
      return scenario.accepted && registrations === scenario.limit ? { accepted: true }
        : { error: "invalid_html", field: "html", expected: "Use only the injected SDK." };
    };

    const evidence = { context: { stage_type: "eval" }, registration_attempts_remaining: scenario.remaining ?? 3 };
    assert.deepEqual(await deliverPresentation({ model: config.model, role: "stage_presentation", evidence }, peer),
      scenario.accepted ? { accepted: true } : { accepted: false, errorCode: "invalid_html" });
    assert.equal(registrations, scenario.limit);
    assert.equal(requests.length, scenario.limit + 1);
    const registration = requests[0].tools.find((tool: any) => tool.function.name === "register_dashboard").function;
    assert.deepEqual(Object.keys(registration.parameters.properties), ["html"]);
    assert.ok(requests[2].messages.some((message: { role: string, content: string }) =>
      message.role === "tool" && message.content.includes("Use only the injected SDK.")));
  });
}

test("the first rejection gives repairs a fresh deadline that later rejections cannot renew", async t => {
  const draft = new AbortController();
  const repair = new AbortController();
  const timeout = AbortSignal.timeout.bind(AbortSignal);
  let phases = 0;
  t.mock.method(AbortSignal, "timeout", (ms: number) => {
    if (ms !== 300_000) return timeout(ms);
    phases++;
    return phases === 1 ? draft.signal : repair.signal;
  });
  const { config, peer, requests } = await fixture(t, (_body, response) =>
    tools(response, requests.length === 1 ? "inspect_dashboard" : "register_dashboard"));
  let registrations = 0;
  peer.request = async name => {
    if (name === "inspect_dashboard") return { catalog: {} };
    registrations++;
    if (registrations === 1) draft.abort();
    else repair.abort();
    return { error: "invalid_html" };
  };
  assert.deepEqual(await deliverPresentation({ model: config.model, role: "stage_presentation", evidence: {} }, peer),
    { accepted: false, errorCode: "presentation_deadline" });
  assert.equal(registrations, 2);
  assert.equal(phases, 2);
});

test("presentation child requires inspection and cannot register a different execution", async t => {
  const calls: string[] = [];
  const { config, peer, requests } = await fixture(t, (_body, response) => {
    if (requests.length === 1) return tools(response, "register_dashboard");
    if (requests.length === 2) return tools(response, "inspect_dashboard");
    return tools(response, "register_dashboard");
  });
  peer.request = async name => {
    calls.push(name);
    return name === "register_dashboard" ? { accepted: true } : { catalog: {} };
  };
  assert.deepEqual(await deliverPresentation({ model: config.model, role: "stage_presentation", evidence: {} }, peer),
    { accepted: true });
  assert.deepEqual(calls, ["inspect_dashboard", "register_dashboard"]);
  assert.equal(requests.length, 3);
});

test("presentation child stops when the selected execution becomes stale", async t => {
  const calls: string[] = [];
  const { config, peer } = await fixture(t, (_body, response) =>
    tools(response, "inspect_dashboard", "register_dashboard"));
  peer.request = async name => { calls.push(name); return { error: "presentation_superseded" }; };

  assert.deepEqual(await deliverPresentation({ model: config.model, role: "stage_presentation", evidence: {} }, peer),
    { accepted: false, errorCode: "presentation_superseded" });
  assert.deepEqual(calls, ["inspect_dashboard"]);
});

test("presentation mode returns an explicit failure after one unfinished-turn reminder", async t => {
  const { config, requests } = await fixture(t, (_body, response) => text(response, "Display pending."));
  const runner = spawn(process.execPath, ["dist/index.js"], {
    env: { ...process.env, LANGFUSE_TRACING_ENABLED: "false" },
  });
  t.after(() => runner.kill());
  const lines = createInterface({ input: runner.stdout })[Symbol.asyncIterator]();
  runner.stdin.write(JSON.stringify({ protocolVersion: 2, type: "request", method: "start", requestId: "presentation",
    params: { mode: "stage_presentation", role: "stage_presentation", model: config.model, evidence: {} },
  }) + "\n");
  const line = await lines.next();
  assert.equal(line.done, false);
  assert.deepEqual(JSON.parse(line.value), {
    protocolVersion: 2, type: "response", requestId: "presentation",
    result: { accepted: false, errorCode: "presentation_incomplete" },
  });
  assert.equal(requests.length, 2);
  assert.match(requests[1].messages.at(-1).content[0].text, /call register_dashboard/);
  runner.stdin.end();
  await lines.return?.();
});

test("presentation child enforces its deadline during an unfinished model stream", async t => {
  const { config, peer } = await fixture(t, (_body, response) => repeat(response, "content", () => {}));
  peer.request = async () => assert.fail("No business tool was requested");

  assert.deepEqual(await deliverPresentation({ model: config.model, role: "stage_presentation", evidence: {},
    stage_deadline_ms: 100 }, peer), { accepted: false, errorCode: "presentation_deadline" });
});

function dashboardDraft(response: ServerResponse, html: unknown, metrics?: unknown) {
  response.writeHead(200, { "content-type": "text/event-stream" });
  frame(response, { role: "assistant", tool_calls: [{
    index: 0, id: "edit", type: "function",
    function: { name: "register_dashboard", arguments: JSON.stringify({ html, metrics }) },
  }] });
  frame(response, {}, "tool_calls");
  response.end("data: [DONE]\n\n");
}

test("Train edits keep metric descriptors, see host feedback and repair the submitted template", async t => {
  const reference = "<html><head></head><body>training<script>pyromind.getMetrics()</script></body></html>";
  const metrics = [{ key: "loss", title: "Loss" }];
  const evidence = {
    context: { stage_type: "train" }, references: { html: reference },
    report: { data: "inspect-only-training-report" },
  };
  const calls: unknown[] = [];
  const { config, peer, requests } = await fixture(t, (_body, response) => {
    if (requests.length === 1) return tools(response, "inspect_dashboard");
    if (requests.length === 2) {
      return dashboardDraft(response, { base: "reference", edits: [{ find: "training", replace: "loss" }] }, metrics);
    }
    dashboardDraft(response, { base: "previous", edits: [{ find: "loss", replace: "loss curve" }] }, metrics);
  });
  peer.request = async (name, args) => {
    if (name === "inspect_dashboard") return { report: evidence.report };
    calls.push(args);
    return calls.length === 1
      ? { error: "presentation_revision_required", presentation_issues: ["revise-train-label"] }
      : { accepted: true };
  };
  assert.deepEqual(await deliverPresentation({ model: config.model, role: "stage_presentation", evidence }, peer),
    { accepted: true });
  assert.deepEqual(calls, ["loss", "loss curve"].map(label => ({ html: reference.replace("training", label), metrics })));
  assert.equal(JSON.stringify(requests[0].messages).includes(evidence.report.data), false);
  assert.equal(JSON.stringify(requests[1].messages).split(evidence.report.data).length, 2);
  assert.match(JSON.stringify(requests[2].messages), /revise-train-label/);
  assert.equal(requests.length, 3);
});

test("Eval inspects report data once and submits full HTML after reference edits and a repair", async t => {
  const reference = "<html><body>metrics title<script>pyromind.getReport()</script></body></html>";
  const evidence = {
    context: { stage_type: "eval" }, references: { html: reference },
    report: { data: "read-only-on-inspection" },
  };
  const drafts: unknown[] = [];
  const { config, peer, requests } = await fixture(t, (_body, response) => {
    if (requests.length === 1) return tools(response, "inspect_dashboard");
    dashboardDraft(response, requests.length === 2
      ? { base: "reference", edits: [{ find: "metrics title", replace: "F1" }, { find: "F1", replace: "F1 $&" }] }
      : { base: "previous", edits: [{ find: "F1 $&", replace: "F1 results" }] });
  });
  peer.request = async (name, args) => {
    if (name === "inspect_dashboard") return { report: evidence.report };
    drafts.push(args);
    return drafts.length === 1 ? { error: "invalid_html" } : { accepted: true };
  };
  assert.deepEqual(await deliverPresentation({ model: config.model, role: "stage_presentation", evidence }, peer),
    { accepted: true });
  assert.deepEqual(drafts, [
    { html: reference.replace("metrics title", () => "F1 $&") },
    { html: reference.replace("metrics title", "F1 results") },
  ]);
  assert.equal(JSON.stringify(requests[0].messages).includes(evidence.report.data), false);
  assert.equal(JSON.stringify(requests[1].messages).split(evidence.report.data).length, 2);
  assert.equal(requests.length, 3);
});

test("Eval edits bind to the inspected template and reject ambiguous or absent anchors locally", async t => {
  const evidence = { context: { stage_type: "eval" }, references: { html: "<html>unrelated</html>" } };
  const { config, peer, requests } = await fixture(t, (_body, response) => {
    if (requests.length === 1) return tools(response, "inspect_dashboard");
    const find = ["item", "missing", "item B"][requests.length - 2];
    dashboardDraft(response, { base: "current", edits: [{ find, replace: "item C" }] });
  });
  let registrations = 0;
  peer.request = async (name, args) => {
    if (name === "inspect_dashboard") return { current_template: { html: "<html>item A item B</html>" } };
    registrations++;
    assert.deepEqual(args, { html: "<html>item A item C</html>" });
    return { accepted: true };
  };
  assert.deepEqual(await deliverPresentation({ model: config.model, role: "stage_presentation", evidence }, peer),
    { accepted: true });
  assert.equal(registrations, 1);
  assert.equal(requests.length, 4);
});

test("invalid Eval edits cannot consume a fourth attempt or register oversized output", async t => {
  const evidence = { context: { stage_type: "eval" }, references: { html: "<html>" + "图".repeat(87400) } };
  const { config, peer, requests } = await fixture(t, (_body, response) => {
    if (requests.length === 1) return tools(response, "inspect_dashboard");
    dashboardDraft(response, { base: requests.length === 2 ? "reference" : "previous",
      edits: [{ find: "<html>", replace: "<html lang='en'>" }] });
  });
  peer.request = async name => { assert.equal(name, "inspect_dashboard"); return { catalog: {} }; };
  assert.deepEqual(await deliverPresentation({ model: config.model, role: "stage_presentation", evidence }, peer),
    { accepted: false, errorCode: "invalid_html" });
  assert.equal(requests.length, 4);
});
