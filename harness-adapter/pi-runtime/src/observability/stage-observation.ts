import { createAssistantMessageEventStream, type Context, type Message } from "@earendil-works/pi-ai";
import type { ModelRuntime } from "@earendil-works/pi-coding-agent";
import { LangfuseOtelSpanAttributes, startObservation } from "@langfuse/tracing";
import type { LangfuseGeneration, LangfuseSpan, LangfuseTool } from "@langfuse/tracing";
import { isSpanContextValid, TraceFlags, type SpanContext } from "@opentelemetry/api";
import { RandomIdGenerator } from "@opentelemetry/sdk-trace-node";
import { isRecord, type JsonObject, type JsonValue } from "../protocol.js";
import type { JsonlRpcPeer } from "../rpc-peer.js";
import { buildCostDetails, buildUsageDetails, createRuntime, loadConfig, truncateText, type LangfuseConfig } from "./langfuse-plugin.js";
import { reportLabel, stageName, toolLabel, workflowName, type EchoMindLabel, type Stage } from "./echomind-names.js";
import { observationRunKind, redact } from "./recorder.js";

type StageMode = "stage_delivery" | "stage_analysis";
type ChildObservation = LangfuseGeneration | LangfuseTool;
type StageExportResult = "flushed" | "failed";
type StageExportState = { completion?: Promise<StageExportResult> };
export type StageOutcome = "completed" | "error" | "cancelled" | "superseded";
const FOREGROUND_EXPORT_BUDGET_MS = 3000;
const STAGE_EXPORT_TRANSPORT_SECONDS = 15;
const TOOL_ERROR_CODES = new Set([
  "delivery_superseded", "missing_output", "invalid_output", "invalid_report",
  "invalid_report_metrics", "storage_unavailable", "credentials_required",
  "invalid_evidence_path", "evidence_path_out_of_scope", "invalid_evidence_offset", "evidence_changed",
]);
const reportSteps = new Map<string, string>([
  ["delivery.queue_wait", "Delivery Queue Wait"],
  ["delivery.prepare_evidence", "Prepare Delivery Evidence"],
  ["delivery.register_artifacts", "Register Report Artifacts"],
  ["delivery.publish_artifacts", "Publish Report Artifacts"],
  ["delivery.retry_wait", "Delivery Retry Wait"],
  ["delivery.load_artifact_index", "Load Artifact Index"],
  ["delivery.check_reserved_report", "Check Reserved Report"],
  ["analysis.recheck", "Recheck Analysis Readiness"],
  ["analysis.plan_lock_wait", "Wait for Plan Lock"],
  ["analysis.stage_ready", "Confirm Analysis Readiness"],
  ["analysis.queue_wait", "Analysis Queue Wait"],
  ["analysis.prepare_evidence", "Prepare Analysis Evidence"],
  ["analysis.persist_result", "Save Analysis Results"],
  ["analysis.lookup_reusable", "Find Reusable Analysis"],
  ["analysis.retry_wait", "Analysis Retry Wait"],
  ["analysis.publish_result", "Publish Analysis Results"],
  ["checkpoint.draft", "Draft Checkpoint Analysis"],
  ["checkpoint.claim", "Reserve Checkpoint Comparison"],
  ["checkpoint.retry_wait", "Comparison Retry Wait"],
  ["checkpoint.publish", "Publish Checkpoint Comparison"],
  ["checkpoint.materialize", "Build Checkpoint Comparison"],
  ["delivery.registration_index", "Index Report Artifacts"],
  ["delivery.registration_validation", "Validate Report Artifacts"],
  ["delivery.registration_references", "Resolve Report References"],
  ["delivery.registration_report", "Register Report"],
  ["artifact_publish_query", "Query Published Artifacts"],
  ["artifact_publish_replay", "Replay Artifact Publication"],
  ["artifact_publish_events", "Publish Artifact Events"],
  ["artifact_publish_handoffs", "Hand Off Published Artifacts"],
  ["analysis.recheck_plan_read", "Read Current Analysis Plan"],
  ["analysis.recheck_artifact_index", "Recheck Artifact Index"],
  ["analysis.recheck_reconcile", "Reconcile Analysis Inputs"],
  ["analysis.recheck_ready_projection", "Refresh Analysis Readiness"],
  ["version.snapshot_local_snapshot", "Capture Local Version"],
  ["version.snapshot_source_download", "Download Version Sources"],
  ["version.snapshot_upload", "Upload Version Snapshot"],
  ["version.snapshot_verification", "Verify Version Snapshot"],
  ["version.snapshot_commit", "Commit Version Snapshot"],
  ["delivery.wait_for_input_prompt", "Wait for Input Request"],
  ["delivery.wait_for_user", "Wait for User Response"],
  ["delivery.wait_for_resubmission", "Wait for Resubmission"],
  ["delivery.wait_for_callback", "Wait for Platform Callback"],
  ["delivery.wait_for_requeue", "Wait for Delivery Requeue"],
]);

function buildSha(config: LangfuseConfig): string | undefined {
  return [process.env.OPENHANDS_BUILD_GIT_SHA, config.release].find(value => /^[a-f\d]{7,40}$/i.test(value ?? ""));
}

function buildDirty(): boolean | undefined {
  const value = process.env.PYROMIND_BUILD_DIRTY;
  return value === "true" ? true : value === "false" ? false : undefined;
}

export function providerStatus(value: unknown): number | undefined {
  if (!isRecord(value)) return undefined;
  const status = value.status ?? value.statusCode ?? value.status_code;
  return typeof status === "number" && Number.isInteger(status) && status >= 400 && status <= 599
    ? status : undefined;
}

export function providerRetryAfterMs(value: unknown): number | undefined {
  if (!isRecord(value)) return undefined;
  const headers = value.headers;
  const header = headers instanceof Headers ? headers.get("retry-after")
    : isRecord(headers) ? (headers["retry-after"] ?? headers["Retry-After"]) : undefined;
  if (typeof header !== "string" && typeof header !== "number") return undefined;
  const text = String(header).trim();
  if (/^\d+$/.test(text)) {
    const delay = Number(text) * 1000;
    return Number.isSafeInteger(delay) ? delay : undefined;
  }
  const when = Date.parse(text);
  return Number.isFinite(when) ? Math.max(0, when - Date.now()) : undefined;
}

export function stageToolErrorCode(value: JsonValue | undefined): string {
  return typeof value === "string" && TOOL_ERROR_CODES.has(value) ? value : "unknown";
}

function observe<T>(record: () => T): T | undefined {
  try {
    return record();
  } catch {
    console.error("[pi-langfuse] Could not record stage observation");
    return undefined;
  }
}

function traceMessage(message: Message): Record<string, unknown> {
  const content = typeof message.content === "string" ? message.content : message.content.filter(
    part => part.type !== "thinking",
  ).map(part => {
    if (part.type === "image") return { type: part.type, mime_type: part.mimeType };
    if (part.type === "toolCall") {
      return { type: part.type, id: part.id, name: part.name, arguments: part.arguments };
    }
    return { type: part.type, text: part.text };
  });
  return {
    role: message.role,
    content,
    ...(message.role === "toolResult" ? {
      tool_call_id: message.toolCallId, tool_name: message.toolName, is_error: message.isError,
    } : {}),
  };
}

function traceModelInput(context: Context): Record<string, unknown> {
  return {
    system_prompt: context.systemPrompt,
    messages: context.messages.map(traceMessage),
    ...(context.tools?.length ? { tools: context.tools } : {}),
  };
}

function traceAttributes(config: LangfuseConfig, conversationId: JsonValue | undefined, label: EchoMindLabel, parentName?: JsonValue) {
  // Only the Python workflow root owns trace-level I/O. Preserve its name on
  // every exported phase, including attempts sent from separate Pi processes.
  const workflow = workflowName(parentName);
  return {
    [LangfuseOtelSpanAttributes.TRACE_NAME]: workflow ?? label.name,
    ...(!workflow ? { "langfuse.trace.metadata.stage_kind": label.stage_kind } : {}),
    [LangfuseOtelSpanAttributes.TRACE_TAGS]: ["pi", ...(observationRunKind() === "scripted_test" ? ["scripted-test"] : [])],
    ...(typeof conversationId === "string" ? { [LangfuseOtelSpanAttributes.TRACE_SESSION_ID]: conversationId } : {}),
    ...(config.userId ? { [LangfuseOtelSpanAttributes.TRACE_USER_ID]: config.userId } : {}),
  };
}

function reportMetadata(input: Record<string, unknown>) {
  const userName = process.env.PYROMIND_OBSERVABILITY_USER_NAME?.trim();
  return { ...input, observation_schema_version: 2, run_kind: observationRunKind(), ...(userName ? { user_name: userName } : {}) };
}

function startReport(label: EchoMindLabel, input: Record<string, unknown>, role: JsonValue | undefined, startTime?: Date, parentSpanContext?: SpanContext): LangfuseSpan {
  const report = startObservation(label.name, {
    input, output: { phase_observation_types: ["Analysis", "Delivery"] },
    metadata: { ...reportMetadata(input), subagent_role: role },
  }, { asType: "agent", startTime, parentSpanContext });
  if (!parentSpanContext) report.otelSpan.setAttribute(LangfuseOtelSpanAttributes.TRACE_INPUT, JSON.stringify(input));
  return report;
}

function finishReport(report: LangfuseSpan, output: Record<string, unknown>, endTime?: Date, nested = false) {
  report.update({ output });
  if (!nested) report.otelSpan.setAttribute(LangfuseOtelSpanAttributes.TRACE_OUTPUT, JSON.stringify(output));
  report.end(endTime);
}

function startPhase(stage: Stage, input: Record<string, unknown>, role: JsonValue | undefined, phase: string, parent: SpanContext, startTime?: Date, outcomes: JsonValue[] = []): LangfuseSpan {
  return startObservation(stageName(stage, `Report ${phase}`), {
    input: { ...input, role }, output: { attempt_observation: stageName(stage, `Report ${phase} Attempt`), ...(outcomes.length ? { outcomes } : {}) },
    metadata: { ...reportMetadata(input), subagent_role: role, subagent_phase: phase.toLowerCase() },
  }, { asType: "span", parentSpanContext: parent, startTime });
}

function parentContext(value: JsonValue): SpanContext {
  if (!isRecord(value) || typeof value.traceId !== "string" || typeof value.spanId !== "string") {
    throw new Error("Missing Stage Report phase context");
  }
  const context = { traceId: value.traceId, spanId: value.spanId, traceFlags: TraceFlags.SAMPLED, isRemote: true };
  if (!isSpanContextValid(context)) throw new Error("Invalid Stage Report phase context");
  return context;
}

export async function startStageObservation(mode: StageMode, request: JsonObject, peer: JsonlRpcPeer): Promise<StageObservation | undefined> {
  try {
    const config = loadConfig();
    if (!config) return undefined;
    const phase = mode === "stage_delivery" ? "Delivery" : "Analysis";
    const evidence = isRecord(request.evidence) ? request.evidence : {};
    const modelKey = isRecord(request.model) ? request.model.api_key : undefined;
    const secrets = [config.publicKey, config.secretKey, ...(typeof modelKey === "string" ? [modelKey] : [])];
    const label = reportLabel(request.role, request.observation_stage_id ?? evidence.stage_id);
    const groupInput = {
      stage_kind: label.stage_kind,
      conversation_id: request.conversation_id,
      project_id: request.observation_project_id ?? evidence.project_id,
      plan_sequence: evidence.plan_sequence,
      stage_id: request.observation_stage_id ?? evidence.stage_id,
      build_sha: buildSha(config),
      build_dirty: buildDirty(),
    };
    const grouped = request.stage_observation_grouped === true;
    const group = grouped
      ? await peer.request("stage.observation.begin", {}, AbortSignal.timeout(500))
      : undefined;
    const remoteParent = group !== undefined ? parentContext(group) : undefined;
    const workflowName = isRecord(group) ? group.traceName : undefined;
    const runtime = createRuntime(config, () => traceAttributes(config, request.conversation_id, label, workflowName),
      undefined, true, undefined, grouped ? STAGE_EXPORT_TRANSPORT_SECONDS : undefined);
    const report = remoteParent ? undefined : startReport(label, groupInput, request.role);
    const phaseSpan = report && startPhase(label.stage_kind, groupInput, request.role, phase, report.otelSpan.spanContext());
    const attempt = startObservation(stageName(label.stage_kind, `Report ${phase} Attempt`), {
      input: tracePayload({ role: request.role, evidence }, secrets),
      metadata: {
        ...reportMetadata(groupInput),
        subagent_role: request.role,
        job_id: request.observation_job_id ?? evidence.job_id,
        runner_attempt_id: request.runner_attempt_id,
        attempt_index: request.observation_attempt_index,
        retry_reason: request.observation_retry_reason ?? undefined,
        evidence_key: request.report_evidence_key,
        run_id: request.observation_run_id ?? evidence.run_id,
        run_ids: evidence.run_ids,
        subagent_phase: phase.toLowerCase(),
      },
    }, { asType: "agent", parentSpanContext: remoteParent ?? phaseSpan?.otelSpan.spanContext(), startTime: new Date() });
    const exportState: StageExportState = {};
    return new StageObservation(attempt, async (outcome, errorCode, counts) => {
      const completed = grouped
        ? peer.request("stage.observation.end", {
          outcome, ...(errorCode ? { error_code: errorCode } : {}),
          attempt_span_id: attempt.otelSpan.spanContext().spanId, ...counts,
        }, AbortSignal.timeout(500))
          .catch(() => console.error("[pi-langfuse] Could not record stage completion"))
        : undefined;
      const output = { outcome, error_code: errorCode, ...counts };
      phaseSpan?.update({ output });
      phaseSpan?.end();
      if (report) finishReport(report, { phase_observation_types: [phase], ...output });
      exportState.completion = runtime.provider.shutdown().then(() => "flushed", () => "failed");
      let timer: NodeJS.Timeout | undefined;
      const exportStatus = await Promise.race([
        exportState.completion,
        new Promise<"budget_exceeded">(resolve => {
          timer = setTimeout(() => resolve("budget_exceeded"), FOREGROUND_EXPORT_BUDGET_MS);
        }),
      ]).finally(() => clearTimeout(timer));
      await completed;
      if (grouped) {
        await peer.request("stage.observation.export", { status: exportStatus }, AbortSignal.timeout(200))
          .catch(() => console.error("[pi-langfuse] Could not record stage export outcome"));
      }
    }, secrets, exportState, label.stage_kind, phase);
  } catch {
    console.error("[pi-langfuse] Could not start stage observation");
    return undefined;
  }
}

export async function exportStageReport(request: JsonObject): Promise<boolean> {
  const config = loadConfig();
  if (!config || !Array.isArray(request.phases) || !request.phases.length) return false;
  const groupInput = {
    conversation_id: request.conversation_id,
    project_id: request.project_id,
    plan_sequence: request.plan_sequence,
    stage_id: request.stage_id,
    build_sha: buildSha(config),
    build_dirty: buildDirty(),
  };
  const root = parentContext({ traceId: request.trace_id, spanId: request.span_id });
  const parent = request.parent_span_id === undefined ? undefined
    : parentContext({ traceId: root.traceId, spanId: request.parent_span_id });
  if (parent && parent.spanId === root.spanId) throw new Error("Report cannot be its own parent");
  const phases = request.phases.map(phase => {
    if (!isRecord(phase) || (phase.name !== "Analysis" && phase.name !== "Delivery") ||
        typeof phase.start_ms !== "number" || typeof phase.end_ms !== "number" || phase.end_ms < phase.start_ms) {
      throw new Error("Invalid Stage Report phase timing");
    }
    const context = parentContext({ traceId: root.traceId, spanId: phase.span_id });
    return {
      name: phase.name, role: phase.role, start: phase.start_ms, end: phase.end_ms,
      spanId: context.spanId, runners: Array.isArray(phase.runners) ? phase.runners : [],
      steps: Array.isArray(phase.steps) ? phase.steps.flatMap(step => isRecord(step) ? [step] : []) : [],
      outcomes: Array.isArray(phase.outcomes) ? phase.outcomes : [],
    };
  });
  const timingScope = phases.every(phase => phase.outcomes.length > 0) ? "business"
    : phases.some(phase => phase.outcomes.length > 0) ? "partial" : "runner";
  const base = reportLabel(phases[0].role, request.stage_id);
  const isDraft = phases[0].role === "checkpoint_summary" &&
    phases[0].steps.some(step => step.name === "checkpoint.draft") &&
    !phases[0].steps.some(step => step.name === "checkpoint.publish");
  const label = isDraft ? { ...base, name: stageName("eval", "Checkpoint Comparison Draft") } : base;
  const group = { ...groupInput, stage_kind: label.stage_kind, timing_scope: timingScope };
  const spanIds = [root.spanId, ...phases.map(phase => phase.spanId)];
  const idGenerator = new RandomIdGenerator();
  const runtime = createRuntime(config, () =>
    traceAttributes(config, request.conversation_id, label, parent && request.trace_name), undefined, true, {
    generateTraceId: () => root.traceId,
    generateSpanId: () => spanIds.shift() ?? idGenerator.generateSpanId(),
  });
  try {
    const report = startReport(label, group, phases[0].role, new Date(Math.min(...phases.map(phase => phase.start))), parent);
    let droppedSpans = 0;
    let attemptsExpected = 0;
    let attemptsUnconfirmed = 0;
    let attemptsMissingCapture = 0;
    let attemptsFlushedInBackground = 0;
    const phaseSpans = phases.map(phase =>
      startPhase(label.stage_kind, group, phase.role, phase.name, report.otelSpan.spanContext(), new Date(phase.start), phase.outcomes));
    for (const [index, phase] of phases.entries()) {
      const span = phaseSpans[index];
      const stepParents = new Map<string, { span: LangfuseSpan; start: number; end: number }[]>();
      const phaseInput = { ...group, phase: phase.name, subagent_role: phase.role, subagent_phase: phase.name.toLowerCase() };
      const steps = phase.steps.sort((left, right) => Number(Boolean(left.parent)) - Number(Boolean(right.parent)));
      for (const step of steps) {
        const action = typeof step.name === "string" && reportSteps.get(step.name);
        if (!action ||
            typeof step.start_ms !== "number" || typeof step.end_ms !== "number" ||
            step.start_ms < phase.start || step.end_ms > phase.end || step.end_ms < step.start_ms) {
          droppedSpans++;
          continue;
        }
        const input = {
          ...phaseInput, job_id: step.job_id, run_id: step.run_id,
          evidence_key: step.evidence_key, attempt_index: step.attempt_index, retry_reason: step.retry_reason ?? undefined,
        };
        const output = { ...(isRecord(step.output) ? step.output : {}), duration_ms: step.duration_ms };
        const start = step.start_ms;
        const end = step.end_ms;
        const parent = stepParents.get(`${step.job_id}:${step.parent}`)?.findLast(
          candidate => candidate.start <= start && candidate.end >= end,
        )?.span ?? span;
        const child = startObservation(stageName(label.stage_kind, action), {
          input, output, metadata: reportMetadata({ ...input, ...output, step_name: step.name }),
          ...(isRecord(step.output) && step.output.outcome === "error" ? { level: "ERROR" as const } : {}),
        }, { asType: "span", parentSpanContext: parent.otelSpan.spanContext(), startTime: new Date(step.start_ms) });
        const key = `${step.job_id}:${step.name}`;
        const siblings = stepParents.get(key) ?? [];
        siblings.push({ span: child, start, end });
        stepParents.set(key, siblings);
        child.end(new Date(end));
      }
      for (const runner of phase.runners) {
        if (isRecord(runner) && (typeof runner.ready_ms === "number" || runner.outcome === "completed")) {
          attemptsExpected++;
          if (typeof runner.attempt_span_id !== "string") attemptsMissingCapture++;
          if (typeof runner.attempt_span_id !== "string" ||
              (runner.background_export_status ?? runner.export_result) !== "flushed") attemptsUnconfirmed++;
          if (runner.background_export_status === "flushed") attemptsFlushedInBackground++;
        }
        if (!isRecord(runner) || typeof runner.start_ms !== "number" ||
            typeof runner.end_ms !== "number" || runner.start_ms < phase.start ||
            runner.end_ms > phase.end || runner.end_ms < runner.start_ms) {
          droppedSpans++;
          continue;
        }
        const input = {
          ...phaseInput,
          runner_attempt_id: runner.runner_attempt_id, evidence_key: runner.evidence_key,
          job_id: runner.job_id, run_id: runner.run_id, deadline_ms: runner.deadline_ms,
          attempt_index: runner.attempt_index, retry_reason: runner.retry_reason ?? undefined,
        };
        const output = {
          outcome: runner.outcome, error_code: runner.error_code,
          timeout_source: runner.timeout_source, duration_ms: runner.duration_ms,
          export_wait_ms: runner.export_wait_ms, export_status: runner.export_result,
          background_export_status: runner.background_export_status,
          background_export_wait_ms: runner.background_export_wait_ms,
          background_cleanup_ms: runner.background_cleanup_ms,
          attempt_span_id: runner.attempt_span_id,
          model_call_count: runner.model_call_count, tool_call_count: runner.tool_call_count,
          first_response_received: runner.first_response_received, model_deadline_ms: runner.model_deadline_ms,
          provider_status: runner.provider_status, retry_after_ms: runner.retry_after_ms,
          runner_ready_ms: runner.ready_ms, runner_observation_done_ms: runner.observation_done_ms,
          runner_response_ms: runner.response_ms,
        };
        const host = startObservation(stageName(label.stage_kind, `${phase.name} Runner`), {
          input, output, metadata: reportMetadata({ ...input, ...output }),
          ...(runner.outcome === "error" ? { level: "ERROR" as const } : {}),
        }, { asType: "span", parentSpanContext: span.otelSpan.spanContext(), startTime: new Date(runner.start_ms) });
        const ready = typeof runner.ready_ms === "number" && runner.ready_ms >= runner.start_ms && runner.ready_ms <= runner.end_ms;
        const startupEnd = ready ? Number(runner.ready_ms)
          : typeof runner.startup_end_ms === "number" ? Math.min(runner.end_ms, Math.max(runner.start_ms, runner.startup_end_ms)) : runner.end_ms;
        const startupOutput = {
          outcome: ready ? "ready" : runner.outcome === "cancelled" ? "cancelled" : "handshake_missing",
          duration_ms: runner.startup_duration_ms ?? (startupEnd - runner.start_ms),
          timeout_source: ready ? undefined : runner.timeout_source,
          error_code: ready ? undefined : runner.error_code,
        };
        startObservation(stageName(label.stage_kind, `${phase.name} Runner Startup`), {
          input, output: startupOutput, metadata: reportMetadata({ ...input, ...startupOutput }),
          ...(!ready && runner.outcome === "error" ? { level: "ERROR" as const } : {}),
        }, { asType: "span", parentSpanContext: host.otelSpan.spanContext(), startTime: new Date(runner.start_ms) }).end(new Date(startupEnd));
        const cleanupStart = runner.cleanup_start_ms;
        const done = runner.observation_done_ms;
        const response = runner.response_ms;
        const segments = [
          ["Runner Execution", ready ? startupEnd : undefined, done ?? cleanupStart, runner.execute_duration_ms, runner.outcome],
          ["Trace Export Wait", done, response, runner.export_wait_ms, runner.export_result ?? "unknown"],
          ["Runner Cleanup", cleanupStart, runner.end_ms, runner.cleanup_duration_ms,
            runner.cleanup_deferred === true ? "deferred" : "completed"],
        ] as const;
        for (const [name, start, end, duration, outcome] of segments) {
          if (start == null || end == null || duration == null) continue;
          if (typeof start !== "number" || typeof end !== "number" ||
              start < runner.start_ms || end > runner.end_ms || end < start) {
            droppedSpans++;
            continue;
          }
          const segmentOutput = { outcome, duration_ms: duration };
          startObservation(stageName(label.stage_kind, `${phase.name} ${name}`), { input, output: segmentOutput, metadata: reportMetadata({ ...input, ...segmentOutput }) },
            { asType: "span", parentSpanContext: host.otelSpan.spanContext(), startTime: new Date(start) }).end(new Date(end));
        }
        host.end(new Date(runner.end_ms));
      }
      span.end(new Date(phase.end));
    }
    const delivery = phases.find(phase => phase.name === "Delivery");
    const analysis = phases.find(phase => phase.name === "Analysis");
    const published = delivery?.steps.filter(step =>
      step.name === "delivery.publish_artifacts" && isRecord(step.output) &&
      step.output.outcome === "completed" && typeof step.run_id === "string") ?? [];
    let linkedHandoffs = 0;
    let readyMarkers = 0;
    for (const ready of analysis?.steps ?? []) {
      if (ready.name !== "analysis.stage_ready" || !isRecord(ready.output) ||
          !Array.isArray(ready.output.upstream_run_ids) || typeof ready.start_ms !== "number") continue;
      const readyMs = ready.start_ms;
      const upstream = [...new Set(ready.output.upstream_run_ids)];
      if (!upstream.length) continue;
      readyMarkers++;
      const boundVersions = isRecord(ready.output.upstream_report_versions)
        ? ready.output.upstream_report_versions : undefined;
      const sources = upstream.flatMap(runId => {
        const expected = typeof runId === "string" ? boundVersions?.[runId] : undefined;
        const source = published.filter(step => step.run_id === runId &&
          (!boundVersions || Array.isArray(expected) && isRecord(step.output) &&
            expected.includes(step.output.report_version_id)) &&
          typeof step.end_ms === "number" && step.end_ms <= readyMs)
          .sort((left, right) => Number(right.end_ms) - Number(left.end_ms))[0];
        return source ? [source] : [];
      }).sort((left, right) => Number(left.end_ms) - Number(right.end_ms));
      if (sources.length !== upstream.length) continue;
      linkedHandoffs++;
      const first = sources[0];
      const last = sources[sources.length - 1];
      const input = { ...group, subagent_phase: "analysis", job_id: ready.job_id, evidence_key: ready.evidence_key,
        upstream_run_ids: upstream, upstream_run_count: upstream.length };
      const spans = [
        ...(sources.length > 1 ? [["Wait for Analysis Prerequisites", first, last]] as const : []),
        ["Analysis Handoff Wait", last, ready],
      ] as const;
      for (const [name, origin, target] of spans) {
        const start = Number(origin.end_ms);
        const finish = Number(target === ready ? readyMs : target.end_ms);
        const startMono = origin.end_monotonic_seconds;
        const endMono = target === ready ? target.start_monotonic_seconds : target.end_monotonic_seconds;
        const monotonic = typeof startMono === "number" && typeof endMono === "number" && endMono >= startMono;
        const output = { outcome: "ready", duration_ms: monotonic ? Math.round((endMono - startMono) * 1000) : finish - start,
          duration_clock: monotonic ? "monotonic" : "wall" };
        startObservation(stageName(label.stage_kind, name), { input, output, metadata: reportMetadata({ ...input, ...output }) },
          { asType: "span", parentSpanContext: report.otelSpan.spanContext(), startTime: new Date(start) }).end(new Date(finish));
      }
    }
    const lastOutcome = (analysis ?? delivery)?.outcomes.at(-1);
    const selection: JsonObject = {};
    if (phases[0].role === "checkpoint_summary" && isRecord(lastOutcome) && lastOutcome.outcome === "completed") {
      const result = phases[0].steps.findLast(step => step.name === "checkpoint.publish")?.output;
      if (isRecord(result) && result.outcome === "completed") {
        if (typeof result.draft_used === "boolean") selection.draft_used = result.draft_used;
        for (const key of ["selected_step", "candidate_count", "failed_step_count"]) {
          const value = result[key];
          if (typeof value === "number" && Number.isSafeInteger(value) && value >= 0) selection[key] = value;
        }
      }
    }
    const summary = {
      ...selection,
      report_type: isDraft ? "checkpoint_draft" : phases[0].role === "checkpoint_summary" ? "checkpoint_only" : analysis ? "has_analysis" : "delivery_only",
      outcome: isRecord(lastOutcome) ? lastOutcome.outcome : undefined,
      error_code: isRecord(lastOutcome) ? lastOutcome.error_code : undefined,
      sampled_job_count: phases.reduce((total, phase) => total + phase.outcomes.length, 0),
      timing_dropped_count: droppedSpans,
      handoff_expected_count: readyMarkers,
      handoff_linked_count: linkedHandoffs,
      attempt_expected_count: attemptsExpected,
      attempt_capture_missing_count: attemptsMissingCapture,
      attempt_export_unconfirmed_count: attemptsUnconfirmed,
      attempt_background_flushed_count: attemptsFlushedInBackground,
    };
    report.update({ metadata: summary });
    finishReport(report, { phase_observation_types: phases.map(phase => phase.name), ...summary },
      new Date(Math.max(...phases.map(phase => phase.end))), Boolean(parent));
  } finally {
    await runtime.provider.shutdown();
  }
  return true;
}

function tracePayload(value: unknown, secrets: readonly string[]): unknown {
  const clean = redact(value, secrets);
  const serialized = JSON.stringify(clean);
  if (serialized === undefined) return null;
  const marked = serialized
    .replace(/data:[^;,"]{0,100};base64,[A-Za-z0-9+/=]+/g, "[inline media]")
    .replace(/https?:\/\/[^\s"\\]+/g, url =>
      /[?&](?:signature|sig|token|access_token|x-amz-signature|x-oss-signature)=/i.test(url)
        ? `${url.split("?")[0]}?[redacted]` : url);
  const { text, meta } = truncateText(marked);
  if (!meta.truncated) return marked === serialized ? clean : JSON.parse(marked);
  const marker = "\n[truncated]\n";
  const remaining = Math.max(0, text.length - marker.length);
  const tailLength = Math.floor(remaining / 3);
  return {
    preview: tailLength ? text.slice(0, remaining - tailLength) + marker + marked.slice(-tailLength) : text,
    ...meta,
  };
}

export class StageObservation {
  private readonly open = new Set<ChildObservation>();
  private closing?: Promise<void>;
  private modelCalls = 0;
  private toolCalls = 0;
  private submitRejections = 0;
  private bytesRead?: number;
  private storageRequests?: number;
  private cacheHits?: number;

  constructor(
    private readonly root: LangfuseSpan,
    private readonly shutdown: (outcome: StageOutcome, errorCode: string | undefined, counts: {
      model_call_count: number; tool_call_count: number;
    }) => Promise<void>,
    private readonly secrets: readonly string[],
    private readonly exportState: StageExportState,
    private readonly stage: Stage,
    private readonly phase: "Analysis" | "Delivery",
  ) {}

  async drainExport(): Promise<JsonObject> {
    return { status: (await this.exportState.completion) ?? "failed" };
  }

  wrapModel(runtime: ModelRuntime, deadlineMs?: number, deadline?: AbortSignal): void {
    const stream = runtime.streamSimple.bind(runtime);
    runtime.streamSimple = (model, context, options) => {
      if (this.closing) return stream(model, context, options);
      this.modelCalls++;
      const observation = observe(() => startObservation(stageName(this.stage, this.phase === "Delivery" ? "Draft Report" : "Analyze Results"), {
        input: tracePayload(traceModelInput(context), this.secrets),
        model: model.id, metadata: { provider: model.provider, deadline_ms: deadlineMs },
      }, { asType: "generation", parentSpanContext: this.root.otelSpan.spanContext(), startTime: new Date() }));
      if (!observation) return stream(model, context, options);
      this.open.add(observation);
      try {
        const started = performance.now();
        let providerRequestIds: string[] = [];
        let providerClientRequestId: string | undefined;
        let responseHeadersMs: number | undefined;
        const requestMetadata = () => ({
          provider_request_id: providerRequestIds[0],
          provider_request_ids: providerRequestIds.length > 1 ? providerRequestIds : undefined,
          provider_client_request_id: providerClientRequestId,
          response_headers_ms: responseHeadersMs,
        });
        const response = stream(model, context, {
          ...options,
          onResponse: (reply, responseModel) => {
            const headers = new Headers(reply.headers);
            const requestIds = ["x-request-id", "request-id", "x-gateway-request-id"]
              .flatMap(name => (headers.get(name) ?? "").split(",").map(value => value.trim()))
              .filter(value => /^[A-Za-z0-9_.:-]{1,128}$/.test(value));
            if (requestIds.length) providerRequestIds = [...new Set(requestIds)].slice(0, 4);
            const clientId = headers.get("x-client-request-id");
            if (clientId && /^[A-Za-z0-9_.:-]{1,128}$/.test(clientId)) providerClientRequestId = clientId;
            responseHeadersMs = Math.round(performance.now() - started);
            observe(() => observation.update({ metadata: requestMetadata() }));
            return options?.onResponse?.(reply, responseModel);
          },
        });
        const forwarded = createAssistantMessageEventStream();
        let firstResponseMs: number | undefined;
        let firstTextDeltaMs: number | undefined;
        // Pi's stream distributes each event to one consumer. Analysis uses result()
        // directly, so forward the source once for both Analysis and Delivery.
        const result = (async () => {
          try {
            for await (const event of response) {
              if ((event.type === "text_delta" || event.type === "thinking_delta" ||
                   event.type === "toolcall_delta") && event.delta) {
                if (firstResponseMs === undefined) {
                  firstResponseMs = Math.round(performance.now() - started);
                  observe(() => observation.update({ completionStartTime: new Date() }));
                }
                if (event.type === "text_delta" && firstTextDeltaMs === undefined) {
                  firstTextDeltaMs = Math.round(performance.now() - started);
                }
              }
              forwarded.push(event);
            }
            return await response.result();
          } finally {
            forwarded.end();
          }
        })();
        forwarded.result = () => result;
        void result.then(message => {
          if (!this.open.delete(observation)) return;
          const failed = message.stopReason === "error" || message.stopReason === "aborted";
          const provider_status = failed ? providerStatus(message) : undefined;
          const timeoutSource = failed
            ? options?.signal?.aborted
              ? deadline?.aborted ? "model_deadline" : "cancelled"
              : /^Model stream idle timeout: no generation progress for [0-9]+ms$/.test(message.errorMessage ?? "")
                ? "model_idle" : provider_status ? "provider" : "unknown"
            : undefined;
          observe(() => observation.update({
            model: message.model,
            metadata: {
              stop_reason: message.stopReason, first_text_delta_ms: firstTextDeltaMs,
              first_response_ms: firstResponseMs,
              ...requestMetadata(),
              timeout_source: timeoutSource,
              provider_status,
              retry_after_ms: provider_status === undefined ? undefined : providerRetryAfterMs(message),
            },
            output: tracePayload({ ...traceMessage(message), stop_reason: message.stopReason,
              ...(failed && message.errorMessage ? { error: message.errorMessage } : {}),
            }, this.secrets),
            usageDetails: message.usage ? buildUsageDetails(message.usage) : undefined,
            costDetails: message.usage ? buildCostDetails(message.usage) : undefined,
            ...(failed ? { level: "ERROR", statusMessage: message.stopReason } : {}),
          }));
          observe(() => observation.end(new Date()));
        }, error => this.fail(observation, "Model stream failed", error));
        return forwarded;
      } catch (error) {
        this.fail(observation, "Model stream failed", error);
        throw error;
      }
    };
  }

  async tool(name: string, args: JsonObject, execute: () => Promise<JsonValue>): Promise<JsonValue> {
    if (this.closing) return stageToolPayload(await execute());
    this.toolCalls++;
    const observation = observe(() => startObservation(name, {
      input: tracePayload(args, this.secrets),
      metadata: { tool_name: name, stage_kind: this.stage, action: toolLabel(this.stage, name, args).name },
    }, { asType: "tool", parentSpanContext: this.root.otelSpan.spanContext(), startTime: new Date() }));
    if (!observation) return stageToolPayload(await execute());
    this.open.add(observation);
    try {
      const raw = await execute();
      const result = stageToolPayload(raw);
      const metrics = isRecord(raw) && isRecord(raw._stage_observation) ? raw._stage_observation : {};
      const bytes_read = count(metrics.bytes_read);
      const storage_request_count = count(metrics.storage_request_count);
      const cache_hit = typeof metrics.cache_hit === "boolean" ? metrics.cache_hit : undefined;
      if (bytes_read !== undefined) this.bytesRead = (this.bytesRead ?? 0) + bytes_read;
      if (storage_request_count !== undefined) this.storageRequests = (this.storageRequests ?? 0) + storage_request_count;
      if (cache_hit !== undefined) this.cacheHits = (this.cacheHits ?? 0) + Number(cache_hit);
      const failed = isRecord(result) && Boolean(result.error);
      const code = failed ? stageToolErrorCode(metrics.error_code ?? result.error) : undefined;
      if (failed && name === "submit_report") this.submitRejections++;
      if (this.open.delete(observation)) {
        observe(() => observation.update({
          output: tracePayload(result, this.secrets),
          metadata: { error_code: code, bytes_read, storage_request_count, cache_hit },
          ...(failed ? { level: "ERROR" as const, statusMessage: "Stage tool rejected the request" } : {}),
        }));
        observe(() => observation.end(new Date()));
      }
      return result;
    } catch (error) {
      this.fail(observation, "Stage tool failed", error);
      throw error;
    }
  }

  finish(status: StageOutcome, result?: JsonObject, errorCode?: string): Promise<void> {
    return this.closing ??= this.close(status, result, errorCode);
  }

  private fail(observation: ChildObservation, statusMessage: string, error?: unknown): void {
    if (!this.open.delete(observation)) return;
    const provider_status = statusMessage === "Model stream failed" ? providerStatus(error) : undefined;
    observe(() => observation.update({
      level: "ERROR", statusMessage,
      ...(provider_status ? { metadata: { provider_status, timeout_source: "provider",
        retry_after_ms: providerRetryAfterMs(error) } } : {}),
      output: tracePayload({ error: error instanceof Error ? error.message : statusMessage }, this.secrets),
    }));
    observe(() => observation.end(new Date()));
  }

  private async close(status: StageOutcome, result?: JsonObject, errorCode?: string): Promise<void> {
    for (const observation of this.open) this.fail(observation, "Stage ended before observation completed");
    observe(() => this.root.update({
      output: tracePayload({ ...result, status }, this.secrets),
      metadata: {
        outcome: status, error_code: errorCode,
        model_calls: this.modelCalls, tool_calls: this.toolCalls, submit_rejections: this.submitRejections,
        bytes_read: this.bytesRead, storage_request_count: this.storageRequests, cache_hit_count: this.cacheHits,
      },
      ...(status === "completed" ? {} : {
        level: status === "error" ? "ERROR" : "WARNING", statusMessage: status,
      }),
    }));
    observe(() => this.root.end(new Date()));
    try {
      await this.shutdown(status, errorCode, {
        model_call_count: this.modelCalls, tool_call_count: this.toolCalls,
      });
    } catch {
      console.error("[pi-langfuse] Could not export stage observation");
    }
  }
}

function count(value: JsonValue | undefined): number | undefined {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= 0 ? value : undefined;
}

export function stageToolPayload(raw: JsonValue): JsonValue {
  if (!isRecord(raw) || !Object.hasOwn(raw, "_stage_observation")) return raw;
  const result = { ...raw };
  delete result._stage_observation;
  return result;
}
