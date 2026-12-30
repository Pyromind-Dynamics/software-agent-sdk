import { createHash } from "node:crypto";
import { appendFile, mkdir, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { isRecord } from "../protocol.js";
import { TraceFlags, type SpanContext } from "@opentelemetry/api";
import type { LangfuseGeneration, LangfuseSpan, LangfuseTool } from "@langfuse/tracing";
import { stageName, workflowName, type Stage } from "./echomind-names.js";
import { startObservation } from "@langfuse/tracing";

const SECRET_FIELD = /^(authorization|cookie|set-cookie|api[-_]?key|.*secret.*|.*password.*|(?:access|refresh|auth)[-_]?token|token|thinkingSignature)$/i;
const MAX_CONTENT_BYTES = 2 * 1024 * 1024;
const MAX_RUN_BYTES = 32 * 1024 * 1024;
const MAX_PENDING = 64;

export function observationRunKind(): "scripted_test" | "live" {
  return process.env.PYROMIND_OBSERVABILITY_RUN_KIND === "scripted_test" ? "scripted_test" : "live";
}

export function redact(value: string, secrets?: readonly string[]): string;
export function redact(value: unknown, secrets?: readonly string[]): unknown;
export function redact(value: unknown, secrets: readonly string[] = []): unknown {
  if (typeof value === "string") {
    let text = value.replace(/\b(?:[sp]k-lf-|sk-or-v1-|sk-)[\w-]+\b/g, "[REDACTED]");
    for (const secret of secrets) if (secret.length >= 8) text = text.split(secret).join("[REDACTED]");
    // Only credential-shaped Bearer values, not prose such as "Bearer token
    // for the gateway" in a tool description.
    text = text.replace(/\b(Bearer|Basic)\s+[A-Za-z0-9._~+/-]{16,}=*/gi, "$1 [REDACTED]");
    text = text.replace(/(^|[\r\n])(\s*(?:authorization|proxy-authorization|cookie|set-cookie)\s*:\s*)[^\r\n]+/gi, "$1$2[REDACTED]");
    return text.replace(/("(?:authorization|cookie|set-cookie|api[-_]?key|password|secret|(?:access|refresh|auth)[-_]?token)"\s*:\s*)"(?:[^"\\]|\\.)*"/gi, '$1"[REDACTED]"');
  }
  if (Array.isArray(value)) return value.map((entry) => redact(entry, secrets));
  if (value && typeof value === "object") return Object.fromEntries(
    Object.entries(value).map(([key, entry]) => [
      key,
      // A schema property such as {"api_key": {"type": "string"}} is a
      // definition, not a credential. Redact scalar values only and recurse
      // into objects so recorded tool definitions stay comparable to the
      // request the provider actually received.
      SECRET_FIELD.test(key) && (entry === null || typeof entry !== "object")
        ? "[REDACTED]"
        : redact(entry, secrets),
    ]),
  );
  return value;
}

// Count Unicode characters in the compact provider payload, not estimated tokens.
export function inputBreakdown(messages: unknown, tools: unknown) {
  const size = (value: unknown) => {
    if (value === undefined) return 0;
    const text = JSON.stringify(value);
    return text.length - (text.match(/[\uD800-\uDBFF][\uDC00-\uDFFF]/g)?.length ?? 0);
  };
  const result = { system: 0, user: 0, assistant: 0, tool_calls: 0, tool_results: 0,
    tool_definitions: size(tools), other: 0, total: size(messages) + size(tools) };
  if (!Array.isArray(messages)) return;
  for (const message of messages) {
    if (!isRecord(message)) continue;
    const length = size(message);
    if (message.role === "tool") result.tool_results += length;
    if (message.role === "system" || message.role === "developer") result.system += length;
    if (message.role === "user") result.user += length;
    if (message.role === "assistant") {
      const calls = size(message.tool_calls);
      result.tool_calls += calls;
      result.assistant += length - calls;
    }
  }
  result.other = result.total - result.system - result.user - result.assistant -
    result.tool_calls - result.tool_results - result.tool_definitions;
  return result;
}

export type HookOutcome = "no_operation" | "blocked" | "modified";
type Observation = LangfuseSpan | LangfuseGeneration | LangfuseTool;

export function classifyHookResult(result: unknown): HookOutcome {
  if (result === undefined || result === null) return "no_operation";
  if (typeof result === "object" && "block" in result && result.block === true) return "blocked";
  return "modified";
}

export interface RecorderOptions {
  echoMindProfile?: "manager" | "chat";
  conversationId: string;
  directory: string;
  secrets: string[];
  snapshot: unknown;
  evidenceBaseUrl?: string;
  readFile?: (path: string, limit: number) => Promise<Buffer>;
}

export interface WorkflowDiagnosisResult {
  status: "completed" | "reused" | "cancelled" | "unavailable";
  result?: string;
}

export function observationParent(trace: unknown) {
  if (!trace || typeof trace !== "object" || !("trace_id" in trace) || !("parent_span_id" in trace) ||
      typeof trace.trace_id !== "string" || !/^[a-f0-9]{32}$/.test(trace.trace_id) || /^0+$/.test(trace.trace_id) ||
      typeof trace.parent_span_id !== "string" || !/^[a-f0-9]{16}$/.test(trace.parent_span_id) || /^0+$/.test(trace.parent_span_id)) return;
  return {
    context: { traceId: trace.trace_id, spanId: trace.parent_span_id, traceFlags: TraceFlags.SAMPLED, isRemote: true },
    stage: "stage_kind" in trace && typeof trace.stage_kind === "string" ? trace.stage_kind : undefined,
    name: "trace_name" in trace ? workflowName(trace.trace_name) : undefined,
  };
}

export interface WorkflowCallbackObservation {
  traceContext: {trace_id: string; parent_span_id: string; trace_name?: string};
  diagnose(role: string, work: () => Promise<WorkflowDiagnosisResult>): Promise<WorkflowDiagnosisResult>;
  finish(status: string): void;
}

export class ObservationRecorder {
  root?: LangfuseSpan;
  parentContext?: SpanContext;
  parentStage?: string;
  parentTraceName?: string;
  private stage?: Stage;
  generation?: LangfuseGeneration;
  startWorkflowCallback?: (notificationId: string, details: Record<string, unknown>, trace?: unknown) => WorkflowCallbackObservation;
  private readonly tools = new Map<string, LangfuseTool>();
  private readonly recordedToolNames = new Map<string, string>();
  private readonly hookChecks = new Map<string, unknown[]>();
  private readonly blockedCalls = new Set<string>();
  private readonly snapshotReads = new Set<string>();
  private readonly pending = new Set<Promise<void>>();
  private readonly evidenceWrites = new Map<Observation, Promise<void>[]>();
  private readonly reads = new Map<string, { path: string; text: string; evidence: unknown }>();
  private bytes = 0;
  private runId?: string;
  private gaps = 0;
  private readonly gapReasons = new Set<string>();
  private finished = false;
  private requestCount = 0;
  private projection?: Record<string, unknown>;
  contextReport?: () => Record<string, unknown>;
  private readonly hookOutcomes: Record<string, number> = {};
  private readonly fileOperations: Array<{
    operation: string;
    path: string;
    failed: boolean;
    execution_state: "blocked_before_execution" | "execution_returned";
    returned_content_sha256?: string;
    returned_content_bytes?: number;
  }> = [];

  constructor(private readonly options: RecorderOptions) {}

  get echoMindProfile() { return this.options.echoMindProfile; }
  get conversationId(): string { return this.options.conversationId; }

  begin(runId: string, trace?: unknown): void {
    this.root = undefined;
    this.generation = undefined;
    this.tools.clear();
    this.recordedToolNames.clear();
    this.hookChecks.clear();
    this.blockedCalls.clear();
    this.snapshotReads.clear();
    const parent = observationParent(trace);
    this.parentContext = parent?.context;
    this.parentStage = parent?.stage;
    this.parentTraceName = parent?.name;
    this.stage = undefined;
    this.runId = runId;
    this.bytes = 0;
    this.gaps = 0;
    this.gapReasons.clear();
    this.finished = false;
    this.requestCount = 0;
    this.projection = undefined;
    for (const key of Object.keys(this.hookOutcomes)) delete this.hookOutcomes[key];
    this.fileOperations.length = 0;
    this.reads.clear();
  }

  safe(value: unknown): unknown { return redact(value, this.options.secrets); }

  attach(root: LangfuseSpan, stage?: Stage): void {
    this.root = root;
    this.stage = stage;
    root.update({ metadata: {
      conversation_id: this.options.conversationId, run_id: this.runId ?? "unassigned",
      instrumentation_version: "pyromind-lf-a2",
      run_kind: observationRunKind(),
      usage_source: observationRunKind() === "scripted_test" ? "scripted_test_values_not_actual_consumption" : "provider_reported_when_available",
      coverage: {
        provider_request: "after_extension_payload_handlers",
        hooks: ["no-progress-guard", "tool-result-status"],
        python_steps: this.parentContext ? "product_turn_boundary" : "not_instrumented", platform_tasks: "not_instrumented",
        subagents: "not_verified", third_party_hooks: "external_behavior_only",
      },
    } });
    this.fact("Harness snapshot", this.options.snapshot);
  }

  toolScope(scope: string, counts: { available: number; enabled: number }, catalog: string): void {
    this.attempt(() => this.root?.update({ metadata: {
      tool_catalog: catalog, tool_scope: scope, available_tool_count: counts.available, enabled_tool_count: counts.enabled,
    } }));
  }

  toolStarted(id: string, tool: LangfuseTool, name?: string): void {
    this.tools.set(id, tool);
    this.recordedToolNames.delete(id);
    // The extension and the product event subscriber consume the same end
    // event in either order. Keep only the tool name until the subscriber
    // takes it, never tool arguments, outputs or a reference to the span.
    if (this.echoMindProfile === "manager" && name && tool.otelSpan.isRecording()) {
      this.recordedToolNames.set(id, name);
    }
  }
  takeRecordedToolName(id: string): string | undefined {
    const name = this.recordedToolNames.get(id);
    this.recordedToolNames.delete(id);
    return name;
  }
  toolEnded(id: string): void {
    const tool = this.tools.get(id);
    const checks = this.hookChecks.get(id) ?? [];
    if (tool && checks.length) this.storeOn(tool, { hook_checks: checks }, "hook_checks_evidence");
    this.hookChecks.delete(id);
    this.blockedCalls.delete(id);
    this.tools.delete(id);
  }

  hook<T>(name: string, event: string, input: unknown, callId: string, invoke: () => T): T {
    const parent = event === "tool_result" ? this.tools.get(callId) ?? this.root : this.root;
    if (!parent) return invoke();
    const startedAt = new Date();
    const record = (outcome: HookOutcome | "exception", result: unknown) => {
      this.hookOutcomes[`${name}:${event}:${outcome}`] = (this.hookOutcomes[`${name}:${event}:${outcome}`] ?? 0) + 1;
      const detail = this.safe({ name, event, input, outcome, result, tool_call_id: callId,
        started_at: startedAt.toISOString(), duration_ms: Date.now() - startedAt.getTime() });
      const checks = this.hookChecks.get(callId) ?? [];
      checks.push(detail);
      this.hookChecks.set(callId, checks);
      if (outcome === "blocked") this.blockedCalls.add(callId);
      if (outcome === "no_operation") return;
      this.attempt(() => {
        const obs = startObservation(`Hook: ${name}`, {
          input: this.safe({ event, input, tool_call_id: callId }),
          output: this.safe({ outcome, result }),
          ...(outcome === "exception" ? { level: "ERROR" as const, statusMessage: "Hook threw" } : {}),
        }, { asType: "span", startTime: startedAt, parentSpanContext: parent.otelSpan.spanContext() });
        this.storeOn(obs, detail, "hook_evidence");
        this.endObservation(obs);
      });
    };
    try {
      const result = invoke();
      this.attempt(() => record(classifyHookResult(result), result ?? null));
      return result;
    } catch (error) {
      this.attempt(() => record("exception", String(error)));
      throw error;
    }
  }

  contextProjection(stats: Record<string, unknown>): void {
    this.projection = stats;
  }

  request(payload: unknown): void {
    const observation = this.generation;
    if (!observation) return;
    this.requestCount += 1;
    const raw = JSON.stringify(payload);
    const clean = this.safe(payload);
    const serialized = JSON.stringify(clean);
    const hash = createHash("sha256").update(serialized).digest("hex");
    const request = clean && typeof clean === "object" ? clean as Record<string, unknown> : {};
    const { messages, tools, ...parameters } = request;
    const skillContext = [...this.reads.values()].map(read => ({
      path: read.path, read_evidence: read.evidence,
      returned_text_present: serialized.includes(JSON.stringify(read.text).slice(1, -1)),
    }));
    this.attempt(() => observation.update({
      input: Array.isArray(messages) ? messages : clean,
      metadata: {
        request_source: "provider_onPayload_after_extensions",
        request_sha256: hash,
        provider_payload_sha256: createHash("sha256").update(raw).digest("hex"),
        redaction_changed: raw !== serialized,
        evidence_url: this.evidenceUrl(hash),
        request_parameters: parameters,
        context_projection: this.projection,
        input_characters: isRecord(payload) ? inputBreakdown(payload.messages, payload.tools) : undefined,
        tool_definitions_count: Array.isArray(tools) ? tools.length : 0,
        tool_definitions_source: "complete provider payload in request_evidence",
        skill_context: skillContext,
        skill_context_interpretation: "exact returned text match only; not proof of compliance",
        run_kind: observationRunKind(),
        usage_source: observationRunKind() === "scripted_test" ? "scripted_test_values_not_actual_consumption" : "provider_reported_when_available",
      },
    }));
    this.storeOn(observation, clean, "request_evidence");
  }

  private evidenceUrl(hash: string): string | undefined {
    const base = (this.options.evidenceBaseUrl ?? process.env.PYROMIND_OBSERVABILITY_API_BASE)?.trim().replace(/\/$/, "");
    return base
      ? `${base}/api/v2/pyromind/conversations/${encodeURIComponent(this.options.conversationId)}/execution-evidence/${hash}`
      : undefined;
  }

  beginCompletionReview(source: "model" | "registered_report", messageCount?: number) {
    const start = performance.now();
    let review: LangfuseSpan | undefined;
    this.attempt(() => {
      const name = this.stage ? stageName(this.stage, "Completion Review") : "Completion Review";
      review = this.root?.startObservation(name, {
        input: { source, ...(messageCount === undefined ? {} : { message_count: messageCount }) },
        metadata: { stage_kind: this.stage, source },
      });
    });
    return (decision: "settle" | "continue" | "error") => {
      const span = review;
      if (!span) return;
      review = undefined;
      this.attempt(() => span.update({
        output: { decision, elapsed_ms: Math.round(performance.now() - start) },
        ...(decision === "error" ? { level: "ERROR" as const } : {}),
      }));
      this.endObservation(span);
    };
  }

  fact(name: string, input: unknown, parent = this.root): void {
    if (!parent) return;
    this.attempt(() => {
      const clean = this.safe(input);
      const action = name === "Turn outcome" ? "Turn Summary" : name === "Harness snapshot" ? "Session Configuration"
        : name === "Artifact snapshot: before" ? "Artifact Before Change" : "Artifact After Change";
      const obs = parent.startObservation(this.stage ? stageName(this.stage, action) : name, this.stage
        ? { input: { stage_kind: this.stage, action }, output: clean, metadata: { stage_kind: this.stage } }
        : { input: clean });
      this.storeOn(obs, clean, "evidence");
      this.endObservation(obs);
    });
  }

  async captureFile(path: string, phase: "initial" | "final", callId: string): Promise<void> {
    const read = this.options.readFile;
    if (!read || !this.root) return;
    const key = `${callId}:${phase}`;
    if (this.snapshotReads.has(key)) return;
    this.snapshotReads.add(key);
    const snapshot = (value: unknown) => this.fact(`Artifact snapshot: ${phase === "initial" ? "before" : "after"}`, value, this.tools.get(callId) ?? this.root);
    let timer: ReturnType<typeof setTimeout> | undefined;
    try {
      const limit = 1024 * 1024;
      const buffer = await Promise.race([read(path, limit), new Promise<never>((_, reject) => {
        timer = setTimeout(() => reject(new Error("artifact_read_timeout")), 1500);
      })]);
      let content: string;
      try {
        content = new TextDecoder("utf-8", { fatal: true }).decode(buffer);
        if (content.includes("\u0000")) throw new Error("binary_content");
      } catch {
        snapshot({
          path, phase, tool_call_id: callId, exists: true,
          source: "execution-filesystem-read", original_bytes_observed: buffer.length,
          complete: false, content_omitted: "unsupported_binary_or_partial_utf8",
        });
        this.gap("artifact_content_unsupported");
        return;
      }
      snapshot({
        path, phase, tool_call_id: callId, exists: true,
        source: "execution-filesystem-read", content,
        original_bytes_observed: buffer.length, complete: buffer.length < limit,
      });
      if (buffer.length >= limit) this.gap("artifact_read_limit");
    } catch (error) {
      const missing = error instanceof Error && "code" in error && error.code === "ENOENT";
      snapshot({ path, phase, tool_call_id: callId,
        exists: missing ? false : "unknown", source: "execution-filesystem-read",
        error: missing ? "not_found" : "read_failed" });
      if (!missing) this.gap("artifact_read_failed");
    } finally { if (timer) clearTimeout(timer); }
  }

  toolResult(name: string, args: unknown, content: unknown, failed: boolean, callId: string): void {
    const tool = this.tools.get(callId);
    const blocked = this.blockedCalls.has(callId);
    this.attempt(() => tool?.update({ metadata: {
      execution_state: blocked ? "blocked_before_execution" : "execution_returned",
      hook_checks: this.safe(this.hookChecks.get(callId) ?? []),
    } }));
    if (!args || typeof args !== "object") return;
    const record = args as Record<string, unknown>;
    const path = typeof record.path === "string" ? record.path : undefined;
    if (!path || !["read", "write", "edit"].includes(name)) return;
    const blocks = Array.isArray(content) ? content : [];
    const text = blocks.map((block) => block?.type === "text" ? block.text : "").join("\n");
    const cleanText = String(this.safe(text));
    const written = typeof record.content === "string"
      ? record.content
      : typeof record.new_str === "string"
        ? record.new_str
        : typeof record.newText === "string"
          ? record.newText
          : undefined;
    this.fileOperations.push({
      operation: name,
      path,
      failed,
      execution_state: blocked ? "blocked_before_execution" : "execution_returned",
      ...(name === "read" ? {
        returned_content_sha256: createHash("sha256").update(cleanText).digest("hex"),
        returned_content_bytes: Buffer.byteLength(cleanText),
      } : {}),
      ...(name !== "read" && written !== undefined ? {
        written_content_sha256: createHash("sha256").update(written).digest("hex"),
        written_content_bytes: Buffer.byteLength(written),
      } : {}),
    });
    const skill = path.includes(".agents/skills/") || path.endsWith("SKILL.md");
    const evidence = {
      operation: name, path, arguments: args, returned_content: content,
      failed, execution_state: blocked ? "blocked_before_execution" : "execution_returned",
      file_kind: skill ? "skill" : "workspace_file",
      scope: "tool-returned content; read may be a partial excerpt",
      artifact_verification: name === "read" ? "returned_content" : "not_independently_verified",
    };
    if (tool) {
      this.attempt(() => tool.update({ metadata: {
        file_kind: skill ? "skill" : "workspace_file", file_path: path,
        skill_read_state: skill ? blocked ? "blocked" : failed ? "failed" : "returned_content" : undefined,
      } }));
      this.storeOn(tool, evidence, "file_evidence");
    }
    if (skill && name === "read" && !failed) {
      this.reads.set(path, {
        path,
        text: cleanText,
        evidence: {
          tool_call_id: callId,
          returned_content_sha256: createHash("sha256").update(cleanText).digest("hex"),
          reference_source: "file_evidence on the corresponding tool; check its storage status",
        },
      });
    }
  }

  async finish(outcome: {
    status: "completed" | "error" | "cancelled";
    stop_reason?: string;
    had_observed_errors?: boolean;
  } = { status: "completed" }): Promise<void> {
    if (this.finished) return;
    this.finished = true;
    // Settle content saves first so the outcome reports the bytes this turn
    // actually persisted, not only the saves that happened to finish early.
    await this.flush();
    this.fact("Turn outcome", {
      status: outcome.status,
      execution_status: outcome.status,
      had_observed_errors: outcome.had_observed_errors ?? false,
      business_result: "not_evaluated_by_observer",
      run_kind: observationRunKind(),
      ...(outcome.stop_reason ? { stop_reason: outcome.stop_reason } : {}),
      model_requests: this.requestCount,
      ...(this.contextReport && { context_system: this.contextReport() }),
      hook_outcomes: { ...this.hookOutcomes },
      unassociated_hook_checks: [...this.hookChecks].map(([tool_call_id, checks]) => ({ tool_call_id, checks })),
      file_operations: [...this.fileOperations],
      skills_read: [...this.reads.keys()],
      observation_gaps: this.gaps,
      gap_reasons: [...this.gapReasons],
      saved_bytes: this.bytes,
      scope: {
        turn_boundary: this.parentContext ? "pi execution linked to python product turn; tool internals not instrumented" : "pi agent turn only; python product steps are outside this recorder",
        artifacts: "tool-returned content and bounded independent snapshots of public_data text files passed to read/write/edit; other paths and tool internals are outside scope",
        hooks: ["no-progress-guard", "tool-result-status"],
      },
    });
    await this.flush();
    this.attempt(() => this.root?.update({ metadata: {
      observation_gaps: this.gaps, gap_reasons: [...this.gapReasons], capture_state: this.pending.size ? "upload_or_storage_pending" : this.gaps ? "partial" : "recorded_with_declared_scope",
    } }));
    this.generation = undefined;
    this.tools.clear();
    this.recordedToolNames.clear();
  }

  async flush(): Promise<void> {
    let timer: ReturnType<typeof setTimeout> | undefined;
    try { await Promise.race([Promise.allSettled([...this.pending]), new Promise<void>((resolve) => { timer = setTimeout(resolve, 1500); })]); }
    finally { if (timer) clearTimeout(timer); }
    if (this.pending.size) this.gap("storage_flush_timeout");
  }

  gap(reason: string, error?: unknown): void {
    this.gaps += 1;
    this.gapReasons.add(reason);
    const entry = JSON.stringify(this.safe({ time: new Date().toISOString(), conversation_id: this.options.conversationId,
      run_id: this.runId, reason, error: error === undefined ? undefined : String(error) }));
    process.stderr.write(`[observability] ${entry}\n`);
    void mkdir(this.options.directory, { recursive: true, mode: 0o700 }).then(() =>
      appendFile(join(this.options.directory, "failures.jsonl"), entry + "\n", { mode: 0o600 }),
    ).catch(() => {});
  }

  private attempt(invoke: () => void): void { try { invoke(); } catch (error) { this.gap("record_failed", error); } }

  endObservation(observation: Observation): void {
    const endTime = new Date();
    const writes = this.evidenceWrites.get(observation) ?? [];
    this.evidenceWrites.delete(observation);
    if (!writes.length) { this.attempt(() => observation.end(endTime)); return; }
    const end = Promise.allSettled(writes).then(() => this.attempt(() => observation.end(endTime)));
    this.pending.add(end);
    void end.finally(() => this.pending.delete(end));
  }

  private storeOn(observation: Observation, value: unknown, field: string): void {
    const write = this.schedule(async () => {
      let evidence: unknown;
      try { evidence = await this.save(value); }
      catch (error) {
        this.gap("content_save_failed", error);
        evidence = { status: "not_saved", reason: "content_save_failed" };
      }
      this.attempt(() => observation.update({ metadata: { [field]: evidence } }));
      if (evidence && typeof evidence === "object" && "status" in evidence && evidence.status === "not_saved") {
        this.attempt(() => observation.startObservation("Evidence unavailable", {
          level: "WARNING", input: { field }, output: evidence,
        }).end());
      }
    });
    if (write) {
      const writes = this.evidenceWrites.get(observation) ?? [];
      writes.push(write);
      this.evidenceWrites.set(observation, writes);
    } else {
      this.attempt(() => observation.update({ metadata: {
        [field]: { status: "not_saved", reason: "storage_queue_full" },
      } }));
    }
  }

  private schedule(invoke: () => Promise<void>): Promise<void> | undefined {
    if (this.pending.size >= MAX_PENDING) { this.gap("storage_queue_full"); return; }
    const promise = invoke().catch((error) => this.gap("content_save_failed", error));
    this.pending.add(promise);
    void promise.finally(() => this.pending.delete(promise));
    return promise;
  }

  private async save(value: unknown): Promise<unknown> {
    const text = JSON.stringify(this.safe(value));
    const size = Buffer.byteLength(text);
    const hash = createHash("sha256").update(text).digest("hex");
    if (size > MAX_CONTENT_BYTES || this.bytes + size > MAX_RUN_BYTES) {
      this.gap("content_budget");
      return { status: "not_saved", reason: "content_budget", bytes: size, sha256: hash };
    }
    this.bytes += size;
    await mkdir(this.options.directory, { recursive: true, mode: 0o700 });
    await writeFile(join(this.options.directory, hash + ".json"), text, { mode: 0o600, flag: "wx" }).catch((error: NodeJS.ErrnoException) => { if (error.code !== "EEXIST") throw error; });
    return { status: "saved", sha256: hash, bytes: size, local_reference: `.observability/${hash}.json`,
      url: this.evidenceUrl(hash) };
  }
}
