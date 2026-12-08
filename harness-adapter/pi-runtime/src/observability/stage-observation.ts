import { createAssistantMessageEventStream, type Context, type Message } from "@earendil-works/pi-ai";
import type { ModelRuntime } from "@earendil-works/pi-coding-agent";
import { LangfuseOtelSpanAttributes, startObservation } from "@langfuse/tracing";
import type { LangfuseGeneration, LangfuseSpan, LangfuseTool } from "@langfuse/tracing";
import { isSpanContextValid, TraceFlags, type SpanContext } from "@opentelemetry/api";
import { RandomIdGenerator } from "@opentelemetry/sdk-trace-node";
import { isRecord, type JsonObject, type JsonValue } from "../protocol.js";
import type { JsonlRpcPeer } from "../rpc-peer.js";
import { buildCostDetails, buildUsageDetails, createRuntime, loadConfig, truncateText, type LangfuseConfig } from "./langfuse-plugin.js";
import { observationRunKind, redact } from "./recorder.js";

type StageMode = "stage_delivery" | "stage_analysis";
type ChildObservation = LangfuseGeneration | LangfuseTool;
export type StageOutcome = "completed" | "error" | "cancelled" | "superseded";
const REPORT_NAME = "Stage Report";
const TOOL_ERROR_CODES = new Set([
  "delivery_superseded", "missing_output", "invalid_output", "invalid_report",
  "invalid_report_metrics", "storage_unavailable", "credentials_required",
]);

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

function traceAttributes(config: LangfuseConfig, conversationId: JsonValue | undefined) {
  return {
    [LangfuseOtelSpanAttributes.TRACE_NAME]: REPORT_NAME,
    [LangfuseOtelSpanAttributes.TRACE_TAGS]: ["pi", ...(observationRunKind() === "scripted_test" ? ["scripted-test"] : [])],
    ...(typeof conversationId === "string" ? { [LangfuseOtelSpanAttributes.TRACE_SESSION_ID]: conversationId } : {}),
    ...(config.userId ? { [LangfuseOtelSpanAttributes.TRACE_USER_ID]: config.userId } : {}),
  };
}

function reportMetadata(input: JsonObject) {
  const userName = process.env.PYROMIND_OBSERVABILITY_USER_NAME?.trim();
  return { ...input, observation_schema_version: 2, run_kind: observationRunKind(), ...(userName ? { user_name: userName } : {}) };
}

function startReport(input: JsonObject, role: JsonValue | undefined, startTime?: Date): LangfuseSpan {
  return startObservation(REPORT_NAME, {
    input, output: { phase_observation_types: ["Analysis", "Delivery"] },
    metadata: { ...reportMetadata(input), subagent_role: role },
  }, { asType: "agent", startTime });
}

function startPhase(input: JsonObject, role: JsonValue | undefined, phase: string, parent: SpanContext, startTime?: Date): LangfuseSpan {
  return startObservation(phase, {
    input: { ...input, role }, output: { attempt_observation: `${phase} attempt` },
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
    const groupInput = {
      conversation_id: request.conversation_id,
      project_id: request.observation_project_id ?? evidence.project_id,
      plan_sequence: evidence.plan_sequence,
      stage_id: request.observation_stage_id ?? evidence.stage_id,
    };
    const grouped = request.stage_observation_grouped === true;
    const remoteParent = grouped
      ? parentContext(await peer.request("stage.observation.begin", {}, AbortSignal.timeout(500)))
      : undefined;
    const runtime = createRuntime(config, () => traceAttributes(config, request.conversation_id));
    const report = remoteParent ? undefined : startReport(groupInput, request.role);
    const phaseSpan = report && startPhase(groupInput, request.role, phase, report.otelSpan.spanContext());
    const attempt = startObservation(`${phase} attempt`, {
      input: tracePayload({ role: request.role, evidence }, secrets),
      metadata: {
        ...reportMetadata(groupInput),
        subagent_role: request.role,
        job_id: evidence.job_id,
        runner_attempt_id: request.runner_attempt_id,
        evidence_key: request.report_evidence_key,
        build_sha: /^[a-f\d]{7,40}$/i.test(config.release ?? "") ? config.release : undefined,
        run_id: evidence.run_id,
        run_ids: evidence.run_ids,
        subagent_phase: phase.toLowerCase(),
      },
    }, { asType: "agent", parentSpanContext: remoteParent ?? phaseSpan?.otelSpan.spanContext() });
    return new StageObservation(attempt, async (outcome, errorCode) => {
      const completed = grouped
        ? peer.request("stage.observation.end", { outcome, ...(errorCode ? { error_code: errorCode } : {}) }, AbortSignal.timeout(500))
          .catch(() => console.error("[pi-langfuse] Could not record stage completion"))
        : undefined;
      phaseSpan?.end();
      report?.end();
      await runtime.provider.shutdown();
      await completed;
    }, secrets);
  } catch {
    console.error("[pi-langfuse] Could not start stage observation");
    return undefined;
  }
}

export async function exportStageReport(request: JsonObject): Promise<void> {
  const config = loadConfig();
  if (!config || !Array.isArray(request.phases) || !request.phases.length) return;
  const groupInput = {
    conversation_id: request.conversation_id,
    project_id: request.project_id,
    plan_sequence: request.plan_sequence,
    stage_id: request.stage_id,
  };
  const root = parentContext({ traceId: request.trace_id, spanId: request.span_id });
  const phases = request.phases.map(phase => {
    if (!isRecord(phase) || (phase.name !== "Analysis" && phase.name !== "Delivery") ||
        typeof phase.start_ms !== "number" || typeof phase.end_ms !== "number" || phase.end_ms < phase.start_ms) {
      throw new Error("Invalid Stage Report phase timing");
    }
    const context = parentContext({ traceId: root.traceId, spanId: phase.span_id });
    return {
      name: phase.name, role: phase.role, start: phase.start_ms, end: phase.end_ms,
      spanId: context.spanId, runners: Array.isArray(phase.runners) ? phase.runners : [],
    };
  });
  const spanIds = [root.spanId, ...phases.map(phase => phase.spanId)];
  const idGenerator = new RandomIdGenerator();
  const runtime = createRuntime(config, () => traceAttributes(config, request.conversation_id), undefined, true, {
    generateTraceId: () => root.traceId,
    generateSpanId: () => spanIds.shift() ?? idGenerator.generateSpanId(),
  });
  try {
    const report = startReport(groupInput, phases[0].role, new Date(Math.min(...phases.map(phase => phase.start))));
    const phaseSpans = phases.map(phase =>
      startPhase(groupInput, phase.role, phase.name, report.otelSpan.spanContext(), new Date(phase.start)));
    for (const [index, phase] of phases.entries()) {
      const span = phaseSpans[index];
      for (const runner of phase.runners) {
        if (!isRecord(runner) || typeof runner.start_ms !== "number" ||
            typeof runner.end_ms !== "number" || runner.start_ms < phase.start ||
            runner.end_ms > phase.end || runner.end_ms < runner.start_ms) continue;
        const metadata = {
          runner_attempt_id: runner.runner_attempt_id, evidence_key: runner.evidence_key,
          job_id: runner.job_id, run_id: runner.run_id, outcome: runner.outcome, error_code: runner.error_code,
          timeout_source: runner.timeout_source, duration_ms: runner.duration_ms,
          export_wait_ms: runner.export_wait_ms, deadline_ms: runner.deadline_ms,
          runner_ready_ms: runner.ready_ms, runner_observation_done_ms: runner.observation_done_ms,
        };
        const host = startObservation("runner.host", {
          metadata: reportMetadata(metadata),
          ...(runner.outcome === "error" ? { level: "ERROR" as const } : {}),
        }, { asType: "span", parentSpanContext: span.otelSpan.spanContext(), startTime: new Date(runner.start_ms) });
        if (typeof runner.ready_ms === "number" && runner.ready_ms >= runner.start_ms &&
            runner.ready_ms <= runner.end_ms) {
          startObservation("runner.startup", {}, {
            asType: "span", parentSpanContext: host.otelSpan.spanContext(), startTime: new Date(runner.start_ms),
          }).end(new Date(runner.ready_ms));
        }
        host.end(new Date(runner.end_ms));
      }
      span.end(new Date(phase.end));
    }
    report.end(new Date(Math.max(...phases.map(phase => phase.end))));
  } finally {
    await runtime.provider.shutdown();
  }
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

  constructor(
    private readonly root: LangfuseSpan,
    private readonly shutdown: (outcome: StageOutcome, errorCode?: string) => Promise<void>,
    private readonly secrets: readonly string[],
  ) {}

  wrapModel(runtime: ModelRuntime, deadlineMs?: number): void {
    const stream = runtime.streamSimple.bind(runtime);
    runtime.streamSimple = (model, context, options) => {
      if (this.closing) return stream(model, context, options);
      this.modelCalls++;
      const observation = observe(() => this.root.startObservation("LLM Call", {
        input: tracePayload(traceModelInput(context), this.secrets),
        model: model.id, metadata: { provider: model.provider, deadline_ms: deadlineMs },
      }, { asType: "generation" }));
      if (!observation) return stream(model, context, options);
      this.open.add(observation);
      try {
        const started = performance.now();
        const response = stream(model, context, options);
        const forwarded = createAssistantMessageEventStream();
        let firstResponse = false;
        let firstTextDeltaMs: number | undefined;
        // Pi's stream distributes each event to one consumer. Analysis uses result()
        // directly, so forward the source once for both Analysis and Delivery.
        const result = (async () => {
          try {
            for await (const event of response) {
              if ((event.type === "text_delta" || event.type === "thinking_delta" ||
                   event.type === "toolcall_delta") && event.delta) {
                if (!firstResponse) {
                  firstResponse = true;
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
          const timeoutSource = failed
            ? options?.signal?.aborted
              ? deadlineMs === undefined ? "cancelled" : "model_deadline"
              : /^Model stream idle timeout: no generation progress for [0-9]+ms$/.test(message.errorMessage ?? "")
                ? "model_idle" : "unknown"
            : undefined;
          observe(() => observation.update({
            model: message.model,
            metadata: {
              stop_reason: message.stopReason, first_text_delta_ms: firstTextDeltaMs,
              timeout_source: timeoutSource,
            },
            output: tracePayload({ ...traceMessage(message), stop_reason: message.stopReason,
              ...(failed && message.errorMessage ? { error: message.errorMessage } : {}),
            }, this.secrets),
            usageDetails: message.usage ? buildUsageDetails(message.usage) : undefined,
            costDetails: message.usage ? buildCostDetails(message.usage) : undefined,
            ...(failed ? { level: "ERROR", statusMessage: message.stopReason } : {}),
          }));
          observe(() => observation.end());
        }, error => this.fail(observation, "Model stream failed", error));
        return forwarded;
      } catch (error) {
        this.fail(observation, "Model stream failed", error);
        throw error;
      }
    };
  }

  async tool(name: string, args: JsonObject, execute: () => Promise<JsonValue>): Promise<JsonValue> {
    if (this.closing) return execute();
    this.toolCalls++;
    const observation = observe(() => this.root.startObservation(`Tool: ${name}`, {
      input: tracePayload(args, this.secrets),
      metadata: { tool_name: name },
    }, { asType: "tool" }));
    if (!observation) return execute();
    this.open.add(observation);
    try {
      const result = await execute();
      const failed = isRecord(result) && Boolean(result.error);
      const code = failed ? stageToolErrorCode(result.error) : undefined;
      if (failed && name === "submit_report") this.submitRejections++;
      if (this.open.delete(observation)) {
        observe(() => observation.update({
          output: tracePayload(result, this.secrets),
          metadata: { error_code: code },
          ...(failed ? { level: "ERROR" as const, statusMessage: "Stage tool rejected the request" } : {}),
        }));
        observe(() => observation.end());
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
    observe(() => observation.update({
      level: "ERROR", statusMessage,
      output: tracePayload({ error: error instanceof Error ? error.message : statusMessage }, this.secrets),
    }));
    observe(() => observation.end());
  }

  private async close(status: StageOutcome, result?: JsonObject, errorCode?: string): Promise<void> {
    for (const observation of this.open) this.fail(observation, "Stage ended before observation completed");
    observe(() => this.root.update({
      output: tracePayload({ ...result, status }, this.secrets),
      metadata: {
        outcome: status, error_code: errorCode,
        model_calls: this.modelCalls, tool_calls: this.toolCalls, submit_rejections: this.submitRejections,
      },
      ...(status === "completed" ? {} : {
        level: status === "error" ? "ERROR" : "WARNING", statusMessage: status,
      }),
    }));
    observe(() => this.root.end());
    let timer: NodeJS.Timeout | undefined;
    try {
      await Promise.race([
        this.shutdown(status, errorCode),
        new Promise<void>(resolve => { timer = setTimeout(resolve, 3000); }),
      ]);
    } catch {
      console.error("[pi-langfuse] Could not export stage observation");
    } finally {
      clearTimeout(timer);
    }
  }
}
