// Adapted from @langfuse/pi-observability-plugin 0.1.2 (MIT).
// Upstream: https://github.com/langfuse/pi-observability-plugin
// License is preserved in ./LICENSE.
import { generationLabel, knownStage, stageName, toolLabel, turnLabel, workflowToolMetrics, type Stage } from "./echomind-names.js";
import type { ObservationRecorder } from "./recorder.js";
import type { TerminalToolDetails } from "../terminal-tool.js";
import { observationParent, observationRunKind, redact } from "./recorder.js";

import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { type ExtensionAPI, type ExtensionContext, getAgentDir } from "@earendil-works/pi-coding-agent";
import { LangfuseSpanProcessor } from "@langfuse/otel";
import {
  type LangfuseSpan,
  type LangfuseGeneration,
  LangfuseOtelSpanAttributes,
  type LangfuseTool,
  getLangfuseTracerProvider,
  setLangfuseTracerProvider,
  startObservation,
} from "@langfuse/tracing";
import { type SpanContext, TraceFlags } from "@opentelemetry/api";
import { AlwaysOnSampler, NodeTracerProvider, type IdGenerator } from "@opentelemetry/sdk-trace-node";

const EXTENSION_NAME = "@langfuse/pi-observability-plugin";
const EXTENSION_VERSION = "0.1.2";
const ROOT_OBSERVATION_NAME = "Conversational Turn";
const SUBAGENT_ROOT_OBSERVATION_NAME = "Subagent Turn";
const TRACE_NAME = "Pi Turn";
const GENERATION_PREFIX = "LLM Call";
const COMPACTION_OBSERVATION_NAME = "Compaction";
const BRANCH_SUMMARY_OBSERVATION_NAME = "Branch Summary";
const TOOL_USAGE_OBSERVATION_NAME = "Tool LLM Usage";
const BASE_TAGS = ["pi"];
const MAX_CHARS = Number(process.env.PI_LANGFUSE_MAX_CHARS ?? "20000");

// A data: URI is only worth emitting if the processor swaps it for a media
// reference; with uploads off it stays in the span as full base64.
const EMIT_IMAGE_MEDIA = (() => {
  const raw = process.env.LANGFUSE_MEDIA_UPLOAD_ENABLED?.trim().toLowerCase();
  return raw ? !["false", "0"].includes(raw) : true;
})();

// pi subagents are child processes that get process.env from the parent. pi
// itself has no trace propagation, so these variables connect the traces.
const ENV_PARENT_TRACE_ID = "LANGFUSE_PI_PARENT_TRACE_ID";
const ENV_PARENT_SPAN_ID = "LANGFUSE_PI_PARENT_SPAN_ID";
const ENV_PARENT_SESSION_ID = "LANGFUSE_PI_PARENT_SESSION_ID";
const ENV_PARENT_DEPTH = "LANGFUSE_PI_PARENT_DEPTH";
const ENV_PARENT_STAGE = "LANGFUSE_PI_PARENT_STAGE";

const HEX_TRACE_ID = /^[0-9a-f]{32}$/;
const HEX_SPAN_ID = /^[0-9a-f]{16}$/;

export interface InheritedParent {
  spanContext: SpanContext;
  sessionId?: string;
  depth: number;
  stage?: Stage;
}

export function readInheritedParent(env: NodeJS.ProcessEnv = process.env): InheritedParent | undefined {
  const traceId = env[ENV_PARENT_TRACE_ID]?.trim().toLowerCase();
  const spanId = env[ENV_PARENT_SPAN_ID]?.trim().toLowerCase();
  if (!traceId || !spanId) return undefined;
  if (!HEX_TRACE_ID.test(traceId) || !HEX_SPAN_ID.test(spanId)) return undefined;
  // OTel defines the all-zero ids as invalid.
  if (/^0+$/.test(traceId) || /^0+$/.test(spanId)) return undefined;
  const depth = Number(env[ENV_PARENT_DEPTH] ?? "0");
  const stage = env[ENV_PARENT_STAGE];
  return {
    spanContext: {
      traceId,
      spanId,
      traceFlags: TraceFlags.SAMPLED,
      isRemote: true,
    },
    sessionId: env[ENV_PARENT_SESSION_ID]?.trim() || undefined,
    ...(knownStage(stage) && { stage }),
    depth: Number.isFinite(depth) && depth > 0 ? depth : 0,
  };
}

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

export interface LangfuseConfig {
  publicKey: string;
  secretKey: string;
  baseUrl: string;
  userId?: string;
  environment?: string;
  release?: string;
}

export function loadConfig(): LangfuseConfig | undefined {
  // Kill switch: wins over both env keys and the config file.
  if ((process.env.LANGFUSE_TRACING_ENABLED ?? "").trim().toLowerCase() === "false") {
    return undefined;
  }
  const file = readConfigFile();
  const asTrimmedString = (v: unknown): string | undefined =>
    typeof v === "string" && v.trim() ? v.trim() : undefined;

  const publicKey = process.env.LANGFUSE_PUBLIC_KEY?.trim() || asTrimmedString(file.publicKey);
  const secretKey = process.env.LANGFUSE_SECRET_KEY?.trim() || asTrimmedString(file.secretKey);
  if (!publicKey || !secretKey) return undefined;
  const baseUrl =
    process.env.LANGFUSE_BASE_URL?.trim() ||
    process.env.LANGFUSE_HOST?.trim() ||
    asTrimmedString(file.baseUrl);
  if (!baseUrl) return undefined;
  return {
    publicKey,
    secretKey,
    baseUrl: baseUrl.replace(/\/$/, ""),
    userId: process.env.LANGFUSE_USER_ID?.trim() || asTrimmedString(file.userId),
    environment: process.env.LANGFUSE_TRACING_ENVIRONMENT?.trim() || asTrimmedString(file.environment),
    release: process.env.LANGFUSE_RELEASE?.trim() || asTrimmedString(file.release),
  };
}

/**
 * Persistent config lives at `<agentDir>/langfuse.json` (usually
 * `~/.pi/agent/langfuse.json`, keep it chmod 600) so plain `pi` in any project
 * is traced without exporting env vars. Environment variables override the
 * file for ad-hoc runs. Literal values only (no env interpolation, no
 * command execution — a config file must not be able to run code).
 */
function readConfigFile(): Partial<Record<keyof LangfuseConfig, unknown>> {
  try {
    const path = join(getAgentDir(), "langfuse.json");
    if (!existsSync(path)) return {};
    const parsed: unknown = JSON.parse(readFileSync(path, "utf8"));
    return parsed && typeof parsed === "object" ? (parsed as Record<string, unknown>) : {};
  } catch (error) {
    console.error(
      `[pi-langfuse] Ignoring unreadable langfuse.json: ${(error as Error).message}`,
    );
    return {};
  }
}

// ---------------------------------------------------------------------------
// Payload helpers
// ---------------------------------------------------------------------------

export interface TruncationMeta {
  truncated: boolean;
  orig_len: number;
  kept_len?: number;
  sha256?: string;
}

export function truncateText(text: string): { text: string; meta: TruncationMeta } {
  if (text.length <= MAX_CHARS) {
    return { text, meta: { truncated: false, orig_len: text.length } };
  }
  return {
    text: text.slice(0, MAX_CHARS),
    meta: {
      truncated: true,
      orig_len: text.length,
      kept_len: MAX_CHARS,
      sha256: createHash("sha256").update(text).digest("hex"),
    },
  };
}

const SECRET_REDACTION_MARK = "[redacted-langfuse-secret]";
const CYCLE_MARK = "[circular-ref]";
const LANGFUSE_KEY_TOKEN = String.raw`\b[sp]k-lf-[\w-]+\b`;

function escapeRegExpLiteral(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/** Redact Langfuse API keys and the given literal secrets from arbitrarily shaped payloads; cycles collapse to a marker so the result survives JSON serialization. */
export function createSecretRedactor(...extraSecrets: string[]): (value: unknown) => unknown {
  const alternatives = extraSecrets.filter((s) => s.length > 0).map(escapeRegExpLiteral);
  alternatives.push(LANGFUSE_KEY_TOKEN);
  const pattern = new RegExp(alternatives.join("|"), "g");
  const walk = (value: unknown, ancestors: readonly object[]): unknown => {
    if (typeof value === "string") return value.replace(pattern, SECRET_REDACTION_MARK);
    if (value === null || typeof value !== "object") return value;
    if (ancestors.includes(value)) return CYCLE_MARK;
    const chain = [...ancestors, value];
    if (Array.isArray(value)) {
      const items: unknown[] = [];
      for (const item of value) items.push(walk(item, chain));
      return items;
    }
    const fields: Record<string, unknown> = {};
    for (const [key, field] of Object.entries(value)) {
      // defineProperty, not assignment: a key literally named "__proto__"
      // must stay a data key instead of mutating the clone's prototype.
      Object.defineProperty(fields, key, {
        value: walk(field, chain),
        enumerable: true,
        writable: true,
        configurable: true,
      });
    }
    return fields;
  };
  return (value) => walk(value, []);
}

const redactLangfuseKeys = createSecretRedactor();

/** Extract plain text from a pi message content array. */
export function extractText(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .filter((p): p is { type: string; text: string } => !!p && typeof p === "object" && (p as { type?: string }).type === "text")
    .map((p) => p.text)
    .join("");
}

export function extractToolCalls(content: unknown): Array<{ id: string; name: string }> {
  if (!Array.isArray(content)) return [];
  return content
    .filter((p): p is { type: string; id: string; name: string } => !!p && typeof p === "object" && (p as { type?: string }).type === "toolCall")
    .map((p) => ({ id: p.id, name: p.name }));
}

export function generationOutput(content: unknown): Record<string, unknown> {
  const text = truncateText(extractText(content)).text;
  const blocks = Array.isArray(content) ? content : [];
  const thinking = truncateText(blocks
    .filter((part) => part?.type === "thinking" && typeof part.thinking === "string")
    .map((part) => part.thinking)
    .join("")).text;
  const tools = blocks
    .filter((part) => part?.type === "toolCall")
    .map((part) => ({
      id: part.id,
      type: "function",
      function: {
        name: part.name,
        arguments: JSON.stringify(part.arguments ?? {}),
      },
    }));
  return {
    role: "assistant",
    ...(text ? { content: text } : {}),
    ...(thinking ? { reasoning_content: thinking } : {}),
    ...(tools.length ? { tool_calls: tools } : {}),
  };
}

export interface PiImagePart {
  type: "image";
  data: string;
  mimeType: string;
}

export function extractImages(content: unknown): PiImagePart[] {
  if (!Array.isArray(content)) return [];
  return content.filter(
    (p): p is PiImagePart =>
      !!p &&
      typeof p === "object" &&
      (p as { type?: string }).type === "image" &&
      typeof (p as { data?: unknown }).data === "string" &&
      typeof (p as { mimeType?: unknown }).mimeType === "string",
  );
}

export function describeImage(image: { type?: unknown; data?: unknown; mimeType?: unknown }): string {
  const mime = typeof image.mimeType === "string" && image.mimeType ? image.mimeType : "unknown type";
  if (typeof image.data !== "string" || !image.data) return `[image ${mime}]`;
  const kb = Math.floor((image.data.length * 3) / 4 / 1024);
  return `[image ${mime} ~${kb}KB]`;
}

export function renderContentWithImageMarkers(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .map((p) => {
      if (!p || typeof p !== "object") return "";
      const part = p as { type?: string; text?: string };
      if (part.type === "text") return typeof part.text === "string" ? part.text : "";
      if (part.type === "image") return describeImage(part as { data?: unknown; mimeType?: unknown });
      return "";
    })
    .filter(Boolean)
    .join("\n");
}

export type ContentPart =
  | { type: "text"; text: string }
  | { type: "image_url"; image_url: { url: string } };

/**
 * pi hands us raw base64. The processor detects media with
 * `/data:[^;]+;base64,[A-Za-z0-9+/]+=*​/`, which silently matches a *prefix* of
 * anything else and uploads that as a corrupt file.
 */
export function toDataUri(image: PiImagePart): string | undefined {
  const data = image.data.replace(/\s+/g, "");
  if (!data || !/^[A-Za-z0-9+/]+={0,2}$/.test(data)) return undefined;
  if (!image.mimeType || image.mimeType.includes(";")) return undefined;
  return `data:${image.mimeType};base64,${data}`;
}

/**
 * Returns `text` unchanged when there are no images. With images it returns the
 * OpenAI-style content parts (the text, then one `image_url` per image) that the
 * Langfuse UI shows as a picture. Never truncate the result: a cut data URI is
 * uploaded as a corrupt file.
 */
export function toMultimodalContent(
  text: string,
  images: readonly PiImagePart[] | undefined,
): string | ContentPart[] {
  const urls = (images ?? []).map(toDataUri).filter((url): url is string => !!url);
  if (!urls.length) return text;
  return [
    ...(text ? [{ type: "text" as const, text }] : []),
    ...urls.map((url) => ({ type: "image_url" as const, image_url: { url } })),
  ];
}

export interface PiUsage {
  input: number;
  output: number;
  cacheRead: number;
  cacheWrite: number;
  reasoning?: number;
  /** Subset of `cacheWrite`. Only Anthropic reports it. */
  cacheWrite1h?: number;
  cost?: { input: number; output: number; cacheRead: number; cacheWrite: number; total: number };
}

/**
 * Whether the reasoning tokens can be split out of `output`.
 *
 * pi reports `reasoning` as a subset of `output`. A provider that reports more
 * reasoning than output would make the split produce a negative bucket, so both
 * {@link buildUsageDetails} and {@link buildCostDetails} fall back to a single
 * `output` bucket in that case. They MUST agree, otherwise a usage bucket ends
 * up without its cost counterpart.
 */
function resolveReasoningSplit(usage: PiUsage): { reasoning: number; canSplit: boolean } {
  const reasoning = usage.reasoning ?? 0;
  return { reasoning, canSplit: reasoning > 0 && reasoning <= usage.output };
}

/**
 * Changes the pi usage counts into Langfuse usage details. Langfuse counts each
 * token in one key only, but pi includes the reasoning tokens in `output`.
 */
export function buildUsageDetails(usage: PiUsage): Record<string, number> | undefined {
  const details: Record<string, number> = {};
  if (usage.input > 0) details.input = usage.input;
  const { reasoning, canSplit } = resolveReasoningSplit(usage);
  const output = canSplit ? usage.output - reasoning : usage.output;
  if (output > 0) details.output = output;
  if (canSplit) details.output_reasoning_tokens = reasoning;
  if (usage.cacheRead > 0) details.cache_read_input_tokens = usage.cacheRead;
  if (usage.cacheWrite > 0) details.cache_creation_input_tokens = usage.cacheWrite;
  return Object.keys(details).length ? details : undefined;
}

/**
 * Cost keys must mirror the usage keys ({@link buildUsageDetails}) — Langfuse
 * joins the two by name, and server-side pricing emits the same spellings. A
 * usage bucket without its cost twin makes the bucket's implied per-token rate
 * wrong in the UI even though the total stays correct.
 */
export function buildCostDetails(usage: PiUsage): Record<string, number> | undefined {
  const cost = usage.cost;
  if (!cost || !(cost.total > 0)) return undefined;
  const details: Record<string, number> = { total: cost.total };
  if (cost.input > 0) details.input = cost.input;
  if (cost.output > 0) {
    // pi prices every output token of a call at one rate (its tier selection
    // reads only input-side tokens), so the reasoning share is exactly
    // proportional. Deriving the non-reasoning bucket by subtraction keeps the
    // two buckets summing bit-for-bit to the total pi reported.
    const { reasoning, canSplit } = resolveReasoningSplit(usage);
    if (canSplit) {
      const reasoningCost = cost.output * (reasoning / usage.output);
      const nonReasoningCost = cost.output - reasoningCost;
      if (nonReasoningCost > 0) details.output = nonReasoningCost;
      if (reasoningCost > 0) details.output_reasoning_tokens = reasoningCost;
    } else {
      details.output = cost.output;
    }
  }
  if (cost.cacheRead > 0) details.cache_read_input_tokens = cost.cacheRead;
  if (cost.cacheWrite > 0) details.cache_creation_input_tokens = cost.cacheWrite;
  return details;
}

// ---------------------------------------------------------------------------
// Runtime (isolated OTEL provider — never touches the global provider)
// ---------------------------------------------------------------------------

type TraceAttributes = Record<string, string | string[]>;

interface Runtime {
  processor: LangfuseSpanProcessor;
  provider: NodeTracerProvider;
  shutdown: boolean;
}

function isLangfuseSpan(span: { attributes: Record<string, unknown> }): boolean {
  const observationType = span.attributes["langfuse.observation.type"];
  return typeof observationType === "string";
}

export function createRuntime(
  config: LangfuseConfig,
  resolveTraceAttributes: () => TraceAttributes,
  recorder?: ObservationRecorder,
  installAsDefault = true,
  idGenerator?: IdGenerator,
  transportTimeoutSeconds?: number,
): Runtime {
  const redactSecrets = createSecretRedactor(config.publicKey, config.secretKey);
  const processor = new LangfuseSpanProcessor({
    publicKey: config.publicKey,
    secretKey: config.secretKey,
    baseUrl: config.baseUrl,
    environment: config.environment,
    release: config.release,
    timeout: transportTimeoutSeconds,
    mask: ({ data }) => recorder ? recorder.safe(redactSecrets(data)) : redact(redactSecrets(data)),
    shouldExportSpan: ({ otelSpan }) => isLangfuseSpan(otelSpan),
  });
  // Trace fields are stamped here rather than on the root span: Langfuse reads
  // them per span, and an extension must not install the global OTel context
  // manager that propagateAttributes() would need.
  const baseOnStart = processor.onStart.bind(processor);
  processor.onStart = (span, parentContext) => {
    baseOnStart(span, parentContext);
    span.setAttributes(resolveTraceAttributes());
  };
  const provider = new NodeTracerProvider({
    spanProcessors: [processor],
    sampler: new AlwaysOnSampler(),
    idGenerator,
    spanLimits: { attributeValueLengthLimit: Infinity, attributeCountLimit: Infinity },
  });
  if (installAsDefault) setLangfuseTracerProvider(provider);
  return { processor, provider, shutdown: false };
}

// ---------------------------------------------------------------------------
// Per-prompt trace state
// ---------------------------------------------------------------------------

interface OpenGeneration {
  obs: LangfuseGeneration;
  index: number;
  startedMs: number;
  firstDeltaMs?: number;
  firstTextMs?: number;
  firstDeltaType?: string;
  finished: boolean;
}

interface PromptState {
  parentOwnsOutput: boolean;
  stage?: Stage;
  toolsStarted: number;
  toolsFailed: number;
  startedMs: number;
  root: LangfuseSpan;
  turnNumber: number;
  generationCount: number;
  openGeneration?: OpenGeneration;
  openTools: Map<string, { obs: LangfuseTool; name: string; startedAt: Date }>;
  pendingToolResults: Array<{ tool_call_id: string; name: string; content: string }>;
  lastAssistantText?: string;
  sawError: boolean;
  lastStopReason?: string;
  userText: string;
  turnImages: PiImagePart[];
}

const DEBUG = process.env.PI_LANGFUSE_DEBUG === "true";
const debug = (...args: unknown[]) => {
  if (DEBUG) console.error("[pi-langfuse]", ...args);
};

export default function (
  pi: ExtensionAPI, recorder?: ObservationRecorder, subagent?: { role: string; conversationId: string },
) {
  debug("factory start");
  const config = loadConfig();
  const userName = process.env.PYROMIND_OBSERVABILITY_USER_NAME?.trim();
  if (!config) {
    pi.on("session_start", (_event, ctx) => {
      if (ctx.hasUI) {
        ctx.ui.setStatus("langfuse", "langfuse: off (no keys)");
      }
    });
    return;
  }

  const toolArguments = new Map<string, unknown>();
  let runtime: Runtime | undefined;
  let state: PromptState | undefined;
  let traceAttributes: TraceAttributes = {};
  let gitBranch: string | undefined;
  let sessionHadImages = false;
  let fallbackTurnCounter = 0;
  let lastPromptText = "";
  let compactionStartedAt: Date | undefined;
  const inheritedParent = readInheritedParent();
  const inheritedParentEnv: Record<string, string | undefined> = {
    [ENV_PARENT_TRACE_ID]: process.env[ENV_PARENT_TRACE_ID],
    [ENV_PARENT_SPAN_ID]: process.env[ENV_PARENT_SPAN_ID],
    [ENV_PARENT_SESSION_ID]: process.env[ENV_PARENT_SESSION_ID],
    [ENV_PARENT_DEPTH]: process.env[ENV_PARENT_DEPTH],
    [ENV_PARENT_STAGE]: process.env[ENV_PARENT_STAGE],
  };

  const ensureRuntime = (): Runtime => {
    if (!runtime || runtime.shutdown) runtime = createRuntime(config, () => traceAttributes, recorder, !subagent);
    return runtime;
  };

  // Native children can share the parent's Node process. Scope their tracer
  // to the synchronous span creation so concurrent sessions keep their exporter.
  const observe = <T>(start: () => T): T => {
    if (!subagent) return start();
    const previous = getLangfuseTracerProvider();
    setLangfuseTracerProvider(ensureRuntime().provider);
    try {
      return start();
    } finally {
      setLangfuseTracerProvider(previous);
    }
  };

  const resolveTurnNumber = (ctx: ExtensionContext, promptText: string): number => {
    try {
      const entries = ctx.sessionManager.getEntries() as Array<{
        type?: string;
        message?: { role?: string; content?: unknown };
      }>;
      const userMessages = entries.filter(
        (e) => e.type === "message" && e.message?.role === "user",
      );
      let count = userMessages.length;
      const last = userMessages[userMessages.length - 1];
      // before_agent_start may fire before or after the prompt is appended.
      if (last && extractText(last.message?.content) !== promptText) count += 1;
      if (count < 1) count = 1;
      fallbackTurnCounter = count;
      return count;
    } catch {
      fallbackTurnCounter += 1;
      return fallbackTurnCounter;
    }
  };

  const closeDanglingObservations = (reason: "interrupted" | "superseded") => {
    if (!state) return;
    for (const [id, tool] of state.openTools) {
      tool.obs.update({ level: "WARNING", statusMessage: `Tool run ${reason}`, metadata: { [reason]: true } });
      recorder?.toolEnded(id);
      if (recorder) recorder.endObservation(tool.obs); else tool.obs.end();
    }
    state.openTools.clear();
    const gen = state.openGeneration;
    if (gen && !gen.finished) {
      gen.obs.update({ level: "WARNING", statusMessage: `Generation ${reason}`, metadata: { [reason]: true } });
      if (recorder) recorder.endObservation(gen.obs); else gen.obs.end();
      gen.finished = true;
    }
    state.openGeneration = undefined;
  };

  // The turn root is the parent for subagents. pi runs tool calls in parallel,
  // so one global variable cannot point to one of many tool spans.
  const publishParentContext = (root: Pick<LangfuseSpan, "otelSpan">, sessionId: string, stage?: Stage) => {
    if (subagent) return;
    const ctx = root.otelSpan.spanContext();
    // Do not publish a root that the sampler dropped. Child spans would point
    // to a trace with no exported root.
    if (!(ctx.traceFlags & TraceFlags.SAMPLED)) return;
    process.env[ENV_PARENT_TRACE_ID] = ctx.traceId;
    process.env[ENV_PARENT_SPAN_ID] = ctx.spanId;
    process.env[ENV_PARENT_SESSION_ID] = sessionId;
    if (stage) process.env[ENV_PARENT_STAGE] = stage;
    else delete process.env[ENV_PARENT_STAGE];
    process.env[ENV_PARENT_DEPTH] = String((inheritedParent?.depth ?? 0) + 1);
  };

  // A child must not attach to a turn that has ended. The inherited values
  // stay valid, so put them back instead of a plain delete.
  const withdrawParentContext = () => {
    if (subagent) return;
    for (const [key, value] of Object.entries(inheritedParentEnv)) {
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
  };

  const finalizeRoot = (opts: { cancelled: boolean }) => {
    if (!state) return;
    closeDanglingObservations("interrupted");
    const { text, meta } = truncateText(state.lastAssistantText ?? "");
    const media = EMIT_IMAGE_MEDIA ? state.turnImages : [];
    if (media.length) sessionHadImages = true;
    const summary = state.stage ? {
      stage_kind: state.stage,
      status: opts.cancelled ? "cancelled" : state.lastStopReason === "error" ? "error" : "completed",
      elapsed_ms: Date.now() - state.startedMs, model_calls: state.generationCount,
      tool_calls: state.toolsStarted, failed_tools: state.toolsFailed,
      stop_reason: state.lastStopReason,
    } : undefined;
    const output = state.lastAssistantText ? { role: "assistant", content: text, ...summary } : summary;
    state.root.update({
      input: media.length ? { role: "user", content: toMultimodalContent(state.userText, media) } : undefined,
      output,
      level: state.lastStopReason === "error" ? "ERROR" : state.sawError ? "WARNING" : undefined,
      metadata: {
        assistant_text_meta: meta,
        execution_status: opts.cancelled ? "cancelled" : state.lastStopReason === "error" ? "error" : "completed",
        had_observed_errors: state.sawError,
        business_result: "not_evaluated_by_observer",
        ...(state.turnImages.length ? { image_count: state.turnImages.length } : {}),
        ...(opts.cancelled ? { cancelled: true } : {}),
      },
    });
    if (!inheritedParent && !state.parentOwnsOutput && output) {
      state.root.otelSpan.setAttribute(
        LangfuseOtelSpanAttributes.TRACE_OUTPUT,
        JSON.stringify(output),
      );
    }
    state.root.end();
    withdrawParentContext();
    state = undefined;
  };

  // Flushing must never block pi's exit or the next prompt indefinitely.
  // The SDK's forceFlush awaits pending media uploads before the span export,
  // so a session that uploaded images gets a larger budget on the exit path —
  // process.exit would abort an in-flight upload and leave a media token
  // without its binary. Mid-session, timing out is harmless: the process
  // lives on and the upload finishes in the background.
  const FLUSH_TIMEOUT_MS = 3000;
  const EXIT_FLUSH_WITH_MEDIA_TIMEOUT_MS = 15000;
  const flush = async (budgetMs: number = FLUSH_TIMEOUT_MS) => {
    if (!runtime) return;
    try {
      let timer: NodeJS.Timeout | undefined;
      const raced = await Promise.race([
        runtime.processor.forceFlush().then(() => "done" as const),
        new Promise<"timeout">((resolve) => {
          timer = setTimeout(() => resolve("timeout"), budgetMs);
          timer.unref?.();
        }),
      ]);
      if (timer) clearTimeout(timer);
      if (raced === "timeout") recorder?.gap("export_flush_timeout");
      if (raced === "timeout" && sessionHadImages) {
        console.error(
          `[pi-langfuse] flush timed out after ${budgetMs}ms with media pending — images may be missing from the trace`,
        );
      }
    } catch (error) {
      recorder?.gap("export_flush_failed", error);
    }
  };

  if (recorder && !subagent) recorder.startWorkflowCallback = (notificationId, details, trace) => {
    const workflow = observationParent(trace);
    const receipt = details.callback_receipt;
    const fromKafka = receipt && typeof receipt === "object" && "message_id" in receipt;
    const received = fromKafka && "received_at_ms" in receipt ? receipt.received_at_ms : undefined;
    const recorded = typeof details.callback_recorded_at === "string" ? Date.parse(details.callback_recorded_at) : NaN;
    const resumed = Date.now();
    const startedAt = typeof received === "number" && received > 0 && received <= resumed
      ? new Date(received) : new Date(resumed);
    const hasKafkaTiming = fromKafka && Number.isFinite(recorded) && recorded >= startedAt.getTime() && recorded <= resumed;
    const label = recorder.echoMindProfile && turnLabel(recorder.echoMindProfile, details);
    const name = label?.name ?? "Workflow failure callback";
    const lineage = {
      ...(label && { stage_kind: label.stage_kind }),
      notification_id: notificationId,
      conversation_id: recorder.conversationId,
      task_id: details.task_id,
      task_kind: details.kind,
      platform_status: details.status,
      source: fromKafka ? "kafka" : "external_task",
      ...(fromKafka ? {message_id: receipt.message_id} : {}),
      ...(hasKafkaTiming ? {resume_delay_ms: resumed - recorded} : {}),
    };
    traceAttributes = {
      [LangfuseOtelSpanAttributes.TRACE_NAME]: workflow?.name ?? name,
      ...(!workflow && label && { "langfuse.trace.metadata.stage_kind": label.stage_kind }),
      [LangfuseOtelSpanAttributes.TRACE_SESSION_ID]: recorder.conversationId,
      [LangfuseOtelSpanAttributes.TRACE_TAGS]: [...BASE_TAGS, "workflow-failure", ...(observationRunKind() === "scripted_test" ? ["scripted-test"] : [])],
    };
    ensureRuntime();
    const callback = { stage_kind: label?.stage_kind, source: lineage.source, platform_status: details.status,
      notification_id: notificationId, task_id: details.task_id };
    const root = startObservation(name, {input: callback, metadata: lineage}, {
      asType: "span", startTime: startedAt, parentSpanContext: workflow?.context,
    });
    if (!workflow) root.otelSpan.setAttribute(LangfuseOtelSpanAttributes.TRACE_INPUT, JSON.stringify(callback));
    const {traceId, spanId} = root.otelSpan.spanContext();
    if (hasKafkaTiming) {
      const stage = startObservation(label ? stageName(label.stage_kind, "Persist Kafka Callback") : "Kafka callback persisted", {
        input: { source: "kafka", received_at_ms: received },
        metadata: {message_id: receipt.message_id, topic: "topic" in receipt ? receipt.topic : undefined},
        output: {status: "persisted"},
      }, {asType: "span", startTime: startedAt, parentSpanContext: root.otelSpan.spanContext()});
      stage.end(new Date(recorded));
    }
    let diagnosisStatus: string | undefined;
    return {
      traceContext: {trace_id: traceId, parent_span_id: spanId, trace_name: workflow?.name},
      async diagnose(role, work) {
        // This automatic callback dispatch can reuse a diagnosis without calling any tool.
        const dispatch = root.startObservation(label ? stageName(label.stage_kind, "Diagnose Platform Failure") : "Workflow failure diagnosis", {
          input: callback,
          metadata: {subagent_role: role, task_id: details.task_id},
        }, {asType: "span"});
        const diagnosisSpanId = dispatch.otelSpan.spanContext().spanId;
        publishParentContext(dispatch, recorder.conversationId, label?.stage_kind);
        try {
          const result = await work();
          diagnosisStatus = result.status;
          dispatch.update({
            output: {status: result.status},
            ...(result.status === "unavailable" ? {level: "WARNING", statusMessage: "Diagnosis unavailable"} : {}),
          });
          return result;
        } catch (error) {
          diagnosisStatus = "error";
          dispatch.update({output: {status: "interrupted"}, level: "ERROR", statusMessage: "Diagnosis interrupted"});
          throw error;
        } finally {
          if (process.env[ENV_PARENT_SPAN_ID] === diagnosisSpanId) withdrawParentContext();
          dispatch.end();
        }
      },
      finish(status) {
        const output = {status, diagnosis_status: diagnosisStatus, elapsed_ms: Date.now() - startedAt.getTime()};
        if (!workflow) root.otelSpan.setAttribute(LangfuseOtelSpanAttributes.TRACE_OUTPUT, JSON.stringify(output));
        root.update({
          output,
          ...(status === "failed" ? {level: "ERROR"} :
            diagnosisStatus === "unavailable" ? {level: "WARNING"} : {}),
        }).end();
        void flush();
      },
    };
  };

  pi.on("session_start", async (_event, ctx) => {
    debug("session_start");
    if (ctx.hasUI) ctx.ui.setStatus("langfuse", "langfuse ✓");
    try {
      const result = await pi.exec("git", ["rev-parse", "--abbrev-ref", "HEAD"], { timeout: 1000 });
      gitBranch = result.code === 0 ? result.stdout.trim() : undefined;
    } catch {
      gitBranch = undefined;
    }
  });

  pi.on("before_agent_start", (event, ctx) => {
    debug("before_agent_start");
    ensureRuntime();
    debug("runtime ready");
    // A previous prompt that never settled (e.g. rapid re-prompt) is closed
    // rather than leaked.
    if (state) finalizeRoot({ cancelled: true });

    const sessionId = ctx.sessionManager.getSessionId();
    const prompt = event.messageType === "user" ? event.prompt : event.message.customType;
    const turnNumber = resolveTurnNumber(ctx, prompt);
    const promptImages = event.messageType === "user" ? extractImages(event.images) : [];
    const { text: promptText, meta: userMeta } = truncateText(prompt);
    const userText = [promptText, ...promptImages.map(describeImage)].filter(Boolean).join("\n");
    lastPromptText = userText;
    const isSubagent = Boolean(inheritedParent || subagent);
    const parentStage = inheritedParent?.stage;
    const label = parentStage
      ? { stage_kind: parentStage, name: stageName(parentStage,
        subagent?.role === "workflow_failure_diagnosis" ? "Investigate Failure" : "Delegated Task") }
      : !isSubagent && recorder?.echoMindProfile
      ? turnLabel(recorder.echoMindProfile, event.messageType === "custom" ? event.message.details : undefined,
        event.messageType === "custom" && event.message.customType === "pyromind.recovery", recorder.parentStage)
      : undefined;
    const traceSessionId = inheritedParent?.sessionId
      ?? (recorder && (recorder.parentContext || label) ? recorder.conversationId : subagent?.conversationId ?? sessionId);
    // Parent and child export separately. Child attributes must not replace the product trace name.
    const parentOwnsInput = inheritedParent || (event.messageType !== "user" && recorder?.parentContext);
    const parentOwnsTrace = parentOwnsInput || (label && recorder?.parentContext);
    const traceName = label?.name ?? (isSubagent ? SUBAGENT_ROOT_OBSERVATION_NAME : TRACE_NAME);
    traceAttributes = {
      ...(recorder?.parentTraceName ? {
        [LangfuseOtelSpanAttributes.TRACE_NAME]: recorder.parentTraceName,
      } : parentOwnsTrace ? {} : {
        [LangfuseOtelSpanAttributes.TRACE_NAME]: traceName,
        ...(label && { "langfuse.trace.metadata.stage_kind": label.stage_kind }),
      }),
      ...(parentOwnsInput ? {} : {
        [LangfuseOtelSpanAttributes.TRACE_INPUT]: JSON.stringify({ role: event.messageType, content: userText }),
      }),
      [LangfuseOtelSpanAttributes.TRACE_SESSION_ID]: traceSessionId,
      [LangfuseOtelSpanAttributes.TRACE_TAGS]: [...BASE_TAGS, ...(observationRunKind() === "scripted_test" ? ["scripted-test"] : [])],
      ...(config.userId ? { [LangfuseOtelSpanAttributes.TRACE_USER_ID]: config.userId } : {}),
    };

    const root = observe(() => startObservation(
      label && parentOwnsInput && !isSubagent && !recorder?.parentTraceName ? label.name + " Handler" :
        label?.name ?? (isSubagent ? SUBAGENT_ROOT_OBSERVATION_NAME : ROOT_OBSERVATION_NAME),
      {
        input: { role: event.messageType, content: userText },
        metadata: {
          ...(label && { stage_kind: label.stage_kind }),
          source: "pi",
          extension: EXTENSION_NAME,
          extension_version: EXTENSION_VERSION,
          session_id: sessionId,
          turn_number: turnNumber,
          cwd: ctx.cwd,
          user_text_meta: userMeta,
          ...(gitBranch ? { git_branch: gitBranch } : {}),
          ...(ctx.model ? { model: ctx.model.id, provider: ctx.model.provider } : {}),
          ...(subagent ? { subagent_role: subagent.role, conversation_id: subagent.conversationId, pi_subagent: true } : {}),
          ...(subagent && userName ? { user_name: userName } : {}),
          ...(inheritedParent
            ? { pi_subagent: true, subagent_depth: inheritedParent.depth, parent_session_id: inheritedParent.sessionId }
            : {}),
        },
      },
      { asType: "agent", ...((recorder?.parentContext ?? inheritedParent?.spanContext) ? { parentSpanContext: recorder?.parentContext ?? inheritedParent?.spanContext } : {}) },
    ));

    recorder?.attach(root, label?.stage_kind);
    state = {
      root,
      parentOwnsOutput: Boolean(parentOwnsInput),
      stage: label?.stage_kind,
      startedMs: Date.now(),
      toolsStarted: 0,
      toolsFailed: 0,
      turnNumber,
      generationCount: 0,
      openTools: new Map(),
      pendingToolResults: [],
      sawError: false,
      userText,
      turnImages: [...promptImages],
    };
    publishParentContext(root, traceSessionId, state.stage);
    debug("root created, turn", turnNumber);
  });

  const startGeneration = (ctx: ExtensionContext, startTime?: Date) => {
    if (!state) return;
    // A new provider request while one is open means the previous HTTP
    // attempt was retried/superseded — close it instead of leaking it.
    if (state.openGeneration && !state.openGeneration.finished) {
      const gen = state.openGeneration;
      gen.obs.update({ level: "WARNING", statusMessage: "Superseded by provider retry", metadata: { superseded: true } });
      if (recorder) recorder.endObservation(gen.obs); else gen.obs.end();
    }
    const index = ++state.generationCount;
    const generationInput =
      index === 1
        ? { role: "user", content: lastPromptText }
        : state.pendingToolResults.length
          ? { role: "tool", tool_results: state.pendingToolResults }
          : undefined;

    const parent = state.root.otelSpan.spanContext();
    const stage = state.stage;
    const obs = observe(() => startObservation(
      stage ? stageName(stage, "Model Request") : GENERATION_PREFIX,
      {
        input: generationInput,
        model: ctx.model?.id,
        metadata: {
          ...(stage && { stage_kind: stage }),
        assistant_index: index - 1,
          ...(ctx.model ? { provider: ctx.model.provider } : {}),
        },
      },
      { asType: "generation", startTime, parentSpanContext: parent },
    ));
    state.openGeneration = { obs, index, startedMs: startTime?.getTime() ?? Date.now(), finished: false };
    if (recorder) recorder.generation = obs;
  };

  pi.on("before_provider_request", (_event, ctx) => startGeneration(ctx));
  pi.on("message_start", (event, ctx) => {
    // Host-mediated child providers stream the response over IPC and do not
    // invoke the local provider-payload hook.
    if (subagent && state && !state.openGeneration && event.message.role === "assistant") {
      startGeneration(ctx, new Date(event.message.timestamp));
    }
  });

  pi.on("message_update", (event) => {
    const gen = state?.openGeneration;
    if (!gen || gen.finished || gen.firstTextMs !== undefined) return;
    const update = event.assistantMessageEvent;
    if ((update.type === "text_delta" || update.type === "thinking_delta" || update.type === "toolcall_delta") && update.delta) {
      const now = new Date();
      const elapsed = Math.max(0, now.getTime() - gen.startedMs);
      if (gen.firstDeltaMs === undefined) {
        gen.firstDeltaMs = elapsed;
        gen.firstDeltaType = update.type;
        gen.obs.update({ completionStartTime: now });
      }
      if (update.type === "text_delta") gen.firstTextMs = elapsed;
    }
  });

  pi.on("message_end", (event) => {
    if (!state) return;
    const message = event.message as {
      role: string;
      content?: unknown;
      model?: string;
      responseModel?: string;
      provider?: string;
      api?: string;
      responseId?: string;
      stopReason?: string;
      errorMessage?: string;
      usage?: PiUsage;
    };
    if (message.role !== "assistant") return;
    const gen = state.openGeneration;
    if (!gen || gen.finished) return;

    const text = extractText(message.content);
    const tools = extractToolCalls(message.content);
    const { meta: outMeta } = truncateText(text);
    const isError = message.stopReason === "error" || message.stopReason === "aborted";
    state.lastStopReason = message.stopReason;
    if (message.stopReason === "error") state.sawError = true;

    const decision = state.stage && generationLabel(state.stage, message.content, message.stopReason);
    if (decision) gen.obs.otelSpan.updateName(decision.name);
    gen.obs.update({
      output: isError && decision ? { ...generationOutput(message.content), stop_reason: message.stopReason,
        failure: message.errorMessage?.startsWith("Model stream idle timeout") ? "model_idle_timeout" : "model_request_failed" }
        : generationOutput(message.content),
      model: message.responseModel || message.model,
      usageDetails: message.usage ? buildUsageDetails(message.usage) : undefined,
      costDetails: message.usage ? buildCostDetails(message.usage) : undefined,
      ...(isError
        ? {
            level: "ERROR" as const,
            statusMessage: message.errorMessage || `stopReason: ${message.stopReason}`,
          }
        : {}),
      metadata: {
        assistant_text_meta: outMeta,
        first_delta_ms: gen.firstDeltaMs,
        first_delta_type: gen.firstDeltaType,
        first_text_ms: gen.firstTextMs,
        generation_elapsed_ms: Math.max(0, Date.now() - gen.startedMs),
        run_kind: observationRunKind(),
        usage_source: message.usage
          ? observationRunKind() === "scripted_test" ? "scripted_test_values_not_actual_consumption" : "provider_reported"
          : "not_reported",
        tool_count: tools.length,
        ...(message.stopReason ? { stop_reason: message.stopReason } : {}),
        ...(message.responseId ? { response_id: message.responseId } : {}),
        ...(message.api ? { api: message.api } : {}),
        ...(decision && { stage_kind: decision.stage_kind, action: decision.name }),
        elapsed_ms: Date.now() - gen.startedMs,
        ...(message.responseModel && message.responseModel !== message.model
          ? { requested_model: message.model }
          : {}),
        ...(message.usage?.cacheWrite1h ? { cache_write_1h_tokens: message.usage.cacheWrite1h } : {}),
      },
    });
    if (recorder) recorder.endObservation(gen.obs); else gen.obs.end();
    gen.finished = true;
    state.openGeneration = undefined;
    // Judge/heuristic model calls run between tool calls, after this
    // generation has ended. Clearing the reference keeps their payload from
    // overwriting the main request recorded on this generation.
    if (recorder?.generation === gen.obs) recorder.generation = undefined;
    if (text) state.lastAssistantText = text;
    state.pendingToolResults = [];
  });

  pi.on("tool_execution_start", (event) => {
    if (!state) return;
    toolArguments.set(event.toolCallId, event.args);
    const redactedArgs = redactLangfuseKeys(event.args) as Record<string, unknown>;
    const serializedArgs = safeStringify(redactedArgs);
    const hasDataUri = /data:[^;,]{0,100};base64,/.test(serializedArgs);
    let input: unknown = redactedArgs;
    let argsMeta: TruncationMeta | undefined;
    if (hasDataUri || serializedArgs.length > MAX_CHARS) {
      const marked = serializedArgs.replace(
        /data:[^;,]{0,100};base64,[A-Za-z0-9+/]+=*/g,
        (uri) => `[data uri ~${Math.floor((uri.length * 3) / 4 / 1024)}KB]`,
      );
      const t = truncateText(marked);
      input = t.text;
      argsMeta = t.meta;
    }
    const root = state.root;
    const action = state.stage && toolLabel(state.stage, event.toolName, redactedArgs);
    state.toolsStarted++;
    const obs = observe(() => root.startObservation(
      // Keep the native identifier for tracing and host deduplication, regardless of stage.
      event.toolName,
      {
        input: action && (!input || serializedArgs === "{}") ? { operation: action.name } : input,
        metadata: {
          ...(action && { stage_kind: action.stage_kind, action: action.name }),
          tool_name: event.toolName,
          tool_id: event.toolCallId,
          ...(argsMeta ? { args_meta: argsMeta } : {}),
        },
      },
      { asType: "tool" },
    ));
    state.openTools.set(event.toolCallId, { obs, name: event.toolName, startedAt: new Date() });
    recorder?.toolStarted(event.toolCallId, obs, event.toolName);
  });

  pi.on("tool_execution_end", (event, ctx) => {
    if (!state) return;
    const open = state.openTools.get(event.toolCallId);
    if (!open) return;
    state.openTools.delete(event.toolCallId);

    const args = toolArguments.get(event.toolCallId);
    recorder?.toolResult(event.toolName, args, event.result.content, event.isError, event.toolCallId);
    toolArguments.delete(event.toolCallId);
    recorder?.toolEnded(event.toolCallId);
    const result = event.result as { content?: unknown; usage?: PiUsage } | undefined;
    const images = extractImages(result?.content);
    const rawOutput = renderContentWithImageMarkers(result?.content) || safeStringify(result?.content);
    const { text: outText, meta: outMeta } = truncateText(rawOutput);
    const workflow = state.stage ? workflowToolMetrics(event.toolName, args, event.result.details, rawOutput, event.isError) : {};
    const failed = event.isError || ("valid" in workflow && workflow.valid === false);
    if (failed) {
      state.sawError = true;
      state.toolsFailed++;
    }
    state.turnImages.push(...images);

    const usage = result?.usage;
    if (usage) {
      const stage = state.stage;
      const usageObs = observe(() => startObservation(
        stage ? stageName(stage, "Tool Model Usage") : TOOL_USAGE_OBSERVATION_NAME,
        {
          ...(stage && { input: { tool: open.name }, output: { input_tokens: usage.input, output_tokens: usage.output } }),
          usageDetails: buildUsageDetails(usage),
          costDetails: buildCostDetails(usage),
          // Best effort: pi does not record which model the tool used
          // internally. The session model keeps the no-cost fallback priceable;
          // the flag below marks the attribution as approximate.
          model: ctx.model?.id,
          metadata: {
            tool_call_id: event.toolCallId,
            tool_name: open.name,
            source: "tool_result_usage",
            model_is_session_model: true,
            ...(usage.cacheWrite1h ? { cache_write_1h_tokens: usage.cacheWrite1h } : {}),
          },
        },
        {
          asType: "generation",
          parentSpanContext: open.obs.otelSpan.spanContext(),
          startTime: open.startedAt,
        },
      ));
      usageObs.end();
      debug("tool result usage traced", open.name, usage.input, usage.output);
    }

    const platform = ["sdk_query","sdk_describe","get_available_gpu","validate_workflow_dsl","product_versions","run_checkpoint_eval","set_iteration_plan"].includes(event.toolName)
      ? event.result.details as { timings_ms?: Record<string, number>; joined?: boolean; index_hit?: boolean;
          reward_check_hit?: boolean; gpu_probes?: number; operation?: string; failure_stage?: string } | undefined : undefined;
    const terminal = event.toolName === "terminal" ? event.result.details as TerminalToolDetails | undefined : undefined;
    open.obs.update({
      output: outText || (state.stage ? { status: failed ? "failed" : "completed" } : undefined),
      ...(failed ? { level: "ERROR" as const, statusMessage: "Tool execution failed" } : {}),
      metadata: {
        output_meta: outMeta,
        is_error: Boolean(failed),
        ...(state.stage && { ...workflow, elapsed_ms: Date.now() - open.startedAt.getTime(),
          status: failed ? "failed" : "completed" }),
        ...(platform?.timings_ms ? {
          tool_call_id: event.toolCallId,
          platform_operation: platform.operation,
          timings_ms: platform.timings_ms,
          joined: platform.joined,
          index_hit: platform.index_hit,
          failure_stage: platform.failure_stage,
          reward_check_hit: platform.reward_check_hit,
          gpu_probes: platform.gpu_probes,
        } : {}),
        ...(terminal?.timings_ms ? {
          timings_ms: terminal.execution?.timings_ms ?? terminal.timings_ms,
          sdk_requested: terminal.sdk_requested === true,
          execution_mode: terminal.execution_mode,
          route_reason: terminal.route_reason,
          tool_call_id: event.toolCallId,
          sdk_interpreter_ms: terminal.timings_ms.sdk_interpreter,
          sdk_environment_ms: terminal.timings_ms.sdk_environment,
          sandbox_ready_ms: terminal.timings_ms.sandbox_ready,
          command_ms: terminal.timings_ms.command,
          timed_out: terminal.timedOut === true,
        } : {}),
        ...(terminal?.error_code ? { error_code: terminal.error_code } : {}),
        ...(images.length ? { image_count: images.length } : {}),
      },
    });
    if (recorder) recorder.endObservation(open.obs); else open.obs.end();

    state.pendingToolResults.push({
      tool_call_id: event.toolCallId,
      name: open.name,
      content: outText.slice(0, 4000),
    });
  });

  const emitSummarizationGeneration = (
    name: string,
    ctx: ExtensionContext,
    attributes: {
      input?: Record<string, unknown>;
      output?: { role: string; content: string };
      model?: string;
      usageDetails?: Record<string, number>;
      costDetails?: Record<string, number>;
      metadata: Record<string, unknown>;
    },
    startedAt?: Date,
  ): void => {
    if (state) {
      const parent = state.root.otelSpan.spanContext();
      const obs = observe(() => startObservation(name, attributes, {
        asType: "generation",
        parentSpanContext: parent,
        ...(startedAt ? { startTime: startedAt } : {}),
      }));
      obs.end();
      return;
    }
    // ensureRuntime is otherwise only called in before_agent_start; an idle
    // /compact in a fresh process would hit the unset tracer provider.
    ensureRuntime();
    const sessionId = ctx.sessionManager.getSessionId();
    traceAttributes = {
      ...(inheritedParent ? {} : { [LangfuseOtelSpanAttributes.TRACE_NAME]: recorder?.echoMindProfile ? name : `Pi ${name}` }),
      [LangfuseOtelSpanAttributes.TRACE_SESSION_ID]: inheritedParent?.sessionId ?? (recorder?.echoMindProfile ? recorder.conversationId : sessionId),
      [LangfuseOtelSpanAttributes.TRACE_TAGS]: BASE_TAGS,
      ...(config.userId ? { [LangfuseOtelSpanAttributes.TRACE_USER_ID]: config.userId } : {}),
    };
    const obs = observe(() => startObservation(
      name,
      {
        ...attributes,
        metadata: {
          ...attributes.metadata,
          source: "pi",
          extension: EXTENSION_NAME,
          extension_version: EXTENSION_VERSION,
          session_id: sessionId,
        },
      },
      {
        asType: "generation",
        ...(startedAt ? { startTime: startedAt } : {}),
        ...(inheritedParent ? { parentSpanContext: inheritedParent.spanContext } : {}),
      },
    ));
    obs.end();
    void flush();
  }

  pi.on("session_before_compact", () => {
    compactionStartedAt = new Date();
  });

  pi.on("session_compact", (event, ctx) => {
    const startedAt = compactionStartedAt;
    compactionStartedAt = undefined;
    const entry = event.compactionEntry as
      | { summary?: string; tokensBefore?: number; usage?: PiUsage; fromHook?: boolean }
      | undefined;
    const usage = entry?.usage;
    const { text: summaryText, meta: summaryMeta } = truncateText(entry?.summary ?? "");
    emitSummarizationGeneration(
      state?.stage ? stageName(state.stage, "Context Compaction") :
        recorder?.echoMindProfile ? stageName(recorder.echoMindProfile === "chat" ? "chat" : "project", "Context Compaction")
        : COMPACTION_OBSERVATION_NAME,
      ctx,
      {
        ...(recorder?.echoMindProfile && { input: { reason: event.reason, tokens_before: entry?.tokensBefore,
          will_retry: event.willRetry } }),
        output: summaryText ? { role: "assistant", content: summaryText } : undefined,
        model: ctx.model?.id,
        usageDetails: usage ? buildUsageDetails(usage) : undefined,
        costDetails: usage ? buildCostDetails(usage) : undefined,
        metadata: {
          compaction_reason: event.reason,
          will_retry: event.willRetry,
          from_extension: event.fromExtension,
          ...(usage?.cacheWrite1h ? { cache_write_1h_tokens: usage.cacheWrite1h } : {}),
          ...(entry?.fromHook ? { from_hook: true } : {}),
          ...(typeof entry?.tokensBefore === "number" ? { tokens_before: entry.tokensBefore } : {}),
          ...(ctx.model ? { provider: ctx.model.provider } : {}),
          summary_meta: summaryMeta,
        },
      },
      startedAt,
    );
    debug("compaction traced", usage?.input, usage?.output, usage?.cost?.total);
  });

  // Branch summaries (session tree navigation) are the second slice of pi's
  // "Tools/summaries" bucket: a real summarization call whose usage lands on
  // the BranchSummaryEntry that session_tree exposes.
  pi.on("session_tree", (event, ctx) => {
    const entry = event.summaryEntry as
      | { summary?: string; usage?: PiUsage; fromHook?: boolean }
      | undefined;
    if (!entry) return; // plain navigation without a summarization call
    const usage = entry.usage;
    const { text: summaryText, meta: summaryMeta } = truncateText(entry.summary ?? "");
    emitSummarizationGeneration(
      BRANCH_SUMMARY_OBSERVATION_NAME,
      ctx,
      {
        output: summaryText ? { role: "assistant", content: summaryText } : undefined,
        model: ctx.model?.id,
        usageDetails: usage ? buildUsageDetails(usage) : undefined,
        costDetails: usage ? buildCostDetails(usage) : undefined,
        metadata: {
          ...(event.fromExtension ? { from_extension: true } : {}),
          ...(entry.fromHook ? { from_hook: true } : {}),
          ...(usage?.cacheWrite1h ? { cache_write_1h_tokens: usage.cacheWrite1h } : {}),
          ...(ctx.model ? { provider: ctx.model.provider } : {}),
          summary_meta: summaryMeta,
        },
      },
    );
    debug("branch summary traced", usage?.input, usage?.output, usage?.cost?.total);
  });

  pi.on("agent_settled", async (_event, ctx) => {
    if (!state) return;
    const cancelled = state.lastStopReason === "aborted";
    await recorder?.finish({
      status: cancelled ? "cancelled" : state.lastStopReason === "error" ? "error" : "completed",
      had_observed_errors: state.sawError,
    });
    finalizeRoot({ cancelled });
    await flush();
    if (ctx.hasUI) ctx.ui.setStatus("langfuse", "langfuse ✓ (trace sent)");
  });

  pi.on("session_shutdown", async (event) => {
    await recorder?.finish({
      status: state?.lastStopReason === "error" ? "error" : "cancelled",
      had_observed_errors: state?.sawError,
    });
    if (state) finalizeRoot({ cancelled: true });
    const exitBudget = sessionHadImages ? EXIT_FLUSH_WITH_MEDIA_TIMEOUT_MS : FLUSH_TIMEOUT_MS;
    await flush(exitBudget);
    if (event.reason === "quit" && runtime && !runtime.shutdown) {
      runtime.shutdown = true;
      try {
        let timer: NodeJS.Timeout | undefined;
        await Promise.race([
          runtime.provider.shutdown(),
          new Promise<void>((resolve) => {
            timer = setTimeout(resolve, exitBudget);
            timer.unref?.();
          }),
        ]);
        if (timer) clearTimeout(timer);
      } catch {
        // ignore
      }
    }
  });
}

function safeStringify(value: unknown): string {
  if (value === undefined || value === null) return "";
  if (typeof value === "string") return value;
  try {
    return JSON.stringify(value);
  } catch {
    return String(value);
  }
}
