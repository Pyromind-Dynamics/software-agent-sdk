export const PROTOCOL_VERSION = 2 as const;
export const MAX_FRAME_BYTES = 1024 * 1024;
const PLAN_DOCUMENT_MAX_BYTES = 10 * 1024 * 1024;
// An RPC string may double the size of a serialized plan through JSON escaping.
const MAX_PLAN_FRAME_BYTES = 2 * PLAN_DOCUMENT_MAX_BYTES + MAX_FRAME_BYTES;
const PLAN_TOOLS = new Set(["set_preparation_plan", "set_iteration_plan", "plan_validate", "record_plan_task"]);
const PLAN_NOTIFICATIONS = new Set(["project_start", "project_continue", "preparation_review"]);

export type JsonPrimitive = string | number | boolean | null;
export type JsonValue = JsonPrimitive | JsonValue[] | { [key: string]: JsonValue };
export type JsonObject = { [key: string]: JsonValue };

export type RunnerEventKind =
  | "agent.started"
  | "run.finished"
  | "execution.policy.updated"
  | "context_compaction.updated"
  | "message.started"
  | "message.delta"
  | "message.completed"
  | "tool.started"
  | "tool.progress"
  | "tool.completed"
  | "tool.failed"
  | "usage.updated"
  | "subagent.started"
  | "subagent.progress"
  | "subagent.finished"
  | "subagent.workflow_modified";

export type RunOutcomeStatus = "completed" | "failed" | "cancelled" | "suspended";

export interface RunOutcome {
  status: RunOutcomeStatus;
  stop_reason?: string;
  error_code?: string;
  message?: string;
}

export interface RunnerEvent {
  protocolVersion: typeof PROTOCOL_VERSION;
  type: "pi.event";
  eventId: string;
  sessionId: string;
  runId: string;
  turnId?: string;
  taskId?: string;
  occurredAt: string;
  kind: RunnerEventKind;
  payload: JsonObject;
}

export interface RequestFrame {
  protocolVersion: typeof PROTOCOL_VERSION;
  type: "request";
  requestId: string;
  method: string;
  params: JsonObject;
}

export interface ResponseFrame {
  protocolVersion: typeof PROTOCOL_VERSION;
  type: "response";
  requestId: string;
  result?: JsonValue;
  error?: { code: string; message: string };
}

export type Frame = RunnerEvent | RequestFrame | ResponseFrame;

function isPlanFrame(frame: unknown): boolean {
  if (!isRecord(frame)) return false;
  if (frame.type === "pi.event" && isRecord(frame.payload)) {
    return typeof frame.payload.tool_name === "string" && PLAN_TOOLS.has(frame.payload.tool_name);
  }
  if (frame.type !== "request" || !isRecord(frame.params)) return false;
  if (frame.method === "workflow.plan_write.validate") return true;
  const { tool_name, details } = frame.params;
  if (frame.method === "tool.execute") return typeof tool_name === "string" && PLAN_TOOLS.has(tool_name);
  return frame.method === "notify" && isRecord(details) && typeof details.kind === "string" &&
    PLAN_NOTIFICATIONS.has(details.kind);
}

export function encodeFrame(frame: Frame): string {
  const line = JSON.stringify(frame);
  if (Buffer.byteLength(line) > (isPlanFrame(frame) ? MAX_PLAN_FRAME_BYTES : MAX_FRAME_BYTES)) {
    throw new Error("JSONL frame exceeds size limit");
  }
  return line;
}

export function decodeFrame(line: string): Frame {
  const size = Buffer.byteLength(line);
  if (size > MAX_PLAN_FRAME_BYTES) throw new Error("JSONL frame exceeds size limit");
  let value: unknown;
  try {
    value = JSON.parse(line);
  } catch {
    if (size > MAX_FRAME_BYTES) throw new Error("JSONL frame exceeds size limit");
    throw new Error("invalid JSONL frame");
  }
  if (size > MAX_FRAME_BYTES && !isPlanFrame(value)) throw new Error("JSONL frame exceeds size limit");
  if (!isRecord(value) || value.protocolVersion !== PROTOCOL_VERSION) {
    throw new Error(`unsupported protocol version; expected ${PROTOCOL_VERSION}`);
  }
  if (value.type === "request") {
    if (!text(value.requestId) || !text(value.method) || !isRecord(value.params)) {
      throw new Error("invalid request frame");
    }
    return value as unknown as RequestFrame;
  }
  if (value.type === "response") {
    if (!text(value.requestId) || Object.hasOwn(value, "result") === Object.hasOwn(value, "error")) {
      throw new Error("invalid response frame");
    }
    if (Object.hasOwn(value, "error")) {
      if (!isRecord(value.error) || !text(value.error.code) || typeof value.error.message !== "string") {
        throw new Error("invalid response error");
      }
    }
    return value as unknown as ResponseFrame;
  }
  if (value.type === "pi.event") {
    if (!text(value.eventId) || !text(value.sessionId) || !text(value.runId) ||
        !text(value.occurredAt) || !text(value.kind) || !isRecord(value.payload)) {
      throw new Error("invalid Pi event frame");
    }
    return value as unknown as RunnerEvent;
  }
  throw new Error("unknown JSONL frame type");
}

/** Normalize a JSON object emitted as text before Pi validates the tool schema. */
export function decodeObjectArgument(args: unknown, field: string): unknown {
  if (!isRecord(args)) return args;
  const value = args[field];
  if (typeof value !== "string") return args;
  if (field === "plan" ? Buffer.byteLength(value) > PLAN_DOCUMENT_MAX_BYTES : value.length > 262144) return args;
  try {
    const decoded: unknown = JSON.parse(value);
    if (isRecord(decoded)) return { ...args, [field]: decoded };
  } catch {
    // GLM can omit the closing bracket of a single completion condition
    // before the next task. Repair only that delimiter, never field values.
    if (field !== "plan") return args;
    const missing = /"completion_conditions"\s*:\s*\[\s*\{\s*"kind"\s*:\s*"(?:[^"\\]|\\.)+"\s*,\s*"description"\s*:\s*"(?:[^"\\]|\\.)+"\s*\}(?=\s*\}\s*,\s*\{\s*"id"\s*:)/;
    const fixed = value.replace(missing, "$&]");
    if (fixed === value) return args;
    try {
      const plan: unknown = JSON.parse(fixed);
      if (isRecord(plan) && Array.isArray(plan.tasks)) return { ...args, plan };
    } catch { /* Keep ambiguous or incomplete inputs for schema validation. */ }
  }
  return args;
}

export function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function text(value: unknown): value is string {
  return typeof value === "string" && value.length > 0;
}
