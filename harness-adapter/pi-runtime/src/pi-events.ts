import { randomUUID } from "node:crypto";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import type { AssistantMessage, Usage, UserMessage } from "@earendil-works/pi-ai";
import type { AgentSessionEvent } from "@earendil-works/pi-coding-agent";
import { PROTOCOL_VERSION, isRecord, type JsonObject, type JsonValue, type RunnerEvent, type RunnerEventKind } from "./protocol.js";

const SECRET = /(^|[_-])(api[_-]?key|authorization|cookie|password|secret|token)($|[_-])/i;
const MAX_STRING = 64 * 1024;
// Pi's beforeToolCall returns only the reason text for a blocked call.
export const toolBlockReasons = {
  superseded_by_user: "A user update superseded this call.",
  external_task_pending: "A submitted platform task is pending. Its terminal callback will resume this task.",
} as const;
const PUBLIC_REPLY_HEADER = "[[echomind:reply]]";
const INLINE_CODE_SPAN = /(?<![\\`])(`+)(?!`)[^\r\n]*?(?<!`)\1(?!`)/g;
const REASONING_TAG = /<\/?(?:think|thinking|analysis|reasoning)(?=[\s/>])/i;

// Check the final, visible body as well as the explicit public reply marker.
// A preview link, an example in code, or a different report cannot settle it.
export function isReportReply(message: AssistantMessage, body: unknown, version: string): boolean {
  if (message.stopReason !== "stop" || typeof body !== "string" ||
      message.content.some(part => part.type === "toolCall")) return false;
  const text = message.content.flatMap(part => part.type === "text" ? [part.text] : []).join("\n");
  const prose = body.replace(INLINE_CODE_SPAN, " ");
  return text.trimStart().startsWith(PUBLIC_REPLY_HEADER) && !prose.includes("```") &&
    [...prose.matchAll(/(?<![!\\])\[[^\]\n]+\]\(#echomind-report=(v[0-9]+)\)/g)]
      .some(match => match[1] === version);
}

// Only use fixed labels for missing display metadata. Never echo a path or
// change the model's arguments, tool validation, or persisted Pi transcript.
function readTitle(path: string): string {
  if (path.startsWith("pi/terminal-output/")) return "查看工具输出";
  if (path.startsWith("knowledge/nodes/")) {
    const node = path.split("/")[2] ?? "";
    if (node.startsWith("ModelTrainGRPO")) return "核对 GRPO 训练节点";
    if (node.startsWith("GRPO")) return "核对 GRPO 训练参数";
    if (node.startsWith("ModelTrainSFT")) return "核对 SFT 训练节点";
    if (node.startsWith("RewardItem")) return "查看奖励函数参数";
    if (node.startsWith("Reward")) return "核对奖励配置";
    if (node.startsWith("ModelValidateReward")) return "查看奖励验证规则";
    if (node.startsWith("DatasetConfigBuilderVision")) return "核对图像数据字段";
    if (node.startsWith("Dataset")) return "核对数据集配置";
    if (node.startsWith("Training")) return "核对训练参数";
    if (node.startsWith("ModelConfig")) return "查看模型配置";
    return "查阅工作流节点说明";
  }
  if (path.startsWith("knowledge/")) return "查阅平台文档";
  if (path.startsWith(".agents/skills/")) {
    const skill = path.split("/")[2];
    if (skill === "training-resource-config") return "查看训练资源要求";
    if (skill === "generate-workflow-dsl") return "查阅工作流配置规范";
    if (skill === "workflow-execution") return "核对工作流提交要求";
    if (skill === "inference-evaluation" || skill === "model-evaluation-preparation") return "查阅评测说明";
    return "查阅操作指南";
  }
  if (/\.jsonl?$/i.test(path)) return "读取结构化数据";
  if (/\.py$/i.test(path)) return "查看脚本内容";
  if (/\.mdx?$/i.test(path)) return "查阅文档";
  return "读取文件";
}

function displayReadArgs(raw: unknown): unknown {
  if (!isRecord(raw)) return raw;
  const args = raw.mode === "functions.read" && isRecord(raw.parameters) ? raw.parameters : raw;
  if (typeof args.path !== "string" || !args.path ||
      [raw.activity_title, args.activity_title].some(value => typeof value === "string" && value.trim())) return raw;
  return { ...raw, activity_title: readTitle(args.path) };
}

export class PiEventNormalizer {
  private messageId: string | undefined;
  private commandId: string | undefined;
  turnId: string | undefined;
  private messageRole: "user" | "assistant" | undefined;
  private readonly toolArguments = new Map<string, { args: JsonValue; turnId?: string }>();

  constructor(private readonly sessionId: string, readonly runId: string, private readonly pendingCommandIds: string[] = [], private readonly storageUrls = new Map<string, string>(), readonly taskId?: string, private readonly projectCallback = false) {}

  private publicHeader: string | null = "";
  private pendingTag = "";
  private streamedReply?: "preparation" | "project";
  private reasoningBlock: number | undefined;
  private readonly publishedArguments = new Map<string, string>();

  translate(event: AgentSessionEvent, publicUpdates = false, preparation = false, projectDialogue = false, source?: "main" | "platform"): RunnerEvent[] {
    const directReply = preparation && !!this.turnId && !this.taskId;
    const projectReply = projectDialogue || this.projectCallback;
    switch (event.type) {
      case "agent_start": return [this.make("agent.started", {})];
      case "agent_end": return [];
      case "turn_end": return [];
      case "turn_start": return [];
      case "compaction_start":
        return [this.make("context_compaction.updated", { status: "started" })];
      case "compaction_end":
        return [this.make("context_compaction.updated", {
          status: event.errorMessage ? "failed" : event.result ? "completed" : "skipped",
        })];
      case "message_start": return this.startMessage(event.message, source);
      case "message_update": {
        const update = event.assistantMessageEvent;
        if (publicUpdates && update.type === "toolcall_delta") {
          const block = update.partial.content[update.contentIndex];
          if (block?.type !== "toolCall" || !block.id || block.name !== "publish_echomind_update") return [];
          const message = block.arguments.message;
          const previous = this.publishedArguments.get(block.id) ?? "";
          if (typeof message !== "string" || !message.startsWith(previous)) return [];
          // A JSON escape or a surrogate pair may still be incomplete at the chunk boundary.
          const decoded = message.replace(/[\\\uD800-\uDBFF]+$/u, "");
          const stable = decoded.slice(0, publicTextLength(decoded));
          const text = stable.slice(previous.length);
          if (!text) return [];
          this.publishedArguments.set(block.id, stable);
          return [this.make("message.delta", {
            message_id: `echomind-update:${this.runId}:${block.id}`, text, public_delta: text,
          })];
        }
        if (!this.messageId || this.messageRole !== "assistant") return [];
        if (update.type === "thinking_delta") {
          const block = update.partial?.content?.[update.contentIndex];
          if (!reasoningText(block) || typeof update.delta !== "string" || !update.delta) return [];
          const separator = this.reasoningBlock !== undefined && this.reasoningBlock !== update.contentIndex ? "\n\n" : "";
          this.reasoningBlock = update.contentIndex;
          return [this.make("message.delta", {
            message_id: this.messageId, text: "", reasoning_delta: separator + update.delta,
          })];
        }
        if (update.type !== "text_delta") return [];
        const text = update.delta;
        const visible = publicUpdates || directReply || projectReply ? this.publicReplyDelta(text) : "";
        const payload: JsonObject = { message_id: this.messageId, text };
        if (visible) {
          if (directReply) {
            payload.preparation_reply_delta = visible;
            this.streamedReply = "preparation";
          } else if (projectReply) {
            payload.project_reply_delta = visible;
            this.streamedReply = "project";
          } else payload.public_delta = visible;
        }
        return [this.make("message.delta", payload)];
      }
      case "message_end": {
        // A preparation callback can finish the user's request without a new user turn.
        const callbackReply = preparation && !!this.taskId && /^(?:preparation-evidence|preparation-review):/.test(this.taskId);
        return this.endMessage(event.message, directReply, projectReply, callbackReply, source);
      }
      case "tool_execution_start": {
        const args = sanitizeJson(source && event.toolName === "read" ? displayReadArgs(event.args) : event.args);
        this.toolArguments.set(event.toolCallId, { args, turnId: this.turnId });
        return [this.make("tool.started", {
          ...(source ? { agent_role: source } : {}),
          tool_call_id: event.toolCallId, tool_name: visibleToolName(event.toolName), arguments: args,
        })];
      }
      case "tool_execution_update": return [this.make("tool.progress", {
        tool_call_id: event.toolCallId, tool_name: visibleToolName(event.toolName), ...resultPayload(event.partialResult),
      }, this.toolArguments.get(event.toolCallId)?.turnId ?? null)];
      case "tool_execution_end": {
        if (event.toolName === "get_storage_url" && !event.isError && isRecord(event.result) && Array.isArray(event.result.content)) {
          for (const block of event.result.content) {
            if (!isRecord(block) || block.type !== "text" || typeof block.text !== "string") continue;
            for (const url of block.text.match(URL_PATTERN) ?? []) {
              const key = signedUrlIdentity(url);
              if (key) this.storageUrls.set(key, url);
            }
          }
        }
        const arguments_ = this.toolArguments.get(event.toolCallId);
        this.toolArguments.delete(event.toolCallId);
        const result = resultPayload(event.result);
        return [this.make(event.isError ? "tool.failed" : "tool.completed", {
          tool_call_id: event.toolCallId, tool_name: visibleToolName(event.toolName), ...result,
          ...(arguments_ !== undefined ? { arguments: arguments_.args } : {}),
          ...(event.isError ? { error_code: toolErrorCode(event.toolName, event.result) } : {}),
        }, arguments_?.turnId ?? null)];
      }
      default: return [];
    }
  }

  private publicReplyDelta(text: string): string {
    const header = PUBLIC_REPLY_HEADER;
    if (this.publicHeader === null) return "";
    if (this.publicHeader !== header) {
      const prefix = (this.publicHeader + text).trimStart();
      if (!prefix.startsWith(header)) {
        this.publicHeader = header.startsWith(prefix) ? prefix : null;
        return "";
      }
      this.publicHeader = header;
      text = prefix.slice(header.length);
    }
    const chunk = this.pendingTag + text;
    const length = publicTextLength(chunk);
    this.pendingTag = chunk.slice(length);
    if (REASONING_TAG.test(this.pendingTag)) {
      this.publicHeader = null;
      this.pendingTag = "";
    }
    return chunk.slice(0, length);
  }

  private startMessage(message: AgentMessage, source?: "main" | "platform"): RunnerEvent[] {
    if (message.role !== "user" && message.role !== "assistant") return [];
    this.publicHeader = "";
    this.pendingTag = "";
    this.streamedReply = undefined;
    this.reasoningBlock = undefined;
    this.publishedArguments.clear();
    this.messageId = randomUUID();
    this.messageRole = message.role;
    this.commandId = message.role === "user" ? this.pendingCommandIds.shift() : undefined;
    if (this.commandId) this.turnId = this.commandId;
    return [this.make("message.started", {
      message_id: this.messageId, role: message.role,
      ...(message.role === "assistant" && source ? { agent_role: source } : {}),
      ...(this.commandId ? { command_id: this.commandId } : {}),
      content: messageContent(message),
    })];
  }

  private endMessage(message: AgentMessage, directReply: boolean, projectDialogue: boolean, callbackReply: boolean, source?: "main" | "platform"): RunnerEvent[] {
    if (message.role !== "user" && message.role !== "assistant") return [];
    const id = this.messageRole === message.role && this.messageId ? this.messageId : randomUUID();
    this.messageId = undefined;
    this.messageRole = undefined;
    const content = messageContent(message, message.role === "assistant"
      ? (text) => text.replace(MARKDOWN_LINK_PATTERN, (_link, label: string, url: string) =>
          `${label}${this.storageUrls.get(signedUrlIdentity(url) ?? "") ?? url})`)
      : undefined);
    // Only the paired agents can opt into public commentary alongside a tool call.
    const relayToolTurn = source !== undefined && message.role === "assistant" && message.stopReason === "toolUse"
      && message.content.some(block => block.type === "toolCall");
    let reply: string | undefined;
    if ((directReply || projectDialogue || callbackReply) && message.role === "assistant" &&
      (relayToolTurn || (message.stopReason === "stop" && !message.content.some(block => block.type === "toolCall")))) {
      const text = content.flatMap(block => isRecord(block) && typeof block.text === "string" ? [block.text] : []).join("\n").trimStart();
      const marked = text.startsWith(PUBLIC_REPLY_HEADER);
      const body = marked ? text.slice(PUBLIC_REPLY_HEADER.length) : text;
      // Code spans can be identified safely once the complete reply is available.
      const prose = marked ? body.replace(INLINE_CODE_SPAN, " ") : body;
      if ((marked || (!relayToolTurn && source !== "platform" && !callbackReply && !this.projectCallback)) && !REASONING_TAG.test(prose)) reply = body.trim();
    }
    const reasoning = message.role === "assistant" && Array.isArray(message.content)
      ? message.content.map(reasoningText).filter(Boolean).join("\n\n") : "";
    const events = [this.make("message.completed", {
      message_id: id, role: message.role, ...(this.commandId ? { command_id: this.commandId } : {}), content,
      ...(reasoning || (message.role === "assistant" && this.reasoningBlock !== undefined) ? { reasoning } : {}),
      ...(relayToolTurn && reply ? { intermediate: true } : {}),
      ...((directReply || callbackReply) && (reply !== undefined || this.streamedReply === "preparation")
        ? { preparation_reply: reply ?? "" } : {}),
      ...(projectDialogue && message.role === "assistant" && (reply || this.streamedReply === "project")
        ? { project_reply: reply || null } : {}),
    })];
    this.reasoningBlock = undefined;
    this.commandId = undefined;
    this.streamedReply = undefined;
    if (message.role === "assistant") {
      events.push(this.make("usage.updated", usagePayload(message.usage)));
    }
    return events;
  }

  private make(kind: RunnerEventKind, payload: JsonObject, turnId: string | null | undefined = this.turnId): RunnerEvent {
    return { protocolVersion: PROTOCOL_VERSION, type: "pi.event", eventId: randomUUID(), sessionId: this.sessionId,
      runId: this.runId, turnId: turnId ?? undefined, taskId: this.taskId, occurredAt: new Date().toISOString(), kind, payload };
  }
}

// Hold a possible reasoning delimiter across network chunks. Other HTML and
// ordinary less-than signs can be streamed as soon as they are unambiguous.
function publicTextLength(text: string): number {
  const complete = REASONING_TAG.exec(text);
  if (complete) return complete.index;
  const last = text.lastIndexOf("<");
  if (last < 0) return text.length;
  const suffix = text.slice(last).toLowerCase();
  return ["think", "thinking", "analysis", "reasoning"].some(name =>
    (`<${name}`).startsWith(suffix) || (`</${name}`).startsWith(suffix)) ? last : text.length;
}

function visibleToolName(name: string): string { return name === "bash" ? "terminal" : name; }

const URL_PATTERN = /https?:\/\/[^\s<>"'`\\)\]]+/g;
const MARKDOWN_LINK_PATTERN = /(\[[^\]\n]*\]\()(https?:\/\/[^\s<>"'`\\)\]]+)\)/g;

function signedUrlIdentity(value: string): string | undefined {
  try {
    const url = new URL(value);
    if (!url.searchParams.has("X-Amz-Signature")) return undefined;
    url.searchParams.delete("X-Amz-Signature");
    url.searchParams.sort();
    return url.href;
  } catch {
    return undefined;
  }
}

function reasoningText(block: AssistantMessage["content"][number] | undefined): string {
  return block?.type === "thinking" && !block.redacted && typeof block.thinking === "string" ? block.thinking : "";
}

function messageContent(message: UserMessage | AssistantMessage, restore: (text: string) => string = (text) => text): JsonValue[] {
  if (typeof message.content === "string") return [{ type: "text", text: restore(message.content) }];
  return message.content.flatMap((block): JsonValue[] => block.type === "text"
    ? [{ type: "text", text: restore(block.text) }]
    : block.type === "image" ? [{ type: "image", mime_type: block.mimeType, data: block.data }] : []);
}

function usagePayload(usage: Usage): JsonObject {
  return { input_tokens: usage.input, output_tokens: usage.output, cached_tokens: usage.cacheRead, cost_usd: usage.cost.total };
}

function toolErrorCode(name: string, result: unknown): string {
  if (!isRecord(result)) return "tool_execution_failed";
  const details = isRecord(result.details) ? result.details : {};
  if (typeof details.error_code === "string" && details.error_code.trim()) return details.error_code.slice(0, MAX_STRING);
  if (details.failure_stage === "transport") return "tool_transport_failed";
  const first = Array.isArray(result.content) ? result.content[0] : undefined;
  const text = isRecord(first) && typeof first.text === "string" ? first.text : "";
  if (text.startsWith(`Validation failed for tool "${name}":`)) return "invalid_tool_arguments";
  if (text.startsWith("PATH_SCOPE_ERROR: ")) return "PATH_SCOPE_ERROR";
  if (name === "read" && text.startsWith("File not found: ")) return "path_not_found";
  if (text.startsWith("request_failed: ")) return "request_failed";
  for (const [code, reason] of Object.entries(toolBlockReasons)) {
    if (text === reason) return code;
  }
  return "tool_execution_failed";
}

function resultPayload(result: unknown): JsonObject {
  if (!isRecord(result)) return { content: [], details: null };
  const details = result.details === null || isRecord(result.details) ? sanitizeJson(result.details) : null;
  return { content: Array.isArray(result.content) ? sanitizeJson(result.content) : [], details };
}

export function sanitizeJson(value: unknown, depth = 0, key = ""): JsonValue {
  if (SECRET.test(key)) return "[REDACTED]";
  if (value === null || typeof value === "boolean") return value;
  if (typeof value === "string") return value.slice(0, MAX_STRING);
  if (typeof value === "number") return Number.isFinite(value) ? value : String(value);
  if (depth >= 8) return "[TRUNCATED]";
  if (Array.isArray(value)) return value.slice(0, 100).map((item) => sanitizeJson(item, depth + 1));
  if (!isRecord(value)) return String(value);
  return Object.fromEntries(Object.entries(value).slice(0, 100).map(([name, child]) => [name, sanitizeJson(child, depth + 1, name)]));
}
