import { randomUUID } from "node:crypto";
import type { AgentTool } from "@earendil-works/pi-agent-core";
import type { ImageContent, TextContent, TSchema } from "@earendil-works/pi-ai";
import type { AgentSession, SessionEntry } from "@earendil-works/pi-coding-agent";
import { redact } from "./observability/recorder.js";
import { isRecord } from "./protocol.js";
import { isPlanPreflight } from "./session-policy.js";
import { redactSignedUrls } from "./subagent-display.js";

export type RelaySide = "main" | "platform";
interface Transfer {
  id: string;
  runId: string;
  from: RelaySide;
  to: RelaySide;
  payload: string;
}

const JOURNAL = "pyromind.relay_state";
const HANDOFF = "pyromind.handoff";
const DELTA = "pyromind.context_delta";

type Sanitize = (value: unknown) => unknown;

function serialize(value: unknown, sanitize: Sanitize): string {
  return JSON.stringify(sanitize(value), (_, item) =>
    typeof item === "string" ? redactSignedUrls(item) : item);
}

function prose(value: string): string {
  return value
    .replace(/<(think|thinking|analysis|reasoning)\b[^>]*>[\s\S]*?(?:<\/\1\s*>|$)/gi, "")
    .replace(/^\s*\[\[[\w-]+:reply\]\]/, "").trim();
}

function text(content: unknown): string {
  if (typeof content === "string") return content;
  return Array.isArray(content) ? content.filter(isRecord)
    .map(block => block.type === "text" && typeof block.text === "string" ? block.text : "").join("") : "";
}

function userText(entry: Extract<SessionEntry, { type: "custom_message" }>): string {
  const visible = isRecord(entry.details) ? entry.details.visible_text : undefined;
  return typeof visible === "string" ? visible : text(entry.content);
}

// Read the active branch before compaction so unsent calls and observations
// survive a cut. Summaries and inbound handoffs would duplicate history.
function updates(branch: SessionEntry[], textAlreadySent: number) {
  const changes: object[] = [];
  const images: ImageContent[] = [];
  const image = (block: ImageContent) => ({
    type: "image", attachment: images.push({ type: "image", data: block.data, mimeType: block.mimeType }),
  });
  const edits = new Map(branch.flatMap(entry =>
    entry.type === "context_edit" ? [[entry.targetId, entry.replacement] as const] : []));
  for (const [index, entry] of branch.entries()) {
    const includeText = index >= textAlreadySent;
    const edit = edits.get(entry.id);
    if (edit === null) continue;
    if (entry.type === "custom_message" && entry.customType === "pyromind.external_task" &&
        isRecord(entry.details) && entry.details.origin === "user") {
      if (includeText) changes.push({ user: edit ? text(edit.content) : userText(entry) });
      const content = edit?.content ?? entry.content;
      if (Array.isArray(content)) {
        for (const block of content) if (block.type === "image") changes.push({ user: image(block) });
      }
    }
    if (entry.type !== "message") continue;
    const message = entry.message;
    if (message.role !== "user" && message.role !== "assistant" && message.role !== "toolResult") continue;
    const content = edit?.content ?? message.content;
    const blocks = typeof content === "string" ? [{ type: "text" as const, text: content }] : content;
    // The delegation itself is delivered once in HANDOFF, not replayed as a tool.
    if (message.role === "toolResult") {
      const { toolCallId, toolName, isError } = message;
      if (toolName === "handoff_to_platform") continue;
      const result: object[] = [];
      for (const block of blocks) {
        if (block.type === "text") result.push({ type: "text", text: block.text });
        if (block.type === "image") result.push(image(block));
      }
      if (!edit && !result.length && toolName === "ask_user" &&
          isRecord(message.details) && isRecord(message.details.user_input)) {
        result.push({ userAnswer: message.details.user_input });
      }
      changes.push({ type: "toolResult", toolCallId, toolName, isError, content: result });
    } else {
      for (const block of blocks) {
        if (block.type === "text" && includeText) {
          if (message.role === "user") changes.push({ user: block.text });
          else {
            const value = prose(block.text);
            if (value) changes.push({ main: value });
          }
        } else if (block.type === "image") {
          changes.push({ user: image(block) });
        } else if (block.type === "toolCall" && block.name !== "handoff_to_platform") {
          const { id, name, arguments: args } = block;
          changes.push({ type: "toolCall", id, name, arguments: args });
        }
      }
    }
  }
  return { changes, images };
}

function delta(main: AgentSession, platform: AgentSession, sanitize: Sanitize) {
  const source = main.sessionManager;
  const branch = source.getBranch();
  const sourceId = source.getSessionId();
  let previous: string | undefined;
  let backfill = false;
  for (const entry of platform.sessionManager.getBranch().reverse()) {
    if (entry.type !== "custom_message" || (entry.customType !== HANDOFF && entry.customType !== DELTA)) continue;
    const cursor = entry.details;
    if (isRecord(cursor) && cursor.sourceId === sourceId && typeof cursor.through === "string") {
      previous = cursor.through;
      backfill = cursor.toolHistory !== true;
      break;
    }
  }
  const start = previous ? branch.findIndex(e => e.id === previous) + 1 : 0;
  // Legacy cursors only covered dialogue. Backfill missing tool history and
  // images once without repeating the user's previous instructions.
  const { changes, images } = backfill ? updates(branch, start) : updates(branch.slice(start), 0);
  const reset = previous && !start ? "This active branch supersedes earlier discussions.\n" : "";
  return {
    content: changes.length || reset ? reset +
      "Main's conversation updates. Tool calls and results are historical evidence. " +
      "Distinguish user answers from suggested options. Check approvals against current execution state.\n" +
      serialize(changes, sanitize) + "\n" : "",
    images,
    cursor: { sourceId, through: source.getLeafId(), toolHistory: true },
  };
}

function withImages(content: string, images: ImageContent[] = []): string | (TextContent | ImageContent)[] {
  return images.length ? [{ type: "text", text: content }, ...images] : content;
}

// A user can delegate a read-only preview through Main. A callback that
// initiates a new decision must not inherit the previous user's preview scope.
function previewOnly(main: AgentSession) {
  const entry = main.sessionManager.getBranch().findLast(e =>
    (e.type === "message" && e.message.role === "user") ||
    (e.type === "custom_message" && [HANDOFF, "pyromind.external_task"].includes(e.customType)));
  if (entry?.type === "message" && entry.message.role === "user") return isPlanPreflight(text(entry.message.content));
  return entry?.type === "custom_message" && entry.customType === "pyromind.external_task" &&
    isRecord(entry.details) && entry.details.origin === "user" && isPlanPreflight(userText(entry));
}

// A proposed plan in Platform prose is not an approval receipt. Carry only
// the most recent save observation in this delegation, never the plan body.
function planSaveEvidence(branch: SessionEntry[]) {
  for (let i = branch.length - 1; i >= 0; i--) {
    const entry = branch[i];
    if (entry.type === "custom_message" && [HANDOFF, "pyromind.external_task", "pyromind.recovery"].includes(entry.customType)) break;
    if (entry.type !== "message") continue;
    const m = entry.message;
    if (m.role === "user") break;
    if (m.role !== "toolResult" || !["set_preparation_plan", "set_iteration_plan"].includes(m.toolName)) continue;
    const d = m.details;
    if (!m.isError && isRecord(d) && d.resultCategory !== "failure" && d.phase === "ready" &&
        d.approval_required === true && typeof d.revision === "number" && Number.isSafeInteger(d.revision) && d.revision > 0) {
      return { tool: m.toolName, phase: "ready", revision: d.revision, approval_required: true };
    }
    return "Unconfirmed. Reconcile current state before any write. Do not claim a new save.";
  }
  return "No new save receipt observed. Do not claim a new save or ask for UI approval based on prose alone.";
}

function handoffCompleted(branch: SessionEntry[], index: number): boolean {
  for (let i = index + 1; i < branch.length; i++) {
    const entry = branch[i];
    // An unrelated callback can finish while this delivery is deferred.
    if (entry.type === "custom_message" &&
        ["pyromind.external_task", "pyromind.recovery", "agentgenome.stage"].includes(entry.customType)) return false;
    if (entry.type !== "message") continue;
    const message = entry.message;
    if (message.role === "user") return false;
    if (message.role === "assistant" && message.stopReason === "stop" &&
        !message.content.some(block => block.type === "toolCall")) return true;
  }
  return false;
}

export class SessionRelay {
  private sessions!: Record<RelaySide, AgentSession>;
  private sanitize: Sanitize = redact;
  private current?: Transfer;
  private delivering?: Transfer;
  private deferredId?: string;

  constructor(
    private readonly runId: () => string | undefined,
    private readonly suspended: () => boolean = () => false,
  ) {}

  get pending(): Transfer | undefined {
    return this.current === this.delivering || this.current?.id === this.deferredId ? undefined : this.current;
  }

  // Keep the journal recoverable on attach without blocking independent callbacks.
  deferUntilAttach() {
    if (this.pending) this.deferredId = this.pending.id;
  }

  supersedeDeferred(runId?: string) {
    if (this.current && this.current.id === this.deferredId &&
        (runId === undefined || runId === this.current.runId)) this.cancel();
  }

  attach(main: AgentSession, platform: AgentSession, sanitize: Sanitize = redact) {
    this.sanitize = sanitize;
    this.sessions = { main, platform };
    // One journal on the original persistent session orders transfers in both
    // directions. A return transfer atomically supersedes the previous one.
    const latest = platform.sessionManager.getBranch().findLast(e => e.type === "custom" && e.customType === JOURNAL);
    if (latest?.type === "custom" && isRecord(latest.data)) {
      const { id, runId, from, to, payload } = latest.data;
      if (typeof id === "string" && typeof runId === "string" && typeof payload === "string" &&
          (from === "platform" || from === "main") && (to === "main" || to === "platform") && from !== to) {
        this.current = { id, runId, from, to, payload };
      }
    }
    for (const side of ["main", "platform"] as const) {
      const { agent } = this.sessions[side];
      const before = agent.beforeToolCall;
      agent.beforeToolCall = async (call, signal) => {
        if (this.pending?.from === side) {
          return { block: true, terminate: true, reason: "Control has already transferred." };
        }
        return before?.(call, signal);
      };
      const finish = agent.finishTurn;
      agent.finishTurn = async (turn, signal) => {
        const decision = await finish?.(turn, signal) ?? undefined;
        return this.pending?.from === side ? { action: "end" } : decision;
      };
    }
  }

  tool(from: RelaySide): AgentTool {
    const forward = from === "main";
    const to = forward ? "platform" : "main";
    const field = forward ? "objective" : "summary";
    return {
      name: "handoff_to_" + to,
      label: forward ? "Delegate execution" : "Return findings",
      description: forward
        ? "Transfer control to the platform agent. Conversation context is shared automatically."
        : "Return verified execution results and key findings to the main engineer, with supporting artifact paths and any decision needed. For a requested draft, save it with the plan tool when ready or report what blocks saving. Omit logs and routine progress.",
      parameters: {
        type: "object", additionalProperties: false,
        ...(!forward && { required: ["summary"] }),
        properties: forward ? {
          objective: { type: "string", description: "Optional additional context for the delegated task." },
        } : {
          summary: { type: "string", minLength: 1 },
          artifacts: { type: "array", items: { type: "string" } },
          question: { type: "string" },
        },
      } as TSchema,
      executionMode: "sequential",
      execute: async (_callId, args, signal) => {
        signal?.throwIfAborted();
        const activeRun = this.runId();
        if (!activeRun || this.pending) throw new Error("No active turn to transfer");
        // A restored turn runs under a fresh runner ID. Keep the initiating
        // notification binding across return transfers and further restarts.
        const runId = this.delivering?.runId ?? activeRun;
        if (!isRecord(args)) throw new Error("Invalid handoff arguments");
        const value = args[field];
        if (value !== undefined && typeof value !== "string") throw new Error("Invalid " + field);
        const message = prose(value ?? "");
        if (!forward && !message) throw new Error("Missing summary");
        const payload = message ? serialize({
          [field]: message,
          ...(!forward && { plan_save_this_handoff: planSaveEvidence(this.sessions.platform.sessionManager.getBranch()) }),
          ...(!forward && Array.isArray(args.artifacts) && { artifacts: args.artifacts.filter(v => typeof v === "string") }),
          ...(!forward && typeof args.question === "string" && { question: prose(args.question) }),
        }, this.sanitize) : "";
        const intent: Transfer = { id: randomUUID(), runId, from, to, payload };
        this.sessions.platform.sessionManager.appendCustomEntry(JOURNAL, intent);
        this.current = intent;
        return { content: [{ type: "text", text: "Control transferred." }], details: { handoff_id: intent.id }, terminate: true };
      },
    };
  }

  cancel() {
    if (!this.current) return;
    this.sessions.platform.sessionManager.appendCustomEntry(JOURNAL, { settled: this.current.id });
    this.current = undefined;
  }

  async sync() {
    const { main, platform } = this.sessions;
    const { content, cursor, images } = delta(main, platform, this.sanitize);
    if (content) await platform.sendCustomMessage({
      customType: DELTA, content: withImages(content, images), display: false, details: cursor,
    }, { triggerTurn: false });
  }

  async deliver({ triggerTurn = true } = {}) {
    const intent = this.pending;
    if (!intent || this.delivering) throw new Error("No pending transfer to deliver");
    const target = this.sessions[intent.to];
    if (target.isStreaming) throw new Error("Transfer recipient is busy");
    const branch = target.sessionManager.getBranch();
    const index = branch.findLastIndex(entry =>
      entry.type === "custom_message" && entry.customType === HANDOFF && isRecord(entry.details) && entry.details.id === intent.id);
    const received = index >= 0;
    if (received && (!triggerTurn || handoffCompleted(branch, index))) {
      this.cancel();
      return;
    }
    const update = !received && intent.from === "main" ? delta(this.sessions.main, target, this.sanitize) : undefined;
    const preview = intent.from === "main" && previewOnly(this.sessions.main);
    const content = received
      ? "Resume the interrupted handoff already in this conversation. Reconcile existing receipts and artifacts before continuing. Do not repeat a submission."
      : (update?.content ?? "") + (intent.from === "main" ? "Main delegated this outcome" : "Platform findings") +
        " (no change to user authorization)" + (intent.payload ? ":\n" + intent.payload : ".");
    // A fresh handoff resets the progressive catalog, even if a previous
    // turn used the plan tool. Match the objective only, never replayed history.
    const iteration = intent.from === "main" && !preview &&
      /\bset_iteration_plan\b|保存.{0,20}(?:下一轮|GRPO|迭代).*?计划|save (?:the )?(?:next|iteration|GRPO) plan/i.test(intent.payload);
    this.delivering = intent;
    try {
      await target.sendCustomMessage({
        customType: HANDOFF, content: withImages(content, update?.images), display: false,
        details: { id: intent.id, ...update?.cursor, ...(preview && { plan_preflight: true }), ...(iteration && { iteration_plan: true }) },
      }, { triggerTurn });
      if (this.current === intent && !this.suspended()) this.cancel();
    } finally {
      this.delivering = undefined;
    }
  }
}
