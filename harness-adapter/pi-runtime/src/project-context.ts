import type { AgentMessage } from "@earendil-works/pi-agent-core";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { isContextBoundary, type ContextMetrics } from "./context-system.js";
import { ContextFolding } from "./context-folding.js";
import type { ObservationRecorder } from "./observability/recorder.js";
import { isRecord } from "./protocol.js";
import type { JsonlRpcPeer } from "./rpc-peer.js";

type View = "decision" | "execution";
const executionKinds = new Set(["project_start", "project_continue", "echomind_resource_repair",
  "echomind_debug_repair", "evaluation_failure", "preparation_eval_failure"]);
const decisions = new Set(["get_project_assets", "set_iteration_plan",
  "set_preparation_plan", "review_reward_cases", "review_iteration_reward", "training_analysis", "eval_inspect"]);
const updates = new Set(["record_plan_task", "submit_workflow", "run_checkpoint_eval", "studio_task_status", "ask_user"]);

function dispatch(message: AgentMessage) {
  if (message.role !== "custom" || message.customType !== "pyromind.external_task" ||
      !isRecord(message.details) || typeof message.details.task_id !== "string" ||
      !["project_start", "project_continue"].includes(String(message.details.kind))) return;
  return message.details.task_id;
}

export function withProjectContext(history: AgentMessage[], memory: string, view: View) {
  const boundary = history.findLastIndex(isContextBoundary);
  const messages = history.map((message, index) => {
    const id = dispatch(message);
    if (view !== "decision" || index >= boundary || !id || message.role !== "custom") return message;
    return { ...message, content: "Historical dispatch " + id + ". Check current receipts before acting." };
  });
  // Insert at a turn boundary, leaving the cached prefix and tool pairs intact.
  const afterSummary = history.findLastIndex(m => m.role === "compactionSummary") + 1;
  messages.splice(Math.max(afterSummary, boundary), 0, {
    role: "custom", customType: "pyromind.project_memory", content: memory,
    display: false, timestamp: 0,
  });
  return messages;
}

const mutableSections = new Set(["Evidence", "Latest attempts", "Latest attempts & recovery", "Bindings & artifacts"]);
function sectionUpdate(previous: string, current: string, version: number) {
  if (!/^# EchoMind (Decision|Execution) Context\n/.test(previous)) return;
  const sections = (value: string) => value.split(/\n(?=## )/);
  const before = sections(previous);
  const after = sections(current);
  const fixed = (parts: string[]) => parts.filter(part => !mutableSections.has(part.split("\n", 1)[0].slice(3)));
  if (JSON.stringify(fixed(before)) !== JSON.stringify(fixed(after))) return;
  const titles = new Set(after.map(part => part.split("\n", 1)[0]));
  if (titles.size !== after.length || new Set(before.map(part => part.split("\n", 1)[0])).size !== before.length ||
      before.some(part => !titles.has(part.split("\n", 1)[0]))) return;
  const changes = after.filter(part => !before.includes(part));
  if (!changes.length) return;
  return [
    "# EchoMind memory update " + version,
    "Replace the following sections in full. Historical evidence only, not permission. User limits and live receipts prevail.",
    ...changes,
  ].join("\n");
}

function completeToolBatch(messages: AgentMessage[]) {
  const last = messages.at(-1);
  if (last?.role !== "toolResult") return false;
  const results = new Set<string>();
  for (let i = messages.length - 1; i >= 0; i--) {
    const m = messages[i];
    if (m.role === "toolResult") {
      if (results.has(m.toolCallId)) return false;
      results.add(m.toolCallId);
      continue;
    }
    if (m.role !== "assistant") return false;
    const calls = m.content.filter(c => c.type === "toolCall");
    return calls.length === results.size && calls.every(c => results.delete(c.id));
  }
  return false;
}

// Request-only overlays. An update must stay after the complete tool batch that produced it.
class MemoryProjection {
  private updates: { end: number; id: string; content: string }[] = [];
  private base = "";
  private latest = "";

  reset(memory = "") {
    this.base = this.latest = memory;
    this.updates = [];
  }

  get count() { return this.updates.length; }
  get chars() { return this.base.length + this.updates.reduce((n, u) => n + u.content.length, 0); }

  apply(messages: AgentMessage[], memory: string, view: View) {
    if (!this.base || this.updates.some(({ end, id }) => {
      const anchor = messages[end - 1];
      return anchor?.role !== "toolResult" || anchor.toolCallId !== id;
    })) this.reset(memory);
    if (this.latest !== memory) {
      const last = messages.at(-1);
      const delta = sectionUpdate(this.latest, memory, this.count + 1);
      if (delta && this.chars + delta.length <= 6000 && this.count < 3 &&
          messages.length > (this.updates.at(-1)?.end ?? 0) &&
          last?.role === "toolResult" && completeToolBatch(messages)) {
        this.updates.push({ end: messages.length, id: last.toolCallId, content: delta });
        this.latest = memory;
      } else this.reset(memory);
    }
    const projected = withProjectContext(messages, this.base, view);
    for (const [i, update] of this.updates.entries()) {
      projected.splice(update.end + 1 + i, 0, {
        role: "custom", customType: "pyromind.project_memory_update",
        content: update.content, display: false, timestamp: 0,
      });
    }
    return projected;
  }
}

interface Options {
  memory: boolean;
  workspaceOnly?: boolean;
  incremental: boolean;
  restored: () => boolean;
  revision: () => number | undefined;
  folding?: ContextFolding;
  metrics?: ContextMetrics;
  peer: Pick<JsonlRpcPeer, "request">;
  recorder: Pick<ObservationRecorder, "gap" | "contextProjection">;
}

// Pi 1.2 scans every retained assistant after a cut and dereferences its
// usage. Older transcripts may omit it. Do not lose a reply or rebuilt memory
// over this missing sample, and let unrelated SDK errors surface.
export function projectedUsage(
  context: Pick<ExtensionContext, "getContextUsage">,
  recorder: Pick<ObservationRecorder, "gap">,
) {
  try { return context.getContextUsage(); }
  catch (error) {
    if (!(error instanceof TypeError) ||
        error.message !== "Cannot read properties of undefined (reading 'totalTokens')") throw error;
    recorder.gap("context_usage_unavailable", error);
    return undefined;
  }
}

export function projectContext(options: Options) {
  return (pi: ExtensionAPI) => {
    options.metrics?.install(pi);
    const enabled = process.env.PYROMIND_PI_RESEARCH_CONTEXT !== "0";
    const incremental = options.incremental && enabled && process.env.PYROMIND_PI_MEMORY_DELTAS !== "0";
    const projection = new MemoryProjection();
    let view: View = "decision";
    let trigger: string | undefined;
    let memory: string | undefined;
    let revision: number | undefined;
    let compacted = false;
    let turns = 0;
    let initialUser = false;
    const refresh = (reason: string, next: View) => {
      if (next !== view || ["user", "notification", "user_update", "compaction"].includes(reason)) projection.reset();
      trigger = reason;
      view = next;
      memory = undefined;
    };
    pi.on("before_agent_start", event => {
      turns++;
      initialUser = event.messageType === "user";
      const external = event.messageType === "custom" && isContextBoundary(event.message);
      const details = external ? event.message.details : undefined;
      const execute = external && !options.workspaceOnly && !(isRecord(details) && details.plan_preflight === true) &&
        (event.message.customType !== "pyromind.external_task" ||
        (isRecord(details) && (executionKinds.has(String(details.kind)) || details.status === "failed")));
      refresh(external ? "notification" : "user", execute ? "execution" : "decision");
    });
    pi.on("message_start", ({ message }) => {
      if (message.role !== "user") return;
      if (!initialUser) refresh("user_update", "decision");
      initialUser = false;
    });
    pi.on("session_compact", () => {
      compacted = true;
      refresh("compaction", view);
    });
    pi.on("tool_result", event => {
      if (!enabled) return;
      if (event.toolName === "inspect_inputs" && !event.isError &&
          isRecord(event.details) && event.details.status === "analyzed") refresh("analysis", "decision");
      else if (decisions.has(event.toolName)) refresh(event.toolName, "decision");
      else if (updates.has(event.toolName)) refresh(event.toolName, view);
    });
    pi.on("context", async (event, ctx) => {
      const started = performance.now();
      const tokens = options.metrics ? projectedUsage(ctx, options.recorder)?.tokens : undefined;
      const pressure = tokens != null && !!options.metrics && tokens >= options.metrics.budget * 0.85;
      const projected = await options.folding?.project(event.messages, pressure);
      const messages = projected?.messages ?? event.messages;
      const version = options.revision();
      const restore = compacted || options.restored();
      const rebuild = options.memory && (restore || (enabled &&
        (turns > 1 || (trigger && trigger !== "user") || version !== undefined)));
      const fetchStart = performance.now();
      const fetched = rebuild && (memory === undefined || revision !== version);
      if (fetched) {
        memory = undefined;
        try {
          const latest = await options.peer.request("project.memory", { view: enabled ? view : "decision" });
          if (typeof latest !== "string") throw new Error("Invalid project memory");
          memory = latest;
          revision = version;
        } catch (error) {
          options.recorder.gap("project_memory_unavailable", error);
        }
      }
      const fetchMs = fetched ? performance.now() - fetchStart : 0;
      if (!incremental || !memory || pressure) projection.reset();
      const input = memory ? projection.apply(messages, memory, view) : messages;
      options.recorder.contextProjection({
        ...options.metrics?.snapshot(tokens),
        projection_ms: performance.now() - started, memory_fetch_ms: fetchMs,
        memory_fetched: fetched, memory_updates: projection.count, projected_memory_chars: projection.chars,
        view: memory ? view : undefined, trigger, memory_chars: memory?.length ?? 0, folding: projected?.stats,
      });
      return { messages: input };
    });
  };
}
