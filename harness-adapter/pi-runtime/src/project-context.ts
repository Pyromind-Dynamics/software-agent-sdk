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

interface Options {
  memory: boolean;
  workspaceOnly?: boolean;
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
    let view: View = "decision";
    let trigger: string | undefined;
    let memory: string | undefined;
    let revision: number | undefined;
    let compacted = false;
    let turns = 0;
    let initialUser = false;
    const refresh = (reason: string, next: View) => {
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
      const projected = await options.folding?.project(event.messages);
      const messages = projected?.messages ?? event.messages;
      const version = options.revision();
      const restore = compacted || options.restored();
      const rebuild = options.memory && (restore || (enabled &&
        (turns > 1 || (trigger && trigger !== "user") || version !== undefined)));
      if (rebuild && (memory === undefined || revision !== version)) {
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
      const tokens = projectedUsage(ctx, options.recorder)?.tokens;
      options.recorder.contextProjection({
        ...options.metrics?.snapshot(tokens),
        view: memory ? view : undefined, trigger, memory_chars: memory?.length ?? 0, folding: projected?.stats,
      });
      return { messages: memory ? withProjectContext(messages, memory, view) : messages };
    });
  };
}
