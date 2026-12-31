import type { ImageContent, TextContent } from "@earendil-works/pi-ai";
import type { SessionEntry } from "@earendil-works/pi-coding-agent";
import type { CallCorrections } from "./no-progress-guard.js";
import { isRecord } from "./protocol.js";

const METHOD_HINT = "Include top-level training_method alongside entry_task_id and plan for the current Train round.";
const BINDING_HINT = "Bind each Train split to an input resource covering its path or a Dataset output with training_split.";

// Only replay fixed advice for deterministic input failures. Never copy a draft
// token, plan content or an arbitrary tool error into a system prompt.
function planCorrection(blocks: readonly (ImageContent | TextContent)[]): string | undefined {
  const first = blocks[0];
  if (first?.type !== "text") return;
  const text = first.text.replace(/^request_failed: /, "");
  // A second interruption can follow a guard rejection instead of a host call.
  if (text === METHOD_HINT || text === BINDING_HINT || text === METHOD_HINT + " " + BINDING_HINT) return text;
  // Older sessions predate structured field diagnostics.
  if (text === "Select a training method for the plan" || text.startsWith("Set top-level training_method ")) return METHOD_HINT;
  if (/^Training files for .+ must belong to its input resources /.test(text)) return BINDING_HINT;
  const marker = "Correct the plan fields: ";
  const start = text.indexOf(marker);
  if (start < 0 || (start > 0 && !text.startsWith("repair_id="))) return;
  let issues: unknown;
  try {
    issues = JSON.parse(text.slice(start + marker.length));
  } catch {
    return;
  }
  if (!Array.isArray(issues)) return;
  let method = false;
  let binding = false;
  for (const issue of issues) {
    if (!isRecord(issue)) continue;
    if (issue.field === "training_method" && issue.code === "missing") method = true;
    if (issue.code === "training_input_binding") binding = true;
  }
  return [method && METHOD_HINT, binding && BINDING_HINT].filter(Boolean).join(" ") || undefined;
}

function interruptedPlan(branch: SessionEntry[], root: string) {
  let resultId: string | undefined;
  let correction: string | undefined;
  let rejected: { toolName: string; input: unknown } | undefined;
  for (let i = branch.length - 1; i >= 0; i--) {
    const entry = branch[i];
    if (entry.type === "custom" && entry.customType === "pyromind.turn") {
      return isRecord(entry.data) && entry.data.runId === root && correction && rejected
        ? { ...rejected, correction } : undefined;
    }
    if (entry.type !== "message") continue;
    const message = entry.message;
    if (message.role === "user" && !rejected) return;
    if (!resultId && message.role === "toolResult" && message.toolName === "set_preparation_plan") {
      if (!message.isError || (isRecord(message.details) && message.details.retryable === true)) return;
      correction = planCorrection(message.content);
      if (!correction) return;
      resultId = message.toolCallId;
    }
    if (resultId && !rejected && message.role === "assistant") {
      for (const block of message.content) {
        if (block.type === "toolCall" && block.id === resultId && block.name === "set_preparation_plan") {
          rejected = { toolName: block.name, input: block.arguments };
        }
      }
    }
  }
}

export const preparationCorrections: CallCorrections = {
  reason(toolName, content) {
    if (toolName === "set_preparation_plan") return planCorrection(content);
  },
  recover(event, ctx) {
    if (event.messageType !== "custom" || event.message.customType !== "pyromind.recovery") return;
    const details = event.message.details;
    if (!isRecord(details) || typeof details.root_run_id !== "string") return;
    const prior = interruptedPlan(ctx.sessionManager.getBranch(), details.root_run_id);
    if (!prior) return;
    return {
      ...prior,
      systemPrompt: event.systemPrompt + "\nThe last plan was rejected. " + prior.correction +
        " If still authorized, resend the full corrected request without the prior repair_id.",
    };
  },
};
