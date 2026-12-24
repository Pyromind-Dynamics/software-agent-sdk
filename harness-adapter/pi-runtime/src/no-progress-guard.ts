import type { ObservationRecorder } from "./observability/recorder.js";
import type { ImageContent, TextContent } from "@earendil-works/pi-ai";
import type { InlineExtension } from "@earendil-works/pi-coding-agent";
import { isRecord } from "./protocol.js";

/**
 * Stops tool calls that keep returning the same answer.
 *
 * A repeat only counts when both the arguments and the observation are
 * identical: the same question already produced the same answer, so asking it
 * again cannot add information. Work that changes state between calls (a poll,
 * a re-run after an edit) produces a different observation and is left alone.
 */

/** Appended to the second identical result, before any call is blocked. */
const REPEATED_RESULT_NOTICE =
  "[no new information: this call returned the same result as the identical " +
  "previous call, so repeating it cannot add anything. Change approach and " +
  "continue the remaining authorized work.]";

const REPEATED_RESULT_NOTICE_AT = 2;
const REPEATED_CALL_BLOCK_AT = 3;

// A corrected request may have very different arguments but still fail at the
// same boundary. Coach on the second failure, never reject a changed request.
function recoveryHint(tool: string, operation: unknown): string | undefined {
  switch (tool) {
    case "studio_task_status":
      return "Check the bound ID or wait for the original callback. Do not resubmit.";
    case "eval_inspect":
      return "Copy one Eval attempt_id or run_id from checkpoint_status.";
    case "plan_validate":
    case "set_preparation_plan":
    case "set_iteration_plan":
      return "Two plan calls failed. Reconcile both errors before retrying. Check plan nesting, entry_task_id, stage kinds and the fixed Init binding against the latest context. Reuse current evidence and change only the failing inputs.";
    case "sdk_query":
      if (operation === "get_task" || operation === "inspect_workflow_task")
        return "Two task lookups failed. Reuse the callback or check bound Studio task IDs in context. Do not guess IDs or resubmit.";
      break;
    case "run_checkpoint_eval":
      if (operation === "inspect")
        return "Two inspections failed. Use an existing attempt_id from checkpoint_status. Do not substitute a task ID or training_run.";
  }
  return undefined;
}

/**
 * Polling tools report the same state until an external task moves on, so an
 * unchanged answer is expected rather than a stalled search.
 */
const UNGUARDED_TOOLS = new Set(["df_check_progress"]);

const BLOCK_REASON =
  "Blocked: this exact call already returned the same result " +
  `${REPEATED_CALL_BLOCK_AT} times, so it cannot produce new information. ` +
  "Use the existing result, change approach or repair the inputs, then continue " +
  "the authorized task. Report a blocker only when further progress is unavailable.";

const INVALID_ARGUMENTS_BLOCK_REASON =
  "Blocked: this exact call already failed argument validation. Correct the " +
  "missing or invalid fields before retrying.";

interface CallOutcome {
  digest: string;
  repeats: number;
  failed: boolean;
}

type ObservationBlock = TextContent | ImageContent;

function canonicalize(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(canonicalize);
  if (value === null || typeof value !== "object") return value;
  const entries = Object.entries(value as Record<string, unknown>)
    .sort(([left], [right]) => (left < right ? -1 : left > right ? 1 : 0))
    .map(([key, entry]) => [key, canonicalize(entry)]);
  return Object.fromEntries(entries);
}

function callKey(toolName: string, input: unknown): string {
  return `${toolName}\u0000${JSON.stringify(canonicalize(input))}`;
}

/**
 * FNV-1a over the observation, fed block by block: results can carry megabytes
 * of text or base64 image data, and only the identity of the result matters.
 */
function digestObservation(blocks: readonly ObservationBlock[]): string {
  let hash = 0x811c9dc5;
  let length = 0;
  const feed = (value: string): void => {
    length += value.length;
    for (let index = 0; index < value.length; index += 1) {
      hash ^= value.charCodeAt(index);
      hash = Math.imul(hash, 0x01000193) >>> 0;
    }
  };
  for (const block of blocks) {
    if (block.type === "text") feed(`text:${block.text}`);
    else feed(`image:${block.mimeType}:${block.data}`);
  }
  return `${length}:${hash.toString(16)}`;
}

function isArgumentError(
  isError: boolean,
  blocks: readonly ObservationBlock[],
): boolean {
  if (!isError) return false;
  return blocks.some(
    (block) =>
      block.type === "text" &&
      (block.text.includes("Validation failed for tool") ||
        block.text.includes(" is required for operation=") ||
        block.text.includes(" is only used for operation=")),
  );
}

export function createNoProgressGuardExtension(
  recorder?: ObservationRecorder,
  echomind = false,
): InlineExtension {
  return (pi) => {
    const outcomes = new Map<string, CallOutcome>();
    const blockedCalls = new Set<string>();
    const invalidCalls = new Set<string>();
    let priorFailure: string | undefined;
    if (echomind) pi.on("agent_start", () => {
      // A callback or user request can introduce new receipts even when the
      // tool arguments have not changed since the preceding run.
      outcomes.clear();
      blockedCalls.clear();
      invalidCalls.clear();
      priorFailure = undefined;
    });

    pi.on("tool_call", (event) => {
      const key = callKey(event.toolName, event.input);
      const unguarded = UNGUARDED_TOOLS.has(event.toolName);
      const outcome = outcomes.get(key);
      const plan = event.toolName === "set_preparation_plan" || event.toolName === "set_iteration_plan" || event.toolName === "plan_validate";
      const limit = echomind && plan && outcome?.failed ? 2 : REPEATED_CALL_BLOCK_AT;
      const invoke = () => {
        if (unguarded) return undefined;
        if (invalidCalls.has(key)) {
          blockedCalls.add(event.toolCallId);
          return { block: true, reason: INVALID_ARGUMENTS_BLOCK_REASON };
        }
        if (outcome === undefined || outcome.repeats < limit) {
          return undefined;
        }
        blockedCalls.add(event.toolCallId);
        return { block: true, reason: limit === 2
          ? "This plan already failed twice with the same result. Correct the reported issue or obtain new evidence before resubmitting."
          : BLOCK_REASON };
      };
      return recorder
        ? recorder.hook(
            "no-progress-guard",
            "tool_call",
            {
              tool_name: event.toolName,
              tool_call_id: event.toolCallId,
              unguarded,
              prior_repeats: outcomes.get(key)?.repeats ?? 0,
              block_at: limit,
            },
            event.toolCallId,
            invoke,
          )
        : invoke();
    });

    pi.on("tool_result", (event) => {
      const key = callKey(event.toolName, event.input);
      // Observation time changes on every read. Keep status, evidence, cursors and
      // the artifact text itself in the comparison.
      const snapshot = isRecord(event.details) && typeof event.details.observed_at === "string" &&
        ["studio_task_status", "eval_inspect", "artifact_read", "plan_validate"].includes(event.toolName);
      const digest = digestObservation(snapshot ? event.content.map(block => block.type === "text"
        ? { ...block, text: block.text.replace(/"observed_at":"[^"]+",/, "") } : block) : event.content);
      const unguarded = UNGUARDED_TOOLS.has(event.toolName);
      const details = isRecord(event.details) ? event.details : undefined;
      const failed = event.isError || details?.resultCategory === "failure";
      const prior = outcomes.get(key);
      const priorRepeats = prior?.digest === digest && prior.failed === failed ? prior.repeats : 0;
      const retryable = failed && details?.retryable === true;
      const workspaceChanged = !failed && details?.workspace_changed === true;
      const invalid = details?.invalid_arguments === true || isArgumentError(failed, event.content);
      const addNotice = !blockedCalls.has(event.toolCallId) && !unguarded &&
        !retryable && !workspaceChanged && !invalid && priorRepeats + 1 === REPEATED_RESULT_NOTICE_AT;
      const failure = echomind && failed && !retryable && !blockedCalls.has(event.toolCallId)
        ? recoveryHint(event.toolName, event.input.operation) : undefined;
      const operation = event.toolName + ":" + String(event.input.operation ?? "");
      const hint = failure && priorFailure === operation ? failure : undefined;
      priorFailure = failure ? operation : undefined;
      const notice = hint ?? (addNotice ? REPEATED_RESULT_NOTICE : undefined);
      const invoke = () => {
        const blocked = blockedCalls.delete(event.toolCallId);
        if (retryable) {
          outcomes.delete(key);
          invalidCalls.delete(key);
          return undefined;
        }
        if (blocked) return undefined;
        if (workspaceChanged) {
          outcomes.clear();
          return undefined;
        }
        if (invalid) invalidCalls.add(key);
        else if (!unguarded) outcomes.set(key, { digest, repeats: priorRepeats + 1, failed });
        if (!notice) return undefined;
        return {
          content: [
            ...event.content,
            { type: "text" as const, text: notice },
          ],
        };
      };
      return recorder
        ? recorder.hook(
            "no-progress-guard",
            "tool_result",
            {
              tool_name: event.toolName,
              tool_call_id: event.toolCallId,
              unguarded,
              retryable_failure: retryable,
              workspace_changed: workspaceChanged,
              blocked_before: blockedCalls.has(event.toolCallId),
              prior_repeats: priorRepeats,
              content_digest: digest,
              content_chars: event.content.reduce(
                (total, block) => total + (block.type === "text" ? block.text.length : block.data.length),
                0,
              ),
              ...(notice ? { added_text: notice } : {}),
            },
            event.toolCallId,
            invoke,
          )
        : invoke();
    });
  };
}
