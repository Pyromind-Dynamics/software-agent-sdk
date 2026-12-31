import type { ObservationRecorder } from "./observability/recorder.js";
import type { ImageContent, TextContent } from "@earendil-works/pi-ai";
import type { BeforeAgentStartEvent, ExtensionContext, InlineExtension } from "@earendil-works/pi-coding-agent";
import { isRecord } from "./protocol.js";

const REPEATED_RESULT_NOTICE = "[no new information: identical call and result]";
const REPEATED_RESULT_NOTICE_AT = 2;
const REPEATED_CALL_BLOCK_AT = 3;
const BLOCK_REASON =
  `Blocked: this exact call already returned the same result ${REPEATED_CALL_BLOCK_AT} times.`;
const INVALID_ARGUMENTS_BLOCK_REASON =
  "Blocked: this exact call already failed argument validation. Correct the missing or invalid fields.";

const STATUS_READS = new Set([
  "get_task", "inspect_workflow_task", "checkpoint_status", "list_tasks_by_out_id", "list_jobs",
]);

function isPolling(tool: string, { operation }: Record<string, unknown>): boolean {
  return tool === "df_check_progress" || tool === "studio_task_status" || tool === "eval_inspect" ||
    (tool === "run_checkpoint_eval" && operation === "inspect") ||
    (tool === "sdk_query" && typeof operation === "string" && STATUS_READS.has(operation));
}

function snapshotRead(name: string, input: Record<string, unknown>) {
  return name === "read" && typeof input.path === "string" &&
    /^pi\/terminal-output\/(?:result-[a-f0-9]{16}|business-tool-[a-f0-9]{64})\.txt$/.test(input.path);
}

const READ_HINT = " This is a fixed snapshot. Do not repeat this page. Use the earlier result and " +
  "only follow the indicated next offset for missing data. If still blocked, return the precise gap to the caller.";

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

export interface CallCorrections {
  reason(toolName: string, content: readonly ObservationBlock[]): string | undefined;
  recover(event: BeforeAgentStartEvent, ctx: ExtensionContext): {
    toolName: string; input: unknown; correction: string; systemPrompt: string;
  } | undefined;
}

export function createNoProgressGuardExtension(
  recorder?: ObservationRecorder,
  corrections?: CallCorrections,
): InlineExtension {
  return (pi) => {
    const outcomes = new Map<string, CallOutcome>();
    const blockedCalls = new Set<string>();
    const invalidCalls = new Map<string, string>();
    let recovered: ReturnType<CallCorrections["recover"]>;
    if (corrections) pi.on("before_agent_start", (event, ctx) => {
      recovered = corrections.recover(event, ctx);
      if (recovered) return { systemPrompt: recovered.systemPrompt };
    });
    pi.on("agent_start", () => {
      // A callback or user request can introduce new receipts even when the
      // tool arguments have not changed since the preceding run.
      outcomes.clear();
      blockedCalls.clear();
      invalidCalls.clear();
      if (recovered) invalidCalls.set(callKey(recovered.toolName, recovered.input), recovered.correction);
      recovered = undefined;
    });

    pi.on("tool_call", (event) => {
      const key = callKey(event.toolName, event.input);
      const polling = isPolling(event.toolName, event.input);
      const outcome = outcomes.get(key);
      const invoke = () => {
        const reason = invalidCalls.get(key);
        if (reason) {
          blockedCalls.add(event.toolCallId);
          return { block: true, reason };
        }
        if (outcome === undefined || outcome.repeats < REPEATED_CALL_BLOCK_AT) {
          return undefined;
        }
        blockedCalls.add(event.toolCallId);
        return { block: true, reason: snapshotRead(event.toolName, event.input)
          ? BLOCK_REASON + READ_HINT : BLOCK_REASON };
      };
      return recorder
        ? recorder.hook(
            "no-progress-guard",
            "tool_call",
            {
              tool_name: event.toolName,
              tool_call_id: event.toolCallId,
              polling,
              prior_repeats: outcomes.get(key)?.repeats ?? 0,
              block_at: REPEATED_CALL_BLOCK_AT,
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
      const polling = isPolling(event.toolName, event.input);
      const details = isRecord(event.details) ? event.details : undefined;
      const failed = event.isError || details?.resultCategory === "failure";
      const prior = outcomes.get(key);
      const priorRepeats = prior?.digest === digest && prior.failed === failed ? prior.repeats : 0;
      const retryable = failed && details?.retryable === true;
      const workspaceChanged = !failed && details?.workspace_changed === true;
      const correction = failed && !retryable ? corrections?.reason(event.toolName, event.content) : undefined;
      const invalid = !!correction || details?.invalid_arguments === true || isArgumentError(failed, event.content);
      // Identical successful status reads are normal while the platform is busy.
      const skip = retryable || (polling && !failed && !invalid);
      const warn = !blockedCalls.has(event.toolCallId) && !skip && !workspaceChanged && !invalid &&
        priorRepeats + 1 === REPEATED_RESULT_NOTICE_AT;
      const notice = warn ? REPEATED_RESULT_NOTICE + (snapshotRead(event.toolName, event.input) ? READ_HINT : "") : undefined;
      const invoke = () => {
        const blocked = blockedCalls.delete(event.toolCallId);
        if (skip) {
          outcomes.delete(key);
          invalidCalls.delete(key);
          return undefined;
        }
        if (blocked) return undefined;
        if (workspaceChanged) {
          outcomes.clear();
          return undefined;
        }
        if (invalid) invalidCalls.set(key, correction ?? INVALID_ARGUMENTS_BLOCK_REASON);
        else outcomes.set(key, { digest, repeats: priorRepeats + 1, failed });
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
              polling,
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
