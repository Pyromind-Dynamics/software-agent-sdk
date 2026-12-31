import type { AgentMessage } from "@earendil-works/pi-agent-core";
import type { ToolCall } from "@earendil-works/pi-ai";
import { redact } from "./observability/recorder.js";
import { isRecord } from "./protocol.js";
import { redactSignedUrls } from "./subagent-display.js";
import { isContextBoundary } from "./context-system.js";
import { outputAlias, outputPath, ToolSnapshots, type OutputWorkspace } from "./tool-output.js";

const expanded = new Set(["read", "terminal", "sdk_query", "sdk_describe", "inspect_inputs", "grep", "find", "ls"]);
const stageTools = new Set(["terminal", "grep", "find", "ls"]);

function stageResult(message: Extract<AgentMessage, { role: "toolResult" }>) {
  if (!stageTools.has(message.toolName)) return false;
  if (message.toolName !== "terminal") return true;
  const d = message.details;
  return isRecord(d) && d.resultCategory === "success" && d.exitCode === 0 && d.sdk_requested === false;
}

const protectedFields = /\b(?:\w*(?:task|run|attempt|approval|submission|receipt|artifact)_id(?:s)?|out_id|receipt|approval_required|next_action|verified_outputs|error_code|error|traceback|exception|failed|failure|out of memory|permission denied|command exited with code [1-9])\b|任务编号|提交失败|报错|未授权/i;
const rules = /(?:^|\/)(?:SKILL|AGENTS|CLAUDE)\.md$|(?:^|\/)(?:\.agents\/)?skills\//i;
const limit = 300;
const credentials = /(?:api[_-]?key|authorization|cookie|password|secret|(?:access|auth|refresh)[_-]?token|\btoken)(?:\\?["'])?\s*[:=]\s*\S/i;

export type FoldingMode = "off" | "shadow" | "read" | "stage" | "all";

export function foldingSettings(env: NodeJS.ProcessEnv = process.env) {
  const mode = env.PYROMIND_PI_CONTEXT_FOLDING ?? "stage";
  const minChars = Number(env.PYROMIND_PI_CONTEXT_FOLD_MIN_CHARS ?? 8192);
  const keep = Number(env.PYROMIND_PI_CONTEXT_KEEP_ROUNDS ?? 10);
  if ((mode !== "off" && mode !== "shadow" && mode !== "read" && mode !== "stage" && mode !== "all") ||
      !Number.isSafeInteger(keep) || keep < 1 || !Number.isSafeInteger(minChars) || minChars < 0) {
    return { mode: "off" as const, keep: 10, minChars: 0 };
  }
  return { mode: mode as FoldingMode, keep, minChars };
}

export function sensitive(text: string, secrets: string[]) {
  return credentials.test(text) || redactSignedUrls(redact(text, secrets)) !== text;
}

function sourcePath(call: ToolCall) {
  return typeof call.arguments.path === "string" ? call.arguments.path : "";
}

function readKey(call: ToolCall) {
  return JSON.stringify([sourcePath(call), call.arguments.offset ?? 1, call.arguments.limit ?? null]);
}

function protectedResult(message: Extract<AgentMessage, { role: "toolResult" }>, text: string) {
  const details = isRecord(message.details) ? message.details : {};
  return message.isError || details.resultCategory === "failure" || details.error ||
    details.status === "analyzed" || details.active || details.pinned || details.truncation || details.output_truncation ||
    details.fullOutputPath || protectedFields.test(text) || protectedFields.test(JSON.stringify(details)) ||
    /Full output:|Full output unavailable|"(?:error|status|state)"\s*:\s*(?!null\b)|"(?:success|valid)"\s*:\s*false/i.test(text);
}

// One assistant message with calls is one round. Unknown or ambiguous IDs
// cannot be safely aged, including partial pairs at a compaction boundary.
export class ContextFolding {
  private readonly snapshots: ToolSnapshots;
  private readonly folded = new Map<string, string>();
  private readonly retrieved = new Set<string>();

  constructor(
    workspace: OutputWorkspace,
    private readonly secrets: string[],
    private readonly settings = foldingSettings(),
    private readonly aliases?: Map<string, string>,
  ) { this.snapshots = new ToolSnapshots(workspace); }

  async project(history: AgentMessage[], pressure = false) {
    const { mode, keep, minChars } = this.settings;
    const stats = {
      mode, keep, min_chars: minChars, pressure, pending_chars: 0, candidates: 0, folded: 0, saved_chars: 0, shadow_chars: 0,
      stage_folded: 0, unavailable: 0, duplicate_reads: 0, unique_folded: this.folded.size, retrieved: this.retrieved.size,
    };
    if (mode === "off") return { messages: history, stats };
    const calls = new Map<string, { call: ToolCall; round: number; index: number }>();
    const ambiguous = new Set<string>();
    const results = new Set<string>();
    const starts: number[] = [];
    let turn = -1;
    let stageEnd = -1;
    let stageRounds = 0;
    for (const [index, message] of history.entries()) {
      if (isContextBoundary(message)) turn = index;
      if (mode === "stage" && message.role === "custom" && message.customType === "pyromind.external_task") {
        const d = message.details;
        if (isRecord(d) && d.status === "succeeded" && typeof d.task_id === "string" && d.task_id &&
            (d.kind === "project_start" || d.kind === "report_handoff")) {
          stageEnd = index;
          stageRounds = starts.length;
        }
      }
      if (message.role === "toolResult") {
        if (results.has(message.toolCallId)) ambiguous.add(message.toolCallId);
        results.add(message.toolCallId);
        const call = calls.get(message.toolCallId)?.call;
        if (!message.isError && call?.name === "read" && sourcePath(call).startsWith("pi/terminal-output/")) {
          const target = this.aliases?.get(sourcePath(call)) ?? sourcePath(call);
          for (const [id, ref] of this.folded) if (ref === target) this.retrieved.add(id);
        }
      }
      if (message.role !== "assistant") continue;
      const tools = message.content.filter(block => block.type === "toolCall");
      if (!tools.length) continue;
      starts.push(index);
      for (const call of tools) {
        if (calls.has(call.id)) ambiguous.add(call.id);
        calls.set(call.id, { call, round: starts.length, index });
      }
    }
    stats.retrieved = this.retrieved.size;
    // A successful handoff already changes the prompt and tool set. Keep
    // the last two tool batches of the preceding stage until they age out.
    const expired = Math.max(starts.length - keep, stageRounds - 2);
    if (expired <= 0) return { messages: history, stats };
    const cut = starts[expired];
    // Deduplicate only eligible historical reads. Keep active raw results,
    // and never use a path alone as proof that two reads saw the same version.
    const versions = new Map<string, string>();
    const recent = JSON.stringify(history.slice(cut));
    const referenced = (path: string) => recent.includes(JSON.stringify(path)) ||
      (path.length >= 4 && recent.includes(path));
    const messages = history.slice();
    const saved = new Map<string, string>();
    const candidates = [];
    for (let i = 0; i < cut; i++) {
      const message = history[i];
      if (message.role !== "toolResult" || message.content.length !== 1 ||
          message.content[0].type !== "text" || ambiguous.has(message.toolCallId)) continue;
      const binding = calls.get(message.toolCallId);
      if (!binding || binding.index >= i || binding.round > expired ||
          binding.call.name !== message.toolName || !expanded.has(message.toolName) ||
          (mode !== "all" && message.toolName !== "read" &&
            !(i < stageEnd && stageResult(message)))) continue;
      const path = sourcePath(binding.call);
      if (message.toolName === "read" && (!path || path.startsWith("pi/terminal-output/"))) continue;
      const text = message.content[0].text;
      const retained = minChars > 0 && this.folded.has(message.toolCallId) &&
        this.folded.get(message.toolCallId) === outputPath(text);
      if (path && ((!retained && referenced(path)) || (rules.test(path) && i >= turn))) continue;
      if (text.length <= limit || protectedResult(message, text) ||
          sensitive(text, this.secrets)) continue;
      const length = Array.from(text).length;
      if (length <= limit) continue;
      stats.candidates++;
      if (mode === "shadow") {
        stats.shadow_chars += length - limit;
        continue;
      }
      if (!retained) stats.pending_chars += length - limit;
      candidates.push({ i, message, binding, length, text, retained });
    }
    // Only newly eligible content counts toward the batch. Never unfold a
    // verified snapshot merely because the next batch is still too small.
    const flush = pressure || stats.pending_chars >= minChars;
    // Only bypass batching on entry. Older results that become eligible later
    // should not break a stable request prefix for a small saving.
    const enteringStage = stageEnd >= 0 && starts.length === stageRounds;
    for (const { i, message, binding, length, text, retained } of candidates) {
      if (!retained && !flush && !(enteringStage && i < stageEnd)) continue;
      try {
        const ref = saved.get(text) ?? await this.snapshots.save(text);
        saved.set(text, ref);
        const path = this.aliases ? outputAlias(ref, this.aliases) : ref;
        const prefix = "[" + message.toolName + " · " + length + " chars · read tool only, no shell · read " + path + " for snapshot] ";
        const excerpt = Array.from(text.slice(0, limit * 2).replace(/\s+/g, " ")).slice(0, limit - prefix.length - 1).join("");
        const key = message.toolName === "read" ? readKey(binding.call) : undefined;
        const duplicate = key && versions.get(key) === ref;
        if (key) versions.set(key, ref);
        const replacement = duplicate ? prefix + "Same range and content as the earlier read." : prefix + excerpt + "…";
        if (duplicate) stats.duplicate_reads++;
        messages[i] = { ...message, content: [{ type: "text", text: replacement }] };
        this.folded.set(message.toolCallId, ref);
        if (!retained) stats.pending_chars -= length - limit;
        stats.folded++;
        if (i < stageEnd) stats.stage_folded++;
        stats.saved_chars += length - Array.from(replacement).length;
      } catch {
        // A missing or unverifiable snapshot leaves the complete result in place.
        stats.unavailable++;
      }
    }
    stats.unique_folded = this.folded.size;
    return { messages, stats };
  }
}
