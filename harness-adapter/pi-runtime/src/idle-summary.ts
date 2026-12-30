import { createHash } from "node:crypto";
import { sensitive } from "./context-folding.js";
import type { ContextMetrics } from "./context-system.js";
import type { AgentMessage, StreamFn } from "@earendil-works/pi-agent-core";
import {
  DEFAULT_COMPACTION_SETTINGS, estimateTokens, generateSummaryWithUsage,
  type AgentSession, type ExtensionAPI, type SessionBeforeCompactEvent,
} from "@earendil-works/pi-coding-agent";

type Preparation = SessionBeforeCompactEvent["preparation"];

export function prefixDigest(messages: AgentMessage[], previous?: string): string {
  return createHash("sha256").update(JSON.stringify([previous, messages])).digest("hex");
}

export interface SummaryCandidate {
  count: number;
  digest: string;
  summary: string;
  boundary: string;
}

// Leave the SDK's cut, file accounting and turn split intact. Only the closed
// history before that cut can be replaced with a verified incremental summary.
export function useSummary(event: SessionBeforeCompactEvent, candidate: SummaryCandidate): boolean {
  const p = event.preparation;
  if (event.reason !== "threshold" || event.customInstructions || event.signal.aborted ||
      !event.branchEntries.some(e => e.id === candidate.boundary) ||
      p.messagesToSummarize.length < candidate.count ||
      (p.messagesToSummarize.length === candidate.count && !p.turnPrefixMessages.length) ||
      prefixDigest(p.messagesToSummarize.slice(0, candidate.count), p.previousSummary) !== candidate.digest) {
    return false;
  }
  p.previousSummary = candidate.summary;
  p.messagesToSummarize = p.messagesToSummarize.slice(candidate.count);
  return true;
}

export class IdleSummary {
  private candidate?: SummaryCandidate;
  private active?: AbortController;
  constructor(
    private readonly budget: number,
    private readonly apiKey: string,
    private readonly metrics: ContextMetrics,
    private readonly stream: StreamFn,
    private readonly secrets: string[],
  ) {}

  install(pi: ExtensionAPI) {
    pi.on("before_agent_start", () => this.cancel());
    pi.on("session_before_compact", (event) => {
      this.cancel();
      const pending = this.candidate;
      if (!pending) return;
      this.candidate = undefined;
      if (useSummary(event, pending)) this.metrics.summaries.reused++;
      else this.metrics.summaries.rejected++;
    });
    pi.on("session_compact", () => { this.candidate = undefined; });
    pi.on("session_shutdown", () => this.cancel());
  }

  cancel() { this.active?.abort(); }

  async prepare(session: AgentSession) {
    const model = session.model;
    if (this.active || !model) return;
    const settings = session.settingsManager.getCompactionSettings(model);
    const inputLimit = Math.min(this.budget, model.contextWindow - settings.reserveTokens);
    if (!settings.enabled || inputLimit <= 0 || (session.getContextUsage()?.tokens ?? 0) < inputLimit * 0.8) return;
    const entries = session.sessionManager.buildSessionProjection().entries;
    const previous = entries.find(e => e.sourceEntry.type === "compaction" && e.messages.length)?.sourceEntry;
    const history = previous?.type === "compaction" ? previous.summary : undefined;
    // Pi keeps a token-sized tail and can split its first turn. Leave that
    // entire turn for Pi, including turns started by scheduler callbacks.
    let tailTokens = 0;
    const cut = entries.findLastIndex(({ messages }) => {
      tailTokens += messages.reduce((n, m) => n + estimateTokens(m), 0);
      return tailTokens >= settings.keepRecentTokens && messages.some(m => m.role === "user" ||
        (m.role === "custom" && (m.customType === "pyromind.external_task" || m.customType === "pyromind.recovery")));
    });
    if (cut < 1) return;
    const boundary = entries[cut].sourceEntry.id;
    const messages: Preparation["messagesToSummarize"] = entries.slice(0, cut)
      .filter(e => e.sourceEntry.type !== "compaction").flatMap(e => e.messages.filter(m => m.role !== "system"));
    if (messages.length < 4) return;
    const digest = prefixDigest(messages, history);
    const pending = this.candidate;
    if (pending && entries.some(e => e.sourceEntry.id === pending.boundary) &&
        pending.count <= messages.length && prefixDigest(messages.slice(0, pending.count), history) === pending.digest) return;
    if (pending) this.metrics.summaries.rejected++;
    this.candidate = undefined;
    const controller = new AbortController();
    this.active = controller;
    const signal = AbortSignal.any([controller.signal, AbortSignal.timeout(120000)]);
    const stats = this.metrics.summaries;
    const overBudget = new Error("Idle summary exceeds the input budget");
    // Measure Pi's actual request before sending it. This includes the previous
    // summary, serialized messages, system prompt and the chosen summary template.
    const boundedStream: StreamFn = (requestModel, context, options) => {
      const tokens = context.messages.reduce((n, m) => n + estimateTokens(m), 0);
      if (tokens > inputLimit) throw overBudget;
      return this.stream(requestModel, context, options);
    };
    try {
      // Match foreground compaction. A large threshold reserve is not an output allowance.
      const outputReserve = Math.min(settings.reserveTokens, DEFAULT_COMPACTION_SETTINGS.reserveTokens);
      const result = await generateSummaryWithUsage(messages, model, outputReserve,
        this.apiKey, undefined, signal,
        "EchoMind handoff. Preserve goals, constraints, approvals, hypothesis status, exact task and attempt IDs, " +
        "metrics, evidence references including snapshot paths, blockers and open questions. " +
        "Never infer permission or failure of a research hypothesis from platform behavior. Omit secrets and raw logs.",
        history, undefined, boundedStream);
      this.metrics.count("idle", result.usage);
      signal.throwIfAborted();
      if (!result.text.trim() || sensitive(result.text, this.secrets)) {
        stats.rejected++;
        return;
      }
      this.candidate = { count: messages.length, digest, boundary, summary: result.text };
      stats.prepared++;
    } catch (error) {
      if (controller.signal.aborted) stats.cancelled++;
      else if (error === overBudget) stats.rejected++;
      else { stats.failed++; throw error; }
    } finally {
      this.active = undefined;
    }
  }
}
