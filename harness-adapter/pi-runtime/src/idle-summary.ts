import { createHash } from "node:crypto";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import {
  DEFAULT_COMPACTION_SETTINGS, generateSummaryWithUsage,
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
  private lastBoundary?: string;
  constructor(private readonly budget: number, private readonly apiKey: string,
    private readonly instructions?: string) {}

  install(pi: ExtensionAPI) {
    pi.on("session_before_compact", (event) => {
      this.cancel();
      if (this.candidate) useSummary(event, this.candidate);
    });
    pi.on("session_compact", () => { this.candidate = undefined; });
    pi.on("session_shutdown", () => this.cancel());
  }

  cancel() { this.active?.abort(); }

  async prepare(session: AgentSession) {
    const model = session.model;
    if (this.active || this.candidate || !model ||
        (session.getContextUsage()?.tokens ?? 0) < this.budget * 0.7) return;
    const entries = session.sessionManager.buildSessionProjection().entries;
    // Keep the newest user turn and all its tool responses in the foreground.
    const cut = entries.findLastIndex(e => e.messages.some(m => m.role === "user"));
    if (cut < 1) return;
    const boundary = entries[cut].sourceEntry.id;
    if (boundary === this.lastBoundary) return;
    const previous = entries.find(e => e.sourceEntry.type === "compaction" && e.messages.length)?.sourceEntry;
    const history = previous?.type === "compaction" ? previous.summary : undefined;
    const messages: Preparation["messagesToSummarize"] = entries.slice(0, cut)
      .filter(e => e.sourceEntry.type !== "compaction").flatMap(e => e.messages);
    if (messages.length < 4) return;
    const digest = prefixDigest(messages, history);
    const controller = new AbortController();
    this.active = controller;
    this.lastBoundary = boundary;
    try {
      const result = await generateSummaryWithUsage(messages, model, DEFAULT_COMPACTION_SETTINGS.reserveTokens,
        this.apiKey, undefined, AbortSignal.any([controller.signal, AbortSignal.timeout(120000)]),
        this.instructions, history, undefined, session.agent.streamFunction);
      if (!controller.signal.aborted && result.text.trim()) {
        this.candidate = { count: messages.length, digest, boundary, summary: result.text };
      }
    } finally {
      this.active = undefined;
    }
  }
}
