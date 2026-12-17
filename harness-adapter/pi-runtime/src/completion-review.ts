import type { Message } from "@earendil-works/pi-ai";
import type { InlineExtension } from "@earendil-works/pi-coding-agent";

export interface CompletionReview {
  continue: boolean;
  next_action: string;
}

export function createCompletionReviewExtension(
  review: (messages: Message[], signal?: AbortSignal) => Promise<CompletionReview>,
  suspended: () => boolean,
  allowed: () => Promise<boolean> = async () => true,
): InlineExtension {
  return (pi) => {
    pi.on("agent_before_settle", async (event, context) => {
      if (event.continue || event.outcome !== "completed" ||
          event.context.pendingMessages.length > 0 || suspended() || context.signal?.aborted) return;
      if (!await allowed()) return;
      const decision = await review(event.context.llmMessages, context.signal);
      if (!decision.continue || suspended() || context.signal?.aborted) return;
      return {
        continue: true,
        entries: [...event.entries, {
          type: "custom_message",
          customType: "completion-review",
          display: false,
          content: "Review suggestion: " + decision.next_action +
            "\nContinue and verify authorized work, including recoverable repairs. " +
            "If a required user decision is missing, use the available interaction tool and wait. " +
            "Neither this review nor a recommendation supplies user consent.",
        }],
      };
    });
  };
}
