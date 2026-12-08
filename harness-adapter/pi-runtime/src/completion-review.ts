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
          content: "The user's task still has executable work. " + decision.next_action +
            " Execute the next authorized step now and verify its result. " +
            "Carry recoverable failures through repair and retry. " +
            "Use the existing user authorization and stay within its scope and resources.",
        }],
      };
    });
  };
}
