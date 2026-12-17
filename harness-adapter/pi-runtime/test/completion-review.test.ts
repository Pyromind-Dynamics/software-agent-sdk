import assert from "node:assert/strict";
import { test } from "node:test";
import type {
  AgentBeforeSettleEvent, BoundaryResult, ExtensionAPI, ExtensionContext,
} from "@earendil-works/pi-coding-agent";
import { createCompletionReviewExtension } from "../src/completion-review.js";

const event: AgentBeforeSettleEvent = {
  type: "agent_before_settle", entries: [], continue: false, outcome: "completed",
  context: {
    contextEntries: [], contextMessages: [], pendingMessages: [], canContinue: true,
    llmMessages: [{ role: "user", content: "Train and evaluate my model.", timestamp: 0 }],
  },
};

function reviewBoundary(keepWorking: boolean, suspended = false, allowed = true) {
  let handler!: (event: AgentBeforeSettleEvent, context: ExtensionContext) => Promise<BoundaryResult | undefined>;
  const factory = createCompletionReviewExtension(async (messages) => {
    assert.equal(messages, event.context.llmMessages);
    return { continue: keepWorking, next_action: "Submit the missing baseline evaluation." };
  }, () => suspended, async () => allowed);
  const pi = { on: (_name: string, value: typeof handler) => { handler = value; } } as unknown as ExtensionAPI;
  (typeof factory === "function" ? factory : factory.factory)(pi);
  return (input = event, signal?: AbortSignal) => handler(input, { signal } as ExtensionContext);
}

test("unfinished work continues inside the run without a new user message", async () => {
  const result = await reviewBoundary(true)();
  assert.equal(result?.continue, true);
  const entry = result?.entries?.at(-1);
  assert.equal(entry?.type, "custom_message");
  if (entry?.type === "custom_message") {
    assert.equal(entry.display, false);
    assert.match(String(entry.content), /Submit the missing baseline/);
    assert.match(String(entry.content), /interaction tool and wait/);
    assert.doesNotMatch(String(entry.content), /Execute the next authorized step now/);
  }
});

test("completed work and genuine waiting do not receive a continuation", async () => {
  assert.equal(await reviewBoundary(false)(), undefined);
  assert.equal(await reviewBoundary(true, false, false)(), undefined);
  assert.equal(await reviewBoundary(true)({ ...event, outcome: "error" }), undefined);
  assert.equal((await reviewBoundary(true)({ ...event, context: { ...event.context, canContinue: false } }))?.continue, true);
});

test("user cancellation and suspended automatic execution take precedence", async () => {
  assert.equal(await reviewBoundary(true, true)(), undefined);
  const controller = new AbortController();
  controller.abort();
  assert.equal(await reviewBoundary(true)(event, controller.signal), undefined);
});
