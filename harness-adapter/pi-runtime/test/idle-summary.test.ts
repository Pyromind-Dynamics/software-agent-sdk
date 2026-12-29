import assert from "node:assert/strict";
import test from "node:test";
import { createAssistantMessageEventStream, type AssistantMessage } from "@earendil-works/pi-ai";
import {
  DEFAULT_COMPACTION_SETTINGS, estimateTokens, SessionManager, SettingsManager,
  type AgentSession, type ExtensionAPI, type SessionBeforeCompactEvent,
} from "@earendil-works/pi-coding-agent";
import { ContextMetrics } from "../src/context-system.js";
import { IdleSummary } from "../src/idle-summary.js";

// Pi 1.2 exposes the projected cut only inside its SDK. Exercise the actual
// foreground implementation here without importing private APIs in production.
const { prepareCompaction } = await import(new URL("./core/compaction/compaction.js",
  import.meta.resolve("@earendil-works/pi-coding-agent")).href);

function assistant(text: string): AssistantMessage {
  return { role: "assistant", content: [{ type: "text", text }], timestamp: 1, stopReason: "stop",
    api: "openai-completions", provider: "test", model: "fixture",
    usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0,
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } } };
}

function fixture(budget = 100_000, reserveTokens = 100_000, keepRecentTokens = 20_000) {
  const manager = SessionManager.inMemory();
  const settingsManager = SettingsManager.inMemory({ compaction: { enabled: true, reserveTokens, keepRecentTokens } });
  const model = { provider: "test", id: "fixture", contextWindow: budget + reserveTokens, maxTokens: 32_000 };
  const session = { model, sessionManager: manager, settingsManager,
    getContextUsage: () => ({ tokens: 0.84 * budget }) } as AgentSession;
  const metrics = new ContextMetrics(budget);
  const requests: { tokens: number; maxTokens?: number; prompt: string }[] = [];
  const idle = new IdleSummary(budget, "test", metrics, (_model, context, options) => {
    requests.push({ tokens: context.messages.reduce((n, m) => n + estimateTokens(m), 0),
      maxTokens: options?.maxTokens, prompt: JSON.stringify(context.messages) });
    const stream = createAssistantMessageEventStream();
    stream.end(assistant("verified candidate"));
    return stream;
  }, []);
  let beforeCompact: (event: SessionBeforeCompactEvent) => void;
  idle.install({ on(name, callback) {
    if (name === "session_before_compact") beforeCompact = callback as typeof beforeCompact;
  } } as ExtensionAPI);
  const append = (i: number, tokens = 1_000) => manager.appendMessage(i % 2
    ? assistant(("answer-" + i).padEnd(tokens * 4))
    : { role: "user", content: ("prompt-" + i).padEnd(tokens * 4), timestamp: i });
  const compact = () => {
    const branchEntries = manager.getBranch();
    const preparation = prepareCompaction(branchEntries, settingsManager.getCompactionSettings(model));
    const original = structuredClone(preparation);
    beforeCompact({ type: "session_before_compact", reason: "threshold", willRetry: false,
      signal: new AbortController().signal, preparation, branchEntries });
    return { original, preparation };
  };
  return { manager, append, requests, metrics, compact, prepare: () => idle.prepare(session) };
}

for (const edited of [false, true]) {
  test("idle prefix at 84k respects Pi's actual 101k split-turn cut, edited=" + edited, async () => {
    const f = fixture();
    const first = f.append(0);
    for (let i = 1; i < 84; i++) f.append(i);
    await f.prepare();
    await f.prepare();
    assert.equal(f.requests.length, 1);
    assert.match(f.requests[0].prompt, /answer-63/);
    assert.doesNotMatch(f.requests[0].prompt, /prompt-64/);
    assert.equal(f.requests[0].maxTokens, Math.floor(DEFAULT_COMPACTION_SETTINGS.reserveTokens * 0.8));
    if (edited) f.manager.appendContextEdit(first, { content: "changed".padEnd(4_000) });
    for (let i = 84; i < 101; i++) f.append(i);
    const { original, preparation } = f.compact();
    assert.equal(original.messagesToSummarize.length, 80);
    assert.equal(original.turnPrefixMessages.length, 1);
    if (edited) {
      assert.deepEqual(preparation, original);
      assert.equal(f.metrics.summaries.rejected, 1);
    } else {
      assert.deepEqual(preparation, { ...original, previousSummary: "verified candidate",
        messagesToSummarize: original.messagesToSummarize.slice(64) });
      assert.equal(f.metrics.summaries.reused, 1);
    }
  });
}

test("the idle request counts previous summary and Pi template in tokens before any provider call", async () => {
  for (const budget of [6_000, 4_000]) {
    const f = fixture(budget, 2_000, 1_000);
    f.manager.appendCompaction("old summary".padEnd(8_000), null, 10_000);
    for (let i = 0; i < 6; i++) f.append(i, 500);
    await f.prepare();
    if (budget === 6_000) {
      assert.equal(f.requests.length, 1);
      assert.match(f.requests[0].prompt, /old summary/);
      assert(f.requests[0].tokens > 4_000 && f.requests[0].tokens <= budget);
      assert.equal(f.requests[0].maxTokens, 1_600);
    } else {
      assert.equal(f.requests.length, 0);
      assert.equal(f.metrics.summaries.rejected, 1);
      assert.equal(f.metrics.summaries.failed, 0);
    }
  }
});

test("a short trace waits for enough recent tokens and preserves the entire active callback", async () => {
  const f = fixture(10_000, 2_000, 1_500);
  for (let i = 0; i < 4; i++) f.append(i, 500);
  f.manager.appendCustomMessageEntry("pyromind.external_task", "active callback", false);
  await f.prepare();
  assert.equal(f.requests.length, 0);
  f.manager.appendMessage(assistant("active result".padEnd(6_000)));
  await f.prepare();
  assert.equal(f.requests.length, 1);
  assert.match(f.requests[0].prompt, /answer-3/);
  assert.doesNotMatch(f.requests[0].prompt, /active callback|active result/);
});
