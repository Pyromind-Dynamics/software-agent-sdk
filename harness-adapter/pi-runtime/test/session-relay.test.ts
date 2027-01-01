import assert from "node:assert/strict";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { SessionManager, type AgentSession } from "@earendil-works/pi-coding-agent";
import type { AssistantMessage, ImageContent, TextContent } from "@earendil-works/pi-ai";
import { SessionRelay } from "../src/session-relay.js";

function pair(directory?: string, suspended?: () => boolean) {
  function session(file: string) {
    const manager = directory ? SessionManager.open(join(directory, file)) : SessionManager.inMemory();
    const messages: { content: string; triggered: boolean }[] = [];
    const recipient = {
      manager,
      messages,
      onTurn: async () => {},
      session: {
        agent: {},
        sessionManager: manager,
        sendCustomMessage: async (msg: Parameters<AgentSession["sendCustomMessage"]>[0], options: {triggerTurn: boolean}) => {
          manager.appendCustomMessageEntry(msg.customType, msg.content, false, msg.details);
          const content = typeof msg.content === "string" ? msg.content :
            msg.content.filter(block => block.type === "text").map(block => block.text).join("");
          messages.push({ content, triggered: options.triggerTurn });
          if (options.triggerTurn) await recipient.onTurn();
        },
      } as unknown as AgentSession,
    };
    return recipient;
  }
  const main = session("main.jsonl");
  const platform = session("session.jsonl");
  const relay = new SessionRelay(() => "run", suspended);
  relay.attach(main.session, platform.session);
  return { main, platform, relay };
}

test("the active branch includes questions, distinct answers and redacted tool results once across compaction", async () => {
  const { main, platform, relay } = pair();
  const input = main.manager;
  const start = input.appendMessage({ role: "user", content: "evaluate", timestamp: 0 });
  input.appendMessage({ role: "user", content: "discarded sibling", timestamp: 1 });
  input.branch(start);
  const omitted = input.appendMessage({ role: "user", content: "omitted", timestamp: 2 });
  input.appendContextEdit(omitted, null);
  input.appendCustomMessageEntry("pyromind.external_task", "limit cost\nreview reminder", false,
    { origin: "user", visible_text: "limit cost" });
  input.appendCustomMessageEntry("pyromind.external_task", "private receipt", false, { origin: "scheduler" });
  input.appendMessage({
    role: "assistant", content: [
      { type: "thinking", thinking: "internal" },
      { type: "text", text: "Check recall <think>hidden</think>" },
      { type: "toolCall", name: "ask_user", id: "ask", arguments: { questions: [
        { id: "size", prompt: "How many?", options: [{ id: "small", label: "one" }, { id: "large", label: "all available" }] },
      ] } },
    ], stopReason: "toolUse", timestamp: 3,
  } as AssistantMessage);
  const answer = input.appendMessage({
    role: "toolResult", toolName: "ask_user", toolCallId: "ask", timestamp: 4, isError: false,
    content: [], details: { user_input: { status: "answered", answers: [
      { question_id: "size", option_id: "small", text: "for now" },
    ] } },
  });
  input.appendCompaction("untrusted summary", answer, 15000);
  input.appendMessage({ role: "toolResult", toolName: "terminal", toolCallId: "logs", timestamp: 5,
    content: [{type: "text", text: "Cookie: secret logs\n42 records [Full output: pi/terminal-output/pi-bash-dead.log]"}], isError: false });
  await relay.sync();
  const [update] = platform.messages;
  assert.equal(update.triggered, false);
  for (const expected of ["evaluate", "limit cost", "Check recall", "How many?", "one", "for now", "pi-bash-dead.log"]) {
    assert.ok(update.content.includes(expected), expected);
  }
  const changes = JSON.parse(update.content.split("\n")[1]);
  const question = changes.find(item => item.type === "toolCall" && item.id === "ask");
  const answerResult = changes.find(item => item.toolCallId === "ask");
  assert.equal(question.arguments.questions[0].options[1].label, "all available");
  assert.deepEqual(answerResult.content[0].userAnswer.answers, [{ question_id: "size", option_id: "small", text: "for now" }]);
  assert.match(update.content, /42 records/);
  assert.doesNotMatch(update.content, /sibling|omitted|internal|hidden|summary|secret logs|private receipt|review reminder/);
  platform.manager.appendCompaction("compressed", platform.manager.getLeafId()!, 18000);
  await relay.sync();
  assert.equal(platform.messages.length, 1);
  input.appendMessage({ role: "user", content: "new requirement", timestamp: 6 });
  await relay.sync();
  assert.match(platform.messages[1].content, /new requirement/);
  assert.doesNotMatch(platform.messages[1].content, /limit cost/);
  input.branch(start);
  input.appendMessage({ role: "user", content: "changed", timestamp: 7 });
  await relay.sync();
  assert.match(platform.messages[2].content, /supersedes.*\n.*\n.*evaluate.*changed/);
  assert.doesNotMatch(platform.messages[2].content, /limit cost|new requirement/);
});

test("forward history backfills a legacy cursor and keeps native images, edits, failed calls and result IDs", async () => {
  const { main, platform, relay } = pair();
  const input = main.manager;
  const image: ImageContent = { type: "image", mimeType: "image/png", data: "aW1hZ2U=" };
  input.appendMessage({ role: "user", content: [{ type: "text", text: "already sent" }, image], timestamp: 0 });
  input.appendMessage({ role: "assistant", stopReason: "toolUse", timestamp: 1, content: [
    { type: "toolCall", name: "read", id: "a", arguments: { path: "input.png" }, thoughtSignature: "private-signature" },
    { type: "toolCall", name: "terminal", id: "b", arguments: {
      command: "inspect", nested: { api_key: "private-key", url: "https://example.com/file?signature=private-url" },
    } },
  ] } as AssistantMessage);
  const through = input.appendMessage({ role: "toolResult", toolName: "read", toolCallId: "a", timestamp: 2,
    content: [image], isError: false });
  platform.manager.appendCustomMessageEntry("pyromind.context_delta", "old transcript", false,
    { sourceId: input.getSessionId(), through });
  const failed = input.appendMessage({ role: "toolResult", toolName: "terminal", toolCallId: "b", timestamp: 3,
    content: [{ type: "text", text: "superseded" }], isError: true, details: { privateData: "private-debug" } });
  input.appendContextEdit(failed, { content: [{ type: "text", text: "missing input" }] });
  await relay.tool("main").execute("out", { objective: "Check data" });
  await relay.deliver();
  const forward = platform.manager.getBranch().findLast(entry => entry.type === "custom_message")!;
  assert.ok(forward.type === "custom_message" && Array.isArray(forward.content));
  const [header, ...attachments] = forward.content as [TextContent, ...ImageContent[]];
  assert.deepEqual(attachments, [image, image]);
  assert.doesNotMatch(header.text, /private-|superseded|already sent|aW1hZ2U=/);
  const [user, read, terminal, picture, error] = JSON.parse(header.text.split("\n")[1]);
  assert.equal(user.user.attachment, 1);
  assert.equal(read.arguments.path, "input.png");
  assert.equal(terminal.arguments.command, "inspect");
  assert.equal(picture.toolCallId, read.id);
  assert.equal(picture.content[0].attachment, 2);
  assert.equal(error.toolCallId, terminal.id);
  assert.equal(error.isError, true);
  assert.equal(error.content[0].text, "missing input");
  await relay.sync();
  assert.equal(platform.messages.length, 1);
});

test("a concurrent user turn can consume findings without waking Main twice", async () => {
  const { main, relay } = pair();
  let requests = 0;
  main.onTurn = async () => { requests++; };
  await relay.tool("platform").execute("result", { summary: "verified", artifacts: ["result.json"] });
  await relay.deliver({ triggerTurn: false });
  assert.equal(requests, 0);
  assert.match(main.messages[0].content, /verified.*result.json/);
  assert.equal(relay.pending, undefined);
});

test("a plan preview follows the user's request, not the delegation text or a stale turn", async () => {
  const { main, platform, relay } = pair();
  main.manager.appendMessage({ role: "user", content: "只预检计划", timestamp: 0 });
  await relay.tool("main").execute("preview", {});
  await relay.deliver();
  const last = () => platform.manager.getBranch().findLast(e => e.type === "custom_message")!;
  assert.equal(last().details?.plan_preflight, true);
  main.manager.appendMessage({ role: "user", content: "把计划保存为草稿", timestamp: 1 });
  await relay.tool("main").execute("draft", { objective: "只预检计划" });
  await relay.deliver();
  assert.equal(last().details?.plan_preflight, undefined);
  assert.equal(last().details?.iteration_plan, undefined);
  await relay.tool("main").execute("save", { objective: "具体步骤：保存 GRPO 计划一次" });
  await relay.deliver();
  assert.equal(last().details?.iteration_plan, true);
  await relay.tool("main").execute("read", { objective: "查看报告" });
  await relay.deliver();
  assert.equal(last().details?.iteration_plan, undefined);
});

test("handoff ends a mixed batch, returns evidence without echoing platform history and supports cancellation", async () => {
  const { main, platform, relay } = pair();
  const forward = relay.tool("main");
  assert.equal(forward.executionMode, "sequential");
  main.manager.appendMessage({ role: "user", content: "Check analysis.csv", timestamp: 0 });
  await forward.execute("fwd", {});
  assert.equal((await main.session.agent.beforeToolCall!({} as never))?.block, true);
  assert.deepEqual(await main.session.agent.finishTurn!({} as never), { action: "end" });
  platform.onTurn = async () => {
    assert.equal(relay.pending, undefined);
    platform.manager.appendMessage({ role: "user", content: "private workflow", timestamp: 0 });
    await relay.tool("platform").execute("back", { summary: "ready", artifacts: ["report.json"], question: "continue?" });
  };
  await relay.deliver();
  assert.match(platform.messages[0].content, /Check analysis\.csv/);
  assert.doesNotMatch(platform.messages[0].content, /"references"|"objective"/);
  assert.equal(relay.pending?.to, "main");
  await relay.deliver();
  assert.match(main.messages[0].content, /ready.*report.json.*continue/);
  assert.doesNotMatch(main.messages[0].content, /private workflow/);
  await forward.execute("next", { objective: "follow up" });
  await relay.deliver();
  assert.match(platform.messages[1].content, /"objective":"follow up"/);
  assert.doesNotMatch(platform.messages[1].content, /analysis\.csv|ready|report.json|continue/);
  relay.cancel();
  assert.equal(relay.pending, undefined);
});

test("a blank objective can transfer control but a return needs a summary", async () => {
  const { main, platform, relay } = pair();
  main.manager.appendMessage({ role: "user", content: "Check the split", timestamp: 0 });
  await relay.tool("main").execute("out", { objective: "  " });
  await relay.deliver();
  assert.equal(platform.messages[0].triggered, true);
  assert.match(platform.messages[0].content, /Check the split/);
  assert.doesNotMatch(platform.messages[0].content, /"objective"/);
  await assert.rejects(relay.tool("platform").execute("back", {}), /Missing summary/);
  assert.equal(relay.pending, undefined);
});

test("both directions survive restart and reconcile delivered but interrupted turns without repeating the payload", async t => {
  const dir = await mkdtemp(join(tmpdir(), "relay-"));
  t.after(() => rm(dir, { recursive: true, force: true }));
  for (const file of ["session.jsonl", "main.jsonl"]) await writeFile(join(dir, file), "");
  const first = pair(dir);
  first.main.manager.appendMessage({ role: "user", content: "input", timestamp: 0 });
  await first.relay.tool("main").execute("a", { objective: "launch once" });
  const second = pair(dir);
  assert.equal(second.relay.pending?.id, first.relay.pending?.id);
  second.platform.onTurn = async () => { throw new Error("disconnected"); };
  await assert.rejects(second.relay.deliver(), /disconnected/);
  assert.match(second.platform.messages[0].content, /launch once/);
  const third = pair(dir);
  third.platform.onTurn = async () => {
    await third.relay.tool("platform").execute("b", { summary: "verified" });
  };
  await third.relay.deliver();
  assert.match(third.platform.messages[0].content, /Reconcile/);
  assert.doesNotMatch(third.platform.messages[0].content, /launch once/);
  const fourth = pair(dir);
  assert.equal(fourth.relay.pending?.to, "main");
  await fourth.relay.deliver();
  assert.match(fourth.main.messages[0].content, /verified/);
  assert.equal(pair(dir).relay.pending, undefined);
  await fourth.relay.tool("main").execute("cancelled", { objective: "obsolete" });
  fourth.relay.cancel();
  assert.equal(pair(dir).relay.pending, undefined);

  let closing = false;
  const interrupted = pair(dir, () => closing);
  interrupted.main.onTurn = async () => { closing = true; };
  await interrupted.relay.tool("platform").execute("return", {summary: "returned before shutdown"});
  await interrupted.relay.deliver();
  const resumed = pair(dir);
  assert.equal(resumed.relay.pending?.to, "main");
  await resumed.relay.deliver({ triggerTurn: false });
  assert.equal(resumed.main.messages.length, 0);
  assert.equal(pair(dir).relay.pending, undefined);
});

test("return transfer binds plan status to the latest scoped receipt, never to prose", async () => {
  const { main, platform, relay } = pair();
  const add = (toolName: string, revision: number, isError = false, approval = true) =>
    platform.manager.appendMessage({ role: "toolResult", toolName, toolCallId: String(revision), timestamp: revision,
      isError, content: [], details: { phase: "ready", revision, approval_required: approval, plan: "private workflow" } });
  const transfer = async (act: () => void) => {
    await relay.tool("main").execute("delegate", {});
    await relay.deliver();
    act();
    await relay.tool("platform").execute("back", { summary: "ready" });
    await relay.deliver();
    const text = main.messages.at(-1)!.content;
    assert.doesNotMatch(text, /private workflow/);
    return text;
  };
  for (const name of ["set_preparation_plan", "set_iteration_plan"]) {
    assert.match(await transfer(() => add(name, 6)), /"revision":6,"approval_required":true/);
    assert.match(await transfer(() => add("read", 7)), /No new save receipt/);
    assert.match(await transfer(() => { add(name, 8); add(name, 9, true); }), /Unconfirmed/);
    assert.match(await transfer(() => add(name, 10, false, false)), /Unconfirmed/);
    assert.match(await transfer(() => { add(name, 11); platform.manager.appendCustomMessageEntry(
      "pyromind.external_task", "callback", false, {}); }), /No new save receipt/);
  }
});
