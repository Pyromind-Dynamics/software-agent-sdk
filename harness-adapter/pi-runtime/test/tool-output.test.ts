import assert from "node:assert/strict";
import { mkdir, mkdtemp, readFile, realpath, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test, { type TestContext } from "node:test";
import { outputPreview, withOutputReads } from "../src/tool-output.js";
import { createTerminalTool } from "../src/terminal-tool.js";

async function setup(t: TestContext) {
  const workspace = await realpath(await mkdtemp(join(tmpdir(), "pi-preview-")));
  t.after(() => rm(workspace, { recursive: true, force: true }));
  const hooks: Record<string, any> = {};
  const aliases = new Map<string, string>();
  outputPreview(workspace, ["sensitive-value"], ["custom", "get_storage_url", "set_iteration_plan"], aliases)({
    on(name: string, handler: unknown) { hooks[name] = handler; },
  } as any);
  const preview = (text: string, toolName = "custom", details = {}) =>
    hooks.tool_result({ toolName, details, content: [{ type: "text", text }] });
  const lookup = async (name: string, path: string, options = {}) => {
    const tool = withOutputReads({ name, execute() { throw new Error("regular tool"); } } as any, workspace, {} as any, aliases);
    const result = await tool.execute("lookup", { path, ...options });
    return result.content.map(block => block.type === "text" ? block.text : "").join("");
  };
  return { workspace, preview, lookup, hooks };
}

const reference = (text: string) => {
  const match = /Full output: (\S+) /.exec(text);
  assert.ok(match, text.slice(0, 80));
  return match[1];
};

test("repetitive output is bounded, readable by range and searchable without an execution endpoint", async t => {
  const { workspace, preview, lookup } = await setup(t);
  const text = Array.from({ length: 334 }, (_, n) => "图片目录/" + n + "-" + "a".repeat(115)).join("\n");
  const result = await preview(text, "terminal");
  const visible = result.content[0].text;
  assert.ok(Buffer.byteLength(visible) < 6500);
  assert.match(visible, /^图片目录\/0-/);
  assert.match(visible, /334 lines/);
  assert.match(visible, /图片目录\/333-/);
  assert.doesNotMatch(visible, /图片目录\/171-/);
  const path = reference(visible);
  assert.equal(await readFile(join(workspace, path), "utf8"), text);
  assert.match(await lookup("read", path, { offset: 172, limit: 1 }), /^图片目录\/171-/);
  assert.match(await lookup("grep", path, { pattern: "171-" }), /:172:图片目录\/171-/);
  const other = await setup(t);
  await assert.rejects(other.lookup("read", path), /Cannot read/);
  await assert.rejects(lookup("read", "pi/session.jsonl"), /regular tool/);
  await assert.rejects(lookup("grep", path + "/../session.jsonl"), /regular tool/);
  const link = "pi/terminal-output/pi-bash-0000000000000000.log";
  await symlink(join(workspace, path), join(workspace, link));
  await assert.rejects(lookup("read", link), /Cannot read/);
  await assert.rejects(lookup("grep", link), /Cannot read/);
});

test("short model references retain canonical receipts and exact session boundaries", async t => {
  const { preview, lookup, hooks } = await setup(t);
  const receipt = await preview("anchor\n" + "body\n".repeat(120));
  const message = { role: "toolResult", isError: false, content: receipt.content };
  const original = reference(message.content[0].text);
  const projected = (msg = message) => hooks.context({ messages: [msg] }).messages[0].content[0].text;
  const alias = reference(projected());
  assert.match(projected(), /Use the read tool with path/);
  assert.match(projected(), /unavailable in terminal or Python/);
  assert.doesNotMatch(message.content[0].text, /unavailable in terminal or Python/);
  assert.match(alias, /^pi\/terminal-output\/result-[a-f0-9]{16}\.txt$/);
  assert.equal(reference(projected()), alias);
  assert.equal(reference(message.content[0].text), original);
  assert.match(original, /business-tool-[a-f0-9]{64}\.txt$/);
  assert.match(await lookup("read", alias), /^anchor/);
  assert.match(await lookup("grep", alias, { pattern: "anchor" }), /:1:anchor/);
  assert.match(await lookup("read", original), /^anchor/);
  await assert.rejects(lookup("read", alias.slice(0, -6) + ".txt"), /regular tool/);
  await assert.rejects(lookup("read", alias + "/../session.jsonl"), /regular tool/);
  const other = await setup(t);
  await assert.rejects(other.lookup("read", alias), /regular tool/);
  const collision = original.slice(0, -52) + "f".repeat(48) + ".txt";
  const block = { ...message.content[0], text: message.content[0].text.replace(original, collision) };
  assert.equal(reference(projected({ ...message, content: [block] })), collision);
  assert.match(await lookup("read", alias), /^anchor/);
});

test("native terminal spill retains the beginning, the failure and the actual complete log", async t => {
  const { workspace, hooks } = await setup(t);
  const text = "Start\n" + "日志行\n".repeat(12000) + "failed at step 3\n";
  const terminal = createTerminalTool(".", { operations: {
    async exec(_cmd, _cwd, options) {
      options.onData(Buffer.from(text));
      return { exitCode: 7 };
    },
  } });
  const raw = await terminal.execute("cmd", { command: "example" });
  const source = raw.details.fullOutputPath!;
  t.after(() => rm(source, { force: true }));
  const result = await hooks.tool_result({ toolName: "terminal", ...raw });
  const visible = result.content[0].text;
  assert.match(visible, /^Start\n/);
  assert.ok(!visible.includes(source));
  assert.match(visible, /failed at step 3/);
  assert.match(visible, /Command exited with code 7/);
  assert.equal(await readFile(join(workspace, reference(visible)), "utf8"), text);
});

test("a hidden traceback reaches the model without altering the shell receipt or full log", async t => {
  const { workspace, hooks } = await setup(t);
  const text = "before\n".repeat(9000) +
    'Traceback (most recent call last):\n  File "stage.py", line 8\nValueError: invalid mapping\n' +
    "after\n".repeat(11000) + '{"task_id":"accepted"}\n';
  const tool = createTerminalTool(".", { operations: {
    async exec(_cmd, _cwd, options) {
      options.onData(Buffer.from(text));
      return { exitCode: 0 };
    },
  } });
  const raw = await tool.execute("cmd", { command: "python3 stage.py; python3 inspect.py" });
  const source = raw.details.fullOutputPath!;
  t.after(() => rm(source, { force: true }));
  const preview = await hooks.tool_result({ toolName: "terminal", ...raw });
  const message = { role: "toolResult", toolName: "terminal", isError: false, details: raw.details, ...preview };
  const rendered = hooks.context({ messages: [message] }).messages[0];
  assert.equal(message.content.length, 1);
  assert.doesNotMatch(message.content[0].text, /invalid mapping|python_traceback/);
  assert.match(rendered.content[0].text, /"task_id":"accepted"/);
  assert.match(rendered.content[1].text, /python_traceback/);
  assert.match(rendered.content[1].text, /exit code 0/);
  assert.equal(hooks.context({ messages: [rendered] }).messages[0].content.length, 2);
  assert.equal(await readFile(join(workspace, reference(message.content[0].text)), "utf8"), text);
});

test("custom replies preserve images, redact credentials and avoid duplicate spills", async t => {
  const { workspace, hooks, preview } = await setup(t);
  const image = { type: "image", mimeType: "image/png", data: "image" };
  const text = "Cookie: session\n" + "你🌟".repeat(4200) + "sensitive-value";
  const compact = await hooks.tool_result({ toolName: "custom", content: [{ type: "text", text }, image] });
  assert.deepEqual(compact.content[1], image);
  const visible = compact.content[0].text;
  assert.doesNotMatch(visible, /session|sensitive-value|�/);
  const path = reference(visible);
  assert.doesNotMatch(await readFile(join(workspace, path), "utf8"), /session|sensitive-value/);
  const existing = await preview(text, "custom", { output_truncation: {
    truncated: true, path, original_lines: 501, original_bytes: 150000,
  } });
  assert.match(existing.content[0].text, /501 lines, 150000 bytes/);
  assert.equal(reference(existing.content[0].text), path);
  assert.equal(await preview("ok"), undefined);
  assert.equal(await preview(text, "read"), undefined);
  assert.equal(await preview(text, "get_storage_url"), undefined);
  assert.equal(await preview(text, "ask_user"), undefined);
});

test("a long single-line receipt keeps IDs from the middle and supports bounded reads", async t => {
  const { preview, lookup } = await setup(t);
  const text = JSON.stringify({ data: "🧪".repeat(15000), task_id: 12345, status: "failed", log: "tail".repeat(2000) });
  const visible = (await preview(text)).content[0].text;
  assert.match(visible, /task_id=12345\nstatus=failed/);
  const path = reference(visible);
  const page = await lookup("read", path);
  assert.match(page, /offset=2/);
  assert.doesNotMatch(page, /�/);
  assert.ok(Buffer.byteLength(page) < 6500);
  assert.match(await lookup("read", path, {offset: 2}), /^🧪/);
});

test("storage errors do not suggest rerunning the tool or invent a file", async t => {
  const { workspace, preview } = await setup(t);
  await mkdir(join(workspace, "pi"));
  await writeFile(join(workspace, "pi/terminal-output"), "occupied");
  const result = await preview("submitted\n" + "row\n".repeat(120));
  assert.match(result.content[0].text, /^submitted[\s\S]+Full output unavailable/);
  assert.doesNotMatch(result.content[0].text, /pi\/terminal-output/);
});

test("only remove a redundant argument echo from Pi validation errors", async t => {
  const { hooks } = await setup(t);
  const description = 'Validation failed for tool "custom":\n - value: must be string';
  const text = description + "\n\nReceived arguments:\n" + "x".repeat(6500);
  const failure = { role: "toolResult", isError: true, content: [{ type: "text", text }] };
  const success = { ...failure, isError: false };
  const result = hooks.context({ messages: [failure, success] });
  assert.equal(result.messages[0].content[0].text, description);
  assert.equal(result.messages[1].content[0].text, text);
  assert.equal(failure.content[0].text, text);
});

test("a bounded pending iteration is readable as one redacted JSON result", async t => {
  const { preview } = await setup(t);
  const plan = { goal: "检测".repeat(1500), constraints: ["sensitive-value"], tasks: [{ id: "train" }] };
  const details = { phase: "ready", approval_required: true, plan };
  const text = JSON.stringify(details);
  const saved = (await preview(text, "set_iteration_plan", details)).content[0].text;
  assert.doesNotMatch(saved, /sensitive-value|Full output:/);
  assert.deepEqual(JSON.parse(saved).plan.tasks, plan.tasks);
  assert.equal(JSON.parse(saved).plan.goal, plan.goal);
  for (const output of [
    await preview(text, "custom", details),
    await preview(text, "set_iteration_plan", { ...details, approval_required: false }),
    await preview(text + text, "set_iteration_plan", details),
  ]) assert.match(output.content[0].text, /Full output:/);
});
