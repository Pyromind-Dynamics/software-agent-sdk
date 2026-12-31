import { mkdir, mkdtemp, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { AgentTool } from "@earendil-works/pi-agent-core";
import { validateToolArguments } from "@earendil-works/pi-ai";
import { inspectInputs } from "../src/inspect-inputs.js";
import { isRecord, type JsonObject } from "../src/protocol.js";
import type { JsonlRpcPeer } from "../src/rpc-peer.js";
import { restrictSkillReads } from "../src/session-policy.js";
import { ToolCoordinator } from "../src/tool-coordinator.js";
import { createTools } from "../src/tools.js";
import { createAskUserTool, InputWaitRegistry } from "../src/user-input.js";

// Fixed, de-identified argument shapes. Never execute commands or edits from conversations.
function prepare(tool: AgentTool, raw: JsonObject) {
  const args = tool.prepareArguments ? tool.prepareArguments(structuredClone(raw)) : raw;
  if (!isRecord(args)) throw new Error("Invalid argument object");
  return validateToolArguments(tool, { type: "toolCall", name: tool.name, id: "offline", arguments: args as JsonObject });
}

const root = await realpath(await mkdtemp(join(tmpdir(), "tool-replay-")));
const results: Record<string, boolean> = {};
async function check(name: string, run: () => boolean | Promise<boolean>) {
  try { results[name] = await run(); }
  catch { results[name] = false; }
}

try {
  const tools = await createTools({} as JsonlRpcPeer, root, "sandbox", [], undefined, undefined, [], {
    sandbox: async () => { throw new Error("Offline replay cannot connect to a sandbox"); },
  });
  const edit = tools.find(tool => tool.name === "edit")!;
  const changes = [{ oldText: "old\nline", newText: "new" }];
  await check("encoded_edit", () => {
    const args = prepare(edit, { path: "note.md", edits: JSON.stringify(changes) });
    return JSON.stringify(args.edits) === JSON.stringify(changes);
  });
  await check("reject_corrupt_edit", () => {
    try { prepare(edit, { path: "note.md", edits: JSON.stringify(changes).replace("\\n", "\n") }); }
    catch { return true; }
    return false;
  });

  const peer = { request: async (_method: string, { questions }: { questions: { options: { id: string }[] }[] }) => {
    const [a, b] = questions[0].options;
    if (!a.id || !b.id || a.id === b.id) throw new Error("Missing option identity");
    return { status: "answered", answers: [{ question_id: "scope", option_id: b.id }] };
  } } as unknown as JsonlRpcPeer;
  const ask = createAskUserTool(peer, { description: "Scope", inputSchema: { type: "object" } },
    new InputWaitRegistry(), () => true);
  await check("honor_selected_label", async () => {
    const args = prepare(ask, { questions: [{ id: "scope", prompt: "Scope?",
      options: [{ label: "Full" }, { label: "Tiny" }] }] });
    const answer = await ask.execute("question", args);
    return answer.content[0].type === "text" && JSON.parse(answer.content[0].text).answers[0].option_label === "Tiny";
  });

  const skills = join(root, "skills");
  for (const name of ["allowed", "private"]) {
    await mkdir(join(skills, name), { recursive: true });
    await writeFile(join(skills, name, "SKILL.md"), "fixture");
  }
  const read: AgentTool = {
    ...tools.find(tool => tool.name === "read")!,
    async execute(_id, args) {
      if (!isRecord(args) || typeof args.path !== "string") throw new Error("Expected path");
      const text = new Map([
        ["predictions.jsonl", '{"prediction":"private value"}'], ["report.json", '{"rows":1}'],
        [".agents/skills/allowed/SKILL.md", "allowed"], [".agents/skills/private/SKILL.md", "private"],
      ]).get(args.path);
      if (!text) throw Object.assign(new Error("Missing file"), { code: "ENOENT" });
      return { content: [{ type: "text", text }], details: {} };
    },
  };
  const guarded = restrictSkillReads(read, root, [skills], [join(skills, "allowed")], skills,
    { allowedSkillNames: ["allowed"], canonicalizeWorkspacePaths: false });
  await check("authorized_skill", async () => {
    const result = await guarded.execute("skill", { path: "allowed/SKILL.md" });
    return result.content[0].type === "text" && result.content[0].text === "allowed";
  });
  await check("deny_other_skill", async () => {
    try { await guarded.execute("skill", { path: ".agents/skills/private/SKILL.md" }); }
    catch (error) { return error instanceof Error && error.message.includes("not enabled"); }
    return false;
  });
  const inspect = inspectInputs(guarded, new ToolCoordinator());
  await check("mixed_inspection", async () => {
    const args = prepare(inspect, { files: [
      { path: "predictions.jsonl", mode: "schema" }, { path: "report.json", limit: 60 },
    ] });
    const result = await inspect.execute("batch", args);
    const content = result.content[0];
    if (content.type !== "text" || content.text.includes("private value")) return false;
    const [prediction, report] = JSON.parse(content.text);
    return prediction.fields.prediction.rows === 1 && report.text === '{"rows":1}';
  });
} finally {
  await rm(root, { recursive: true, force: true });
}
console.log(JSON.stringify(results));
if (process.argv.includes("--check") && Object.values(results).includes(false)) process.exitCode = 1;
