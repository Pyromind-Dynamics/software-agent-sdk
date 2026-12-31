import { createHash } from "node:crypto";
import { constants, createReadStream } from "node:fs";
import { copyFile, lstat, open, readFile, realpath, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { basename, dirname, join, resolve } from "node:path";
import type { AgentTool } from "@earendil-works/pi-agent-core";
import { truncateHead, truncateTail, type ExtensionFactory } from "@earendil-works/pi-coding-agent";
import { redact } from "./observability/recorder.js";
import { isRecord } from "./protocol.js";
import { createRetrievalTools } from "./retrieval-tools.js";
import { SandboxReadMirror } from "./sandbox-paths.js";
import { redactSignedUrls } from "./subagent-display.js";
import type { ExecutionAccess } from "./workflow-execution.js";
import { privatePiDirectory } from "./workspace-policy.js";

// Keep virtual paths stable in transcripts. Resolve them against the current
// session's own directory, even for an exact reference supplied by the model.
export type OutputWorkspace = string | { workspaceRoot: string; workspaceOnly: boolean };
const DIRECTORY = "pi/terminal-output";
const OUTPUT = /^pi\/terminal-output\/(?:pi-bash-[0-9a-f]{16}\.log|business-tool-[0-9a-f]{64}\.txt)$/;
export const TOOL_PREVIEW_BYTES = 6 * 1024;
const MAX_LINES = 80;
const HALF = { maxBytes: TOOL_PREVIEW_BYTES / 2, maxLines: MAX_LINES / 2 };

async function outputDirectory(workspace: OutputWorkspace) {
  const { workspaceRoot, workspaceOnly } = typeof workspace === "string"
    ? { workspaceRoot: workspace, workspaceOnly: false } : workspace;
  return privatePiDirectory(workspaceRoot, workspaceOnly ? "main-terminal-output" : "terminal-output");
}

// Page the log without buffering the whole file. A single long JSON line can
// exceed Pi's read limit, so present it in numbered chunks in the read view.
async function readPage(file: string, offset: number, limit: number, signal?: AbortSignal) {
  const stream = createReadStream(file, { encoding: "utf8", signal, highWaterMark: 16384 });
  let row = 0, count = 0, bytes = 0;
  let pending = "", text = "";
  const emit = (line: string) => {
    if (++row < offset) return true;
    const size = Buffer.byteLength(line);
    if (count >= limit || bytes + size > TOOL_PREVIEW_BYTES) {
      text += "\n[Use read offset=" + row + " to continue. Long lines are split into chunks.]";
      return false;
    }
    text += line;
    count++;
    bytes += size;
    return true;
  };
  for await (const chunk of stream) {
    pending += chunk;
    while (pending) {
      const newline = pending.indexOf("\n");
      if (newline < 0 && pending.length <= 2048) break;
      let end = Math.min(newline < 0 ? pending.length : newline + 1, 2048);
      if (/[\uD800-\uDBFF]/.test(pending[end - 1])) end--;
      if (!emit(pending.slice(0, end))) return text;
      pending = pending.slice(end);
    }
  }
  if (pending) emit(pending);
  return text || "[End of output]";
}

// Only these exact session-local files are readable on the runner. Regular
// paths continue through the existing sandbox or local workspace policy.
export function withOutputReads(
  tool: AgentTool, workspace: OutputWorkspace, access: ExecutionAccess, aliases?: ReadonlyMap<string, string>,
): AgentTool {
  if (tool.name !== "read" && tool.name !== "grep") return tool;
  const checked = new Map<string, string>();
  return { ...tool, async execute(id, args, signal, update) {
    const path = isRecord(args) && typeof args.path === "string" ? args.path : "";
    const target = aliases?.get(path) ?? path;
    if (!OUTPUT.test(target)) return tool.execute(id, args, signal, update);
    try {
      const root = await outputDirectory(workspace);
      const file = join(root, basename(target));
      const info = await lstat(file, { bigint: true });
      if (!info.isFile()) throw new Error("Invalid output");
      const version = info.ino + ":" + info.ctimeNs;
      if (basename(file).startsWith("business-tool-") && checked.get(target) !== version) {
        const digest = createHash("sha256");
        for await (const chunk of createReadStream(file, { signal })) digest.update(chunk);
        if (basename(file) !== "business-tool-" + digest.digest("hex") + ".txt") throw new Error("Changed snapshot");
        checked.set(target, version);
      }
      if (tool.name === "read") {
        const { offset = 1, limit = MAX_LINES } = args as { offset?: number; limit?: number };
        const text = await readPage(file, offset, limit, signal);
        return { content: [{ type: "text", text }], details: {} };
      }
      const mirror = new SandboxReadMirror([{ alias: path, host: file }]);
      const grep = createRetrievalTools(access, mirror).find(item => item.name === "grep")!;
      return await grep.execute(id, args, signal);
    } catch {
      signal?.throwIfAborted();
      throw new Error("Cannot read tool output: " + path);
    }
  } };
}

function head(text: string) {
  const part = truncateHead(text, HALF);
  return part.firstLineExceedsLimit
    ? new TextDecoder().decode(Buffer.from(text).subarray(0, HALF.maxBytes), { stream: true })
    : part.content;
}

// Keep concise receipt fields even when a large array precedes them.
function receipt(text: string) {
  if (!text.trimStart().startsWith("{")) return "";
  try {
    const fields = Object.entries(JSON.parse(text)).filter(([key, value]) =>
      /^(?:status|phase|state|revision|success|valid|retryable|error|error_code|message|(?:\w+_)?id)$/.test(key)
      && (typeof value === "string" || typeof value === "boolean" || typeof value === "number"));
    if (!fields.length) return "";
    return truncateHead(fields.map(([key, value]) => key + "=" + String(value).slice(0, 120)).join("\n"),
      { maxBytes: 512, maxLines: 8 }).content + "\n";
  } catch { return ""; }
}

export function outputPath(text: string) {
  return DIRECTORY + "/business-tool-" + createHash("sha256").update(text).digest("hex") + ".txt";
}

async function saveText(root: string, text: string) {
  const ref = outputPath(text);
  const path = join(root, basename(ref));
  try {
    await writeFile(path, text, { flag: "wx", mode: 0o600 });
  } catch (error) {
    if (!isRecord(error) || error.code !== "EEXIST" || !(await lstat(path)).isFile()) throw error;
  }
  return ref;
}

// Only reuse a verified snapshot while its file identity and change time match.
export class ToolSnapshots {
  private readonly verified = new Map<string, string>();

  constructor(private readonly workspace: OutputWorkspace) {}

  async save(text: string): Promise<string> {
    const root = await outputDirectory(this.workspace);
    const path = outputPath(text);
    const file = join(root, basename(path));
    const cached = this.verified.get(path);
    if (!cached) await saveText(root, text);
    const info = await lstat(file, { bigint: true });
    const version = info.ino + ":" + info.ctimeNs;
    if (cached !== version) {
      if (!info.isFile() || Number(info.size) !== Buffer.byteLength(text) || await readFile(file, "utf8") !== text) {
        throw new Error("Tool snapshot does not match the returned text");
      }
      this.verified.set(path, version);
    }
    return path;
  }
}

// Pi already streams large terminal results to a private temp file. Do not
// re-save its tail as the complete output or load an unbounded log into RAM.
async function terminalFile(root: string, source: string) {
  const path = DIRECTORY + "/" + basename(source);
  if (!OUTPUT.test(path) || resolve(dirname(source)) !== resolve(tmpdir()) || !(await lstat(source)).isFile()) {
    throw new Error("Unexpected terminal output location");
  }
  const target = join(root, basename(source));
  if (await realpath(source) !== target) await copyFile(source, target, constants.COPYFILE_EXCL);
  const file = await open(target, "r");
  try {
    const buffer = Buffer.alloc(HALF.maxBytes);
    const { bytesRead } = await file.read(buffer);
    return { path, first: head(new TextDecoder().decode(buffer.subarray(0, bytesRead), { stream: true })) };
  } finally { await file.close(); }
}

// Keep the full digest in stored receipts. Give the model an exact short name
// scoped to this session. Never resolve arbitrary prefixes against the filesystem.
export function outputAlias(target: string, aliases: Map<string, string>) {
  const prefix = /^pi\/terminal-output\/business-tool-([a-f0-9]{16})[a-f0-9]{48}\.txt$/.exec(target)?.[1];
  if (!prefix) return target;
  const alias = DIRECTORY + "/result-" + prefix + ".txt";
  const previous = aliases.get(alias);
  if (previous !== target) {
    if (previous || aliases.size >= 1024) return target;
    aliases.set(alias, target);
  }
  return alias;
}

function modelReference(text: string, aliases: Map<string, string>) {
  if (!text.includes("Full output: ")) return text;
  return text.replace(
    /Full output: (pi\/terminal-output\/business-tool-[a-f0-9]{64}\.txt)(?= \(read offset\/limit(?: or grep)?\)\])/g,
    (original, target: string) => {
      const alias = outputAlias(target, aliases);
      return alias === target ? original : "Use the read tool with path set to this alias. It is unavailable in terminal or Python. Full output: " + alias;
    },
  );
}

export function outputPreview(
  workspace: OutputWorkspace, secrets: string[], customTools: string[], aliases?: Map<string, string>,
): ExtensionFactory {
  const eligible = new Set(["terminal", "grep", "find", "ls", "inspect_inputs", ...customTools]);
  // Explicit file reads are already paged. Keep download links intact and out of spill files.
  for (const name of ["read", "write", "edit", "get_storage_url"]) eligible.delete(name);
  return pi => {
    pi.on("tool_result", async event => {
      if (!eligible.has(event.toolName)) return;
      const text = event.content.filter(block => block.type === "text").map(block => block.text).join("");
      const details = isRecord(event.details) ? event.details : {};
      const native = event.toolName === "terminal" && typeof details.fullOutputPath === "string"
        ? details.fullOutputPath : undefined;
      const size = truncateHead(text, { maxBytes: TOOL_PREVIEW_BYTES, maxLines: MAX_LINES });
      if (!native && !size.truncated) return;
      const previous = isRecord(details.output_truncation) ? details.output_truncation : undefined;
      const stats = native && isRecord(details.truncation) ? details.truncation : {};
      const lines = previous?.original_lines ?? stats.totalLines ?? size.totalLines;
      const bytes = previous?.original_bytes ?? stats.totalBytes ?? size.totalBytes;
      const safe = redactSignedUrls(redact(text, secrets));
      // A saved draft can be the only copy of the proposed plan until approval.
      // Keep a modest single receipt intact so an edit never needs to reconstruct
      // a JSON object from a clipped head, tail and overlapping pages.
      if (event.toolName === "set_iteration_plan" && !event.isError && !previous?.truncated &&
          details.phase === "ready" && details.approval_required === true && isRecord(details.plan) &&
          size.totalLines <= MAX_LINES && Buffer.byteLength(safe) <= 2 * TOOL_PREVIEW_BYTES) {
        return {
          content: [{ type: "text" as const, text: safe }, ...event.content.filter(block => block.type !== "text")],
        };
      }
      let first = native ? "" : head(safe);
      let last = safe;
      let path: string | undefined;
      try {
        if (previous?.truncated) {
          if (typeof previous.path === "string" && OUTPUT.test(previous.path)) path = previous.path;
        } else if (native) {
          last = last.replace(/\n\n\[Showing [^\n]*Full output: [^\n]*\](?=\n\nCommand |$)/, "");
          const log = await terminalFile(await outputDirectory(workspace), native);
          path = log.path;
          first = redactSignedUrls(redact(log.first, secrets));
        } else {
          path = await saveText(await outputDirectory(workspace), safe);
        }
      } catch {
        // A failed spill must never turn a successful submission into a retry.
      }
      const lookup = Number(bytes) <= 1024 * 1024 ? "read offset/limit or grep" : "read offset/limit";
      const location = path ? "Full output: " + path + " (" + lookup + ")" : "Full output unavailable";
      const preview = receipt(safe) + first + "\n[… " + lines + " lines, " + bytes + " bytes. " + location + "]\n" +
        truncateTail(last, HALF).content;
      return {
        content: [{ type: "text" as const, text: preview }, ...event.content.filter(block => block.type !== "text")],
      };
    });

    // Pi validates arguments before tool_result. The original arguments are
    // already present in the preceding assistant call.
    pi.on("context", event => ({
      messages: event.messages.map(message => {
        if (message.role !== "toolResult") return message;
        const content = message.content.map(block => {
          if (block.type !== "text") return block;
          let text = block.text;
          if (message.isError && text.startsWith("Validation failed for tool ")) {
            const at = text.indexOf("\n\nReceived arguments:\n");
            if (at >= 0) text = text.slice(0, at);
          }
          if (aliases) text = modelReference(text, aliases);
          return text === block.text ? block : { ...block, text };
        });
        const details = message.details;
        if (message.toolName === "terminal" && isRecord(details) && details.exitCode === 0 &&
            details.resultCategory === "warning") {
          const code = details.warning_code;
          if (code === "python_traceback" || code === "python_syntax_error" || code === "path_not_found") {
            const text = "[Terminal warning " + code + "] Shell exit code 0. Output contains an error. " +
              "An earlier step may have failed. Verify the result before relying on it or repeating a submission.";
            if (!content.some(block => block.type === "text" && block.text === text)) {
              content.push({ type: "text", text });
            }
          }
        }
        return { ...message, content };
      }),
    }));
  };
}
