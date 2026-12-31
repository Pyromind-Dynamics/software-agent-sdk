import type { AgentTool } from "@earendil-works/pi-agent-core";
import type { TSchema } from "@earendil-works/pi-ai";
import { summarizeJsonl } from "./jsonl-schema.js";
import { isRecord } from "./protocol.js";
import type { ToolCoordinator } from "./tool-coordinator.js";
import { TOOL_PREVIEW_BYTES } from "./tool-output.js";

interface Fragment { path: string; offset: number; limit: number }
const modeSchema = { type: "string", enum: ["text", "schema"] };

function fragment(value: unknown, defaultMode: unknown) {
  if (!isRecord(value) || typeof value.path !== "string" || !value.path.trim() ||
      value.path.length > 4096 || Object.keys(value).some(k => !["path", "offset", "limit", "mode"].includes(k))) {
    throw new Error("Expected a file path with optional mode, offset and limit");
  }
  const mode = value.mode === undefined ? defaultMode : value.mode;
  if (mode !== "text" && mode !== "schema") throw new Error("Expected mode text or schema");
  const offset = value.offset ?? 1;
  const limit = value.limit ?? (mode === "schema" ? 8 : 60);
  if (typeof offset !== "number" || !Number.isSafeInteger(offset) || offset < 1 ||
      typeof limit !== "number" || !Number.isSafeInteger(limit) || limit < 1 || limit > 200) {
    throw new Error("Expected a positive offset and 1–200 lines");
  }
  return { path: value.path, offset, limit, mode };
}

// Count escaped UTF-8 bytes so mixed batches stay valid JSON even with non-ASCII text.
function boundedText(text: string, bytes: number) {
  let end = 0;
  for (const char of text) {
    bytes -= Buffer.byteLength(JSON.stringify(char)) - 2;
    if (bytes < 0) break;
    end += char.length;
  }
  return text.slice(0, end);
}

// Use the fully guarded read tool, including workspace and Skill checks. Only
// share a result within one batch; the next call may follow a write.
export function inspectInputs(read: AgentTool, lane: ToolCoordinator, sampleRead = read): AgentTool {
  return {
    name: "inspect_inputs",
    label: "Inspect inputs",
    description: "Read 1–8 independent fragments together, up to 200 lines each. Prefer one batch over sequential read or terminal probes. " +
      "Text returns at most 4096 characters per file. Use read separately for images or longer excerpts. " +
      "Use mode=schema to inspect JSONL field paths, types, row counts and array lengths without sample values.",
    prepareArguments(args) {
      if (!isRecord(args) || !Array.isArray(args.files)) return args;
      // A limit is an upper bound. Preserve the requested offset and let
      // the existing schema reject invalid paths, types and batch sizes.
      return { ...args, files: args.files.map(file =>
        isRecord(file) && typeof file.limit === "number" &&
          Number.isSafeInteger(file.limit) && file.limit > 200
          ? { ...file, limit: 200 } : file) };
    },
    parameters: {
      type: "object", additionalProperties: false, required: ["files"],
      properties: {
        mode: { ...modeSchema,
          description: "Default text (60 lines). Schema samples JSONL objects (8 lines by default). Counts apply only to the sample. Omit analysis in schema mode." },
        files: { type: "array", minItems: 1, maxItems: 8, items: {
          type: "object", required: ["path"], additionalProperties: false,
          properties: { path: { type: "string" }, offset: { type: "integer", minimum: 1 },
            mode: { ...modeSchema, description: "Override the batch mode for this file." },
            limit: { type: "integer", minimum: 1, maximum: 200 } },
        } },
      },
    } as TSchema,
    async execute(id, args, signal) {
      if (!isRecord(args) || !Array.isArray(args.files) || !args.files.length || args.files.length > 8) {
        throw new Error("Expected 1–8 text fragments");
      }
      if (args.mode !== undefined && args.mode !== "text" && args.mode !== "schema") {
        throw new Error("Expected mode text or schema");
      }
      const files = args.files.map(value => fragment(value, args.mode ?? "text"));
      const hasSchema = files.some(file => file.mode === "schema");
      const budget = Math.floor(4096 / files.length);
      const unique = new Map(files.map(file => [JSON.stringify(file), file]));
      const results = new Map<string, Fragment & Record<string, unknown>>();
      const entries = unique.entries();
      const worker = async () => {
        for (const [key, { mode, ...file }] of entries) {
          signal?.throwIfAborted();
          try {
            const reader = mode === "schema" ? sampleRead : read;
            const reply = await reader.execute(id, file, signal);
            if (mode === "schema") {
              const summary = summarizeJsonl(reply, file, budget);
              results.set(key, { ...file, ...summary });
              continue;
            }
            const text = reply.content.map(part => part.type === "text" ? part.text : "[use read for image]").join("\n");
            results.set(key, { ...file, text: text.slice(0, 4096), truncated: text.length > 4096 });
          } catch {
            signal?.throwIfAborted();
            results.set(key, { ...file, error: "read_failed" });
          }
        }
      };
      return lane.run(signal, async () => {
        const start = performance.now();
        await Promise.all(Array.from({ length: Math.min(4, unique.size) }, worker));
        signal?.throwIfAborted();
        const rows = files.map(file => results.get(JSON.stringify(file))!);
        let text = JSON.stringify(rows);
        if (hasSchema && Buffer.byteLength(text) > TOOL_PREVIEW_BYTES) {
          for (const row of rows) {
            if (typeof row.text !== "string") continue;
            const excerpt = boundedText(row.text, budget);
            if (excerpt.length < row.text.length) {
              row.text = excerpt;
              row.truncated = true;
            }
          }
          text = JSON.stringify(rows);
        }
        if (hasSchema && Buffer.byteLength(text) > TOOL_PREVIEW_BYTES) {
          // Preserve valid JSON for batches with long paths by referencing the original files array.
          text = JSON.stringify(rows.map(({ path, ...row }, file_index) => ({ file_index, ...row })));
        }
        return { content: [{ type: "text" as const, text }],
          details: { requested: files.length, unique: unique.size, elapsed_ms: Math.round(performance.now() - start) } };
      });
    },
  };
}
