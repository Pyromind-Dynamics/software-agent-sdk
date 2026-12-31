import type { AgentTool } from "@earendil-works/pi-agent-core";
import type { TSchema } from "@earendil-works/pi-ai";
import { summarizeJsonl } from "./jsonl-schema.js";
import { isRecord } from "./protocol.js";
import type { ToolCoordinator } from "./tool-coordinator.js";
import { TOOL_PREVIEW_BYTES } from "./tool-output.js";

interface Fragment { path: string; offset: number; limit: number }

function fragment(value: unknown, schemaOnly: boolean) {
  if (!isRecord(value) || typeof value.path !== "string" || !value.path.trim() ||
      value.path.length > 4096 || Object.keys(value).some(k => !["path", "offset", "limit", "mode"].includes(k))) {
    throw new Error("Expected a file path, offset and limit");
  }
  if (value.mode !== undefined && value.mode !== "schema" && value.mode !== "text") {
    throw new Error("Expected file mode text or schema");
  }
  if (schemaOnly && value.mode === "text") {
    throw new Error("Omit batch mode=schema when requesting text files");
  }
  const schema = schemaOnly || value.mode === "schema";
  const offset = value.offset ?? 1;
  const limit = value.limit ?? (schema ? 8 : 60);
  if (typeof offset !== "number" || !Number.isSafeInteger(offset) || offset < 1 ||
      typeof limit !== "number" || !Number.isSafeInteger(limit) || limit < 1 || limit > 200) {
    throw new Error("Expected a positive offset and 1–200 lines");
  }
  return { schema, file: { path: value.path, offset, limit } };
}

// Use the fully guarded read tool, including workspace and Skill checks. Only
// share a result within one batch; the next call may follow a write.
export function inspectInputs(read: AgentTool, lane: ToolCoordinator, sampleRead = read): AgentTool {
  return {
    name: "inspect_inputs",
    label: "Inspect inputs",
    description: "Read 1–8 independent fragments together, up to 200 lines each. Prefer one batch over sequential read or terminal probes. " +
      "Text returns at most 4096 characters per file. Use read separately for images or longer excerpts. " +
      "Use mode=schema to inspect JSONL field paths, types, row counts and array lengths without sample values. " +
      "For mixed batches, omit top-level mode and set mode=schema only on the JSONL entries.",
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
        mode: { type: "string", enum: ["text", "schema"],
          description: "Default text (60 lines). Schema samples JSONL objects (8 lines by default). Counts apply only to the sample. Omit analysis in schema mode." },
        files: { type: "array", minItems: 1, maxItems: 8, items: {
          type: "object", required: ["path"], additionalProperties: false,
          properties: { path: { type: "string" }, mode: { type: "string", enum: ["text", "schema"] },
            offset: { type: "integer", minimum: 1 },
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
      const files = args.files.map(value => fragment(value, args.mode === "schema"));
      const unique = new Map(files.map(file => [JSON.stringify(file), file]));
      const results = new Map<string, Fragment & Record<string, unknown>>();
      const entries = unique.entries();
      const worker = async () => {
        for (const [key, { schema, file }] of entries) {
          const reader = schema ? sampleRead : read;
          signal?.throwIfAborted();
          try {
            const reply = await reader.execute(id, file, signal);
            if (schema) {
              const summary = summarizeJsonl(reply, file, Math.floor(4096 / files.length));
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
        if (files.every(f => f.schema) && Buffer.byteLength(text) > TOOL_PREVIEW_BYTES) {
          // Preserve valid JSON for batches with long paths by referencing the original files array.
          text = JSON.stringify(rows.map(({ path, ...row }, file_index) => ({ file_index, ...row })));
        }
        return { content: [{ type: "text" as const, text }],
          details: { requested: files.length, unique: unique.size, elapsed_ms: Math.round(performance.now() - start) } };
      });
    },
  };
}
