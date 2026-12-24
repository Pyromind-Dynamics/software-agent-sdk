import type { AgentTool } from "@earendil-works/pi-agent-core";
import type { TSchema } from "@earendil-works/pi-ai";
import { isRecord } from "./protocol.js";
import type { ToolCoordinator } from "./tool-coordinator.js";

interface Fragment { path: string; offset: number; limit: number }

function fragment(value: unknown): Fragment {
  if (!isRecord(value) || typeof value.path !== "string" || !value.path.trim() ||
      value.path.length > 4096 || Object.keys(value).some(k => !["path", "offset", "limit"].includes(k))) {
    throw new Error("Expected a file path, offset and limit");
  }
  const offset = value.offset ?? 1;
  const limit = value.limit ?? 60;
  if (typeof offset !== "number" || !Number.isSafeInteger(offset) || offset < 1 ||
      typeof limit !== "number" || !Number.isSafeInteger(limit) || limit < 1 || limit > 200) {
    throw new Error("Expected a positive offset and 1–200 lines");
  }
  return { path: value.path, offset, limit };
}

// Use the fully guarded read tool, including workspace and Skill checks. Only
// share a result within one batch; the next call may follow a write.
export function inspectInputs(read: AgentTool, lane: ToolCoordinator): AgentTool {
  return {
    name: "inspect_inputs",
    label: "Inspect inputs",
    description: "Read 1–8 independent text fragments together. Prefer one batch over sequential read or terminal probes. Each fragment is capped at 200 lines and 4096 characters. Use read separately for images or longer excerpts.",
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
      properties: { files: { type: "array", minItems: 1, maxItems: 8, items: {
        type: "object", required: ["path"], additionalProperties: false,
        properties: { path: { type: "string" }, offset: { type: "integer", minimum: 1 },
          limit: { type: "integer", minimum: 1, maximum: 200 } },
      } } },
    } as TSchema,
    async execute(id, args, signal) {
      if (!isRecord(args) || !Array.isArray(args.files) || !args.files.length || args.files.length > 8) {
        throw new Error("Expected 1–8 text fragments");
      }
      const files = args.files.map(fragment);
      const unique = new Map(files.map(file => [JSON.stringify(file), file]));
      const results = new Map<string, object>();
      const entries = unique.entries();
      const worker = async () => {
        for (const [key, file] of entries) {
          signal?.throwIfAborted();
          try {
            const reply = await read.execute(id, file, signal);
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
        const rows = files.map(file => results.get(JSON.stringify(file)));
        return { content: [{ type: "text" as const, text: JSON.stringify(rows) }],
          details: { requested: files.length, unique: unique.size, elapsed_ms: Math.round(performance.now() - start) } };
      });
    },
  };
}
