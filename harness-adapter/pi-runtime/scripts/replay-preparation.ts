import { createReadStream } from "node:fs";
import { basename, join, resolve } from "node:path";
import { createInterface } from "node:readline";
import { fileURLToPath } from "node:url";

interface ProductEvent {
  seq: number;
  occurred_at: string;
  type: string;
  payload: {
    operation_id?: string; name?: string; kind?: string; status?: string; outcome?: string;
    error_code?: string; details?: { warning_code?: string };
  };
}

interface PiEntry {
  timestamp: string;
  customType?: string;
  message?: { toolCallId?: string; role: string; model?: string };
}

async function* records<T>(path: string): AsyncGenerator<T> {
  const stream = createReadStream(path, { encoding: "utf8" });
  let line = 0;
  try {
    for await (const raw of createInterface({ input: stream, crlfDelay: Infinity })) {
      line++;
      if (!raw.trim()) continue;
      let row: T;
      try { row = JSON.parse(raw); }
      catch { throw new Error(`Invalid JSON in ${basename(path)} at line ${line}`); }
      yield row;
    }
  } finally {
    stream.destroy();
  }
}

type Role = "main" | "platform" | "unknown";
const counts = () => ({ calls: 0, failed: 0, warnings: 0 });

// Only replay observed events. Arguments, model text and tool outputs never become inputs to tools.
export async function replayPreparation(directory: string) {
  const milestones: Record<string, { seq: number; elapsed_ms: number }> = {};
  const operations = new Map<string, { name: string; failed?: boolean; code?: string; warning?: string; seq?: number }>();
  let start: number | undefined, end = 0, last = 0, submissions = 0, answers = 0;
  for await (const event of records<ProductEvent>(join(directory, "product/events.jsonl"))) {
    const { type, seq, payload } = event;
    end = Date.parse(event.occurred_at);
    if (!Number.isFinite(end) || !(seq > last)) throw new Error("Invalid event time or sequence");
    start ??= end;
    last = seq;
    const mark = (key: string) => { milestones[key] ??= { seq, elapsed_ms: end - start! }; };
    if (type === "input.resolved" && payload.outcome === "answered") answers++;
    if (type === "external_task.submitted") {
      submissions++;
      mark("first_submission");
      if (payload.kind === "data_preparation") mark("init_submitted");
    }
    if (type === "external_task.completed" && payload.kind === "data_preparation" &&
        payload.status === "succeeded") mark("init_succeeded");
    const id = payload.operation_id;
    if (!id) continue;
    if (type === "operation.started") {
      if (operations.has(id)) throw new Error(`Repeated operation at event ${seq}`);
      operations.set(id, { name: payload.name ?? "unknown" });
    }
    if (type !== "operation.completed" && type !== "operation.failed") continue;
    const op = operations.get(id);
    if (!op || op.seq) throw new Error(`Unmatched operation at event ${seq}`);
    op.seq = seq;
    op.failed = type === "operation.failed";
    op.code = payload.error_code;
    op.warning = payload.details?.warning_code;
    if (op.failed) continue;
    if (op.name === "handoff_to_platform") mark("delegated");
    if (op.name === "handoff_to_main" && milestones.init_succeeded) mark("baseline_returned");
    if (op.name === "set_preparation_plan") {
      mark("plan_saved");
      break;
    }
  }
  if (!last) throw new Error("Empty product event stream");

  const owners = new Map<string, Role>();
  const models = new Set<string>();
  let reviews = 0;
  for (const [role, file] of [["main", "main-session.jsonl"], ["platform", "session.jsonl"]] as const) {
    try {
      for await (const entry of records<PiEntry>(join(directory, "pi", file))) {
        if (Date.parse(entry.timestamp) > end) break;
        if (entry.customType === "completion-review") reviews++;
        const msg = entry.message;
        if (msg?.role === "assistant" && msg.model) models.add(msg.model);
        if (msg?.role === "toolResult" && msg.toolCallId) owners.set(msg.toolCallId, role);
      }
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
    }
  }
  const roles = { main: counts(), platform: counts(), unknown: counts() };
  const failures = [];
  let pending = 0;
  for (const [id, op] of operations) {
    const role = owners.get(id) ?? "unknown";
    roles[role].calls++;
    if (!op.seq) pending++;
    if (op.warning) roles[role].warnings++;
    if (op.failed) {
      roles[role].failed++;
      failures.push({ seq: op.seq, role, tool: op.name, code: op.code });
    }
  }
  return {
    conversation: basename(resolve(directory)), models: [...models], through_seq: last,
    plan_saved: !!milestones.plan_saved, milestones, submissions, answers, reviews,
    calls: operations.size, failed: failures.length, pending, roles, failures,
  };
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const paths = process.argv.slice(2);
  if (!paths.length) throw new Error("Usage: node --import tsx scripts/replay-preparation.ts <conversation directory> ...");
  for (const path of paths) console.log(JSON.stringify(await replayPreparation(path)));
}
