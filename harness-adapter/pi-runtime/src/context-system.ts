import type { AgentMessage } from "@earendil-works/pi-agent-core";
import type { Usage } from "@earendil-works/pi-ai";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { isRecord } from "./protocol.js";

// An inbound relay has its own task boundary, including a delta synchronized
// immediately before a platform callback. The two logs remain independent.
const turnTypes = new Set(["pyromind.external_task", "pyromind.recovery", "pyromind.handoff", "pyromind.context_delta"]);

export function isContextBoundary(message: AgentMessage) {
  return message.role === "user" || (message.role === "custom" && turnTypes.has(message.customType));
}

// Per Pi session. Never share usage, loaded definitions or evidence across projects.
export function contextSettings(echo: boolean, waits: boolean, env: NodeJS.ProcessEnv = process.env) {
  return {
    progressive: echo && env.PYROMIND_PI_PROGRESSIVE_TOOLS !== "0",
    analysis: echo && env.PYROMIND_PI_EVIDENCE_ANALYSIS !== "0",
    idle: waits && (env.PYROMIND_PI_IDLE_SUMMARY === "1" ||
      (echo && env.PYROMIND_PI_IDLE_SUMMARY === undefined)),
  };
}

function counters() {
  return { calls: 0, input: 0, output: 0, cache_read: 0, cache_write: 0, reported_cost: 0 };
}

export class ContextMetrics {
  readonly usage = { main: counters(), analysis: counters(), idle: counters(), compaction: counters() };
  readonly searches = { calls: 0, misses: 0, loaded: 0 };
  readonly analysis = { completed: 0, failed: 0, source_chars: 0 };
  readonly summaries = { prepared: 0, reused: 0, rejected: 0, cancelled: 0, failed: 0 };
  private compactions = 0;
  private firstCompaction?: number;
  private started?: number;
  private foregroundMs = 0;
  private lastInput?: number;
  private inputDelta?: number;

  constructor(readonly budget: number) {}

  count(kind: keyof ContextMetrics["usage"], usage?: Usage) {
    const row = this.usage[kind];
    row.calls++;
    if (!usage) return;
    row.input += usage.input;
    row.output += usage.output;
    row.cache_read += usage.cacheRead;
    row.cache_write += usage.cacheWrite;
    row.reported_cost += usage.cost?.total ?? 0;
  }

  install(pi: ExtensionAPI) {
    pi.on("message_end", ({ message }) => {
      if (message.role !== "assistant") return;
      this.count("main", message.usage);
      const row = message.usage;
      const input = row.input + row.cacheRead + row.cacheWrite;
      this.inputDelta = this.lastInput === undefined ? undefined : input - this.lastInput;
      this.lastInput = input;
    });
    pi.on("session_before_compact", () => { this.started = performance.now(); });
    pi.on("session_compact", ({ compactionEntry }) => {
      this.compactions++;
      this.firstCompaction ??= this.usage.main.calls;
      if (this.started !== undefined) this.foregroundMs += Math.round(performance.now() - this.started);
      this.started = undefined;
      this.count("compaction", compactionEntry.usage);
    });
  }

  snapshot(tokens?: number | null) {
    return structuredClone({
      last_input_tokens: this.lastInput, last_input_delta_tokens: this.inputDelta,
      budget_tokens: this.budget, last_context_tokens: tokens ?? undefined,
      usage_since_attach: this.usage, searches: this.searches, analysis: this.analysis,
      idle_summary: this.summaries, compactions: this.compactions,
      first_compaction_step: this.firstCompaction, foreground_compaction_ms: this.foregroundMs,
    });
  }
}

// Only delay tools that can also be recovered by name. Keep primary operations,
// active task protocols, approval and recovery tools in the immediate set.
const optional: Record<string, string> = {
  sdk_describe: "SDK schema API 接口参数",
  get_storage_url: "download link 下载链接",
  get_available_gpu: "GPU resources 资源 显卡",
  training_analysis: "training metrics 训练曲线 指标",
  get_project_reward: "reward binding 奖励绑定",
  review_iteration_reward: "reward review 奖励审核",
  df_check_progress: "progress 数据处理进度",
  df_stop_task: "stop 停止任务",
  set_iteration_plan: "iteration plan 下一轮实验计划",
};

const mainOptional: Record<string, string> = {
  write: "create save file 新建 写入 保存文件",
  edit: "modify replace file 修改 编辑 替换文件",
};

// This is a view over the current capability ceiling. A search cannot register
// tools, perform RPCs, or expose a definition from a different task or phase.
export class ExecutionCatalog {
  private readonly keywords: Record<string, string>;
  private eligible = new Set<string>();
  private available = new Set<string>();
  private loaded = new Set<string>();

  constructor(
    private readonly metrics: ContextMetrics,
    private readonly preload = process.env.PYROMIND_PI_PRELOAD_TOOLS !== "0",
    private readonly main = false,
  ) { this.keywords = main ? mainOptional : optional; }

  reset(available: string[], iterationPlan = false) {
    const eligible = this.preload ? [...available].sort() : available;
    this.eligible = new Set(eligible);
    this.available = new Set(eligible.filter(name => Object.hasOwn(this.keywords, name) &&
      !(this.preload && (["get_available_gpu", "get_project_reward", "sdk_describe"].includes(name) ||
        (iterationPlan && !this.main && name === "set_iteration_plan")))));
    this.loaded.clear();
    return eligible.filter(name => name === "tool_search" ? this.available.size > 0 : !this.available.has(name));
  }

  hidden(name: string) { return this.available.has(name) && !this.loaded.has(name); }

  private activeMatches(pi: ExtensionAPI, terms: string[]) {
    const active = pi.getActiveTools().filter(name => name !== "tool_search" && this.eligible.has(name));
    const exact = active.filter(name => terms.includes(name));
    if (exact.length) return exact;
    const schemas = new Map(pi.getAllTools().map(tool => [tool.name, tool.parameters]));
    return active.filter(name => {
      const parameters = schemas.get(name);
      const fields = isRecord(parameters) && isRecord(parameters.properties) ? parameters.properties : {};
      const operations = isRecord(fields.operation) && Array.isArray(fields.operation.enum) ? fields.operation.enum : [];
      return [name, this.keywords[name], ...Object.keys(fields), ...operations].some(value =>
        typeof value === "string" && terms.some(term => value.toLowerCase().includes(term)));
    });
  }

  install(pi: ExtensionAPI) {
    pi.registerTool({
      name: "tool_search", label: "Find project tools",
      description: "Find active tools by name, operation or parameter. Load optional project tools by name or keyword. Use * to list optional names. Call tools separately.",
      parameters: Type.Object({ query: Type.String({ minLength: 1, maxLength: 240 }) }),
      execute: async (_id, { query }) => {
        const stats = this.metrics.searches;
        const names = [...this.available];
        const q = query.trim().toLowerCase();
        const terms = q.split(/[\s,，、/]+/).filter(Boolean);
        // A workspace write only creates a file, never a reviewable project
        // plan. Suggest the existing relay without loading any business tool.
        const viaPlatform = this.main && this.eligible.has("handoff_to_platform") &&
            pi.getActiveTools().includes("handoff_to_platform") &&
            (terms.includes("set_preparation_plan") || terms.includes("set_iteration_plan") ||
              (terms.includes("plan") && terms.includes("save") &&
                terms.some(t => ["draft", "preparation", "iteration"].includes(t)) && !terms.includes("file")));
        const found = names.includes(q) ? [q] : names.filter(name =>
          terms.some(t => (name + " " + this.keywords[name]).toLowerCase().includes(t)));
        const active = q === "*" || names.includes(q) ? [] : this.activeMatches(pi, terms);
        const matches = viaPlatform ? ["handoff_to_platform"] : q === "*" ? [] : [...new Set([...found.slice(0, 4), ...active.slice(0, 4)])];
        const add = matches.filter(name => this.available.has(name) && !this.loaded.has(name));
        if (add.length) {
          const next = [...new Set([...pi.getActiveTools(), ...add])];
          pi.setActiveTools(this.preload ? next.sort() : next);
          for (const name of add) this.loaded.add(name);
        }
        stats.calls++;
        stats.loaded += add.length;
        if (!matches.length && q !== "*") stats.misses++;
        const details = viaPlatform ? {
          available_now: matches,
          hint: "Only Platform can save a plan for review. A workspace file is not a saved plan. " +
            "Check the latest receipt before any retry. Do not repeat an unchanged or uncertain submission.",
        } : matches.length ? { available_now: matches } : { searchable: names };
        return { content: [{ type: "text", text: JSON.stringify(details) }], details };
      },
    });
  }

  hint() {
    if (this.preload && this.available.size && !this.main) {
      return "For optional tools not already enabled, call tool_search by name or keyword. Use * to list candidates.";
    }
    return this.available.size
      ? "Use tool_search before calling these optional tools: " + [...this.available].join(", ") + "."
      : "";
  }
}
