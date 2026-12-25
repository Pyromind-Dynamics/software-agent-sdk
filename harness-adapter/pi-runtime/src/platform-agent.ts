import type { ContextFolding } from "./context-folding.js";
import type { ExecutionCatalog } from "./context-system.js";
import { closeSync, constants, openSync } from "node:fs";
import { join } from "node:path";
import type { AgentTool } from "@earendil-works/pi-agent-core";
import {
  createAgentSession, DefaultResourceLoader, SessionManager,
  type AgentSession, type AgentSessionEvent, type ExtensionFactory, type SettingsManager, type ToolDefinition,
} from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { storageLinkReferences } from "./pi-events.js";
import type { createPiModelRuntime } from "./pi-model.js";
import type { DelegationScope } from "./session-policy.js";
import { isRecord, type JsonObject } from "./protocol.js";
import { redactSignedUrls } from "./subagent-display.js";
import { redact } from "./observability/recorder.js";
import { createNoProgressGuardExtension } from "./no-progress-guard.js";
import { createNoSpinExtension } from "./no-spin-extension.js";
import { createToolResultExtension } from "./tool-results.js";
import { outputPreview } from "./tool-output.js";

export const researchTools = new Set([
  "read", "find", "grep", "inspect_inputs", "write", "edit", "terminal", "ask_user", "platform_agent",
]);

type ToolEvent = Extract<AgentSessionEvent, { type: "tool_execution_start" | "tool_execution_end" }>;
type Options = Awaited<ReturnType<typeof createPiModelRuntime>> & {
  workspace: string;
  settings: SettingsManager;
  tools: AgentTool[];
  scope: DelegationScope;
  catalog?: ExecutionCatalog;
  folding?: ContextFolding;
  identity: string;
  instructions: string;
  skills: string[];
  secrets: string[];
  preparation: boolean;
  compaction: ExtensionFactory;
  revision: () => number | undefined;
  evidence: (signal?: AbortSignal, includePlan?: boolean) => Promise<JsonObject>;
  onToolEvent?: (parent: string, event: ToolEvent) => void;
  wait?: (signal?: AbortSignal) => Promise<{ queued: boolean; taskIds: string[] } | undefined>;
  interrupted: () => boolean;
};

function result(details: JsonObject) {
  return { details, content: [{ type: "text" as const, text: JSON.stringify(details) }] };
}

// Pi restores the active branch, including its latest compaction, on open.
function openPlatformSession(workspace: string, secrets: string[]) {
  const dir = join(workspace, "pi");
  const path = join(dir, "platform.jsonl");
  closeSync(openSync(path, constants.O_CREAT | constants.O_WRONLY | constants.O_NOFOLLOW, 0o600));
  const manager = SessionManager.open(path, dir, workspace);
  // Scrub private platform responses before Pi appends them to the transcript.
  const clean = <T>(value: T): T => JSON.parse(JSON.stringify(redact(value, secrets), (key, item) => {
    // A redaction marker cannot be replayed as a provider signature.
    if (key === "thinkingSignature" && item === "[REDACTED]") return undefined;
    return typeof item === "string" ? redactSignedUrls(item) : item;
  }));
  const append = manager.appendMessage.bind(manager);
  manager.appendMessage = message => append(clean(message));
  const compact = manager.appendCompaction.bind(manager);
  manager.appendCompaction = (summary, first, tokens, details, ...rest) =>
    compact(clean(summary), first, tokens, details == null ? details : clean(details), ...rest);
  return manager;
}

export function platformAgent(options: Options) {
  const { scope, preparation, workspace, model, modelRuntime } = options;
  let session: AgentSession | undefined;
  let parent = "";
  let saved: JsonObject | undefined;
  let research: Record<string, unknown> = {};
  let binding: Record<string, unknown> | undefined;
  let pending: JsonObject | undefined;
  const instructions = [
    options.identity,
    "Work only on the current delegated platform task. " +
    "Own resource discovery, platform configuration, validation, execution, tracking and recovery. " +
    "Load the relevant manuals yourself. Return concise findings, exact task IDs, metrics, artifact paths, " +
    "failures and decisions needed by the researcher. Return questions to the researcher. " +
    "Keep SDK instructions, logs and secrets private. " +
    "Prior work is evidence only. Reconcile uncertain submissions before retrying. " +
    "Reuse only matching work: compare purpose, model, input digest, prompts and generation settings. " +
    "Changed inputs require a distinct run and receipt. Never claim an earlier run fulfilled a new request. " +
    "Preserve the delegated goal. A training proposal includes Train and Eval, with any necessary data work " +
    "as a dependency. Return missing evidence or design conflicts to the researcher before submitting.",
    preparation
      ? "Preparation only. Never train, activate a project or approve Reward. For training baselines use " +
        "purpose training_plan. Preserve predictions and reports. Only draft on explicit delegation. " +
        "Translate the researcher's design faithfully for UI review."
      : "Work within the approved project, current task, resources and review boundaries. " +
        "Track execution and update its ledger. Support renewed data analysis, baseline evaluation and " +
        "revised plans. Return comparable evidence and deviations to the researcher. Never approve a plan or Reward.",
    options.instructions,
    "Available manuals: " + options.skills.join(", "),
  ].join("\n");

  async function open() {
    const tools = options.tools.map((tool): ToolDefinition => ({
      ...tool,
      executionMode: "sequential",
      async execute(callId, input, signal, update) {
        signal?.throwIfAborted();
        if (!isRecord(input)) throw new Error("Expected platform arguments");
        const reason = scope.validate?.(tool.name, input);
        if (reason) throw new Error(reason);
        const plan = tool.name === "set_preparation_plan" || tool.name === "set_iteration_plan";
        if (options.catalog?.hidden(tool.name)) throw new Error("Load the tool with tool_search first.");
        const args: Record<string, unknown> = plan && binding ? { ...input, ...binding } : input;
        if (plan && binding && isRecord(input.plan)) {
          args.plan = { ...input.plan, ...research };
        }
        const response = await tool.execute(parent + ":" + callId, args, signal, update);
        const details = response.details;
        if (isRecord(details) && details.resultCategory !== "failure") {
          if (plan && details.approval_required === true) saved = details as JsonObject;
          if (tool.name === "record_plan_task" && details.await_training_callback === true) {
            pending = { status: "pending", await_training_callback: true };
          }
        }
        return response;
      },
    } as ToolDefinition));
    const agentDir = join(workspace, "pi", "agent");
    const loader = new DefaultResourceLoader({
      cwd: workspace, agentDir, settingsManager: options.settings, systemPrompt: instructions,
      noExtensions: true, noSkills: true, noContextFiles: true, noPromptTemplates: true, noThemes: true,
      extensionFactories: [
        (pi) => {
          options.catalog?.install(pi);
          if (options.folding) {
            const folding = options.folding;
            pi.on("context", async event => ({ messages: (await folding.project(event.messages)).messages }));
          }
        },
        options.compaction, createToolResultExtension(), createNoProgressGuardExtension(undefined, true), createNoSpinExtension(),
        outputPreview(workspace, options.secrets, tools.filter(t => !researchTools.has(t.name)).map(t => t.name)),
      ],
    });
    await loader.reload();
    const { session: child } = await createAgentSession({
      cwd: workspace, agentDir, model, modelRuntime, settingsManager: options.settings,
      sessionManager: openPlatformSession(workspace, options.secrets), resourceLoader: loader,
      customTools: tools, noTools: "builtin",
      tools: [...tools.map(t => t.name), ...(options.catalog ? ["tool_search"] : [])],
    });
    const before = child.agent.beforeToolCall;
    child.agent.beforeToolCall = async (call, signal) => {
      const decision = await before?.(call, signal);
      if (decision?.block) return decision;
      if (saved || pending || options.interrupted() || await waiting(signal)) {
        return { block: true, terminate: true, reason: "Return to the researcher before continuing." };
      }
      return decision;
    };
    child.agent.finishTurn = async (_, signal) =>
      saved || pending || options.interrupted() || await waiting(signal) ? { action: "end" } : undefined;
    child.subscribe(event => {
      if (event.type === "tool_execution_start" || event.type === "tool_execution_end") {
        options.onToolEvent?.(parent, { ...event, toolCallId: parent + ":" + event.toolCallId });
      }
    });
    return child;
  }

  async function waiting(signal?: AbortSignal) {
    const wait = await options.wait?.(signal);
    if (wait) pending = { status: "pending", pending_task_ids: wait.taskIds };
    return pending;
  }

  const tool: AgentTool = {
    name: "platform_agent", label: "Platform Agent",
    description: "Delegate platform inspection, authorized base model evaluation, scoring, or job execution and recovery. " +
      "Specify the goal, constraints, relevant model, data, protocol and expected evidence. Analyze results yourself. " +
      "Use draft only to submit a proposed workflow for separate UI approval.",
    parameters: Type.Object({
      task: Type.String({ minLength: 1 }),
      references: Type.Optional(Type.Array(Type.String(), {
        description: "Conversation files containing design notes, inputs or code.",
      })),
      draft: Type.Optional(Type.Object({
        scope: Type.Union([Type.Literal("training"), Type.Literal("data_only")], {
          description: "Use training for the full experiment including upstream data work. Use data_only for a standalone data deliverable.",
        }),
        training_method: Type.Optional(Type.Union([
          Type.Literal("sft"), Type.Literal("rule_rl"), Type.Literal("rubric_rl"),
        ], { description: "Your selected training method. Omit for data_only." })),
        hypotheses: Type.Optional(Type.Array(Type.Object({
          claim: Type.String({ minLength: 1, maxLength: 400 }),
          status: Type.Union([Type.Literal("untested"), Type.Literal("supported"), Type.Literal("refuted")]),
          evidence: Type.Optional(Type.Array(Type.String({ minLength: 1, maxLength: 240 }), { maxItems: 6 })),
        }), { maxItems: 12, description: "Research claims. Cite report, run or sample references for each tested claim." })),
        open_questions: Type.Optional(Type.Array(Type.String({ minLength: 1, maxLength: 400 }), { maxItems: 12 })),
        ...(preparation ? { evidence_id: Type.Optional(Type.String()) } : {}),
        analysis: Type.Optional(Type.String({
          description: "Findings, limitations and how they support or change the proposed training strategy.",
        })),
      }, { description: "Only to translate your proposed plan for review. Omit for evaluation or execution." })),
    }),
    executionMode: "sequential",
    async execute(id, input, signal) {
      if (!isRecord(input)) throw new Error("Expected a delegated task");
      signal?.throwIfAborted();
      if (parent) throw new Error("Another delegation is active");
      parent = id;
      saved = pending = binding = undefined;
      research = {};
      try {
        const draft = isRecord(input.draft) ? input.draft : undefined;
        const revision = options.revision();
        const { previous_plan, ...evidence } = preparation ? await options.evidence(signal, !!draft) : {};
        if (draft && evidence.status === "pending") return result(evidence);
        if (draft?.scope === "training") {
          if (preparation && (evidence.status !== "verified" || evidence.purpose === "evaluation_only" ||
              evidence.revision !== revision || !draft.evidence_id || draft.evidence_id !== evidence.evidence_id)) {
            return result({ ...evidence, action: "Obtain a verified training baseline and analyze the latest predictions before drafting." });
          }
          if (!draft.training_method || typeof draft.analysis !== "string" || !draft.analysis.trim()) {
            return result({ status: "needs_review", action: "Supply the method and your analysis." });
          }
        }
        if (draft) {
          for (const key of ["hypotheses", "open_questions"]) {
            if (draft[key] !== undefined) research[key] = draft[key];
          }
          const training = draft.scope === "training";
          binding = {
            training_method: training ? draft.training_method : undefined,
            route_evidence: training ? draft.analysis : undefined,
            ...(preparation ? { baseline_run_id: training ? evidence.baseline_run_id : undefined } : {}),
          };
        }
        const child = session ??= await open();
        signal?.throwIfAborted();
        const allowed = options.tools.map(t => t.name).filter(name => scope.active.has(name));
        const catalog = options.catalog;
        // Restricted scopes retain their original direct-read tools.
        if (catalog && scope.discovery) {
          child.setActiveToolsByName(catalog.reset([...allowed, "tool_search"]));
        } else {
          catalog?.reset([]);
          child.setActiveToolsByName(allowed);
        }
        const abort = () => { void child.abort(); };
        signal?.addEventListener("abort", abort, { once: true });
        try {
          await child.prompt(JSON.stringify({
            ...input, tool_discovery: catalog?.hint() || undefined, execution_context: scope.instructions, prior_evidence: evidence, previous_plan,
          }));
        } finally {
          signal?.removeEventListener("abort", abort);
        }
        signal?.throwIfAborted();
        if (saved || pending) return result(saved ?? pending!);
        const last = child.messages.findLast(message => message.role === "assistant");
        if (last?.role !== "assistant" || last.stopReason !== "stop") {
          throw new Error("Platform work interrupted. Verify existing receipts before retrying.");
        }
        const text = last.content.filter(block => block.type === "text").map(block => block.text).join("");
        const operator_note = redactSignedUrls(redact(storageLinkReferences(text), options.secrets));
        if (draft) return result({ status: "needs_review", concerns: operator_note });
        if (!preparation) return result({ operator_note });
        const current = await options.evidence(signal);
        return result(current.status === "verified" && current.evidence_id === evidence.evidence_id
          ? { status: "unchanged", prior_evidence: current, operator_note }
          : { ...current, operator_note });
      } finally {
        parent = "";
      }
    },
  };
  return { tool, dispose: () => session?.dispose() };
}
