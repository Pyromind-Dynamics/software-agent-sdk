import { Agent, type AgentEvent, type AgentTool } from "@earendil-works/pi-agent-core";
import { Type } from "typebox";
import type { createPiModelRuntime } from "./pi-model.js";
import { isRecord, type JsonObject } from "./protocol.js";
import { redactSignedUrls } from "./subagent-display.js";
import { redact } from "./observability/recorder.js";

export const researchTools = new Set([
  "read", "find", "grep", "inspect_inputs", "write", "edit", "terminal", "ask_user",
  "platform_agent", "prepare_experiment", "plan_validate", "tool_search", "review_reward_cases", "get_storage_url",
]);

const inspectionTools = new Set(["read", "find", "grep", "sdk_describe", "sdk_query", "get_available_gpu"]);
const evaluationTools = new Set([
  ...inspectionTools, "write", "edit", "terminal", "validate_workflow_dsl", "run_checkpoint_eval",
]);
const planningTools = new Set(["read", "find", "grep", "set_preparation_plan"]);
const references = Type.Optional(Type.Array(Type.String(), {
  description: "Conversation files containing design notes, inputs or code.",
}));

type ToolEvent = Extract<AgentEvent, { type: "tool_execution_start" | "tool_execution_end" }>;
type PreparationOptions = Awaited<ReturnType<typeof createPiModelRuntime>> & {
  tools: AgentTool[];
  instructions: string;
  skills: string[];
  secrets: string[];
  evidence: (signal?: AbortSignal, includeDraft?: boolean) => Promise<JsonObject>;
  revision: () => number | undefined;
  onToolEvent?: (event: ToolEvent) => void;
};

function result(details: JsonObject) {
  return { details, content: [{ type: "text" as const, text: JSON.stringify(details) }] };
}

// Use a fresh, in-memory Pi agent for each delegation. The parent owns the
// conversation, approval, task identity, model credentials and cancellation.
export function preparationTools(options: PreparationOptions): AgentTool[] {
  const { model, modelRuntime } = options;
  const run = async (planning: boolean, id: string, args: unknown, signal?: AbortSignal) => {
    if (!isRecord(args)) throw new Error("Expected a task object");
    signal?.throwIfAborted();
    const revision = options.revision();
    const { previous_draft, ...evidence } = await options.evidence(signal, planning);
    const inspect = !planning && args.operation === "inspect";
    const training = planning && args.scope !== "data_only";
    if ((!planning && !inspect || training) && evidence.status === "pending") return result(evidence);
    if (!planning && args.operation === "score" &&
        (evidence.status !== "verified" || evidence.reward_approval_id)) return result(evidence);
    if (!planning && args.operation === "baseline" && evidence.status === "verified") {
      return result(evidence);
    }
    if (training && (evidence.status !== "verified" || evidence.revision !== revision ||
        !args.evidence_id || args.evidence_id !== evidence.evidence_id ||
        typeof args.analysis !== "string" || !args.analysis.trim())) {
      return result({ ...evidence, action: evidence.status === "verified"
        ? "Analyze the latest predictions, metrics and failures yourself. Supply evidence_id and your analysis."
        : "Missing baseline. Obtain authorized evaluation evidence via platform_agent before designing training." });
    }

    if (training && !args.training_method) {
      return result({ status: "needs_review", action: "Choose the training method based on your findings." });
    }
    let saved: JsonObject | undefined;
    const permitted = planning ? planningTools : inspect ? inspectionTools : evaluationTools;
    const tools = options.tools.filter(tool => permitted.has(tool.name)).map((tool): AgentTool => ({
      ...tool,
      async execute(callId, input, abort, update) {
        abort?.throwIfAborted();
        if (!isRecord(input)) throw new Error("Expected tool arguments");
        let argsForTool: unknown = input;
        if (tool.name === "set_preparation_plan") {
          // Only the main model can supply the interpretation. The translator
          // cannot swap the baseline, self-approve, or submit a training job.
          argsForTool = {
            ...input,
            training_method: training ? args.training_method : undefined,
            baseline_run_id: training ? evidence.baseline_run_id : undefined,
            route_evidence: training ? args.analysis : undefined,
          };
        }
        const response = await tool.execute(id + ":" + callId, argsForTool, abort, update);
        if (tool.name === "set_preparation_plan" && response.details?.approval_required === true) {
          saved = response.details;
        }
        return response;
      },
    }));
    const instructions = planning
      ? "Review the proposed experiment against the evidence, target, constraints and evaluation design. " +
        "Flag material contradictions, leakage or gaps that could change the decision. Return these to the researcher " +
        "instead of saving an unsound draft. Respect its reasoned response. Otherwise translate its proposal " +
        "faithfully via set_preparation_plan for UI review. Never choose a new strategy. " +
        "The researcher supplies method, baseline and rationale automatically. data_only cannot include training."
      : "Perform only the delegated, authorized baseline inference, scoring or inspection. " +
        "Use the existing receipt before submitting. Never train, create a project, plan training or approve Reward. " +
        "For training baselines use purpose training_plan. Preserve the per-example predictions and report. " +
        "Return concise observations and receipt or pending task IDs. The researcher interprets results. " +
        "For inspection use read-only operations. Never repeat an uncertain submission.";
    const agent = new Agent({
      initialState: { model, tools, systemPrompt: [
        instructions, options.instructions,
        "Read the relevant skill sections as needed. Available files: " + options.skills.join(", "),
      ].join("\n") },
      streamFn: modelRuntime.streamSimple.bind(modelRuntime),
      toolExecution: "sequential",
      beforeToolCall: async () => saved ? { block: true, terminate: true, reason: "Draft saved" } : undefined,
      afterToolCall: async ({ result }) => result.details?.resultCategory === "failure" ? { isError: true } : undefined,
      finishTurn: async () => saved ? { action: "end" } : undefined,
    });
    // Forward tool observations to the product ledger, not the main transcript.
    // In particular, Init imports must see the actual server-issued validation.
    agent.subscribe(event => {
      if (event.type === "tool_execution_start" || event.type === "tool_execution_end") {
        options.onToolEvent?.({ ...event, toolCallId: id + ":" + event.toolCallId });
      }
    });
    const abort = () => agent.abort();
    signal?.throwIfAborted();
    signal?.addEventListener("abort", abort, { once: true });
    try {
      await agent.prompt(JSON.stringify({ ...args, verified_evidence: evidence, previous_draft }));
      signal?.throwIfAborted();
      if (saved) return result(saved);
      const last = agent.state.messages.findLast(message => message.role === "assistant");
      if (last?.role !== "assistant" || last.stopReason === "error" || last.stopReason === "aborted") {
        throw new Error("Delegation interrupted. Verify receipts before retrying.");
      }
      const text = last.content.filter(block => block.type === "text").map(block => block.text).join("");
      const summary = redactSignedUrls(redact(text, options.secrets)).slice(0, 2800);
      if (planning) return result({ status: "needs_review", concerns: summary });
      return result({ ...await options.evidence(signal), operator_note: summary });
    } finally {
      signal?.removeEventListener("abort", abort);
    }
  };
  return [
    {
      name: "platform_agent", label: "Baseline evaluation",
      description: "Delegate authorized base model evaluation, scoring or inspection. Specify the model, data, protocol and expected evidence. Analyze the returned results yourself.",
      parameters: Type.Object({
        operation: Type.Union([Type.Literal("baseline"), Type.Literal("score"), Type.Literal("inspect")]),
        task: Type.String({ minLength: 1 }), references,
      }),
      executionMode: "sequential",
      execute: (id, args, signal) => run(false, id, args, signal),
    },
    {
      name: "prepare_experiment", label: "Prepare experiment",
      description: "Review and translate your technical proposal into a draft for UI confirmation. For training supply your analysis of verified baseline evidence. Does not launch work.",
      parameters: Type.Object({
        proposal: Type.String({ minLength: 1 }), references,
        scope: Type.Optional(Type.Union([Type.Literal("training"), Type.Literal("data_only")])),
        training_method: Type.Optional(Type.Union([
          Type.Literal("sft"), Type.Literal("rule_rl"), Type.Literal("rubric_rl"),
        ], { description: "Your selected training method. Omit for data_only." })),
        evidence_id: Type.Optional(Type.String()),
        analysis: Type.Optional(Type.String({ description: "Findings, limitations and how they support or change the proposed training strategy." })),
      }),
      executionMode: "sequential",
      execute: (id, args, signal) => run(true, id, args, signal),
    },
  ];
}
