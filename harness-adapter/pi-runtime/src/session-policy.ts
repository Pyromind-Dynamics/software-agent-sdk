import { realpathSync } from "node:fs";
import { basename, isAbsolute, resolve } from "node:path";
import type { AgentTool } from "@earendil-works/pi-agent-core";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import type { ExecutionCatalog } from "./context-system.js";
import type { ObservationRecorder } from "./observability/recorder.js";
import { isRecord } from "./protocol.js";
import { inside } from "./workspace-policy.js";
import { searchEnabledSkills } from "./retrieval-tools.js";

// Scheduler notifications can narrow the session grant, never add capabilities.
const readTools = ["read", "find", "grep", "get_storage_url", "product_versions"];
const workTools = [
  ...readTools, "inspect_inputs", "write", "edit", "terminal", "ask_user",
  "sdk_describe", "sdk_query", "get_project_assets", "record_plan_task",
];
const workflowTools = [
  ...workTools, "get_available_gpu", "validate_workflow_dsl", "submit_workflow",
  "subagent",
];
const evaluationTools = [
  ...workflowTools, "get_project_reward", "run_checkpoint_eval", "training_analysis",
];
const iterationTools = [...evaluationTools, "set_iteration_plan", "review_iteration_reward"];
const modelEvaluationTools = [...iterationTools, "df_submit_evaluation", "df_check_progress", "df_stop_task"];
const preparationTools = [
  ...workflowTools, "platform_agent", "set_preparation_plan", "review_reward_cases", "get_project_reward",
];

const repairTools = [
  ...readTools, "inspect_inputs", "ask_user", "write", "edit", "validate_workflow_dsl",
  "sdk_query", "sdk_describe", "get_project_assets",
];
const scopes = {
  plan_preflight: [...readTools, "plan_validate", "get_project_assets", "inspect_inputs", "sdk_query"],
  echomind_resource_repair: [...repairTools, "propose_runtime_resources"],
  echomind_debug_repair: [...repairTools, "graph_repair_proposal", "terminal"],
  // Report and preview links already open in the app. Only sign files on
  // ordinary turns, where users can explicitly request a download.
  report_handoff: readTools.filter(name => name !== "get_storage_url"),
  evaluation_failure: evaluationTools,
  preparation: preparationTools,
  dataset: [...workflowTools, "set_iteration_plan", "get_project_reward", "df_submit_pipeline", "df_check_progress", "df_stop_task"],
  train: iterationTools,
  init: modelEvaluationTools,
  eval: modelEvaluationTools,
};

function notificationScope(details: unknown): keyof typeof scopes | undefined {
  if (!isRecord(details)) return;
  switch (details.kind) {
    case "echomind_resource_repair":
    case "echomind_debug_repair":
    case "report_handoff":
    case "evaluation_failure": return details.kind;
    case "preparation_init":
    case "preparation_eval_failure":
    case "preparation_evidence":
    case "preparation_review": return "preparation";
    case "project_start":
    case "project_continue":
    case "workflow_run":
    case "data_preparation":
    case "evaluation":
      switch (details.stage_kind) {
        case "dataset":
        case "train":
        case "init":
        case "eval": return details.stage_kind;
      }
  }
}

export interface DelegationScope {
  visible: ReadonlySet<string>;
  instructions?: string;
  discovery?: boolean;
  active: ReadonlySet<string>;
  validate?: (name: string, input: Record<string, unknown>) => string | undefined;
}

export function capabilityCeiling(
  allowed: string[] | undefined, echomind = false, recorder?: ObservationRecorder,
  catalog: "legacy" | "shadow" | "focused" = "legacy",
  delegation?: DelegationScope,
  search?: ExecutionCatalog,
) {
  return (pi: ExtensionAPI) => {
    if (!allowed) return;
    const ceiling = new Set(allowed);
    search?.install(pi);
    let active = ceiling;
    let scope: keyof typeof scopes | undefined;
    const activate = (next?: keyof typeof scopes, trigger?: unknown) => {
      scope = next;
      active = scope ? new Set(scopes[scope].filter(name => ceiling.has(name))) : new Set(ceiling);
      const frozen = scope === "report_handoff" || scope === "echomind_resource_repair" ||
        scope === "echomind_debug_repair" || scope === "plan_preflight";
      if (echomind || catalog === "focused") {
        if (scope !== "plan_preflight") active.delete("plan_validate");
        if (frozen && active.has("product_versions") && ceiling.has("artifact_read")) {
          active.delete("product_versions");
          active.add("artifact_read");
        } else active.delete("artifact_read");
        // Scheduler starts already carry the approved plan. Single-receipt
        // lookups belong to explicit requests and matching callbacks.
        for (const [parent, child, relevant] of [
          ["sdk_query", "studio_task_status", !scope || trigger === "workflow_run" || trigger === "data_preparation"],
          ["run_checkpoint_eval", "eval_inspect", !scope || trigger === "evaluation" || scope === "evaluation_failure" ||
            (trigger === "workflow_run" && scope === "train")],
        ] as const) {
          if (relevant && active.has(parent) && ceiling.has(child)) active.add(child);
          else active.delete(child);
        }
      }
      if (delegation) {
        if (scope !== "report_handoff" && ceiling.has("platform_agent")) active.add("platform_agent");
        delegation.active = active;
        delegation.discovery = !frozen;
      }
      const available = pi.getAllTools().map(tool => tool.name).filter(name =>
        ceiling.has(name) && (!delegation || delegation.visible.has(name)));
      if (search && ceiling.has("tool_search") && active.has("get_project_assets") && !frozen) {
        active.add("tool_search");
      }
      const eligible = available.filter(name => active.has(name));
      const enabled = search && active.has("tool_search")
        ? search.reset(eligible)
        : eligible;
      if (search && !active.has("tool_search")) search.reset([]);
      pi.setActiveTools(enabled);
      return { available: available.length, enabled: enabled.length };
    };
    pi.on("session_start", () => { activate(); });
    pi.on("before_agent_start", event => {
      const external = echomind && event.messageType === "custom" &&
        (event.message.customType === "pyromind.external_task" || event.message.customType === "pyromind.recovery");
      const preview = (echomind || catalog === "focused") && ceiling.has("plan_validate") &&
        (ceiling.has("set_preparation_plan") || ceiling.has("platform_agent") || ceiling.has("set_iteration_plan")) &&
        event.messageType === "user" &&
        /(?:^|[。！？；\n])\s*(?:请|帮我|请帮我)?(?:仅|只|单独)?(?:预检|校验|验证)(?:一下|这份|当前|训练|准备|迭代|实验|项目|的|该|这个)*计划|^\s*(?:plan_validate\b|(?:only )?(?:validate|preflight) (?:the )?plan\b)/i.test(event.prompt ?? "") &&
        !/(?:然后|再|并|通过后).{0,8}(?:保存|启动|提交|执行)|(?:and|then) (?:save|start|submit)/i.test(event.prompt);
      const details = external ? event.message.details : undefined;
      if (delegation) delegation.instructions = isRecord(details) && typeof details.delegated_instructions === "string"
        ? details.delegated_instructions : undefined;
      const counts = activate(preview ? "plan_preflight" : notificationScope(details),
        isRecord(details) ? details.kind : undefined);
      if (echomind) recorder?.toolScope(scope ?? "conversation", counts, catalog);
      const hint = search?.hint();
      if (hint) return { systemPrompt: event.systemPrompt + "\n" + hint };
    });
    const validate = (name: string, input: Record<string, unknown>) => {
      if (name === "inspect_inputs" && input.analysis !== undefined &&
          (scope === "plan_preflight" || scope === "report_handoff" || scope === "echomind_resource_repair" ||
            scope === "echomind_debug_repair")) return "Only direct evidence reads in this scope.";
      if (search?.hidden(name)) return "Load the tool with tool_search first.";
      if (name === "sdk_query" && active.has("studio_task_status") &&
          input.operation === "get_task") return "Use studio_task_status with one bound task reference.";
      if (name === "run_checkpoint_eval" && active.has("eval_inspect") &&
          input.operation === "inspect") return "Use eval_inspect with one attempt_id or run_id.";
      // product_versions also has write operations. Only frozen evidence reads
      // belong in the handoff and proposal turns.
      if ((scope === "plan_preflight" || scope === "report_handoff" || scope === "echomind_resource_repair" ||
          scope === "echomind_debug_repair") && name === "product_versions" &&
          (!("action" in input) || input.action !== "read")) {
        return "Only product_versions(action=read) is available for frozen evidence.";
      }
      if (!active.has(name)) return ceiling.has(name)
        ? "Tool outside this stage. Use the supplied evidence and leave follow-up work to the scheduler."
        : "Tool is not enabled for this conversation";
    };
    if (delegation) delegation.validate = validate;
    pi.on("tool_call", event => {
      const reason = delegation && !delegation.visible.has(event.toolName)
        ? "Use platform_agent for platform operations."
        : validate(event.toolName, event.input);
      if (reason) return { block: true, reason };
    });
  };
}

export function restrictSkillReads(
  tool: AgentTool, workspace: string, resourceRoots: string[], allowedRoots: string[] | undefined,
  skillsDirectory?: string, options: { canonicalizeWorkspacePaths?: boolean; allowedSkillNames?: string[]; hideSkillCatalog?: boolean } = {},
): AgentTool {
  if (!allowedRoots || !["read", "grep", "find", "ls"].includes(tool.name)) return tool;
  const research = options.hideSkillCatalog;
  const parameters = research ? structuredClone(tool.parameters) : tool.parameters;
  if (research && "properties" in parameters && isRecord(parameters.properties) && isRecord(parameters.properties.path)) {
    parameters.properties.path.description = "A user input, knowledge/ or conversation path under public_data/." +
      (tool.name === "read" ? "" : " Defaults to public_data/.");
  }
  return { ...tool, parameters,
    execute: async (id, args: any, signal, update) => {
      if (typeof args.path === "string") {
        const raw: string = args.path.replaceAll("\\", "/");
        // Use the same relative alias spelling as SandboxReadMirror.resolveAlias.
        const path = isAbsolute(raw) ? raw : raw.split("/").filter(part => part && part !== ".").join("/");
        // Search the virtual catalog only. Never hand a broad root to the
        // underlying tool, and keep file reads subject to the normal policy.
        if (!research && tool.name !== "read" && skillsDirectory && path === ".agents/skills") {
          const root = realpathSync(skillsDirectory);
          if (resourceRoots.includes(root)) {
            return searchEnabledSkills(tool.name, args, root, allowedRoots, options.allowedSkillNames, signal);
          }
        }
        const remoteSkillsMarker = "/.agents/skills";
        const remoteSkillsAt = isAbsolute(path) && skillsDirectory
          ? path.lastIndexOf(`${remoteSkillsMarker}/`)
          : -1;
        const remoteSkillSuffix = isAbsolute(path) && skillsDirectory
          ? path === remoteSkillsMarker
            ? ""
            : remoteSkillsAt >= 0
              ? path.slice(remoteSkillsAt + remoteSkillsMarker.length + 1)
              : undefined
          : undefined;
        const candidate = remoteSkillSuffix !== undefined && skillsDirectory
          ? resolve(skillsDirectory, remoteSkillSuffix)
          : path.startsWith(".agents/skills/") && skillsDirectory
            ? resolve(skillsDirectory, path.slice(".agents/skills/".length))
            : path === ".agents/skills" && skillsDirectory ? skillsDirectory
            : isAbsolute(path) ? path : resolve(workspace, path);
        if (research && (resourceRoots.some(root => inside(candidate, root)) ||
            /(^|\/)\.agents\/skills(?:\/|$)/.test(path))) {
          throw new Error("Delegate platform documentation and execution to platform_agent.");
        }
        const canonicalizeWorkspacePaths = options.canonicalizeWorkspacePaths ?? true;
        if (!canonicalizeWorkspacePaths && !resourceRoots.some(root => inside(candidate, root))) {
          return tool.execute(id, args, signal, update);
        }
        let canonical: string;
        try {
          canonical = realpathSync(candidate);
        } catch {
          // Remote paths do not exist on the control host. The execution plane
          // owns their existence and scope checks.
          return tool.execute(id, args, signal, update);
        }
        if (resourceRoots.some(root => inside(canonical, root)) && !allowedRoots.some(root => inside(canonical, root))) {
          if (research) throw new Error("Skill is not available in this role.");
          const available = options.allowedSkillNames ?? allowedRoots.map(root => basename(root));
          throw new Error(`Skill is not enabled for this conversation. Available skills: ${available.join(", ") || "none"}.`);
        }
      }
      return tool.execute(id, args, signal, update);
    },
  };
}
