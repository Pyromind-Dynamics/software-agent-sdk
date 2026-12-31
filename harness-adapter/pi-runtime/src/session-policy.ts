import { realpathSync } from "node:fs";
import { basename, isAbsolute, resolve } from "node:path";
import type { AgentTool } from "@earendil-works/pi-agent-core";
import { getCurrentTools, getToolStateChanges, toToolDeclaration } from "@earendil-works/pi-ai";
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
const datasetTools = [...workflowTools, "get_project_reward", "label_studio_project"];
const preparationTools = [
  ...datasetTools, "set_preparation_plan", "review_reward_cases",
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
  dataset: [...datasetTools, "set_iteration_plan", "df_submit_pipeline", "df_check_progress", "df_stop_task"],
  train: [...evaluationTools, "set_iteration_plan", "review_iteration_reward"],
  init: [...evaluationTools, "df_submit_evaluation", "df_check_progress", "df_stop_task"],
  eval: [...evaluationTools, "df_submit_evaluation", "df_check_progress", "df_stop_task"],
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

export function isPlanPreflight(prompt: string) {
  return /(?:^|[。！？；\n])\s*(?:请|帮我|请帮我)?(?:仅|只|单独)?(?:预检|校验|验证)(?:一下|这份|当前|训练|准备|迭代|实验|项目|的|该|这个)*计划|^\s*(?:plan_validate\b|(?:only )?(?:validate|preflight) (?:the )?plan\b)/i.test(prompt) &&
    !/(?:然后|再|并|通过后).{0,8}(?:保存|启动|提交|执行)|(?:and|then) (?:save|start|submit)/i.test(prompt);
}

function frozenScope(scope?: keyof typeof scopes) {
  return scope === "report_handoff" || scope === "echomind_resource_repair" ||
    scope === "echomind_debug_repair" || scope === "plan_preflight";
}

export function capabilityCeiling(
  allowed: string[] | undefined, echomind = false, recorder?: ObservationRecorder,
  catalog: "legacy" | "shadow" | "focused" = "legacy",
  relayTool?: string,
  search?: ExecutionCatalog,
) {
  return (pi: ExtensionAPI) => {
    if (!allowed) return;
    const ceiling = new Set(allowed);
    search?.install(pi);
    let active = ceiling;
    let scope: keyof typeof scopes | undefined;
    const canPreview = (echomind || catalog === "focused") && ceiling.has("plan_validate") &&
      (ceiling.has("set_preparation_plan") || ceiling.has("set_iteration_plan"));
    let initialUser = false;
    let steered = false;
    const activate = (next?: keyof typeof scopes, trigger?: unknown, within?: Set<string>) => {
      scope = next;
      active = scope ? new Set(scopes[scope].filter(name => ceiling.has(name))) : new Set(ceiling);
      // A read-only delivery or restricted repair cannot transfer control
      // into an unrestricted turn. Normal execution can return its findings.
      if (relayTool && ceiling.has(relayTool) && !frozenScope(scope)) active.add(relayTool);
      if (echomind || catalog === "focused") {
        if (scope !== "plan_preflight") active.delete("plan_validate");
        if (frozenScope(scope) && active.has("product_versions") && ceiling.has("artifact_read")) {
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
      const available = pi.getAllTools().map(tool => tool.name).filter(name => ceiling.has(name));
      if (search && !frozenScope(scope) && ceiling.has("tool_search")) active.add("tool_search");
      if (within) active = new Set([...active].filter(name => within.has(name)));
      const eligible = available.filter(name => active.has(name));
      const enabled = search && active.has("tool_search") ? search.reset(eligible) : eligible;
      if (search && !active.has("tool_search")) search.reset([]);
      pi.setActiveTools(enabled);
      return { available: available.length, enabled: enabled.length };
    };
    pi.on("session_start", () => { activate(); });
    pi.on("before_agent_start", event => {
      const external = echomind && event.messageType === "custom" &&
        (event.message.customType === "pyromind.external_task" || event.message.customType === "pyromind.recovery");
      const details = external ? event.message.details : undefined;
      initialUser = event?.messageType === "user";
      steered = false;
      const preview = canPreview && (
        (event.messageType === "user" && isPlanPreflight(event.prompt ?? "")) ||
        (event.messageType === "custom" && ["pyromind.handoff", "pyromind.recovery"].includes(event.message.customType) &&
          isRecord(event.message.details) && event.message.details.plan_preflight === true)
      );
      const counts = activate(preview ? "plan_preflight" : notificationScope(details),
        isRecord(details) ? details.kind : undefined);
      if (echomind) recorder?.toolScope(scope ?? "conversation", counts, catalog);
      const hint = search?.hint();
      if (hint) return { systemPrompt: event.systemPrompt + "\n" + hint };
    });
    // Steer and follow-up messages arrive without another before_agent_start.
    // Drop temporary definitions without widening the current scheduler grant.
    if (echomind) pi.on("message_start", ({ message }) => {
      if (message.role !== "user") return;
      if (initialUser) { initialUser = false; return; }
      steered = true;
      const prompt = typeof message.content === "string" ? message.content :
        message.content.map(b => b.type === "text" ? b.text : "").join("\n");
      if (canPreview && isPlanPreflight(prompt)) {
        const counts = activate("plan_preflight", undefined, scope ? active : undefined);
        recorder?.toolScope("plan_preflight", counts, catalog);
      } else if (search && active.has("tool_search")) {
        const names = pi.getAllTools().map(t => t.name).filter(name => active.has(name));
        pi.setActiveTools(search.reset(names));
      }
    });
    // Pi declares tools just before delivering queued messages. Mirror a change
    // made at message_start on this request only, before the SDK catches up.
    if (echomind) pi.on("context_with_system", ({ messages }) => {
      if (!steered) return;
      const names = new Set(pi.getActiveTools());
      const tools = pi.getAllTools().filter(t => names.has(t.name)).map(toToolDeclaration);
      const delta = getToolStateChanges(getCurrentTools(messages), tools);
      if (!delta.toolsAdded.length && !delta.toolsRemoved.length) return;
      const projected = messages.slice();
      const index = messages.findLastIndex(m => m.role === "user");
      projected.splice(index < 0 ? messages.length : index, 0,
        { role: "system", content: "", timestamp: 0, ...delta });
      return { messages: projected };
    });
    pi.on("tool_call", event => {
      if (event.toolName === "inspect_inputs" && event.input?.analysis !== undefined &&
          frozenScope(scope)) return { block: true, reason: "Only direct evidence reads in this scope." };
      if (search?.hidden(event.toolName)) return { block: true, reason: "Load the tool with tool_search first." };
      if (event.toolName === "sdk_query" && active.has("studio_task_status") &&
          event.input.operation === "get_task") return { block: true, reason: "Use studio_task_status with one bound task reference." };
      if (event.toolName === "run_checkpoint_eval" && active.has("eval_inspect") &&
          event.input.operation === "inspect") return { block: true, reason: "Use eval_inspect with one attempt_id or run_id." };
      // product_versions also has write operations. Only frozen evidence reads
      // belong in the handoff and proposal turns.
      if (frozenScope(scope) && event.toolName === "product_versions" &&
          (!("action" in event.input) || event.input.action !== "read")) {
        return { block: true, reason: "Only product_versions(action=read) is available for frozen evidence." };
      }
      if (!active.has(event.toolName)) return {
        block: true,
        reason: ceiling.has(event.toolName)
          ? "Tool outside this stage. Use the supplied evidence and leave follow-up work to the scheduler."
          : "Tool is not enabled for this conversation",
      };
    });
  };
}

function sandboxEntryReadFailed(error: unknown, path: string): boolean {
  if (!(error instanceof Error)) return false;
  if ("code" in error) return error.code === "ENOENT";
  const prefix = "sandbox read failed (1): ";
  if (!error.message.startsWith(prefix)) return false;
  const target = error.message.slice(prefix.length);
  return target === path || (!isAbsolute(path) && target.replace(/^\/workspace\/\.pyromind-agent\/[^/]+\//, "") === path);
}

export function restrictSkillReads(
  tool: AgentTool, workspace: string, resourceRoots: string[], allowedRoots: string[] | undefined,
  skillsDirectory?: string, options: { canonicalizeWorkspacePaths?: boolean; allowedSkillNames?: string[] } = {},
): AgentTool {
  if (!allowedRoots || !["read", "grep", "find", "ls"].includes(tool.name)) return tool;
  const available = options.allowedSkillNames ?? allowedRoots.map(root => basename(root));
  const entryPath = (name: string): string | undefined => {
    const index = available.indexOf(name);
    const root = allowedRoots[index];
    if (!skillsDirectory || !root || index !== available.lastIndexOf(name) || !/^[\w-][\w.-]*$/.test(name)) return;
    if (!resourceRoots.some(parent => inside(root, parent))) return;
    try {
      if (realpathSync(resolve(skillsDirectory, name, "SKILL.md")) === resolve(root, "SKILL.md")) {
        return `.agents/skills/${name}/SKILL.md`;
      }
    } catch {
      return;
    }
  };
  const guarded: AgentTool = { ...tool, execute: async (id, args: any, signal, update) => {
    if (typeof args.path === "string") {
      const raw: string = args.path.replaceAll("\\", "/");
      // Use the same relative alias spelling as SandboxReadMirror.resolveAlias.
      const path = isAbsolute(raw) ? raw : raw.split("/").filter(part => part && part !== ".").join("/");
      // Search the virtual catalog only. Never hand a broad root to the
      // underlying tool, and keep file reads subject to the normal policy.
      if (tool.name !== "read" && skillsDirectory && path === ".agents/skills") {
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
        const paths = available.map(entryPath).filter(Boolean);
        const hint = paths.length ? ` Read paths: ${paths.join(", ")}.` : "";
        throw new Error(`Skill is not enabled for this conversation. Available skills: ${available.join(", ") || "none"}.${hint}`);
      }
    }
    return tool.execute(id, args, signal, update);
  } };
  if (!skillsDirectory || tool.name !== "read" || options.canonicalizeWorkspacePaths !== false) return guarded;
  return { ...guarded, execute: async (id, args: any, signal, update) => {
    try {
      return await guarded.execute(id, args, signal, update);
    } catch (error) {
      const path = args.path;
      if (signal?.aborted || typeof path !== "string" || !sandboxEntryReadFailed(error, path)) throw error;
      const name = /^(?:\/workspace\/\.agents\/skills\/)?([^/]+)\/SKILL\.md$/.exec(path)?.[1];
      const alias = name && entryPath(name);
      if (!alias) throw error;
      return guarded.execute(id, { ...args, path: alias }, signal, update);
    }
  } };
}
