import { isRecord } from "../protocol.js";

const stages = {
  init: "Init",
  dataset: "Dataset",
  train: "Train",
  eval: "Eval",
  preparation: "Preparation",
  project: "Project",
  plan: "Plan",
  reward: "Reward",
  chat: "Chat",
  stage: "Experiment",
} as const;

export type Stage = keyof typeof stages;

// Accept only workflow names from the scheduler catalog, never task titles.
export function workflowName(value: unknown): string | undefined {
  return typeof value === "string" && [
    "Init · Baseline Evaluation", "Dataset · Data Preparation",
    "Train · Training Workflow", "Eval · Evaluation Workflow",
    "Plan · Training Plan", "Preparation · Task Setup", "Reward · Reward Design",
    "Project · Project Workflow",
  ].includes(value) ? value : undefined;
}

export function knownStage(value: unknown): value is Stage {
  return typeof value === "string" && Object.hasOwn(stages, value);
}
export type EchoMindLabel = { name: string; stage_kind: Stage };

function label(stage: Stage, action: string): EchoMindLabel {
  return { name: `${stages[stage]} · ${action}`, stage_kind: stage };
}

// Stage IDs and task titles are authored by the model. Only catalog values go into a trace name.
function catalogStage(kind: unknown): Stage | undefined {
  switch (kind) {
    case "init": case "dataset": case "train": case "eval": return kind;
  }
}

export function reportLabel(role: unknown, stageId: unknown): EchoMindLabel {
  switch (role) {
    case "baseline_analysis": return label("init", "Baseline Report");
    case "dataset_analysis": return label("dataset", "Data Quality Report");
    case "train_analysis": return label("train", "Training Report");
    case "evaluation_analysis": return label("eval", "Evaluation Report");
    case "checkpoint_summary": return label("eval", "Checkpoint Comparison");
    default: return label(catalogStage(stageId) ?? "stage", "Stage Report");
  }
}

export function turnLabel(
  profile: "manager" | "chat", details: unknown, recovery = false, parentStage?: string,
): EchoMindLabel {
  if (profile === "chat") return label("chat", "Reply");
  if (!isRecord(details)) {
    const stage = knownStage(parentStage) ? parentStage : undefined;
    return label(stage ?? "project", "Main Conversation");
  }
  const stage = catalogStage(details.stage_kind);
  if (recovery) return label(stage ?? "project", "Resume Interrupted Turn");
  switch (details.kind) {
    case "preparation_init": return label("init", "Start Baseline Evaluation");
    case "preparation_eval_failure": return label("init", "Baseline Evaluation Failure");
    case "preparation_evidence": return label("init", "Baseline Analysis");
    case "preparation_review": return label("preparation", "Plan Review");
    case "project_start": return label(stage ?? "project", "Start Task");
    case "project_continue": return label(stage ?? "project", "Continue Task");
    case "report_handoff": return label(stage ?? "project", "Report Interpretation");
    case "evaluation_failure": return label("eval", "Evaluation Failure");
    case "requirement": return label(stage ?? "project", "Process Requirements");
    case "echomind_debug_repair": return label("project", "Debug Repair");
    case "echomind_resource_repair": return label("project", "Resource Repair");
  }
  const task = stage ?? (details.kind === "data_preparation" ? "dataset"
    : details.kind === "evaluation" ? "eval" : "project");
  switch (details.status) {
    case "failed": return label(task, "Failure Callback");
    case "terminated": case "stopped": return label(task, "Termination Callback");
    case "succeeded": return label(task, "Completion Callback");
    default: return label(task, "Task Notification");
  }
}

// Keep observation names bounded. Paths, code, task IDs and titles belong to
// the existing redacted evidence, never in a name or a grouping dimension.
const sdkActions = new Map<string, string>([
  ["context", "Load Task Context"], ["get_node_info", "Inspect Workflow Nodes"],
  ["get_task", "Check Platform Task"], ["studio_task_status", "Check Training Status"],
  ["list_jobs", "Reconcile Submitted Jobs"], ["list_tasks_by_out_id", "Resolve Submission"],
  ["inspect_workflow_task", "Diagnose Workflow"], ["get_node_output", "Read Node Results"],
  ["list_models", "List Available Models"], ["get_workflow", "Load Workflow"],
]);

const actions = new Map<string, string>([
  ["sdk_describe", "Inspect SDK Contract"],
  ["get_project_assets", "Inspect Project Assets"], ["get_storage_url", "Resolve Artifact Link"],
  ["product_versions", "Inspect Artifact Versions"],
  ["submit_workflow", "Submit Workflow"], ["inspect_workflow_task", "Diagnose Workflow"],
  ["find", "Locate Files"], ["grep", "Search Project Files"], ["ls", "List Files"],
  ["write", "Write Artifact"], ["edit", "Update Artifact"], ["read", "Read Evidence"],
  ["subagent", "Delegate Task"], ["ask_user", "Request User Decision"],
  ["df_check_progress", "Check Pipeline Status"], ["df_stop_task", "Stop Pipeline"],
  ["read_evidence", "Read Report Evidence"], ["submit_report", "Submit Report"],
  ["read_artifact", "Read Report Artifact"], ["submit_analysis", "Submit Analysis"],
  ["queue_echomind_requirement", "Forward User Request"],
  ["propose_runtime_resources", "Propose Resources"], ["graph_repair_proposal", "Propose Workflow Repair"],
]);

// Fixed labels only. User-selected paths and search terms stay out of span names.
const guidance = new Map([
  ["model-evaluation-preparation/SKILL.md", "Load Evaluation Preparation Guide"],
  ["model-evaluation-preparation/workflow-nodes.json", "Read Workflow Node Catalog"],
  ["training-resource-config/SKILL.md", "Load Training Resource Guide"],
  ["training-resource-config/references/decision-rules.md", "Read Resource Selection Rules"],
  ["inference-evaluation/references/rubric-authoring.md", "Read Scoring Rules"],
  ["inference-evaluation/references/input-contract.md", "Read Evaluation Input Contract"],
  ["generate-workflow-dsl/references/workflow-contracts.md", "Read Workflow Contracts"],
  ["generate-workflow-dsl/references/data-routing.md", "Read Dataset Routing Rules"],
  ["avi-baseline-evaluation/SKILL.md", "Load Baseline Evaluation Guide"],
  ["data-processing/SKILL.md", "Load Data Processing Guide"],
]);
const rewardGuidance = new Set([
  "model-evaluation-preparation/references/reward-review.md",
  "model-evaluation-preparation/references/reward-freeze.md",
  "model-evaluation-preparation/scripts/review_cards.py",
  "inference-evaluation/references/reward-interface.md",
  "inference-evaluation/references/reward-rescoring.md",
  "inference-evaluation/references/visual-judge.md",
  "inference-evaluation/references/visual_reward.py",
]);
const nodeReferences = new Map([
  ["TrainingConfigBuilderNode", "Read Training Configuration Schema"],
  ["LoraConfigBuilderNode", "Read LoRA Configuration Schema"],
  ["ModelConfigBuilderNode", "Read Model Configuration Schema"],
  ["AccelerateConfigBuilderNode", "Read Accelerator Configuration Schema"],
]);

function terminalLabel(stage: Stage, command: string): EchoMindLabel {
  // Inspect a bounded prefix and tail for known helper calls, not free-form titles.
  const source = command.length > 16384 ? command.slice(0, 8192) + "\n" + command.slice(-8192) : command;
  if (/\bsubmit_prediction_init\s*\(/.test(source)) return label("init", "Submit Platform Workflow");
  const target = /\bstage_iteration_score\b|\bbaseline_score\b/.test(source) ? "reward"
    : /\b(?:submit_init|stage_init)\.py\b|\bprepare-init\.json\b|\bstage_prediction_init\b|\bPYROMIND_PREPARATION_CONVERSATION_ID\b|\/init\//.test(source) ? "init" : stage;
  if (/\.studio\.(?:create|submit)\w*\s*\(|\bsubmit_(?:validated_)?workflow\s*\(/.test(source)) return label(target, "Submit Platform Workflow");
  if (/\b(?:run|python3?)\s+(?:\S*\/)?submit_init\.py\b/.test(source)) return label("init", "Submit Platform Workflow");
  if (/\b(?:stage_evaluation|stage_prediction_init|stage_iteration_score)\s*\(/.test(source))
    return label(target === "preparation" ? "init" : target, "Build Evaluation Workflow");
  if (/\binspect_training_model\s*\(/.test(source)) return label("train", "Inspect Base Model Weights");
  if (/\b(?:score_\w+\.py)\s*<<|\bdef (?:score_predictions|score_detection)\(/.test(source)) return label("eval", "Prepare Scoring Program");
  if (/\bworkflow_canvas\/workflow\.py\s*<<|\b(?:write_text|write_bytes)\(.+workflow/.test(source)) return label(stage, "Build Workflow");
  if (/\b(?:preview_training_manifests|preview_jsonl_schemas)\s*\(|\bplatform\.dataset_scan\b.*--preview\b/s.test(source))
    return label("dataset", "Preview Dataset Manifests");
  if (/\b(?:audit_image_splits|check_split_overlap|verify_training_splits)\b|\baudit_\w+\.py\b/.test(source) ||
      /\bplatform\.dataset_scan\b.*--validation\b/s.test(source)) return label("dataset", "Audit Data Splits");
  if (/\b(?:studio_reward|score_case|calibration_review|rubric_work)\b/.test(source)) return label("reward", "Calibrate Scoring Rules");
  if (/\b(?:predictions\.jsonl|metrics\.json|atif_manifest\.json|report\.json)\b/.test(source))
    return label(target === "preparation" ? "init" : target, "Inspect Inference Results");
  if (/\bworkflowPLAN\.json\b/.test(source)) return label("plan", "Read Task Ledger");
  if (/\b(?:checkpoint[-_]|adapter_config\.json|adapter_model\.safetensors)/.test(source)) return label("train", "Verify Model Checkpoints");
  if (/\/workspace\/models\/|\bmodel_type\b/.test(source)) return label(stage, "Inspect Model Configuration");
  if (/\b(?:train|validation|test)\S*\.jsonl\b|\/workspace\/datasets\//.test(source))
    return label("dataset", /\b(?:write_text|write_bytes|json\.dump)\s*\(/.test(source) ? "Prepare Dataset Files" : "Inspect Samples and Labels");
  if (/(?:^|\s)(?:sed|rg|cat|head|tail|grep) .*(?:\.mdx?|knowledge\/|skills\/)/m.test(source)) return label(stage, "Read Workflow Guidance");
  if (/\.studio\.(?:get_task|get_node_output)\s*\(/.test(source)) return label(target, "Inspect Platform Results");
  return label(target, "Run Workspace Command");
}

export function toolLabel(stage: Stage, name: string, raw: unknown): EchoMindLabel {
  const args = isRecord(raw) ? raw : {};
  const op = typeof args.operation === "string" ? args.operation : "";
  const path = typeof args.path === "string" ? args.path : "";
  switch (name) {
    case "sdk_query":
      if (op === "checkpoint_status") return label("eval", "Check Checkpoint Progress");
      if (op === "iteration_baseline") return label("reward", "Check Baseline Binding");
      return label(op === "studio_task_status" ? "train" : stage, sdkActions.get(op) ?? "Query Platform");
    case "set_preparation_plan": return label("plan", "Save Training Plan");
    case "set_iteration_plan": return label("plan", "Save Iteration Plan");
    case "plan_validate": return label("plan", "Validate Plan");
    case "record_plan_task":
      switch (args.business_status) {
        case "pending": return label("plan", "Record Pending Task");
        case "blocked": return label(stage, "Record Task Blocker");
        case "completed": return label(stage, "Record Task Completion");
        case "in_progress": return label(stage, "Record Task Execution");
        case "preparing": return label(stage, "Prepare Task");
        case "waiting_platform": return label(stage, "Register Platform Task");
        case "succeeded": return label(stage, "Register Task Results");
        case "failed": return label(stage, "Record Task Failure");
        case "needs_input": return label(stage, "Request Task Review");
        default: return label(stage, "Update Task Progress");
      }
    case "terminal": return terminalLabel(stage, typeof args.command === "string" ? args.command : "");
    case "validate_workflow_dsl":
      return label(typeof args.dsl_path === "string" && args.dsl_path.includes("/init/") ? "init" : stage, "Validate Workflow");
    case "get_available_gpu":
      return label(args.purpose === "evaluation" || args.purpose === "eval" ? "eval" : stage, "Check GPU Availability");
    case "inspect_inputs": {
      const files = Array.isArray(args.files) ? args.files : [];
      if (files.length && files.every(f => isRecord(f) && typeof f.path === "string" && f.path.includes("skills/")))
        return label(stage, "Read Task Guidance");
      return label(stage === "preparation" ? "dataset" : stage, "Validate Input Files");
    }
    case "get_project_reward": return label("reward", "Inspect Approved Rules");
    case "review_reward_cases": return label("reward", "Review Scored Examples");
    case "review_iteration_reward": case "review_iteration_reward_cases": return label("reward", "Review Iteration Examples");
    case "training_analysis":
      switch (op) {
        case "artifacts": return label("train", "Inspect Training Artifacts");
        case "probe": return label("train", "Discover Training Metrics");
        case "analyze": return label("train", "Analyze Training Metrics");
        case "report": return label("train", "Prepare Metrics Report");
        default: return label("train", "Inspect Training Metrics");
      }
    case "eval_inspect": return label("eval", "Inspect Evaluation Results");
    case "run_checkpoint_eval":
      switch (op) {
        case "watch": return label("eval", "Register Checkpoint Watch");
        case "retry": return label("eval", "Retry Checkpoint Evaluation");
        case "inspect": return label("eval", "Inspect Checkpoint Evaluation");
        default: return label("eval", "Submit Checkpoint Evaluation");
      }
    case "df_submit_pipeline": return label("dataset", "Submit Data Pipeline");
    case "df_submit_evaluation": return label(stage === "init" ? "init" : "eval", "Submit Evaluation");
    case "ask_user":
      if (Array.isArray(args.questions) && args.questions.some(q => isRecord(q) && typeof q.id === "string" && /(?:^|_)base_model(?:$|_)/.test(q.id)))
        return label("preparation", "Select Base Model");
      break;
    case "grep": case "find": case "ls":
      if (/(?:^|\/)\.agents\/skills(?:\/|$)/.test(path))
        return label(stage, name === "grep" ? "Search Skill Guides" : name === "ls" ? "List Skill Files" : "Locate Skill Files");
      if (/(?:^|\/)knowledge\/nodes(?:\/|$)/.test(path)) return label(stage, "Discover Workflow Nodes");
      break;
    case "read": {
      const skill = /(?:^|\/)\.agents\/skills\/(.+)$/.exec(path);
      if (skill && rewardGuidance.has(skill[1])) return label("reward", "Load Scoring Guidance");
      const guide = skill && guidance.get(skill[1]);
      if (guide) return label(stage, guide);
      const node = /(?:^|\/)knowledge\/nodes\/([^/]+)\//.exec(path);
      if (node) return label(stage, nodeReferences.get(node[1]) ?? "Read Workflow Node Schema");
      if (path.endsWith("knowledge/sdk/agent-operations.mdx")) return label(stage, "Read SDK Operations");
      if (path.includes("/init/")) {
        if (path.endsWith("/evaluation_config.json")) return label("init", "Read Inference Configuration");
        if (path.endsWith("/dataset_config.json")) return label("init", "Read Input Mapping");
        if (path.endsWith("/predictions.jsonl")) return label("init", "Inspect Baseline Predictions");
        if (path.endsWith("/report.json")) return label("init", "Read Baseline Report");
      }
      if (/\/SKILL\.md$/.test(path)) {
        if (path.includes("/inference-evaluation/")) return label(stage === "preparation" ? "init" : stage, "Load Evaluation Guidance");
        if (path.includes("/training-analysis/")) return label("train", "Load Training Analysis Guidance");
        if (path.includes("/generate-workflow-dsl/")) return label(stage, "Load Workflow Schema");
        if (path.includes("/workflow-execution/")) return label(stage, "Load Submission Guidance");
        return label(stage, "Load Task Guidance");
      }
      if (/\.mdx?$/.test(path)) return label(stage, "Read Reference");
      if (/comparison-.*\.json$/.test(path)) return label("eval", "Read Checkpoint Comparison");
      if (/report\.json$/.test(path)) return label(stage, "Read Experiment Results");
      break;
    }
    case "write": case "edit":
      if (path.endsWith("/reward.py")) return label("reward", "Prepare Scoring Function");
      if (path.endsWith("/workflow.py")) return label(stage, "Build Workflow");
      if (path.includes("/init/")) return label("init", "Prepare Baseline Inputs");
      if (path.includes("/rubric_work/")) return label("reward", "Prepare Review Evidence");
      break;
  }
  return label(stage, actions.get(name) ?? "Run Project Tool");
}

export function generationLabel(stage: Stage, content: unknown, reason?: string): EchoMindLabel {
  if (reason === "error" || reason === "aborted") return label(stage, reason === "error" ? "Model Request Failure" : "Model Request Cancelled");
  const calls = Array.isArray(content) ? content.filter(c => isRecord(c) && c.type === "toolCall" && typeof c.name === "string") : [];
  if (calls.length === 0) return label(stage, "Compose Response");
  const decisions = calls.map(call => toolLabel(stage, call.name, call.arguments));
  const first = decisions[0]!;
  if (decisions.some(d => d.name !== first.name)) return label(stage, "Plan Multiple Actions");
  return { ...first, name: first.name + " Decision" };
}

export function stageName(stage: Stage, action: string) {
  return label(stage, action).name;
}

// Preserve the host's useful counters on the actual tool, without another
// wall-clock span. Never copy raw tool details or provider errors to metadata.
export function workflowToolMetrics(name: string, input: unknown, details: unknown, text: string, failed: boolean) {
  const args = isRecord(input) ? input : {};
  const data = isRecord(details) ? details : {};
  const fields: Record<string, boolean | string | number> = {};
  const count = (key: string, n: unknown) => {
    if (typeof n === "number" && Number.isSafeInteger(n) && n >= 0) fields[key] = n;
  };
  if (name === "terminal") {
    count("exit_code", data.exitCode);
    const phases = /^Workflow submission: (training_data_validation|inference_storage_validation|platform_create) (completed in|failed after) ([0-9]{1,6}\.[0-9])s$/gm;
    for (const match of text.slice(0, 32768).matchAll(phases)) {
      fields[match[1]+"_ms"] = Math.round(Number(match[3]) * 1000);
      if (match[2] === "failed after") fields.failed_phase = match[1];
    }
  } else if (name === "ask_user" && Array.isArray(args.questions)) {
    fields.question_count = args.questions.length;
    fields.option_count = args.questions.reduce((n,q) => n + (isRecord(q) && Array.isArray(q.options) ? q.options.length : 0), 0);
    fields.answered = isRecord(data.user_input) && data.user_input.status === "answered";
  } else if (name === "set_preparation_plan" || name === "set_iteration_plan") {
    if (isRecord(args.plan)) {
      if (Array.isArray(args.plan.tasks)) fields.task_count = args.plan.tasks.length;
      if (Array.isArray(args.plan.stages)) fields.stage_count = args.plan.stages.length;
    }
    count("revision", data.revision);
    if (typeof data.approval_required === "boolean") fields.approval_required = data.approval_required;
  } else if (name === "validate_workflow_dsl") {
    if (Array.isArray(data.errors)) fields.error_count = data.errors.length;
    if (Array.isArray(data.warnings)) fields.warning_count = data.warnings.length;
    if (typeof data.valid === "boolean") fields.valid = data.valid;
  } else if (name === "run_checkpoint_eval" && args.operation === "watch") {
    count("gpu_count", args.gpu_count);
    fields.managed = data.managed === true;
  } else if (name === "get_available_gpu") {
    count("probe_count", data.gpu_probes);
    if (typeof args.wait_for_available === "boolean") fields.wait_for_available = args.wait_for_available;
  } else if (name === "record_plan_task") {
    fields.write_verified = !failed;
    if (Array.isArray(args.evidence_paths)) fields.evidence_count = args.evidence_paths.length;
  } else if (name === "training_analysis" && args.operation === "artifacts") {
    const nodes = isRecord(data.result) ? data.result.training_nodes : undefined;
    if (Array.isArray(nodes)) {
      fields.training_nodes = nodes.length;
      fields.complete_checkpoints = nodes.reduce((n, node) =>
        n + (isRecord(node) && Array.isArray(node.checkpoints)
          ? node.checkpoints.filter(row => isRecord(row) && row.complete === true).length : 0), 0);
    }
    if (isRecord(data.lineage)) count("registered_checkpoints", data.lineage.checkpoints);
  }
  return fields;
}
