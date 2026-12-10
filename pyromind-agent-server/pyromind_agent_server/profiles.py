from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

from pyromind_agent_server.agent_profiles.echomind_manager import (
    DEEPSEEK_PROMPTS,
    ECHOMIND_MANAGER_PROFILE,
    MODEL_TRAINING_LOOP,
    PLATFORM_SUBMISSION_HANDOFF,
    PREPARE_GPU_LOOKUP,
)
from pyromind_agent_server.agent_profiles.spec import ModelPrompts
from pyromind_runtime.application.product_instructions import DATA_FLYWHEEL_INSTRUCTIONS
from pyromind_runtime.domain.preparation import PreparationPolicy
from pyromind_runtime.ports.harness import DelegatedRole


@dataclass(frozen=True, slots=True)
class ConversationProfile:
    route_prefix: str
    configuration_version: int = 0
    create_project_on_open: bool = False
    profile_id: str | None = None
    harness_id: str | None = None
    instructions: str = ""
    tool_allowlist: tuple[str, ...] | None = None
    skill_allowlist: tuple[str, ...] | None = None
    development_tool_allowlist: tuple[str, ...] | None = None
    development_skill_allowlist: tuple[str, ...] | None = None
    development_product_instructions: str | None = None
    command_allowlist: tuple[str, ...] | None = None
    delegated_roles: tuple[DelegatedRole, ...] | None = None
    conversation_marker: str | None = None
    preparation_policy: PreparationPolicy | None = None
    execution_only: bool = False
    model_prompts: ModelPrompts | None = None
    backend_environment: str | None = None
    backend_models: Mapping[str, str] = field(default_factory=dict)
    default_model_id: str | None = None
    server_managed_model: bool = False

    def for_creation(
        self, model_id: str | None, *, explicit_model: bool
    ) -> ConversationProfile:
        backend = self.harness_id
        if self.backend_environment:
            backend = (
                os.getenv(self.backend_environment, backend or "pi").strip().lower()
            )
            if backend not in {self.harness_id, *self.backend_models}:
                raise ValueError("Unsupported conversation backend configuration")
        required = self.backend_models.get(backend or "")
        if required and explicit_model and model_id != required:
            raise ValueError(f"This profile requires model {required}")
        actual = required or model_id
        return replace(
            self,
            harness_id=backend,
            default_model_id=actual,
            server_managed_model=required is not None,
        ).for_model(actual)

    def for_model(self, model_id: str | None) -> ConversationProfile:
        prompts = self.model_prompts
        if prompts is None or not model_id or not prompts.model_ids.fullmatch(model_id):
            return self
        return replace(
            self,
            instructions=prompts.preparation,
            development_product_instructions=prompts.execution,
        )


_PRODUCT_ROUTING_INSTRUCTIONS = """For Pyromind workflow requests, read the matching
skill before editing exactly
public_data/workflow_canvas/workflow.py, then call validate_workflow_dsl without
dsl_path; pass it only when validating another workspace file. Do not inspect
credentials or work around failed validation authentication.

For model evaluation, baseline benchmarks, post-training evaluation,
ground-truth comparisons or evaluation reports, read the inference-evaluation
skill and follow its instructions.

Route other dataset work before acting. Use the data-processing skill for any
dataset request; its SKILL.md routing table selects the paradigm:
format-conversion for deterministic field, format, structure, regex, keyword,
and length transformations; llm-pipeline for content assessment, DataFlow
operators, LLM processing, images, and multimodal work; environment-processing
for tasks that require a specific sandbox runtime, including embodied robot
data cleaning. Resolve technical routing from the goal, data and available
evidence; ask only for missing business facts that affect the result.
Never start both full-run paths for one request."""

DEFAULT_PRODUCT_PROFILE = ConversationProfile(
    route_prefix="/api/v2/pyromind/conversations",
    configuration_version=1,
    instructions=DATA_FLYWHEEL_INSTRUCTIONS + "\n" + _PRODUCT_ROUTING_INSTRUCTIONS,
)

_PREPARATION_SKILLS = (
    "model-evaluation-preparation",
    "training-resource-config",
    "rubric-elicitation",
    "avi-baseline-evaluation",
    "inference-evaluation",
    "workflow-execution",
)
_PREPARATION_TOOLS = (
    "read",
    "find",
    "grep",
    "write",
    "edit",
    "terminal",
    "ask_user",
    "set_preparation_plan",
    "get_available_gpu",
    "run_checkpoint_eval",
    "validate_workflow_dsl",
    "get_storage_url",
    "review_reward_cases",
)


def _load_preparation_policy() -> PreparationPolicy:
    configured = os.getenv("PYROMIND_SKILLS_PATH")
    if configured:
        roots = (Path(configured),)
    else:
        package = Path(__file__).resolve()
        roots = (
            package.parents[1] / ".agents/skills",
            package.parents[2] / ".agents/skills",
        )
    for root in roots:
        manifest = root / "model-evaluation-preparation/workflow-nodes.json"
        if manifest.is_file():
            return PreparationPolicy.model_validate_json(manifest.read_text())
    raise FileNotFoundError(
        "Preparation workflow catalog is missing from the configured skills directory"
    )


_PREPARATION_POLICY = _load_preparation_policy()


ECHOMIND_PRODUCT_PROFILE = ConversationProfile(
    configuration_version=75,
    create_project_on_open=True,
    model_prompts=DEEPSEEK_PROMPTS,
    route_prefix="/api/v2/echomind/conversations",
    execution_only=True,
    profile_id=ECHOMIND_MANAGER_PROFILE.name,
    harness_id="pi",
    backend_environment="PYROMIND_ECHOMIND_HARNESS_BACKEND",
    backend_models={"codex": "gpt-6.1-sol"},
    instructions=MODEL_TRAINING_LOOP
    + "\n\n"
    + """Prepare the requested execution with the skills in the current
available_skills catalog. Use read with the listed Skill location.
Read model-evaluation-preparation for the planning contract.
During preparation you are the user's conversation partner. Answer questions
directly in the user's language as EchoMind. Keep internal agent names and
routing out of replies. For a user-facing reply, begin the final text
with [[echomind:reply]]. Keep tool commentary and reasoning separate.
Recover from tool errors when possible. If an error ends the turn, explain in
the final public reply what failed, what was saved, and what would unblock it.
Use the Skill to determine the information needed for the user's task. Read
data and knowledge with the available workspace tools. Read rubric-elicitation
for every RL request before deciding the Reward route, including code scoring.
Verified GT alone does not establish the scoring contract. Ask only about a choice
that blocks the current step. For a training request, matching inputs, task and base
model suffice for Init. For rubric-RL, submit prediction-only Init before collecting
Judge labels.
When a plan meets the requested scope and budget using the supplied inputs,
save it and continue authorized execution. For planning-only work, save it for
review. Put optional extensions in its notes. Additional data, human
labor or training beyond the requested budget belongs to a separate decision after
this plan. Ask for clarification only when every in-scope plan is blocked. Once ready,
submit a compact review plan with set_preparation_plan(plan, entry_task_id).
Record confirmed inputs, outputs and acceptance conditions in the plan. Bind
external inputs by resource_id and upstream artifacts by task_id/output_name.
For a Dataset/Train/Eval project use source_batch for the original Dataset input,
base_model for the training base, training_validation for an independently
fixed training validation file (when agreed), and eval_data for the independent
evaluation set. Reference intermediate manifests as separate resources. Capture
the agreed label source and split policy in the Dataset task.
When the required evidence and decisions are ready, submit the reviewed plan.
Include confirmed inputs and constraints in the plan, not a separate Checklist.
For an authorized training request, set start_execution=true to start the plan.
For planning-only requests, save the plan for the user to review.
In Prepare, the Main Agent creates and submits a Studio Init workflow using
inference-evaluation once the task, base model and representative inputs match.
Register its receipt and choose the training method after the terminal result and
prediction verification.
Continue the authorized training loop after preparing and activating the plan."""
    + "\n\n"
    + PREPARE_GPU_LOOKUP
    + "\n\n"
    + PLATFORM_SUBMISSION_HANDOFF,
    development_product_instructions="""Read the plan in the Project notification.
Use the conversation file tools to update public_data/workflowPLAN.json,
then execute the accepted entry task directly.
Record execution outcomes in workflowPLAN and verified outputs.
Hand off raw results and verified non-report artifacts by recording evidence_paths
and verified_outputs for the current attempt. For tasks with a declared primary report,
the stage report agent owns report validation and delivery. Continue the approved
main sequence on later turns when its actual input files are ready. Runtime schedules
analysis-only tasks.
Before finishing an execution round, give a concise public result in the user's
language. Begin the final public text with [[echomind:reply]] before any other
text so the workbench can display it as it arrives. Use this marker only for
final user-facing output. State what was completed, or what is still waiting
or blocked.
Deliver requested summaries in that result. Keep internal reasoning,
credentials and tool transcripts out of the result.
"""
    + (ECHOMIND_MANAGER_PROFILE.system_prompt or ""),
    tool_allowlist=_PREPARATION_TOOLS,
    skill_allowlist=_PREPARATION_SKILLS,
    delegated_roles=(),
    development_tool_allowlist=ECHOMIND_MANAGER_PROFILE.tool_allowlist,
    development_skill_allowlist=ECHOMIND_MANAGER_PROFILE.skill_allowlist,
    command_allowlist=(
        "user_message",
        "input_response",
        "cancel",
        "create_project",
        "review_preparation",
        "enqueue_task",
        "permission_response",
        "workflow_execution",
    ),
    conversation_marker=ECHOMIND_MANAGER_PROFILE.tag_value,
    preparation_policy=_PREPARATION_POLICY,
)
