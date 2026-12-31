from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path

from pyromind_agent_server.agent_profiles.echomind_manager import (
    DEEPSEEK_PROMPTS,
    ECHOMIND_MANAGER_PROFILE,
    ECHOMIND_PREPARATION_PROMPT,
    ECHOMIND_SESSION_RELAY,
)
from pyromind_agent_server.agent_profiles.spec import ModelPrompts
from pyromind_runtime.application.product_instructions import DATA_FLYWHEEL_INSTRUCTIONS
from pyromind_runtime.domain.preparation import PreparationPolicy
from pyromind_runtime.domain.session_policy import SessionRelay
from pyromind_runtime.domain.task_correlation import WORKFLOW_FAILURE_DIAGNOSIS_ROLE
from pyromind_runtime.ports.harness import DelegatedRole


@dataclass(frozen=True, slots=True)
class ConversationProfile:
    route_prefix: str
    configuration_version: int = 0
    create_project_on_open: bool = False
    profile_id: str | None = None
    harness_id: str | None = None
    instructions: str = ""
    replace_default_prompt: bool = False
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
    session_relay: SessionRelay | None = None

    def for_model(self, model_id: str | None) -> ConversationProfile:
        prompts = self.model_prompts
        if prompts is None or not model_id or not prompts.model_ids.fullmatch(model_id):
            return self
        relay = self.session_relay
        if relay is not None and prompts.relay_prompt:
            relay = relay.model_copy(update={"system_prompt": prompts.relay_prompt})
        return replace(
            self,
            instructions=prompts.preparation,
            development_product_instructions=prompts.execution,
            session_relay=relay,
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
    "dataset-labeling",
    "data-processing",
    "label-studio",
    "training-resource-config",
    "avi-baseline-evaluation",
    "research-methodology",
    "inference-evaluation",
    "workflow-execution",
)
_PREPARATION_TOOLS = (
    "read",
    "inspect_inputs",
    "find",
    "grep",
    "write",
    "edit",
    "terminal",
    "ask_user",
    "subagent",
    "set_preparation_plan",
    "sdk_describe",
    "sdk_query",
    "get_available_gpu",
    "run_checkpoint_eval",
    "label_studio_project",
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
    configuration_version=112,
    replace_default_prompt=True,
    create_project_on_open=True,
    model_prompts=DEEPSEEK_PROMPTS,
    session_relay=ECHOMIND_SESSION_RELAY,
    route_prefix="/api/v2/echomind/conversations",
    execution_only=True,
    profile_id=ECHOMIND_MANAGER_PROFILE.name,
    harness_id="pi",
    instructions=ECHOMIND_PREPARATION_PROMPT,
    development_product_instructions=ECHOMIND_MANAGER_PROFILE.system_prompt,
    tool_allowlist=_PREPARATION_TOOLS,
    skill_allowlist=_PREPARATION_SKILLS,
    delegated_roles=(
        DelegatedRole(
            name=WORKFLOW_FAILURE_DIAGNOSIS_ROLE,
            tools=("inspect_workflow_task",),
        ),
    ),
    development_tool_allowlist=ECHOMIND_MANAGER_PROFILE.tool_allowlist,
    development_skill_allowlist=ECHOMIND_MANAGER_PROFILE.skill_allowlist,
    command_allowlist=(
        "user_message",
        "input_response",
        "cancel",
        "create_project",
        "review_preparation",
        "restart_preparation",
        "enqueue_task",
        "permission_response",
        "workflow_execution",
    ),
    conversation_marker=ECHOMIND_MANAGER_PROFILE.tag_value,
    preparation_policy=_PREPARATION_POLICY,
)
