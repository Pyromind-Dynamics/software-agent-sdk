import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from pyromind_agent_server.agent_profiles.echomind_manager import (
    ECHOMIND_MANAGER_DEVELOPMENT_SKILLS,
    ECHOMIND_MANAGER_DEVELOPMENT_TOOLS,
    ECHOMIND_MANAGER_PROFILE,
    ECHOMIND_PREPARATION_PROMPT,
    ECHOMIND_SESSION_RELAY,
)
from pyromind_agent_server.api import echomind_observations
from pyromind_agent_server.echomind_projects import (
    ProjectClusterMismatchError,
    ProjectNotFoundError,
    ProjectStore,
)
from pyromind_agent_server.echomind_publication import build_runtime_contract_draft
from pyromind_agent_server.experiment_plan_projects import (
    EchoMindExperimentPlanProjectBinder,
)
from pyromind_agent_server.profiles import ECHOMIND_PRODUCT_PROFILE
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.experiment_plans import (
    ExperimentContext,
    ExperimentStage,
    PlanOwner,
    PlanRevision,
    WorkflowPlan,
)
from pyromind_runtime.domain.preparation import ProjectView


def _experiment_plan(*, name: str = "AVI experiment") -> WorkflowPlan:
    return WorkflowPlan.model_validate(
        {
            "skill": "experiment-planning",
            "name": name,
            "goal": "Build a Dataset -> Inference -> Evaluator -> Train loop.",
            "resources": [
                {
                    "id": "images",
                    "name": "AVI images",
                    "storage_path": "/workspace/datasets/avi/train.jsonl",
                }
            ],
            "stages": [
                {"id": "dataset", "name": "Dataset"},
                {"id": "inference", "name": "Inference"},
                {"id": "evaluator", "name": "Evaluator"},
                {"id": "train", "name": "Train"},
            ],
            "edges": [
                {"source": "dataset", "target": "inference"},
                {"source": "inference", "target": "evaluator"},
                {"source": "evaluator", "target": "train"},
            ],
        }
    )


@pytest.mark.parametrize(
    ("handler", "method", "arguments"),
    [
        ("overview", "get_project_observations", ()),
        ("overview", "get_project_observations", (1,)),
        (
            "retry_artifact_delivery",
            "retry_project_artifact_delivery",
            (echomind_observations.ArtifactDeliveryRetry(project_node_id="dataset"),),
        ),
        ("report_details", "get_project_observation_report", ("dataset", None, None)),
        ("series", "get_project_training_series", ("train", "run", None, None, 1000)),
    ],
)
async def test_observations_use_the_stored_project_id(
    tmp_path, monkeypatch, handler, method, arguments
):
    project_id = uuid4()
    store = ProjectStore(tmp_path)
    store.bind_plan(
        PlanRevision(
            project_id=project_id.hex,
            revision=1,
            plan=_experiment_plan(),
            confirmed_by="42",
        ),
        conversation_id="conversation-1",
        cluster="cn-east-1",
        owner_user_id="42",
    )
    context = RequestContext(user_id="42", x_cluster="cn-east-1")

    def load_project(request, requested_id, *, require_cluster):
        assert require_cluster
        info = store.load(requested_id, owner_user_id=context.user_id)
        store.require_cluster(info, context.x_cluster)
        return context, info, store

    call = AsyncMock(
        return_value=SimpleNamespace(nodes=(), model_copy=lambda **_: None)
    )
    monkeypatch.setattr(echomind_observations, "_load_project", load_project)
    monkeypatch.setattr(
        echomind_observations,
        "get_product_runtime",
        lambda _: SimpleNamespace(**{method: call}),
    )
    await getattr(echomind_observations, handler)(str(project_id), None, *arguments)
    assert call.await_args is not None
    assert call.await_args.args[:2] == ("conversation-1", project_id.hex)
    if handler == "overview":
        assert call.await_args.kwargs["plan_sequence"] == (
            arguments[0] if arguments else None
        )


def test_echomind_manager_planning_and_development_capabilities_are_explicit():
    assert ECHOMIND_PRODUCT_PROFILE.profile_id == "echomind"
    assert set(ECHOMIND_PRODUCT_PROFILE.tool_allowlist or ()) == {
        "sdk_describe",
        "sdk_query",
        "get_available_gpu",
        "run_checkpoint_eval",
        "label_studio_project",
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
        "validate_workflow_dsl",
        "get_storage_url",
        "review_reward_cases",
    }
    assert ECHOMIND_PRODUCT_PROFILE.skill_allowlist == (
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
    assert ECHOMIND_MANAGER_PROFILE.usage_id == "echomind-manager"
    for prompt in (ECHOMIND_SESSION_RELAY.system_prompt, ECHOMIND_PREPARATION_PROMPT):
        assert "read and terminal call a short activity_title" in prompt
    execution = ECHOMIND_SESSION_RELAY.execution_instructions
    assert execution and "sdk_query(context).iteration.next_action" in execution
    assert "wait_for_queue" in execution
    guidance = ECHOMIND_SESSION_RELAY.preparation_instructions
    assert guidance and "disabled rl_after_sft" in guidance
    assert "separate UI confirmation" in guidance
    assert "propose_runtime_resources" in ECHOMIND_MANAGER_DEVELOPMENT_TOOLS
    assert {"find", "grep"} <= set(ECHOMIND_MANAGER_DEVELOPMENT_TOOLS)
    assert (
        ECHOMIND_PRODUCT_PROFILE.development_tool_allowlist
        == ECHOMIND_MANAGER_DEVELOPMENT_TOOLS
    )
    assert (
        ECHOMIND_PRODUCT_PROFILE.development_skill_allowlist
        == ECHOMIND_MANAGER_DEVELOPMENT_SKILLS
    )
    assert "subagent" in ECHOMIND_MANAGER_DEVELOPMENT_TOOLS
    assert "inspect_workflow_task" not in ECHOMIND_MANAGER_DEVELOPMENT_TOOLS
    assert "training-analysis" in ECHOMIND_MANAGER_DEVELOPMENT_SKILLS
    roles = ECHOMIND_PRODUCT_PROFILE.delegated_roles
    assert roles and len(roles) == 1
    diagnosis = roles[0]
    assert diagnosis.name == "workflow_failure_diagnosis"
    assert diagnosis.tools == ("inspect_workflow_task",)


def test_plan_binding_creates_and_updates_one_project_with_revision_id(tmp_path):
    owner = PlanOwner(
        user_id="42",
        conversation_id="conversation-1",
        profile_id="echomind",
    )
    project_id = uuid4().hex
    store = ProjectStore.for_conversations_dir(tmp_path / "conversations")
    first = store.bind_plan(
        PlanRevision(
            project_id=project_id,
            revision=1,
            plan=_experiment_plan(),
            confirmed_by="42",
        ),
        conversation_id=owner.conversation_id,
        cluster="us-west-1#pre",
        owner_user_id=owner.user_id,
    )

    assert first.project.project_id == project_id
    assert first.graph.project_id == project_id
    assert first.graph.template == "experiment-planning/v1"
    assert [node.id for node in first.graph.nodes] == [
        "dataset",
        "inference",
        "evaluator",
        "train",
    ]
    assert first.graph.nodes[0].launch_mode == "agent"
    assert first.project.requirements[0].key == "images"

    second = store.bind_plan(
        PlanRevision(
            project_id=project_id,
            revision=2,
            plan=_experiment_plan(name="Revised AVI experiment"),
            confirmed_by="42",
        ),
        conversation_id=owner.conversation_id,
        cluster="us-west-1#pre",
        owner_user_id=owner.user_id,
    )
    assert second.project.created_at == first.project.created_at
    assert second.graph.graph_id == first.graph.graph_id
    assert second.project.name == "Revised AVI experiment"
    assert len(list((tmp_path / "projects").iterdir())) == 1


def test_preparation_graph_uses_catalog_types_and_task_dependencies(tmp_path):
    plan = ExperimentContext.model_validate(
        {
            "stages": [
                {"id": "prepare", "kind": "dataset", "name": "预打标"},
                {"id": "fit", "kind": "train", "name": "微调"},
                {"id": "score", "kind": "eval", "name": "评测"},
            ],
            "tasks": [
                {
                    "id": "label",
                    "stage_id": "prepare",
                    "name": "预打标",
                    "outputs": [{"name": "train_data"}, {"name": "val_data"}],
                },
                {
                    "id": "sft",
                    "stage_id": "fit",
                    "name": "微调",
                    "inputs": [
                        {"name": name, "task_id": "label", "output_name": name}
                        for name in ("train_data", "val_data")
                    ],
                    "outputs": [{"name": "model"}],
                },
                {
                    "id": "evaluate",
                    "stage_id": "score",
                    "name": "评测",
                    "inputs": [
                        {"name": "candidate", "task_id": "sft", "output_name": "model"}
                    ],
                    "outputs": [{"name": "metrics"}],
                },
                {
                    "id": "analyze",
                    "stage_id": "score",
                    "name": "分析",
                    "inputs": [
                        {
                            "name": "metrics",
                            "task_id": "evaluate",
                            "output_name": "metrics",
                        }
                    ],
                },
            ],
        }
    )
    project = ProjectStore(tmp_path).bind_preparation(
        ProjectView(
            project_id=uuid4().hex,
            conversation_id="conversation-1",
            plan_sequence=1,
            plan=plan,
            creation_command_id="create-project",
        ),
        cluster="cn-east-1",
        owner_user_id="42",
    )

    assert [(node.id, node.type) for node in project.graph.nodes] == [
        ("prepare", "dataset"),
        ("fit", "train"),
        ("score", "evaluator"),
    ]
    assert [(edge.source, edge.target) for edge in project.graph.edges] == [
        ("prepare", "fit"),
        ("fit", "score"),
    ]
    draft = build_runtime_contract_draft(project)
    assert draft.issues == []
    assert draft.nodes[-1].inputs["candidate"].binding.node_id == "fit"
    assert "metrics" not in draft.nodes[-1].inputs


def test_project_graph_follows_plan_topology_instead_of_skill_name(tmp_path):
    plan = WorkflowPlan.model_validate(
        {
            "skill": "experiment-planning",
            "name": "Custom topology",
            "goal": "Validate generic graph generation.",
            "stages": [
                {"id": "prepare", "name": "Dataset"},
                {"id": "score", "name": "Evaluator"},
            ],
            "edges": [{"source": "prepare", "target": "score"}],
        }
    )
    project_id = uuid4().hex
    project = ProjectStore.for_conversations_dir(tmp_path / "conversations").bind_plan(
        PlanRevision(
            project_id=project_id,
            revision=1,
            plan=plan,
            confirmed_by="42",
        ),
        conversation_id="conversation-1",
        cluster="us-west-1#pre",
        owner_user_id="42",
    )

    assert [node.id for node in project.graph.nodes] == ["prepare", "score"]
    assert project.graph.edges[0].source == "prepare"
    assert project.graph.edges[0].target == "score"
    assert project.graph.nodes[1].config["artifact_format"] == "atif"


def test_binder_uses_plan_owner_for_project_identity(tmp_path):
    owner = PlanOwner(
        user_id="42",
        conversation_id="conversation-1",
        profile_id="echomind",
    )
    accepted = ProjectView(
        project_id=uuid4().hex,
        conversation_id=owner.conversation_id,
        plan_sequence=1,
        creation_command_id="create",
        plan=ExperimentContext(
            goal="Accepted goal", stages=(ExperimentStage(id="init", name="Init"),)
        ),
    )
    EchoMindExperimentPlanProjectBinder(tmp_path / "conversations").bind_preparation(
        accepted, owner, cluster="us-west-1#pre"
    )

    project = ProjectStore.for_conversations_dir(tmp_path / "conversations").load(
        accepted.project_id, owner_user_id=owner.user_id
    )
    assert project.project.conversation_id == owner.conversation_id
    assert project.project.cluster == "us-west-1#pre"


def test_project_list_filters_owner_and_ignores_legacy_clusterless_records(
    tmp_path,
):
    store = ProjectStore.for_conversations_dir(tmp_path / "conversations")
    owner = PlanOwner(
        user_id="42",
        conversation_id="conversation-1",
        profile_id="echomind",
    )
    first = store.bind_plan(
        PlanRevision(
            project_id=uuid4().hex,
            revision=1,
            plan=_experiment_plan(name="First"),
            confirmed_by="42",
        ),
        conversation_id=owner.conversation_id,
        cluster="us-west-1#pre",
        owner_user_id=owner.user_id,
    )
    second = store.bind_plan(
        PlanRevision(
            project_id=uuid4().hex,
            revision=1,
            plan=_experiment_plan(name="Second"),
            confirmed_by="42",
        ),
        conversation_id="conversation-2",
        cluster="us-east-1#pre",
        owner_user_id=owner.user_id,
    )
    store.bind_plan(
        PlanRevision(
            project_id=uuid4().hex,
            revision=1,
            plan=_experiment_plan(name="Other user"),
            confirmed_by="7",
        ),
        conversation_id="conversation-3",
        cluster="us-west-1#pre",
        owner_user_id="7",
    )

    legacy_id = str(uuid4())
    legacy_dir = store.root / legacy_id
    legacy_dir.mkdir()
    legacy_project = first.project.model_dump(mode="json")
    legacy_project.update(
        {
            "schema_version": 1,
            "project_id": legacy_id,
            "conversation_id": "legacy-conversation",
        }
    )
    legacy_project.pop("cluster")
    legacy_graph = first.graph.model_copy(update={"project_id": legacy_id})
    (legacy_dir / "project.json").write_text(
        json.dumps(legacy_project), encoding="utf-8"
    )
    (legacy_dir / "graph.json").write_text(
        legacy_graph.model_dump_json(), encoding="utf-8"
    )

    summaries = store.list(owner_user_id="42")

    assert {item.project_id for item in summaries} == {
        first.project.project_id,
        second.project.project_id,
    }
    assert {item.cluster for item in summaries} == {
        "us-west-1#pre",
        "us-east-1#pre",
    }
    assert {item.conversation_id for item in summaries} == {
        "conversation-1",
        "conversation-2",
    }


def test_project_access_requires_exact_owner(tmp_path):
    store = ProjectStore.for_conversations_dir(tmp_path / "conversations")
    project = store.bind_plan(
        PlanRevision(
            project_id=uuid4().hex,
            revision=1,
            plan=_experiment_plan(),
            confirmed_by="42",
        ),
        conversation_id="conversation-1",
        cluster="us-west-1#pre",
        owner_user_id="42",
    )
    ownerless_id = str(uuid4())
    ownerless_dir = store.root / ownerless_id
    ownerless_dir.mkdir()
    ownerless = project.project.model_copy(
        update={"project_id": ownerless_id, "owner_user_id": None}
    )
    ownerless_graph = project.graph.model_copy(update={"project_id": ownerless_id})
    (ownerless_dir / "project.json").write_text(
        ownerless.model_dump_json(), encoding="utf-8"
    )
    (ownerless_dir / "graph.json").write_text(
        ownerless_graph.model_dump_json(), encoding="utf-8"
    )

    with pytest.raises(ProjectNotFoundError):
        store.load(project.project.project_id, owner_user_id="7")
    with pytest.raises(ProjectNotFoundError):
        store.load(ownerless_id, owner_user_id="42")
    with pytest.raises(PermissionError, match="another owner"):
        store.bind_plan(
            PlanRevision(
                project_id=ownerless_id,
                revision=1,
                plan=_experiment_plan(),
                confirmed_by="42",
            ),
            conversation_id="conversation-1",
            cluster="us-west-1#pre",
            owner_user_id="42",
        )


def test_project_cluster_guard_rejects_missing_or_mismatched_route(tmp_path):
    project = ProjectStore.for_conversations_dir(tmp_path / "conversations").bind_plan(
        PlanRevision(
            project_id=uuid4().hex,
            revision=1,
            plan=_experiment_plan(),
            confirmed_by="42",
        ),
        conversation_id="conversation-1",
        cluster="us-west-1#pre",
        owner_user_id="42",
    )
    store = ProjectStore.for_conversations_dir(tmp_path / "conversations")

    with pytest.raises(ProjectClusterMismatchError, match="required"):
        store.require_cluster(project, None)
    with pytest.raises(ProjectClusterMismatchError, match="belongs"):
        store.require_cluster(project, "us-east-1#pre")
    store.require_cluster(project, "us-west-1#pre")


def test_preparation_binding_uses_the_same_project_identity(tmp_path):
    project_id = uuid4().hex
    view = ProjectView(
        project_id=project_id,
        conversation_id="conversation-1",
        plan_sequence=1,
        plan=ExperimentContext(
            goal="Build AVI dataset",
            stages=(ExperimentStage(id="dataset", name="Dataset", kind="dataset"),),
        ),
        creation_command_id="create",
        cluster="us-west-1#pre",
    )
    store = ProjectStore.for_conversations_dir(tmp_path / "conversations")

    project = store.bind_preparation(
        view,
        cluster="us-west-1#pre",
        owner_user_id="42",
    )

    assert project.project.project_id == project_id
    assert project.project.name == "Build AVI dataset"
    assert project.project.conversation_id == "conversation-1"
    assert project.project.cluster == "us-west-1#pre"
    assert [node.id for node in project.graph.nodes] == ["dataset"]
