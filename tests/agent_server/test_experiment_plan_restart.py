from contextlib import nullcontext
from pathlib import Path
from uuid import uuid4

import pytest

from pyromind_agent_server.echomind_graph_runs import GraphRunStore
from pyromind_agent_server.echomind_projects import ProjectInfo, ProjectStore
from pyromind_agent_server.echomind_runtime_slots import (
    RuntimeSlot,
    RuntimeSlotStore,
    ServingInferenceRuntime,
)
from pyromind_agent_server.echomind_stage_runs import ProjectRunStore
from pyromind_agent_server.echomind_storage import ProjectLease, project_directory
from pyromind_agent_server.experiment_plan_projects import (
    EchoMindExperimentPlanProjectBinder,
)
from pyromind_runtime.domain.experiment_plans import (
    ExperimentContext,
    ExperimentStage,
    PlanOwner,
)
from pyromind_runtime.domain.preparation import ProjectView


_OWNER = PlanOwner(user_id="owner", conversation_id="conversation")
_CLUSTER = "test-cluster"


@pytest.fixture
def binder(tmp_path: Path) -> EchoMindExperimentPlanProjectBinder:
    return EchoMindExperimentPlanProjectBinder(tmp_path / "conversations")


@pytest.fixture
def project(binder: EchoMindExperimentPlanProjectBinder) -> ProjectView:
    view = ProjectView(
        project_id=uuid4().hex,
        conversation_id=_OWNER.conversation_id,
        cluster=_CLUSTER,
        plan_sequence=1,
        creation_command_id="create-project",
        plan=ExperimentContext(
            goal="Classification",
            stages=(ExperimentStage(id="train", name="Train", kind="train"),),
        ),
    )
    binder.bind_preparation(view, _OWNER, cluster=_CLUSTER)
    return view


def test_restart_keeps_completed_history_and_rolls_back_failed_sql(
    tmp_path: Path, binder: EchoMindExperimentPlanProjectBinder, project: ProjectView
) -> None:
    store = ProjectStore(tmp_path / "projects")

    def current() -> ProjectInfo:
        return store.load(project.project_id, owner_user_id=_OWNER.user_id)

    before = current()
    stages = ProjectRunStore(store.root)
    run = stages.start(project=before, node=before.graph.nodes[0])
    stages.fail(run, ValueError("old attempt"))
    with pytest.raises(RuntimeError, match="SQL conflict"):
        with binder.guard_restart(project, _OWNER):
            assert current().project.preparing
            raise RuntimeError("SQL conflict")
    assert current() == before

    with binder.guard_restart(project, _OWNER):
        assert current().project.preparing
    assert current().project.preparing
    assert current().graph == before.graph
    replacement = project.model_copy(
        update={"plan": ExperimentContext(goal="Defect detection"), "plan_sequence": 2}
    )
    binder.bind_preparation(replacement, _OWNER, cluster=_CLUSTER)
    assert not current().project.preparing
    assert current().project.description == "Defect detection"
    assert current().graph.graph_id == before.graph.graph_id
    assert current().graph.nodes == []
    assert stages.list(project.project_id)[0].run_id == run.run_id


@pytest.mark.parametrize(
    "state",
    [
        "wrong_user",
        "wrong_conversation",
        "wrong_cluster",
        "frozen",
        "published",
        "adopted",
        "active_stage",
        "active_graph",
        "bound_resource",
        "lease_held",
    ],
)
def test_restart_rejects_unavailable_project_without_modifying_it(
    state: str,
    tmp_path: Path,
    binder: EchoMindExperimentPlanProjectBinder,
    project: ProjectView,
) -> None:
    store = ProjectStore(tmp_path / "projects")
    pid = project.project_id
    info = store.load(pid, owner_user_id=_OWNER.user_id)
    owner = _OWNER
    if state == "wrong_user":
        owner = owner.model_copy(update={"user_id": "other"})
    elif state == "wrong_conversation":
        owner = owner.model_copy(update={"conversation_id": "other"})
        project = project.model_copy(update={"conversation_id": "other"})
    elif state == "wrong_cluster":
        project = project.model_copy(update={"cluster": "other"})
    elif state == "frozen":
        frozen = info.project.model_copy(update={"lifecycle": "frozen"})
        store.save(info.model_copy(update={"project": frozen}))
    elif state == "published":
        (project_directory(store.root, pid) / "active_release.json").touch()
    elif state == "adopted":
        node = info.graph.nodes[0].model_copy(update={"executor": "train_runtime"})
        graph = info.graph.model_copy(update={"nodes": [node]})
        store.save(info.model_copy(update={"graph": graph}))
    elif state == "active_stage":
        ProjectRunStore(store.root).start(project=info, node=info.graph.nodes[0])
    elif state == "active_graph":
        GraphRunStore(store.root).create(
            project_id=pid,
            release_id=str(uuid4()),
            release_digest="sha256:" + "1" * 64,
            request_id="active",
            trigger="manual",
            inputs={},
            execution_mode="debug",
        )
    elif state == "bound_resource":
        RuntimeSlotStore(store.root).save(
            RuntimeSlot(
                project_id=pid,
                status="failed",
                serving_inference=ServingInferenceRuntime(resource_id="inf-1"),
            )
        )
    lock = (
        ProjectLease(store.root, pid).acquire()
        if state == "lease_held"
        else nullcontext()
    )
    with lock, pytest.raises(ValueError), binder.guard_restart(project, owner):
        pytest.fail("Cannot restart an unavailable Project")
    assert not store.load(pid, owner_user_id=_OWNER.user_id).project.preparing
