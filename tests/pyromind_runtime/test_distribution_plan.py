from pathlib import Path

import pytest

from pyromind_agent_server.profiles import (
    DEFAULT_PRODUCT_PROFILE,
    ECHOMIND_PRODUCT_PROFILE,
)
from pyromind_runtime.application.plan_execution import (
    independent_plan_steps,
    plan_executions,
)
from pyromind_runtime.application.preparation import Preparations
from pyromind_runtime.domain.capabilities import HarnessCapabilities
from pyromind_runtime.domain.preparation import PreparationState, SetPreparationPlan
from pyromind_runtime.domain.snapshot import ConversationSnapshot

from .test_preparation import preparation_setup as preparation_setup


@pytest.mark.parametrize("model", ["gpt-5", "deepseek/deepseek-v4.1-flash-1017"])
def test_distribution_task_routing(model):
    profile = ECHOMIND_PRODUCT_PROFILE.for_model(model)
    planning = Path(__file__).resolve().parents[2] / ".agents/skills"
    assert "model-evaluation-preparation" in (profile.skill_allowlist or ())
    assert (
        "distribution_analysis"
        in (planning / "model-evaluation-preparation/SKILL.md").read_text()
    )
    assert "distribution_analysis" not in profile.instructions
    assert "distribution-analysis.md" not in (
        profile.development_product_instructions or ""
    )
    assert (
        "distribution-analysis.md"
        in (planning / "data-processing/SKILL.md").read_text()
    )
    assert "data-processing" in (profile.development_skill_allowlist or ())
    assert "distribution_analysis" not in DEFAULT_PRODUCT_PROFILE.instructions


@pytest.mark.parametrize("from_studio", [False, True])
def test_distribution_uses_bound_export_without_requiring_a_second_export(
    preparation_setup, from_studio
):
    store, owner, _ = preparation_setup
    policy = ECHOMIND_PRODUCT_PROFILE.preparation_policy
    assert policy is not None
    source = {"name": "train_data", "resource_id": "source"}
    export = {"name": "train_data", "task_id": "prepare", "output_name": "train_file"}
    train_data = export if from_studio else source
    stages = [{"id": "data", "kind": "dataset", "name": "Data"}]
    tasks = [
        {
            "id": "inspect",
            "name": "Distribution",
            "kind": "distribution_analysis",
            "stage_id": "data",
            "inputs": [train_data],
            "outputs": [{"name": "distribution_stats", "kind": "annotation"}],
        }
    ]
    revision = 0
    if from_studio:
        baseline = PreparationState.model_validate(
            {
                "training_method": "sft",
                "baseline": {
                    "run_id": "baseline",
                    "status": "completed",
                    "cluster": "test",
                    "output_dir": "/workspace/init",
                    "request": {
                        "source_path": "/workspace/source.jsonl",
                        "dataset_path": "/workspace/init.jsonl",
                        "dataset_sha256": "0" * 64,
                        "model_path": "org/model",
                        "task_prompt": "predict",
                        "dataset_mapping": {},
                    },
                },
            }
        )
        revision = store.save(owner, baseline, 0).revision
        stages.append({"id": "train", "kind": "train", "name": "Train"})
        tasks.insert(
            0,
            {
                "id": "prepare",
                "name": "Prepare",
                "kind": "clean_label",
                "stage_id": "data",
                "inputs": [source],
                "outputs": [{"name": "train_file", "kind": "dataset"}],
            },
        )
        tasks.append(
            {
                "id": "train",
                "name": "Train",
                "kind": "train_run",
                "stage_id": "train",
                "training_data": {
                    "splits": {"train": "/workspace/train.jsonl"},
                    "train_fields": {"messages_field": "messages"},
                    "split_unit": "record",
                },
                "inputs": [
                    train_data,
                    {
                        "name": "evidence",
                        "task_id": "inspect",
                        "output_name": "distribution_stats",
                    },
                ],
            }
        )
    request = SetPreparationPlan.model_validate(
        {
            "entry_task_id": "prepare" if from_studio else "inspect",
            "plan": {
                "goal": "Inspect training inputs",
                "resources": [
                    {
                        "id": "source",
                        "name": "Source",
                        "storage_path": "/workspace/source.jsonl",
                    }
                ],
                "stages": stages,
                "tasks": tasks,
            },
        }
    )
    ready = Preparations(store).set_plan(owner, request, policy, revision)
    project = store.activate(owner, ready.revision, "approve", cluster="test")
    assert [t.id for t in project.plan.tasks if t.requires_dataset_studio] == (
        ["prepare"] if from_studio else []
    )
    if not from_studio:
        assert ready.entry_task and ready.entry_task.task.inputs == {
            "train_data": "/workspace/source.jsonl"
        }
        return

    def completed(task_id, outputs):
        row = {"id": task_id, "stage_id": "data", "business_status": "completed"}
        return next(plan_executions(project, [row])).model_copy(
            update={"execution_outputs": outputs}
        )

    def steps(*runs):
        snapshot = ConversationSnapshot(
            conversation_id=owner.conversation_id,
            capabilities=HarnessCapabilities(),
            experiment_executions=runs,
        )
        return [
            (task.id, inputs, analysis)
            for task, inputs, analysis in independent_plan_steps(project, snapshot, [])
        ]

    prepared = completed("prepare", {"train_file": "/workspace/train.jsonl"})
    assert steps(prepared) == [
        ("inspect", {"train_data": "/workspace/train.jsonl"}, None)
    ]
    assert steps(prepared, completed("inspect", {})) == []
    stats = completed("inspect", {"distribution_stats": "/workspace/stats.json"})
    assert steps(prepared, stats) == [
        (
            "train",
            {
                "train_data": "/workspace/train.jsonl",
                "evidence": "/workspace/stats.json",
            },
            None,
        )
    ]
