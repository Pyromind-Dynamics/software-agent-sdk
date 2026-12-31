from uuid import uuid4

import pytest

from pyromind_agent_server.profiles import ECHOMIND_PRODUCT_PROFILE
from pyromind_common.platform.training_data import TrainingDataSpec
from pyromind_runtime.application.model_evaluation_plan import (
    checkpoint_comparison_task,
    checkpoint_eval_stage_id,
    checkpoint_eval_tasks,
    checkpoint_evaluation_task,
    checkpoint_selection_id,
    checkpoint_selection_validation,
    checkpoint_training_validation,
    checkpoint_watch_task,
    has_checkpoint_eval_stage,
    model_evaluation_tasks,
    submission_paths,
    training_dataset_inputs,
    validate_checkpoint_plan,
    validate_evaluation_inputs,
    validate_evaluation_task_bindings,
    with_checkpoint_selection,
)
from pyromind_runtime.application.plan_execution import (
    dataset_oversampling_policy,
    plan_executions,
    resolved_training_data,
    with_platform_states,
)
from pyromind_runtime.domain.capabilities import HarnessCapabilities
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.experiment_execution import ExperimentExecutionView
from pyromind_runtime.domain.experiment_plans import (
    ExperimentTask,
    PlanInput,
    PlanOutput,
    PlanResource,
)
from pyromind_runtime.domain.pipeline import PipelineRun
from pyromind_runtime.domain.preparation import ProjectView
from pyromind_runtime.domain.snapshot import ConversationSnapshot


def _post_training_project(model_output: str, sources: tuple[str, ...]) -> ProjectView:
    train = ExperimentTask(
        id="train",
        stage_id="train",
        kind="train_run",
        name="Train",
        inputs=(PlanInput(name="training_validation", resource_id="validation"),),
        outputs=(PlanOutput(name="final_model", kind="model"),)
        + (
            (PlanOutput(name="best_model", kind="model"),)
            if model_output == "best_model"
            else ()
        ),
    )
    tests = tuple(
        ExperimentTask(
            id=source,
            stage_id="eval",
            kind="model_eval",
            name=source,
            inputs=(
                PlanInput(name="model", task_id=train.id, output_name=model_output),
                PlanInput(name="dataset", resource_id=source),
            ),
        )
        for source in sources
    )
    return ProjectView.model_validate(
        {
            "project_id": "project",
            "conversation_id": "chat",
            "plan_sequence": 3,
            "creation_command_id": "create",
            "plan": {
                "stages": [
                    {"id": stage, "kind": stage, "name": stage}
                    for stage in (("train", "eval") if sources else ("train",))
                ],
                "resources": [
                    {
                        "id": source,
                        "name": source,
                        "storage_path": f"/workspace/{source}.jsonl",
                    }
                    for source in ("validation", "subset", "holdout")
                ],
                "tasks": (train, *tests),
            },
        }
    )


@pytest.mark.parametrize("model_output", ["best_model", "final_model"])
@pytest.mark.parametrize("sources", [("subset",), ("subset", "holdout")])
def test_eval_selects_before_distinct_post_training_tests(model_output, sources):
    project = _post_training_project(model_output, sources)
    train, *tests = project.plan.tasks
    policy = ECHOMIND_PRODUCT_PROFILE.preparation_policy
    assert policy is not None
    assert not has_checkpoint_eval_stage(project, policy, "train", "eval")
    plan = with_checkpoint_selection(project.plan)
    validate_checkpoint_plan(plan, policy)
    assert with_checkpoint_selection(plan) is plan
    assert (
        with_checkpoint_selection(project.plan, preserved_tasks=frozenset({"subset"}))
        is project.plan
    )
    selection_id = checkpoint_selection_id(train.id)
    assert (
        with_checkpoint_selection(
            project.plan,
            preserved_tasks=frozenset({"subset"}),
            ready_selections=frozenset({selection_id}),
        )
        == plan
    )
    project = project.model_copy(update={"plan": plan})
    assert checkpoint_eval_stage_id(project, policy, "train", "eval") == "eval"
    bindings = checkpoint_eval_tasks(project, policy)
    assert bindings == {selection_id: train.id}
    selection = checkpoint_comparison_task(project, bindings, "eval", "train")
    assert selection is not None
    assert selection.inputs[1].resource_id == "validation"
    assert plan.tasks[0].outputs == (PlanOutput(name="final_model", kind="model"),)
    for before, after in zip(tests, plan.tasks[1:-1], strict=True):
        assert after.inputs[0].task_id == selection_id
        assert after.inputs[0].output_name == "selected_model"
        assert after.inputs[1] == before.inputs[1]


def test_independent_test_cannot_alias_the_selection_dataset():
    project = _post_training_project("final_model", ("holdout",))
    plan = with_checkpoint_selection(project.plan)
    policy = ECHOMIND_PRODUCT_PROFILE.preparation_policy
    assert policy
    validate_checkpoint_plan(plan, policy)
    aliased = tuple(
        resource.model_copy(update={"storage_path": "/workspace/validation.jsonl"})
        if resource.id == "holdout"
        else resource
        for resource in plan.resources
    )
    with pytest.raises(
        ValueError, match="holdout reuses the selection dataset validation"
    ):
        validate_checkpoint_plan(plan.model_copy(update={"resources": aliased}), policy)


def test_train_without_independent_tests_gets_a_managed_eval_stage():
    project = _post_training_project("final_model", ())
    train = project.plan.tasks[0]
    dev = PlanInput(name="dev", resource_id="validation")
    second = train.model_copy(update={"id": "second", "inputs": (dev,)})
    plan = with_checkpoint_selection(
        project.plan.model_copy(update={"tasks": (train, second)})
    )
    policy = ECHOMIND_PRODUCT_PROFILE.preparation_policy
    assert policy is not None
    validate_checkpoint_plan(plan, policy)
    assert [stage.kind for stage in plan.stages] == ["train", "eval"]
    assert [(edge.source, edge.target) for edge in plan.edges] == [("train", "eval")]
    assert checkpoint_eval_tasks(project.model_copy(update={"plan": plan}), policy) == {
        checkpoint_selection_id(train.id): train.id,
        checkpoint_selection_id(second.id): second.id,
    }
    assert with_checkpoint_selection(plan) is plan


def test_validation_eval_is_reused_even_when_test_id_matches_eval_stage():
    project = _post_training_project("final_model", ("validation", "holdout"))
    train, dev, test = project.plan.tasks
    test = test.model_copy(update={"id": "eval"})
    plan = with_checkpoint_selection(
        project.plan.model_copy(update={"tasks": (train, dev, test)})
    )
    policy = ECHOMIND_PRODUCT_PROFILE.preparation_policy
    assert policy is not None
    validate_checkpoint_plan(plan, policy)
    assert with_checkpoint_selection(plan) is plan
    _, selection, independent = plan.tasks
    assert selection.id == dev.id
    assert checkpoint_selection_validation(selection) == dev.inputs[1]
    assert independent.inputs[0].task_id == dev.id
    assert independent.inputs[0].output_name == "selected_model"
    watch = {
        "training_node": train.id,
        "config": {"node_id": "eval", "sample_data": "/workspace/validation.jsonl"},
    }
    assert (
        checkpoint_watch_task(project.model_copy(update={"plan": plan}), policy, watch)
        == selection
    )


def test_frozen_eval_binds_custom_input_to_declared_train_model():
    project = _post_training_project("final_model", ("validation", "holdout"))
    train, dev, test = project.plan.tasks
    candidate = dev.inputs[0].model_copy(update={"name": "candidate_model"})
    dev = dev.model_copy(update={"inputs": (candidate, dev.inputs[1])})
    original = project.plan.model_copy(update={"tasks": (train, dev, test)})

    plan = with_checkpoint_selection(original, frozen_reward=True)
    policy = ECHOMIND_PRODUCT_PROFILE.preparation_policy
    assert policy is not None
    validate_checkpoint_plan(plan, policy)
    _, selection, independent = plan.tasks
    assert selection.id == dev.id
    assert selection.inputs[0].evaluation_role == "model"
    assert selection.inputs[0].output_name == "final_model"
    assert independent.inputs[0].task_id == dev.id
    assert with_checkpoint_selection(plan, frozen_reward=True) is plan


@pytest.mark.parametrize("other", ["train_data", "test_dataset", "val_data"])
def test_missing_or_ambiguous_validation_cannot_start_checkpoint_eval(other):
    project = _post_training_project("final_model", ("holdout",))
    train, test = project.plan.tasks
    inputs = (PlanInput(name=other, resource_id="holdout"),)
    if other == "val_data":
        inputs += train.inputs
    train = train.model_copy(update={"inputs": inputs})
    plan = project.plan.model_copy(update={"tasks": (train, test)})
    policy = ECHOMIND_PRODUCT_PROFILE.preparation_policy
    assert policy is not None
    assert checkpoint_training_validation(plan, train) is None
    assert with_checkpoint_selection(plan) is plan
    assert not checkpoint_eval_tasks(project.model_copy(update={"plan": plan}), policy)
    with pytest.raises(ValueError, match="training_validation"):
        validate_checkpoint_plan(plan, policy)


def test_explicit_validation_split_cannot_overlap_train_or_held_out_data():
    plan = _post_training_project("final_model", ()).plan
    data = PlanInput(name="custom_data", resource_id="validation")
    spec = TrainingDataSpec(
        splits={"train": "/train.jsonl", "val": "/validation.jsonl"},
        train_fields={"messages_field": "messages"},
        split_unit="record",
    )
    train = plan.tasks[0].model_copy(update={"inputs": (data,), "training_data": spec})
    assert checkpoint_training_validation(plan, train) == data
    for role in ("train", "test"):
        overlap = spec.model_copy(
            update={"splits": {**spec.splits, role: "/workspace/validation.jsonl"}}
        )
        invalid = train.model_copy(update={"training_data": overlap})
        assert checkpoint_training_validation(plan, invalid) is None


def test_checkpoint_plan_rejects_missing_source_and_ambiguous_validation_tasks():
    policy = ECHOMIND_PRODUCT_PROFILE.preparation_policy
    assert policy is not None
    plan = _post_training_project("final_model", ("validation",)).plan
    train, dev = plan.tasks
    missing = train.model_copy(update={"outputs": ()})
    with pytest.raises(ValueError, match="model output"):
        validate_checkpoint_plan(plan.model_copy(update={"tasks": (missing,)}), policy)
    second = dev.model_copy(update={"id": "another_validation"})
    ambiguous = plan.model_copy(update={"tasks": (train, dev, second)})
    assert with_checkpoint_selection(ambiguous) is ambiguous
    with pytest.raises(ValueError, match="exactly one checkpoint Eval"):
        validate_checkpoint_plan(ambiguous, policy)


@pytest.mark.parametrize(
    "checkpoint, same_validation",
    [
        ("checkpoints", True),
        ("checkpoints", False),
        ("final_model", True),
    ],
)
def test_checkpoint_watch_for_combined_selection_without_separate_scorer(
    checkpoint,
    same_validation,
):
    project = ProjectView.model_validate(
        {
            "project_id": "project",
            "conversation_id": "chat",
            "plan_sequence": 3,
            "creation_command_id": "create",
            "plan": {
                "stages": [
                    {"id": stage, "kind": stage, "name": stage}
                    for stage in ("dataset", "train", "eval")
                ],
                "tasks": [
                    {
                        "id": "data",
                        "stage_id": "dataset",
                        "name": "Prepare data",
                        "outputs": [
                            {"name": "training_validation", "kind": "dataset"},
                            {"name": "holdout", "kind": "dataset"},
                        ],
                    },
                    {
                        "id": "train",
                        "stage_id": "train",
                        "name": "Train",
                        "kind": "train_run",
                        "inputs": [
                            {
                                "name": "training_validation",
                                "task_id": "data",
                                "output_name": "training_validation",
                            },
                        ],
                        "outputs": [
                            {"name": "checkpoints", "kind": "model"},
                            {"name": "final_model", "kind": "model"},
                        ],
                    },
                    {
                        "id": "select",
                        "stage_id": "eval",
                        "name": "Score and select",
                        "kind": "analysis",
                        "inputs": [
                            {
                                "name": "candidate_checkpoints",
                                "task_id": "train",
                                "output_name": checkpoint,
                            },
                            {
                                "name": "training_validation",
                                "task_id": "data",
                                "output_name": "training_validation"
                                if same_validation
                                else "holdout",
                            },
                        ],
                        "outputs": [
                            {"name": "selected_model", "kind": "model"},
                            {"name": "selection_report", "kind": "report"},
                        ],
                    },
                    {
                        "id": "test",
                        "stage_id": "eval",
                        "name": "Independent test",
                        "kind": "model_eval",
                        "inputs": [
                            {
                                "name": "model",
                                "task_id": "select",
                                "output_name": "selected_model",
                            },
                            {
                                "name": "dataset",
                                "task_id": "data",
                                "output_name": "holdout",
                            },
                        ],
                    },
                ],
            },
        }
    )
    policy = ECHOMIND_PRODUCT_PROFILE.preparation_policy
    assert model_evaluation_tasks(project, policy) == {"test"}
    bindings = checkpoint_eval_tasks(project, policy)
    matches = checkpoint == "checkpoints" and same_validation
    assert bindings == ({"select": "train"} if matches else {})
    for node in ("eval", "select"):
        assert checkpoint_eval_stage_id(project, policy, "train", node) == (
            "eval" if matches else None
        )
    assert checkpoint_eval_stage_id(project, policy, "train", "test") is None
    comparison = project.plan.tasks[2] if matches else None
    assert checkpoint_comparison_task(project, bindings, "eval", "train") == comparison
    assert checkpoint_evaluation_task(project, bindings, "eval", "train") == comparison


def test_legacy_model_eval_and_local_analysis_have_distinct_completion_evidence():
    tasks = [
        {
            "id": "train",
            "kind": "train_run",
            "stage_id": "train",
            "name": "Train",
            "outputs": [{"name": "merged_model"}],
        },
        {
            "id": "evaluate",
            "kind": "checkpoint_eval",
            "stage_id": "eval",
            "name": "Evaluate",
            "inputs": [
                {"name": "model", "task_id": "train", "output_name": "merged_model"},
                {"name": "val_dataset", "resource_id": "val"},
            ],
        },
        {"id": "analyze", "kind": "analysis", "stage_id": "eval", "name": "Analyze"},
        {
            "id": "select",
            "kind": "checkpoint_eval",
            "stage_id": "eval",
            "name": "Select",
            "inputs": [{"name": "predictions", "resource_id": "pred"}],
        },
    ]
    project = ProjectView.model_validate(
        {
            "project_id": "project",
            "conversation_id": "chat",
            "plan_sequence": 1,
            "creation_command_id": "create",
            "plan": {
                "tasks": tasks,
                "stages": [{"id": k, "kind": k, "name": k} for k in ("train", "eval")],
                "resources": [
                    {
                        "id": "val",
                        "name": "Validation",
                        "storage_path": "/workspace/data/val.jsonl",
                    },
                    {"id": "pred", "name": "Training predictions"},
                ],
            },
        }
    )
    required = model_evaluation_tasks(
        project, ECHOMIND_PRODUCT_PROFILE.preparation_policy
    )
    assert required == {"evaluate"}
    assert has_checkpoint_eval_stage(
        project, ECHOMIND_PRODUCT_PROFILE.preparation_policy, "train", "eval"
    )
    assert (
        checkpoint_eval_stage_id(
            project, ECHOMIND_PRODUCT_PROFILE.preparation_policy, "train", "evaluate"
        )
        == "eval"
    )
    assert (
        checkpoint_eval_stage_id(
            project, ECHOMIND_PRODUCT_PROFILE.preparation_policy, "train", "predictions"
        )
        is None
    )
    candidate = project.plan.tasks[1]
    bindings = {candidate.id: "train"}
    assert candidate.report_output is None
    assert checkpoint_evaluation_task(project, bindings, "eval", "train") == candidate
    assert checkpoint_evaluation_task(project, bindings, "eval", "other") is None
    assert checkpoint_evaluation_task(project, bindings, "other", "train") is None
    second = candidate.model_copy(update={"id": "compare_second_checkpoint"})
    two_candidates = project.model_copy(
        update={
            "plan": project.plan.model_copy(
                update={"tasks": (*project.plan.tasks, second)}
            )
        }
    )
    bindings[second.id] = "train"
    assert checkpoint_evaluation_task(two_candidates, bindings, "eval", "train") is None
    assert (
        checkpoint_evaluation_task(
            two_candidates, bindings, "eval", "train", node_id=second.id
        )
        == second
    )
    comparison = project.plan.tasks[2].model_copy(
        update={
            "inputs": (
                PlanInput(name="scores", task_id=candidate.id, output_name="scores"),
            ),
            "outputs": (PlanOutput(name="report", kind="report"),),
        }
    )
    owners = {
        comparison.id: comparison,
        candidate.id: candidate.model_copy(
            update={"outputs": (PlanOutput(name="scores", kind="report"),)}
        ),
    }
    with_comparison = two_candidates.model_copy(
        update={
            "plan": two_candidates.plan.model_copy(
                update={
                    "tasks": tuple(
                        owners.get(task.id, task) for task in two_candidates.plan.tasks
                    )
                }
            )
        }
    )
    assert (
        checkpoint_evaluation_task(
            with_comparison, bindings, "eval", "train", node_id=second.id
        )
        == second
    )
    assert has_checkpoint_eval_stage(
        two_candidates, ECHOMIND_PRODUCT_PROFILE.preparation_policy, "train", "eval"
    )
    second_data = second.inputs[1].model_copy(update={"resource_id": "pred"})
    second = second.model_copy(update={"inputs": (second.inputs[0], second_data)})
    different_datasets = project.model_copy(
        update={
            "plan": project.plan.model_copy(
                update={"tasks": (*project.plan.tasks, second)}
            )
        }
    )
    assert not has_checkpoint_eval_stage(
        different_datasets, ECHOMIND_PRODUCT_PROFILE.preparation_policy, "train", "eval"
    )
    assert (
        checkpoint_eval_stage_id(
            different_datasets,
            ECHOMIND_PRODUCT_PROFILE.preparation_policy,
            "train",
            "eval",
        )
        is None
    )
    assert (
        checkpoint_eval_stage_id(
            different_datasets,
            ECHOMIND_PRODUCT_PROFILE.preparation_policy,
            "train",
            "evaluate",
        )
        == "eval"
    )
    for train, holdout in (
        (
            project.plan.tasks[0],
            second.model_copy(
                update={
                    "inputs": (
                        *second.inputs,
                        PlanInput(
                            name="selection", task_id=candidate.id, output_name="scores"
                        ),
                    )
                }
            ),
        ),
        (
            project.plan.tasks[0].model_copy(
                update={
                    "inputs": (
                        PlanInput(name="training_validation", resource_id="val"),
                    )
                }
            ),
            second,
        ),
    ):
        select_then_test = project.model_copy(
            update={
                "plan": project.plan.model_copy(
                    update={"tasks": (train, candidate, holdout)},
                )
            }
        )
        policy = ECHOMIND_PRODUCT_PROFILE.preparation_policy
        assert checkpoint_eval_tasks(select_then_test, policy) == {
            candidate.id: "train"
        }
        assert (
            checkpoint_eval_stage_id(select_then_test, policy, "train", "eval")
            == "eval"
        )
        assert (
            checkpoint_eval_stage_id(select_then_test, policy, "train", holdout.id)
            is None
        )
    rows = [
        {"id": t["id"], "stage_id": t["stage_id"], "business_status": "completed"}
        for t in tasks
    ]
    rows[0]["verified_outputs"] = {"merged_model": "/workspace/models/merged"}
    task = project.plan.tasks[1]
    dataset = "/data/val.jsonl"
    validate_evaluation_inputs(project, task, rows, "/models/merged", dataset)
    for model, data, error in [
        ("/models/base", dataset, "merged"),
        ("/models/merged", "/data/train.jsonl", "val.jsonl"),
    ]:
        with pytest.raises(ValueError, match=error):
            validate_evaluation_inputs(project, task, rows, model, data)
    with pytest.raises(ValueError, match="Verify train.merged_model"):
        validate_evaluation_inputs(project, task, [], "/models/merged", dataset)
    custom = task.model_copy(
        update={
            "inputs": tuple(
                item.model_copy(
                    update={
                        "name": "weights" if item.task_id else "records",
                        "evaluation_role": "model" if item.task_id else "dataset",
                    }
                )
                for item in task.inputs
            )
        }
    )
    validate_evaluation_inputs(
        project, custom, rows, "/models/merged", dataset, require_bindings=True
    )
    with pytest.raises(ValueError, match="records"):
        validate_evaluation_inputs(
            project, custom, rows, "/models/merged", "/other", require_bindings=True
        )
    selected_task = task.model_copy(
        update={
            "inputs": tuple(
                item.model_copy(update={"output_name": "policy"})
                if item.task_id
                else item
                for item in task.inputs
            )
        }
    )
    selected = "/workspace/models/run/actor/best"
    training = {
        **rows[0],
        "verified_outputs": {
            "policy": "/workspace/models/run",
            "selected_checkpoint": selected,
        },
    }
    validate_evaluation_inputs(project, selected_task, [training], selected, dataset)
    validate_evaluation_inputs(
        project, selected_task, [training], "/models/run", dataset
    )
    for wrong in (
        "/workspace/models/run/actor/other",
        "/workspace/models/other/checkpoint-6",
    ):
        with pytest.raises(ValueError, match="requires"):
            validate_evaluation_inputs(
                project, selected_task, [training], wrong, dataset
            )
    with pytest.raises(ValueError, match="requires"):
        validate_evaluation_inputs(
            project, selected_task, [training], selected, "/data/train.jsonl"
        )
    score = PipelineRun(
        run_id=uuid4(),
        conversation_id="chat",
        task_id="1272",
        definition={"kind": "prediction_evaluation", "input_path": "/training"},
        fingerprint="test",
        output_dir="/result",
    )
    resume: JsonObject = {
        "operation": "resume",
        "resume_run_id": str(score.run_id),
        "input_path": dataset,
    }
    with pytest.raises(ValueError, match="inference"):
        submission_paths("df_submit_evaluation", resume, {str(score.run_id): score})
    runs = tuple(plan_executions(project, rows))
    snapshot = ConversationSnapshot(
        conversation_id="chat",
        capabilities=HarnessCapabilities(),
        experiment_executions=runs,
    )
    unbound = with_platform_states(snapshot, required).experiment_executions
    assert unbound and unbound[1].state == "needs_input"
    linked = runs[1].model_copy(update={"platform_task_id": "1272"})
    snapshot = snapshot.model_copy(
        update={"experiment_executions": (runs[0], linked, *runs[2:])}
    )
    views = with_platform_states(snapshot, required, [score]).experiment_executions
    assert views and [r.state for r in views] == [
        "succeeded",
        "needs_input",
        "succeeded",
        "succeeded",
    ]
    inference = score.model_copy(
        update={
            "definition": {
                "inference": {"model_path": "/models/merged"},
                "input_path": dataset,
            }
        }
    )
    assert submission_paths(
        "df_submit_evaluation", resume, {str(inference.run_id): inference}
    ) == ("/models/merged", dataset)
    completed = with_platform_states(
        snapshot, required, [inference]
    ).experiment_executions
    assert completed and completed[1].state == "succeeded"


def _training_export_project(input_name: str) -> ProjectView:
    return ProjectView.model_validate(
        {
            "project_id": "project",
            "conversation_id": "chat",
            "plan_sequence": 1,
            "creation_command_id": "create",
            "plan": {
                "stages": [
                    {"id": "dataset", "kind": "dataset", "name": "Data"},
                    {"id": "train", "kind": "train", "name": "Train"},
                    {"id": "eval", "kind": "eval", "name": "Eval"},
                ],
                "tasks": [
                    {
                        "id": "data",
                        "stage_id": "dataset",
                        "name": "Data",
                        "outputs": [
                            {"name": "export", "kind": "dataset"},
                            {"name": "summary", "kind": "report"},
                        ],
                    },
                    {
                        "id": "train",
                        "stage_id": "train",
                        "name": "Train",
                        "training_data": {
                            "splits": {"train": "/workspace/planned.jsonl"},
                            "train_fields": {"messages_field": "messages"},
                            "split_unit": "record",
                            "allow_train_oversampling": True,
                        },
                        "inputs": [
                            {
                                "name": input_name,
                                "task_id": "data",
                                "output_name": "export",
                            },
                            {
                                "name": "notes",
                                "task_id": "data",
                                "output_name": "summary",
                            },
                        ],
                    },
                ],
            },
        }
    )


@pytest.mark.parametrize("input_name", ["train_data", "examples_for_fit"])
def test_training_context_uses_only_current_registered_dataset_output_paths(input_name):
    project = _training_export_project(input_name)
    task = project.plan.tasks[1]
    run = ExperimentExecutionView(
        run_id="data:1",
        project_id="project",
        plan_sequence=1,
        task_id="data",
        task_name="Data",
        stage_id="dataset",
        role_id="main",
        state="succeeded",
        report_state="ready",
        plan_attempt=1,
        delivery_outputs={"export": "/workspace/studio/train.jsonl"},
    )
    spec = resolved_training_data(project, task, (run,))
    assert spec is not None and task.training_data is not None
    assert spec.splits == {"train": "/workspace/studio/train.jsonl"}
    assert spec.train_fields == task.training_data.train_fields
    assert spec.allow_train_oversampling
    assert dataset_oversampling_policy(project.plan, "data") is True
    assert task.training_data.splits == {"train": "/workspace/planned.jsonl"}
    for changes in (
        {"project_id": "other"},
        {"plan_sequence": 2},
        {"role_id": "other"},
        {"report_state": "failed"},
    ):
        assert (
            resolved_training_data(project, task, (run.model_copy(update=changes),))
            == task.training_data
        )
    retry = run.model_copy(
        update={"run_id": "data:2", "plan_attempt": 2, "state": "failed"}
    )
    assert resolved_training_data(project, task, (run, retry)) == task.training_data


def test_training_export_cannot_be_inferred_from_an_independent_test():
    plan = _training_export_project("examples").plan
    train = plan.tasks[1]
    test = ExperimentTask(
        id="test",
        stage_id="eval",
        kind="model_eval",
        name="Test",
        inputs=(PlanInput(name="dataset", task_id="data", output_name="export"),),
    )
    plan = plan.model_copy(update={"tasks": (*plan.tasks, test)})
    assert training_dataset_inputs(plan, train) == {}
    with pytest.raises(ValueError, match="input resources"):
        training_dataset_inputs(plan, train, reviewing=True)


@pytest.mark.parametrize("name", ["validation", "test_data", "eval_dataset"])
def test_training_export_excludes_held_out_inputs(name):
    plan = _training_export_project(name).plan
    assert training_dataset_inputs(plan, plan.tasks[1]) == {}
    assert dataset_oversampling_policy(plan, "data") is None


def test_custom_export_does_not_replace_a_direct_training_source():
    plan = _training_export_project("examples").plan
    source = PlanResource(id="raw", name="Raw", storage_path="/workspace/planned.jsonl")
    task = plan.tasks[1]
    inputs = (*task.inputs, PlanInput(name="original", resource_id=source.id))
    train = task.model_copy(update={"inputs": inputs})
    plan = plan.model_copy(
        update={"resources": (source,), "tasks": (plan.tasks[0], train)}
    )
    assert training_dataset_inputs(plan, train, reviewing=True) == {}
    assert dataset_oversampling_policy(plan, "data") is None


def test_independent_test_cannot_use_an_evaluation_report_as_its_model():
    selection = ExperimentTask(
        id="selection",
        stage_id="eval",
        name="Selection",
        kind="checkpoint_eval",
        outputs=(PlanOutput(name="result", kind="evaluation"),),
    )
    test = ExperimentTask(
        id="test",
        stage_id="eval",
        name="Test",
        kind="model_eval",
        inputs=(
            PlanInput(name="selected_model", task_id="selection", output_name="result"),
            PlanInput(name="dataset", resource_id="test"),
        ),
    )
    with pytest.raises(ValueError, match="bind a model output"):
        validate_evaluation_task_bindings((test,), known_tasks=(selection, test))
    selected_model = selection.model_copy(
        update={"outputs": (PlanOutput(name="result", kind="model"),)}
    )
    validate_evaluation_task_bindings((test,), known_tasks=(selected_model, test))


@pytest.mark.parametrize("role", ["model", "dataset"])
def test_evaluation_rejects_mixed_bindings_before_execution(role):
    task = ExperimentTask(
        id="combined_eval",
        stage_id="eval",
        kind="model_eval",
        name="Combined evaluation",
        inputs=(
            PlanInput(name="candidate", evaluation_role="model", resource_id="model"),
            PlanInput(name="test", evaluation_role="dataset", resource_id="test"),
            PlanInput(name="other", evaluation_role=role, resource_id="other"),
        ),
    )
    with pytest.raises(ValueError, match=f"multiple {role} inputs"):
        validate_evaluation_task_bindings((task,))
    separate = task.model_copy(update={"inputs": task.inputs[:2]})
    comparison = task.model_copy(update={"kind": "analysis"})
    validate_evaluation_task_bindings((separate, comparison))
