from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace

import pytest

from pyromind_agent_server import echomind_consolidation
from pyromind_agent_server.echomind_consolidation import (
    apply_consolidation,
    compile_consolidation,
    consolidation_context,
)
from pyromind_agent_server.echomind_consolidation_references import (
    consolidation_evaluation_reference,
)
from pyromind_agent_server.echomind_native_evaluation import (
    native_consolidation_evaluations,
    native_evaluation_runtime,
)
from pyromind_agent_server.echomind_projects import SERVING_MODEL_INPUT, ProjectStore
from pyromind_agent_server.echomind_publication import (
    ProjectPublicationService,
    PublicationValidationError,
    PublishedGraph,
    compile_working_graph,
)
from pyromind_agent_server.echomind_script_consolidation import (
    ConsolidationCompilation,
    save_script_compilation,
)
from pyromind_agent_server.echomind_storage import canonical_sha256
from pyromind_common.platform.workflow_replay import (
    prepare_replay_binding,
    replay_runtime_config,
)
from pyromind_runtime.application.consolidation_evidence import (
    select_consolidation_evidence,
)
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.preparation import ProjectView
from pyromind_runtime.domain.task_correlation import ProjectTaskReference
from pyromind_runtime.infrastructure.file_product_store import FileProductStore
from pyromind_runtime.infrastructure.sqlite_checkpoint_evaluations import (
    CheckpointEvaluations,
)

from ..pyromind_runtime.test_echomind_consolidation import (
    _dataset_receipt,
    project as project,
    proposal as proposal,
)
from ..pyromind_runtime.test_native_evaluation_evidence import (
    approved_evidence as approved_evidence,
    evidence_store as evidence_store,
    inference_graph as inference_graph,
    native_evidence as native_evidence,
)


@pytest.fixture(params=["comparison"])
def evaluation_shape(request):
    return request.param


@pytest.fixture(params=[None])
def native_setup(
    native_evidence, project, tmp_path, monkeypatch, request, evaluation_shape
):
    store, approved, original = native_evidence
    project = ProjectStore(tmp_path).save(
        project.model_copy(
            update={
                "project": project.project.model_copy(
                    update={"conversation_id": approved.conversation_id}
                )
            }
        )
    )
    scope = {
        "owner": "42",
        "conversation": approved.conversation_id,
        "project": project.project.project_id,
        "route": project.project.cluster,
    }
    approved_data = approved.model_dump(mode="json")
    approved_data.update(project_id=scope["project"], cluster=scope["route"])
    approved_data["plan"]["stages"].insert(
        0, {"id": "dataset", "name": "Dataset", "kind": "dataset"}
    )
    approved_data["plan"]["tasks"].insert(
        0, {"id": "prepare", "name": "Prepare", "stage_id": "dataset"}
    )
    approved_data["plan"]["resources"][1]["storage_path"] = (
        "/workspace/data/fixed.jsonl"
    )
    if evaluation_shape != "comparison":
        approved_data["plan"]["tasks"] = [
            task
            for task in approved_data["plan"]["tasks"]
            if task.get("kind") != "analysis"
        ]
        direct = next(
            task
            for task in approved_data["plan"]["tasks"]
            if task["stage_id"] == "eval"
        )
        direct.update(id="eval_final", kind="model_eval")
        policy = store.preparation_policy()
        (node,) = policy.workflow_nodes
        (model_task,) = node.tasks
        store.preparation_policy.return_value = policy.model_copy(
            update={
                "workflow_nodes": (
                    node.model_copy(
                        update={
                            "tasks": (
                                model_task.model_copy(update={"id": "model_eval"}),
                            )
                        }
                    ),
                )
            }
        )
        if evaluation_shape in {"explicit", "ambiguous"}:
            approved_data["plan"]["tasks"].append({**direct, "id": "eval_other"})
    approved = ProjectView.model_validate(approved_data)
    snapshot = store.load_snapshot.return_value
    tasks = tuple(
        task.model_copy(
            update={
                "correlation": task.correlation.model_copy(
                    update={
                        "cluster": scope["route"],
                        "signature": "a" * 64,
                        "execution": ProjectTaskReference(
                            project_id=scope["project"],
                            plan_sequence=3,
                            task_id="prepare",
                            attempt=1,
                        )
                        if task.task_id == "10"
                        else (
                            task.correlation.execution.model_copy(
                                update={"project_id": scope["project"]}
                            )
                        ),
                    }
                )
            }
        )
        for task in snapshot.external_tasks
    )
    dataset_run = snapshot.experiment_executions[0].model_copy(
        update={
            "project_id": scope["project"],
            "run_id": f"{scope['project']}:prepare:1",
            "task_id": "prepare",
            "task_name": "Prepare",
            "stage_id": "dataset",
            "platform_task_id": "10",
            "platform_task_ids": ("10",),
        }
    )
    store.load_snapshot.return_value = snapshot.model_copy(
        update={
            "external_tasks": tasks,
            "experiment_executions": (
                dataset_run,
                *tuple(
                    run.model_copy(
                        update={
                            "project_id": scope["project"],
                            "run_id": (
                                f"{scope['project']}:{run.task_id}:{run.plan_attempt}"
                            ),
                        }
                    )
                    for run in snapshot.experiment_executions
                ),
            ),
        }
    )
    receipts = store.load_workflow_execution_requests.return_value
    by_id = {task.task_id: task for task in tasks}
    for key, receipt in receipts.items():
        receipts[key] = receipt.model_copy(
            update={
                "correlation": by_id[receipt.task_id].correlation,
                "dataset_recipe": _dataset_receipt(
                    scope["conversation"], "/workspace/images"
                ).dataset_recipe
                if receipt.task_id == "10"
                else None,
            }
        )
    dataset = receipts.pop("10")
    receipts["sdk:10"] = dataset.model_copy(update={"request_id": "sdk:10"})
    root = tmp_path / "conversations"
    directory = root / scope["conversation"]
    directory.mkdir(parents=True)
    FileProductStore(directory).create(
        store.load_snapshot(),
        user_id="42",
        preparation_policy=store.preparation_policy(),
    )
    monkeypatch.setattr(echomind_consolidation, "FileProductStore", lambda _: store)
    config = original.config.model_copy(
        update={
            "training_run": f"{scope['project']}:train:1",
            "sample_data": "/workspace/data/fixed.jsonl",
            "node_id": "eval_final" if evaluation_shape == "explicit" else "eval",
        }
    )
    script = b"print('score the frozen dataset')\n"
    ledger = CheckpointEvaluations(root)
    ledger_scope = dict(scope)
    if request.param is not None:
        ledger_scope[request.param] = "other"
    ledger.watch(
        **ledger_scope,
        training_run=config.training_run,
        training_node="train",
        directory="/workspace/train",
        config={"node_id": config.node_id, "managed": True},
    )
    attempt, _ = ledger.register(
        **ledger_scope,
        training_run=config.training_run,
        node=config.node_id,
        checkpoint=config.checkpoint,
        step=config.step,
        kind="checkpoint",
        attempt=config.attempt,
        config=config.model_dump(mode="json"),
    )
    ledger.record(
        attempt,
        {
            "phase": "report_ready",
            "job_id": 8,
            "run_id": 20,
            "script_sha256": sha256(script).hexdigest(),
            "report_path": "/evaluations/reports/run-20/report.html",
            "metrics_path": "/evaluations/reports/run-20/metrics.json",
            "verified_execution": {
                "run_id": 20,
                "training_run": config.training_run,
                "stage": config.node_id,
                "step": config.step,
                "checkpoint": config.checkpoint,
                "model_path": config.model_path,
            },
        },
    )
    (watch,) = ledger.watches(ledger_scope["owner"], ledger_scope["route"])
    ledger.record_summary(
        watch,
        {
            "selected_step": config.step,
            "selected_model": config.model_path,
            "attempt_ids": [attempt],
            "path": "/evaluations/reports/comparison.json",
        },
    )
    return SimpleNamespace(
        root=root,
        store=store,
        approved=approved,
        project=project,
        script=script,
        evaluation_shape=evaluation_shape,
        context=RequestContext(user_id="42", x_cluster=scope["route"]),
    )


@pytest.fixture
def context(native_setup):
    case = native_setup
    return consolidation_context(
        case.project, case.root, approved_project=case.approved
    )


@pytest.mark.parametrize("approved_evidence", ["workflow_run"], indirect=True)
@pytest.mark.parametrize("evaluation_shape", ["comparison", "direct"], indirect=True)
def test_native_recipe_compiles_adopts_and_passes_production_validation(
    native_setup,
    context,
    proposal,
    tmp_path,
):
    case = native_setup
    (native,) = native_consolidation_evaluations(case.root, case.approved)
    evidence = select_consolidation_evidence(
        case.store, approved_project=case.approved, native_evaluations=[native]
    )
    assert context.evidence == evidence
    assert evidence.eval.native_evaluation == native
    assert native.task_id == (
        "eval_final" if case.evaluation_shape == "direct" else "comparison"
    )
    assert evidence.eval.task_id == "20" and "sdk:30" not in (
        case.store.load_workflow_execution_requests()
    )
    reference = consolidation_evaluation_reference(
        None,
        evidence,
        case.context,
        store=case.store,
        read_asset=lambda _: case.script,
    )
    runtime = native_evaluation_runtime(native)
    assert reference["runtime_candidate"] == runtime
    assets = reference["assets"]
    assert isinstance(assets, dict)
    scoring_script = assets["scoring_script"]
    assert isinstance(scoring_script, dict)
    assert scoring_script["sha256"] == sha256(case.script).hexdigest()
    proposal = proposal.model_copy(update={"evaluator_runtime": runtime})
    compile_consolidation(case.project, context, proposal)
    projects = ProjectStore(tmp_path)
    save_script_compilation(
        projects,
        case.project,
        context,
        ConsolidationCompilation(
            evidence_sha256=context.evidence_sha256,
            proposal=proposal,
            stages=(),
            blockers=(),
            assets={"eval": reference["assets"]},
        ),
        case.root,
    )
    adopted = apply_consolidation(
        projects,
        case.project,
        conversations_root=case.root,
        task_ids={},
        proposal=proposal,
        expected_proposal_sha256=canonical_sha256(proposal.model_dump(mode="json")),
        approved_project=case.approved,
    )
    published = ProjectPublicationService(tmp_path).publish(
        project=adopted, published_by="42", publication_mode="production"
    )
    evaluator = next(node for node in published.nodes if node.type == "evaluator")
    assert evaluator.config["evaluator_runtime"] == runtime
    assert runtime["checkpoint_mode"] == "all_saved"
    train = next(node for node in published.nodes if node.type == "train")
    assert train.config["train_runtime"]["checkpoint_evaluation"] is True


@pytest.mark.parametrize("approved_evidence", ["workflow_run"], indirect=True)
def test_serving_model_opt_in_freezes_train_replay_and_eval_slots(
    native_setup, context, proposal
):
    graph = {
        "nodes": [
            {"id": name, "data": {"nodeType": kind, "config": configuration}}
            for name, kind, configuration in (
                ("base", "ModelConfigBuilderNode", {"model_path": context.base_model}),
                (
                    "data",
                    "DatasetConfigBuilderNode",
                    {
                        "train_data_path": "/workspace/train",
                        "val_data_path": "/workspace/validation",
                    },
                ),
                ("settings", "TrainingConfigBuilderNode", {}),
                ("wandb", "PyroMindWandbConfigBuilderNode", {}),
                ("lora", "LoraConfigBuilderNode", {}),
                ("trainer", "ModelTrainSFTNode", {"output_path": "/workspace/output"}),
            )
        ],
        "edges": [
            {
                "source": source,
                "sourceHandle": port,
                "target": "trainer",
                "targetHandle": port,
            }
            for source, port in (
                ("base", "model_config"),
                ("data", "dataset_config"),
                ("settings", "training_config"),
                ("wandb", "wandb_config"),
                ("lora", "lora_config"),
            )
        ],
    }
    replay = prepare_replay_binding(
        graph,
        workflow_bindings={
            "nodes[1].data.config.train_data_path": "train_dataset",
            "nodes[1].data.config.val_data_path": "validation_dataset",
        },
        original_inputs={
            "train_dataset": "/workspace/train",
            "validation_dataset": "/workspace/validation",
            "output_uri": "/workspace/output",
        },
        output_uri="/workspace/runs/{graph_run_id}/model",
        output_node_id="trainer",
    )
    context = context.model_copy(
        update={
            "evidence": context.evidence.model_copy(
                update={
                    "train": context.evidence.train.model_copy(
                        update={"definition_sha256": f"sha256:{replay.workflow_sha256}"}
                    ),
                }
            )
        }
    )
    native = context.evidence.eval.native_evaluation
    assert native is not None
    legacy_proposal = proposal.model_copy(
        update={
            "train_runtime": replay_runtime_config(graph, replay),
            "evaluator_runtime": native_evaluation_runtime(native),
        }
    )
    assert "follow_serving_model" not in legacy_proposal.model_dump(mode="json")

    def compile_project(reviewed):
        project = native_setup.project
        adopted = compile_consolidation(project, context, reviewed)
        return project.model_copy(
            update={"graph": project.graph.model_copy(update={"nodes": adopted.nodes})}
        )

    legacy = compile_working_graph(
        compile_project(legacy_proposal), publication_mode="production"
    )
    opted_in = compile_project(
        legacy_proposal.model_copy(update={"follow_serving_model": True})
    )
    debug = compile_working_graph(opted_in)
    production = compile_working_graph(opted_in, publication_mode="production")
    assert production.content_sha256 != legacy.content_sha256
    for draft in (legacy, debug):
        for node in draft.nodes:
            if node.type in {"train", "evaluator"}:
                assert node.inputs["base_model"].binding.kind == "literal"
                assert node.inputs["base_model"].binding.value == context.base_model
    for node in production.nodes:
        if node.type in {"train", "evaluator"}:
            assert node.inputs["base_model"].binding.kind == "runtime_slot"
            assert node.inputs["base_model"].binding.name == SERVING_MODEL_INPUT

    train = next(node for node in production.nodes if node.type == "train")
    runtime = train.config["train_runtime"]
    assert runtime["workflow"] == graph
    assert runtime["replay_binding"]["workflow_sha256"] == replay.workflow_sha256
    assert (
        runtime["workflow_bindings"]["nodes[0].data.config.model_path"] == "base_model"
    )
    assert (
        runtime["replay_binding"]["original_inputs"]["base_model"] == context.base_model
    )

    snapshot = {
        "release_id": production.candidate_release_id,
        "project_id": production.project_id,
        "source_graph_id": production.source_graph_id,
        "source_graph_digest": production.source_graph_digest,
        "runtime_requirements": production.runtime_requirements,
        "promotion_policy": production.promotion_policy,
        "publication_mode": "production",
        "edges": production.edges,
        "published_by": "42",
    }
    PublishedGraph.build(**snapshot, nodes=production.nodes)
    legacy_evaluator = next(node for node in legacy.nodes if node.type == "evaluator")
    with pytest.raises(PublicationValidationError, match="must both bind"):
        PublishedGraph.build(
            **snapshot,
            nodes=[
                legacy_evaluator if node.type == "evaluator" else node
                for node in production.nodes
            ],
        )

    wrong_train = train.model_copy(
        update={
            "config": {
                **train.config,
                "train_runtime": {
                    **runtime,
                    "workflow_bindings": replay.workflow_bindings,
                },
            }
        }
    )
    with pytest.raises(
        PublicationValidationError, match="does not use its base_model input"
    ):
        PublishedGraph.build(
            **snapshot,
            nodes=[
                wrong_train if node.type == "train" else node
                for node in production.nodes
            ],
        )


@pytest.mark.parametrize("approved_evidence", ["workflow_run"], indirect=True)
@pytest.mark.parametrize("evaluation_shape", ["explicit", "ambiguous"], indirect=True)
def test_native_watch_requires_an_unambiguous_direct_task(native_setup):
    case = native_setup
    selected = native_consolidation_evaluations(case.root, case.approved)
    if case.evaluation_shape == "explicit":
        assert len(selected) == 1 and selected[0].task_id == "eval_final"
    else:
        assert selected == ()


@pytest.mark.parametrize("approved_evidence", ["workflow_run"], indirect=True)
@pytest.mark.parametrize(
    "native_setup", ["owner", "conversation", "project", "route"], indirect=True
)
def test_native_ledger_is_scoped_to_the_approved_project(native_setup):
    assert (
        native_consolidation_evaluations(native_setup.root, native_setup.approved) == ()
    )


@pytest.mark.parametrize("approved_evidence", ["workflow_run"], indirect=True)
def test_native_reference_rejects_changed_script_and_request_scope(native_setup):
    case = native_setup
    (native,) = native_consolidation_evaluations(case.root, case.approved)
    evidence = select_consolidation_evidence(
        case.store, approved_project=case.approved, native_evaluations=[native]
    )
    for context in (
        replace(case.context, user_id="other"),
        replace(case.context, x_cluster="other"),
    ):
        with pytest.raises(ValueError, match="another"):
            consolidation_evaluation_reference(
                None, evidence, context, read_asset=lambda _: case.script
            )
    with pytest.raises(ValueError, match="scoring script has changed"):
        consolidation_evaluation_reference(
            None, evidence, case.context, read_asset=lambda _: b"print('changed')\n"
        )
