from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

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
from pyromind_agent_server.echomind_consolidation_replay import ReplayAssetReader
from pyromind_agent_server.echomind_cutover import (
    finish_cutover_release,
    stage_cutover_release,
)
from pyromind_agent_server.echomind_deployment_release import (
    deployment_training_release,
)
from pyromind_agent_server.echomind_native_evaluation import (
    native_consolidation_evaluations,
    native_evaluation_runtime,
)
from pyromind_agent_server.echomind_projects import (
    SERVING_MODEL_INPUT,
    ProjectInfo,
    ProjectStore,
)
from pyromind_agent_server.echomind_publication import (
    ProjectPublicationService,
    PublicationStore,
    PublicationValidationError,
    PublishedGraph,
    compile_working_graph,
    validate_for_publication,
)
from pyromind_agent_server.echomind_release_management import ReleaseManager
from pyromind_agent_server.echomind_release_versions import DraftProjectStore
from pyromind_agent_server.echomind_runtime_slots import (
    RuntimeHealth,
    RuntimeSlot,
    RuntimeSlotStore,
    ServingInferenceRuntime,
    TracerBufferConfig,
    TracerRuntime,
)
from pyromind_agent_server.echomind_script_consolidation import (
    ConsolidationCompilation,
    save_script_compilation,
)
from pyromind_agent_server.echomind_storage import canonical_sha256, project_directory
from pyromind_common.platform.workflow_replay import (
    prepare_replay_binding,
    replay_runtime_config,
)
from pyromind_runtime.application.checkpoint_summary import comparison_evidence
from pyromind_runtime.application.consolidation_evidence import (
    select_consolidation_evidence,
)
from pyromind_runtime.application.model_evaluation_plan import (
    uses_managed_checkpoint_eval,
    with_checkpoint_selection,
)
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.dashboards import DashboardContext, DashboardTemplate
from pyromind_runtime.domain.echomind_deployments import DeploymentConflictError
from pyromind_runtime.domain.preparation import ProjectView
from pyromind_runtime.domain.task_correlation import ProjectTaskReference
from pyromind_runtime.infrastructure.file_dashboard_store import FileDashboardStore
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
from .test_echomind_runtime_contract_upgrade import _ready_test_slot


_REWARD = b'{"judge_kind":"code"}'
_VALIDATION = b'{"id":"case","answer":"yes"}'
_ORDER = ["mean_overall_score", "pass_rate"]


@pytest.fixture(params=["comparison"])
def evaluation_shape(request):
    return request.param


@pytest.fixture(params=[None])
def native_setup(
    native_evidence, project, tmp_path, monkeypatch, request, evaluation_shape
):
    store, approved, original = native_evidence
    if evaluation_shape == "reward":
        evaluator = next(n for n in project.graph.nodes if n.type == "evaluator")
        evaluator.config["resources"].append(
            {"id": "test", "uri": "/workspace/data/test.jsonl"}
        )
        evaluator.config["tasks"].append(
            {"id": "test", "inputs": [{"name": "eval_data", "resource_id": "test"}]}
        )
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
    if evaluation_shape == "reward":
        train = next(t for t in approved_data["plan"]["tasks"] if t["id"] == "train")
        train["inputs"] = [{"name": "training_validation", "resource_id": "data"}]
        approved_data["reward_bundle"] = {
            "approval_id": "approved",
            "manifest_digest": sha256(_REWARD).hexdigest(),
            "snapshot": {"storage_ref": "/reward"},
            "cluster": scope["route"],
        }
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
    if approved.reward_bundle:
        plan = with_checkpoint_selection(approved.plan, frozen_reward=True)
        approved = approved.model_copy(update={"plan": plan})
        assert uses_managed_checkpoint_eval(approved)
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
    reward = approved.reward_bundle
    binding = (
        {"frozen_reward": reward.approval_result()["frozen_reward"]} if reward else {}
    )
    config = original.config.model_copy(
        update={
            **binding,
            "training_run": f"{scope['project']}:train:1",
            "sample_data": "/workspace/data/fixed.jsonl",
            "node_id": "eval_final"
            if evaluation_shape in {"explicit", "reward"}
            else "eval",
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
        config={"node_id": config.node_id, "managed": True, **binding},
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
            **(
                {
                    "reward_manifest_sha256": reward.manifest_digest,
                    "dataset_sha256": sha256(_VALIDATION).hexdigest(),
                    "verified_sample_ids_sha256": sha256(b'["case"]').hexdigest(),
                    "aggregate_metrics": {
                        "mean_overall_score": 0.9,
                        "pass_rate": 1,
                        "ranking_order": _ORDER,
                    },
                }
                if reward
                else {}
            ),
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
    comparison = {}
    if reward:
        rows = ledger.attempts(**ledger_scope)
        steps = ledger.remember_watch_steps(watch, {config.step})
        comparison = {
            "reports": comparison_evidence(watch, rows, steps),
            "ranking_order": _ORDER,
        }
    elif evaluation_shape == "direct":
        comparison = {"ranking_order": ["-loss", "accuracy"]}
    ledger.record_summary(
        watch,
        {
            "selected_step": config.step,
            "selected_model": config.model_path,
            "attempt_ids": [attempt],
            "path": "/evaluations/reports/comparison.json",
            **comparison,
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
@pytest.mark.parametrize("evaluation_shape", ["reward"], indirect=True)
def test_consolidation_hashes_shared_validation_without_reading_it(
    native_setup, context
):
    native = context.evidence.eval.native_evaluation
    assert native is not None
    files = {
        native.script_uri.removeprefix("/workspace"): native_setup.script,
        "/reward/manifest.json": _REWARD,
    }
    reader = Mock(
        read=Mock(side_effect=files.__getitem__),
        file_sha256=Mock(return_value=sha256(_VALIDATION).hexdigest()),
    )
    read = ReplayAssetReader(lambda: reader)
    consolidation_evaluation_reference(
        None, context.evidence, native_setup.context, read_asset=read
    )
    reader.file_sha256.assert_called_once_with("/data/fixed.jsonl")
    reader.file_sha256.return_value = sha256(b"changed").hexdigest()
    with pytest.raises(ValueError, match="validation dataset"):
        consolidation_evaluation_reference(
            None, context.evidence, native_setup.context, read_asset=read
        )


@pytest.mark.parametrize("approved_evidence", ["workflow_run"], indirect=True)
def test_native_release_contract_uses_verified_dataset_without_static_graph_input(
    native_setup,
):
    case = native_setup
    graph = case.project.graph
    nodes = [
        node.model_copy(update={"config": {**node.config, "tasks": []}})
        if node.type == "evaluator"
        else node
        for node in graph.nodes
    ]
    project = case.project.model_copy(
        update={"graph": graph.model_copy(update={"nodes": nodes})}
    )

    context = consolidation_context(project, case.root, approved_project=case.approved)

    assert context.validation_dataset == "/workspace/data/fixed.jsonl"
    assert context.evidence.eval.native_evaluation is not None


@pytest.mark.parametrize("approved_evidence", ["workflow_run"], indirect=True)
@pytest.mark.parametrize(
    "evaluation_shape", ["comparison", "direct", "reward"], indirect=True
)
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
        "comparison" if case.evaluation_shape == "comparison" else "eval_final"
    )
    assert evidence.eval.task_id == "20" and "sdk:30" not in (
        case.store.load_workflow_execution_requests()
    )
    files = {
        native.script_uri: case.script,
        "/workspace/reward/manifest.json": _REWARD,
        "/workspace/data/fixed.jsonl": _VALIDATION,
    }
    reference = consolidation_evaluation_reference(
        None,
        evidence,
        case.context,
        store=case.store,
        read_asset=files.__getitem__,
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
    if case.evaluation_shape == "direct":
        assert runtime["native_evaluation"]["ranking_order"] == ["-loss", "accuracy"]
    if reward := case.approved.reward_bundle:
        snapshot = runtime["native_evaluation"]
        assert (
            snapshot["config"]["frozen_reward"]
            == reward.approval_result()["frozen_reward"]
        )
        assert snapshot["dataset_sha256"] == sha256(_VALIDATION).hexdigest()
        assert snapshot["ranking_order"] == _ORDER
        assert evaluator.inputs["validation_dataset"].binding.value == (
            "/workspace/data/fixed.jsonl"
        )
        for removed in ("checkpoint_mode", "development_evidence", "frozen_reward"):
            changed = adopted.model_copy(deep=True)
            node = next(n for n in changed.graph.nodes if n.type == "evaluator")
            runtime_config = node.config["evaluator_runtime"]
            if removed == "frozen_reward":
                runtime_config["native_evaluation"]["config"].pop(removed)
            elif removed == "checkpoint_mode":
                runtime_config.pop(removed)
            else:
                node.config.pop(removed)
            assert any(
                issue.code == "frozen_evaluation_invalid"
                for issue in validate_for_publication(
                    changed, publication_mode="production"
                )
            )
        assert (
            native_consolidation_evaluations(
                case.root, case.approved.model_copy(update={"reward_bundle": None})
            )
            == ()
        )
        files["/workspace/data/fixed.jsonl"] = b"changed"
        with pytest.raises(ValueError, match="validation dataset"):
            consolidation_evaluation_reference(
                None,
                evidence,
                case.context,
                store=case.store,
                read_asset=files.__getitem__,
            )
    train = next(node for node in published.nodes if node.type == "train")
    assert train.config["train_runtime"]["checkpoint_evaluation"] is True


@pytest.mark.parametrize("approved_evidence", ["workflow_run"], indirect=True)
def test_serving_model_opt_in_freezes_train_replay_and_eval_slots(
    native_setup, context, proposal, tmp_path, monkeypatch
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
    compatible = PublishedGraph.build(**snapshot, nodes=production.nodes)
    assert deployment_training_release(compatible, published_by="42") is compatible

    fixed = PublishedGraph.build(
        **{
            **snapshot,
            "release_id": legacy.candidate_release_id,
            "source_graph_digest": legacy.source_graph_digest,
        },
        nodes=legacy.nodes,
    )
    original = fixed.model_dump_json()
    revised = deployment_training_release(fixed, published_by="42")
    assert revised == deployment_training_release(fixed, published_by="42")
    assert deployment_training_release(revised, published_by="42") is revised
    assert revised.release_id != fixed.release_id
    assert revised.source_graph_digest == fixed.source_graph_digest
    assert revised.source_graph_id == fixed.source_graph_id
    assert revised.promotion_policy == fixed.promotion_policy
    assert fixed.model_dump_json() == original
    for old, new in zip(fixed.nodes, revised.nodes, strict=True):
        assert old.id == new.id
        if new.type == "dataset":
            assert old == new
            continue
        assert old.inputs["base_model"].binding.kind == "literal"
        assert new.inputs["base_model"].binding == train.inputs["base_model"].binding
        if new.type == "evaluator":
            assert new.config == old.config
        else:
            assert new.config["train_runtime"] == runtime
    _check_cutover_recovery(tmp_path, native_setup.project, fixed, revised, monkeypatch)

    corrupted = fixed.model_copy(update={"content_sha256": "sha256:" + "0" * 64})
    with pytest.raises(DeploymentConflictError, match="release content digest"):
        deployment_training_release(corrupted, published_by="42")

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


def _check_cutover_recovery(
    root: Path,
    project: ProjectInfo,
    fixed: PublishedGraph,
    revised: PublishedGraph,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    projects = ProjectStore(
        root / "cutover-projects", conversations_dir=root / "cutover-chats"
    )
    publications = PublicationStore(projects.root)
    slots = RuntimeSlotStore(projects.root)
    project_id, conversation_id = fixed.project_id, project.project.conversation_id
    projects.save(
        ProjectInfo(
            project=project.project.model_copy(
                update={
                    "lifecycle": "frozen",
                    "active_release_id": fixed.release_id,
                    "frozen_at": fixed.published_at,
                }
            ),
            graph=project.graph.model_copy(update={"lifecycle": "frozen"}),
        )
    )
    publications.activate(fixed)
    path = (
        project_directory(projects.root, project_id)
        / "published_graphs"
        / fixed.release_id
        / "graph.json"
    )
    original_file = path.read_bytes(), path.stat().st_mtime_ns
    dashboards = FileDashboardStore(projects.conversations_dir)
    train = next(node for node in fixed.nodes if node.type == "train")
    dashboard = DashboardContext(
        project_id=project_id,
        conversation_id=conversation_id,
        project_node_id=train.id,
        stage_type="train",
        config_version="cutover-test",
        execution_status="succeeded",
    )
    html = "<html><body>Train</body></html>"
    template = dashboards.register(
        conversation_id,
        dashboard,
        DashboardTemplate(
            id="original-dashboard",
            project_id=project_id,
            project_node_id=train.id,
            html=html,
            sha256=sha256(html.encode()).hexdigest(),
            created_at=fixed.published_at.isoformat(),
        ),
    )
    bindings = {train.id: template.id}
    assert (
        dashboards.freeze_release(conversation_id, project_id, fixed.release_id)
        == bindings
    )
    dashboards.register(
        conversation_id,
        dashboard,
        template.model_copy(update={"id": "later-research-dashboard"}),
    )

    manager = ReleaseManager(projects, project)
    assert manager.catalog().active_version == 1
    initial = slots.save(_ready_test_slot(project_id, fixed.release_id))
    assert initial.serving_inference
    draft = manager.create(1, None)
    proposed = compile_working_graph(draft.project, publication_mode="production")
    for node in draft.project.graph.nodes:
        if node.type in {"train", "evaluator"}:
            assert (
                node.inputs["base_model"].binding.value
                == initial.serving_inference.model_uri
            )
    for node in proposed.nodes:
        if node.type in {"train", "evaluator"}:
            assert node.inputs["base_model"].binding.name == SERVING_MODEL_INPUT
    assert publications.load_active(project_id) == fixed
    assert slots.load(project_id) == initial
    manager.discard(draft.draft_id)
    stage_cutover_release(projects, revised, fixed.release_id)
    assert publications.load_active(project_id) == fixed
    assert (
        projects.load(project_id, owner_user_id="42").project.active_release_id
        == fixed.release_id
    )
    assert (
        publications.load(project_id=project_id, release_id=revised.release_id)
        == revised
    )
    assert (
        dashboards.release_templates(conversation_id, project_id, revised.release_id)
        == bindings
    )

    healthy = RuntimeHealth(status="healthy")
    committed = slots.save(
        RuntimeSlot(
            project_id=project_id,
            status="ready",
            active_release_id=revised.release_id,
            deployment_previous_release_id=fixed.release_id,
            serving_inference=ServingInferenceRuntime(
                resource_id="inf-candidate",
                endpoint="https://inference.example.test",
                model_uri="/workspace/merged-candidate",
                secret_ref="secret://inference/candidate",
                health=healthy,
            ),
            tracer=TracerRuntime(
                resource_id="em-candidate",
                endpoint="https://tracer.example.test",
                admin_secret_ref="secret://echomind/candidate/admin",
                proxy_secret_ref="secret://echomind/candidate/proxy",
                target_inference_resource_id="inf-candidate",
                health=healthy,
                buffer_config=TracerBufferConfig(
                    batch_size=5,
                    trajectory_buffer_size=15,
                    time_per_round_seconds=60,
                    training_save_path="/workspace/tracer",
                ),
            ),
        )
    )

    def write_interrupted(_: ProjectInfo) -> None:
        assert publications.load_active(project_id) == revised
        raise OSError("Interrupted while saving the Project release pointer")

    with monkeypatch.context() as interrupted:
        interrupted.setattr(projects, "save", write_interrupted)
        with pytest.raises(OSError, match="saving the Project release pointer"):
            finish_cutover_release(projects, slots, committed, owner_user_id="42")
    assert slots.load(project_id) == committed
    assert (
        projects.load(project_id, owner_user_id="42").project.active_release_id
        == fixed.release_id
    )

    finish_cutover_release(projects, slots, slots.load(project_id), owner_user_id="42")
    current = projects.load(project_id, owner_user_id="42")
    settled = slots.load(project_id)
    assert publications.load_active(project_id) == revised
    assert current.project.active_release_id == revised.release_id
    assert settled == committed.model_copy(
        update={"deployment_previous_release_id": None}
    )

    finish_cutover_release(projects, slots, settled, owner_user_id="42")
    assert projects.load(project_id, owner_user_id="42") == current
    assert slots.load(project_id) == settled
    assert (
        publications.load(project_id=project_id, release_id=fixed.release_id) == fixed
    )
    assert (path.read_bytes(), path.stat().st_mtime_ns) == original_file
    assert manager.catalog().active_version == 1
    assert manager.detail(1) == fixed
    for base_version in (1, 2):
        draft = manager.create(base_version, 1)
        scoped = DraftProjectStore(projects, project_id, draft.draft_id)
        service = ProjectPublicationService(projects.root, project_store=scoped)
        review = service.runtime_contract_draft(draft.project)
        result = manager.submit(
            scoped,
            published_by="42",
            expected_base_version=base_version,
            expected_contract_sha256=review.content_sha256,
            validation_project_id=None,
            summary="恢复执行方案",
        )
        assert isinstance(result, PublishedGraph)
        assert manager.catalog().active_version == base_version + 1
        assert slots.load(project_id).serving_inference == settled.serving_inference
        for node in result.nodes:
            if node.type in {"train", "evaluator"}:
                assert node.inputs["base_model"].binding.name == SERVING_MODEL_INPUT
    assert manager.detail(1) == fixed
    assert (
        dashboards.release_templates(
            conversation_id, project_id, manager.detail(3).release_id
        )
        == bindings
    )
    assert (
        dashboards.release_templates(conversation_id, project_id, fixed.release_id)
        == bindings
    )
    assert (
        dashboards.release_templates(conversation_id, project_id, revised.release_id)
        == bindings
    )


@pytest.mark.parametrize("approved_evidence", ["workflow_run"], indirect=True)
def test_native_selection_cannot_freeze_with_a_missing_checkpoint(native_setup):
    case = native_setup
    (selected,) = native_consolidation_evaluations(case.root, case.approved)
    ledger = CheckpointEvaluations(case.root)
    (watch,) = ledger.watches(selected.owner_user_id, selected.cluster)
    step = selected.config.step
    assert step is not None
    ledger.remember_watch_steps(watch, {step})
    assert native_consolidation_evaluations(case.root, case.approved) == (selected,)
    ledger.remember_watch_steps(watch, {step + 1})
    assert native_consolidation_evaluations(case.root, case.approved) == ()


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
