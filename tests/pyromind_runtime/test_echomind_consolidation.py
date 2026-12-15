import hashlib
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from fastapi import HTTPException, Request

from pyromind_agent_server import echomind_consolidation, echomind_script_consolidation
from pyromind_agent_server.api import echomind_projects as project_api
from pyromind_agent_server.echomind_acquisition_runtime import platform_run_inputs
from pyromind_agent_server.echomind_consolidation import (
    ConsolidationContext,
    ConsolidationDatasetReplay,
    ConsolidationProposal,
    ConsolidationRecipe,
    ConsolidationStageStatus,
    apply_consolidation,
    compile_consolidation,
    consolidation_context,
)
from pyromind_agent_server.echomind_development_lineage import archive_release
from pyromind_agent_server.echomind_lineage_storage import ArchiveOutbox
from pyromind_agent_server.echomind_projects import (
    ProjectEdge,
    ProjectGraph,
    ProjectInfo,
    ProjectNode,
    ProjectRecord,
    ProjectStore,
)
from pyromind_agent_server.echomind_publication import (
    ProjectPublicationService,
    PublicationIssue,
    PublicationValidationError,
    build_runtime_contract_draft,
)
from pyromind_agent_server.echomind_runtime_slots import RuntimeSlot
from pyromind_agent_server.echomind_script_consolidation import (
    ConsolidationCompilation,
    build_script_compilation,
    load_script_compilation,
    save_script_compilation,
)
from pyromind_agent_server.echomind_storage import canonical_sha256
from pyromind_common.platform.recipe import RecipeAsset, compose_recipe
from pyromind_common.platform.workflow_replay import (
    prepare_replay_binding,
    replay_runtime_config,
    set_json_path,
)
from pyromind_runtime.application.consolidation_evidence import (
    ConsolidationEvidence,
    ConsolidationStageEvidence,
)
from pyromind_runtime.domain.capabilities import HarnessCapabilities
from pyromind_runtime.domain.commands import CommandReceipt
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.experiment_plans import ExperimentContext
from pyromind_runtime.domain.preparation import (
    BaselineInputs,
    PreparationBaseline,
    ProjectView,
)
from pyromind_runtime.domain.snapshot import ConversationSnapshot
from pyromind_runtime.domain.task_correlation import (
    ProjectTaskReference,
    TaskCorrelation,
)
from pyromind_runtime.domain.workflow_execution import (
    DatasetRecipeReceipt,
    WorkflowExecutionRequest,
)
from pyromind_runtime.infrastructure.file_product_store import FileProductStore


@pytest.fixture
def project(tmp_path: Path) -> ProjectInfo:
    project_id = uuid4().hex
    resources = [
        {"id": "image", "uri": "/workspace/images"},
        {"id": "manifest", "uri": "/workspace/old/prelabel_manifest.jsonl"},
        {"id": "base", "uri": "/workspace/models/base"},
        {"id": "holdout", "uri": "/workspace/data/fixed.jsonl"},
    ]
    graph = ProjectGraph(
        graph_id=uuid4().hex,
        project_id=project_id,
        nodes=[
            ProjectNode(
                id="prepare",
                type="dataset",
                title="Dataset",
                config={
                    "resources": resources,
                    "tasks": [
                        {
                            "inputs": [
                                {"name": "raw_images", "resource_id": "image"},
                                {
                                    "name": "prelabel_manifest",
                                    "resource_id": "manifest",
                                },
                            ]
                        }
                    ],
                },
            ),
            ProjectNode(
                id="train",
                type="train",
                title="Train",
                config={
                    "resources": resources,
                    "tasks": [
                        {"inputs": [{"name": "base_model", "resource_id": "base"}]}
                    ],
                },
            ),
            ProjectNode(
                id="eval",
                type="evaluator",
                title="Eval",
                config={
                    "resources": resources,
                    "tasks": [
                        {"inputs": [{"name": "eval_data", "resource_id": "holdout"}]}
                    ],
                },
            ),
        ],
        edges=[
            ProjectEdge(source="prepare", target="train"),
            ProjectEdge(source="train", target="eval"),
        ],
    )
    return ProjectStore(tmp_path).save(
        ProjectInfo(
            project=ProjectRecord(
                project_id=project_id,
                name="PCB",
                description="",
                skill="echomind",
                owner_user_id="42",
                conversation_id=uuid4().hex,
                cluster="cn-east-1",
            ),
            graph=graph,
        )
    )


@pytest.fixture
def dataset_receipts(
    project: ProjectInfo, monkeypatch: pytest.MonkeyPatch
) -> dict[str, WorkflowExecutionRequest]:
    receipts = {
        "sdk:1086": _dataset_receipt(
            project.project.conversation_id, "/workspace/images"
        )
    }
    store = Mock(spec=FileProductStore)
    store.load_workflow_execution_requests.return_value = receipts
    monkeypatch.setattr(echomind_consolidation, "FileProductStore", lambda _: store)
    return receipts


def _dataset_receipt(conversation: str, source: str) -> WorkflowExecutionRequest:
    return WorkflowExecutionRequest(
        request_id="sdk:1086",
        conversation_id=conversation,
        workflow_path="public_data/workflow.py",
        fingerprint="fingerprint",
        workflow={},
        summary={},
        dataset_recipe=DatasetRecipeReceipt(
            source_path=source,
            output_directory="/workspace/output",
            command_template="prepare {source_batch} {output_uri}",
            assets=(),
            uses_labeling_gateway=False,
        ),
    )


@pytest.fixture
def context(
    project: ProjectInfo,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dataset_receipts: dict[str, WorkflowExecutionRequest],
) -> ConsolidationContext:
    def receipt(task_id: str) -> ConsolidationStageEvidence:
        return ConsolidationStageEvidence(
            task_id=task_id,
            source="workflow_execution_request",
            definition_sha256="sha256:" + "a" * 64,
            revision=2,
        )

    evidence = ConsolidationEvidence(
        conversation_id=project.project.conversation_id,
        dataset=receipt("1086"),
        train=receipt("1102"),
        eval=receipt("1107"),
    )
    monkeypatch.setattr(
        echomind_consolidation,
        "select_consolidation_evidence",
        lambda *_args, **_kwargs: evidence,
    )
    return consolidation_context(project, tmp_path)


@pytest.mark.parametrize("input_name", ["dataset", "eval_dataset"])
def test_eval_accepts_approved_dataset_input(
    project: ProjectInfo,
    context: ConsolidationContext,
    tmp_path: Path,
    input_name: str,
):
    evaluation = next(node for node in project.graph.nodes if node.type == "evaluator")
    evaluation.config["tasks"][0]["inputs"][0]["name"] = input_name
    assert consolidation_context(project, tmp_path).validation_dataset == (
        context.validation_dataset
    )


@pytest.mark.parametrize("chosen", ["holdout", "validation"])
def test_selected_sdk_eval_uses_only_its_approved_dataset(
    project,
    context,
    tmp_path,
    dataset_receipts,
    chosen,
):
    evaluation = next(node for node in project.graph.nodes if node.type == "evaluator")
    evaluation.config["resources"].append(
        {"id": "validation", "uri": "/workspace/data/validation.jsonl"}
    )
    evaluation.config["tasks"] = [
        {"id": split, "inputs": [{"name": "eval_dataset", "resource_id": split}]}
        for split in ("validation", "holdout")
    ]
    approved = ProjectView(
        project_id=project.project.project_id,
        conversation_id=project.project.conversation_id,
        plan_sequence=1,
        plan=ExperimentContext(),
        creation_command_id="create",
    )
    dataset_receipts["sdk:1107"] = WorkflowExecutionRequest(
        request_id="sdk:1107",
        task_id="1107",
        status="submitted",
        conversation_id=approved.conversation_id,
        workflow_path="public_data/eval.py",
        fingerprint="eval",
        workflow={},
        summary={},
        correlation=TaskCorrelation(
            conversation_id=approved.conversation_id,
            task_kind="evaluation",
            execution=ProjectTaskReference(
                project_id=approved.project_id,
                plan_sequence=1,
                task_id=chosen,
                attempt=1,
            ),
        ),
    )
    bound = consolidation_context(project, tmp_path, approved_project=approved)
    assert bound.validation_dataset == (
        context.validation_dataset
        if chosen == "holdout"
        else "/workspace/data/validation.jsonl"
    )


@pytest.mark.parametrize("input_name", ["cases", "records", "source_samples"])
def test_dataset_source_uses_recipe_and_resource_binding(
    project: ProjectInfo,
    context: ConsolidationContext,
    tmp_path: Path,
    input_name: str,
):
    dataset = next(node for node in project.graph.nodes if node.type == "dataset")
    inputs = [
        {"name": input_name, "resource_id": "image"},
        {"name": "baseline_predictions", "resource_id": "manifest"},
        {"name": "prelabel_model", "resource_id": "base"},
    ]
    dataset.config["tasks"][0]["inputs"] = inputs
    assert consolidation_context(project, tmp_path).source_batch == context.source_batch


@pytest.mark.parametrize("invalid", ["unbound", "upstream", "recipe_mismatch"])
def test_dataset_source_requires_an_approved_external_binding(
    project: ProjectInfo,
    context: ConsolidationContext,
    tmp_path: Path,
    dataset_receipts: dict[str, WorkflowExecutionRequest],
    invalid: str,
):
    dataset = project.graph.nodes[0]
    source = {"name": "cases", "resource_id": "image"}
    dataset.config["tasks"][0]["inputs"] = [source]
    if invalid == "unbound":
        source["resource_id"] = "missing"
    elif invalid == "upstream":
        source.update(task_id="another", output_name="data")
    elif invalid == "recipe_mismatch":
        dataset_receipts["sdk:1086"] = _dataset_receipt(
            project.project.conversation_id, "/workspace/unapproved"
        )
    with pytest.raises(ValueError, match="not bound to an approved input resource"):
        consolidation_context(project, tmp_path)


@pytest.mark.parametrize("change", ["status", "title", "config"])
def test_consolidation_evidence_ignores_only_presentation_changes(
    project, context, tmp_path, change
):
    node = project.graph.nodes[0]
    updates = {
        "status": "succeeded",
        "title": "Updated title",
        "config": {**node.config, "batch_label_source": "dataset"},
    }
    project = project.model_copy(
        update={
            "graph": project.graph.model_copy(
                update={
                    "nodes": [
                        node.model_copy(update={change: updates[change]}),
                        *project.graph.nodes[1:],
                    ]
                }
            )
        }
    )
    current = consolidation_context(project, tmp_path)
    assert (current.evidence_sha256 == context.evidence_sha256) == (change != "config")
    assert (current.proposal_path == context.proposal_path) == (change != "config")


@pytest.mark.parametrize("entry", ["compile", "generate"])
async def test_global_compilation_issue_is_an_api_failure(
    project, context, tmp_path, monkeypatch, entry
):
    request_context = RequestContext(user_id="42")
    runtime = SimpleNamespace(
        versions=None,
        consolidation_command_state=AsyncMock(
            return_value=(
                (),
                ConversationSnapshot(
                    conversation_id=context.evidence.conversation_id,
                    capabilities=HarnessCapabilities(),
                ),
            )
        ),
        submit_command=AsyncMock(),
    )
    compiled = ConsolidationCompilation(
        evidence_sha256=context.evidence_sha256,
        stages=tuple(
            ConsolidationStageStatus(stage=stage, status="blocked")
            for stage in ("dataset", "train", "eval")
        ),
        blockers=(),
        issue="Global graph policy conflict",
    )
    monkeypatch.setattr(
        project_api,
        "_load_project",
        lambda *args, **kw: (request_context, project, Mock(root=tmp_path)),
    )
    monkeypatch.setattr(
        project_api, "_load_consolidation_context", AsyncMock(return_value=context)
    )
    monkeypatch.setattr(project_api, "get_product_runtime", lambda request: runtime)
    monkeypatch.setattr(
        project_api,
        "get_conversation_service",
        lambda request: SimpleNamespace(conversations_dir=tmp_path),
    )
    monkeypatch.setattr(project_api, "load_script_compilation", lambda *args: None)
    monkeypatch.setattr(
        project_api, "_read_repair_recipes", AsyncMock(return_value=(None, [], {}))
    )
    monkeypatch.setattr(
        project_api, "_replay_checks", AsyncMock(return_value=(None, None))
    )
    monkeypatch.setattr(
        project_api, "build_script_compilation", lambda *a, **kw: compiled
    )
    monkeypatch.setattr(
        project_api,
        "save_script_compilation",
        lambda *args: compiled.review(project, context),
    )
    request = Request({"type": "http"})
    with pytest.raises(HTTPException) as error:
        if entry == "compile":
            await project_api.compile_echomind_script_plan(
                project.project.project_id, project_api.CompileConsolidation(), request
            )
        else:
            await project_api.generate_echomind_consolidation(
                project.project.project_id, project_api.GenerateConsolidation(), request
            )
    assert error.value.status_code == 409
    assert error.value.detail == compiled.issue
    runtime.submit_command.assert_not_awaited()


def test_dataset_without_recipe_uses_confirmed_baseline_source(
    project: ProjectInfo,
    context: ConsolidationContext,
    tmp_path: Path,
    dataset_receipts: dict[str, WorkflowExecutionRequest],
):
    dataset_receipts.clear()
    approved = ProjectView(
        project_id=project.project.project_id,
        conversation_id=project.project.conversation_id,
        plan_sequence=1,
        plan=ExperimentContext(),
        creation_command_id="create",
        baseline=PreparationBaseline(
            run_id="baseline",
            output_dir="/baseline",
            cluster=project.project.cluster,
            request=BaselineInputs(
                source_path="/datasets/source",
                dataset_path="/datasets/sample.jsonl",
                dataset_sha256="a" * 64,
                model_path="/models/base",
                task_prompt="classify",
                dataset_mapping={},
            ),
        ),
    )
    dataset = project.graph.nodes[0]
    dataset.config["resources"].append(
        {"id": "confirmed", "uri": "/workspace/datasets/source"}
    )
    dataset.config["tasks"][0]["inputs"] = [
        {"name": "custom_input", "resource_id": "confirmed"}
    ]
    assert (
        consolidation_context(project, tmp_path, approved_project=approved).source_batch
        == "/workspace/datasets/source"
    )
    dataset.config["tasks"][0]["inputs"] = []
    with pytest.raises(ValueError, match="not bound to an approved input resource"):
        consolidation_context(project, tmp_path, approved_project=approved)


def _workflow(**params: str) -> dict:
    return {
        "nodes": [
            {"id": "1", "data": {"nodeType": "CustomCommandCPUNode", "config": params}}
        ],
        "edges": [],
    }


@pytest.fixture
def proposal(context: ConsolidationContext) -> ConsolidationProposal:
    path = "nodes[0].data.config.command"
    return ConsolidationProposal.model_validate(
        {
            "evidence_sha256": context.evidence_sha256,
            "dataset_runtime": {
                "workflow": _workflow(command=""),
                "command_binding_path": path,
                "command_template": "prepare {source_batch} {output_uri}",
                "output_uri": "/workspace/runs/{graph_run_id}/dataset",
            },
            "train_runtime": {
                "workflow": _workflow(command=""),
                "command_binding_path": path,
                "command_template": (
                    "train {base_model} {train_dataset} "
                    "{validation_dataset} {output_uri}"
                ),
                "output_uri": "/workspace/runs/{graph_run_id}/merged",
                "artifact_selection": "merged_model",
            },
            "evaluator_runtime": {
                "workflow": _workflow(command=""),
                "command_binding_path": path,
                "command_template": (
                    "evaluate {candidate_model} {validation_dataset} {output_uri}"
                ),
                "output_uri": "/workspace/runs/{graph_run_id}/eval/report.json",
                "artifact_selection": "evaluation_report",
            },
        }
    )


@pytest.fixture
def archived_builder(project, context, proposal, tmp_path, monkeypatch):
    receipts = {}
    runtimes = {}
    stages = {}
    evidence = {"train": context.evidence.train, "eval": context.evidence.eval}
    for stage, runtime, original in (
        (
            "train",
            proposal.train_runtime,
            {
                "base_model": context.base_model,
                "train_dataset": "/workspace/original/train.jsonl",
                "validation_dataset": "/workspace/fixed-validation.jsonl",
                "output_uri": "/workspace/original/model",
            },
        ),
        (
            "eval",
            proposal.evaluator_runtime,
            {
                "candidate_model": "/workspace/original/model",
                "validation_dataset": context.validation_dataset,
                "output_uri": "/workspace/original/report.json",
            },
        ),
    ):
        workflow = deepcopy(runtime["workflow"])
        set_json_path(
            workflow,
            runtime["command_binding_path"],
            runtime["command_template"].format_map(original),
        )
        declaration = prepare_replay_binding(
            workflow,
            original_inputs=original,
            **{key: value for key, value in runtime.items() if key != "workflow"},
        )
        source = evidence[stage]
        stages[stage] = source.model_copy(
            update={"definition_sha256": "sha256:" + declaration.workflow_sha256}
        )
        receipts[stage] = WorkflowExecutionRequest(
            request_id="sdk:" + source.task_id,
            conversation_id=context.evidence.conversation_id,
            workflow_path="version://v" + source.task_id,
            fingerprint="fingerprint",
            workflow=workflow,
            replay_binding=declaration,
            summary={"metadata_source": "studio_task"},
            task_id=source.task_id,
            status="submitted",
            revision=source.revision,
        )
        runtimes["train_runtime" if stage == "train" else "evaluator_runtime"] = (
            replay_runtime_config(workflow, declaration)
        )
    selected = context.evidence.model_copy(update=stages)
    monkeypatch.setattr(
        echomind_consolidation,
        "select_consolidation_evidence",
        lambda *args, **kwargs: selected,
    )
    context = consolidation_context(project, tmp_path)
    return (
        context,
        proposal.model_copy(
            update={"evidence_sha256": context.evidence_sha256, **runtimes}
        ),
        receipts,
    )


def test_train_only_plan_compiles_without_training_validation(
    project: ProjectInfo,
    context: ConsolidationContext,
    proposal: ConsolidationProposal,
) -> None:
    context = context.model_copy(update={"train_uses_validation": False})
    train_runtime = dict(proposal.train_runtime)
    train_runtime.pop("artifact_selection")
    train_runtime["output_uri"] = "/workspace/runs/{graph_run_id}/actor/policy"
    train_runtime["command_template"] = (
        "train {base_model} {train_dataset} {output_uri}"
    )
    draft = compile_consolidation(
        project,
        context,
        proposal.model_copy(
            update={
                "train_runtime": train_runtime,
                "batch_validation_source": "none",
            }
        ),
    )
    dataset, train, evaluation = draft.nodes
    assert dataset.config["batch_validation_source"] == "none"
    assert set(train.inputs) == {"base_model", "train_dataset"}
    assert (
        evaluation.inputs["validation_dataset"].binding.value
        == context.validation_dataset
    )


def test_train_fixed_validation_does_not_require_a_dataset_validation_split(
    project: ProjectInfo,
    context: ConsolidationContext,
    proposal: ConsolidationProposal,
) -> None:
    fixed = "/workspace/fixed/train-validation.jsonl"
    context = context.model_copy(update={"training_validation": fixed})
    draft = compile_consolidation(
        project,
        context,
        proposal.model_copy(update={"batch_validation_source": "none"}),
    )
    dataset, train, evaluation = draft.nodes
    assert dataset.config["batch_validation_source"] == "none"
    assert train.inputs["train_dataset"].binding.node_id == dataset.id
    assert train.inputs["validation_dataset"].binding.kind == "literal"
    assert train.inputs["validation_dataset"].binding.value == fixed
    assert evaluation.inputs["validation_dataset"].binding.value == (
        context.validation_dataset
    )


def test_consolidation_binds_train_adapter_to_eval_merge(project, context, proposal):
    base_config = proposal.train_runtime
    adapter_train = {
        **base_config,
        "artifact_selection": "lora_adapter",
        "output_uri": "/workspace/runs/{graph_run_id}/{stage_run_id}/lora",
        "output_node_id": "2",
        "workflow": {
            "nodes": [
                *base_config["workflow"]["nodes"],
                {
                    "id": "2",
                    "data": {
                        "nodeType": "ModelTrainSFTNode",
                        "config": {"output_path": ""},
                    },
                },
                {
                    "id": "4",
                    "data": {
                        "nodeType": "PyroMindWandbConfigBuilderNode",
                        "config": {},
                    },
                },
            ],
            "edges": [
                {
                    "source": "4",
                    "sourceHandle": "wandb_config",
                    "target": "2",
                    "targetHandle": "wandb_config",
                }
            ],
        },
    }
    merge = "nodes[1].data.config"
    evaluation = {
        **proposal.evaluator_runtime,
        "workflow": {
            "nodes": [
                *proposal.evaluator_runtime["workflow"]["nodes"],
                {
                    "id": "2",
                    "data": {
                        "nodeType": "ModelMergeLoraNode",
                        "config": {
                            "lora_path": "",
                            "model_path": "",
                            "output_path": "",
                        },
                    },
                },
                {"id": "3", "data": {"nodeType": "VLLMInference", "config": {}}},
            ],
            "edges": [
                {
                    "source": "2",
                    "sourceHandle": "merged_model_path",
                    "target": "3",
                    "targetHandle": "model_path",
                }
            ],
        },
        "workflow_bindings": {
            f"{merge}.lora_path": "candidate_model",
            f"{merge}.model_path": "base_model",
        },
        "workflow_templates": {
            f"{merge}.output_path": (
                "/workspace/runs/{graph_run_id}/{stage_run_id}/merged"
            )
        },
    }
    result = compile_consolidation(
        project,
        context,
        proposal.model_copy(
            update={"train_runtime": adapter_train, "evaluator_runtime": evaluation}
        ),
    )
    _, train, eval_node = result.nodes
    assert train.config["train_runtime"]["artifact_selection"] == "lora_adapter"
    assert eval_node.inputs["base_model"].binding.value == context.base_model
    assert eval_node.inputs["candidate_model"].binding.node_id == train.id
    compile_consolidation(
        project,
        context,
        proposal.model_copy(update={"train_runtime": adapter_train}),
    )


@pytest.mark.parametrize("replay_proof", [True, False])
def test_reviews_and_applies_original_project(
    replay_proof,
    monkeypatch,
    train_reader_probe,
    tmp_path: Path,
    project: ProjectInfo,
    context: ConsolidationContext,
    proposal: ConsolidationProposal,
) -> None:
    monkeypatch.setenv("PYROMIND_PROJECT_LINEAGE_ENABLED", "1")
    store = ProjectStore(tmp_path)
    policy = {
        "batch_validation_source": "fixed",
        "batch_label_source": "collection",
        "fixed_validation_path": "/workspace/training-validation.jsonl",
    }
    proposal = proposal.model_copy(update=policy)
    draft = compile_consolidation(project, context, proposal)
    dataset, train, evaluation = draft.nodes
    assert all(dataset.config.get(k) == v for k, v in policy.items())
    assert dataset.inputs.keys() == {"source_batch"}
    assert dataset.config["runtime_input_defaults"] == {
        "source_batch": "/workspace/images"
    }
    assert train.inputs["validation_dataset"].binding.port == "val_messages"
    assert evaluation.inputs["candidate_model"].binding.node_id == train.id
    assert (
        evaluation.inputs["validation_dataset"].binding.value
        == "/workspace/data/fixed.jsonl"
    )
    assert store.load(project.project.project_id, owner_user_id="42") == project

    reviewed = canonical_sha256(proposal.model_dump(mode="json"))
    with pytest.raises(ValueError, match="当前研发证据"):
        apply_consolidation(
            store,
            project,
            conversations_root=tmp_path,
            task_ids={},
            proposal=proposal,
            expected_proposal_sha256=reviewed,
        )
    save_script_compilation(
        store,
        project,
        context,
        ConsolidationCompilation(
            evidence_sha256=context.evidence_sha256,
            proposal=proposal,
            stages=(),
            blockers=(),
            dataset_replay=ConsolidationDatasetReplay(
                train_reader_probes=(train_reader_probe, train_reader_probe),
                dataset_runtime_sha256=canonical_sha256(proposal.dataset_runtime),
                task_ids=("112", "113"),
                source_kinds=("jsonl", "jsonl"),
                source_fingerprints=("a" * 64, "b" * 64),
                train_fingerprints=("d" * 64, "e" * 64),
                train_rows=(1, 2),
                val_rows=(1, 1),
            )
            if replay_proof
            else None,
        ),
        tmp_path,
    )
    updated = apply_consolidation(
        store,
        project,
        conversations_root=tmp_path,
        task_ids={"dataset": "1086", "train": "1102", "eval": "1107"},
        proposal=proposal,
        expected_proposal_sha256=reviewed,
    )
    assert updated.project == project.project
    assert updated.graph.graph_id == project.graph.graph_id
    assert build_runtime_contract_draft(updated).nodes[0].inputs.keys() == {
        "source_batch"
    }
    published = ProjectPublicationService(tmp_path).publish(
        project=updated, published_by="42", publication_mode="production"
    )
    assert platform_run_inputs(
        published, RuntimeSlot(project_id=project.project.project_id)
    ) == ("source_batch", {})
    documents = {}

    def put(path, payload):
        documents[path] = payload
        return hashlib.sha256(payload).hexdigest(), len(payload)

    writer = Mock()
    writer.put.side_effect = put
    ArchiveOutbox(tmp_path, project.project.project_id).flush(writer)
    adoptions = [
        json.loads(payload)
        for path, payload in documents.items()
        if path.startswith("dev/adoptions/")
    ]
    assert len(adoptions) == 3
    if replay_proof:
        dataset_evidence = next(
            record for record in adoptions if record["node_id"] == dataset.id
        )
        assert dataset_evidence["dataset_replay"]["task_ids"] == ["112", "113"]
    else:
        assert all("dataset_replay" not in record for record in adoptions)


def test_release_links_exact_reviewed_revision(
    tmp_path, project, context, proposal, train_reader_probe, monkeypatch
):
    service = ProjectPublicationService(tmp_path)
    store = ProjectStore(tmp_path)
    box = ArchiveOutbox(tmp_path, project.project.project_id)

    def adopt_and_publish(current, task_revision, replay_ids):
        train = context.evidence.train.model_copy(update={"revision": task_revision})
        evidence = context.evidence.model_copy(update={"train": train})
        monkeypatch.setattr(
            echomind_consolidation,
            "select_consolidation_evidence",
            lambda *_args, **_kwargs: evidence,
        )
        review = consolidation_context(current, tmp_path)
        plan = proposal.model_copy(update={"evidence_sha256": review.evidence_sha256})
        digest = canonical_sha256(plan.model_dump(mode="json"))
        replay = ConsolidationDatasetReplay(
            train_reader_probes=(train_reader_probe, train_reader_probe),
            dataset_runtime_sha256=canonical_sha256(plan.dataset_runtime),
            task_ids=replay_ids,
            source_kinds=("jsonl", "jsonl"),
            source_fingerprints=("a" * 64, "b" * 64),
            train_fingerprints=("c" * 64, "d" * 64),
            train_rows=(1, 1),
            val_rows=(1, 1),
        )
        save_script_compilation(
            store,
            current,
            review,
            ConsolidationCompilation(
                evidence_sha256=review.evidence_sha256,
                proposal=plan,
                stages=(),
                blockers=(),
                dataset_replay=replay,
            ),
            tmp_path,
        )
        adopted = apply_consolidation(
            store,
            current,
            conversations_root=tmp_path,
            task_ids={},
            proposal=plan,
            expected_proposal_sha256=digest,
        )
        return service.publish(
            project=adopted, published_by="42", publication_mode="production"
        ), digest

    monkeypatch.setenv("PYROMIND_PROJECT_LINEAGE_ENABLED", "0")
    legacy, _ = adopt_and_publish(project, 1, ("100", "101"))
    monkeypatch.setenv("PYROMIND_PROJECT_LINEAGE_ENABLED", "1")
    delayed_adoption = Mock()
    with monkeypatch.context() as patch:
        patch.setattr(echomind_consolidation, "archive_adoption", delayed_adoption)
        first, first_digest = adopt_and_publish(
            service.reopen(project=project), 1, ("100", "101")
        )
    documents = {}

    def put(path, payload):
        documents[path] = payload
        return hashlib.sha256(payload).hexdigest(), len(payload)

    def links(release):
        nodes = json.loads(documents[f"releases/{release.release_id}/assets.json"])[
            "nodes"
        ]
        return {n["node_id"]: n["adoption_file"] for n in nodes}

    writer = Mock()
    writer.put.side_effect = put
    box.flush(writer)
    first_manifest = f"releases/{first.release_id}/assets.json"
    original_digest = hashlib.sha256(documents[first_manifest]).hexdigest()
    assert all(path and box.entry(path) is None for path in links(first).values())
    delayed_adoption.assert_called_once()
    echomind_consolidation.archive_adoption(*delayed_adoption.call_args.args)
    latest, latest_digest = adopt_and_publish(
        service.reopen(project=project), 2, ("102", "103")
    )

    archive_release(tmp_path, first)
    archive_release(tmp_path, legacy)
    box.flush(writer)
    assert box.status() == "verified"
    entry = box.entry(first_manifest)
    assert entry and entry["sha256"] == original_digest
    assert set(links(legacy).values()) == {None}
    for release, digest, train_revision, replay_ids in (
        (first, first_digest, 1, ["100", "101"]),
        (latest, latest_digest, 2, ["102", "103"]),
    ):
        receipts = {
            node: json.loads(documents[path]) for node, path in links(release).items()
        }
        assert {r["proposal_sha256"] for r in receipts.values()} == {digest}
        assert receipts["train"]["development_evidence"]["revision"] == train_revision
        assert receipts["prepare"]["dataset_replay"]["task_ids"] == replay_ids


@pytest.mark.parametrize("authored_dataset", [False, True])
def test_script_compilation_requires_original_dataset_recipe_or_binding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    project: ProjectInfo,
    context: ConsolidationContext,
    proposal: ConsolidationProposal,
    authored_dataset: bool,
    dataset_receipts: dict[str, WorkflowExecutionRequest],
    archived_builder,
) -> None:
    context, proposal, archived = archived_builder
    dataset, *remaining = project.graph.nodes
    raw = "/workspace/text/records.jsonl"
    config = {
        **dataset.config,
        "resources": [{"id": "text", "uri": raw}],
        "tasks": [{"inputs": [{"name": "source_batch", "resource_id": "text"}]}],
    }
    project = project.model_copy(
        update={
            "graph": project.graph.model_copy(
                update={
                    "nodes": [dataset.model_copy(update={"config": config}), *remaining]
                }
            ),
        }
    )
    dataset_receipts["sdk:1086"] = _dataset_receipt(
        project.project.conversation_id, raw
    )
    store = ProjectStore(tmp_path)
    store.save(project)
    revised = consolidation_context(project, tmp_path)
    assert context.evidence == revised.evidence
    assert revised.source_batch == raw

    scripts = [{"artifact_id": "v42", "logical_key": "prepare/export.py", "version": 2}]
    monkeypatch.setattr(
        echomind_script_consolidation,
        "consolidation_references",
        Mock(
            return_value={
                "train": {"runtime_candidate": proposal.train_runtime},
                "dataset": {"research_scripts": scripts},
            }
        ),
    )
    evidence_store = Mock()
    evidence_store.load_workflow_execution_requests.return_value = {}
    monkeypatch.setattr(
        echomind_script_consolidation,
        "FileProductStore",
        Mock(return_value=evidence_store),
    )
    monkeypatch.setattr(
        echomind_script_consolidation,
        "_workflow_receipt",
        lambda receipts, stage, conversation: (
            archived["train"]
            if stage.task_id == context.evidence.train.task_id
            else archived["eval"]
            if stage.task_id == context.evidence.eval.task_id
            else Mock(
                workflow=_workflow(command="historical prepare"), dataset_recipe=None
            )
        ),
    )
    recipe = ConsolidationRecipe(
        evidence_sha256=revised.evidence_sha256,
        dataset_runtime=proposal.dataset_runtime if authored_dataset else None,
        evaluator_runtime=proposal.evaluator_runtime,
    )
    compiled = build_script_compilation(
        project,
        revised,
        tmp_path,
        RequestContext(user_id="42"),
        versions=None,
        recipe=recipe,
    )
    review = save_script_compilation(store, project, revised, compiled, tmp_path)
    assert load_script_compilation(store, revised) == compiled
    assert store.load(project.project.project_id, owner_user_id="42") == project
    assert {stage.stage: stage.status for stage in review.stages} == {
        "dataset": "blocked",
        "train": "ready",
        "eval": "ready",
    }
    assert review.draft is None
    assert review.assets["dataset_research_scripts"] == scripts
    assert [item.stage for item in review.blockers] == ["dataset"]
    if authored_dataset:
        assert review.blockers[0].code == "workflow_binding_required"
    else:
        assert review.blockers[0].code == "dataset_recipe_required"
        assert "dataset_research_recipe" not in review.assets


@pytest.mark.parametrize(
    "mutation", [None, "literal_key", "wandb_value", "changed_header", "changed_body"]
)
def test_dataset_recipe_credentials_use_decoded_metadata(mutation):
    processing = "run_dataflow"
    if mutation == "literal_key":
        processing = "API_KEY=fixture-private-key run_dataflow"
    elif mutation == "wandb_value":
        processing = "echo 'wandb_" + "x" * 24 + "'; run_dataflow"
    _, command = compose_recipe(
        input_path="/workspace/source",
        output_dir="/workspace/output",
        assets=tuple(
            RecipeAsset(role=role, path=f"/workspace/assets/{role}.py", sha256="a" * 64)
            for role in ("prepare", "pipeline", "export", "verifier")
        ),
        dataflow_command=processing,
        llm_env={"DF_API_URL": "https://model.example/v1", "DF_MODEL_NAME": "vision"},
        fixed_validation_path=None,
        replay_of_task_id=None,
        prepared_gateway=True,
    )
    if mutation == "changed_header":
        command = command.replace("run_dataflow", "changed_dataflow", 1)
    elif mutation == "changed_body":
        command += "\nAPI_KEY=fixture-private-key run_dataflow"
    workflow = _workflow(command=command)
    original = deepcopy(workflow)
    if mutation is not None:
        with pytest.raises(ValueError):
            echomind_consolidation._validate_credentials(
                workflow, wandb_reference=False
            )
    else:
        echomind_consolidation._validate_credentials(workflow, wandb_reference=False)
    assert workflow == original


@pytest.mark.parametrize(
    "outcome",
    [
        "static",
        "invalid",
        "fixed_static",
        "compile_node_invalid",
        "compile_global_invalid",
    ],
)
def test_script_compilation_reads_archived_dataset_recipe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    project: ProjectInfo,
    context: ConsolidationContext,
    proposal: ConsolidationProposal,
    outcome: str,
    train_reader_probe,
    archived_builder,
) -> None:
    context, proposal, archived = archived_builder
    conversation_id = context.evidence.conversation_id
    output = f"/workspace/.pyromind-agent/{conversation_id}/data_preparation"
    prepared, command = compose_recipe(
        input_path=context.source_batch,
        output_dir=output,
        assets=tuple(
            RecipeAsset(
                role=role, path=f"{output}/recipe-assets/{role}.py", sha256="a" * 64
            )
            for role in ("prepare", "pipeline", "export", "verifier")
        ),
        dataflow_command="run_dataflow",
        llm_env={},
        fixed_validation_path=None,
        replay_of_task_id=None,
        batch_label_source="dataset",
        prepared_gateway=False,
    )
    original = DatasetRecipeReceipt.model_validate(prepared.model_dump())
    monkeypatch.setattr(
        echomind_script_consolidation,
        "consolidation_references",
        Mock(return_value={"train": {"runtime_candidate": proposal.train_runtime}}),
    )
    if outcome in {"fixed_static", "compile_node_invalid", "compile_global_invalid"}:
        context = context.model_copy(
            update={"training_validation": "/workspace/fixed-validation.jsonl"}
        )
    evidence_store = Mock()
    evidence_store.load_workflow_execution_requests.return_value = {}
    monkeypatch.setattr(
        echomind_script_consolidation,
        "FileProductStore",
        Mock(return_value=evidence_store),
    )
    monkeypatch.setattr(
        echomind_script_consolidation,
        "_workflow_receipt",
        lambda receipts, stage, conversation: (
            archived["train"]
            if stage.task_id == context.evidence.train.task_id
            else archived["eval"]
            if stage.task_id == context.evidence.eval.task_id
            else Mock(
                workflow=_workflow(command=command if outcome != "invalid" else "true"),
                dataset_recipe=original,
            )
        ),
    )
    if outcome in {"compile_node_invalid", "compile_global_invalid"}:
        error = (
            PublicationValidationError(
                [
                    PublicationIssue(
                        code="input_binding_invalid",
                        message="Invalid Train binding",
                        node_id=project.graph.nodes[1].id,
                    )
                ]
            )
            if outcome == "compile_node_invalid"
            else ValueError("Global graph policy conflict")
        )
        monkeypatch.setattr(
            echomind_script_consolidation,
            "compile_consolidation",
            Mock(side_effect=error),
        )
    replay_check = Mock(
        side_effect=AssertionError("Static compilation must not run replay")
    )
    compiled = build_script_compilation(
        project,
        context,
        tmp_path,
        RequestContext(user_id="42"),
        versions=None,
        check_replay=replay_check,
        recipe=ConsolidationRecipe(
            evidence_sha256=context.evidence_sha256,
            evaluator_runtime=proposal.evaluator_runtime,
        ),
    )
    replay_check.assert_not_called()
    if outcome in {"compile_node_invalid", "compile_global_invalid"}:
        assert compiled.proposal is None
        statuses = {row.stage: row.status for row in compiled.stages}
        if outcome == "compile_node_invalid":
            assert statuses == {"dataset": "ready", "train": "blocked", "eval": "ready"}
            assert [(b.stage, b.code) for b in compiled.blockers] == [
                ("train", "input_binding_invalid")
            ]
            assert compiled.issue is None
        else:
            assert set(statuses.values()) == {"blocked"}
            assert compiled.blockers == ()
            assert compiled.issue == "Global graph policy conflict"
        return
    if outcome in {"static", "fixed_static"}:
        assert not compiled.blockers and compiled.proposal is not None
        assert compiled.dataset_replay is None
        assert compiled.stages[0].verification == "static"
        draft = compile_consolidation(project, context, compiled.proposal)
        train = next(node for node in draft.nodes if node.type == "train")
        if outcome == "fixed_static":
            assert train.inputs["validation_dataset"].binding.kind == "literal"
            assert (
                train.inputs["validation_dataset"].binding.value
                == context.training_validation
            )
        return
    assert compiled.proposal is None and compiled.dataset_replay is None
    assert compiled.stages[0].status == "blocked"
    assert len(compiled.blockers) == 1
    if outcome == "invalid":
        assert compiled.blockers[0].code == "dataset_recipe_invalid"
        assert "dataset_research_recipe" not in compiled.assets
        return
    assert compiled.assets["dataset_research_recipe"] == original.model_dump(
        mode="json"
    )
    assert compiled.assets["dataset"] == [
        asset.model_dump(mode="json") for asset in original.assets
    ]


@pytest.mark.parametrize(
    ("stage", "mutation", "message"),
    [
        (
            "dataset_runtime",
            "DF_API_KEY=fixture-value prepare {source_batch} {output_uri}",
            "credential value",
        ),
        (
            "train_runtime",
            "train {base_model} {train_dataset} /workspace/old/val {output_uri}",
            "must bind validation_dataset",
        ),
        (
            "evaluator_runtime",
            "eval {candidate_model} {validation_dataset} /workspace/old/report.json",
            "bind its run-specific output",
        ),
    ],
)
def test_rejects_unsafe_or_static_workflow(
    project: ProjectInfo,
    context: ConsolidationContext,
    proposal: ConsolidationProposal,
    stage: str,
    mutation: str,
    message: str,
) -> None:
    definition = proposal.model_dump(mode="json")
    definition[stage]["command_template"] = mutation
    with pytest.raises(ValueError, match=message):
        compile_consolidation(
            project, context, ConsolidationProposal.model_validate(definition)
        )


def test_eval_preflight_reports_independent_contract_errors_together(
    project: ProjectInfo,
    context: ConsolidationContext,
) -> None:
    with pytest.raises(ValueError) as error:
        echomind_consolidation.validate_consolidation_stage(
            project,
            context,
            "eval",
            {
                "workflow": {"inline": _workflow(command="")},
                "output_uri": "/workspace/dev-eval",
            },
        )
    message = str(error.value)
    assert "workflow.nodes and workflow.edges arrays" in message
    assert "run-specific output_uri with {graph_run_id}" in message
    assert "output_uri must be the evaluation JSON report" in message
    assert "evaluation_report in artifact_selection" in message


def test_declared_eval_accepts_independent_stage_run_directory(
    project, archived_builder
):
    context, _, receipts = archived_builder
    receipt = receipts["eval"]
    assert receipt.replay_binding is not None
    binding = receipt.replay_binding.model_copy(
        update={"output_uri": "/workspace/runs/{stage_run_id}/eval/report.json"}
    )
    rendered = echomind_consolidation.validate_consolidation_stage(
        project, context, "eval", replay_runtime_config(receipt.workflow, binding)
    )
    assert rendered is not None
    assert "probe-stage/eval/report.json" in json.dumps(rendered)


def test_declared_eval_reports_unknown_inputs_before_runtime_render(
    project, archived_builder
):
    context, _, receipts = archived_builder
    receipt = receipts["eval"]
    assert receipt.replay_binding is not None
    fields = receipt.replay_binding.model_dump(mode="json", exclude={"workflow_sha256"})
    fields["command_template"] = fields["command_template"].replace(
        "{candidate_model}", "{candidate_adapter}"
    )
    fields["original_inputs"]["candidate_adapter"] = fields["original_inputs"].pop(
        "candidate_model"
    )
    binding = prepare_replay_binding(receipt.workflow, **fields)
    with pytest.raises(
        ValueError, match="unavailable inputs.*candidate_adapter"
    ) as error:
        echomind_consolidation.validate_consolidation_stage(
            project, context, "eval", replay_runtime_config(receipt.workflow, binding)
        )
    assert "Available inputs" in str(error.value)
    assert "candidate_model" in str(error.value)


@pytest.mark.parametrize("diagnostic", [False, True, "fixture-value"])
def test_eval_accepts_only_false_for_legacy_credential_check(
    project: ProjectInfo,
    context: ConsolidationContext,
    proposal: ConsolidationProposal,
    diagnostic: bool | str,
) -> None:
    runtime = {
        **proposal.evaluator_runtime,
        "verification": {
            "output_uri_binding": {"credential_assignment_in_command": diagnostic}
        },
    }
    if diagnostic is False:
        assert echomind_consolidation.validate_consolidation_stage(
            project, context, "eval", runtime
        )
    else:
        with pytest.raises(ValueError, match="credential field"):
            echomind_consolidation.validate_consolidation_stage(
                project, context, "eval", runtime
            )


def test_rejects_stale_review(
    tmp_path: Path, project: ProjectInfo, proposal: ConsolidationProposal
) -> None:
    store = ProjectStore(tmp_path)
    with pytest.raises(ValueError, match="proposal changed"):
        apply_consolidation(
            store,
            project,
            conversations_root=tmp_path,
            task_ids={},
            proposal=proposal,
            expected_proposal_sha256="sha256:" + "0" * 64,
        )
    changed = project.graph.model_copy(update={"template": "revised"})
    store.save(project.model_copy(update={"graph": changed}))
    with pytest.raises(ValueError, match="different Project content or task evidence"):
        apply_consolidation(
            store,
            project,
            conversations_root=tmp_path,
            task_ids={},
            proposal=proposal,
            expected_proposal_sha256=canonical_sha256(proposal.model_dump(mode="json")),
        )


@pytest.mark.parametrize("validation_name", ["val_data", "heldout_records"])
def test_plan_selects_recorded_source_and_external_training_validation(
    tmp_path: Path,
    project: ProjectInfo,
    context: ConsolidationContext,
    dataset_receipts: dict[str, WorkflowExecutionRequest],
    validation_name: str,
):
    dataset, train, evaluator = project.graph.nodes
    evaluator.config["tasks"][0]["inputs"][0].update(
        name="records", evaluation_role="dataset"
    )
    for name, uri in (
        ("dataset", "/workspace/other"),
        ("source_batch", "/workspace/approved"),
    ):
        dataset.config["resources"].append({"id": name, "uri": uri})
        dataset.config["tasks"][0]["inputs"].append({"name": name, "resource_id": name})
    dataset_receipts["sdk:1086"] = _dataset_receipt(
        project.project.conversation_id, "/workspace/approved"
    )
    train.config["tasks"][0]["inputs"].append(
        {
            "name": "training_validation",
            "task_id": "prepare",
            "output_name": "val_messages",
        }
    )
    workflow = {
        "nodes": [
            {
                "id": "reader",
                "data": {
                    "nodeType": "DatasetConfigBuilderMessageNode",
                    "config": {"messages_field": "messages"},
                },
            },
            {
                "id": "data",
                "data": {
                    "nodeType": "DatasetConfigBuilderNode",
                    "config": {
                        "train_data_path": "/workspace/train.jsonl",
                        "val_data_path": "/workspace/fixed-train.parquet",
                    },
                },
            },
            {"id": "train", "data": {"nodeType": "ModelTrainSFTNode", "config": {}}},
        ],
        "edges": [
            {
                "source": "reader",
                "sourceHandle": "dataset_kind_config",
                "target": "data",
                "targetHandle": "dataset_kind_config",
            },
            {
                "source": "data",
                "sourceHandle": "dataset_config",
                "target": "train",
                "targetHandle": "dataset_config",
            },
        ],
    }
    dataset_receipts["sdk:1102"] = _dataset_receipt(
        project.project.conversation_id, context.source_batch
    ).model_copy(update={"request_id": "sdk:1102", "workflow": workflow})
    reviewed = consolidation_context(project, tmp_path)
    assert reviewed.source_batch == "/workspace/approved"
    assert reviewed.training_validation is None
    train.config["resources"].append(
        {"id": "fixed", "uri": "/workspace/fixed-train.parquet"}
    )
    train.config["tasks"][0]["inputs"].append(
        {"name": validation_name, "resource_id": "fixed"}
    )
    reviewed = consolidation_context(project, tmp_path)
    assert reviewed.training_validation == "/workspace/fixed-train.parquet"
    assert reviewed.validation_dataset != reviewed.training_validation


@pytest.mark.parametrize(
    "stage,field",
    [
        ("dataset", "dataset_runtime"),
        ("train", "train_runtime"),
        ("eval", "evaluator_runtime"),
    ],
)
async def test_generation_reads_static_stage_patch(context, stage, field):
    runtime = Mock()
    payload = {
        "evidence_sha256": context.evidence_sha256,
        field: {"workflow": {"nodes": []}},
    }
    runtime.read_persisted_workspace_text = AsyncMock(return_value=json.dumps(payload))
    receipt = CommandReceipt(
        command_id=f"consolidation-{context.evidence_sha256[7:]}-{stage}-repair",
        status="completed",
    )
    recipe, invalid, revisions = await project_api._read_repair_recipes(
        runtime, context, RequestContext(user_id="42"), (receipt,)
    )
    assert invalid == []
    assert recipe.model_dump()[field] == payload[field]
    assert set(revisions) == {stage}
    assert recipe.dataset_local_runs == ()
