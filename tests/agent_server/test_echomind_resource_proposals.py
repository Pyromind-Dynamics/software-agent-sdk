import json
from uuid import uuid4

import pytest
from pydantic import ValidationError

from pyromind_agent_server.echomind_projects import (
    ProjectNodeInput,
    ProjectNodeInputBinding,
)
from pyromind_agent_server.echomind_publication import (
    PromotionPolicy,
    PublishedGraph,
    RuntimeRequirements,
)
from pyromind_agent_server.echomind_resource_proposals import (
    freeze_model_preparation_plan,
    inspect_runtime_resources,
    prepare_runtime_resources,
    read_runtime_resource_proposal,
)
from pyromind_agent_server.echomind_runtime_slots import RuntimeSlot, RuntimeSlotStore
from pyromind_agent_server.echomind_storage import canonical_sha256, project_directory
from pyromind_runtime.domain.content import TextContent
from pyromind_runtime.domain.echomind_resource_repairs import ResourceRepairStatus
from pyromind_runtime.domain.echomind_resources import (
    RuntimeModelPreparationArguments,
    RuntimeResourceProposalArguments,
)
from pyromind_runtime.domain.snapshot import TimelineOperation
from pyromind_runtime.domain.versions import fingerprint

from ..pyromind_runtime.test_training_strategy import (
    acceptance_workflow as acceptance_workflow,
)
from .test_echomind_runtime_contract_upgrade import (
    _golden_shape_project,
    _ready_test_slot,
)


@pytest.fixture
def resource_proposal_setup(tmp_path):
    store, project = _golden_shape_project(tmp_path)
    training = next(node for node in project.graph.nodes if node.type == "train")
    training = training.model_copy(
        update={
            "launch_mode": "executor",
            "executor": "train_runtime",
            "inputs": {
                "base_model": ProjectNodeInput(
                    artifact_type="model.checkpoint",
                    schema_ref="echomind://schemas/model/v1",
                    binding=ProjectNodeInputBinding(
                        kind="literal", value="/workspace/models/approved-base"
                    ),
                )
            },
        }
    )
    release = PublishedGraph.build(
        release_id=str(uuid4()),
        project_id=project.project.project_id,
        source_graph_id=project.graph.graph_id,
        source_graph_digest="sha256:" + "a" * 64,
        runtime_requirements=RuntimeRequirements(),
        promotion_policy=PromotionPolicy(metric="accuracy"),
        publication_mode="production",
        nodes=[training],
        edges=[],
        published_by="42",
    )
    return store.root, project, release


@pytest.mark.parametrize("binding", ["literal", "run_input"])
def test_resource_proposal_defaults_to_the_approved_base_model(
    resource_proposal_setup, binding
):
    root, project, release = resource_proposal_setup
    expected = "/workspace/models/approved-base"
    if binding == "run_input":
        training = release.nodes[0]
        source = training.inputs["base_model"].model_copy(
            update={
                "binding": ProjectNodeInputBinding(kind="run_input", name="base_model")
            }
        )
        release = release.model_copy(
            update={
                "nodes": [
                    training.model_copy(update={"inputs": {"base_model": source}})
                ]
            }
        )
        expected = "/workspace/models/Qwen/Qwen3-VL-2B-Instruct"
    arguments = RuntimeResourceProposalArguments(model_name="serving", gpu_card="H20")
    proposal = prepare_runtime_resources(root, project, release, arguments)
    inference = proposal.setup.serving_inference_create
    assert inference is not None and inference.model_path == expected
    assert arguments.model_path is None
    assert proposal.setup.tracer.training_batch_size == 20
    assert (
        read_runtime_resource_proposal(root, proposal.project_id, release.release_id)
        == proposal
    )


@pytest.mark.parametrize(
    ("requested", "existing", "expected"),
    [(None, False, 1920), (480, False, 480), (None, True, 20), (1920, True, 20)],
)
def test_tracer_seal_size_uses_the_published_sft_for_new_resources(
    resource_proposal_setup, acceptance_workflow, requested, existing, expected
):
    root, project, release = resource_proposal_setup
    nodes = acceptance_workflow["nodes"]
    nodes[0]["data"]["nodeType"] = "ModelTrainSFTNode"
    nodes[2]["data"]["config"].update(grad_accum=16, save_steps=240, num_epochs=2)
    acceptance_workflow["edges"].pop()
    release.nodes[0].config["train_runtime"] = {"workflow": acceptance_workflow}
    if existing:
        RuntimeSlotStore(root).save(
            _ready_test_slot(release.project_id, release.release_id)
        )
    inspected = inspect_runtime_resources(root, project, release)
    recommendation = inspected["tracer_batch_recommendation"]
    assert recommendation["batch_size"] == 1920
    assert "预计训练 240 步，评测 1 个 checkpoint" in recommendation["reason"]
    proposal = prepare_runtime_resources(
        root,
        project,
        release,
        RuntimeResourceProposalArguments(
            model_name="serving",
            inference_id="test-serving-inference",
            tracer_id="test-tracer" if existing else None,
            batch_size=requested,
        ),
    )
    assert proposal.setup.tracer.training_batch_size == expected
    assert proposal.setup.tracer.trajectory_buffer_size == expected * 3


@pytest.mark.parametrize(
    "path", ["/workspace/train/adapter", "/workspace/train/merged"]
)
def test_resource_proposal_preserves_an_explicit_user_model(
    resource_proposal_setup, path
):
    root, project, release = resource_proposal_setup
    proposal = prepare_runtime_resources(
        root,
        project,
        release,
        RuntimeResourceProposalArguments(
            model_name="serving", model_path=path, gpu_card="H20"
        ),
    )
    inference = proposal.setup.serving_inference_create
    assert inference is not None and inference.model_path == path


def test_attaching_existing_inference_does_not_require_a_base_model(
    resource_proposal_setup,
):
    root, project, release = resource_proposal_setup
    release = release.model_copy(
        update={
            "nodes": [release.nodes[0].model_copy(update={"inputs": {}, "config": {}})]
        }
    )
    proposal = prepare_runtime_resources(
        root,
        project,
        release,
        RuntimeResourceProposalArguments(
            model_name="serving", inference_id="existing", tracer_id="tracer"
        ),
    )
    assert proposal.setup.serving_inference_id == "existing"
    assert proposal.setup.attach_existing_tracer_id == "tracer"
    assert proposal.setup.serving_inference_create is None


def test_proposal_digest_covers_saved_fields_without_inserting_optional_defaults(
    resource_proposal_setup,
):
    root, project, release = resource_proposal_setup
    proposal = prepare_runtime_resources(
        root,
        project,
        release,
        RuntimeResourceProposalArguments(model_name="serving", gpu_card="H20"),
    )
    document = proposal.model_dump(mode="json", exclude={"digest"})
    document["setup"].pop("model_preparation")
    document["digest"] = canonical_sha256(document)
    path = (
        project_directory(root, project.project.project_id)
        / "runtime_resource_proposal.json"
    )
    path.write_text(json.dumps(document))

    restored = read_runtime_resource_proposal(
        root, project.project.project_id, release.release_id
    )
    assert restored is not None
    assert restored.digest == document["digest"]
    assert restored.setup.model_preparation is None


def test_default_model_requires_a_confirmed_base_binding(resource_proposal_setup):
    root, project, release = resource_proposal_setup
    release = release.model_copy(
        update={
            "nodes": [release.nodes[0].model_copy(update={"inputs": {}, "config": {}})]
        }
    )
    with pytest.raises(ValueError, match="base_model"):
        prepare_runtime_resources(
            root,
            project,
            release,
            RuntimeResourceProposalArguments(model_name="serving", gpu_card="H20"),
        )


@pytest.fixture
def validated_model_preparation():
    graph = {
        "name": "reviewed-model-preparation",
        "nodes": [
            {
                "id": "merge",
                "data": {
                    "nodeType": "ModelMergeLoraNode",
                    "config": {
                        "lora_path": "/workspace/train/adapter",
                        "model_path": "/workspace/models/approved-base",
                        "output_path": "/workspace/runtime/prepared-model",
                        "gpu_count": 1,
                        "gpu_product": "NVIDIA-H20",
                    },
                },
            }
        ],
        "edges": [],
    }
    digest = fingerprint(graph)
    source = RuntimeModelPreparationArguments(
        workflow_path=f"public_data/workflow-validation/{digest}.json",
        output_model_path="/workspace/runtime/prepared-model",
    )
    operation = TimelineOperation(
        item_id="model-validation",
        started_seq=1,
        completed_seq=2,
        status="completed",
        name="validate_workflow_dsl",
        details={
            "valid": True,
            "sha256": digest,
            "validated_workflow_path": source.workflow_path,
        },
    )
    return graph, source, operation


def test_inspect_arguments_require_no_model_name_but_proposals_do():
    assert RuntimeResourceProposalArguments(action="inspect").model_name is None
    with pytest.raises(ValidationError, match="model_name is required"):
        RuntimeResourceProposalArguments()
    with pytest.raises(ValidationError, match="explicitly selected model_path"):
        RuntimeResourceProposalArguments(
            model_name="serving",
            inference_id="existing",
            model_preparation=RuntimeModelPreparationArguments(
                workflow_path="public_data/workflow-validation/" + "a" * 64 + ".json",
                output_model_path="/workspace/prepared-model",
            ),
        )


@pytest.mark.parametrize("truncated", [False, True])
def test_model_preparation_freezes_the_exact_successfully_validated_graph(
    validated_model_preparation, truncated
):
    graph, source, operation = validated_model_preparation
    if truncated:
        proof = {
            "sha256": fingerprint(graph),
            "validated_workflow_path": source.workflow_path,
        }
        operation = operation.model_copy(
            update={
                "details": {"truncated": True},
                "output": (TextContent(text=json.dumps(proof)),),
            }
        )
    plan = freeze_model_preparation_plan(source, json.dumps(graph), (operation,))
    assert plan.workflow == graph
    assert plan.workflow_sha256 == fingerprint(graph)
    assert plan.output_model_path == source.output_model_path


@pytest.mark.parametrize(
    "change", ["missing_proof", "failed_proof", "changed_graph", "missing_file"]
)
def test_model_preparation_rejects_missing_or_changed_validation_evidence(
    validated_model_preparation, change
):
    graph, source, operation = validated_model_preparation
    operations = (operation,)
    text = json.dumps(graph)
    if change == "missing_proof":
        operations = ()
    elif change == "failed_proof":
        operations = (operation.model_copy(update={"error_code": "validation_failed"}),)
    elif change == "changed_graph":
        text = json.dumps({**graph, "name": "changed-after-validation"})
    else:
        text = None
    with pytest.raises(ValueError):
        freeze_model_preparation_plan(source, text, operations)


def test_model_preparation_rejects_credentials_even_with_a_matching_digest(
    validated_model_preparation,
):
    graph, source, operation = validated_model_preparation
    secret = "synthetic-model-preparation-key"
    graph["nodes"][0]["data"]["config"]["api_key"] = secret
    digest = fingerprint(graph)
    source = source.model_copy(
        update={"workflow_path": f"public_data/workflow-validation/{digest}.json"}
    )
    operation = operation.model_copy(
        update={
            "details": {
                "valid": True,
                "sha256": digest,
                "validated_workflow_path": source.workflow_path,
            }
        }
    )
    with pytest.raises(ValueError) as error:
        freeze_model_preparation_plan(source, json.dumps(graph), (operation,))
    assert secret not in str(error.value)


def test_resource_proposal_preserves_the_frozen_graph_and_requires_it(
    resource_proposal_setup, validated_model_preparation
):
    root, project, release = resource_proposal_setup
    graph, source, operation = validated_model_preparation
    arguments = RuntimeResourceProposalArguments(
        model_name="serving",
        model_path="/workspace/train/adapter",
        gpu_card="H20",
        model_preparation=source,
    )
    with pytest.raises(ValueError, match="Load and freeze"):
        prepare_runtime_resources(root, project, release, arguments)
    plan = freeze_model_preparation_plan(source, json.dumps(graph), (operation,))
    proposal = prepare_runtime_resources(
        root, project, release, arguments, workflow_plan=plan
    )
    assert proposal.setup.model_preparation == plan
    assert proposal.setup.serving_inference_create is not None
    assert (
        proposal.setup.serving_inference_create.model_path == "/workspace/train/adapter"
    )
    assert (
        read_runtime_resource_proposal(root, proposal.project_id, release.release_id)
        == proposal
    )
    inspected = inspect_runtime_resources(root, project, release)
    preparation = inspected["proposal"]["setup"]["model_preparation"]
    assert preparation["workflow_path"] == source.workflow_path
    assert preparation["workflow_sha256"] == fingerprint(graph)
    assert "workflow" not in preparation
    changed = arguments.model_copy(
        update={
            "model_preparation": source.model_copy(
                update={"output_model_path": "/workspace/another-model"}
            )
        }
    )
    with pytest.raises(ValueError, match="differs from the proposal"):
        prepare_runtime_resources(root, project, release, changed, workflow_plan=plan)


def test_resource_inspection_returns_failure_and_repair_without_creating_a_proposal(
    resource_proposal_setup,
):
    root, project, release = resource_proposal_setup
    RuntimeSlotStore(root).save(
        RuntimeSlot(
            project_id=project.project.project_id,
            status="failed",
            error="Preparation failed",
            resource_repair=ResourceRepairStatus(
                failure_id="failure",
                status="pending",
                message="Inspect the model preparation",
            ),
        )
    )
    result = inspect_runtime_resources(root, project, release)
    assert result["approved_base_model_path"] == "/workspace/models/approved-base"
    assert result["proposal"] is None
    assert result["runtime_slot"]["error"] == "Preparation failed"
    assert result["runtime_slot"]["resource_repair"]["status"] == "pending"
    path = (
        project_directory(root, project.project.project_id)
        / "runtime_resource_proposal.json"
    )
    assert not path.exists()
