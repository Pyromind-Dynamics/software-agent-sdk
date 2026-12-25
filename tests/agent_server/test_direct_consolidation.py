"""Exercise the two-stage path using signed plan receipts and a native Eval."""

import pytest

from pyromind_agent_server import echomind_script_consolidation as scripts
from pyromind_agent_server.echomind_consolidation import (
    apply_consolidation,
    consolidation_context,
)
from pyromind_agent_server.echomind_projects import ProjectStore
from pyromind_agent_server.echomind_publication import ProjectPublicationService
from pyromind_agent_server.echomind_resource_proposals import (
    runtime_resource_base_model,
)
from pyromind_common.platform.workflow_replay import prepare_replay_binding
from pyromind_runtime.domain.preparation import ProjectView

from .test_echomind_native_evaluation import (
    _REWARD,
    _VALIDATION,
    approved_evidence as approved_evidence,
    evaluation_shape as evaluation_shape,
    evidence_store as evidence_store,
    inference_graph as inference_graph,
    native_evidence as native_evidence,
    native_setup as native_setup,
    project as project,
)


@pytest.mark.parametrize("approved_evidence", ["workflow_run"], indirect=True)
@pytest.mark.parametrize("evaluation_shape", ["reward"], indirect=True)
def test_labeled_input_compiles_and_keeps_selected_eval(
    native_setup, tmp_path, monkeypatch
):
    case = native_setup
    store = ProjectStore(tmp_path)
    graph = case.project.graph
    graph.nodes.pop(0)
    graph.edges.pop(0)
    source = "/workspace/data/labeled.jsonl"
    fields = {
        "image_field": "images",
        "user_prompt_field": "prompt",
        "assistant_response_field": "gt",
    }
    train = graph.nodes[0]
    train.config["resources"].append({"id": "batch", "uri": source})
    batch = {"name": "source_batch", "resource_id": "batch"}
    train.config["tasks"][0]["inputs"].append(batch)
    project = store.save(case.project)
    approved = case.approved.model_dump(mode="json")
    plan = approved["plan"]
    plan["stages"].pop(0)
    plan["tasks"].pop(0)
    plan["resources"].append({"id": "batch", "name": "Batch", "storage_path": source})
    planned = next(task for task in plan["tasks"] if task["id"] == "train")
    planned["inputs"].append(batch)
    planned["training_data"] = {"splits": {"train": source}, "train_fields": fields}
    view = ProjectView.model_validate(approved)
    workflow = {
        "nodes": [
            {"id": key, "data": {"nodeType": kind, "config": cfg}}
            for key, kind, cfg in (
                ("vision", "DatasetConfigBuilderVisionNode", fields),
                ("data", "DatasetConfigBuilderNode", {"train_data_path": source}),
                ("wandb", "PyroMindWandbConfigBuilderNode", {}),
                ("settings", "TrainingConfigBuilderNode", {}),
                ("lora", "LoraConfigBuilderNode", {}),
                (
                    "model",
                    "ModelConfigBuilderNode",
                    {"model_path": "/workspace/models/base"},
                ),
                ("train", "ModelTrainGRPONode", {"output_path": "/workspace/output"}),
            )
        ],
        "edges": [
            {"source": src, "sourceHandle": key, "target": dst, "targetHandle": key}
            for src, dst, key in (
                ("vision", "data", "dataset_kind_config"),
                ("data", "train", "dataset_config"),
                ("wandb", "train", "wandb_config"),
                ("settings", "train", "training_config"),
                ("lora", "train", "lora_config"),
                ("model", "train", "model_config"),
            )
        ],
    }
    binding = prepare_replay_binding(
        workflow,
        workflow_bindings={"nodes[1].data.config.train_data_path": "train_dataset"},
        original_inputs={"train_dataset": source, "output_uri": "/workspace/output"},
        output_uri="/workspace/runs/{graph_run_id}/train",
        output_node_id="train",
    )
    receipts = case.store.load_workflow_execution_requests.return_value
    receipts.pop("sdk:10")
    receipts["sdk:20"] = receipts["sdk:20"].model_copy(
        update={"workflow": workflow, "replay_binding": binding}
    )
    archive = scripts.FileProductStore(case.root / view.conversation_id)
    monkeypatch.setattr(archive, "load_snapshot", case.store.load_snapshot)
    monkeypatch.setattr(archive, "load_workflow_execution_requests", lambda: receipts)
    monkeypatch.setattr(
        archive, "verify_task_correlation", case.store.verify_task_correlation
    )
    monkeypatch.setattr(scripts, "FileProductStore", lambda _: archive)
    with pytest.raises(ValueError, match="Dataset"):
        consolidation_context(
            project, case.root, approved_project=view, task_ids={"dataset": "10"}
        )
    ctx = consolidation_context(project, case.root, approved_project=view)
    assert ctx.source_batch == source
    assert ctx.evidence.dataset is None
    assert ctx.evidence.eval.native_evaluation
    files = {
        ctx.evidence.eval.native_evaluation.script_uri: case.script,
        "/workspace/reward/manifest.json": _REWARD,
        "/workspace/data/fixed.jsonl": _VALIDATION,
    }

    def generate(**kwargs):
        return scripts.build_script_compilation(
            project,
            ctx,
            case.root,
            case.context,
            versions=None,
            read_replay_file=files.__getitem__,
            **kwargs,
        )

    fixed = generate(follow_serving_model=False)
    assert fixed.proposal
    assert fixed.proposal.model_dump()["follow_serving_model"] is False
    fixed_draft = fixed.review(project, ctx).draft
    assert fixed_draft
    for node in fixed_draft.nodes:
        assert node.config["follow_serving_model"] is False
        assert node.inputs["base_model"].binding.value == "/workspace/models/base"

    result = generate()
    assert not result.blockers and not result.issue
    assert result.proposal and result.proposal.dataset_runtime is None
    assert result.proposal.follow_serving_model
    assert [stage.stage for stage in result.stages] == ["train", "eval"]
    assert "dataset" not in result.assets
    review = scripts.save_script_compilation(store, project, ctx, result, case.root)
    assert review.proposal_sha256
    adopted = apply_consolidation(
        store,
        project,
        conversations_root=case.root,
        task_ids=ctx.evidence.task_ids,
        proposal=result.proposal,
        expected_proposal_sha256=review.proposal_sha256,
        approved_project=view,
    )
    compiled = ProjectPublicationService(tmp_path).resource_setup_release(adopted)
    assert runtime_resource_base_model(compiled) == ctx.base_model
    by_type = {node.type: node for node in compiled.nodes}
    assert by_type.keys() == {"train", "evaluator"}
    training, evaluation = by_type["train"], by_type["evaluator"]
    for node in (training, evaluation):
        assert node.inputs["base_model"].binding.kind == "runtime_slot"
        assert node.inputs["base_model"].binding.name == "serving_model"
    runtime = training.config["train_runtime"]
    assert (
        runtime["workflow_bindings"]["nodes[5].data.config.model_path"] == "base_model"
    )
    assert training.inputs["train_dataset"].binding.name == "source_batch"
    assert "validation_dataset" not in training.inputs
    assert (
        evaluation.inputs["validation_dataset"].binding.value
        == "/workspace/data/fixed.jsonl"
    )
    assert evaluation.config["evaluator_runtime"]["checkpoint_mode"] == "all_saved"
