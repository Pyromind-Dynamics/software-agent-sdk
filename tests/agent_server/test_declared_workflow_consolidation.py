from copy import deepcopy
from hashlib import sha256
from unittest.mock import Mock

import pytest

from pyromind_agent_server import echomind_consolidation_references as refs
from pyromind_agent_server.echomind_consolidation import _validate_stage_config
from pyromind_agent_server.echomind_projects import ProjectNode, ProjectNodeInput
from pyromind_agent_server.echomind_script_consolidation import (
    _research_runtime_reference,
)
from pyromind_common.platform.workflow_replay import (
    get_json_path,
    prepare_replay_binding,
    replay_runtime_config,
    workflow_sha256,
)
from pyromind_runtime.application.consolidation_evidence import (
    ConsolidationEvidence,
    ConsolidationStageEvidence,
    consolidation_definition_sha256,
)
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.workflow_execution import (
    DatasetRecipeReceipt,
    WorkflowExecutionRequest,
)
from pyromind_runtime.infrastructure.file_product_store import FileProductStore


def _port(value=None):
    return ProjectNodeInput.model_validate(
        {
            "artifact_type": "test",
            "schema_ref": "test",
            "binding": {"kind": "literal", "value": value}
            if value is not None
            else {"kind": "node_output", "node_id": "upstream", "port": "output"},
        }
    )


@pytest.fixture
def archived_graphs(monkeypatch):
    conversation = "a" * 32
    root = "/workspace/runs/original/stage"
    train = {
        "nodes": [
            {
                "id": "train",
                "data": {
                    "nodeType": "ModelTrainSFTNode",
                    "config": {
                        "train_path": "/workspace/train.jsonl",
                        "validation_path": "/workspace/fixed-107.jsonl",
                        "output_path": root + "/adapter",
                        "learning_rate": 0.0001,
                    },
                },
            },
            {
                "id": "merge",
                "data": {
                    "nodeType": "ModelMergeLoraNode",
                    "config": {
                        "model_path": "/workspace/base",
                        "output_path": root + "/merged",
                    },
                },
            },
        ],
        "edges": [
            {
                "source": "train",
                "sourceHandle": "model_output_path",
                "target": "merge",
                "targetHandle": "lora_path",
            }
        ],
    }
    auxiliary = {
        "id": "audit",
        "data": {
            "nodeType": "CustomCommandCPUNode",
            "config": {"command": "printf frozen-audit"},
        },
    }
    train["nodes"].append(deepcopy(auxiliary))
    receipts = {}
    for task_id, graph in (("1", train), ("2", train), ("3", train)):
        receipts["sdk:" + task_id] = WorkflowExecutionRequest(
            request_id="sdk:" + task_id,
            conversation_id=conversation,
            workflow_path="version://v" + task_id,
            fingerprint="fingerprint",
            workflow=deepcopy(graph),
            summary={"metadata_source": "studio_task"},
            status="submitted",
            task_id=task_id,
        )
    train_binding = prepare_replay_binding(
        train,
        workflow_bindings={"nodes[0].data.config.train_path": "train_dataset"},
        workflow_templates={
            "nodes[0].data.config.output_path": (
                "/workspace/runs/{graph_run_id}/{stage_run_id}/adapter"
            )
        },
        original_inputs={
            "train_dataset": "/workspace/train.jsonl",
            "graph_run_id": "original",
            "stage_run_id": "stage",
            "output_uri": root + "/merged",
        },
        output_uri="/workspace/runs/{graph_run_id}/{stage_run_id}/merged",
        output_node_id="merge",
        artifact_selection="merged_model",
    )
    receipts["sdk:2"] = receipts["sdk:2"].model_copy(
        update={"replay_binding": train_binding}
    )
    store = Mock(spec=FileProductStore)
    store.load_workflow_execution_requests.return_value = receipts

    def evidence():
        stages = [
            ConsolidationStageEvidence(
                task_id=receipt.task_id,
                source="workflow_execution_request",
                definition_sha256=consolidation_definition_sha256(receipt.workflow),
                revision=receipt.revision,
            )
            for receipt in receipts.values()
        ]
        return ConsolidationEvidence(
            conversation_id=conversation,
            dataset=stages[0],
            train=stages[1],
            eval=stages[2],
        )

    monkeypatch.setattr(
        refs, "select_consolidation_evidence", lambda *a, **kw: evidence()
    )
    return store, receipts, evidence, auxiliary


def test_wandb_autofill_freezes_without_a_historical_credential_task(archived_graphs):
    store, receipts, evidence, _ = archived_graphs
    receipt = receipts["sdk:2"]
    workflow = deepcopy(receipt.workflow)
    workflow["nodes"].append(
        {
            "id": "wandb",
            "data": {
                "nodeType": "PyroMindWandbConfigBuilderNode",
                "config": {"wandb_api_key": "Auto-fill", "wandb_project": "project"},
            },
        }
    )
    binding = receipt.replay_binding.model_copy(
        update={"workflow_sha256": workflow_sha256(workflow)}
    )
    receipts["sdk:2"] = receipt.model_copy(
        update={"workflow": workflow, "replay_binding": binding}
    )

    train = refs.consolidation_references(store, evidence())["train"]
    assert isinstance(train, dict)
    assert train["wandb_credential_task_id"] is None
    candidate = train["runtime_candidate"]
    assert isinstance(candidate, dict)
    assert "wandb_credential_task_id" not in candidate
    assert candidate["workflow"] == workflow


@pytest.mark.parametrize("python", ["python3", "python3 -u"])
@pytest.mark.parametrize("endpoint", ["$param", "${param}"])
def test_declared_graphs_preserve_nodes_cli_and_fixed_parameters(
    archived_graphs, python, endpoint
):
    store, receipts, evidence, auxiliary = archived_graphs
    model = "/workspace/runs/original/stage/merged"
    output = "/workspace/eval/original/report.json"
    command = (
        f"{python} /workspace/custom_score.py --model {model} "
        f'--endpoint "{endpoint}" --dataset /workspace/fixed-test.jsonl '
        f"--report {output}"
    )
    evaluation = {
        "nodes": [
            {
                "id": "score",
                "data": {
                    "nodeType": "CustomCommandCPUNode",
                    "config": {
                        "command": command,
                        "report_path": output,
                        "cpu": 4,
                    },
                },
            },
            deepcopy(auxiliary),
        ],
        "edges": [],
    }
    receipt = receipts["sdk:3"]
    script = b"print('frozen scorer')\n"
    binding = prepare_replay_binding(
        evaluation,
        command_template=command.replace("{", "{{")
        .replace("}", "}}")
        .replace(model, "{candidate_model}")
        .replace(output, "{output_uri}"),
        command_binding_path="nodes[0].data.config.command",
        original_inputs={"candidate_model": model, "output_uri": output},
        output_uri="/workspace/eval/{graph_run_id}/{stage_run_id}/report.json",
        output_node_id="score",
        output_parameter="report_path",
        artifact_selection="evaluation_report",
        assets={"/workspace/custom_score.py": sha256(script).hexdigest()},
    )
    receipts["sdk:3"] = receipt.model_copy(
        update={"workflow": evaluation, "replay_binding": binding}
    )
    source = deepcopy(receipts)
    selected = evidence()
    train = refs.consolidation_references(store, selected)["train"]
    assert isinstance(train, dict)
    runtime = train["runtime_candidate"]
    assert isinstance(runtime, dict)
    graph = runtime["workflow"]
    assert isinstance(graph, dict)
    nodes = graph["nodes"]
    assert isinstance(nodes, list) and len(nodes) == 3
    assert graph == receipts["sdk:2"].workflow
    rendered_train = _validate_stage_config(
        ProjectNode(id="train", type="train", title="Train"),
        runtime,
        {
            "train_dataset": _port(),
            "base_model": _port("/workspace/base"),
            "validation_dataset": _port("/workspace/fixed-107.jsonl"),
        },
        selected.train.task_id,
        selected.train.definition_sha256,
    )
    assert rendered_train
    assert rendered_train["edges"] == graph["edges"]
    train_config = get_json_path(rendered_train, "nodes[0].data.config")
    assert train_config["validation_path"] == "/workspace/fixed-107.jsonl"
    assert train_config["train_path"] == "/workspace/consolidation-probe/train_dataset"
    result = refs.consolidation_evaluation_reference(
        None,
        selected,
        RequestContext(user_id="owner"),
        store=store,
        read_asset=lambda path: script,
    )
    runtime = result["runtime_candidate"]
    assert isinstance(runtime, dict)
    assert result["workflow"] == runtime["workflow"] == evaluation
    assets = result["assets"]
    assert isinstance(assets, dict)
    asset = assets["/workspace/custom_score.py"]
    assert isinstance(asset, dict)
    assert asset["sha256"] == sha256(script).hexdigest()
    rendered_eval = _validate_stage_config(
        ProjectNode(id="eval", type="evaluator", title="Eval"),
        runtime,
        {
            "candidate_model": _port(),
            "validation_dataset": _port("/workspace/fixed-test.jsonl"),
        },
        selected.eval.task_id,
        selected.eval.definition_sha256,
    )
    assert rendered_eval
    assert len(get_json_path(rendered_eval, "nodes")) == len(evaluation["nodes"])
    assert "/workspace/fixed-test.jsonl" in get_json_path(
        rendered_eval, "nodes[0].data.config.command"
    )
    with pytest.raises(ValueError, match="selected research task"):
        _validate_stage_config(
            ProjectNode(id="eval", type="evaluator", title="Eval"),
            runtime,
            {},
            selected.eval.task_id,
            "sha256:" + "0" * 64,
        )
    assert receipts == source


def test_missing_declarations_preserve_original_graphs_and_require_only_bindings(
    archived_graphs,
):
    store, receipts, evidence, _ = archived_graphs
    receipts["sdk:2"] = receipts["sdk:2"].model_copy(update={"replay_binding": None})
    selected = evidence()
    train = refs.consolidation_references(store, selected)["train"]
    evaluation = refs.consolidation_evaluation_reference(
        None,
        selected,
        RequestContext(user_id="owner"),
        store=store,
    )
    for result, receipt in (
        (train, receipts["sdk:2"]),
        (evaluation, receipts["sdk:3"]),
    ):
        assert isinstance(result, dict)
        assert result["workflow"] == receipt.workflow
        assert result["runtime_blocker_code"] == "workflow_binding_required"
        assert "runtime_candidate" not in result


@pytest.mark.parametrize("failure", ["digest", "missing_reader", "asset_changed"])
def test_declared_workflow_checks_digest_and_frozen_asset_bytes(
    archived_graphs, failure
):
    store, receipts, evidence, _ = archived_graphs
    receipt = receipts["sdk:2"]
    binding = receipt.replay_binding
    assert binding
    if failure == "digest":
        replacement = binding.model_copy(update={"workflow_sha256": "0" * 64})
    else:
        replacement = binding.model_copy(
            update={
                "assets": {"/workspace/support.json": sha256(b"frozen").hexdigest()}
            }
        )
    receipts["sdk:2"] = receipt.model_copy(update={"replay_binding": replacement})
    result = refs.consolidation_references(
        store,
        evidence(),
        read_asset=None if failure == "missing_reader" else lambda path: b"changed",
    )["train"]
    assert isinstance(result, dict)
    assert (
        result["runtime_blocker_code"]
        == {
            "digest": "workflow_binding_invalid",
            "missing_reader": "workflow_asset_unavailable",
            "asset_changed": "workflow_asset_changed",
        }[failure]
    )
    assert "runtime_candidate" not in result


@pytest.mark.parametrize(
    "change", ["valid", "corrected", "missing", "digest", "execution", "asset"]
)
def test_supplied_declaration_only_enriches_the_selected_unchanged_graph(
    archived_graphs, change
):
    store, receipts, evidence, _ = archived_graphs
    receipt = receipts["sdk:2"]
    declaration = receipt.replay_binding
    assert declaration
    receipts["sdk:2"] = receipt.model_copy(
        update={
            "replay_binding": declaration.model_copy(
                update={"output_uri": "/workspace/old/{graph_run_id}"}
            )
            if change == "corrected"
            else None,
        }
    )
    if change == "asset":
        declaration = declaration.model_copy(
            update={
                "assets": {"/workspace/support.json": sha256(b"expected").hexdigest()}
            }
        )
    supplied = replay_runtime_config(receipt.workflow, declaration)
    if change == "missing":
        supplied.pop("replay_binding")
    elif change == "digest":
        supplied["replay_binding"]["workflow_sha256"] = "0" * 64
    elif change == "execution":
        supplied["workflow"]["nodes"][0]["data"]["config"]["learning_rate"] = 1
    selected = evidence()
    reference = refs.consolidation_references(store, selected)["train"]
    assert isinstance(reference, dict)
    before = deepcopy(receipts)
    result = _research_runtime_reference(
        store,
        selected.train,
        selected.conversation_id,
        reference,
        supplied,
        lambda path: b"changed",
        RequestContext(user_id="owner"),
    )
    assert receipts == before
    if change in {"valid", "corrected"}:
        assert result["runtime_candidate"] == supplied
        assert "runtime_blocker_code" not in result
    else:
        assert "runtime_candidate" not in result
        assert (
            result["runtime_blocker_code"]
            == {
                "missing": "workflow_binding_required",
                "digest": "workflow_binding_invalid",
                "execution": "workflow_binding_invalid",
                "asset": "workflow_asset_changed",
            }[change]
        )


@pytest.mark.parametrize("uses_gateway", [True, False])
def test_declared_dataset_preserves_only_its_source_task_credential_reference(
    archived_graphs, uses_gateway
):
    store, receipts, evidence, _ = archived_graphs
    prefix = 'export DF_API_KEY="$param"\n' if uses_gateway else ""
    command = prefix + "python3 /workspace/pipeline.py /workspace/source /workspace/out"
    workflow = {
        "nodes": [
            {
                "id": "prepare",
                "data": {
                    "nodeType": "CustomCommandCPUNode",
                    "config": {
                        "command": command,
                        "param": "DF_API_KEY" if uses_gateway else "",
                    },
                },
            }
        ],
        "edges": [],
    }
    template = prefix + "python3 /workspace/pipeline.py {source_batch} {output_uri}"
    script = b"print('dataset fixture')\n"
    binding = prepare_replay_binding(
        workflow,
        command_template=template,
        command_binding_path="nodes[0].data.config.command",
        original_inputs={
            "source_batch": "/workspace/source",
            "output_uri": "/workspace/out",
        },
        output_uri="/workspace/runs/{graph_run_id}/{stage_run_id}/dataset",
        assets={"/workspace/pipeline.py": sha256(script).hexdigest()},
    )
    receipts["sdk:1"] = receipts["sdk:1"].model_copy(
        update={
            "workflow": workflow,
            "replay_binding": binding,
            "dataset_recipe": DatasetRecipeReceipt(
                source_path="/workspace/source",
                output_directory="/workspace/out",
                command_template=template,
                assets=(),
                uses_labeling_gateway=uses_gateway,
            ),
        }
    )
    selected = evidence()
    reference = refs.consolidation_references(
        store, selected, read_asset=lambda path: script
    )["dataset"]
    assert isinstance(reference, dict)
    supplied = replay_runtime_config(workflow, binding)
    result = _research_runtime_reference(
        store,
        selected.dataset,
        selected.conversation_id,
        reference,
        supplied,
        lambda path: script,
        RequestContext(user_id="owner"),
    )
    runtime = result["runtime_candidate"]
    assert isinstance(runtime, dict)
    expected = {**supplied}
    if uses_gateway:
        expected["dataflow_credential_task_id"] = selected.dataset.task_id
    assert runtime == expected
    assert runtime["workflow"] == workflow
    assert "dataflow_credential_task_id" not in supplied
    node = ProjectNode(id="dataset", type="dataset", title="Dataset")
    _validate_stage_config(
        node,
        runtime,
        {"source_batch": _port()},
        selected.dataset.task_id,
        selected.dataset.definition_sha256,
    )
    if uses_gateway:
        with pytest.raises(ValueError):
            _validate_stage_config(
                node,
                {**runtime, "dataflow_credential_task_id": "999"},
                {"source_batch": _port()},
                selected.dataset.task_id,
                selected.dataset.definition_sha256,
            )
