from __future__ import annotations

import hashlib
import json
import runpy
import shlex
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from uuid import uuid4

import pytest
from pyromind_sdk.client.workflow import DslConverter

from pyromind_common.platform.evaluation import bind_evaluation_replay, stage_evaluation
from pyromind_common.platform.evaluation_core import (
    EvaluationOptions,
    _validate_report_ui_bundle,
)
from pyromind_common.platform.preparation import LocalFiles, StagingDirectory
from pyromind_common.platform.workflow_replay import (
    detach_replay_declaration,
    prepare_replay_binding,
    render_replay_workflow,
)


def test_missing_report_runtime_names_the_missing_script(tmp_path):
    with pytest.raises(FileNotFoundError) as caught:
        _validate_report_ui_bundle(tmp_path)
    assert str(tmp_path / "build_report_ui.py") in str(caught.value)


def test_report_runtime_check_preserves_the_failure_reason(tmp_path):
    (tmp_path / "build_report_ui.py").write_text(
        "raise RuntimeError('dependency unavailable')\n"
    )
    with pytest.raises(ValueError, match="dependency unavailable") as caught:
        _validate_report_ui_bundle(tmp_path)
    assert str(tmp_path) in str(caught.value)
    assert "bundle is stale" not in str(caught.value)


@pytest.mark.parametrize("resume", [False, True])
def test_managed_eval_rejects_staging_prediction_scores(monkeypatch, tmp_path, resume):
    monkeypatch.setenv("PYROMIND_EVAL_SUBAGENT_ONLY", "1")
    staging = StagingDirectory(tmp_path / "frozen", "/workspace/jobs/evaluation")
    run_id = uuid4()
    source = "/workspace/datasets/val.jsonl"
    if resume:
        staging.local.mkdir()
        (staging.local / "evaluation-definition.json").write_text(
            json.dumps(
                {
                    "kind": "prediction_evaluation",
                    "input_path": "/datasets/val.jsonl",
                    "run_id": str(run_id),
                }
            )
        )
        options = EvaluationOptions(
            operation="resume", input_path=source, resume_run_id=run_id
        )
    else:
        options = EvaluationOptions(
            operation="score", input_path=source, source_manifest_path="sources.json"
        )
    with pytest.raises(PermissionError, match="run_checkpoint_eval"):
        stage_evaluation(
            options,
            files=LocalFiles(tmp_path),
            staging=staging,
            runtime_dir=tmp_path,
            run_id=run_id,
        )


def test_staging_rejects_custom_served_model_name_locally(tmp_path: Path):
    (tmp_path / "dataset.json").write_text('{"user_prompt_field": "prompt"}')
    (tmp_path / "evaluation.json").write_text(
        '{"mode": "baseline_predictions", "task_prompt": "Predict the label"}'
    )
    staging = StagingDirectory(tmp_path / "frozen", "/workspace/jobs/evaluation")
    with pytest.raises(ValueError, match="served_model_name='default'"):
        stage_evaluation(
            EvaluationOptions(
                operation="inference",
                input_path="/workspace/datasets/val.jsonl",
                model_path="/workspace/models/candidate",
                served_model_name="custom-model",
                dataset_config_path="dataset.json",
                evaluation_config_path="evaluation.json",
            ),
            files=LocalFiles(tmp_path),
            staging=staging,
            runtime_dir=Path(__file__).resolve().parents[3]
            / ".agents/skills/inference-evaluation/scripts",
            run_id=uuid4(),
        )
    assert not staging.local.exists()


@pytest.mark.parametrize(
    ("architecture", "loader"), [("qwen3_vl", "qwen3vl"), ("qwen3_5", "qwen3.5")]
)
def test_sdk_lora_staging_uses_base_architecture_and_one_merge_gpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, architecture: str, loader: str
):
    (tmp_path / "dataset.json").write_text(
        json.dumps({"user_prompt_field": "prompt", "reference_field": "answer"})
    )
    (tmp_path / "evaluation.json").write_text(
        json.dumps(
            {
                "mode": "agent_rubric",
                "model_source": {
                    "type": "checkpoint",
                    "kind": "lora",
                    "base_model": "/workspace/models/internal-alias",
                },
                "rubrics": [
                    {
                        "name": "exact",
                        "criterion": "match",
                        "weight": 1,
                        "evaluator": {"type": "exact_match"},
                    }
                ],
            }
        )
    )
    original_read_text = LocalFiles.read_text
    config_reads = []

    def read_text(files: LocalFiles, path: str) -> str:
        if path == "/workspace/models/internal-alias/config.json":
            config_reads.append(path)
            return json.dumps({"model_type": architecture})
        return original_read_text(files, path)

    monkeypatch.setattr(LocalFiles, "read_text", read_text)
    options = EvaluationOptions(
        operation="inference",
        input_path="/workspace/datasets/val.jsonl",
        model_path="/workspace/train/checkpoint-100",
        dataset_config_path="dataset.json",
        evaluation_config_path="evaluation.json",
        gpu_count=2,
    )
    staged = stage_evaluation(
        options,
        files=LocalFiles(tmp_path),
        staging=StagingDirectory(tmp_path / "frozen", "/workspace/jobs/evaluation"),
        runtime_dir=Path(__file__).resolve().parents[3]
        / ".agents/skills/inference-evaluation/scripts",
        run_id=uuid4(),
    )
    graph = DslConverter().from_python(staged.dsl, name=staged.name)
    configs = {
        node["data"]["nodeType"]: node["data"]["config"] for node in graph["nodes"]
    }
    assert config_reads == ["/workspace/models/internal-alias/config.json"]
    assert configs["ModelMergeLoraNode"]["model_type"] == loader
    assert configs["ModelMergeLoraNode"]["gpu_count"] == 1
    assert configs["VLLMInference"]["gpu_count"] == 2


@pytest.mark.parametrize("lora", [False, True])
@pytest.mark.parametrize("symlink", [False, True])
def test_staged_evaluation_declares_replay_without_changing_the_validated_graph(
    tmp_path: Path, lora: bool, symlink: bool
):
    (tmp_path / "dataset.json").write_text(
        json.dumps({"user_prompt_field": "prompt", "reference_field": "answer"})
    )
    source = (
        {
            "type": "checkpoint",
            "kind": "lora",
            "base_model": "/workspace/base",
            "model_type": "qwen3vl",
        }
        if lora
        else {"type": "storage"}
    )
    (tmp_path / "evaluation.json").write_text(
        json.dumps(
            {
                "mode": "agent_rubric",
                "model_source": source,
                "rubrics": [
                    {
                        "name": "exact",
                        "criterion": "match",
                        "weight": 1,
                        "evaluator": {"type": "exact_match"},
                    }
                ],
            }
        )
    )
    local = tmp_path / "frozen"
    if symlink:
        target = tmp_path / "frozen-real"
        target.mkdir()
        local.symlink_to(target, target_is_directory=True)
    staging = StagingDirectory(local, "/workspace/jobs/evaluation")
    run_id = uuid4()
    staged = stage_evaluation(
        EvaluationOptions(
            operation="inference",
            input_path="/workspace/datasets/{fixed}.jsonl",
            model_path="/workspace/train/checkpoint",
            dataset_config_path="dataset.json",
            evaluation_config_path="evaluation.json",
        ),
        files=LocalFiles(tmp_path),
        staging=staging,
        runtime_dir=Path(__file__).resolve().parents[3]
        / ".agents/skills/inference-evaluation/scripts",
        run_id=run_id,
    )
    graph = DslConverter().from_python(staged.dsl, name=staged.name)
    graph["nodes"].reverse()
    original = deepcopy(graph)
    declared = bind_evaluation_replay(graph, staged)
    assert staged.replay_declaration_path == (
        staging.local.resolve() / "replay-declaration.json"
    )
    separate_process = subprocess.run(
        [
            sys.executable,
            "-c",
            "import json, sys; from pathlib import Path; "
            "from pyromind_common.platform.evaluation import bind_evaluation_replay; "
            "print(json.dumps(bind_evaluation_replay("
            "json.load(sys.stdin), Path(sys.argv[1]))))",
            str(staged.replay_declaration_path),
        ],
        input=json.dumps(graph),
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(separate_process.stdout) == declared
    clean, declaration = detach_replay_declaration(declared)
    assert graph == clean == original
    assert declaration is not None and "workflow_sha256" not in declaration
    binding = prepare_replay_binding(clean, **declaration)
    assert binding.original_inputs["graph_run_id"] == str(run_id)
    assert binding.input_names() == {"candidate_model", "output_uri", "graph_run_id"}
    assert binding.assets["/workspace/jobs/evaluation/evaluation_config.json"] == (
        hashlib.sha256(
            (staging.local / "evaluation_config.json").read_bytes()
        ).hexdigest()
    )
    assert not any(path.endswith("replay-declaration.json") for path in binding.assets)
    assert render_replay_workflow(clean, binding, binding.original_inputs) == original

    candidate = "/workspace/new model's $literal"
    output = "/workspace/new run's $literal/report.json"
    rendered = render_replay_workflow(
        clean,
        binding,
        {"candidate_model": candidate, "output_uri": output, "graph_run_id": "new-run"},
    )
    configs = {
        node["data"]["nodeType"]: node["data"]["config"] for node in rendered["nodes"]
    }
    command = shlex.split(configs["CustomCommandCPUNode"]["command"])
    assert command[command.index("--model-reference") + 1] == "/new model's $literal"
    assert command[command.index("--output-dir") + 1] == str(Path(output).parent)
    assert command[command.index("--run-id") + 1] == "new-run"
    assert (
        command[command.index("--dataset-path") + 1]
        == "/workspace/datasets/{fixed}.jsonl"
    )
    assert command[command.index("--report-assets-dir") + 1] == staging.storage
    if lora:
        assert configs["ModelMergeLoraNode"]["lora_path"] == candidate
        assert configs["ModelMergeLoraNode"]["model_path"] == "/workspace/base"
        assert configs["ModelMergeLoraNode"]["output_path"] == (
            str(Path(output).parent / "merged-model")
        )
    else:
        assert configs["VLLMInference"]["model_path"] == candidate
    assert rendered["edges"] == original["edges"]
    worker = next(node for node in graph["nodes"] if str(node["id"]) == "2")
    worker["data"]["config"]["command"] += " && echo changed"
    with pytest.raises(ValueError, match="restore the archived workflow"):
        bind_evaluation_replay(graph, staged)


@pytest.mark.parametrize("form", ["worker", "bundle", "lookup"])
@pytest.mark.parametrize("operation", ["inference", "score"])
def test_staged_project_reward_can_be_loaded_by_the_evaluation_worker(
    tmp_path, evaluation_reward_bundle, form, operation
):
    bundle = evaluation_reward_bundle
    reward = (
        {
            "directory": bundle["snapshot"]["storage_ref"],
            "manifest_sha256": bundle["manifest_digest"],
        }
        if form == "worker"
        else {"reward_bundle": bundle, "studio_entry": "/reward-bundle/studio_entry.py"}
        if form == "lookup"
        else bundle
    )
    original = deepcopy(reward)
    (tmp_path / "dataset.json").write_text('{"user_prompt_field": "prompt"}')
    (tmp_path / "evaluation.json").write_text('{"mode": "agent_rubric"}')
    (tmp_path / "sources.json").write_text(
        json.dumps(
            {
                "evaluations": [
                    {
                        "step": 1,
                        "path": "/workspace/predictions/eval_step_1.jsonl",
                        "sha256": "a" * 64,
                    }
                ]
            }
        )
    )
    options = EvaluationOptions.model_validate(
        {
            "operation": operation,
            "input_path": "/workspace/input.jsonl",
            **(
                {"source_manifest_path": "sources.json"}
                if operation == "score"
                else {
                    "model_path": "/workspace/models/candidate",
                    "dataset_config_path": "dataset.json",
                    "evaluation_config_path": "evaluation.json",
                }
            ),
        }
    )
    runtime = (
        Path(__file__).resolve().parents[3]
        / ".agents/skills/inference-evaluation/scripts"
    )
    staging = StagingDirectory(tmp_path / "frozen", "/workspace/jobs/evaluation")
    run_id = uuid4()
    stage_evaluation(
        options,
        files=LocalFiles(tmp_path),
        staging=staging,
        runtime_dir=runtime,
        run_id=run_id,
        frozen_reward=reward,
    )
    binding_path = staging.local / "frozen_reward.json"
    frozen = binding_path.read_bytes()
    loader = runpy.run_path(str(staging.local / "frozen_reward.py"))["load_reward"]
    adapter, spec, prompt = loader(json.loads(frozen), mount=tmp_path)
    case = adapter.parse_record(
        {"id": "case", "input": "question", "response": "ok"}, {}
    )
    assert adapter.score_case(case, spec)["overall_score"] == 0.75
    assert prompt == "Use the frozen task prompt."
    assert reward == original
    stage_evaluation(
        EvaluationOptions(
            operation="resume", input_path=options.input_path, resume_run_id=run_id
        ),
        files=LocalFiles(tmp_path),
        staging=staging,
        runtime_dir=runtime,
        run_id=run_id,
        frozen_reward=reward,
    )
    assert binding_path.read_bytes() == frozen
