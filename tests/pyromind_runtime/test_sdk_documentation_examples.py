from __future__ import annotations

import ast
import hashlib
import importlib
import importlib.util
import inspect
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import httpx
import pytest
import requests
from pydantic import ValidationError
from pyromind_sdk import PyroMindAPIClient
from pyromind_sdk.client.studio import StudioClient
from requests.adapters import HTTPAdapter

from pyromind_common.platform import (
    evaluation,
    preparation,
    progress,
    token_budget,
    workflows,
)
from pyromind_common.platform.evaluation_core import EvaluationConfig, EvaluationOptions
from pyromind_common.platform.scene_options import PipelineOptions
from pyromind_runtime.application.plan_execution import independent_plan_steps
from pyromind_runtime.application.training_evaluations import digest as batch_digest
from pyromind_runtime.domain.capabilities import HarnessCapabilities
from pyromind_runtime.domain.experiment_execution import ExperimentExecutionView
from pyromind_runtime.domain.preparation import ProjectView
from pyromind_runtime.domain.snapshot import ConversationSnapshot


ROOT = Path(__file__).resolve().parents[2]
MANUAL = "knowledge/sdk/agent-operations.mdx"
EVAL_REFS = ".agents/skills/inference-evaluation/references"
EVALUATION = f"{EVAL_REFS}/evaluation-submission.md"
RECOVERY = f"{EVAL_REFS}/evaluation-recovery.md"
PLANNING = ".agents/skills/model-evaluation-preparation/references"
REWARD_REFERENCES = {
    "model-evaluation-preparation": {
        "references/reward-review.md",
        "references/reward-freeze.md",
    },
    "inference-evaluation": {
        "references/reward-interface.md",
        "references/reward-rescoring.md",
        "references/visual-judge.md",
    },
}


def _example(path: str, heading: str, block_index: int | None = None) -> str:
    text = (ROOT / path).read_text()
    start = re.search(rf"(?m)^#+ {re.escape(heading)}\n", text)
    assert start is not None
    section = re.split(r"(?m)^#+ ", text[start.end() :], maxsplit=1)[0]
    blocks = re.findall(r"```python\n(.*?)```", section, re.DOTALL)
    if block_index is None:
        assert len(blocks) == 1
        return blocks[0]
    return blocks[block_index]


def test_custom_text_reward_example_matches_trainer_inputs():
    path = ".agents/skills/generate-workflow-dsl/references/custom-python-assets.md"
    namespace = {}
    exec(compile(_example(path, "Reward", 0), path, "exec"), namespace)
    reward = namespace["business_reward"]
    namespace["label"] = "0. open xyxy=[1,2,3,4]"
    exec(compile(_example(path, "Reward", 1), path, "exec"), namespace)
    assert namespace["expected"] == [1.0, 0.0, 1.0, 1.0]
    block = {"type": "text", "text": "a"}
    for content in ([block, block], [{**block, "type": "image"}]):
        assert reward([{"role": "assistant", "content": content}], gt=["a"]) == [0.0]
    batch = [[{"role": "assistant", "content": " A "}], "B", []]
    labels = ["A", "A", ""]
    assert reward(batch, labels) == [1.0, 0.0, 0.0]
    assert reward(completions=batch, ground_truth=labels) == reward(batch, gt=labels)
    assert reward(batch, gt=labels, completion_ids=[]) == [1.0, 0.0, 0.0]
    for invalid in (None, [], ["a"], ["a", "b", None], "abc"):
        with pytest.raises(ValueError, match="one text label"):
            reward(batch, ground_truth=invalid)


@pytest.mark.parametrize(
    ("path", "heading", "method", "kind"),
    [
        (MANUAL, "提交工作流", "submit_validated_workflow", "workflow_run"),
        (MANUAL, "批量提交", "submit_validated_workflows", "workflow_run"),
        (MANUAL, "调试工作流", "submit_validated_workflow", "workflow_debug"),
        (
            ".agents/skills/debug-workflow/SKILL.md",
            "提交与回调",
            "submit_validated_workflow",
            "workflow_debug",
        ),
        (
            ".agents/skills/data-processing/SKILL.md",
            "SDK 最小示例",
            "submit_validated_workflow",
            "data_preparation",
        ),
        (
            ".agents/skills/workflow-execution/SKILL.md",
            "Submit the validated workflow",
            "submit_validated_workflow",
            "workflow_run",
        ),
        (
            ".agents/skills/inference-evaluation/references/command-node-pipeline.md",
            "提交已校验评测",
            "submit_validated_workflow",
            "evaluation",
        ),
        (EVALUATION, "提交本次评测", "submit_validated_workflow", "evaluation"),
        (RECOVERY, "读取一次进度", "read_progress", None),
        (RECOVERY, "停止本次任务", "stop", None),
    ],
)
def test_sdk_documentation_examples_use_real_clients_and_supplied_context(
    path, heading, method, kind, tmp_path, monkeypatch, capsys
):
    contexts = {
        name: f"supplied-association/{name}:unchanged"
        for name in ("workflow_run", "workflow_debug", "evaluation")
    }
    monkeypatch.setenv("PYROMIND_TASK_CONTEXTS", json.dumps(contexts))
    project_out_id = "supplied-project-association/dataset:attempt-2"
    workflow_out_id = "supplied-project-association/workflow:attempt-2"
    monkeypatch.setenv(
        "PYROMIND_PROJECT_EXECUTIONS",
        json.dumps(
            [
                {
                    "project_id": "current-project",
                    "task_id": "prepare-data",
                    "attempt": 2,
                    "out_ids": {
                        "data_preparation": project_out_id,
                        "workflow_run": workflow_out_id,
                    },
                }
            ]
        ),
    )
    monkeypatch.setenv("PYROMIND_API_KEY", "documentation-example-test-key")
    monkeypatch.setenv("PYROMIND_BASE_URL", "https://platform.example/api/v1")
    monkeypatch.setenv("PYROMIND_DEBUG_STATE_PATH", str(tmp_path / "budget.json"))
    network = Mock(side_effect=AssertionError("Documentation must not send requests"))
    monkeypatch.setattr(requests.Session, "request", network)
    receipt = str(tmp_path / "unopened-receipt")
    namespace = {
        "validated_workflow_path": receipt,
        "validated_workflow_paths": [receipt, str(tmp_path / "second-receipt")],
        "dsl_path": "public_data/workflow_canvas/workflow.py",
        "replay_declaration_path": str(tmp_path / "replay-declaration.json"),
        "task_id": "existing-task",
        "output_dir": "/workspace/agent-runs/example/output",
        "sample_output_dir": "/workspace/agent-runs/example/local-sample",
        "project_id": "current-project",
        "plan_task_id": "prepare-data",
        "attempt": 2,
    }
    module = (
        StudioClient if method == "stop" else progress if kind is None else workflows
    )
    signature = inspect.signature(getattr(module, method))
    calls = []

    def invoke(*args, **kwargs):
        bound = signature.bind(*args, **kwargs).arguments
        calls.append(bound)
        if method == "read_progress":
            return progress.ProgressSnapshot(output_dir=bound["output_dir"])
        result = SimpleNamespace(task_id="created-task", status="pending")
        return [result] if method == "submit_validated_workflows" else result

    monkeypatch.setattr(module, method, invoke)
    block_index = 5 if kind == "data_preparation" else None
    exec(compile(_example(path, heading, block_index), path, "exec"), namespace)
    output = capsys.readouterr().out
    assert len(calls) == 1
    call = calls[0]
    if method == "read_progress":
        assert call["output_dir"] == namespace["output_dir"]
        assert call["tail_lines"] == 5
    else:
        assert "created-task" in output
        assert "pending" in output
        client = namespace["client"]
        assert isinstance(client, PyroMindAPIClient)
        adapter = client.studio.session.get_adapter(client.studio.base_url)
        assert isinstance(adapter, HTTPAdapter)
        assert adapter.max_retries.total == 0
        if method == "stop":
            assert call["self"] is client.studio
            assert call["task_id"] == namespace["task_id"]
        else:
            assert kind is not None
            assert call["client"] is client
            if path == ".agents/skills/workflow-execution/SKILL.md":
                assert call["out_id"] == workflow_out_id
            else:
                assert call["out_id"] == (
                    project_out_id if kind == "data_preparation" else contexts[kind]
                )
            if method == "submit_validated_workflows":
                assert (
                    call["validated_workflow_paths"]
                    == namespace["validated_workflow_paths"]
                )
            else:
                assert call["validated_workflow_path"] == receipt
                if kind == "workflow_run":
                    assert call["dsl_path"] == namespace["dsl_path"]
            if kind == "evaluation":
                assert (
                    call["replay_declaration_path"]
                    == namespace["replay_declaration_path"]
                )
            if kind == "workflow_debug":
                assert call["budget"].state_path == tmp_path / "budget.json"
            else:
                assert "budget" not in call
            if kind == "data_preparation":
                assert call["dataset_sample_dir"] == namespace["sample_output_dir"]
    network.assert_not_called()


def test_dataset_preparation_example_reports_the_staged_dsl(
    tmp_path, monkeypatch, capsys
):
    (tmp_path / ".agents").symlink_to(ROOT / ".agents", target_is_directory=True)
    (tmp_path / "pipeline.py").write_text("print('pipeline')\n")
    (tmp_path / "export.py").write_text("print('export')\n")
    monkeypatch.chdir(tmp_path)
    network = Mock(side_effect=AssertionError("Preparation must not send requests"))
    monkeypatch.setattr(requests.Session, "request", network)
    monkeypatch.setattr(httpx.Client, "send", network)
    monkeypatch.setattr(StudioClient, "create", network)

    def mounted(cls, path):
        local = Path(path)
        relative = local.relative_to(tmp_path).as_posix()
        return preparation.StagingDirectory(local, f"/workspace/example/{relative}")

    monkeypatch.setattr(preparation.StagingDirectory, "mounted", classmethod(mounted))
    namespace: dict[str, Any] = {
        "options": PipelineOptions(
            script_path="pipeline.py",
            sft_export_script_path="export.py",
            input_path="/workspace/source.jsonl",
            model_profile="none",
        ),
        "train_fields": {
            "image_field": "images",
            "system_prompt_field": "system_prompt",
            "user_prompt_field": "user_prompt",
            "assistant_response_field": "gt",
        },
        "train_uses_validation": False,
        "source_fields": None,
    }
    path = ".agents/skills/data-processing/SKILL.md"
    for index in (1, 2):
        exec(compile(_example(path, "SDK 最小示例", index), path, "exec"), namespace)
    metadata = json.loads(capsys.readouterr().out)
    dsl_path = tmp_path / metadata["dsl_path"]
    assert dsl_path.is_file()
    staged = namespace["staged"]
    assert dsl_path == staged.workflow_path
    assert dsl_path.read_text() == staged.dsl
    assert metadata["name"] == staged.name
    assert "CustomCommandCPUNode(" in staged.dsl
    assert set(metadata) == {"dsl_path", "name"}
    network.assert_not_called()


@pytest.mark.parametrize("scored", [False, True])
def test_init_template_stages_separate_inputs_once_locally(
    tmp_path, monkeypatch, capsys, scored
):
    source = tmp_path / "representative.jsonl"
    source.write_text(
        '{"id":"one","user_prompt":"Inspect","images":[],"answer":"OK"}\n'
    )
    (tmp_path / ".agents").symlink_to(ROOT / ".agents", target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    network = Mock(side_effect=AssertionError("Init preparation must remain local"))
    monkeypatch.setattr(requests.Session, "request", network)
    monkeypatch.setattr(httpx.Client, "send", network)
    monkeypatch.setattr(StudioClient, "create", network)

    def mounted(cls, path):
        local = Path(path)
        relative = local.relative_to(tmp_path).as_posix()
        return preparation.StagingDirectory(local, f"/workspace/example/{relative}")

    monkeypatch.setattr(preparation.StagingDirectory, "mounted", classmethod(mounted))
    stage = Mock(wraps=evaluation.stage_evaluation)
    monkeypatch.setattr(evaluation, "stage_evaluation", stage)
    prompt = "Inspect the supplied sample."
    budget = token_budget.plan_token_budget(
        stage="Eval" if scored else "Init",
        model="/workspace/models/confirmed-base",
        datasets={source: 0},
        fields={"user_prompt_field": "user_prompt", "media_field": "images"},
        reserve=1024,
        instruction="" if scored else prompt,
        mount=str(tmp_path),
    )
    assert budget["source"] == "estimated"
    namespace: dict[str, Any] = {
        "max_model_len": budget["suggested"]["max_model_len"],
        "scored": scored,
        "source_path": str(source),
        "model_path": "/workspace/models/confirmed-base",
        "model_source": {"type": "storage"},
        "task_prompt": prompt,
        "gpu_product": "NVIDIA-L40S",
        "gpu_count": 1,
    }
    path = f"{PLANNING}/baseline-init.md"
    exec(compile(_example(path, "训练前 Init", 0), path, "exec"), namespace)
    stage.assert_called_once()
    options = namespace["options"]
    assert isinstance(options, EvaluationOptions)
    assert options.input_path == str(source)
    assert options.max_model_len == namespace["max_model_len"]
    assert options.gpu_product == namespace["gpu_product"]
    assert options.gpu_count == namespace["gpu_count"]
    assert (
        not {"mode", "task_prompt", "generation", "model_source"}
        & options.model_fields_set
    )
    inputs = namespace["inputs"]
    staging = namespace["staging"]
    assert isinstance(inputs, Path)
    assert isinstance(staging, preparation.StagingDirectory)
    assert inputs.parent.name == "inputs"
    assert staging.local.parent.name == "runs"
    assert inputs.name == staging.local.name == str(namespace["run_id"])
    assert inputs != staging.local
    dataset_path = tmp_path / options.dataset_config_path
    config_path = tmp_path / options.evaluation_config_path
    assert dataset_path.parent == config_path.parent == inputs
    assert json.loads(dataset_path.read_text())["media_field"] == "images"
    config = EvaluationConfig.model_validate_json(config_path.read_text())
    if scored:
        assert config.mode == "agent_rubric"
        assert json.loads(dataset_path.read_text())["reference_field"] == "answer"
        assert config.rubrics[0].evaluator.type == "exact_match"
        assert config.task_prompt is None and config.baseline_dataset_sha256 is None
    else:
        assert config.mode == "baseline_predictions"
        assert config.task_prompt == namespace["task_prompt"]
        assert (
            config.baseline_dataset_sha256
            == hashlib.sha256(source.read_bytes()).hexdigest()
        )
    assert (staging.local / "workflow.py").is_file()
    assert (staging.local / "evaluation_config.json").is_file()
    assert str(namespace["run_id"]) in capsys.readouterr().out
    with pytest.raises(ValidationError) as misplaced:
        EvaluationOptions.model_validate({**options.model_dump(), "mode": config.mode})
    assert misplaced.value.errors()[0]["loc"] == ("mode",)
    with pytest.raises(ValidationError) as misplaced:
        EvaluationConfig.model_validate(
            {**config.model_dump(), "operation": "inference"}
        )
    assert misplaced.value.errors()[0]["loc"] == ("operation",)
    if not scored:
        args: dict[str, Any] = dict(
            source_path=str(source),
            mapping={"user_prompt_field": "user_prompt", "media_field": "images"},
            model_path=namespace["model_path"],
            model_source=namespace["model_source"],
            task_prompt=namespace["task_prompt"],
            gpu_product=namespace["gpu_product"],
            gpu_count=namespace["gpu_count"],
        )
        compact = evaluation.stage_prediction_init(**args)
        assert compact["run_id"] != str(namespace["run_id"])
        assert Path(compact["workflow_path"]).is_file()
        assert Path(compact["replay_declaration_path"]).is_file()
        generated = stage.call_args.args[0]
        for field in ("dataset_config_path", "evaluation_config_path"):
            assert json.loads(
                Path(getattr(generated, field)).read_text()
            ) == json.loads(Path(getattr(options, field)).read_text())
        args["mapping"]["reference_field"] = "answer"
        with pytest.raises(ValueError, match="inputs only"):
            evaluation.stage_prediction_init(**args)
        assert stage.call_count == 2
    network.assert_not_called()


def _reference(node: ast.expr, names: dict[str, Any]) -> Any:
    if isinstance(node, ast.Name):
        return names.get(node.id)
    if isinstance(node, ast.Attribute):
        owner = _reference(node.value, names)
        return getattr(owner, node.attr) if owner is not None else None
    if isinstance(node, ast.Call):
        constructor = _reference(node.func, names)
        return constructor if inspect.isclass(constructor) else None
    return None


@pytest.mark.parametrize(
    "skill",
    [
        "data-processing",
        "sandbox",
        "generate-workflow-dsl",
        "model-evaluation-preparation",
        "frozen-reward-evaluation",
        "debug-workflow",
        "workflow-execution",
        "inference-evaluation",
    ],
)
def test_skill_sdk_examples_import_real_modules_and_bind_call_signatures(
    skill, monkeypatch
):
    network = Mock(side_effect=AssertionError("Documentation must not send requests"))
    monkeypatch.setattr(requests.Session, "request", network)
    path = ROOT / ".agents/skills" / skill / "SKILL.md"
    text = path.read_text()
    if skill in REWARD_REFERENCES:
        refs = re.findall(r"\]\((references/[^)#]+[.]md)(?:#[^)]*)?\)", text)
        assert REWARD_REFERENCES[skill] <= set(refs)
        for ref in dict.fromkeys(refs):
            text += "\n" + (path.parent / ref).read_text()

        assert "rubric-elicitation" not in text

        # Match the skill's local-only PYTHONPATH, never the platform SDK bundle.
        scripts = (ROOT / PLANNING).parent / "scripts"
        spec = importlib.util.spec_from_file_location(
            "review_cards", scripts / "review_cards.py"
        )
        assert spec and spec.loader
        review = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, "review_cards", review)
        spec.loader.exec_module(review)
    blocks = re.findall(r"```python\n(.*?)```", text, re.DOTALL)
    assert blocks
    with PyroMindAPIClient(
        api_key="documentation-example-test-key",
        base_url="https://platform.example/api/v1",
        max_retries=0,
    ) as client:
        for block in blocks:
            tree = ast.parse(block)
            names: dict[str, Any] = {"client": client}
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    assert node.module is not None
                    module = importlib.import_module(node.module)
                    for alias in node.names:
                        names[alias.asname or alias.name] = getattr(module, alias.name)
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        name = alias.asname or alias.name.split(".")[0]
                        names[name] = importlib.import_module(
                            alias.name if alias.asname else name
                        )
            checked = 0
            for call in (node for node in ast.walk(tree) if isinstance(node, ast.Call)):
                target = _reference(call.func, names)
                if target is None or not (
                    target.__module__.startswith(("pyromind_sdk", "pyromind_common"))
                    or target.__module__ == "review_cards"
                ):
                    continue
                signature = inspect.signature(target)
                args = [object() for _ in call.args]
                if (
                    isinstance(call.func, ast.Attribute)
                    and isinstance(call.func.value, ast.Call)
                    and "self" in signature.parameters
                ):
                    args.insert(0, object())
                kwargs = {
                    keyword.arg: object()
                    for keyword in call.keywords
                    if keyword.arg is not None
                }
                assert len(kwargs) == len(call.keywords)
                signature.bind(*args, **kwargs)
                if target is PyroMindAPIClient:
                    retries = next(
                        kw.value for kw in call.keywords if kw.arg == "max_retries"
                    )
                    assert isinstance(retries, ast.Constant) and retries.value == 0
                checked += 1
            assert checked, f"No SDK calls checked in {path}"
    network.assert_not_called()


@pytest.mark.parametrize("status", ["ready", "blocked"])
def test_thinking_init_example_stages_only_a_verified_parser(status, monkeypatch):
    path = f"{EVAL_REFS}/thinking-init.md"
    example = _example(path, "Thinking Init 响应格式自修复")
    parser = {"reasoning_field": "analysis_text", "answer_field": "output_text"}
    result: dict[str, Any] = {"status": status}
    if status == "ready":
        result["response_parser"] = parser
    inspect_repair = Mock(return_value=result)
    stage = Mock()
    monkeypatch.setattr(evaluation, "inspect_init_response_repair", inspect_repair)
    monkeypatch.setattr(evaluation, "stage_init_response_repair", stage)

    exec(compile(example, path, "exec"), {"run_id": "failed-run"})
    inspect_repair.assert_called_once_with(run_id="failed-run")
    if status == "ready":
        stage.assert_called_once_with(run_id="failed-run", response_parser=parser)
    else:
        stage.assert_not_called()


def test_comparison_skill_example_waits_for_both_registered_reports():
    skill = ROOT / PLANNING / "plan.md"
    section = skill.read_text().split("### 比较结果的依赖", 1)[1]
    inputs = json.loads(section.split("```json", 1)[1].split("```", 1)[0])
    candidates = ("eval_first", "eval_second")
    assert {item["task_id"] for item in inputs} == set(candidates)
    tasks = [
        dict(
            id=key,
            name=key,
            stage_id="eval",
            kind="model_eval",
            outputs=[dict(name="candidate_report", kind="report")],
        )
        for key in candidates
    ]
    tasks.append(
        dict(
            id="compare",
            name="Compare",
            stage_id="eval",
            kind="analysis",
            inputs=inputs,
            outputs=[dict(name="comparison", kind="report")],
        )
    )
    project = ProjectView.model_validate(
        dict(
            project_id="p",
            conversation_id="c",
            plan_sequence=1,
            creation_command_id="plan",
            plan=dict(stages=[dict(id="eval", name="Eval", kind="eval")], tasks=tasks),
        )
    )

    def eligible(ready):
        runs = tuple(
            ExperimentExecutionView(
                run_id=f"p:{key}:1",
                project_id="p",
                plan_sequence=1,
                plan_attempt=1,
                task_id=key,
                task_name=key,
                stage_id="eval",
                role_id="main",
                state="succeeded",
                report_state="ready" if key in ready else "registering",
                artifacts=({"artifact_id": key},) if key in ready else (),
                delivery_outputs={"candidate_report": f"/workspace/{key}.html"},
            )
            for key in candidates
        )
        snapshot = ConversationSnapshot(
            conversation_id="c",
            capabilities=HarnessCapabilities(),
            experiment_executions=runs,
        )
        return [task.id for task, _, _ in independent_plan_steps(project, snapshot, [])]

    assert eligible(set()) == []
    for candidate in candidates:
        assert eligible({candidate}) == []
    assert eligible(set(candidates)) == ["compare"]


def test_stage_approved_iteration_score_from_mounted_init(tmp_path, monkeypatch):
    root = tmp_path / ".pyromind-agent" / "session"
    source = root / "public_data/init/runs/original/predictions.jsonl"
    source.parent.mkdir(parents=True)
    source.write_text('{"id":"sample","prediction":"ok"}')
    (root / ".agents").symlink_to(ROOT / ".agents", target_is_directory=True)
    monkeypatch.chdir(root)
    network = Mock(side_effect=AssertionError("Staging must stay offline"))
    monkeypatch.setattr(httpx.Client, "send", network)
    monkeypatch.setattr(StudioClient, "create", network)
    storage = "/" + str(source.relative_to(tmp_path))
    binding = {
        "approval_id": "approved",
        "baseline_run_id": "original",
        "predictions_path": storage,
        "predictions_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "frozen_reward": {"directory": "/reward", "manifest_sha256": "a" * 64},
        "validation": {"path": "/validation.jsonl", "sha256": "b" * 64},
        "out_id": "signed-address",
    }

    def mounted(cls, path):
        return cls(path, "/workspace/" + str(path.relative_to(tmp_path)))

    monkeypatch.setattr(preparation.StagingDirectory, "mounted", classmethod(mounted))
    monkeypatch.setattr(
        evaluation,
        "to_agent_storage_path",
        lambda path: str(tmp_path / path.lstrip("/")),
    )
    monkeypatch.setenv("PYROMIND_EVAL_SUBAGENT_ONLY", "1")
    monkeypatch.setenv("PYROMIND_ITERATION_BASELINE", json.dumps(binding))
    with pytest.raises(PermissionError):
        evaluation.stage_iteration_score(approval_id="stale")
    manifest = source.with_name("run_manifest.json")
    original = {"run_id": "original", "dataset_sha256": "b" * 64}
    manifest.write_text(json.dumps(original))
    with pytest.raises(ValueError, match="generation evidence"):
        evaluation.stage_iteration_score(approval_id="approved")
    generation = dict(
        workers=2,
        max_tokens=300,
        temperature=0.5,
        timeout_seconds=90,
        max_retries=1,
        limit=0,
    )
    manifest.write_text(json.dumps({**original, "generation": generation}))
    receipt = evaluation.stage_iteration_score(approval_id="approved")
    workflow = Path(receipt["workflow_path"])
    assert not workflow.is_absolute() and workflow.is_file()
    assert Path(receipt["replay_declaration_path"]).is_file()
    assert receipt["output_dir"] == "/workspace/" + str(
        (root / workflow.parent).relative_to(tmp_path)
    )
    definition = json.loads(
        (workflow.parent / "evaluation-definition.json").read_bytes()
    )
    assert workflows.matches_iteration_baseline(definition)
    source_bytes = (workflow.parent / "source_manifest.json").read_bytes()
    assert hashlib.sha256(source_bytes).hexdigest() == batch_digest(
        definition["source_manifest"]
    )
    assert definition["source_manifest"]["evaluations"][0]["generation"] == generation
    assert (
        definition["source_manifest"]["datasets"]["validation"] == binding["validation"]
    )
    assert "signed-address" not in str(receipt)
    source.write_text("changed")
    with pytest.raises(ValueError, match="predictions changed"):
        evaluation.stage_iteration_score(approval_id="approved")
    assert len(list(workflow.parent.parent.iterdir())) == 1
    network.assert_not_called()


def test_preparation_training_guides_point_to_available_node_contracts():
    guide = (ROOT / ".agents/skills/training-resource-config/SKILL.md").read_text()
    plan = (ROOT / PLANNING / "plan.md").read_text()
    for text in (guide, plan):
        assert "generate-workflow-dsl/" not in text
    for node in ("ModelTrainSFTNode", "ModelTrainGRPONode"):
        contract = f"knowledge/nodes/{node}/{node}.md"
        assert contract in guide
        assert (ROOT / contract).is_file()
