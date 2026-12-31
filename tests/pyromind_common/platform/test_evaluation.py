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

from pyromind_common.platform import evaluation, evaluation_core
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


def test_detect_dense_vision_model_from_mounted_config_only(tmp_path):
    from pyromind_common.platform.evaluation import _small_dense_vision_model

    root = tmp_path / "workspace"
    base = root / "models" / "arbitrary-alias"
    base.mkdir(parents=True)
    assert not _small_dense_vision_model(base, root)
    sizes = {"hidden_size": 2560, "num_hidden_layers": 36, "num_key_value_heads": 8}
    meta = {"model_type": "qwen3_vl", "text_config": sizes}
    config = base / "config.json"
    config.write_text(json.dumps(meta))
    assert _small_dense_vision_model(base, root)
    for other in (
        {},
        {**meta, "model_type": "qwen3_vl_moe"},
        {**meta, "quantization_config": {"bits": 4}},
        {**meta, "text_config": {**sizes, "hidden_size": 4096}},
        {**meta, "text_config": {**sizes, "num_hidden_layers": True}},
    ):
        config.write_text(json.dumps(other))
        assert not _small_dense_vision_model(base, root)
    outside = tmp_path / "external.json"
    outside.write_text(json.dumps(meta))
    config.unlink()
    config.symlink_to(outside)
    assert not _small_dense_vision_model(base, root)


@pytest.mark.parametrize(
    "generation,gpu,token_count,workers",
    [
        (None, "NVIDIA-H20", 4096, 8),
        (None, "NVIDIA-H20", 4097, 4),
        (None, "NVIDIA-L40S", 4096, 4),
        ({"workers": 2}, "NVIDIA-H20", 4096, 2),
        ({"workers": 4}, "NVIDIA-H20", 4096, 4),
        ({"chat_template_kwargs": {"enable_thinking": True}}, "H20", 4096, 4),
    ],
)
@pytest.mark.parametrize("window", [None, 16384])
def test_initial_request_workers_frozen_before_replay(
    tmp_path, monkeypatch, generation, gpu, token_count, workers, window
):
    (tmp_path / ".agents").symlink_to(Path(__file__).resolve().parents[3] / ".agents")
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "public_data" / "validation.jsonl"
    source.parent.mkdir()
    source.write_text('{"id": "one", "q": "Find defects", "imgs": ["a"]}\n')

    def mounted(cls, path):
        return cls(Path(path), f"/workspace/{Path(path).relative_to(tmp_path)}")

    def measure(**kwargs):
        assert kwargs["capacity"] == window
        batch = kwargs.get("init_batch")
        if batch is not None:
            assert generation is None and gpu == "NVIDIA-H20"
            for _ in range(128):
                batch.observe(
                    [{"role": "user", "content": "Find defects"}], [(640, 640)]
                )
            batch.max_tokens = token_count
        return token_count - 1024

    monkeypatch.setattr(StagingDirectory, "mounted", classmethod(mounted))
    monkeypatch.setattr(evaluation, "_small_dense_vision_model", lambda path: True)
    monkeypatch.setattr(evaluation_core, "check_token_budget", measure)
    parser_env = (
        {"TEST_REASONING_PARSER": "qwen3"}
        if generation and "chat_template_kwargs" in generation and window
        else None
    )
    run = evaluation.stage_prediction_init(
        source_path="public_data/validation.jsonl",
        mapping={"user_prompt_field": "q", "media_field": "imgs"},
        model_path="/workspace/models/small",
        model_source={"type": "storage"},
        task_prompt="Detect",
        gpu_count=1,
        gpu_product=gpu,
        generation=generation,
        reasoning_parser_env=parser_env,
        **({"max_model_len": window} if window else {}),
    )
    folder = tmp_path / "public_data/init"
    inputs = folder / "inputs" / run["run_id"]
    frozen = folder / "runs" / run["run_id"]
    config = frozen / "evaluation_config.json"
    contents = json.loads(config.read_bytes())
    assert (
        contents["baseline_dataset_sha256"]
        == hashlib.sha256(source.read_bytes()).hexdigest()
    )
    assert contents["generation"]["workers"] == workers
    if generation and "chat_template_kwargs" in generation:
        assert contents["generation"]["chat_template_kwargs"] == {
            "enable_thinking": True
        }
        assert contents["generation"]["require_reasoning"] is True
    else:
        assert "chat_template_kwargs" not in contents["generation"]
        assert "require_reasoning" not in contents["generation"]
    assert json.loads((inputs / config.name).read_bytes()) == contents
    saved = json.loads((frozen / "evaluation-definition.json").read_bytes())
    assert saved["measured_input_tokens"] == token_count - 1024
    assert saved["inference"].get("max_model_len") == window
    assert saved["inference"].get("reasoning_parser_env") == parser_env
    graph = DslConverter().from_python(
        Path(run["workflow_path"]).read_text(), name=run["name"]
    )
    serving = next(
        node["data"]["config"]
        for node in graph["nodes"]
        if node["data"]["nodeType"] == "VLLMInference"
    )
    assert serving.get("environment") == parser_env
    assert saved["evaluation_config"] == contents
    declaration = json.loads(Path(run["replay_declaration_path"]).read_bytes())
    assert declaration["assets"][f"/workspace/{config.relative_to(tmp_path)}"] == (
        hashlib.sha256(config.read_bytes()).hexdigest()
    )


def _fail_init(run, monkeypatch, message):
    worker = runpy.run_path(str(run / "evaluate_inference.py"))
    evaluate = worker["evaluate_inference"]
    definition = json.loads((run / "evaluation-definition.json").read_bytes())
    monkeypatch.setitem(
        evaluate.__globals__,
        "_call_api",
        lambda *args: ({"choices": [{"message": message}]}, 0.01),
    )
    with pytest.raises(worker["NoUsablePredictions"]):
        evaluate(
            endpoint="http://unused",
            model="default",
            model_reference=definition["inference"]["model_path"],
            dataset_path=definition["input_path"],
            run_id=run.name,
            output_dir=str(run),
            dataset_config_json=(run / "dataset_config.json").read_text(),
            evaluation_config_json=(run / "evaluation_config.json").read_text(),
            **definition["evaluation_config"]["generation"],
        )


@pytest.fixture
def failed_init(tmp_path, monkeypatch):
    (tmp_path / ".agents").symlink_to(Path(__file__).resolve().parents[3] / ".agents")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(evaluation, "WORKSPACE_ROOT", "/")
    monkeypatch.setattr(evaluation_core, "check_token_budget", lambda **kwargs: None)

    def mounted(cls, path):
        return cls(Path(path), f"/workspace/{Path(path).relative_to(tmp_path)}")

    monkeypatch.setattr(StagingDirectory, "mounted", classmethod(mounted))
    source = tmp_path / "public_data/validation.jsonl"
    source.parent.mkdir()
    source.write_text('{"id":"a","q":"one"}\n{"id":"b","q":"two"}\n')
    staged = evaluation.stage_prediction_init(
        source_path="public_data/validation.jsonl",
        mapping={"user_prompt_field": "q"},
        model_path="/workspace/models/small",
        model_source={"type": "storage"},
        task_prompt="Detect",
        gpu_count=2,
        gpu_product="H20",
        generation={"chat_template_kwargs": {"enable_thinking": True}, "workers": 2},
        max_model_len=4096,
        report_html='<div data-eval="prediction"></div>',
        report_reference_field="display_only",
    )
    run = tmp_path / "public_data/init/runs" / staged["run_id"]
    _fail_init(run, monkeypatch, {"analysis_text": "private", "output_text": "ok"})
    return run


def test_repair_stages_only_verified_mapping_once(failed_init, monkeypatch):
    run = failed_init
    parser = {"reasoning_field": "analysis_text", "answer_field": "output_text"}
    assert evaluation.inspect_init_response_repair(run_id=run.name) == {
        "run_id": run.name,
        "version": 1,
        "status": "ready",
        "reason": "verified_mapping",
        "verified_samples": 1,
        "response_parser": parser,
    }
    with pytest.raises(ValueError, match="exact verified"):
        evaluation.stage_init_response_repair(
            run_id=run.name, response_parser={"tag": "analysis"}
        )
    args = {"run_id": run.name, "response_parser": parser}
    with monkeypatch.context() as temporary:

        def unavailable(**kwargs):
            raise OSError("unavailable")

        temporary.setattr(evaluation, "stage_prediction_init", unavailable)
        with pytest.raises(OSError, match="unavailable"):
            evaluation.stage_init_response_repair(**args)
    staged = evaluation.stage_init_response_repair(**args)
    new = run.parent / staged["run_id"]
    assert new != run and not (new / "predictions.partial.jsonl").exists()
    expected = json.loads((run / "evaluation-definition.json").read_bytes())
    expected["run_id"] = new.name
    expected["evaluation_config"]["generation"]["response_parser"] = parser
    assert json.loads((new / "evaluation-definition.json").read_bytes()) == expected
    with pytest.raises(ValueError, match=new.name):
        evaluation.stage_init_response_repair(**args)
    _fail_init(new, monkeypatch, {"content": "unrecognized"})
    assert evaluation.inspect_init_response_repair(run_id=new.name)["reason"] == (
        "already_repaired"
    )
    with pytest.raises(ValueError, match="exact verified"):
        evaluation.stage_init_response_repair(run_id=new.name, response_parser=parser)


@pytest.mark.parametrize(
    "change", ["run_id", "link", "digest", "dataset", "manifest", "coverage"]
)
def test_init_repair_rejects_redirected_or_changed_evidence(failed_init, change):
    run = failed_init
    run_id = run.name
    evidence = run / "response_repair.json"
    if change == "run_id":
        run_id = "../runs/" + run.name
    elif change == "link":
        evidence.symlink_to(evidence.rename(run / "other.json"))
    elif change == "digest":
        evidence.write_bytes(evidence.read_bytes() + b" ")
    elif change == "dataset":
        Path("public_data/validation.jsonl").write_text("{}")
    elif change == "coverage":
        report = run / "report.json"
        data = json.loads(report.read_bytes())
        data["metrics"].update(failed_predictions=2, skipped_predictions=0)
        report.write_text(json.dumps(data))
    else:
        path = run / "run_manifest.json"
        manifest = json.loads(path.read_bytes())
        manifest["model_reference"] = "/models/other"
        path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="repair evidence"):
        evaluation.inspect_init_response_repair(run_id=run_id)


def test_prediction_init_resolves_only_conversation_local_public_manifests(tmp_path):
    from pyromind_common.platform.evaluation import _mounted_init_source

    root = tmp_path / "chat"
    folder = root / "public_data" / "init"
    folder.mkdir(parents=True)
    manifest = folder / "validation.jsonl"
    manifest.write_text("{}")
    other = tmp_path / "other.jsonl"
    other.write_text("{}")
    (folder / "escape").symlink_to(other)
    stored = "/workspace/datasets/data.jsonl"
    assert _mounted_init_source(root, stored) == stored
    relative = "public_data/init/validation.jsonl"
    assert _mounted_init_source(root, relative) == str(manifest)
    assert _mounted_init_source(root, "./" + relative) == str(manifest)
    for invalid in (
        "other.jsonl",
        "public_data/../other.jsonl",
        "public_data/init/escape",
        "public_data/init",
        "public_data",
        relative + " ",
    ):
        with pytest.raises(ValueError):
            _mounted_init_source(root, invalid)
    alias = tmp_path / "alias"
    alias.mkdir()
    (alias / "public_data").symlink_to(root / "public_data")
    with pytest.raises(ValueError):
        _mounted_init_source(alias, relative)


def test_prediction_init_stays_in_session_after_cd(tmp_path, monkeypatch):
    session = tmp_path / ".pyromind-agent" / "current"
    session.mkdir(parents=True)
    (session / ".agents").symlink_to(Path(__file__).resolve().parents[3] / ".agents")
    monkeypatch.setattr(evaluation, "WORKSPACE_ROOT", str(tmp_path))
    monkeypatch.setenv("PYROMIND_SESSION_ROOT", str(session))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(evaluation_core, "check_token_budget", lambda **kwargs: None)

    def mounted(cls, path):
        return cls(Path(path), f"/workspace/{Path(path).relative_to(tmp_path)}")

    monkeypatch.setattr(StagingDirectory, "mounted", classmethod(mounted))
    source = tmp_path / "validation.jsonl"
    source.write_text('{"id":"one","q":"Inspect"}\n')
    staged = evaluation.stage_prediction_init(
        source_path=str(source),
        mapping={"user_prompt_field": "q"},
        model_path="/workspace/models/small",
        model_source={"type": "storage"},
        task_prompt="Detect",
        gpu_count=1,
        gpu_product="H20",
    )
    run = session / "public_data/init/runs" / staged["run_id"]
    assert session / staged["workflow_path"] == run / "workflow.py"
    assert (run / "workflow.py").is_file()
    assert (run / "evaluation_report.js").is_file()
    assert Path(staged["replay_declaration_path"]).parent == run
    assert (session / "public_data/init/inputs" / staged["run_id"]).is_dir()
    assert Path.cwd() == tmp_path
    assert not (tmp_path / "public_data").exists()


def test_init_refuses_redirected_session_paths(tmp_path, monkeypatch):
    root = tmp_path / ".pyromind-agent" / "current"
    root.mkdir(parents=True)
    monkeypatch.setattr(evaluation, "WORKSPACE_ROOT", str(tmp_path))
    for invalid in ("relative", str(tmp_path), str(root / "..")):
        monkeypatch.setenv("PYROMIND_SESSION_ROOT", invalid)
        with pytest.raises(ValueError, match="Init session"):
            evaluation._init_workspace()
    (root / "public_data").symlink_to(tmp_path)
    monkeypatch.setenv("PYROMIND_SESSION_ROOT", str(root))
    with pytest.raises(ValueError, match="Init session"):
        evaluation._init_workspace()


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
        report_html='<div data-eval="prediction"></div>',
        report_reference_field="display_only_gt",
    )
    definition = json.loads((local / "evaluation-definition.json").read_bytes())
    assert definition["report_reference_field"] == "display_only_gt"
    assert "display_only_gt" not in staged.workflow_path.read_text()
    assert definition["report_html"] == '<div data-eval="prediction"></div>'
    assert "data-eval" not in staged.dsl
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


@pytest.mark.parametrize("form", ["worker", "mounted", "bundle", "lookup"])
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
        if form in {"worker", "mounted"}
        else {"reward_bundle": bundle, "studio_entry": "/reward-bundle/studio_entry.py"}
        if form == "lookup"
        else bundle
    )
    if form == "mounted":
        reward["directory"] = "/workspace" + reward["directory"]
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


def test_managed_iteration_only_rescores_approved_init(tmp_path, monkeypatch):
    from pyromind_common.platform import workflows

    monkeypatch.setenv("PYROMIND_EVAL_SUBAGENT_ONLY", "1")
    frozen = {"directory": "/frozen/candidate", "manifest_sha256": "a" * 64}
    binding = {
        "out_id": "signed",
        "predictions_path": "/original/predictions.jsonl",
        "predictions_sha256": "1" * 64,
        "frozen_reward": frozen,
    }
    monkeypatch.setenv("PYROMIND_ITERATION_BASELINE", json.dumps(binding))
    source = dict(
        step=0,
        role="baseline",
        path=binding["predictions_path"],
        sha256="1" * 64,
        record_format="inference_prediction",
    )
    directory = tmp_path / "score"
    output = "/workspace/jobs/score"

    def stage(reward, entries):
        (tmp_path / "sources.json").write_text(json.dumps({"evaluations": entries}))
        return stage_evaluation(
            EvaluationOptions(
                operation="score",
                input_path="/workspace/datasets/val.jsonl",
                source_manifest_path="sources.json",
            ),
            files=LocalFiles(tmp_path),
            staging=StagingDirectory(directory, output),
            runtime_dir=Path(__file__).resolve().parents[3]
            / ".agents/skills/inference-evaluation/scripts",
            run_id=uuid4(),
            frozen_reward=reward,
        )

    for change in (
        dict(sha256="2" * 64),
        dict(path="/another/predictions.jsonl"),
        dict(record_format="other"),
    ):
        with pytest.raises(PermissionError, match="Init rescoring"):
            stage(frozen, [{**source, **change}])
    with pytest.raises(PermissionError, match="Init rescoring"):
        stage({**frozen, "manifest_sha256": "b" * 64}, [source])
    with pytest.raises(PermissionError, match="Init rescoring"):
        stage(frozen, [source, {**source, "step": 1}])
    with pytest.raises(ValueError, match="held-out evaluation"):
        stage(frozen, [{**source, "dataset_role": "test"}])
    staged = stage(frozen, [source])
    nodes = DslConverter().from_python(staged.dsl, name=staged.name)["nodes"]
    command = nodes[0]["data"]["config"]["command"]
    monkeypatch.setattr(workflows, "WORKSPACE_ROOT", str(tmp_path))
    nodes[0]["data"]["config"]["command"] = command.replace(output, str(directory))
    assert workflows._iteration_score_submission(nodes, "signed")
    assert not workflows._iteration_score_submission(nodes, "other")
    assert not workflows._iteration_score_submission(nodes * 2, "signed")
    prefix = "{{pyromind.runtime:text:DF_API_KEY}}"
    nodes[0]["data"]["config"]["command"] = (
        prefix + " " + command.replace(output, str(directory))
    )
    assert list(workflows.prediction_scorers(nodes))
    assert not workflows._iteration_score_submission(nodes, "signed")
    path = directory / "evaluation-definition.json"
    document = json.loads(path.read_text())
    path.write_text(json.dumps({**document, "reward_environment": prefix}))
    assert workflows._iteration_score_submission(nodes, "signed")
    binding["predictions_sha256"] = "2" * 64
    monkeypatch.setenv("PYROMIND_ITERATION_BASELINE", json.dumps(binding))
    assert not workflows._iteration_score_submission(nodes, "signed")


def test_fresh_iteration_init_requires_approved_graph_and_claims_run_once(
    tmp_path, monkeypatch
):
    from unittest.mock import Mock

    from requests.adapters import HTTPAdapter

    from pyromind_common.platform import workflows

    run = str(uuid4())
    path = f"/workspace/agent-runs/owner/baseline/{run}"
    local = tmp_path / "agent-runs" / "owner" / "baseline" / run
    local.mkdir(parents=True)
    command = (
        f'python3 {path}/evaluate_inference.py --run-id {run} --endpoint "$param" '
        "--model-reference /model --dataset-path /workspace/val.jsonl "
        f"--dataset-config {path}/dataset_config.json "
        f"--evaluation-config {path}/evaluation_config.json --output-dir {path} "
        f"--frozen-reward {path}/frozen_reward.json"
    )
    graph = dict(
        id="graph",
        name="init",
        nodes=[
            dict(
                id="1",
                data=dict(
                    nodeType="VLLMInference", config=dict(model_path="/workspace/model")
                ),
            ),
            dict(
                id="2",
                data=dict(
                    nodeType="CustomCommandCPUNode", config=dict(command=command)
                ),
            ),
        ],
        edges=[
            dict(source="1", target="2", sourceHandle="endpoint", targetHandle="param")
        ],
    )
    frozen = {"directory": "/reward", "manifest_sha256": "a" * 64}
    config = dict(mode="agent_rubric", generation=dict(limit=0))
    definition = dict(
        run_id=run,
        frozen_reward=frozen,
        input_path="/val.jsonl",
        dataset_config={},
        evaluation_config=config,
        inference=dict(model_path="/model"),
    )
    for filename, body in {
        "evaluation-definition": definition,
        "frozen_reward": frozen,
        "evaluation_config": config,
        "dataset_config": {},
    }.items():
        (local / f"{filename}.json").write_text(json.dumps(body))
    (local / "evaluate_inference.py").touch()
    binding = dict(
        frozen_reward=frozen,
        new_init=dict(
            conversation_id="owner",
            out_id="signed",
            previous_runs=[],
            validated_graphs=[workflows.workflow_sha256(graph)],
        ),
    )
    monkeypatch.setattr(workflows, "WORKSPACE_ROOT", str(tmp_path))
    monkeypatch.setenv("PYROMIND_EVAL_SUBAGENT_ONLY", "1")
    monkeypatch.setenv("PYROMIND_ITERATION_BASELINE", json.dumps(binding))
    submit = Mock(return_value=Mock(task_id=99))
    monkeypatch.setattr(workflows, "create_studio_task", submit)
    client = Mock()
    client.studio.session.get_adapter.return_value = HTTPAdapter(max_retries=0)
    with pytest.raises(PermissionError):
        workflows.submit_workflow(client, graph, out_id="workflow_run")
    with pytest.raises(PermissionError):
        workflows.submit_workflow(client, {**graph, "id": "another"}, out_id="signed")
    (local / "frozen_reward.json").write_text("{}")
    with pytest.raises(ValueError, match="approved Reward"):
        workflows.submit_workflow(client, graph, out_id="signed")
    (local / "frozen_reward.json").write_text(json.dumps(frozen))
    for generation in ({}, {"limit": 128}):
        config["generation"] = generation
        (local / "evaluation-definition.json").write_text(json.dumps(definition))
        (local / "evaluation_config.json").write_text(json.dumps(config))
        with pytest.raises(ValueError, match="complete validation"):
            workflows.submit_workflow(client, graph, out_id="signed")
    submit.assert_not_called()
    config["generation"] = {"limit": 0}
    (local / "evaluation-definition.json").write_text(json.dumps(definition))
    (local / "evaluation_config.json").write_text(json.dumps(config))
    assert workflows.submit_workflow(client, graph, out_id="signed").task_id == 99
    assert json.loads((local / "iteration-init.json").read_text())["task_id"] == "99"
    with pytest.raises(ValueError, match="iteration-init.json"):
        workflows.submit_workflow(client, graph, out_id="signed")
    submit.assert_called_once()


@pytest.mark.parametrize("mode", ["measured", "estimated", "overflow"])
def test_prediction_auto_context_sizes_and_freezes_in_one_pass(
    tmp_path, monkeypatch, mode
):
    from PIL import Image

    from pyromind_common.platform import evaluation, token_budget

    (tmp_path / ".agents").symlink_to(Path(__file__).resolve().parents[3] / ".agents")
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "public_data" / "validation.jsonl"
    source.parent.mkdir()
    Image.new("RGB", (40, 40)).save(source.parent / "a.png")
    source.write_text(
        "".join(
            json.dumps({"id": str(i), "q": "Inspect", "imgs": ["a.png"]}) + "\n"
            for i in range(128)
        )
    )

    def mounted(cls, path):
        return cls(Path(path), f"/workspace/{Path(path).relative_to(tmp_path)}")

    calls = []

    def measure(request):
        calls.append(request)
        [(name, line, _, vision)] = request["samples"]
        assert vision and request["instruction"] == "Detect"
        if mode == "estimated":
            return "processor unavailable"
        return [[name, line, 1000, 1500 if mode == "overflow" else 4096]], "python"

    original = token_budget._input_request

    def local_request(stage, model, datasets, fields, instruction, mount):
        assert str(next(iter(datasets))).endswith("public_data/validation.jsonl")
        return original(
            stage, str(tmp_path), {source: 0}, fields, instruction, str(tmp_path)
        )

    monkeypatch.setattr(StagingDirectory, "mounted", classmethod(mounted))
    monkeypatch.setattr(evaluation, "_small_dense_vision_model", lambda path: True)
    monkeypatch.setattr(token_budget, "_input_request", local_request)
    monkeypatch.setattr(token_budget, "_measure_inputs", measure)

    def stage(expected=None):
        return evaluation.stage_prediction_init(
            source_path="public_data/validation.jsonl",
            expected_dataset_sha256=expected,
            mapping={"user_prompt_field": "q", "media_field": "imgs"},
            model_path="/workspace/models/small",
            model_source={"type": "storage"},
            task_prompt="Detect",
            gpu_count=1,
            gpu_product="H20",
            max_model_len="auto",
        )

    with pytest.raises(ValueError, match="changed after split audit"):
        stage("0" * 64)
    assert not calls
    if mode == "overflow":
        with pytest.raises(ValueError, match="Init requires 2024 tokens"):
            stage()
        assert len(calls) == 1
        assert not list(tmp_path.rglob("workflow.py"))
        return
    result = stage(hashlib.sha256(source.read_bytes()).hexdigest())
    assert len(calls) == 1 and result["context_source"] == mode
    path = Path(result["workflow_path"])
    frozen = json.loads((path.parent / "evaluation-definition.json").read_bytes())
    capacity = int(result["max_model_len"])
    assert frozen["inference"]["max_model_len"] == capacity
    assert f"max_model_len={capacity}" in path.read_text()
    assert frozen["evaluation_config"]["generation"]["workers"] == (
        8 if mode == "measured" else 4
    )
    if mode == "measured":
        assert frozen["measured_input_tokens"] == 1000 and capacity == 2304
    else:
        assert "measured_input_tokens" not in frozen and capacity > 1024


@pytest.mark.parametrize("prompt", ["", "  \n", None])
def test_prediction_init_rejects_blank_instruction_before_manifest_read(
    tmp_path, monkeypatch, prompt
):
    from pyromind_common.platform import evaluation

    monkeypatch.chdir(tmp_path)
    source = tmp_path / "public_data" / "validation.jsonl"
    source.parent.mkdir()
    source.write_text('{"prompt":"Find", "system_prompt":"Detect"}\n')

    def unexpected(*args, **kwargs):
        pytest.fail("a rejected task_prompt should not read the dataset")

    monkeypatch.setattr(StagingDirectory, "mounted", unexpected)
    monkeypatch.setattr(evaluation.hashlib, "file_digest", unexpected)
    with pytest.raises(ValueError, match="task_prompt.*system_prompt_field"):
        evaluation.stage_prediction_init(
            source_path="public_data/validation.jsonl",
            mapping={
                "user_prompt_field": "prompt",
                "system_prompt_field": "system_prompt",
            },
            model_path="/workspace/models/small",
            model_source={"type": "storage"},
            task_prompt=prompt,
            gpu_count=1,
            gpu_product="H20",
        )
    assert not (tmp_path / "public_data/init").exists()
