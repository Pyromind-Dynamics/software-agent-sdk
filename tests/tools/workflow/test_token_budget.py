import json
import subprocess
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from PIL import Image

from pyromind_common.platform import evaluation_core, token_budget, workflows


@pytest.mark.parametrize("baseline", [True, False])
def test_inference_checks_length_before_dsl(baseline, monkeypatch):
    config = (
        {"mode": "baseline_predictions", "task_prompt": "Classify"}
        if baseline
        else {
            "mode": "agent_rubric",
            "model_source": {
                "type": "checkpoint",
                "kind": "lora",
                "base_model": "/models/base",
            },
            "rubrics": [
                {
                    "name": "a",
                    "criterion": "ok",
                    "weight": 1,
                    "evaluator": {"type": "exact_match"},
                }
            ],
        }
    )
    check = Mock(side_effect=ValueError("overflow"))
    monkeypatch.setattr(evaluation_core, "check_token_budget", check)
    fields = {"user_prompt_field": "q", "media_field": "images"}
    definition = {
        "inference": {
            "model_path": "/models/base" if baseline else "/models/adapter",
            "max_model_len": 16384,
        },
        "input_path": "/datasets/cases.jsonl",
        "dataset_config": fields,
        "evaluation_config": {**config, "generation": {"max_tokens": 8192, "limit": 5}},
    }
    with pytest.raises(ValueError, match="overflow"):
        evaluation_core.build_inference_dsl(definition, "/out", "run", Mock())
    check.assert_called_once_with(
        stage="Init" if baseline else "Eval",
        model="/workspace/models/base",
        datasets={Path("/workspace/datasets/cases.jsonl"): 5},
        fields=fields,
        capacity=16384,
        reserve=8192,
        instruction="Classify" if baseline else "",
        init_batch=None,
    )


@pytest.mark.parametrize("grpo", [False, True])
def test_training_uses_connected_model_limits_and_fields(tmp_path, monkeypatch, grpo):
    monkeypatch.setattr(workflows, "WORKSPACE_ROOT", str(tmp_path))
    path = tmp_path / "data.jsonl"
    path.write_text('{"q":"What?","gt":"A"}\n')
    fields = {"user_prompt_field": "q", "assistant_response_field": "gt"}
    method = "GRPO" if grpo else "SFT"
    configs = {
        "data": (
            "DatasetConfigBuilderNode",
            {"train_data_path": "/workspace/data.jsonl"},
        ),
        "kind": ("DatasetConfigBuilderTextNode", fields),
        "extra": ("DatasetExtraConfigBuilderNode", {"max_seq_length": 4096}),
        "model": ("ModelConfigBuilderNode", {"model_path": "/workspace/models/base"}),
        "rollout": (
            "GRPOTrainingExtraConfigBuilderNode",
            {"max_prompt_length": 3000, "max_completion_length": 600},
        ),
        "train": (f"ModelTrain{method}Node", {}),
    }
    graph = {
        "nodes": [
            {"id": k, "data": {"nodeType": kind, "config": v}}
            for k, (kind, v) in configs.items()
        ],
        "edges": [
            {"source": s, "target": t, "targetHandle": port}
            for s, t, port in [
                ("kind", "data", "dataset_kind_config"),
                ("extra", "data", "dataset_extra_config"),
                ("data", "train", "dataset_config"),
                ("model", "train", "model_config"),
                ("rollout", "train", "grpo_extra_config"),
            ]
        ],
    }
    check = Mock(side_effect=ValueError("overflow"))
    monkeypatch.setattr(workflows, "check_token_budget", check)
    with pytest.raises(ValueError, match="overflow"):
        workflows._check_training_data(graph, None, grpo=grpo, digests={})
    check.assert_called_once_with(
        stage=method,
        model="/workspace/models/base",
        datasets={path: 0},
        fields=fields,
        capacity=4096,
        reserve=600 if grpo else 0,
        prompt_limit=3000 if grpo else None,
        mount=str(tmp_path),
    )


@pytest.mark.parametrize("stage", ["Init", "Eval"])
@pytest.mark.parametrize(
    ("bad", "reason"),
    [
        ({"source_url": "other", "boxes": []}, "image path"),
        ({"type": "audio", "path": "img"}, "expected an image"),
        ({"url": "absent.jpg"}, "absent.jpg"),
        ({"path": "invalid.jpg"}, "invalid.jpg"),
        ({"url": "https://example.org/img"}, "Storage"),
        ("../outside.png", "mounted image"),
    ],
)
def test_bad_media_rejected_without_processor(
    tmp_path, monkeypatch, stage, bad, reason
):
    root = tmp_path / "mounted"
    root.mkdir()
    Image.new("RGB", (2, 3)).save(root / "img", format="PNG")
    (root / "invalid.jpg").write_bytes(b"broken")
    (tmp_path / "outside.png").write_bytes((root / "img").read_bytes())
    data = root / "cases.jsonl"
    data.write_text(
        "\n".join(
            json.dumps({"q": "inspect", "files": [item]})
            for item in ({"type": "image", "url": "img", "boxes": []}, bad)
        )
    )
    run = Mock(side_effect=AssertionError("must check images before processor"))
    monkeypatch.setattr(token_budget.subprocess, "run", run)
    options: dict[str, Any] = dict(
        stage=stage,
        model="",
        mount=str(root),
        capacity=None,
        fields={"media_field": "files", "user_prompt_field": "q"},
    )
    token_budget.check_token_budget(**options, datasets={data: 1})
    with pytest.raises(ValueError, match=rf"{stage} .*cases.jsonl line 2: .*{reason}"):
        token_budget.check_token_budget(**options, datasets={data: 0})
    run.assert_not_called()


@pytest.mark.parametrize("stage", ["Init", "Eval", "SFT", "GRPO"])
def test_image_inputs_allow_missing_processor(tmp_path, monkeypatch, caplog, stage):
    Image.new("RGB", (4, 3)).save(tmp_path / "sample.png")
    path = tmp_path / "samples.jsonl"
    path.write_text(json.dumps({"q": "Inspect", "gt": "OK", "photos": ["sample.png"]}))
    monkeypatch.setattr(token_budget, "_processor_pythons", lambda: ())
    fields = {
        "user_prompt_field": "q",
        "assistant_response_field": "gt",
        "media_field" if stage in {"Init", "Eval"} else "image_field": "photos",
    }
    token_budget.check_token_budget(
        stage=stage,
        mount=str(tmp_path),
        model=str(tmp_path),
        fields=fields,
        datasets={path: 0},
        capacity=8192,
    )
    assert f"{stage} token length unmeasured: no Python" in caplog.text


@pytest.mark.parametrize(
    ("result", "reason"),
    [
        (SimpleNamespace(returncode=1, stderr="RuntimeError: failed"), "RuntimeError"),
        (
            token_budget.subprocess.TimeoutExpired(
                "python", 90, stderr=b"[processor step] import torch\n"
            ),
            "timed out during import torch",
        ),
        (
            SimpleNamespace(returncode=1, stderr="ModuleNotFoundError: missing torch"),
            "ModuleNotFoundError: missing torch",
        ),
        (SimpleNamespace(returncode=0, stdout="[]"), "no measurements"),
        (SimpleNamespace(returncode=0, stdout=""), "invalid output"),
        (
            SimpleNamespace(returncode=0, stdout='[["p", 1, null, 4096]]'),
            "expected token count rows",
        ),
    ],
)
def test_unavailable_measurement_does_not_raise_init_concurrency(
    tmp_path, monkeypatch, caplog, result, reason
):
    Image.new("RGB", (4, 3)).save(tmp_path / "sample.png")
    path = tmp_path / "samples.jsonl"
    path.write_text('{"q":"Inspect","photos":["sample.png"]}\n' * 128)
    monkeypatch.setattr(token_budget, "_processor_pythons", lambda: ["processor"])
    monkeypatch.setattr(token_budget.subprocess, "run", Mock(side_effect=[result]))
    batch = token_budget.InitImageBatch()
    token_budget.check_token_budget(
        stage="Init",
        mount=str(tmp_path),
        model=str(tmp_path),
        fields={"media_field": "photos", "user_prompt_field": "q"},
        datasets={path: 0},
        capacity=8192,
        init_batch=batch,
    )
    assert "Init token length unmeasured" in caplog.text
    assert reason in caplog.text
    assert batch.rows == 128 and batch.max_tokens is None
    assert not batch.fits_eight_requests


@pytest.mark.parametrize(
    ("failure", "step"),
    [
        ("load", "AutoProcessor.from_pretrained"),
        ("encode", "apply_chat_template"),
    ],
)
def test_processor_warning_has_step_and_redacted_cause(
    tmp_path, monkeypatch, caplog, capsys, failure, step
):
    hf = Mock()
    load = hf.AutoProcessor.from_pretrained
    operation = load if failure == "load" else load.return_value.apply_chat_template
    operation.side_effect = RuntimeError(
        "operator torchvision::nms does not exist api_key=private-key "
        "https://user:pass@host/model?sig=private-url env-value Bearer private-token "
        "data:image/png;base64,private-image"
    )
    monkeypatch.setenv("HF_TOKEN", "env-value")
    monkeypatch.setattr(token_budget, "import_module", lambda _: hf)
    spec = {"model": str(tmp_path), "stage": "Eval", "samples": [("data", 7, [], True)]}
    with pytest.raises(RuntimeError) as error:
        token_budget._measure(spec)
    stderr = capsys.readouterr().err + f"RuntimeError: {error.value}"
    monkeypatch.setattr(token_budget, "_processor_pythons", lambda: ["processor"])
    monkeypatch.setattr(
        token_budget.subprocess,
        "run",
        Mock(return_value=SimpleNamespace(returncode=1, stderr=stderr)),
    )
    token_budget.check_token_budget(
        stage="Eval",
        mount=str(tmp_path),
        model=str(tmp_path),
        fields={},
        datasets={},
        capacity=8192,
    )
    assert "Eval token length unmeasured" in caplog.text
    assert step in caplog.text and "line 7" in caplog.text
    assert "RuntimeError: operator torchvision::nms does not exist" in caplog.text
    assert "[redacted]" in caplog.text
    for secret in (
        "private-key",
        "user:pass",
        "private-url",
        "env-value",
        "private-token",
        "private-image",
    ):
        assert secret not in caplog.text


def test_preflight_sends_only_ordered_inputs_to_processor(tmp_path, monkeypatch):
    folder = tmp_path / "assets"
    folder.mkdir()
    for name in ("a", "b"):
        Image.new("RGB", (4, 3)).save(folder / name, format="JPEG")
    data = tmp_path / "data.jsonl"
    data.write_text(
        json.dumps(
            {
                "q": "inspect",
                "answer": "secret",
                "photos": ["a", {"type": "image", "path": "b", "boxes": ["secret"]}],
            }
        )
    )
    run = Mock(
        return_value=SimpleNamespace(
            returncode=0, stdout=json.dumps([[str(data), 1, 128, 4096]])
        )
    )
    monkeypatch.setattr(token_budget.subprocess, "run", run)
    monkeypatch.setattr(token_budget, "_processor_pythons", lambda: ["processor"])
    token_budget.check_token_budget(
        stage="Init",
        mount=str(tmp_path),
        model=str(tmp_path),
        capacity=None,
        fields={
            "media_field": "photos",
            "media_base_dir": "assets",
            "user_prompt_field": "q",
            "image_order": ["b", "a"],
        },
        datasets={data: 0},
    )
    request = json.loads(run.call_args.kwargs["input"])
    assert "secret" not in str(request)
    assert request["samples"][0][2][0]["content"] == [
        {"type": "image", "image": str(folder / "b")},
        {"type": "image", "image": str(folder / "a")},
        {"type": "text", "text": "inspect"},
    ]


@pytest.mark.parametrize(
    "change,tokens,count,eligible",
    [
        ("none", 3072, 128, True),
        ("none", 3073, 128, False),
        ("none", 3072, 127, False),
        ("prompt", 3000, 128, False),
        ("shape", 3000, 128, False),
    ],
)
def test_init_batch_uses_measured_uniform_images_only(
    tmp_path, monkeypatch, change, tokens, count, eligible
):
    for name, size in [("original", (4, 3)), ("rotated", (3, 4))]:
        Image.new("RGB", size).save(tmp_path / name, format="JPEG")
    data = tmp_path / "data.jsonl"
    rows = [{"q": "A", "images": ["original"]} for _ in range(count)]
    if change == "prompt":
        rows[-1]["q"] = "B"
    if change == "shape":
        rows[-1]["images"] = ["rotated"]
    data.write_text("".join(json.dumps(row) + "\n" for row in rows))
    run = Mock(
        return_value=SimpleNamespace(
            returncode=0, stdout=json.dumps([[str(data), 1, tokens, 8192]])
        )
    )
    monkeypatch.setattr(token_budget.subprocess, "run", run)
    monkeypatch.setattr(token_budget, "_processor_pythons", lambda: ["processor"])
    batch = token_budget.InitImageBatch()
    token_budget.check_token_budget(
        stage="Init",
        mount=str(tmp_path),
        model=str(tmp_path),
        capacity=None,
        reserve=1024,
        fields={"media_field": "images", "user_prompt_field": "q"},
        datasets={data: 0},
        init_batch=batch,
    )
    assert run.call_count == 1
    assert batch.rows == count
    assert batch.max_tokens == tokens + 1024
    assert batch.fits_eight_requests is eligible
    request = json.loads(run.call_args.kwargs["input"])
    assert len(request["samples"]) == 1
    assert "init_batch" not in request


def test_offline_processor_checks_real_mapping_and_largest_image(tmp_path, monkeypatch):
    data = tmp_path / "v.jsonl"
    rows = []
    for size in [4, 12, 24]:
        Image.new("RGB", (size, size)).save(tmp_path / f"{size}.png")
        rows.append(json.dumps({"q": "say", "gt": "secret", "imgs": [f"{size}.png"]}))
    data.write_text("\n".join(rows))
    processor = Mock()
    processor.tokenizer.model_max_length = 8192
    processor.apply_chat_template.return_value = {
        "input_ids": SimpleNamespace(shape=(1, 16477))
    }
    hf = Mock()
    hf.AutoProcessor.from_pretrained.return_value = processor
    monkeypatch.setattr(token_budget, "import_module", lambda _: hf)
    fields = {
        "user_prompt_field": "q",
        "media_field": "imgs",
        "assistant_response_field": "gt",
    }
    spec = {
        "model": str(tmp_path),
        "mount": str(tmp_path),
        "datasets": {str(data): 2},
        "fields": fields,
        "stage": "Init",
        "instruction": "task",
    }
    measured = token_budget._measure(spec)
    assert any(item[1:3] == (2, 16477) for item in measured)
    for call in processor.apply_chat_template.call_args_list:
        assert (
            call.kwargs["truncation"] is False and call.kwargs["add_generation_prompt"]
        )
        assert "secret" not in str(call.args)
        assert call.args[0][0] == {"role": "system", "content": "task"}
        assert "24.png" not in str(call.args)
    spec.update(stage="SFT", instruction="")
    assert token_budget._messages(json.loads(rows[0]), spec)[-1] == {
        "role": "assistant",
        "content": "secret",
    }


def test_default_python_after_missing_processor(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("PYROMIND_TRAIN_PROCESSOR_PYTHON", "/opt/custom/bin/python")
    monkeypatch.setattr(Path, "is_file", lambda _: False)
    monkeypatch.setattr(token_budget, "find_spec", lambda _: None)
    monkeypatch.setattr(token_budget.shutil, "which", lambda _: "/usr/bin/python3")
    run = Mock(
        side_effect=[
            SimpleNamespace(returncode=1, stderr="ModuleNotFoundError: missing torch"),
            SimpleNamespace(returncode=0, stdout='[["data",2,3100,8192]]'),
        ]
    )
    monkeypatch.setattr(token_budget.subprocess, "run", run)
    with caplog.at_level("INFO"), pytest.raises(ValueError, match="input_tokens=3100"):
        token_budget.check_token_budget(
            stage="GRPO",
            model=str(tmp_path),
            mount=str(tmp_path),
            fields={},
            datasets={},
            capacity=4096,
            reserve=1024,
        )
    assert [call.args[0][:2] for call in run.call_args_list] == [
        ["/opt/custom/bin/python", "-I"],
        ["/usr/bin/python3", "-I"],
    ]
    assert "python=/usr/bin/python3" in caplog.text


def test_processor_tries_usable_environment_but_never_retries_overflow(
    tmp_path, monkeypatch
):
    candidates = ["missing", "slow", "broken", "working", "unused"]
    monkeypatch.setattr(token_budget, "_processor_pythons", lambda: candidates)
    run = Mock(
        side_effect=[
            FileNotFoundError(),
            subprocess.TimeoutExpired("slow", 90),
            SimpleNamespace(returncode=1, stderr="RuntimeError: missing operator"),
            SimpleNamespace(returncode=0, stdout='[["data",1,4097,8192]]'),
        ]
    )
    monkeypatch.setattr(token_budget.subprocess, "run", run)
    with pytest.raises(ValueError, match="input_tokens=4097"):
        token_budget.check_token_budget(
            stage="GRPO",
            model=str(tmp_path),
            mount=str(tmp_path),
            fields={},
            datasets={},
            capacity=4096,
        )
    assert [call.args[0][0] for call in run.call_args_list] == candidates[:-1]


def test_failed_processors_return_safe_actionable_diagnostics(
    tmp_path, monkeypatch, caplog
):
    Image.new("RGB", (4, 3)).save(tmp_path / "img.png")
    data = tmp_path / "val.jsonl"
    data.write_text(json.dumps({"q": "private prompt", "photos": ["img.png"]}))
    monkeypatch.setattr(token_budget, "_processor_pythons", lambda: ("a", "b"))
    monkeypatch.setattr(
        token_budget.subprocess,
        "run",
        Mock(
            side_effect=[
                SimpleNamespace(
                    returncode=1,
                    stderr=(
                        "private traceback\nRuntimeError: load AutoProcessor "
                        "val.jsonl:1 operator not found Authorization: Bearer PRIVATE"
                    ),
                ),
                SimpleNamespace(returncode=1, stderr="ModuleNotFoundError: no torch"),
            ]
        ),
    )
    peak = token_budget.check_token_budget(
        stage="Init",
        model=str(tmp_path),
        mount=str(tmp_path),
        fields={"media_field": "photos", "user_prompt_field": "q"},
        datasets={data: 0},
        capacity=8192,
    )
    assert peak is None
    message = caplog.text
    assert "Init token length unmeasured" in message
    assert (
        "a: RuntimeError: load AutoProcessor val.jsonl:1 operator not found" in message
    )
    assert "b: ModuleNotFoundError: no torch" in message
    assert "private" not in message.lower()


def test_template_error_identifies_sample_without_echoing_values(monkeypatch):
    hf = Mock()
    processor = hf.AutoProcessor.from_pretrained.return_value
    processor.apply_chat_template.side_effect = ValueError("private prompt")
    monkeypatch.setattr(token_budget, "import_module", lambda _: hf)
    request = {
        "model": "/model",
        "stage": "Eval",
        "samples": [
            ["/data/val.jsonl", 37, [], True],
        ],
    }
    monkeypatch.setattr(token_budget.sys, "stdin", StringIO(json.dumps(request)))
    with pytest.raises(SystemExit) as failure:
        token_budget._main()
    assert str(failure.value).strip() == "ValueError: apply_chat_template val.jsonl:37"


def test_estimate_preserves_nested_failures_and_shares_deadline(
    tmp_path, monkeypatch, caplog
):
    data = tmp_path / "questions.jsonl"
    data.write_text('{"question":"hello"}\n')
    (tmp_path / "config.json").write_text("{")
    error = ImportError("Cannot import processor")
    error.__cause__ = RuntimeError("vision operator missing api_key=private-key")
    responses = [
        SimpleNamespace(
            returncode=1,
            stderr="[processor step] AutoProcessor.from_pretrained (line 1)\n"
            + token_budget._processor_error(error),
        ),
        SimpleNamespace(
            returncode=1,
            stderr="[processor step] import torch\nModuleNotFoundError: missing torch",
        ),
    ]
    monkeypatch.setattr(token_budget, "_processor_pythons", lambda: ("first", "second"))
    monkeypatch.setattr(token_budget, "monotonic", Mock(side_effect=[0, 1, 4]))
    run = Mock(side_effect=responses)
    monkeypatch.setattr(token_budget.subprocess, "run", run)
    result = token_budget.plan_token_budget(
        stage="Eval",
        model=str(tmp_path),
        datasets={data: 0},
        fields={"user_prompt_field": "question"},
        reserve=32,
        mount=str(tmp_path),
        processor_timeout=5,
    )
    assert [call.kwargs["timeout"] for call in run.call_args_list] == [4, 1]
    assert result["source"] == "estimated" and result["suggested"]["max_model_len"]
    assert "config.json: JSONDecodeError" in caplog.text
    for message in (result["warning"], caplog.text):
        assert "AutoProcessor.from_pretrained (line 1)" in message
        assert "RuntimeError: vision operator missing" in message
        assert "import torch: ModuleNotFoundError: missing torch" in message
        assert "private-key" not in message


def test_cold_processor_timeout_preserves_the_stage_and_stops(tmp_path, monkeypatch):
    monkeypatch.setattr(token_budget, "_processor_pythons", lambda: ["one", "two"])
    slow = token_budget.subprocess.TimeoutExpired(
        "one", 10, stderr=b"[processor step] AutoProcessor.from_pretrained (line 1)\n"
    )
    run = Mock(side_effect=slow)
    monkeypatch.setattr(token_budget, "monotonic", Mock(side_effect=[0, 1, 11]))
    monkeypatch.setattr(token_budget.subprocess, "run", run)
    reason = token_budget._measure_inputs(
        {
            "model": str(tmp_path),
            "mount": str(tmp_path),
            "stage": "Init",
            "processor_timeout": 10,
        }
    )
    assert "timed out during AutoProcessor.from_pretrained" in reason
    assert "interpreter selection" not in reason
    run.assert_called_once()


def test_missing_model_before_processor_check(tmp_path, monkeypatch, caplog):
    run = Mock()
    monkeypatch.setattr(token_budget.subprocess, "run", run)
    token_budget.check_token_budget(
        stage="Eval",
        model=str(tmp_path / "missing"),
        mount=str(tmp_path),
        fields={},
        datasets={},
        capacity=4096,
    )
    run.assert_not_called()
    assert "model directory unavailable" in caplog.text


def test_length_boundaries_and_missing_processor(tmp_path, monkeypatch, caplog):
    options: dict[str, Any] = dict(
        stage="Init", model=str(tmp_path), mount=str(tmp_path), fields={}, datasets={}
    )
    monkeypatch.delenv("PYROMIND_TRAIN_PROCESSOR_PYTHON", raising=False)
    monkeypatch.setattr(token_budget, "find_spec", lambda _: None)
    monkeypatch.setattr(token_budget.shutil, "which", lambda _: None)
    monkeypatch.setattr(Path, "is_file", lambda _: False)
    token_budget.check_token_budget(**options, capacity=16384, reserve=8192)
    assert "no Python with usable processor dependencies" in caplog.text
    with pytest.raises(ValueError, match="leaves no input"):
        token_budget.check_token_budget(**options, capacity=1024, reserve=1024)
    monkeypatch.setenv("PYROMIND_TRAIN_PROCESSOR_PYTHON", "python")
    monkeypatch.setattr(
        token_budget.subprocess,
        "run",
        Mock(
            return_value=SimpleNamespace(
                returncode=0, stdout='[["data",2,16477,32768]]'
            )
        ),
    )
    with pytest.raises(ValueError, match="line 2.*input_tokens=16477"):
        token_budget.check_token_budget(**options, capacity=16384, reserve=8192)
    with pytest.raises(ValueError, match="reserved_output_tokens=8192"):
        token_budget.check_token_budget(**options, capacity=24668, reserve=8192)
    token_budget.check_token_budget(**options, capacity=24669, reserve=8192)
    with pytest.raises(ValueError, match="prompt_limit=2048"):
        token_budget.check_token_budget(
            **options, capacity=32768, reserve=4096, prompt_limit=2048
        )


@pytest.mark.parametrize("bad", [False, True])
def test_media_rank_overlaps_reads_preserving_order_and_limit(
    tmp_path, monkeypatch, bad
):
    from threading import Event

    fields = {"media_field": "images", "user_prompt_field": "q"}
    data = tmp_path / "images.jsonl"
    data.write_text(
        "\n".join(
            [
                json.dumps({"q": "first", "a": "y"}),
                "",
                json.dumps({"q": "second", "a": "y"}),
                json.dumps({"q": "third", "a": "y"}),
                "not selected",
            ]
        )
    )
    spec = {
        "mount": str(tmp_path),
        "stage": "SFT",
        "fields": {**fields, "assistant_response_field": "a"},
        "instruction": "",
        "datasets": {str(data): 3},
    }
    later = Event()

    def prepare(messages, path, spec, shapes=None):
        label = messages[0]["content"][0]["text"]
        if label == "first":
            return 1, 1, 1
        if label == "second":
            assert later.wait(3)
        else:
            later.set()
        if bad:
            raise ValueError(label)
        return 10, 1, 1

    monkeypatch.setattr(token_budget, "_prepare", prepare)
    if bad:
        with pytest.raises(ValueError, match="line 3: second"):
            list(token_budget._samples(spec))
    else:
        selected = list(token_budget._samples(spec))
        assert [row[1] for row in selected] == [3, 1]
    assert later.is_set()


@pytest.mark.parametrize("stage", ["Init", "Eval", "SFT", "GRPO"])
def test_plan_before_configuration_uses_real_inputs_and_preserves_output(
    stage, tmp_path, monkeypatch
):
    data = tmp_path / "cases.jsonl"
    Image.new("RGB", (200, 160)).save(tmp_path / "a.png")
    data.write_text('{"q":"say","gt":"private answer","imgs":["a.png"]}\n')
    inference = stage in {"Init", "Eval"}
    reserve = 0 if stage == "SFT" else 2048
    fields = {
        "user_prompt_field": "q",
        "assistant_response_field": "gt",
        "media_field" if inference else "image_field": "imgs",
    }

    def run(*args, **kwargs):
        spec = json.loads(kwargs["input"])
        [(name, line, messages, vision)] = spec["samples"]
        assert vision and name == str(data)
        assert messages[0]["content"] == "instruction"
        assert ("private answer" in str(messages)) == (stage == "SFT")
        return SimpleNamespace(
            returncode=0, stdout=json.dumps([[name, line, 12000, 32768]])
        )

    monkeypatch.setattr(token_budget, "_processor_pythons", lambda: ["python"])
    monkeypatch.setattr(token_budget.subprocess, "run", run)
    kwargs: dict[str, Any] = dict(
        stage=stage,
        model=str(tmp_path),
        datasets={data: 0},
        fields=fields,
        reserve=reserve,
        instruction="instruction",
        mount=str(tmp_path),
    )
    budget = token_budget.plan_token_budget(**kwargs)
    lower = {**kwargs, "stage": stage.lower()}
    assert token_budget.plan_token_budget(**lower) == budget
    requirement = "reserve=0" if stage == "SFT" else "reserve > 0"
    with pytest.raises(
        ValueError, match=f"Reserve output tokens: {stage} requires {requirement}"
    ):
        token_budget.plan_token_budget(**{**lower, "reserve": 1 if not reserve else 0})
    with pytest.raises(ValueError, match="Expected Init"):
        token_budget.plan_token_budget(**{**kwargs, "stage": "unknown"})
    assert budget["source"] == "measured" and budget["input_tokens"] == 12000
    assert budget["margin_tokens"] >= 1800 and not budget["exceeds_model_limit"]
    limits = budget["suggested"]
    capacity = limits["max_model_len" if inference else "max_seq_length"]
    assert capacity >= 13800 + reserve
    if stage == "GRPO":
        assert limits["max_prompt_length"] + limits["max_completion_length"] == capacity
        assert limits["max_completion_length"] == reserve
    token_budget.check_token_budget(
        **kwargs, capacity=capacity, prompt_limit=limits.get("max_prompt_length")
    )
    with pytest.raises(ValueError, match="input_tokens=12000"):
        token_budget.check_token_budget(**kwargs, capacity=8192)


def test_plan_estimates_with_missing_dependencies_and_model_hints(
    tmp_path, monkeypatch, caplog
):
    data = tmp_path / "cases.jsonl"
    Image.new("RGB", (320, 320)).save(tmp_path / "a.png")
    data.write_text(
        '{"q":"short","imgs":["a.png"]}\n{"q":"long","imgs":["a.png","a.png"]}\n'
    )
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "vision_config": {"patch_size": 16, "spatial_merge_size": 2},
                "text_config": {"max_position_embeddings": 4096},
            }
        )
    )
    monkeypatch.setattr(token_budget, "_processor_pythons", lambda: ["python"])
    monkeypatch.setattr(
        token_budget.subprocess,
        "run",
        Mock(
            return_value=SimpleNamespace(
                returncode=1, stderr="ModuleNotFoundError: No module named 'torch'"
            )
        ),
    )

    def estimate(n):
        return token_budget.plan_token_budget(
            stage="Init",
            model=str(tmp_path),
            datasets={str(data): n},
            fields={"user_prompt_field": "q", "media_field": "imgs"},
            reserve=256,
            mount=str(tmp_path),
        )

    single, both = estimate(1), estimate(0)
    assert single["source"] == "estimated" and "torch" in caplog.text
    assert both["scanned_rows"] == 2 and both["sample_count"] == 0
    assert both["input_tokens"] == 4 + 32 + 2 * 100
    assert both["model_limit"] == 4096
    assert both["suggested"]["max_model_len"] > single["suggested"]["max_model_len"]
    (tmp_path / "config.json").write_text('{"max_position_embeddings":512}')
    capped = estimate(0)
    assert capped["exceeds_model_limit"] and capped["suggested"] == {
        "max_model_len": 512
    }
    (tmp_path / "a.png").unlink()
    with pytest.raises(ValueError, match="Image file not found"):
        estimate(0)


@pytest.mark.parametrize("peak, expected", [(3500, 4096), (3900, None)])
def test_plan_respects_finite_model_limit_without_cutting_answers(
    tmp_path, monkeypatch, peak, expected
):
    data = tmp_path / "text.jsonl"
    data.write_text('{"q":"question"}\n')
    (tmp_path / "config.json").write_text('{"max_position_embeddings":4096}')
    monkeypatch.setattr(
        token_budget,
        "_measure_inputs",
        lambda _: ([(str(data), 1, peak, 10**30)], "python"),
    )
    value = token_budget.plan_token_budget(
        stage="Eval",
        model=str(tmp_path),
        datasets={data: 0},
        fields={"user_prompt_field": "q"},
        reserve=512,
        mount=str(tmp_path),
    )
    assert value["suggested"].get("max_model_len") == expected
    assert value["reserved_output_tokens"] == 512
    assert value["exceeds_model_limit"] == (expected is None)


def test_media_rank_refills_before_a_slow_tail_finishes(monkeypatch):
    from threading import Event

    next_started = Event()
    spec = {
        "stage": "GRPO",
        "fields": {"image_field": "images", "user_prompt_field": "q"},
        "instruction": "",
    }

    def prepare(messages, *args):
        position = int(messages[0]["content"][0]["text"])
        if position == 8:
            assert next_started.wait(3)
        if position == 9:
            next_started.set()
        return position, 1, 1

    monkeypatch.setattr(token_budget, "_prepare", prepare)
    rows = ((i, json.dumps({"q": str(i)})) for i in range(10))
    results = token_budget._ranked_rows(Path("samples"), spec, rows)
    assert [item[2][0] for item in results] == list(range(10))


def test_grpo_both_splits_share_one_processor_and_keep_peak(tmp_path, monkeypatch):
    train = tmp_path / "train.jsonl"
    val = tmp_path / "val.jsonl"
    for path in (train, val):
        path.write_text(
            '{"q":"short","gt":"private"}\n'
            '{"q":"this is the longer prompt","gt":"private"}\n'
        )
    calls = []

    def measure(spec):
        samples = spec["samples"]
        assert all("private" not in str(messages) for _, _, messages, _ in samples)
        assert [line for path, line, *_ in samples if path == str(train)] == [1]
        assert any(path == str(val) and line == 2 for path, line, *_ in samples)
        calls.append(samples)
        return [
            [path, line, 2048 if path == str(val) and line == 2 else 1024, 8192]
            for path, line, *_ in samples
        ], None

    monkeypatch.setattr(token_budget, "_measure_inputs", measure)
    budget = token_budget.plan_token_budget(
        stage="GRPO",
        model=str(tmp_path),
        datasets={train: 1, val: 0},
        fields={"user_prompt_field": "q", "assistant_response_field": "gt"},
        reserve=512,
        mount=str(tmp_path),
    )
    assert len(calls) == 1
    assert budget["scanned_rows"] == 3
    assert budget["input_tokens"] == 2048
    assert budget["required_context"] == 2560
