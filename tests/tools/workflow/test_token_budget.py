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
def test_mounted_image_inputs_require_processor(tmp_path, monkeypatch, stage):
    Image.new("RGB", (4, 3)).save(tmp_path / "sample.png")
    path = tmp_path / "samples.jsonl"
    path.write_text(json.dumps({"q": "Inspect", "gt": "OK", "photos": ["sample.png"]}))
    monkeypatch.setattr(token_budget, "_processor_pythons", lambda: ())
    fields = {
        "user_prompt_field": "q",
        "assistant_response_field": "gt",
        "media_field" if stage in {"Init", "Eval"} else "image_field": "photos",
    }
    with pytest.raises(ValueError, match=f"{stage}.*PYROMIND_TRAIN_PROCESSOR_PYTHON"):
        token_budget.check_token_budget(
            stage=stage,
            mount=str(tmp_path),
            model=str(tmp_path),
            fields=fields,
            datasets={path: 0},
            capacity=8192,
        )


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


def test_failed_processors_return_safe_actionable_diagnostics(tmp_path, monkeypatch):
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
    with pytest.raises(ValueError) as failure:
        token_budget.check_token_budget(
            stage="Init",
            model=str(tmp_path),
            mount=str(tmp_path),
            fields={"media_field": "photos", "user_prompt_field": "q"},
            datasets={data: 0},
            capacity=8192,
        )
    message = str(failure.value)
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
