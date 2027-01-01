from __future__ import annotations

import base64
import datetime
import hashlib
import importlib
import importlib.util
import json
import runpy
import shutil
import struct
import subprocess
import threading
import urllib.error
import zlib
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import Mock
from uuid import uuid4

import pytest

from pyromind_common.platform.evaluation_core import GenerationOptions
from pyromind_runtime.domain.reward_bundle import RewardCandidate, freeze_reward_files


MODULE_PATH = (
    Path(__file__).parents[2]
    / ".agents"
    / "skills"
    / "inference-evaluation"
    / "scripts"
    / "evaluate_inference.py"
)
SKILL_ROOT = MODULE_PATH.parent.parent


def test_evaluator_field_whitelist_keeps_operator_fields_separate():
    skill_text = (SKILL_ROOT / "SKILL.md").read_text()
    rubric_text = (SKILL_ROOT / "references" / "rubric-authoring.md").read_text()
    field_equals_row = next(
        line
        for line in rubric_text.splitlines()
        if line.startswith("| `field_equals` |")
    )

    submission = "references/evaluation-submission.md"
    assert f"]({submission})" in skill_text
    assert "字段白名单逐项检查" in (SKILL_ROOT / submission).read_text()
    assert "`prediction_path`" in field_equals_row
    assert "`reference_path`" in field_equals_row
    assert "`case_sensitive`" in field_equals_row
    assert "`prediction_paths`" not in field_equals_row
    assert "`iou_threshold`" not in field_equals_row
    assert "`prediction_paths` 仅属于 `required_fields`" in rubric_text
    assert "`iou_threshold` 仅属于 `bbox_iou`" in rubric_text


@pytest.fixture
def evaluation_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("evaluate_inference", MODULE_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("inline", [False, True])
def test_image_object_is_input_without_labels(evaluation_module, tmp_path, inline):
    raw = _png_bytes(16, 8)
    (tmp_path / "photo").write_bytes(raw)
    image = {"type": "image", "url": "photo", "boxes": ["secret"], "caption": "GT"}
    text = {"type": "text", "text": "inspect"}
    if inline:
        config = {"messages_field": "dialog"}
        row = {"dialog": [{"role": "user", "content": [image, text]}]}
    else:
        config = {"user_prompt_field": "q", "media_field": "items"}
        row = {"q": "inspect", "items": [image], "answer": "secret"}
    assert evaluation_module._input_media(row, config) == ["photo"]
    request = evaluation_module._default_request(row, tmp_path / "d.jsonl", "m", config)
    url = "data:image/png;base64," + base64.b64encode(raw).decode()
    assert request["messages"] == [
        {
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": url}}, text],
        }
    ]


def test_studio_worker_uses_python_310_apis(monkeypatch, tmp_path):
    monkeypatch.delattr(datetime, "UTC", raising=False)
    monkeypatch.delattr(hashlib, "file_digest", raising=False)
    module = runpy.run_path(str(MODULE_PATH))
    path = tmp_path / "sample.jsonl"
    payload = b'{"id":"case-1"}\n' * 100_000
    path.write_bytes(payload)
    assert module["_file_digest"](path) == hashlib.sha256(payload).hexdigest()


@pytest.fixture
def inference_server() -> Iterator[tuple[str, dict[str, Any]]]:
    state: dict[str, Any] = {"reply": "hello", "replies": [], "requests": []}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers["Content-Length"])
            payload = json.loads(self.rfile.read(length))
            state["requests"].append(payload)
            reply = state["replies"].pop(0) if state["replies"] else state["reply"]
            body = json.dumps({"choices": [{"message": {"content": reply}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", state
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.fixture
def evaluation_inputs(tmp_path: Path) -> dict[str, Any]:
    dataset = tmp_path / "cases.jsonl"
    dataset.write_text(
        json.dumps({"id": "a", "prompt": "say hello", "gt": "hello"}) + "\n"
    )
    return {
        "endpoint": "http://unused",
        "model": "default",
        "model_reference": "/models/v1",
        "dataset_path": str(dataset),
        "output_dir": str(tmp_path / "out"),
        "dataset_config_json": json.dumps(
            {"user_prompt_field": "prompt", "reference_field": "gt"}
        ),
        "evaluation_config_json": json.dumps(
            {
                "mode": "agent_rubric",
                "rubrics": [
                    {
                        "name": "correct",
                        "criterion": "Matches GT",
                        "weight": 1,
                        "required": True,
                        "evaluator": {"type": "exact_match"},
                    }
                ],
            }
        ),
        "max_retries": 0,
        "run_id": "run-test-1",
    }


def test_http_report_and_identical_resume(
    evaluation_module, evaluation_inputs, inference_server
):
    endpoint, state = inference_server
    evaluation_inputs["endpoint"] = endpoint
    result = evaluation_module.evaluate_inference(**evaluation_inputs)
    assert result["metrics"]["pass_rate"] == 1
    assert result["metrics"]["request_count"] == 1
    output = Path(evaluation_inputs["output_dir"])
    # All cases passed, so the badcase-only report renders an empty case list.
    assert (
        "Inference evaluation report" in (output / "evaluation_report.html").read_text()
    )
    assert json.loads((output / "progress.json").read_text())["succeeded"] == 1
    resumed = evaluation_module.evaluate_inference(**evaluation_inputs)
    assert len(state["requests"]) == 1
    assert resumed["metrics"]["current_request_count"] == 0
    assert resumed["metrics"]["reused_predictions"] == 1
    assert len((output / "processed.jsonl").read_text().splitlines()) == 1


@pytest.mark.parametrize("reasoning_key", ["reasoning", "reasoning_content"])
def test_thinking_scores_only_the_final_answer(
    evaluation_module, evaluation_inputs, monkeypatch, reasoning_key
):
    generation = GenerationOptions.model_validate(
        {"chat_template_kwargs": {"enable_thinking": True}, "max_retries": 0}
    ).model_dump()
    assert generation["require_reasoning"] is True

    def serve(request, timeout):
        payload = json.loads(request.data)
        assert payload["chat_template_kwargs"] == {"enable_thinking": True}
        assert "require_reasoning" not in payload
        message = {reasoning_key: "inspect", "content": "<think>draft</think>hello"}
        return BytesIO(json.dumps({"choices": [{"message": message}]}).encode())

    monkeypatch.setattr(evaluation_module.urllib.request, "urlopen", serve)
    result = evaluation_module.evaluate_inference(**(evaluation_inputs | generation))
    assert result["metrics"]["pass_rate"] == 1
    output = Path(evaluation_inputs["output_dir"])
    row = json.loads((output / "predictions.jsonl").read_text())
    assert (row["prediction"], row["reasoning"]) == ("hello", "inspect")
    assert json.loads((output / "run_manifest.json").read_text())["generation"] == (
        generation
    )


def test_thinking_first_sample_stops_batch_and_reuses_success(
    evaluation_module, evaluation_inputs, monkeypatch
):
    dataset = Path(evaluation_inputs["dataset_path"])
    dataset.write_text('{"id":"a","prompt":"one"}\n{"id":"b","prompt":"two"}\n')
    evaluation_inputs.update(
        evaluation_config_json=json.dumps(
            {
                "mode": "baseline_predictions",
                "task_prompt": "inspect",
                "generation": {"chat_template_kwargs": {"enable_thinking": True}},
            }
        ),
        max_retries=3,
    )
    replies = iter(
        [
            {"content": "only answer"},
            {"content": "first</think>\none"},
            {"content": [{"type": "text", "text": "<think>second</think>two"}]},
        ]
    )
    calls = []

    def serve(endpoint, payload, *args):
        calls.append(payload["messages"][-1]["content"])
        return {"choices": [{"message": next(replies)}]}, 0.1

    monkeypatch.setattr(evaluation_module, "_call_api", serve)
    with pytest.raises(
        evaluation_module.NoUsablePredictions, match="nonempty reasoning"
    ):
        evaluation_module.evaluate_inference(**evaluation_inputs)
    output = Path(evaluation_inputs["output_dir"])
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "failed"
    assert report["metrics"]["skipped_predictions"] == 1
    assert len(calls) == 1
    result = evaluation_module.evaluate_inference(**evaluation_inputs)
    assert result["metrics"]["successful_predictions"] == 2
    assert calls[0] == calls[1] != calls[2] and len(calls) == 3
    rows = (output / "predictions.jsonl").read_text().splitlines()
    assert [(r["reasoning"], r["prediction"]) for r in map(json.loads, rows)] == [
        ("first", "one"),
        ("second", "two"),
    ]


@pytest.mark.parametrize(
    "content",
    [
        "<think>  </think>answer",
        "<think>unfinished",
        "unfinished</think>",
        "draft</think>extra</think>answer",
        '{"key":"literal </think> in JSON"}',
    ],
)
def test_thinking_rejects_missing_or_ambiguous_parts(evaluation_module, content):
    with pytest.raises(ValueError):
        evaluation_module._prediction_fields(
            {"content": content}, {"chat_template_kwargs": {"enable_thinking": True}}
        )
    literal = '{"key":"literal </think> in JSON"}'
    assert evaluation_module._prediction_fields({"content": literal}, {}) == {
        "prediction": literal
    }


@pytest.mark.parametrize(
    "message, parser",
    [
        (
            {"analysis_text": "trace", "output_text": "answer"},
            {"reasoning_field": "analysis_text", "answer_field": "output_text"},
        ),
        (
            {"content": {"thought": "trace", "final_answer": "answer"}},
            {
                "reasoning_field": "content.thought",
                "answer_field": "content.final_answer",
            },
        ),
        (
            {
                "content": [
                    {"type": "thinking", "thinking": "trace"},
                    {"type": "text", "text": "answer"},
                ]
            },
            {"reasoning_field": "content.thinking", "answer_field": "content.text"},
        ),
        ({"content": "<analysis>trace</analysis>answer"}, {"tag": "analysis"}),
    ],
)
def test_thinking_repair_maps_only_the_verified_format(
    evaluation_module, message, parser
):
    options = {
        "chat_template_kwargs": {"enable_thinking": True},
        "require_reasoning": True,
    }
    choice = {"message": message, "finish_reason": "stop"}
    assert evaluation_module._response_repair(choice, options) == parser
    config = GenerationOptions.model_validate({**options, "response_parser": parser})
    generation = config.model_dump()
    assert generation["response_parser"] == parser
    fields = evaluation_module._response_fields
    assert fields(choice, generation) == {"reasoning": "trace", "prediction": "answer"}
    with pytest.raises(ValueError):
        fields({**choice, "finish_reason": "content_filter"}, generation)
    assert fields(
        {"message": {"reasoning": "native", "content": "ok"}}, generation
    ) == {
        "reasoning": "native",
        "prediction": "ok",
    }
    changed = {"message": {"analysis": "a", "output": "b"}}
    with pytest.raises(ValueError, match="verified Init parser"):
        fields(changed, generation)
    assert evaluation_module._response_repair(changed, generation) == "already_repaired"


@pytest.mark.parametrize(
    "message",
    [
        {"content": "answer", "metadata": "not reasoning"},
        {"content": "<analysis>unfinished"},
        {"content": "<analysis>draft</analysis>"},
        {"analysis": "draft", "output": "one", "answer": "two"},
        {"content": "answer", "analysis": "draft", "thinking": "another"},
        {"analysis": "draft", "content": {"thought": "other", "final": "answer"}},
        {"analysis": "draft", "answer": "answer", "tool_calls": [{"id": "x"}]},
        {
            "content": [
                {"type": "thinking", "thinking": "draft", "text": "other"},
                {"type": "text", "text": "answer"},
            ]
        },
        {"reasoning": "draft", "reference": "label"},
        {"role": "user", "analysis": "draft", "output": "answer"},
    ],
)
def test_missing_or_ambiguous_content_cannot_be_repaired(evaluation_module, message):
    options = {
        "chat_template_kwargs": {"enable_thinking": True},
        "require_reasoning": True,
    }
    result = evaluation_module._response_repair({"message": message}, options)
    assert result == "unrecognized_or_missing"


@pytest.mark.parametrize(
    "parser",
    [
        {"reasoning_field": "analysis", "answer_field": "reference"},
        {"reasoning_field": "content.analysis", "answer_field": "text"},
        {"tag": "analysis", "answer_field": "answer"},
        {"tag": "analysis", "script": "extract()"},
    ],
)
def test_thinking_repair_disallows_untrusted_rules(parser):
    with pytest.raises(ValueError):
        GenerationOptions.model_validate(
            {
                "chat_template_kwargs": {"enable_thinking": True},
                "response_parser": parser,
            }
        )


def test_conflicting_repair_candidates_block_retry(evaluation_module, tmp_path):
    evaluation_module._write_response_repair(
        tmp_path, "run", [{"tag": "analysis"}, {"tag": "thinking"}]
    )
    evidence = json.loads((tmp_path / "response_repair.json").read_text())
    assert evidence["status"] == "blocked"
    assert evidence["reason"] == "conflicting_formats"
    assert "response_parser" not in evidence


def test_init_repair_persists_only_mapping_and_rechecks_real_response(
    evaluation_module, evaluation_inputs, monkeypatch, tmp_path
):
    dataset = Path(evaluation_inputs["dataset_path"])
    dataset.write_text('{"id":"a","prompt":"one"}\n{"id":"b","prompt":"two"}\n')
    config = {
        "mode": "baseline_predictions",
        "task_prompt": "inspect",
        "generation": {
            "chat_template_kwargs": {"enable_thinking": True},
            "require_reasoning": True,
        },
    }
    output = Path(evaluation_inputs["output_dir"])
    choices = iter(
        [
            {
                "message": {
                    "analysis_text": "private",
                    "output_text": "initial",
                    "token": "secret",
                }
            },
            {"message": {"analysis_text": "trace", "output_text": "fresh"}},
            {"message": {"reasoning": "second", "content": "native"}},
            {
                "message": {"analysis_text": "private", "output_text": "partial"},
                "finish_reason": "length",
            },
        ]
    )

    def serve(endpoint, payload, *args):
        assert "response_parser" not in payload
        return {"choices": [next(choices)]}, 0.1

    def run(path, configuration):
        return evaluation_module.evaluate_inference(
            **{
                **evaluation_inputs,
                "run_id": path.name,
                "output_dir": str(path),
                "evaluation_config_json": json.dumps(configuration),
            }
        )

    monkeypatch.setattr(evaluation_module, "_call_api", serve)
    with pytest.raises(evaluation_module.NoUsablePredictions):
        run(output, config)
    raw = (output / "response_repair.json").read_bytes()
    report = json.loads((output / "report.json").read_bytes())
    assert report["response_repair_sha256"] == hashlib.sha256(raw).hexdigest()
    evidence = json.loads(raw)
    assert evidence == {
        "version": 1,
        "run_id": output.name,
        "status": "ready",
        "verified_samples": 1,
        "reason": "verified_mapping",
        "response_parser": {
            "reasoning_field": "analysis_text",
            "answer_field": "output_text",
        },
    }
    assert report["metrics"]["skipped_predictions"] == 1
    retry = tmp_path / "retry"
    generation = {
        **config["generation"],
        "response_parser": evidence["response_parser"],
    }
    assert run(retry, {**config, "generation": generation})["status"] == "succeeded"
    predictions = (retry / "predictions.jsonl").read_text().splitlines()
    assert [json.loads(line)["prediction"] for line in predictions] == [
        "fresh",
        "native",
    ]
    assert not (retry / "response_repair.json").exists()
    with pytest.raises(evaluation_module.NoUsablePredictions, match="truncated"):
        run(tmp_path / "truncated", config)
    blocked = json.loads((tmp_path / "truncated/response_repair.json").read_bytes())
    assert blocked["status"] == "blocked" and blocked["reason"] == "truncated"
    assert "response_parser" not in blocked


def test_thinking_baseline_requires_full_coverage_and_retries_only_missing_cases(
    evaluation_module, evaluation_inputs, monkeypatch
):
    dataset = Path(evaluation_inputs["dataset_path"])
    dataset.write_text('{"id":"a","prompt":"one"}\n{"id":"b","prompt":"two"}\n')
    evaluation_inputs.update(
        evaluation_config_json=json.dumps(
            {
                "mode": "baseline_predictions",
                "task_prompt": "inspect",
                "generation": {"chat_template_kwargs": {"enable_thinking": True}},
            }
        ),
        workers=1,
    )
    replies = iter(
        [
            {"content": "one", "reasoning": "first"},
            {"content": "two", "reasoning": "  "},
            {"content": None, "reasoning_content": "no answer"},
            {"content": "two", "reasoning": "second"},
        ]
    )

    def serve(*args):
        return {"choices": [{"message": next(replies)}]}, 0.1

    monkeypatch.setattr(evaluation_module, "_call_api", serve)
    for reason in ("nonempty reasoning", "no final answer"):
        with pytest.raises(evaluation_module.NoUsablePredictions, match="1/2"):
            evaluation_module.evaluate_inference(**evaluation_inputs)
        output = Path(evaluation_inputs["output_dir"])
        assert json.loads((output / "report.json").read_text())["status"] == "failed"
        assert reason in (output / "predictions.jsonl").read_text()
    result = evaluation_module.evaluate_inference(**evaluation_inputs)
    assert result["metrics"]["successful_predictions"] == 2
    assert result["metrics"]["reused_predictions"] == 1


def test_baseline_uses_the_explicit_flat_system_prompt(
    evaluation_module, evaluation_inputs, inference_server
):
    endpoint, state = inference_server
    evaluation_inputs.update(
        endpoint=endpoint,
        dataset_config_json=json.dumps(
            {
                "system_prompt_field": "system_prompt",
                "user_prompt_field": "user_prompt",
            }
        ),
        evaluation_config_json=json.dumps(
            {"mode": "baseline_predictions", "task_prompt": "general context"}
        ),
    )
    Path(evaluation_inputs["dataset_path"]).write_text(
        json.dumps(
            {
                "id": "a",
                "system_prompt": "Return the decision as JSON.",
                "user_prompt": "Inspect this board.",
                "gt": "hidden ground truth",
            }
        )
        + "\n"
    )
    evaluation_module.evaluate_inference(**evaluation_inputs)
    messages = state["requests"][0]["messages"]
    assert messages[0] == {"role": "system", "content": "Return the decision as JSON."}
    assert "Inspect this board." in str(messages[1]["content"])
    assert "hidden ground truth" not in str(messages)


def test_baseline_keeps_unscored_predictions_and_resumes_without_generation(
    evaluation_module, evaluation_inputs, inference_server
):
    endpoint, state = inference_server
    evaluation_inputs.update(
        endpoint=endpoint,
        dataset_config_json=json.dumps({"messages_field": "messages"}),
        evaluation_config_json=json.dumps(
            {"mode": "baseline_predictions", "task_prompt": "read drawing"}
        ),
    )
    Path(evaluation_inputs["dataset_path"]).write_text(
        json.dumps(
            {
                "id": "a",
                "messages": [
                    {"role": "system", "content": "stale"},
                    {"role": "user", "content": "describe"},
                    {"role": "assistant", "content": "hidden GT"},
                ],
            }
        )
        + "\n"
    )
    result = evaluation_module.evaluate_inference(**evaluation_inputs)
    assert state["requests"][0]["messages"] == [
        {"role": "system", "content": "read drawing"},
        {"role": "user", "content": "describe"},
    ]
    output = Path(evaluation_inputs["output_dir"])
    record = json.loads((output / "predictions.jsonl").read_text())
    assert (record["prediction"], record["passed"], record["overall_score"]) == (
        "hello",
        None,
        None,
    )
    manifest = json.loads((output / "source_manifest.json").read_text())
    assert manifest["evaluations"][0]["sha256"] == result["predictions_sha256"]
    resumed = evaluation_module.evaluate_inference(**evaluation_inputs)
    assert resumed["predictions_sha256"] == result["predictions_sha256"]
    assert resumed["metrics"]["current_request_count"] == 0
    assert len(state["requests"]) == 1


def test_empty_baseline_is_a_generation_failure(
    evaluation_module, evaluation_inputs, inference_server
):
    endpoint, state = inference_server
    state["reply"] = ""
    evaluation_inputs.update(
        endpoint=endpoint,
        evaluation_config_json=json.dumps(
            {
                "mode": "baseline_predictions",
                "task_prompt": "inspect drawing",
            }
        ),
    )
    with pytest.raises(evaluation_module.NoUsablePredictions):
        evaluation_module.evaluate_inference(**evaluation_inputs)
    out = Path(evaluation_inputs["output_dir"])
    report = json.loads((out / "report.json").read_text())
    row = json.loads((out / "predictions.jsonl").read_text())
    assert report["status"] == "failed" and report["scoring_status"] == "unscored"
    assert report["metrics"]["successful_predictions"] == 0
    assert row["error"] and row["overall_score"] is None


def test_versioned_script_uses_separate_report_assets(
    evaluation_module, evaluation_inputs, inference_server, tmp_path, monkeypatch
):
    expected_hash = evaluation_module._runtime_sha256()
    script = tmp_path / "version" / "evaluate_inference.py"
    script.parent.mkdir()
    shutil.copyfile(MODULE_PATH, script)
    assets = tmp_path / "assets"
    assets.mkdir()
    for name in evaluation_module.REPORT_ASSET_NAMES:
        shutil.copyfile(MODULE_PATH.with_name(name), assets / name)
    monkeypatch.setattr(evaluation_module, "__file__", str(script))
    evaluation_inputs["endpoint"] = inference_server[0]
    evaluation_inputs["report_assets_dir"] = str(assets)

    evaluation_module.evaluate_inference(**evaluation_inputs)

    output = Path(evaluation_inputs["output_dir"])
    html = (output / "evaluation_report.html").read_text()
    for name in evaluation_module.REPORT_ASSET_NAMES:
        assert (assets / name).read_text() in html
    assert json.loads((output / "run_manifest.json").read_text())["runtime_sha256"] == (
        expected_hash
    )
    resumed = evaluation_module.evaluate_inference(**evaluation_inputs)
    assert resumed["metrics"]["current_request_count"] == 0


def test_inference_directory_uses_the_validation_file(
    evaluation_module, evaluation_inputs, inference_server, tmp_path
):
    directory = tmp_path / "eval" / "0828"
    directory.mkdir(parents=True)
    path = Path(evaluation_inputs["dataset_path"]).rename(directory / "val.jsonl")
    (directory / "train.jsonl").write_text("unexpected training data")
    endpoint, state = inference_server

    result = evaluation_module.evaluate_inference(
        **{**evaluation_inputs, "dataset_path": str(directory), "endpoint": endpoint}
    )

    assert result["metrics"]["dataset_path"] == str(path.resolve())
    assert result["metrics"]["pass_rate"] == 1
    assert len(state["requests"]) == 1


def test_inference_directory_requires_validation_file_inside_the_directory(
    evaluation_module, evaluation_inputs, tmp_path
):
    directory = tmp_path / "eval"
    directory.mkdir()
    path = directory / "val.jsonl"
    for linked in (False, True):
        if linked:
            path.symlink_to(evaluation_inputs["dataset_path"])
        with pytest.raises(ValueError, match="needs a val.jsonl file inside it"):
            evaluation_module.evaluate_inference(
                **{**evaluation_inputs, "dataset_path": str(directory)}
            )


def test_zero_business_score_is_successful_execution(
    evaluation_module, evaluation_inputs, inference_server
):
    endpoint, state = inference_server
    state["reply"] = "wrong"
    evaluation_inputs["endpoint"] = endpoint
    result = evaluation_module.evaluate_inference(**evaluation_inputs)
    assert result["status"] == "succeeded"
    assert result["metrics"]["pass_rate"] == 0
    resumed = evaluation_module.evaluate_inference(**evaluation_inputs)
    assert resumed["metrics"]["reused_predictions"] == 1
    assert len(state["requests"]) == 1


def test_resume_only_retries_missing_prediction(
    evaluation_module, evaluation_inputs, monkeypatch
):
    dataset = Path(evaluation_inputs["dataset_path"])
    dataset.write_text(
        dataset.read_text()
        + json.dumps({"id": "b", "prompt": "fail", "gt": "hello"})
        + "\n"
    )

    def call(endpoint, payload, api_key, timeout):
        if payload["messages"][-1]["content"][-1]["text"] == "fail":
            raise OSError("offline")
        return {"choices": [{"message": {"content": "hello"}}]}, 0.1

    monkeypatch.setattr(evaluation_module, "_call_api", call)
    result = evaluation_module.evaluate_inference(**evaluation_inputs)
    assert result["metrics"]["evaluated_cases"] == 1
    monkeypatch.setattr(
        evaluation_module,
        "_call_api",
        lambda *a: ({"choices": [{"message": {"content": "hello"}}]}, 0.1),
    )
    result = evaluation_module.evaluate_inference(**evaluation_inputs)
    assert result["metrics"]["request_count"] == 3
    assert result["metrics"]["current_request_count"] == 1
    assert result["metrics"]["reused_predictions"] == 1
    assert result["metrics"]["evaluated_cases"] == 2


def test_image_baseline_cli_sends_only_chat_request(
    evaluation_module, evaluation_inputs, monkeypatch, tmp_path
):
    (tmp_path / "image.png").write_bytes(b"image")
    Path(evaluation_inputs["dataset_path"]).write_text(
        json.dumps({"id": "a", "prompt": "inspect", "images": ["image.png"]})
    )
    mapping = tmp_path / "mapping.json"
    mapping.write_text('{"user_prompt_field":"prompt","media_field":"images"}')
    config = tmp_path / "config.json"
    config.write_text('{"mode":"baseline_predictions","task_prompt":"Describe"}')
    monkeypatch.setattr(
        "sys.argv",
        [
            "evaluate_inference.py",
            "--endpoint",
            "http://unused/v1",
            "--model-reference",
            evaluation_inputs["model_reference"],
            "--dataset-path",
            evaluation_inputs["dataset_path"],
            "--dataset-config",
            str(mapping),
            "--evaluation-config",
            str(config),
            "--output-dir",
            evaluation_inputs["output_dir"],
            "--run-id",
            evaluation_inputs["run_id"],
        ],
    )
    calls = []

    def serve(request, timeout):
        calls.append(request.full_url)
        user = json.loads(request.data)["messages"][-1]
        assert user["content"][0]["type"] == "image_url"
        return BytesIO(b'{"choices":[{"message":{"content":"hello"}}]}')

    monkeypatch.setattr(evaluation_module.urllib.request, "urlopen", serve)
    evaluation_module.main()
    assert calls == ["http://unused/v1/chat/completions"]


def test_inference_does_not_retry_context_errors(
    evaluation_module, evaluation_inputs, monkeypatch
):
    calls = []

    def serve(request, timeout):
        calls.append(request.full_url)
        body = b"Input length (16477) exceeds model's maximum context length (16384)."
        raise urllib.error.HTTPError(request.full_url, 400, "", Mock(), BytesIO(body))

    monkeypatch.setattr(evaluation_module.urllib.request, "urlopen", serve)
    evaluation_inputs.update(max_retries=3, workers=1)
    with pytest.raises(evaluation_module.ContextLengthError, match="Sample a: .*16477"):
        evaluation_module.evaluate_inference(**evaluation_inputs)
    assert calls == ["http://unused/v1/chat/completions"]


def test_retries_are_counted(evaluation_module, evaluation_inputs, monkeypatch):
    calls = 0

    def call(*args):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("temporary")
        return {"choices": [{"message": {"content": "hello"}}]}, 0.1

    monkeypatch.setattr(evaluation_module, "_call_api", call)
    monkeypatch.setattr(evaluation_module.time, "sleep", lambda _: None)
    result = evaluation_module.evaluate_inference(
        **{**evaluation_inputs, "max_retries": 1}
    )
    assert result["metrics"]["request_count"] == 2


@pytest.mark.parametrize(
    "change", ["dataset", "generation", "rubric", "media", "run_id"]
)
def test_changed_inputs_cannot_reuse_predictions(
    evaluation_module, evaluation_inputs, monkeypatch, change
):
    dataset = Path(evaluation_inputs["dataset_path"])
    media = dataset.parent / "sample.png"
    media.write_bytes(b"before")
    row = json.loads(dataset.read_text())
    row["image"] = "sample.png"
    dataset.write_text(json.dumps(row) + "\n")
    evaluation_inputs["dataset_config_json"] = json.dumps(
        {"user_prompt_field": "prompt", "reference_field": "gt", "media_field": "image"}
    )
    call = Mock(return_value=({"choices": [{"message": {"content": "hello"}}]}, 0.1))
    monkeypatch.setattr(evaluation_module, "_call_api", call)
    evaluation_module.evaluate_inference(**evaluation_inputs)
    if change == "dataset":
        dataset.write_text(dataset.read_text().replace("say hello", "new prompt"))
    elif change == "generation":
        evaluation_inputs["max_tokens"] = 10
    elif change == "media":
        media.write_bytes(b"after")
    elif change == "run_id":
        evaluation_inputs["run_id"] = "run-other"
    else:
        config = json.loads(evaluation_inputs["evaluation_config_json"])
        config["rubrics"][0]["weight"] = 2
        evaluation_inputs["evaluation_config_json"] = json.dumps(config)
    with pytest.raises(ValueError, match="changed"):
        evaluation_module.evaluate_inference(**evaluation_inputs)
    assert call.call_count == 1


def test_duplicate_ids_are_rejected_before_request(
    evaluation_module, evaluation_inputs, monkeypatch
):
    dataset = Path(evaluation_inputs["dataset_path"])
    dataset.write_text(dataset.read_text() * 2)
    call = Mock()
    monkeypatch.setattr(evaluation_module, "_call_api", call)
    with pytest.raises(ValueError, match="unique"):
        evaluation_module.evaluate_inference(**evaluation_inputs)
    call.assert_not_called()


def test_empty_prediction_cannot_generate_success(
    evaluation_module, evaluation_inputs, monkeypatch
):
    monkeypatch.setattr(
        evaluation_module,
        "_call_api",
        lambda *a: ({"choices": [{"message": {"content": ""}}]}, 0.1),
    )
    with pytest.raises(RuntimeError, match="no successfully scored"):
        evaluation_module.evaluate_inference(**evaluation_inputs)
    report = json.loads(
        (Path(evaluation_inputs["output_dir"]) / "report.json").read_text()
    )
    assert report["status"] == "failed"
    assert report["metrics"]["evaluated_cases"] == 0


def test_required_rubric_and_bbox(evaluation_module):
    config = {
        "rubrics": [
            {
                "name": "format",
                "criterion": "object",
                "weight": 100,
                "evaluator": {"type": "json_valid"},
            },
            {
                "name": "label",
                "criterion": "correct",
                "weight": 1,
                "required": True,
                "evaluator": {
                    "type": "field_equals",
                    "prediction_path": "label",
                    "reference_path": "label",
                },
            },
        ]
    }
    result = evaluation_module._agent_rubric_evaluation(
        {"label": "A"}, '{"label":"B"}', config
    )
    assert result["overall_score"] > 0.9
    assert result["passed"] is False
    assert evaluation_module._bbox_score(
        [[0, 0, 10, 10], [20, 20, 30, 30]], [[0, 0, 10, 10]], 0.5
    ) == pytest.approx(2 / 3)


def test_classification_and_box_metrics_include_failed_predictions(
    evaluation_module, evaluation_inputs, monkeypatch
):
    box = [0, 0, 10, 10]
    cases = [
        ("miss", "fail", [box]),
        ("error", "fail", [box]),
        ("defect", "defect", [box]),
        ("malformed", "pass", []),
        ("pass", "pass", []),
    ]
    dataset = Path(evaluation_inputs["dataset_path"])
    dataset.write_text(
        "".join(
            json.dumps(
                {
                    "id": case_id,
                    "prompt": case_id,
                    "gt": "<think>evidence</think>\n"
                    + json.dumps(
                        {
                            "result": label,
                            "boxes": boxes,
                        }
                    ),
                }
            )
            + "\n"
            for case_id, label, boxes in cases
        )
    )
    rubrics = [
        {
            "name": "category",
            "type": "field_equals",
            "prediction_path": "result",
            "reference_path": "result",
        },
        {"name": "format", "type": "json_valid"},
        {
            "name": "location",
            "type": "bbox_iou",
            "prediction_path": "boxes",
            "reference_path": "boxes",
        },
    ]
    evaluation_inputs["evaluation_config_json"] = json.dumps(
        {
            "mode": "agent_rubric",
            "rubrics": [
                {
                    "name": entry["name"],
                    "criterion": entry["name"],
                    "weight": 1,
                    "evaluator": {
                        key: value for key, value in entry.items() if key != "name"
                    },
                }
                for entry in rubrics
            ],
        }
    )
    replies = {
        "miss": json.dumps({"result": "pass", "boxes": []}),
        "defect": json.dumps({"result": "defect", "boxes": [box, [20, 20, 30, 30]]}),
        "malformed": "not JSON",
        "pass": json.dumps({"result": "pass", "boxes": []}),
    }

    def call(endpoint, payload, api_key, timeout):
        case_id = payload["messages"][-1]["content"][-1]["text"]
        if case_id not in replies:
            raise OSError("unreachable")
        return {"choices": [{"message": {"content": replies[case_id]}}]}, 0.1

    mock_call = Mock(side_effect=call)
    monkeypatch.setattr(evaluation_module, "_call_api", mock_call)
    result = evaluation_module.evaluate_inference(**evaluation_inputs)
    metrics = result["metrics"]["rubric_metrics"]
    category = metrics["category"]["classification"]
    assert category["accuracy"] == pytest.approx(0.4)
    assert category["macro_f1"] == pytest.approx(0.5)
    assert category["per_class"]["fail"]["support"] == 2
    assert category["per_class"]["fail"]["recall"] == 0
    assert category["per_class"]["fail"]["unclassified"] == 1
    assert category["per_class"]["fail"]["prediction_rates"]["pass"] == 0.5
    assert category["confusion_matrix"]["fail"]["pass"] == 1
    assert metrics["format"]["valid_rate"] == pytest.approx(0.6)
    location = metrics["location"]["localization"]
    assert location["matched_boxes"] == 1
    assert location["predicted_boxes"] == 2
    assert location["reference_boxes"] == 3
    assert location["precision"] == pytest.approx(0.5)
    assert location["recall"] == pytest.approx(1 / 3)
    assert location["f1"] == pytest.approx(0.4)
    assert location["invalid_predictions"] == 2
    output = Path(evaluation_inputs["output_dir"])
    data = _report_data((output / "evaluation_report.html").read_text())
    assert data["rubric_metrics"] == metrics
    assert data["mean_latency_seconds"] == 0.1

    # A resume repairs just the API failure and recomputes the same denominators.
    replies["error"] = json.dumps({"result": "fail", "boxes": [box]})
    resumed = evaluation_module.evaluate_inference(**evaluation_inputs)
    assert mock_call.call_count == 6
    assert resumed["metrics"]["reused_predictions"] == 4
    assert resumed["metrics"]["rubric_metrics"]["category"]["classification"][
        "per_class"
    ]["fail"]["recall"] == pytest.approx(0.5)


def test_task_metrics_account_for_unknown_labels_and_empty_boxes(evaluation_module):
    metrics = evaluation_module._classification_metrics(
        [
            ("unexpected", "fail"),
            (None, "fail"),
            ("pass", "pass"),
            ("pass", None),
        ]
    )
    assert metrics["excluded_references"] == 1
    assert metrics["confusion_matrix"]["fail"]["unexpected"] == 1
    assert metrics["per_class"]["fail"]["support"] == 2
    assert metrics["per_class"]["fail"]["unclassified"] == 1
    assert metrics["per_class"]["pass"]["precision"] == 1
    assert metrics["macro_f1"] == 0.5
    assert evaluation_module._classification_metrics([])["macro_f1"] is None
    boxes = evaluation_module._localization_metrics([([], []), ([], None)], 0.5)
    assert boxes["reference_boxes"] == 0
    assert boxes["f1"] == 0
    assert boxes["excluded_references"] == 1
    assert evaluation_module._bbox_score([], [], 0.5) == 1


def test_scoring_error_reuses_prediction(
    evaluation_module, evaluation_inputs, monkeypatch
):
    call = Mock(return_value=({"choices": [{"message": {"content": "hello"}}]}, 0.1))
    monkeypatch.setattr(evaluation_module, "_call_api", call)
    score = evaluation_module._agent_rubric_evaluation
    monkeypatch.setattr(
        evaluation_module,
        "_agent_rubric_evaluation",
        Mock(side_effect=ValueError("score error")),
    )
    with pytest.raises(RuntimeError):
        evaluation_module.evaluate_inference(**evaluation_inputs)
    monkeypatch.setattr(evaluation_module, "_agent_rubric_evaluation", score)
    result = evaluation_module.evaluate_inference(**evaluation_inputs)
    assert result["metrics"]["evaluated_cases"] == 1
    assert call.call_count == 1


def test_manifest_binds_run_id_and_evaluation_config(
    evaluation_module, evaluation_inputs, monkeypatch
):
    monkeypatch.setattr(
        evaluation_module,
        "_call_api",
        Mock(return_value=({"choices": [{"message": {"content": "hello"}}]}, 0.1)),
    )
    evaluation_module.evaluate_inference(**evaluation_inputs)
    manifest = json.loads(
        (Path(evaluation_inputs["output_dir"]) / "run_manifest.json").read_text()
    )
    assert manifest["run_id"] == "run-test-1"
    evaluation = json.loads(evaluation_inputs["evaluation_config_json"])
    digest = hashlib.sha256(
        json.dumps(
            evaluation, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()
    assert manifest["evaluation_config_sha256"] == digest
    assert manifest["runtime_sha256"] == evaluation_module._runtime_sha256()


def test_report_spec_auto_selects_media_template(
    evaluation_module, evaluation_inputs, monkeypatch
):
    dataset = Path(evaluation_inputs["dataset_path"])
    media = dataset.parent / "sample.png"
    media.write_bytes(_png_bytes(64, 48))
    row = json.loads(dataset.read_text())
    row["image"] = "sample.png"
    dataset.write_text(json.dumps(row) + "\n")
    evaluation_inputs["dataset_config_json"] = json.dumps(
        {
            "user_prompt_field": "prompt",
            "reference_field": "gt",
            "media_field": "image",
        }
    )
    monkeypatch.setattr(
        evaluation_module,
        "_call_api",
        Mock(return_value=({"choices": [{"message": {"content": "goodbye"}}]}, 0.1)),
    )
    result = evaluation_module.evaluate_inference(**evaluation_inputs)
    output = Path(evaluation_inputs["output_dir"])
    assert result["report_spec"]["template_id"] == "evaluation-media-v1"
    assert result["warnings"] == []
    html = (output / "evaluation_report.html").read_text()
    assert "data:image/png;base64," not in html
    report_media = _report_cases(output)[0]["media"][0]
    assert report_media["media_id"] == "00000000-000.png"
    assert (output / "evaluation_media" / report_media["media_id"]).read_bytes() == (
        media.read_bytes()
    )
    spec = json.loads((output / "resolved_report_spec.json").read_text())
    assert "media_compare" in spec["enabled_panels"]


def test_report_spec_basic_template_omits_media_urls(
    evaluation_module, evaluation_inputs, monkeypatch
):
    dataset = Path(evaluation_inputs["dataset_path"])
    media = dataset.parent / "sample.png"
    media.write_bytes(_png_bytes(64, 48))
    row = json.loads(dataset.read_text())
    row["image"] = "sample.png"
    dataset.write_text(json.dumps(row) + "\n")
    evaluation_inputs["dataset_config_json"] = json.dumps(
        {
            "user_prompt_field": "prompt",
            "reference_field": "gt",
            "media_field": "image",
        }
    )
    evaluation_inputs["report_spec_json"] = json.dumps(
        {"template_id": "evaluation-basic-v1"}
    )
    monkeypatch.setattr(
        evaluation_module,
        "_call_api",
        Mock(return_value=({"choices": [{"message": {"content": "goodbye"}}]}, 0.1)),
    )
    result = evaluation_module.evaluate_inference(**evaluation_inputs)
    output = Path(evaluation_inputs["output_dir"])
    html = (output / "evaluation_report.html").read_text()
    assert result["warnings"] == []
    assert "data:image/png;base64," not in html
    assert _report_cases(output)[0]["media"] == [{"caption": "sample.png"}]


def test_report_spec_violations_fall_back_to_basic(
    evaluation_module, evaluation_inputs, monkeypatch
):
    dataset = Path(evaluation_inputs["dataset_path"])
    media = dataset.parent / "sample.png"
    media.write_bytes(_png_bytes(64, 48))
    row = json.loads(dataset.read_text())
    row["image"] = "sample.png"
    dataset.write_text(json.dumps(row) + "\n")
    evaluation_inputs["dataset_config_json"] = json.dumps(
        {
            "user_prompt_field": "prompt",
            "reference_field": "gt",
            "media_field": "image",
        }
    )
    monkeypatch.setattr(
        evaluation_module,
        "_call_api",
        Mock(return_value=({"choices": [{"message": {"content": "goodbye"}}]}, 0.1)),
    )
    # Media is present, so the capability-derived default would be media-v1.
    # A present-but-invalid spec must still fall back to basic (never media),
    # and never auto-enable the media_compare panel / embed base64 originals.
    invalid_specs = (
        '{"template_id": "custom-html-v1"}',
        '{"custom_html": "<script>"}',
        '{"template_id": "evaluation-basic-v1", "template_version": "9.9.9"}',
        '{"template_id": "evaluation-basic-v1", "enabled_panels": ["chart"]}',
        '{"template_id": "evaluation-basic-v1", "case_order": "dataset"}',
        '{"template_id": "evaluation-basic-v1", "review_scope": "all"}',
        '{"template_id": 123}',
        "{}",
        "not json",
    )
    for spec_json in invalid_specs:
        result = evaluation_module.evaluate_inference(
            **{**evaluation_inputs, "report_spec_json": spec_json}
        )
        assert result["report_spec"]["template_id"] == "evaluation-basic-v1"
        assert result["warnings"]
        html = (
            Path(evaluation_inputs["output_dir"]) / "evaluation_report.html"
        ).read_text()
        assert "data:image/png;base64," not in html
    result = evaluation_module.evaluate_inference(
        **{
            **evaluation_inputs,
            "report_spec_json": json.dumps(
                {
                    "template_id": "evaluation-basic-v1",
                    "title": "PCB 评测",
                    "annotation_schema": {
                        "taxonomy_labels": ["small_object"],
                        "dispositions": ["fix_ground_truth"],
                    },
                }
            ),
        }
    )
    output = Path(evaluation_inputs["output_dir"])
    spec = json.loads((output / "resolved_report_spec.json").read_text())
    assert spec["title"] == "PCB 评测"
    assert spec["annotation_schema"]["taxonomy_labels"] == ["small_object"]
    assert result["warnings"] == []
    assert "PCB 评测" in (output / "evaluation_report.html").read_text()


def test_evaluation_status_validated_when_reference_extractable(
    evaluation_module, evaluation_inputs, monkeypatch
):
    monkeypatch.setattr(
        evaluation_module,
        "_call_api",
        Mock(return_value=({"choices": [{"message": {"content": "hello"}}]}, 0.1)),
    )
    result = evaluation_module.evaluate_inference(**evaluation_inputs)
    output = Path(evaluation_inputs["output_dir"])
    assert result["evaluation_status"] == "validated"
    assert result["validation"]["case_errors"] == {}
    assert result["validation"]["report_errors"] == []
    report = json.loads((output / "report.json").read_text())
    assert report["evaluation_status"] == "validated"


def test_evaluation_status_invalid_on_unresolvable_reference_path(
    evaluation_module, evaluation_inputs, monkeypatch
):
    monkeypatch.setattr(
        evaluation_module,
        "_call_api",
        Mock(return_value=({"choices": [{"message": {"content": "hello"}}]}, 0.1)),
    )
    evaluation_inputs["evaluation_config_json"] = json.dumps(
        {
            "mode": "agent_rubric",
            "rubrics": [
                {
                    "name": "verdict",
                    "criterion": "verdict equals",
                    "weight": 1,
                    "required": True,
                    "evaluator": {
                        "type": "field_equals",
                        "reference_path": "verdict",
                        "prediction_path": "verdict",
                    },
                }
            ],
        }
    )
    result = evaluation_module.evaluate_inference(**evaluation_inputs)
    output = Path(evaluation_inputs["output_dir"])
    # gt is the plain string "hello"; reference_path "verdict" cannot resolve.
    assert result["evaluation_status"] == "invalid"
    assert result["validation"]["invalid_cases"] == ["a"]
    errors = result["validation"]["case_errors"]["a"]
    assert any("reference_path 'verdict'" in error for error in errors)
    # An invalid report is still produced so the defect is diagnosable.
    assert (output / "evaluation_report.html").exists()
    report = json.loads((output / "report.json").read_text())
    assert report["evaluation_status"] == "invalid"


def test_evaluation_status_invalid_on_evaluator_type_mismatch(
    evaluation_module, evaluation_inputs, monkeypatch
):
    monkeypatch.setattr(
        evaluation_module,
        "_call_api",
        Mock(return_value=({"choices": [{"message": {"content": "hello"}}]}, 0.1)),
    )
    evaluation_inputs["evaluation_config_json"] = json.dumps(
        {
            "mode": "agent_rubric",
            "rubrics": [
                {
                    "name": "count",
                    "criterion": "list count",
                    "weight": 1,
                    "required": False,
                    "evaluator": {"type": "list_count_match"},
                }
            ],
        }
    )
    result = evaluation_module.evaluate_inference(**evaluation_inputs)
    assert result["evaluation_status"] == "invalid"
    errors = result["validation"]["case_errors"]["a"]
    assert any("list_count_match" in error for error in errors)


def test_evaluation_status_invalid_on_never_resolving_prediction_path(
    evaluation_module, evaluation_inputs, monkeypatch
):
    monkeypatch.setattr(
        evaluation_module,
        "_call_api",
        Mock(return_value=({"choices": [{"message": {"content": "hello"}}]}, 0.1)),
    )
    evaluation_inputs["evaluation_config_json"] = json.dumps(
        {
            "mode": "agent_rubric",
            "rubrics": [
                {
                    "name": "verdict",
                    "criterion": "verdict equals",
                    "weight": 1,
                    "required": False,
                    "evaluator": {
                        "type": "field_equals",
                        "prediction_path": "verdict",
                    },
                }
            ],
        }
    )
    result = evaluation_module.evaluate_inference(**evaluation_inputs)
    # Reference resolves (no per-case error); the prediction path never does,
    # which is a report-level misconfiguration rather than model variance.
    assert result["evaluation_status"] == "invalid"
    assert result["validation"]["case_errors"] == {}
    assert any(
        "prediction_path 'verdict'" in error
        for error in result["validation"]["report_errors"]
    )


def test_evaluation_status_flags_completeness_mismatch(evaluation_module):
    results = [{"id": "a", "error": None, "reference": "hello", "prediction": "hello"}]
    rubrics = [{"name": "r", "evaluator": {"type": "exact_match"}}]
    metrics = {"evaluated_cases": 1, "api_or_evaluation_errors": 0}
    status, case_errors, report_errors = evaluation_module._evaluation_status(
        results, rubrics, metrics, predictions_rows=2
    )
    assert status == "invalid"
    assert case_errors == {}
    assert any("predictions.jsonl has 2 rows" in error for error in report_errors)


def test_resume_recovers_a_truncated_checkpoint_tail(
    evaluation_module,
    evaluation_inputs,
    monkeypatch,
):
    call = Mock(return_value=({"choices": [{"message": {"content": "hello"}}]}, 0.1))
    monkeypatch.setattr(evaluation_module, "_call_api", call)
    evaluation_module.evaluate_inference(**evaluation_inputs)
    checkpoint = Path(evaluation_inputs["output_dir"]) / "predictions.partial.jsonl"
    with checkpoint.open("ab") as stream:
        stream.write(b'{"id": "incomplete", "prediction": "\xe4\xb8')
    result = evaluation_module.evaluate_inference(**evaluation_inputs)
    assert result["metrics"]["reused_predictions"] == 1
    assert call.call_count == 1
    assert len(checkpoint.read_text().splitlines()) == 1


def _png_bytes(width: int, height: int) -> bytes:
    def chunk(kind: bytes, body: bytes) -> bytes:
        return (
            struct.pack(">I", len(body))
            + kind
            + body
            + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)
        )

    raw = b"".join(
        b"\x00" + bytes((x * 7 + y * 13) & 0xFF for x in range(width * 3))
        for y in range(height)
    )
    return b"".join(
        (
            b"\x89PNG\r\n\x1a\n",
            chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)),
            chunk(b"IDAT", zlib.compress(raw)),
            chunk(b"IEND", b""),
        )
    )


def _report_data(html: str) -> dict[str, Any]:
    marker = '<script id="report-data" type="application/json">'
    start = html.index(marker) + len(marker)
    end = html.index("</script>", start)
    return json.loads(html[start:end])


def _report_cases(output: Path) -> list[dict[str, Any]]:
    manifest = json.loads((output / "evaluation_cases_manifest.json").read_text())
    cases = []
    for chunk in manifest["chunks"]:
        cases.extend(json.loads((output / chunk["name"]).read_text())["items"])
    return cases


def _stub_api(
    evaluation_module: ModuleType, monkeypatch: Any, content: str = "hello"
) -> None:
    monkeypatch.setattr(
        evaluation_module,
        "_call_api",
        Mock(return_value=({"choices": [{"message": {"content": content}}]}, 0.1)),
    )


def test_read_only_report_preserves_binding_without_initializing_review(
    evaluation_module, evaluation_inputs, monkeypatch
):
    _stub_api(evaluation_module, monkeypatch, content="goodbye")
    evaluation_module.evaluate_inference(**evaluation_inputs)
    html = (
        Path(evaluation_inputs["output_dir"]) / "evaluation_report.html"
    ).read_text()
    data = _report_data(html)
    evaluation = json.loads(evaluation_inputs["evaluation_config_json"])
    digest = hashlib.sha256(
        json.dumps(
            evaluation, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()
    # The binding key for localStorage staging and import/export validation.
    assert data["run_id"] == "run-test-1"
    assert data["evaluation_config_sha256"] == digest
    assert data["evaluation_status"] == "validated"
    assert data["annotation_schema"] == {}
    assert "annotation" not in data["panels"]
    assert not list(
        Path(evaluation_inputs["output_dir"]).glob("evaluation_annotations.*")
    )
    assert data["case_delivery"] == "paged"
    assert data["case_count"] == 1
    assert data["cases"] == []
    assert [
        case["id"] for case in _report_cases(Path(evaluation_inputs["output_dir"]))
    ] == ["a"]


def test_report_renders_only_badcases(
    evaluation_module, evaluation_inputs, monkeypatch
):
    dataset = Path(evaluation_inputs["dataset_path"])
    dataset.write_text(
        json.dumps({"id": "a", "prompt": "say hello", "gt": "hello"})
        + "\n"
        + json.dumps({"id": "b", "prompt": "say bye", "gt": "bye"})
        + "\n"
    )
    _stub_api(evaluation_module, monkeypatch, content="hello")
    evaluation_module.evaluate_inference(**evaluation_inputs)
    html = (
        Path(evaluation_inputs["output_dir"]) / "evaluation_report.html"
    ).read_text()
    data = _report_data(html)
    # Only machine-failed cases are rendered, in predictions.jsonl order;
    # the summary still reports the full-run picture.
    assert [
        case["id"] for case in _report_cases(Path(evaluation_inputs["output_dir"]))
    ] == ["b"]
    assert data["summary"] == {
        "total": 2,
        "passed": 1,
        "failed": 1,
        "pass_rate": 0.5,
    }


def test_report_renders_execution_errors_as_badcases(
    evaluation_module, evaluation_inputs, monkeypatch
):
    dataset = Path(evaluation_inputs["dataset_path"])
    dataset.write_text(
        dataset.read_text()
        + json.dumps({"id": "b", "prompt": "offline", "gt": "bye"})
        + "\n"
    )

    def call(endpoint, payload, api_key, timeout):
        prompt = payload["messages"][-1]["content"][-1]["text"]
        if prompt == "offline":
            raise OSError("unavailable")
        return {"choices": [{"message": {"content": "hello"}}]}, 0.1

    monkeypatch.setattr(evaluation_module, "_call_api", call)
    evaluation_module.evaluate_inference(**evaluation_inputs)

    cases = _report_cases(Path(evaluation_inputs["output_dir"]))
    assert [case["id"] for case in cases] == ["b"]
    assert cases[0]["error"] == "OSError: unavailable"


def test_report_data_uses_annotation_schema_from_spec(
    evaluation_module, evaluation_inputs, monkeypatch
):
    _stub_api(evaluation_module, monkeypatch)
    evaluation_inputs["report_spec_json"] = json.dumps(
        {
            "template_id": "evaluation-basic-v1",
            "annotation_schema": {
                "taxonomy_labels": ["small_object", "low_contrast"],
                "dispositions": ["fix_ground_truth"],
            },
        }
    )
    evaluation_module.evaluate_inference(**evaluation_inputs)
    html = (
        Path(evaluation_inputs["output_dir"]) / "evaluation_report.html"
    ).read_text()
    data = _report_data(html)
    assert data["annotation_schema"] == {
        "taxonomy_labels": ["small_object", "low_contrast"],
        "dispositions": ["fix_ground_truth"],
    }


def test_html_embeds_annotation_frontend(
    evaluation_module, evaluation_inputs, monkeypatch
):
    _stub_api(evaluation_module, monkeypatch, content="incorrect answer")
    evaluation_module.evaluate_inference(**evaluation_inputs)
    assert _report_cases(Path(evaluation_inputs["output_dir"]))[0]["input"] == {
        "prompt": "say hello"
    }
    html = (
        Path(evaluation_inputs["output_dir"]) / "evaluation_report.html"
    ).read_text()
    # Sparse localStorage staging keyed by run_id + evaluation_config_sha256.
    assert "evaluation-annotations:" in html
    # Annotation controls unlock only for a validated report.
    assert 'data.evaluation_status === "validated"' in html
    # Enumerated decision/disposition options from the annotation contract.
    assert "confirmed_badcase" in html
    assert "evaluation_false_alarm" in html
    assert "data_augmentation" in html
    assert "model_miss" in html
    # Full-coverage export targets.
    assert "evaluation_annotations.jsonl" in html
    assert "evaluation_annotations.json" in html
    # In-progress/reviewed distinction keeps the review progress honest;
    # confirmed_badcase records additionally require failure_modes + severity.
    assert "function badgeState" in html
    assert '"in_progress"' in html
    assert "annotationComplete" in html
    # Single-case rendering refreshes the focused workspace after edits.
    assert "renderWorkspace" in html
    assert "global.alert(" not in html
    # Mode determination is the deterministic online marker injected by the
    # stable report entry (never fetch probing); the raw Storage file has no
    # marker and stays read-only with downloads disabled.
    assert "global.__EVAL_REPORT_API__" in html
    assert "window.EvaluationReport.mount" in html
    assert "Autosave unavailable" in html
    # Edited-but-incomplete records save as in_progress with their partial
    # annotation; reviewed stays reserved for conditionally-complete records.
    assert "review_status: annotation" in html
    assert '(isComplete(id) ? "reviewed" : "in_progress")' in html
    # Optional corrected answer is part of the annotation contract.
    assert "corrected_answer" in html
    assert "data_quality_reasons" in html
    assert "training_suggestion" in html
    assert "missing_scenario" in html
    assert "acceptance_reason" in html
    assert "verification_items" in html
    # Autosave: frozen save_id/body PUT with exponential backoff, and
    # downloads that fetch the Storage-side latest via the export API.
    assert "crypto.randomUUID" in html
    assert 'method: "PUT"' in html
    assert "Math.min(backoff * 2, 30000)" in html
    assert "store.exportUrl(entry[0])" in html
    assert "beforeunload" in html
    assert 'event.key === "Escape"' in html
    assert "queue-open" in html
    # The manual round-trip is gone: no import/export file plumbing at all.
    assert "doExport" not in html
    assert "doImport" not in html
    assert '":exported"' not in html
    assert "window.confirm" not in html
    # Report warnings (e.g. media degradation notices) surface as banners.
    assert "(data.warnings || [])" in html


def test_annotation_initialization_is_explicit_and_preserves_existing_schema(
    evaluation_module, evaluation_inputs, monkeypatch
):
    dataset = Path(evaluation_inputs["dataset_path"])
    dataset.write_text(
        dataset.read_text()
        + json.dumps({"id": "b", "prompt": "fail", "gt": "hello"})
        + "\n"
    )

    def call(endpoint, payload, api_key, timeout):
        text = payload["messages"][-1]["content"][-1]["text"]
        reply = "wrong" if text == "fail" else "hello"
        return {"choices": [{"message": {"content": reply}}]}, 0.1

    monkeypatch.setattr(evaluation_module, "_call_api", call)
    result = evaluation_module.evaluate_inference(**evaluation_inputs)
    assert result["status"] == "succeeded"
    output = Path(evaluation_inputs["output_dir"])

    assert not (output / "evaluation_annotations.r0.jsonl").exists()
    prediction_rows = [
        json.loads(line)
        for line in (output / "predictions.jsonl").read_text().splitlines()
    ]
    binding = json.loads((output / "run_manifest.json").read_text())
    evaluation_module._write_initial_annotation_products(
        output, prediction_rows, binding["run_id"], binding["evaluation_config_sha256"]
    )

    # Revision-0 annotation objects cover exactly the machine-failed set.
    annotations_r0 = [
        json.loads(line)
        for line in (output / "evaluation_annotations.r0.jsonl")
        .read_text()
        .splitlines()
        if line
    ]
    assert [record["case_id"] for record in annotations_r0] == ["b"]
    record = annotations_r0[0]
    assert record["schema_version"] == 1
    assert record["review_status"] == "unreviewed"
    assert record["human_annotation"] is None
    assert record["machine_result"]["passed"] is False
    assert record["machine_result"]["prediction"] == "wrong"
    assert record["machine_result"]["reference"] == "hello"
    # Deterministic bytes: no timestamps in revision-0 records.
    assert "updated_at" not in json.dumps(record)

    # Merged records cover the full set: passed -> not_in_scope, failed ->
    # unreviewed; machine results are rebuilt from predictions.jsonl.
    labeled = [
        json.loads(line)
        for line in (output / "labeled_evaluation_results.r0.jsonl")
        .read_text()
        .splitlines()
        if line
    ]
    assert [row["id"] for row in labeled] == ["a", "b"]
    by_id = {row["id"]: row for row in labeled}
    # Merged records are the complete original prediction rows (inputs,
    # rubric results, errors, timings) plus run binding and human_review —
    # every machine field must match predictions.jsonl verbatim.
    prediction_rows = {
        row["id"]: row
        for row in (
            json.loads(line)
            for line in (output / "predictions.jsonl").read_text().splitlines()
            if line
        )
    }
    for row_id, merged in by_id.items():
        for key, value in prediction_rows[row_id].items():
            assert merged[key] == value, f"merged.{key} diverges for {row_id}"
        assert merged["run_id"]
        assert merged["evaluation_config_sha256"]
    assert by_id["a"]["human_review"] == {
        "review_status": "not_in_scope",
        "annotation": None,
    }
    assert by_id["b"]["human_review"]["review_status"] == "unreviewed"
    assert by_id["b"]["passed"] is False

    # Canonical-name views mirror revision 0 byte-for-byte (jsonl) and carry
    # the snapshot wrapper with revision=0.
    assert (output / "evaluation_annotations.jsonl").read_bytes() == (
        output / "evaluation_annotations.r0.jsonl"
    ).read_bytes()
    assert (output / "labeled_evaluation_results.jsonl").read_bytes() == (
        output / "labeled_evaluation_results.r0.jsonl"
    ).read_bytes()
    snapshot = json.loads((output / "evaluation_annotations.json").read_text())
    assert snapshot["revision"] == 0
    assert snapshot["review_scope"] == "machine_failed"
    assert snapshot["total"] == 1
    assert snapshot["reviewed"] == 0
    assert snapshot["in_progress"] == 0
    assert snapshot["unreviewed"] == 1

    # report.json does not register revision-suffixed annotation objects.
    report = json.loads((output / "report.json").read_text())
    assert not any(
        "annotation" in name or "labeled" in name for name in report["artifacts"]
    )

    # Re-running (resume) reproduces byte-identical revision-0 objects.
    first = (output / "evaluation_annotations.r0.jsonl").read_bytes()
    evaluation_module.evaluate_inference(**evaluation_inputs)
    assert (output / "evaluation_annotations.r0.jsonl").read_bytes() == first


def test_invalid_report_writes_no_annotation_products(
    evaluation_module, evaluation_inputs, monkeypatch
):
    # A rubric whose reference_path cannot resolve keeps inference successful
    # (valid=True) but forces evaluation_status="invalid"; annotation
    # products must only initialize for validated reports.
    monkeypatch.setattr(
        evaluation_module,
        "_call_api",
        Mock(return_value=({"choices": [{"message": {"content": "hello"}}]}, 0.1)),
    )
    evaluation_inputs["evaluation_config_json"] = json.dumps(
        {
            "mode": "agent_rubric",
            "rubrics": [
                {
                    "name": "verdict",
                    "criterion": "verdict equals",
                    "weight": 1,
                    "required": True,
                    "evaluator": {
                        "type": "field_equals",
                        "reference_path": "verdict",
                        "prediction_path": "verdict",
                    },
                }
            ],
        }
    )
    result = evaluation_module.evaluate_inference(**evaluation_inputs)
    assert result["status"] == "succeeded"
    assert result["evaluation_status"] == "invalid"
    output = Path(evaluation_inputs["output_dir"])
    assert (output / "evaluation_report.html").exists()
    assert not (output / "evaluation_annotations.r0.jsonl").exists()
    assert not (output / "labeled_evaluation_results.r0.jsonl").exists()
    assert not (output / "evaluation_annotations.json").exists()


def test_resume_preserves_later_annotation_state(
    evaluation_module, evaluation_inputs, monkeypatch, tmp_path
):
    # The eval pod cannot read the Product Store commit state, so the guard
    # is intentionally file-based and conservative: any r{N>0} object
    # (committed or a failed-save leftover) disables re-initialization.
    # Phase 2 adds the commit-state-aware end-to-end coverage: a real
    # committed rN followed by resume, and an orphaned uncommitted rN.
    _stub_api(evaluation_module, monkeypatch)
    output = Path(evaluation_inputs["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    (output / "evaluation_annotations.r3.jsonl").write_text(
        '{"case_id": "a", "review_status": "reviewed"}\n'
    )
    (output / "labeled_evaluation_results.r3.jsonl").write_text("{}\n")
    (output / "evaluation_annotations.jsonl").write_text("SENTINEL-VIEW\n")
    (output / "evaluation_annotations.json").write_text("SENTINEL-SNAPSHOT\n")
    (output / "labeled_evaluation_results.jsonl").write_text("SENTINEL-LABELED\n")
    result = evaluation_module.evaluate_inference(**evaluation_inputs)
    assert result["status"] == "succeeded"
    assert (
        output / "evaluation_annotations.r3.jsonl"
    ).read_text() == '{"case_id": "a", "review_status": "reviewed"}\n'
    assert (output / "evaluation_annotations.jsonl").read_text() == "SENTINEL-VIEW\n"
    assert (output / "evaluation_annotations.json").read_text() == "SENTINEL-SNAPSHOT\n"
    assert (
        output / "labeled_evaluation_results.jsonl"
    ).read_text() == "SENTINEL-LABELED\n"
    assert not (output / "evaluation_annotations.r0.jsonl").exists()


def test_report_scope_review_scope_reaches_payload(
    evaluation_module, evaluation_inputs, monkeypatch
):
    _stub_api(evaluation_module, monkeypatch)
    evaluation_inputs["report_spec_json"] = json.dumps(
        {
            "template_id": "evaluation-basic-v1",
            "title": "Scoped review",
        }
    )
    result = evaluation_module.evaluate_inference(**evaluation_inputs)
    assert result["warnings"] == []
    output = Path(evaluation_inputs["output_dir"])
    spec = json.loads((output / "resolved_report_spec.json").read_text())
    assert spec["review_scope"] == "machine_failed"
    payload = _report_data((output / "evaluation_report.html").read_text())
    assert payload["review_scope"] == "machine_failed"


def test_report_data_marks_invalid_status_for_locked_annotation(
    evaluation_module, evaluation_inputs, monkeypatch
):
    _stub_api(evaluation_module, monkeypatch)
    evaluation_inputs["evaluation_config_json"] = json.dumps(
        {
            "mode": "agent_rubric",
            "rubrics": [
                {
                    "name": "verdict",
                    "criterion": "verdict equals",
                    "weight": 1,
                    "required": True,
                    "evaluator": {
                        "type": "field_equals",
                        "reference_path": "verdict",
                        "prediction_path": "verdict",
                    },
                }
            ],
        }
    )
    result = evaluation_module.evaluate_inference(**evaluation_inputs)
    assert result["evaluation_status"] == "invalid"
    html = (
        Path(evaluation_inputs["output_dir"]) / "evaluation_report.html"
    ).read_text()
    assert _report_data(html)["evaluation_status"] == "invalid"


def test_report_media_is_externalized_from_html(
    evaluation_module, evaluation_inputs, monkeypatch
):
    _media_eval_inputs(evaluation_inputs, b"any readable bytes")
    _stub_api(evaluation_module, monkeypatch, content="goodbye")
    result = evaluation_module.evaluate_inference(**evaluation_inputs)
    output = Path(evaluation_inputs["output_dir"])
    html = (output / "evaluation_report.html").read_text()
    media = _report_cases(output)[0]["media"]
    assert "base64" not in html
    assert media[0]["media_id"] == "00000000-000.png"
    assert media[0]["caption"] == "sample.png"
    assert (output / "evaluation_media" / media[0]["media_id"]).read_bytes() == (
        b"any readable bytes"
    )
    assert _report_data(html)["warnings"] == []
    assert result["warnings"] == []


def test_report_case_products_are_chunked_and_externalize_media(
    evaluation_module, tmp_path
):
    encoded = base64.b64encode(b"image bytes").decode("ascii")
    cases = [
        {
            "id": f"case-{index}",
            "media": (
                [
                    {
                        "url": f"data:image/png;base64,{encoded}",
                        "caption": "sample.png",
                    }
                ]
                if index == 0
                else []
            ),
        }
        for index in range(21)
    ]
    cases[1]["media"] = [
        {"url": "https://example.test/image.png", "caption": "remote.png"}
    ]

    evaluation_module._write_report_case_products(cases, tmp_path)

    manifest = json.loads((tmp_path / "evaluation_cases_manifest.json").read_text())
    assert manifest == {
        "schema_version": 1,
        "total": 21,
        "chunk_size": 20,
        "chunks": [
            {
                "name": "evaluation_cases/chunk-00000.json",
                "start": 0,
                "count": 20,
            },
            {
                "name": "evaluation_cases/chunk-00001.json",
                "start": 20,
                "count": 1,
            },
        ],
    }
    index = json.loads((tmp_path / "evaluation_cases_index.json").read_text())
    assert index["cases"][0]["media"] == [
        {"media_id": "00000000-000.png", "mime_type": "image/png"}
    ]
    assert index["cases"][20] == {
        "id": "case-20",
        "chunk": 1,
        "offset": 0,
        "media": [],
    }
    first_chunk = json.loads(
        (tmp_path / "evaluation_cases" / "chunk-00000.json").read_text()
    )
    assert first_chunk["items"][0]["media"] == [
        {
            "caption": "sample.png",
            "media_id": "00000000-000.png",
            "mime_type": "image/png",
        }
    ]
    assert "base64" not in json.dumps(first_chunk)
    assert first_chunk["items"][1]["media"] == [
        {"url": "https://example.test/image.png", "caption": "remote.png"}
    ]
    assert (
        tmp_path / "evaluation_media" / "00000000-000.png"
    ).read_bytes() == b"image bytes"


def test_report_media_missing_file_degrades_to_caption_placeholder(
    evaluation_module, evaluation_inputs, tmp_path
):
    # A media file that vanishes between inference input staging and report
    # rendering degrades to a caption placeholder instead of failing the run.
    row = {
        "id": "a",
        "passed": False,
        "reference": "hello",
        "prediction": "goodbye",
        "metrics": {},
        "details": {},
        "latency_seconds": 0.1,
        "error": None,
        "overall_score": 0.0,
        "rubric_results": [],
        "media": ["missing.png"],
    }
    output = tmp_path / "out"
    output.mkdir()
    warnings = evaluation_module._build_html(
        [row],
        {
            "dataset_path": evaluation_inputs["dataset_path"],
            "total": 1,
            "passed": 0,
            "failed": 1,
            "pass_rate": 0.0,
            "aggregate_metrics": {},
            "rubric_metrics": [],
        },
        Path(evaluation_inputs["dataset_path"]),
        {
            "user_prompt_field": "prompt",
            "reference_field": "gt",
            "media_field": "image",
        },
        output,
        {
            "template_id": "evaluation-media-v1",
            "template_version": "1.0.0",
            "title": "Inference evaluation report",
            "enabled_panels": ["rubric", "annotation", "raw_output", "media_compare"],
        },
        "validated",
        {},
        "run-test-1",
        "sha",
    )
    data = _report_data((output / "evaluation_report.html").read_text())
    assert _report_cases(output)[0]["media"] == [{"caption": "missing.png"}]
    assert any("could not be read" in warning for warning in warnings)
    assert data["warnings"] == warnings


def _media_eval_inputs(evaluation_inputs: dict, media_bytes: bytes) -> None:
    dataset = Path(evaluation_inputs["dataset_path"])
    (dataset.parent / "sample.png").write_bytes(media_bytes)
    row = json.loads(dataset.read_text())
    row["image"] = "sample.png"
    dataset.write_text(json.dumps(row) + "\n")
    evaluation_inputs["dataset_config_json"] = json.dumps(
        {
            "user_prompt_field": "prompt",
            "reference_field": "gt",
            "media_field": "image",
        }
    )


def test_report_generation_rejects_non_finite_numbers(evaluation_module, tmp_path):
    """NaN/Infinity must fail generation, not produce a blank report page.

    The browser's JSON.parse rejects NaN/Infinity literals, so embedding
    them would kill the page's only script and render an empty document.
    """
    output = tmp_path / "out"
    output.mkdir()
    spec = {
        "template_id": "evaluation-basic-v1",
        "template_version": "1.2.0",
        "title": "Inference evaluation report",
        "enabled_panels": ["rubric", "annotation"],
    }
    metrics = {
        "dataset_path": str(tmp_path / "cases.jsonl"),
        "total": 1,
        "passed": 0,
        "failed": 1,
        "pass_rate": 0.0,
        "aggregate_metrics": {},
        "rubric_metrics": {},
    }

    def build(score: float) -> None:
        evaluation_module._build_html(
            [
                {
                    "id": "b",
                    "passed": False,
                    "reference": "ref",
                    "prediction": "pred",
                    "overall_score": score,
                    "rubric_results": [
                        {
                            "name": "correct",
                            "passed": False,
                            "score": score,
                            "weight": 1,
                            "criterion": "c",
                            "evidence": [],
                            "failure_reason": "f",
                        }
                    ],
                    "metrics": {},
                    "details": "",
                    "latency_seconds": 0.1,
                    "error": None,
                }
            ],
            metrics,
            tmp_path / "cases.jsonl",
            {},
            output,
            spec,
            "validated",
            {},
            "run-test-1",
            "sha",
        )

    with pytest.raises(ValueError):
        build(float("nan"))
    with pytest.raises(ValueError):
        build(float("inf"))
    build(0.0)
    assert _report_cases(output)[0]["overall_score"] == 0.0


def test_report_payload_escapes_script_closing_sequence(
    evaluation_module, evaluation_inputs, monkeypatch
):
    _stub_api(
        evaluation_module, monkeypatch, content="</script><script>alert(1)</script>"
    )
    evaluation_module.evaluate_inference(**evaluation_inputs)
    html = (
        Path(evaluation_inputs["output_dir"]) / "evaluation_report.html"
    ).read_text()
    marker = '<script id="report-data" type="application/json">'
    start = html.index(marker)
    end = html.index("</script>", start)
    # No literal closing sequence may appear inside the data block, so the
    # payload can never terminate the JSON script element early.
    assert "</script>" not in html[start + len(marker) : end]
    # The hostile content survives the round-trip intact for the annotator.
    assert _report_cases(Path(evaluation_inputs["output_dir"]))[0]["prediction"] == (
        "</script><script>alert(1)</script>"
    )


def test_report_js_avoids_dangerous_dom_sinks(evaluation_module):
    js = evaluation_module._read_report_asset("evaluation_report.js")
    assert "global.EvaluationReport" in js
    assert "createHttpStorage" in js
    assert "function mount(container, options)" in js
    assert 'version: "1.0.0"' in js
    for sink in (
        "innerHTML",
        "insertAdjacentHTML",
        "document.write",
        "eval(",
        "new Function(",
    ):
        assert sink not in js


def test_report_css_is_scoped_to_library_container(evaluation_module):
    css = evaluation_module._read_report_asset("evaluation_report.css")
    assert ".evaluation-report button" in css
    assert "\nbody {" not in css
    assert "\nbutton {" not in css
    assert "\nimg {" not in css


def test_report_ui_source_modules_keep_their_responsibilities():
    source = MODULE_PATH.parent / "report_ui"
    annotation_store = (source / "annotation-store.js").read_text()
    renderer = (source / "renderer.js").read_text()
    public_api = (source / "index.js").read_text()

    assert "saveAnnotations" in annotation_store
    assert "localStorage" in annotation_store
    assert "document.createElement" not in annotation_store
    assert "document.createElement" in renderer
    assert "localStorage" not in renderer
    assert "global.fetch" not in renderer
    assert "function mount(container, options)" in public_api
    assert "beforeUnload" in public_api


_AUTOSAVE_JS_DRIVER = r"""
"use strict";
// Behavior test for the report UI library autosave pipeline. It runs the real
// library in a node vm with a minimal DOM/fetch/timer surface and
// drives it the way a user would: click, dispatch events, flush timers.
const fs = require("fs");
const vm = require("vm");
const assert = require("assert/strict");

const reportJs = fs.readFileSync(process.argv[2], "utf8");

function makePayload() {
  return {
    title: "t",
    template_id: "evaluation-basic-v1",
    template_version: "1.2.0",
    panels: ["rubric", "annotation"],
    evaluation_status: "validated",
    run_id: "run-1",
    evaluation_config_sha256: "sha",
    review_scope: "machine_failed",
    annotation_schema: {},
    dataset_path: "/d",
    summary: { total: 1, passed: 0, failed: 1, pass_rate: 0 },
    aggregate_metrics: {},
    rubric_metrics: {},
    warnings: [],
    cases: [
      {
        id: "c1",
        status: "failed",
        media: [],
        rubric_items: [],
        overall_score: 0,
        reference: "ref",
        prediction: "pred",
        detail: {},
        latency_seconds: 0.1,
        error: null,
        validation_errors: [],
      },
    ],
  };
}

async function boot(payload, initialResponders, storage, apiConfig) {
  const allElements = [];
  function makeElement(tag) {
    const listeners = {};
    const el = {
      tagName: String(tag).toUpperCase(),
      children: [],
      className: "",
      textContent: "",
      value: "",
      checked: false,
      parentNode: null,
      style: {},
      dataset: {},
      classList: {
        set: new Set(),
        add(c) { this.set.add(c); },
        remove(c) { this.set.delete(c); },
        toggle(c, force) {
          const want = force === undefined ? !this.set.has(c) : Boolean(force);
          if (want) this.set.add(c); else this.set.delete(c);
          return want;
        },
        contains(c) { return this.set.has(c); },
      },
      appendChild(child) {
        el.children.push(child);
        child.parentNode = el;
        return child;
      },
      setAttribute(name, value) { el[name] = String(value); },
      focus() { document.activeElement = el; },
      replaceChild(next, old) {
        const index = el.children.indexOf(old);
        if (index >= 0) el.children[index] = next;
        next.parentNode = el;
        old.parentNode = null;
        return old;
      },
      addEventListener(type, fn) {
        (listeners[type] = listeners[type] || []).push(fn);
      },
      dispatch(type, event) {
        (listeners[type] || []).slice().forEach((fn) => fn(event || {}));
      },
      scrollIntoView() {},
    };
    allElements.push(el);
    return el;
  }

  const byId = {
    "report-data": makeElement("script"),
    report: makeElement("main"),
  };
  byId["report-data"].textContent = JSON.stringify(payload);
  const document = {
    getElementById(id) { return byId[id] || makeElement("div"); },
    createElement(tag) { return makeElement(tag); },
    createTextNode(text) { return { textContent: String(text) }; },
  };

  const timers = new Map();
  let timerSeq = 1;
  const setTimeout = (fn, ms) => {
    const id = timerSeq;
    timerSeq += 1;
    timers.set(id, { id, fn });
    return id;
  };
  const clearTimeout = (id) => { timers.delete(id); };
  async function drain() {
    for (let i = 0; i < 50; i += 1) await Promise.resolve();
  }
  async function flushTimers() {
    for (let guard = 0; guard < 100 && timers.size > 0; guard += 1) {
      const entry = timers.values().next().value;
      timers.delete(entry.id);
      entry.fn();
      await drain();
    }
  }

  const fetchCalls = [];
  const responders = [...initialResponders];
  const respond = (fn) => { responders.push(fn); };
  const fetch = (url, opts) => {
    const call = {
      url,
      method: (opts && opts.method) || "GET",
      body: opts && opts.body ? JSON.parse(opts.body) : null,
    };
    fetchCalls.push(call);
    const fn = responders.shift();
    assert.ok(fn, "unexpected fetch: " + call.method + " " + url);
    return Promise.resolve().then(() => fn(call));
  };

  const kv = new Map();
  const localStorage = {
    getItem: (k) => (kv.has(k) ? kv.get(k) : null),
    setItem: (k, v) => { kv.set(k, String(v)); },
    removeItem: (k) => { kv.delete(k); },
  };

  const sandbox = {
    document,
    fetch,
    setTimeout,
    clearTimeout,
    localStorage,
    alert: () => {},
    console,
  };
  sandbox.window = sandbox;
  sandbox.addEventListener = () => {};
  sandbox.__EVAL_REPORT_API__ = apiConfig || {
    annotations: "annotations", exports: "exports/",
  };
  vm.createContext(sandbox);
  vm.runInContext(reportJs, sandbox, { filename: "report.js" });
  assert.equal(typeof sandbox.EvaluationReport.mount, "function");
  const mountOptions = {
    dataElement: byId["report-data"],
  };
  if (storage) mountOptions.storage = storage;
  sandbox.EvaluationReport.mount(byId.report, mountOptions);
  await drain();
  return { allElements, fetchCalls, respond, timers, kv, drain, flushTimers };
}

function findRadio(elements, name, value) {
  const radio = elements.find(
    (el) => el.type === "radio" && el.name === name && el.value === value);
  assert.ok(radio, "radio " + name + "=" + value + " rendered");
  return radio;
}

function findSaveState(elements) {
  return elements.find((el) => String(el.className).startsWith("save-state"));
}

async function scenarioInjectedStorage() {
  const storageCalls = [];
  const storage = {
    loadAnnotations: () => {
      storageCalls.push("load");
      return Promise.resolve({
        ok: true,
        status: 200,
        json: async () => ({
          revision: 0, records: [], reviewed: 0, in_progress: 0,
          unreviewed: 1, overall_status: "in_progress",
        }),
      });
    },
    saveAnnotations: () => {
      throw new Error("unexpected save");
    },
    exportUrl: (name) => "exports/" + name,
  };
  const ctx = await boot(makePayload(), [], storage);
  assert.deepEqual(storageCalls, ["load"]);
  assert.equal(ctx.fetchCalls.length, 0,
    "an injected storage adapter replaces the default HTTP adapter");
}

async function scenarioPagedSummaryFirstLoad() {
  const payload = makePayload();
  payload.cases = [];
  payload.case_delivery = "paged";
  payload.case_count = 1000;
  const pageItems = Array.from({ length: 20 }, (_, index) => ({
    id: "case-" + index,
    status: "failed",
    media: [],
    rubric_items: [],
    overall_score: 0,
    reference: "ref-" + index,
    prediction: "pred-" + index,
    detail: {},
    latency_seconds: 0.1,
    error: null,
    validation_errors: [],
    review_status: "unreviewed",
    human_annotation: null,
  }));
  const ctx = await boot(payload, [
    (call) => {
      assert.ok(call.url.startsWith("cases?limit=20"));
      return {
        ok: true, status: 200,
        json: async () => ({
          items: pageItems, next_cursor: "cursor-20",
          total: 1000, filtered_total: 1000,
        }),
      };
    },
    (call) => {
      assert.equal(call.url, "summary");
      return {
        ok: true, status: 200,
        json: async () => ({
          revision: 0, reviewed: 0, in_progress: 0,
          unreviewed: 1000, overall_status: "in_progress",
        }),
      };
    },
  ], null, {
    annotations: "annotations",
    annotation_summary: "summary",
    cases: "cases",
    exports: "exports/",
  });
  await ctx.drain();
  assert.equal(ctx.fetchCalls.length, 2);
  assert.ok(!ctx.fetchCalls.some((call) => call.url === "annotations"),
    "paged reports must not download full annotations on first load");
}

// D5 regression: a failed initial load must defer saving, never emit a PATCH
// with a null base_revision. Edits stay buffered; a successful retry
// submits them on top of the loaded revision.
async function scenarioLoadFailureThenRetry() {
  const ctx = await boot(makePayload(), [
    () => ({ ok: false, status: 500, json: async () => ({}) }),
  ]);
  const { allElements, fetchCalls, timers, kv } = ctx;
  assert.equal(fetchCalls.length, 1);
  assert.equal(fetchCalls[0].method, "GET");
  const retry = allElements.find(
    (el) => el.tagName === "BUTTON" && el.textContent === "Retry");
  assert.ok(retry, "retry button rendered after load failure");

  findRadio(allElements, "resolution-c1", "uncertain")
    .dispatch("change", {});
  await ctx.drain();
  assert.equal(fetchCalls.length, 1,
    "no request may leave the page while no baseline is loaded");
  assert.equal(timers.size, 0, "no save timer without a baseline");
  const buffered = JSON.parse(kv.get("evaluation-annotations:run-1:sha"));
  assert.equal(buffered.c1.annotation.decision, "needs_discussion",
    "the edit stays in the unconfirmed crash buffer");

  ctx.respond(() => ({
    ok: true,
    status: 200,
    json: async () => ({
      revision: 3, records: [], reviewed: 0, in_progress: 0,
      unreviewed: 1, overall_status: "in_progress",
    }),
  }));
  retry.dispatch("click", {});
  await ctx.drain();
  assert.equal(fetchCalls.length, 2);
  assert.equal(fetchCalls[1].method, "GET");
  assert.equal(timers.size, 1, "the buffered edit is queued once a baseline exists");

  ctx.respond(() => ({
    ok: true,
    status: 200,
    json: async () => ({
      revision: 4, reviewed: 0, in_progress: 1, unreviewed: 0,
      overall_status: "in_progress",
    }),
  }));
  await ctx.flushTimers();
  const patches = fetchCalls.filter((call) => call.method === "PATCH");
  assert.equal(patches.length, 1);
  assert.equal(patches[0].body.base_revision, 3);
  assert.ok(
    Number.isInteger(patches[0].body.base_revision) &&
      patches[0].body.base_revision >= 0,
    "base_revision must be a non-negative integer");
  assert.ok(patches[0].body.save_id.length > 0);
  assert.equal(patches[0].body.changes.length, 1);
  assert.equal(patches[0].body.changes[0].case_id, "c1");
  assert.equal(
    patches[0].body.changes[0].human_annotation.decision,
    "needs_discussion");
  assert.equal(
    patches[0].body.changes[0].human_annotation.resolution_code,
    "uncertain");
  const afterAck = JSON.parse(kv.get("evaluation-annotations:run-1:sha") || "{}");
  assert.ok(!afterAck.c1, "acknowledged edits leave the crash buffer");
}

// A genuine 422 stays a deterministic rejection: the body is not retried.
async function scenarioValidationRejection() {
  const ctx = await boot(makePayload(), [
    () => ({
      ok: true,
      status: 200,
      json: async () => ({
        revision: 0, records: [], reviewed: 0, in_progress: 0,
        unreviewed: 1, overall_status: "in_progress",
      }),
    }),
  ]);
  const { allElements, fetchCalls, timers } = ctx;
  await ctx.drain();
  assert.equal(fetchCalls.length, 1);

  allElements.filter((el) => el.className === 'primary').at(-1).dispatch('click');
  const missingResolution = allElements.filter(
    (el) => el.className === 'validation-summary').at(-1);
  assert.equal(missingResolution.hidden, false);
  assert.ok(missingResolution.textContent.includes('处理结论'));

  findRadio(allElements, "resolution-c1", "uncertain").dispatch("change", {});
  await ctx.drain();
  const verification = allElements.filter(
    (el) => el.tagName === 'TEXTAREA' && el['aria-invalid'] === 'true').at(-1);
  assert.ok(verification, 'missing verification field is marked inline');
  verification.value = '核查 GT';
  verification.dispatch('input');
  const summary = allElements.filter(
    (el) => el.className === 'validation-summary').at(-1);
  assert.equal(summary.hidden, true, 'filling the field clears the hint');
  assert.equal(verification['aria-invalid'], 'false');
  ctx.respond(() => ({
    ok: false,
    status: 422,
    json: async () => ({ detail: { message: "m", errors: ["bad record"] } }),
  }));
  await ctx.flushTimers();
  const patches = fetchCalls.filter((call) => call.method === "PATCH");
  assert.equal(patches.length, 1);
  assert.equal(patches[0].body.base_revision, 0);
  const saveState = findSaveState(allElements);
  assert.ok(saveState, "save-state element rendered");
  assert.ok(String(saveState.className).includes("rejected"),
    "a 422 marks the save rejected, got: " + saveState.className);
  assert.ok(String(saveState.textContent).includes("服务端拒绝"));
  assert.equal(timers.size, 0, "a rejected save never schedules a retry");
  await ctx.drain();
  assert.equal(fetchCalls.length, 2, "a rejected save never retries");
}

(async () => {
  await scenarioInjectedStorage();
  await scenarioPagedSummaryFirstLoad();
  await scenarioLoadFailureThenRetry();
  await scenarioValidationRejection();
  console.log("autosave behavior OK");
})().catch((error) => {
  console.error(error && error.stack ? error.stack : error);
  process.exit(1);
});
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node is unavailable")
def test_report_js_autosave_pipeline_behavior(evaluation_module, tmp_path):
    """Executable check of the autosave pipeline under node.

    Covers the load-failure path (no PATCH without a loaded baseline, edits
    survive the retry) and the 422 rejection path, driving the real
    embedded library instead of asserting on its source text.
    """
    driver = tmp_path / "autosave_driver.cjs"
    driver.write_text(_AUTOSAVE_JS_DRIVER, encoding="utf-8")
    report_js = tmp_path / "report.js"
    report_js.write_text(
        evaluation_module._read_report_asset("evaluation_report.js"),
        encoding="utf-8",
    )
    result = subprocess.run(
        ["node", str(driver), str(report_js)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, (
        f"node driver failed:\n{result.stdout}\n{result.stderr}"
    )
    assert "autosave behavior OK" in result.stdout


_CASE_SOURCE_JS_DRIVER = r"""
"use strict";
const fs = require("fs");
const vm = require("vm");
const assert = require("assert/strict");

const scheduled = [];
const idle = [];
let timerId = 0;
const sandbox = {
  setTimeout(fn, ms) {
    const entry = { id: ++timerId, fn, ms, cancelled: false };
    scheduled.push(entry);
    return entry.id;
  },
  clearTimeout(id) {
    const entry = scheduled.find((candidate) => candidate.id === id);
    if (entry) entry.cancelled = true;
  },
  requestIdleCallback(fn) {
    idle.push(fn);
    return idle.length;
  },
  cancelIdleCallback() {},
  console,
};
sandbox.globalThis = sandbox;
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[2], "utf8"), sandbox);
const createCaseSource =
  sandbox.__EVALUATION_REPORT_MODULES__.caseSource.createCaseSource;

function page(start, total) {
  const items = Array.from(
    { length: Math.min(20, total - start) },
    (_, offset) => ({
      id: "case-" + (start + offset),
      review_status: "unreviewed",
      human_annotation: null,
    }),
  );
  return {
    items,
    next_cursor: start + items.length < total ? String(start + items.length) : null,
    total,
    filtered_total: total,
  };
}

async function drain() {
  for (let index = 0; index < 30; index += 1) await Promise.resolve();
}

async function cacheScenario() {
  const calls = [];
  const storage = {
    loadCases(options) {
      const start = options.cursor ? Number(options.cursor) : 0;
      calls.push(start);
      return Promise.resolve({
        ok: true,
        status: 200,
        json: async () => page(start, 1000),
      });
    },
  };
  const store = { registerCases() {}, releaseCases() {}, badgeState() {} };
  const source = createCaseSource({
    data: { cases: [] }, global: sandbox, storage, store,
  });
  await drain();
  assert.equal(source.items.length, 20);
  let current = "case-0";
  for (let index = 1; index < 1000; index += 1) {
    current = await source.move(current, 1);
  }
  assert.equal(current, "case-999");
  assert.equal(source.items.length, 60, "only three pages remain cached");
  assert.equal(source.startOffset, 940);

  while (current !== "case-940") current = await source.move(current, -1);
  current = await source.move(current, -1);
  assert.equal(current, "case-939", "an evicted page reloads by cursor");
  assert.equal(source.items.length, 60);
  assert.equal(source.startOffset, 920);

  source.ensureAhead(source.items.length - 1);
  assert.equal(idle.length, 1, "prefetch is scheduled while idle");
  idle.shift()();
  await drain();
  assert.ok(calls.includes(980));
  source.destroy();
}

async function retryScenario() {
  let attempts = 0;
  const storage = {
    loadCases() {
      attempts += 1;
      if (attempts === 1) return Promise.resolve({ ok: false, status: 503 });
      return Promise.resolve({
        ok: true,
        status: 200,
        json: async () => page(0, 20),
      });
    },
  };
  const store = { registerCases() {}, releaseCases() {}, badgeState() {} };
  const source = createCaseSource({
    data: { cases: [] }, global: sandbox, storage, store,
  });
  await drain();
  const retry = scheduled.find(
    (entry) => !entry.cancelled && entry.ms === 1000,
  );
  assert.ok(retry, "a failed page schedules an exponential retry");
  retry.fn();
  await drain();
  assert.equal(attempts, 2);
  assert.equal(source.items.length, 20);
  source.destroy();
}

async function filterCacheScenario() {
  const calls = [];
  let finishOld;
  sandbox.AbortController = AbortController;
  const store = {
    revision: 1, registerCases() {}, releaseCases() {}, badgeState() {},
  };
  const storage = {
    loadCases(options) {
      calls.push(options);
      if (options.reviewStatus === 'in_progress') {
        return new Promise(resolve => { finishOld = resolve; });
      }
      return Promise.resolve({ok: true, status: 200,
        json: async () => ({...page(0, 20), revision: store.revision})});
    },
  };
  const source = createCaseSource({
    data: {cases: []}, global: sandbox, storage, store,
  });
  await drain();
  source.setReviewStatus('reviewed');
  await drain();
  assert.equal(calls.length, 2);
  source.setReviewStatus('all');
  assert.equal(source.items.length, 20, 'cached filter is restored immediately');
  assert.equal(calls.length, 2, 'switching back does not request the same page');
  store.revision = 2;
  source.setReviewStatus('reviewed');
  await drain();
  assert.equal(calls.length, 3, 'a new revision invalidates cached filters');
  source.setReviewStatus('in_progress');
  const oldRequest = calls[calls.length - 1];
  source.setReviewStatus('unreviewed');
  await drain();
  assert.equal(oldRequest.signal.aborted, true);
  finishOld({ok: true, status: 200, json: async () => ({
    ...page(980, 1000), revision: 2,
  })});
  await drain();
  assert.equal(source.items[0].id, 'case-0', 'late obsolete filter is ignored');
  source.destroy();
}

(async () => {
  await cacheScenario();
  await retryScenario();
  await filterCacheScenario();
  console.log("case source scale behavior OK");
})().catch((error) => {
  console.error(error && error.stack ? error.stack : error);
  process.exit(1);
});
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node is unavailable")
def test_report_case_source_bounds_cache_and_retries(tmp_path):
    driver = tmp_path / "case_source_driver.cjs"
    driver.write_text(_CASE_SOURCE_JS_DRIVER, encoding="utf-8")
    source = MODULE_PATH.parent / "report_ui" / "case-source.js"
    result = subprocess.run(
        ["node", str(driver), str(source)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, (
        f"node driver failed:\n{result.stdout}\n{result.stderr}"
    )
    assert "case source scale behavior OK" in result.stdout


@pytest.mark.skipif(shutil.which("node") is None, reason="node is unavailable")
def test_report_store_rejects_stale_page_annotations(tmp_path):
    driver = tmp_path / "revision_driver.cjs"
    driver.write_text(
        r"""
const fs = require('fs'), vm = require('vm'), assert = require('assert/strict');
const global = {
  localStorage: { getItem() { return null; }, setItem() {} },
  setTimeout, clearTimeout,
};
global.globalThis = global;
vm.createContext(global);
vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), global);
const createStore = global.__EVALUATION_REPORT_MODULES__.annotationStore
  .createAnnotationStore;
const store = createStore({
  global,
  data: { panels: ['annotation'], evaluation_status: 'validated', cases: [] },
  storage: {
    loadAnnotationSummary: async () => ({ok: true, json: async () => ({revision: 2})}),
    saveAnnotationChanges() { throw new Error('unexpected save'); },
  },
});
(async () => {
  store.load();
  for (let i = 0; i < 10; i++) await Promise.resolve();
  store.registerCases([{id: 'a', review_status: 'reviewed', human_annotation: {
    decision: 'evaluation_false_alarm', disposition: 'no_action', comment: 'saved',
  }}], 2);
  store.registerCases([
    {id: 'a', review_status: 'unreviewed', human_annotation: null},
  ], 1);
  assert.equal(store.getAnnotation('a').comment, 'saved');
  assert.equal(store.badgeState('a'), 'reviewed');
  store.destroy();
})().catch(error => { console.error(error); process.exitCode = 1; });
""",
        encoding="utf-8",
    )
    source = MODULE_PATH.parent / "report_ui" / "annotation-store.js"
    result = subprocess.run(
        ["node", str(driver), str(source)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(shutil.which("node") is None, reason="node is unavailable")
def test_report_prediction_parser_preserves_raw_output(tmp_path):
    driver = tmp_path / "prediction_driver.cjs"
    driver.write_text(
        r"""
const fs = require('fs'), vm = require('vm'), assert = require('assert/strict');
const sandbox = {};
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), sandbox);
const parse = sandbox.__EVALUATION_REPORT_MODULES__.renderer.parsePrediction;
const raw = '<think>reasoning</think> {"result":"pass","confidence":0.96}';
const parsed = parse(raw);
assert.equal(parsed.raw, raw);
assert.equal(parsed.reasoning, 'reasoning');
assert.equal(parsed.structured.result, 'pass');
assert.equal(parse('```json\n{"result":"fail"}\n```').structured.result, 'fail');
const literal = JSON.stringify({reason: '<think>literal</think>'});
assert.equal(parse(literal).structured.reason, '<think>literal</think>');
const invalid = '<think>reasoning</think> not valid JSON';
assert.equal(parse(invalid).raw, invalid);
assert.equal(parse(invalid).text, 'not valid JSON');
assert.equal(parse(invalid).structured, null);
assert.equal(parse('<think>unfinished').text, '<think>unfinished');
""",
        encoding="utf-8",
    )
    source = MODULE_PATH.parent / "report_ui" / "renderer.js"
    result = subprocess.run(
        ["node", str(driver), str(source)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("reviewed", [False, True])
def test_frozen_reward_scores_match_studio_init_and_saved_eval(
    reviewed,
    tmp_path,
    monkeypatch,
    evaluation_module,
    evaluation_inputs,
    inference_server,
    capsys,
):
    monkeypatch.syspath_prepend(str(MODULE_PATH.parent))
    monkeypatch.syspath_prepend(str(SKILL_ROOT.parent / "training-analysis/scripts"))
    evaluate_predictions = importlib.import_module("evaluate_predictions")
    frozen_reward = importlib.import_module("frozen_reward")

    inputs = ["alpha", "beta"]
    predictions = ["supports alpha", '{"items": [']
    script = """
def parse_record(row):
    return {"id": row["id"], "input": row["input"]}

def score_case(case, response):
    if response == "invalid numeric score":
        return float("nan")
    return 0.75 if case["input"] in response else 0.25

def studio_reward(completions, *, cases):
    return [score_case(parse_record(row), response)
            for row, response in zip(cases, completions, strict=True)]
"""
    files, _, _, _ = freeze_reward_files(
        RewardCandidate(
            candidate_directory="v1", judge_kind="code", requirements="Python"
        ),
        {
            **(
                {"case_review.json": '{"review":{"request_id":"r1"}}'}
                if reviewed
                else {}
            ),
            "task_prompt.md": "Summarize only the supplied feedback.",
            "rubric.json": json.dumps(
                {
                    "items": [{"criterion": "Reflects the supplied input"}],
                    "aggregation": "Give partial credit for supported claims.",
                }
            ),
            "reward.py": script,
            "calibration_review.json": json.dumps(
                [{"case_id": "a", "score": 0.75, "summary": "reviewed"}]
            ),
        },
    )
    if reviewed:
        with pytest.raises(ValueError, match="accept completions"):
            freeze_reward_files(
                RewardCandidate(
                    candidate_directory="legacy",
                    judge_kind="code",
                    requirements="Python",
                ),
                {
                    "case_review.json": "{}",
                    "task_prompt.md": files["task_prompt.md"],
                    "rubric.json": files["rubric.json"],
                    "reward.py": script.replace(
                        "def studio_reward(completions, *, cases):",
                        "def studio_reward(cases):",
                    ),
                },
            )
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    for name, content in files.items():
        (bundle / name).write_bytes(content.encode())
    binding = {
        "directory": "/bundle",
        "manifest_sha256": hashlib.sha256(files["manifest.json"].encode()).hexdigest(),
        "version_id": "v1",
    }
    cases = [
        {
            "id": str(i),
            "input": query,
            "messages": [
                {"role": "system", "content": "discard this draft prompt"},
                {"role": "user", "content": query},
                {"role": "assistant", "content": "hidden answer"},
            ],
        }
        for i, query in enumerate(inputs)
    ]
    studio = runpy.run_path(str(bundle / "studio_entry.py"))
    assert studio["studio_reward"]([], cases=[]) == []
    with pytest.raises(ValueError, match="finite scores"):
        studio["studio_reward"](["invalid numeric score"], cases=cases[:1])
    assert "scored_batch" not in capsys.readouterr().out
    train_scores = studio["studio_reward"](
        [[{"role": "assistant", "content": text}] for text in predictions],
        cases=cases,
        completion_ids=[[1], [2]],
        trainer_state=object(),
    )
    assert train_scores == [0.75, 0.25]
    log = capsys.readouterr().out
    assert f"manifest_sha256={binding['manifest_sha256']} scored_batch=2" in log
    assert int(log.split(" scoring_ns=")[1].strip()) >= 0

    load = frozen_reward.load_reward
    monkeypatch.setattr(
        frozen_reward, "load_reward", lambda reward, mount=tmp_path: load(reward, mount)
    )
    endpoint, state = inference_server
    state["replies"] = predictions.copy()
    source = Path(evaluation_inputs["dataset_path"])
    source.write_text("".join(json.dumps(row) + "\n" for row in cases))
    evaluation_inputs.update(
        endpoint=endpoint,
        workers=1,
        dataset_config_json='{"messages_field":"messages"}',
        evaluation_config_json='{"mode":"agent_rubric"}',
        frozen_reward=binding,
    )
    evaluation_module.evaluate_inference(**evaluation_inputs)
    out = Path(evaluation_inputs["output_dir"])
    init_rows = [
        json.loads(line)
        for line in (out / "predictions.jsonl").read_text().splitlines()
    ]
    assert [row["overall_score"] for row in init_rows] == train_scores
    assert all(
        request["messages"]
        == [
            {"role": "system", "content": files["task_prompt.md"]},
            {"role": "user", "content": query},
        ]
        for query, request in zip(inputs, state["requests"], strict=True)
    )
    digest = binding["manifest_sha256"]
    assert (
        json.loads((out / "run_manifest.json").read_text())["reward_manifest_sha256"]
        == digest
    )

    baseline_out = tmp_path / "prepare"
    state["replies"] = predictions.copy()
    summary = evaluation_module.evaluate_inference(
        **{
            **evaluation_inputs,
            "output_dir": str(baseline_out),
            "frozen_reward": None,
            "evaluation_config_json": json.dumps(
                {"mode": "baseline_predictions", "task_prompt": files["task_prompt.md"]}
            ),
        }
    )
    baseline_manifest = json.loads((baseline_out / "source_manifest.json").read_text())
    baseline_manifest["evaluations"][0]["path"] = "/prepare/predictions.jsonl"
    baseline_manifest["datasets"]["validation"]["path"] = "/" + source.name
    baseline_manifest["render_reports"] = False
    request_count = len(state["requests"])
    scored = evaluate_predictions.evaluate_batch(
        baseline_manifest,
        {},
        tmp_path / "unused.py",
        tmp_path / "rescored",
        str(uuid4()),
        tmp_path,
        frozen_reward=binding,
    )
    regraded = [
        json.loads(line)
        for line in (tmp_path / "rescored/steps/0/predictions.jsonl")
        .read_text()
        .splitlines()
    ]
    assert [row["prediction"] for row in regraded] == predictions
    assert [row["overall_score"] for row in regraded] == train_scores
    assert (
        scored["steps"][0]["metrics"]["source_sha256"] == summary["predictions_sha256"]
    )
    assert scored["reward_manifest_sha256"] == digest
    with monkeypatch.context() as guard:

        def missing(*args, **kwargs):
            raise FileNotFoundError("references.json")

        guard.setattr(evaluate_predictions, "stable_case", missing)
        with pytest.raises(ValueError, match="required file"):
            evaluate_predictions.evaluate_batch(
                baseline_manifest,
                {},
                tmp_path / "unused.py",
                tmp_path / "missing",
                str(uuid4()),
                tmp_path,
                frozen_reward=binding,
            )
        guard.setattr(evaluate_predictions, "records", lambda _: iter(()))
        with pytest.raises(ValueError, match="no usable scores"):
            evaluate_predictions.evaluate_batch(
                baseline_manifest,
                {},
                tmp_path / "unused.py",
                tmp_path / "empty",
                str(uuid4()),
                tmp_path,
                frozen_reward=binding,
            )
    assert scored["steps"][0]["metrics"]["request_count"] == 0
    assert len(state["requests"]) == request_count

    saved = tmp_path / "eval_step_1.jsonl"
    saved.write_text(
        "".join(
            json.dumps({**row, "response": reply}) + "\n"
            for row, reply in zip(cases, predictions, strict=True)
        )
    )
    manifest = {
        "evaluations": [
            {
                "step": 1,
                "path": "/" + saved.name,
                "sha256": hashlib.sha256(saved.read_bytes()).hexdigest(),
            }
        ],
        "render_reports": False,
    }
    batch = evaluate_predictions.evaluate_batch(
        manifest,
        {},
        tmp_path / "unused.py",
        tmp_path / "eval",
        str(uuid4()),
        tmp_path,
        frozen_reward=binding,
    )
    assert batch["reward_manifest_sha256"] == digest
    eval_rows = [
        json.loads(line)
        for line in (tmp_path / "eval/steps/1/predictions.jsonl")
        .read_text()
        .splitlines()
    ]
    assert [row["overall_score"] for row in eval_rows] == train_scores
    (bundle / "reward.py").write_text("# changed after approval")
    with pytest.raises(ValueError, match="digest changed"):
        runpy.run_path(str(bundle / "studio_entry.py"))
    with pytest.raises(ValueError, match="digest changed"):
        evaluation_module.evaluate_inference(**evaluation_inputs)
    with pytest.raises(ValueError, match="digest changed"):
        evaluate_predictions.evaluate_batch(
            manifest,
            {},
            tmp_path / "unused.py",
            tmp_path / "eval",
            str(uuid4()),
            tmp_path,
            frozen_reward=binding,
        )


@pytest.mark.parametrize("label_field", ["gt", "category"])
def test_frozen_eval_preformatted_user_input_and_gt(
    tmp_path,
    monkeypatch,
    evaluation_module,
    evaluation_inputs,
    inference_server,
    label_field,
):
    monkeypatch.syspath_prepend(str(MODULE_PATH.parent))
    monkeypatch.syspath_prepend(str(SKILL_ROOT.parent / "training-analysis/scripts"))
    frozen = importlib.import_module("frozen_reward")
    script = """
def parse_record(row):
    return {"answer": row["answer"]}
def score_case(case, response):
    return float(case["answer"] == response)
def studio_reward(completions, *, cases):
    return [score_case(row, text) for row, text in zip(cases, completions)]
"""
    prompt = "Answer with one category."
    files, *_ = freeze_reward_files(
        RewardCandidate(
            candidate_directory="v1", judge_kind="code", requirements="Python"
        ),
        {
            "task_prompt.md": prompt,
            "rubric.json": json.dumps(
                {"items": [{"criterion": "Class"}], "aggregation": "exact"}
            ),
            "reward.py": script,
            "calibration_review.json": json.dumps(
                [{"case_id": "a", "score": 1, "summary": "ok"}]
            ),
        },
    )
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    for name, content in files.items():
        (bundle / name).write_text(content)
    binding = {
        "directory": "/bundle",
        "manifest_sha256": hashlib.sha256(files["manifest.json"].encode()).hexdigest(),
        "version_id": "v1",
    }
    load = frozen.load_reward
    monkeypatch.setattr(frozen, "load_reward", lambda value: load(value, tmp_path))
    endpoint, state = inference_server
    rows = [
        {"id": "a", "user_prompt": prompt + "\nFruit?", label_field: "pear"},
        {"id": "b", "user_prompt": "Color?", label_field: "red"},
        {
            "id": "c",
            "user_prompt": "要求：" + prompt + "\nShape?",
            label_field: "circle",
        },
    ]
    source = Path(evaluation_inputs["dataset_path"])
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    state["replies"] = ["pear", "red", "circle"]
    evaluation_inputs.update(
        endpoint=endpoint,
        workers=1,
        dataset_config_json=json.dumps(
            {"user_prompt_field": "user_prompt", "reference_field": label_field}
        ),
        evaluation_config_json='{"mode":"agent_rubric"}',
        frozen_reward=binding,
    )
    evaluation_module.evaluate_inference(**evaluation_inputs)
    assert len(state["requests"]) == 3
    for request, row in zip(state["requests"], rows, strict=True):
        assert json.dumps(request["messages"]).count(prompt) == 1
        assert row[label_field] not in json.dumps(request["messages"])
    result = Path(evaluation_inputs["output_dir"]) / "predictions.jsonl"
    assert [
        json.loads(line)["overall_score"] for line in result.read_text().splitlines()
    ] == [1, 1, 1]


@pytest.mark.parametrize("bug", ["none", "sort", "first", "block", "length", "flat"])
def test_rule_reward_self_check_uses_paired_oracle(bug):
    from pyromind_common.platform.rule_reward import check_rule_reward as check

    class Rule:
        @staticmethod
        def score_case(case, text):
            return {"overall_score": float(case["gt"] == text)}

        def studio_reward(self, completions, cases):
            scores = []
            for completion, case in zip(completions, cases, strict=True):
                text = (
                    completion
                    if isinstance(completion, str)
                    else completion[0]["content"]
                )
                if isinstance(text, list):
                    text = "" if bug == "block" else text[0]["text"]
                scores.append(
                    self.score_case(cases[0] if bug == "first" else case, text)[
                        "overall_score"
                    ]
                )
            if bug == "sort":
                return sorted(scores, reverse=True)
            return scores[:-1] if bug == "length" else scores

    labels = [{"gt": "a"}, {"gt": "b"}, {"gt": "b"}, {"gt": "c"}]
    texts = ["a", "b", "a", "b"]  # shifted scores [0,1,0,0], not a reversal
    if bug == "none":
        check(Rule(), texts, labels)
    else:
        with pytest.raises(ValueError):
            check(Rule(), [""] * len(labels) if bug == "flat" else texts, labels)


def test_reward_batch_with_repeated_labels_and_mixed_messages():
    from pyromind_common.platform.rule_reward import check_rule_reward

    class Rule:
        @staticmethod
        def score_case(case, text):
            return float(text == case["gt"])

        def studio_reward(self, completions, cases):
            def text(c):
                if isinstance(c, str):
                    return c
                content = c[0]["content"]
                return content if isinstance(content, str) else content[0]["text"]

            return [
                self.score_case(case, text(c))
                for c, case in zip(completions, cases, strict=True)
            ]

    answers = [
        "a",
        "",
        [{"role": "assistant", "content": "b"}],
        [{"role": "assistant", "content": [{"type": "text", "text": ""}]}],
        "?",
    ]
    labels = [{"gt": v} for v in "aabba"]
    check_rule_reward(Rule(), answers, labels)
    with pytest.raises(ValueError, match="Inconclusive"):
        check_rule_reward(Rule(), answers, [{"gt": "a"}] * 5)
    for invalid in (
        [{"role": "user", "content": "a"}],
        [{"role": "assistant", "content": [{"type": "text", "text": "a"}] * 2}],
        [{"role": "assistant", "content": [{"type": "image", "text": "a"}]}],
    ):
        with pytest.raises(ValueError, match="assistant"):
            check_rule_reward(Rule(), [invalid, "a"], [labels[0], labels[2]])


def test_rule_reward_checks_standalone_entry_against_independent_oracle():
    from pyromind_common.platform.rule_reward import check_rule_reward

    def per_case(case, text):
        return float(case["gt"] == text)

    def entry(completions, *, ground_truth):
        values = []
        for item, gt in zip(completions, ground_truth, strict=True):
            if isinstance(item, list):
                item = item[0]["content"]
            if isinstance(item, list):
                item = item[0]["text"]
            values.append(float(item == gt))
        return values

    texts = ["A", "A"]
    labels = [{"gt": "A"}, {"gt": "B"}]
    check_rule_reward(entry, texts, labels, score_case=per_case)
    with pytest.raises(ValueError, match="score_case="):
        check_rule_reward(entry, texts, labels)
    with pytest.raises(ValueError, match="cases with gt"):
        check_rule_reward(entry, texts, [{}, {}], score_case=per_case)

    def wrong(completions, *, ground_truth):
        return entry(completions, ground_truth=ground_truth[::-1])

    with pytest.raises(ValueError, match="expected"):
        check_rule_reward(wrong, texts, labels, score_case=per_case)


def test_numbered_xyxy_source_is_standalone_and_uses_descending_iou(tmp_path):
    from pyromind_common.platform.rule_reward import (
        check_rule_reward,
        numbered_xyxy_reward_source,
    )

    source = numbered_xyxy_reward_source(
        ["A", "B"], no_defect="none", iou_threshold=0.5
    )
    assert "pyromind_common" not in source
    path = tmp_path / "reward.py"
    path.write_text(source)
    spec = importlib.util.spec_from_file_location("reward_test", path)
    assert spec and spec.loader
    rule = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rule)
    a = "0. A xyxy=[0.00, 0, 10, 10]"
    b = a.replace("A", "B")
    half = "0. A xyxy=[0, 0, 5, 10]"
    miss = "0. A xyxy=[0, 0, 4, 10]"
    labels = [{"gt": a}, {"gt": b}]
    check_rule_reward(rule, [a, a], labels)
    check_rule_reward(rule.business_reward, [a, a], labels, score_case=rule.score_case)
    assert rule.business_reward([a, a, half, miss, "none"], gt=[a, b, a, a, a]) == [
        1,
        0,
        1,
        0,
        0,
    ]
    duplicate = a + "\n" + a.replace("0.", "1.", 1)
    result = rule.score_case(labels[0], duplicate)
    assert (result["tp"], result["fp"], result["fn"]) == (1, 1, 0)
    # The exact pair must win even though a maximum-cardinality matching
    # can take both half-overlapping edges.
    target = a + "\n1. A xyxy=[0, 0, 5, 10]"
    pred = "0. A xyxy=[5, 0, 10, 10]\n1. A xyxy=[0, 0, 10, 10]"
    assert rule.score_case({"gt": target}, pred)["tp"] == 1
    result = rule.score_case(labels[0], "invalid\ninvalid")
    assert result["format_error_samples"] == 1 and result["format_error_lines"] == 2
    with pytest.raises(ValueError, match="Invalid reference"):
        rule.score_case({"gt": "invalid"}, a)
    with pytest.raises(ValueError, match="Conflicting"):
        rule.business_reward([a], gt=[b], ground_truth=[a])
    with pytest.raises(ValueError):
        rule.business_reward([a], gt=[])
    for cutoff in (0, 1.1, float("nan"), True):
        with pytest.raises(ValueError):
            numbered_xyxy_reward_source(["A"], no_defect="none", iou_threshold=cutoff)
