import hashlib
import json
import subprocess
import sys
import urllib.error
from io import BytesIO
from threading import Barrier
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest
from pyromind_sdk.client.base import PyroMindAPIError
from pyromind_sdk.client.evaluation import EvaluationClient
from pyromind_sdk.token import TokenError
from requests.exceptions import SSLError

from harness_adapter import checkpoint_merge
from harness_adapter.pi_adapter.report_browser import copy_report_assets
from pyromind_common.platform.checkpoint_graph import (
    CheckpointProducer,
    checkpoint_producer,
)
from pyromind_common.platform.evaluation_assets import COPY_EVALUATION_ASSETS
from pyromind_common.platform.evaluation_html import (
    InvalidEvaluationHtml,
    render_evaluation,
    validate_evaluation_html,
)
from pyromind_common.platform.evaluation_jobs import (
    CheckpointEvalRequest,
    CheckpointEvaluation,
    InvalidEvaluationScript,
    can_repair_evaluation,
    check_evaluation_routes,
    executable_evaluation_script,
    matches_evaluation_retry,
    rank_checkpoint_reports,
    report_layout,
    report_media_paths,
    restore_default_atif_manifest,
    sample_ids_digest,
    source_sample_evidence,
    source_sample_examples,
    source_sample_identity,
    stage_report_assets,
    validate_evaluation_sample_data,
    verified_run_identity,
    write_receipt,
)
from pyromind_common.platform.frozen_checkpoint import (
    frozen_checkpoint_script,
    previous_length_worker,
    previous_thinking_worker,
)
from pyromind_runtime.application.checkpoint_ready import (
    CheckpointMergeFailed,
    prepare_full_checkpoint_for_inference,
    record_missing_checkpoints,
    refresh_watch,
)
from pyromind_runtime.application.checkpoint_summary import (
    checkpoint_comparison_error,
    comparison_evidence,
    deliver_checkpoint_comparison,
    load_checkpoint_baseline,
    verified_comparison_inputs,
)
from pyromind_runtime.application.preparation_baseline import import_sdk_baseline
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.infrastructure.sqlite_checkpoint_evaluations import (
    CheckpointEvaluations,
)
from pyromind_runtime.ports.storage import (
    EvaluationStorageAuthenticationError,
    EvaluationStorageMissingError,
    EvaluationStorageUnavailableError,
)


class Storage(dict[str, bytes]):
    def read(self, path: str) -> bytes:
        if path not in self:
            raise EvaluationStorageMissingError(path)
        return self[path]

    def write(self, path: str, payload: bytes) -> None:
        self[path] = payload

    def list(self, prefix: str) -> set[str]:
        return {
            key[len(prefix) + 1 :].split("/", 1)[0]
            for key in self
            if key.startswith(prefix + "/")
        }


@pytest.fixture
def environment(tmp_path):
    request = CheckpointEvalRequest(
        recipe="pcb",
        training_run="train1",
        node_id="eval1",
        step=1,
        rubric="box IoU",
        checkpoint="/workspace/ck-1",
        model_path="/workspace/merged-1",
        gpu_product="Test GPU",
        sample_data="/workspace/data/valid.jsonl",
        layout="pcb",
    )
    storage = Storage()

    def create(request):
        return CheckpointEvaluation(
            tmp_path,
            "test-account+route",
            request,
            storage=storage,
            conversation_id="test",
        )

    client = Mock()
    client.get_gpu_info.return_value = [SimpleNamespace(display_name="Test GPU")]
    client.evaluations.create_job.return_value = {"id": 31}
    client.evaluations.create_run.return_value = {"id": 8}
    return request, storage, create, client


@pytest.mark.parametrize(
    ("descriptor", "window"),
    [
        ({"generation": {"max_tokens": 8192}}, 16384),
        ({"max_tokens": 16384}, 24576),
        ({"generation": {"max_tokens": 2048}}, None),
    ],
)
def test_frozen_checkpoint_reserves_context_for_inputs(environment, descriptor, window):
    request, _, create, _ = environment
    sample = json.dumps({"dataset_path": request.sample_data, **descriptor})
    bound = CheckpointEvalRequest.model_validate(
        {
            **request.model_dump(),
            "sample_data": sample,
            "frozen_reward": {"directory": "/approved", "manifest_sha256": "a" * 64},
        }
    )
    for attempt in (1, 2):
        job = create(bound.model_copy(update={"attempt": attempt}))
        assert job.inference_params().get("max_model_len") == window
        assert job.request.sample_data == sample
        assert "max_model_len" not in job.request.model_dump()
    explicit = CheckpointEvalRequest(**bound.model_dump(), max_model_len=32768)
    assert create(explicit).inference_params()["max_model_len"] == 32768
    assert explicit.sample_data == sample


def test_optional_timing_lookup_skips_transport_retries_on_this_call_only(monkeypatch):
    from pyromind_sdk.client.studio import StudioClient

    from pyromind_common.platform.evaluation_timing import read_task_timings

    # Exercise the SDK's actual get_task and get wrappers without a network.
    client = Mock()
    studio = client.studio = object.__new__(StudioClient)
    studio.timeout = 30
    send = Mock(
        return_value={
            "success": True,
            "data": {
                "task_id": "7",
                "name": "eval",
                "status": "Succeeded",
                "user_id": "u",
                "started_at": "2026-01-01T00:00:00Z",
                "finished_at": "2026-01-01T00:00:31Z",
            },
        }
    )
    timeouts = []

    def request(self, *args, **kwargs):
        timeouts.append(self.timeout)
        return send(*args, **kwargs)

    monkeypatch.setattr(StudioClient, "_request", request)
    run = {"id": 4, "task_id": "7", "user_id": "u"}
    assert read_task_timings(client, {"run_id": 4, "task_id": 7}, run) == {
        "task": 31000
    }
    assert send.call_count == 1 and send.call_args.kwargs.get("retry") is False
    assert timeouts == [2]
    assert studio.timeout == 30
    studio.get_task("7")
    assert send.call_count == 2 and "retry" not in send.call_args.kwargs
    assert timeouts == [2, 30]


def test_timing_probe_owns_its_transport_and_skips_work_at_capacity(monkeypatch):
    from threading import BoundedSemaphore, Event

    from pyromind_sdk.client.studio import StudioClient

    from pyromind_common.platform import evaluation_timing

    started, release = Event(), Event()
    original = SimpleNamespace(
        api_key="test-key",
        exchange_base_url="https://portal.test/api/v1",
        cluster="test",
    )
    client = Mock(studio=original)
    receipt = {"run_id": 4, "task_id": 7, "platform_user_id": "u"}
    run = {"id": 4, "task_id": "7", "user_id": "u"}
    observed = []

    def request(self, method, endpoint, **kwargs):
        observed.append(
            (
                method,
                endpoint,
                self.timeout,
                kwargs.get("retry"),
                self.api_key,
                self.exchange_base_url,
                self.cluster,
            )
        )
        started.set()
        assert release.wait(3)
        return {
            "success": True,
            "data": {
                "task_id": "7",
                "status": "Succeeded",
                "user_id": "u",
                "name": "eval",
                "started_at": "2026-01-01T00:00:00Z",
                "finished_at": "2026-01-01T00:00:31Z",
            },
        }

    monkeypatch.setattr(StudioClient, "_request", request)
    monkeypatch.setattr(evaluation_timing, "_TIMING_SLOTS", BoundedSemaphore(1))
    submit = evaluation_timing.start_task_timings
    for key in ("api_key", "exchange_base_url", "cluster"):
        missing = SimpleNamespace(**{**vars(original), key: ""})
        assert submit(Mock(studio=missing), receipt, run) is None
    first = submit(client, receipt, run)
    try:
        assert started.wait(3)
        assert submit(client, receipt, run) is None
    finally:
        release.set()
    assert first is not None
    assert first.result(timeout=3) == {"task": 31000}
    assert observed == [
        (
            "GET",
            "/studio/tasks/7",
            2,
            False,
            "test-key",
            original.exchange_base_url,
            "test",
        )
    ]
    other = submit(client, receipt, {**run, "user_id": "other"})
    assert other is not None and other.result(timeout=3) == {}
    assert len(observed) == 1


def test_request_counts_ignore_broken_or_untrusted_counters():
    from pyromind_common.platform.evaluation_jobs import evaluation_request_counts

    good = {"samples": 20, "retried_samples": 1, "retries": 3, "rate_limited": 2}
    assert evaluation_request_counts({**good, "secret": 4}, 20) == good
    assert evaluation_request_counts(good, 21) == {}
    for bad in (
        None,
        [],
        {},
        {"retries": True},
        {"retries": 0},
        {"rate_limited": -1},
        {"samples": 0},
        {"retried_samples": 3_000_000},
        {"retried_samples": 0},
        {"rate_limited": 4},
        {"retries": 11},
    ):
        assert not evaluation_request_counts(
            {**good, **bad} if bad and isinstance(bad, dict) else bad
        )


def test_eval_platform_timings_use_only_the_current_runs_completed_nodes():
    from pyromind_sdk.client.models import TrainingTaskResponse

    from pyromind_common.platform.evaluation_timing import read_task_timings

    def stamp(seconds):
        return f"2026-01-01T00:00:{seconds:02}Z"

    def node(code, start, end):
        return {
            "node_id": int(code),
            "task_id": 77,
            "node_code": code,
            "node_name": "untrusted text",
            "status": "Succeeded",
            "started_at": stamp(start),
            "finished_at": stamp(end),
        }

    payload = dict(
        task_id="77",
        name="private",
        user_id="u",
        status="Succeeded",
        created_at=stamp(1),
        started_at=stamp(2),
        finished_at=stamp(34),
        nodes=[node("18", 3, 18), node("10", 22, 32)],
    )
    receipt = {
        "run_id": 12,
        "task_id": 77,
        "platform_user_id": "u",
        "submitted_at": 1767225600.0,
        "execution_timings_ms": {"completion_observed": 37812},
    }
    run = {"id": 12, "task_id": 77, "user_id": "u"}
    client = Mock()
    client.studio.timeout = 30
    client.studio.get_task.return_value = TrainingTaskResponse.model_validate(payload)
    assert read_task_timings(client, receipt, run) == {
        "task": 32000,
        "created_to_start": 1000,
        "start_to_node_18": 1000,
        "node_18": 15000,
        "node_10": 10000,
        "node_18_to_10": 4000,
        "node_10_to_finish": 2000,
        "finish_to_observed": 3812,
    }
    assert client.studio.timeout == 30
    client.studio.get_task.assert_called_once_with("77")
    for change in (
        {"id": 9},
        {"task_id": "../foreign"},
        {"task_id": 78},
        {"user_id": "foreign"},
    ):
        assert read_task_timings(client, receipt, {**run, **change}) == {}
    client.studio.get_task.assert_called_once()
    for change in (
        {"task_id": "1"},
        {"status": "Running"},
        {"user_id": "foreign"},
        {"started_at": stamp(46)},
    ):
        client.studio.get_task.return_value = TrainingTaskResponse(
            **{**payload, **change}
        )
        assert read_task_timings(client, receipt, run) == {}
    for nodes in ([node("18", 5, 4)], [node("18", 1, 31)], [node("18", 3, 22)] * 2, []):
        client.studio.get_task.return_value = TrainingTaskResponse(
            **{**payload, "nodes": nodes}
        )
        assert read_task_timings(client, receipt, run) == {
            "task": 32000,
            "created_to_start": 1000,
            "finish_to_observed": 3812,
        }
    for created in (None, stamp(5), stamp(1).removesuffix("Z")):
        client.studio.get_task.return_value = TrainingTaskResponse(
            **{**payload, "created_at": created, "nodes": [node("10", 20, 34)]}
        )
        assert read_task_timings(client, receipt, run) == {
            "task": 32000,
            "node_10": 14000,
            "node_10_to_finish": 0,
            "finish_to_observed": 3812,
        }
    client.studio.get_task.return_value = TrainingTaskResponse(
        **{**payload, "nodes": [node("18", 3, 23), node("10", 22, 32)]}
    )
    assert "node_18_to_10" not in read_task_timings(client, receipt, run)
    client.studio.get_task.side_effect = PyroMindAPIError("private", status_code=403)
    assert read_task_timings(client, receipt, run) == {}


def test_worker_envelope_rejects_clock_skew_and_preserves_first_observation():
    from pyromind_common.platform.evaluation_jobs import (
        _observe_run_time,
        _worker_envelope,
    )

    receipt = {"submitted_at": 100}
    with patch("time.time", return_value=116):
        _observe_run_time(receipt, "first_running_observed")
    with patch("time.time", return_value=140):
        _observe_run_time(receipt, "first_running_observed")
        _observe_run_time(receipt, "completion_observed")
    assert receipt["execution_timings_ms"] == {
        "first_running_observed": 16000,
        "completion_observed": 40000,
    }
    timings = {"total": 15000}
    assert _worker_envelope(receipt, {"worker_started_at_ms": 122000}, timings) == {
        "submit_to_worker": 22000,
        "worker_end_to_completion_observed": 3000,
    }
    for invalid in (-1, True, 99999, 126000, "120000", None):
        assert (
            _worker_envelope(receipt, {"worker_started_at_ms": invalid}, timings) == {}
        )
    assert not _worker_envelope({}, {}, {})


def test_script_scope_and_submission_recovery(environment):
    request, storage, create, client = environment
    work = create(request)
    sdk = object.__new__(EvaluationClient)
    sdk.post = Mock(return_value={"data": {"id": 31}})
    client.evaluations.create_job.side_effect = sdk.create_job
    assert not work.restore_script()
    state = work.submit(client, "print('score')")
    assert state["job_id"] == 31
    assert set(state["submission_timings_ms"]) == {
        "script_binding",
        "gpu_check",
        "input_binding",
        "placeholder_browser",
        "placeholder_write",
        "create_job",
        "create_run",
    }
    assert all(
        type(v) is int and v >= 0 for v in state["submission_timings_ms"].values()
    )
    assert state["run_id"] == 8 and state["workflow_id"] is None
    assert work.submit(client, None) == state
    client.evaluations.create_run.assert_called_once()
    assert sdk.post.call_args.args == ("/evaluations/jobs",)
    job = sdk.post.call_args.kwargs["json_data"]
    assert job["script_source"] == "custom"
    assert job["out_id"] == state["out_id"]
    removed_fields = {
        "script_id",
        "render_script_name",
        "render_script",
        "output_path",
        "atif_output_path",
        "project_id",
        "write_mode",
    }
    assert removed_fields.isdisjoint(job)
    assert storage[state["placeholder_report_path"]] == job["html_template"].encode()
    assert "report_path" not in state
    second = create(
        request.model_copy(
            update={
                "checkpoint": "/workspace/ck-2",
                "model_path": "/workspace/merged-2",
            }
        )
    )
    second.script.unlink()
    second_state = second.submit(client, None)
    assert second_state["out_id"] != state["out_id"]
    assert sdk.post.call_args.kwargs["json_data"]["script_content"] == "print('score')"


def test_prepare_baseline_has_a_runtime_address_without_a_training_plan(environment):
    request, _, _, _ = environment
    input_data = request.model_dump(exclude={"training_run", "node_id", "step"})
    baseline = CheckpointEvalRequest.model_validate({**input_data, "kind": "baseline"})
    assert (baseline.training_run, baseline.node_id) == ("baseline", "init-baseline")
    with pytest.raises(ValueError, match="training_run"):
        CheckpointEvalRequest.model_validate({**input_data, "kind": "checkpoint"})


def test_only_local_baseline_can_use_its_checkpoint_as_the_model(environment):
    request, _, _, _ = environment
    inputs = request.model_dump(exclude={"model_path"})
    baseline = CheckpointEvalRequest.model_validate({**inputs, "kind": "baseline"})
    assert baseline.model_path == baseline.checkpoint
    with pytest.raises(ValueError, match="model_path"):
        CheckpointEvalRequest.model_validate(inputs)
    with pytest.raises(ValueError, match="bound /workspace"):
        CheckpointEvalRequest.model_validate(
            {**inputs, "kind": "baseline", "checkpoint": "/workspace/../elsewhere"}
        )


@pytest.mark.parametrize("format", ["path", "serialized", "object", "inline", "jsonl"])
def test_generated_script_reads_samples_from_the_runner_config(tmp_path, format):
    path = tmp_path / "val.jsonl"
    rows = [{"id": "one"}, {"id": "two"}]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    envelope = {
        "dataset": {"path": str(path), "records": 2},
        "examples": [{"id": "example-only"}],
    }
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "sample_data": {
                    "path": str(path),
                    "serialized": json.dumps(envelope),
                    "object": envelope,
                    "inline": json.dumps(rows),
                    "jsonl": path.read_text(),
                }[format],
                "openai_endpoint": "http://inference.test:3000/v1/",
                "extra_params": {
                    "inference_mode": "local",
                    "checkpoint_step": 18,
                    "checkpoint_path": "/workspace/train/checkpoint-18",
                    "model_path": "/workspace/train/checkpoint-18/merged-model",
                },
            }
        )
    )
    source = executable_evaluation_script(
        '"""Scoring recipe."""\nfrom __future__ import annotations\n'
        f"config = echomind_read_runner_config({str(config)!r})\n"
        "samples = echomind_load_samples(config['sample_data'])\n"
        "endpoint = echomind_openai_endpoint(config)\n"
        "request, controls = echomind_split_generation({"
        "'temperature': 0, 'max_tokens': 1024, 'limit': 0, "
        "'max_retries': 3, 'timeout_seconds': 240, 'workers': 2})\n",
        require_sample_loader=True,
    )
    namespace = {}
    exec(source, namespace)
    assert namespace["samples"] == rows
    assert namespace["config"]["inference_mode"] == "local"
    assert namespace["config"]["checkpoint_step"] == 18
    assert namespace["config"]["checkpoint_path"] == "/workspace/train/checkpoint-18"
    assert namespace["config"]["model_path"] == (
        "/workspace/train/checkpoint-18/merged-model"
    )
    assert namespace["endpoint"] == "http://inference.test:3000/v1"
    assert namespace["request"] == {"temperature": 0, "max_tokens": 1024}
    assert namespace["controls"] == {
        "limit": 0,
        "max_retries": 3,
        "timeout_seconds": 240,
        "workers": 2,
    }
    extract = namespace["echomind_extract_json_object"]
    assert extract('<think>{"result":"pass"}</think>\n{"result":"defect"}') == {
        "result": "defect"
    }
    assert extract('<think>{"result":"pass"}') is None
    assert extract("[]") is None
    assert executable_evaluation_script(source) == source


def test_scoring_examples_preserve_ground_truth_shape_and_full_dataset_identity():
    rows = [
        {
            "id": str(index),
            "user_prompt": "Inspect the three images",
            "gt": "<think>"
            + (" detail" * 1000 if index == 0 else "detail")
            + '</think>\n{"result":"pass"}',
        }
        for index in range(100)
    ]
    payload = "\n".join(json.dumps(row) for row in rows).encode()
    storage = Storage({"/val.jsonl": payload})
    source = '{"dataset":{"path":"/workspace/val.jsonl"}}'

    examples = source_sample_examples(storage, source)
    assert len(examples) == 3
    assert len(examples[0]) <= 4096
    assert "<think>" in examples[0] and '</think>\\n{\\"result\\"' in examples[0]
    assert json.loads(examples[1]) == rows[1]
    assert storage["/val.jsonl"] == payload
    assert source_sample_identity(storage, source)["expected_sample_count"] == 100
    assert source_sample_examples(storage, "/workspace/missing.jsonl") == []


def test_sample_identity_digest_is_sorted_utf8_json_not_an_ordered_digest():
    rows = [{"id": "样本乙"}, {"id": "a"}]
    expected = "f23bd9d86d7460268cf4c5dd0d5a77411898299657e49ab2d60a30abb2d610e2"
    assert sample_ids_digest(rows) == expected
    assert sample_ids_digest(rows[::-1]) == expected
    assert sample_ids_digest([rows[0], rows[0]]) is None


def test_checkpoint_uses_the_init_id_mapping_only_on_the_same_dataset(environment):
    request, storage, create, client = environment
    raw = storage["/data/valid.jsonl"] = (
        b'{"id":"shared","question":1}\n{"id":"shared","question":2}\n'
    )
    expected = sample_ids_digest([{"id": "1"}, {"id": "2"}])
    baseline = {
        "dataset_sha256": hashlib.sha256(raw).hexdigest(),
        "id_field": "question",
        "sample_ids_sha256": expected,
        "num_samples": 2,
    }
    source = (
        "config = echomind_read_runner_config('config.json')\n"
        "rows = echomind_load_samples(config['sample_data'])\n"
        "endpoint = echomind_openai_endpoint(config)\n"
        "options = echomind_checkpoint_options(config, len(rows))"
    )
    state = create(request).submit(
        client, source, require_sample_loader=True, init_baseline=baseline
    )
    assert state["expected_sample_ids_sha256"] == expected
    evidence, _ = source_sample_evidence(
        storage, request.sample_data, init_baseline=baseline
    )
    assert evidence["expected_sample_ids_sha256"] == expected
    storage["/data/valid.jsonl"] = raw + b"\n"
    changed, _ = source_sample_evidence(
        storage, request.sample_data, init_baseline=baseline
    )
    assert changed["expected_sample_ids_sha256"] is None


@pytest.mark.parametrize(
    "dependency",
    [
        "import requests",
        "import json, requests as r",
        "from requests.adapters import HTTPAdapter",
    ],
)
def test_unsupported_http_client_rejected_before_job_creation(environment, dependency):
    request, _, create, client = environment
    work = create(request)
    script = (
        "cfg = echomind_read_runner_config('config.json')\n"
        "echomind_load_samples(cfg['sample_data'])\n"
        "echomind_openai_endpoint(cfg)\n"
    )
    with pytest.raises(InvalidEvaluationScript, match="urllib.request"):
        work.submit(client, dependency + "\n" + script, require_sample_loader=True)
    client.evaluations.create_job.assert_not_called()
    executable_evaluation_script(
        "import urllib.request\n# import requests\n" + script,
        require_sample_loader=True,
    )
    executable_evaluation_script(dependency)


@pytest.mark.parametrize("access", ["Path", "open"])
def test_runner_descriptor_is_not_a_file_path(environment, access):
    request, _, create, client = environment
    work = create(request)
    script = (
        "from pathlib import Path\n"
        "cfg = echomind_read_runner_config('config.json')\n"
        "echomind_load_samples(cfg['sample_data'])\n"
        "echomind_openai_endpoint(cfg)\n"
    )
    with pytest.raises(InvalidEvaluationScript, match="evaluation_sample_source"):
        work.submit(
            client, script + f"{access}(cfg['sample_data'])", require_sample_loader=True
        )
    client.evaluations.create_job.assert_not_called()
    assert executable_evaluation_script(
        script
        + "path = evaluation_sample_source(cfg['sample_data'])\nif path: Path(path)",
        require_sample_loader=True,
    )


def test_missing_dataset_loader_is_rejected_before_creating_platform_job(environment):
    request, _, create, client = environment
    work = create(request)
    with pytest.raises(InvalidEvaluationScript) as error:
        work.submit(client, "print('no dataset reader')", require_sample_loader=True)
    for name in (
        "echomind_load_samples",
        "echomind_read_runner_config",
        "echomind_openai_endpoint",
    ):
        assert name in str(error.value)
    with pytest.raises(InvalidEvaluationScript) as mixed:
        work.submit(
            client,
            "def echomind_load_samples(data): return data\n"
            "echomind_load_samples([])\nechomind_openai_endpoint({})",
            require_sample_loader=True,
        )
    assert (
        "Call the host-provided helpers directly: echomind_read_runner_config"
        in str(mixed.value)
    )
    assert "Remove local helper definitions: echomind_load_samples" in str(mixed.value)
    assert "echomind_openai_endpoint" not in str(mixed.value)
    with pytest.raises(InvalidEvaluationScript, match="echomind_read_runner_config"):
        work.submit(client, "echomind_load_samples([])", require_sample_loader=True)
    client.evaluations.create_job.assert_not_called()


def test_evaluation_description_is_rejected_as_a_dataset_and_not_retried():
    invalid = "验证集：/workspace/data/valid.jsonl。\n核对这 100 条样本。"
    with pytest.raises(ValueError, match="dataset file path"):
        validate_evaluation_sample_data(invalid)
    assert not can_repair_evaluation(
        {
            "attempt": 1,
            "status": "failed",
            "config": {"sample_data": invalid},
            "receipt": {
                "run_id": 104,
                "task_status": "Failed",
                "error": "Missing file",
            },
        }
    )
    for sample in (
        "/workspace/data/valid.jsonl",
        '{"dataset_path":"/workspace/data/valid.jsonl"}',
        '{"id":"a"}\n{"id":"b"}',
    ):
        validate_evaluation_sample_data(sample)


@pytest.mark.parametrize("managed", [False, True])
def test_tokenizer_service_failure_requires_model_preparation(managed):
    row = {
        "attempt": 1,
        "status": "failed",
        "receipt": {
            "run_id": 104,
            "task_status": "Failed",
            "error": (
                "self._set_model_specific_special_tokens(special_tokens="
                "self.extra_special_tokens)\n"
                "AttributeError: 'list' object has no attribute 'keys'"
            ),
        },
    }
    assert can_repair_evaluation(row, model_preparation=managed) is managed
    row["receipt"]["error"] = "Evaluation script: NameError: score is not defined"
    assert can_repair_evaluation(row, model_preparation=managed)


@pytest.mark.parametrize(
    "mode", ["ok", "mismatch", "unavailable", "deferred", "draft", "slow_timing"]
)
def test_checkpoint_read_ahead_waits_for_proof(environment, monkeypatch, mode):
    from threading import Event

    request, storage, create, client = environment
    data = json.dumps({"dataset_path": request.sample_data})
    work = create(request.model_copy(update={"sample_data": data}))
    storage["/data/valid.jsonl"] = b'{"id":"a"}\n'
    source = (
        "config = echomind_read_runner_config('config.json')\n"
        "rows = echomind_load_samples(config['sample_data'])\n"
        "endpoint = echomind_openai_endpoint(config)"
    )
    work.submit(client, source, require_sample_loader=True)
    client.evaluations.get_run.return_value = {
        "task_status": "Succeeded",
        "live": False,
    }
    prefix = "/evaluations/output/runs/8"
    storage[prefix + "/.runner/config.json"] = json.dumps(
        {"run_id": 8, "extra_params": {"model_path": request.model_path}}
    ).encode()
    storage[prefix + "/metrics.json"] = b'{"accuracy":0.7}'
    storage[prefix + "/.runner/result.json"] = (
        b'{"num_samples":1,"predictions_path":"predictions.jsonl"}'
    )
    storage[prefix + "/predictions.jsonl"] = (
        b'{"id":"b"}' if mode == "mismatch" else b'{"id":"a"}'
    )
    if mode == "draft":
        receipt = work.read()
        receipt["preflight"] = {
            "references_sha256": "labels",
            "ranking_order": ["accuracy"],
        }
        work.receipt.write_text(json.dumps(receipt))
        storage[prefix + "/metrics.json"] = json.dumps(
            {
                **receipt["preflight"],
                "prediction_source": "inference",
                "num_inference_failures": 0,
                "model_path": request.model_path,
                "num_samples": 1,
                "accuracy": 0.7,
                "dataset_sha256": receipt["dataset_sha256"],
            }
        ).encode()
    probe_started, release_probe, probe_done = Event(), Event(), Event()
    if mode == "slow_timing":
        from pyromind_sdk.client.studio import StudioClient

        def stalled(self, task_id):
            probe_started.set()
            try:
                assert task_id == "7"
                release_probe.wait(4)
                raise PyroMindAPIError("optional metric unavailable", status_code=503)
            finally:
                probe_done.set()

        monkeypatch.setattr(StudioClient, "get_task", stalled)
        client.studio = StudioClient(
            api_key="test-key", base_url="https://portal.test/api/v1", cluster="test"
        )
        client.evaluations.get_run.return_value.update(
            id=8, user_id="test-account", task_id="7"
        )
    old = storage.read
    started, proof = Event(), Event()
    browser = Mock(return_value={"engine": "chromium", "sample_count": 1})

    def read(path):
        if path.endswith("/.runner/result.json") and mode != "deferred":
            assert started.wait(3), "trajectory fetch was serialized after scoring"
        if mode == "slow_timing" and path.endswith("/.runner/result.json"):
            assert probe_started.wait(3)
        return old(path)

    def preview(run_id):
        assert run_id == 8
        started.set()
        if mode != "mismatch":
            assert proof.wait(3), "a slow preview delayed release of the next model"
            assert work.read()["scoring_verified"]
        browser.assert_not_called()
        client.evaluations.update_job.assert_not_called()
        if mode == "unavailable":
            raise PyroMindAPIError("temporary read failure", status_code=503)
        return {"atifs": [{"atif": {"steps": []}}]}

    candidates = []

    def status(receipt):
        if receipt.get("scoring_verified"):
            if "comparison_candidate" in receipt:
                assert "comparison_candidate" not in work.read()
                assert not receipt.get("report_path") and not receipt.get(
                    "aggregate_metrics"
                )
                candidates.append(receipt["comparison_candidate"])
            proof.set()

    monkeypatch.setattr(storage, "parallel_evaluation_io", True, raising=False)
    monkeypatch.setattr(storage, "read", read)
    client.evaluations.read_atifs.side_effect = preview
    try:
        result = work.inspect(
            client,
            validate_html=browser,
            status_changed=status,
            defer_report=mode == "deferred",
        )
        if mode == "slow_timing":
            assert not probe_done.is_set(), "optional timing lookup held the report"
            assert work.read()["phase"] == "report_ready"
            assert "platform_timings_ms" not in result
    finally:
        release_probe.set()
        if mode == "slow_timing":
            client.studio.close()
            assert probe_done.wait(3)
    assert client.evaluations.read_atifs.call_count == (0 if mode == "deferred" else 1)
    assert proof.is_set() == (mode != "mismatch")
    assert "comparison_candidate" not in result
    assert bool(result.get("scoring_proof", {}).get("complete_aggregate")) == (
        mode == "draft"
    )
    assert candidates == ([result["aggregate_metrics"]] if mode == "draft" else [])
    if mode in {"ok", "draft", "slow_timing"}:
        assert result["phase"] == "report_ready"
        assert result["report_timings_ms"]["atif_read_total"] >= 0
        browser.assert_called_once()
    else:
        assert result["phase"] == ("failed" if mode == "mismatch" else "waiting_report")
        assert "/evaluations/reports/run-8/report.html" not in storage
        client.evaluations.update_job.assert_not_called()
        browser.assert_not_called()
    if mode == "unavailable":
        assert result["phase"] == "waiting_report" and result["http_status"] == 503
        assert work.read()["scoring_verified"]


def test_incomplete_dataset_result_is_not_published_and_can_be_repaired(environment):
    request, storage, create, client = environment
    bound_input = json.dumps({"dataset": {"path": request.sample_data, "records": 100}})
    work = create(request.model_copy(update={"sample_data": bound_input}))
    work.submit(client, "pass")
    client.evaluations.get_run.return_value = {
        "task_status": "Succeeded",
        "live": False,
    }
    client.evaluations.read_atifs.return_value = {"atifs": [{"atif": {"steps": []}}]}
    storage["/evaluations/output/runs/8/.runner/result.json"] = b'{"num_samples": 3}'

    result = work.inspect(client)

    assert result["phase"] == "failed" and "3 samples; expected 100" in result["error"]
    assert result["task_status"] == "Succeeded"
    assert "/evaluations/reports/run-8/report.html" not in storage
    assert can_repair_evaluation({"attempt": 1, "status": "failed", "receipt": result})
    client.evaluations.update_job.assert_not_called()


@pytest.mark.parametrize("last_id", ["two", "example"])
@pytest.mark.parametrize("parallel", [False, True])
def test_platform_predictions_match_the_bound_storage_sample_ids(
    environment, last_id, parallel, monkeypatch
):
    request, storage, create, client = environment
    input_data = json.dumps(
        {
            "dataset_path": request.sample_data,
            "samples": [{"id": "example"}],
        }
    )
    work = create(request.model_copy(update={"sample_data": input_data}))
    storage["/data/valid.jsonl"] = b'{"id":"one"}\n{"id":"two"}\n'
    source = (
        "config = echomind_read_runner_config('config.json')\n"
        "rows = echomind_load_samples(config['sample_data'])\n"
        "endpoint = echomind_openai_endpoint(config)"
    )
    initial = work.submit(client, source, require_sample_loader=True)
    checksum = initial["script_sha256"]
    assert "def echomind_openai_endpoint" in work.previous_script(checksum)
    repair_input = work.repair_source(checksum)
    assert repair_input.strip() == source
    assert executable_evaluation_script(repair_input, require_sample_loader=True)
    client.evaluations.get_run.return_value = {
        "task_status": "Succeeded",
        "live": False,
    }
    client.evaluations.read_atifs.return_value = {"atifs": [{"atif": {"steps": []}}]}
    storage["/evaluations/output/runs/8/.runner/result.json"] = (
        b'{"num_samples":2,"predictions_path":"predictions.jsonl",'
        b'"request_counts":{"samples":2,"retried_samples":1,"retries":1,"rate_limited":0,"secret":1},'
        b'"worker_timings_ms":{"model_lookup":14,"inference":"token","first_response":false,'
        b'"total":-1,"media_drain":100000000000,"private":"ignore"}}'
    )
    storage["/evaluations/output/runs/8/predictions.jsonl"] = (
        '{"id":"one"}\n' + json.dumps({"id": last_id}) + "\n"
    ).encode()

    storage["/evaluations/output/runs/8/.runner/config.json"] = json.dumps(
        {"run_id": 8, "extra_params": {"model_path": request.model_path}}
    ).encode()
    storage["/evaluations/output/runs/8/metrics.json"] = b'{"accuracy":0.6}'
    if parallel:
        original = storage.read
        readers = Barrier(3, timeout=4)

        def concurrent(path):
            if path.endswith(("/predictions.jsonl", "/config.json", "/metrics.json")):
                readers.wait()
            return original(path)

        monkeypatch.setattr(storage, "parallel_evaluation_io", True, raising=False)
        monkeypatch.setattr(storage, "read", concurrent)
    result = work.inspect(client, defer_report=True)

    if last_id == "two":
        assert result["phase"] == "waiting_report"
        assert work.read()["scoring_verified"] and result["verified_sample_ids_sha256"]
        assert result["worker_timings_ms"] == {"model_lookup": 14}
        assert result["request_counts"] == {
            "samples": 2,
            "retried_samples": 1,
            "retries": 1,
            "rate_limited": 0,
        }
        assert not {"worker_timings_ms", "request_counts"}.intersection(
            result["scoring_proof"]
        )
        client.evaluations.update_job.assert_not_called()
        result = work.inspect(client, defer_report=True)
        client.evaluations.update_job.assert_called_once()
        assert (
            result["phase"] == "report_ready" and result["verified_sample_ids_sha256"]
        )
    else:
        assert result["phase"] == "failed" and result["result_validation_failed"]
        client.evaluations.update_job.assert_not_called()


def test_selected_model_test_passes_original_checkpoint_to_the_scorer(
    environment, tmp_path
):
    from pyromind_common.platform.evaluation_dataset_loader import (
        echomind_read_runner_config,
    )

    request, storage, create, client = environment
    bound = request.model_copy(
        update={"kind": "test", "model_path": "/workspace/merged"}
    )
    create(bound).submit(client, "pass")
    params = client.evaluations.create_job.call_args.args[0].extra_params
    config = {"run_id": 8, "extra_params": params}
    path_config = tmp_path / "config.json"
    path_config.write_text(json.dumps({**config, "sample_data": bound.sample_data}))
    runner = echomind_read_runner_config(path_config)
    assert runner["checkpoint_path"] == bound.checkpoint
    assert runner["checkpoint_step"] == bound.step
    assert runner["model_path"] == "/workspace/merged"
    path = "/evaluations/output/runs/8/.runner/config.json"
    for field, value in (
        ("checkpoint_path", "/workspace/other"),
        ("checkpoint_step", 99),
    ):
        changed = {**config, "extra_params": {**params, field: value}}
        storage[path] = json.dumps(changed).encode()
        with pytest.raises(ValueError, match="different checkpoint"):
            verified_run_identity(storage, 8, bound)
    # Existing test runs predating the path field can still be verified.
    params.pop("checkpoint_path")
    storage[path] = json.dumps(config).encode()
    assert verified_run_identity(storage, 8, bound)["run_id"] == 8


def test_local_test_context_retry_preserves_inputs_and_checks_runner(environment):
    request, storage, create, client = environment
    original = request.model_dump()
    assert "max_model_len" not in original
    explicit = CheckpointEvalRequest(**original, max_model_len=16384)
    assert create(explicit).inference_params()["max_model_len"] == 16384
    for other in ({"kind": "baseline"}, {"inference_mode": "external"}):
        with pytest.raises(ValueError, match="local checkpoint or test"):
            CheckpointEvalRequest.model_validate(
                {**original, **other, "max_model_len": 16384}
            )
    original["kind"] = "test"
    retry = {**original, "attempt": 2, "max_model_len": 16384}
    previous = {
        "attempt": 1,
        "kind": "test",
        "config": original,
        "receipt": {
            "error": (
                "Input length (13290) exceeds model's maximum context length (8192)"
            )
        },
    }
    assert matches_evaluation_retry(previous, retry)
    assert not matches_evaluation_retry(previous, {**retry, "max_model_len": 9000})
    assert not matches_evaluation_retry(previous, {**retry, "sample_data": "other"})
    previous["receipt"] = {"error": "service unavailable"}
    assert not matches_evaluation_retry(previous, retry)
    bound = CheckpointEvalRequest(**retry)
    create(bound).submit(client, "pass")
    params = client.evaluations.create_job.call_args.args[0].extra_params
    assert params["max_model_len"] == 16384
    path = "/evaluations/output/runs/8/.runner/config.json"
    storage[path] = json.dumps({"run_id": 8, "extra_params": params}).encode()
    assert verified_run_identity(storage, 8, bound)["run_id"] == 8
    params["max_model_len"] = 8192
    storage[path] = json.dumps({"run_id": 8, "extra_params": params}).encode()
    with pytest.raises(ValueError, match="max_model_len"):
        verified_run_identity(storage, 8, bound)


@pytest.mark.parametrize("model_path", ["/workspace/merged-1", "/workspace/merged-2"])
def test_platform_runner_identity_controls_checkpoint_report(environment, model_path):
    request, storage, create, client = environment
    work = create(request)
    work.submit(client, "pass")
    job = client.evaluations.create_job.call_args.args[0]
    assert job.extra_params["checkpoint_step"] == request.step
    assert job.extra_params["checkpoint_path"] == request.checkpoint
    client.evaluations.get_run.return_value = {"task_status": "Succeeded"}
    client.evaluations.read_atifs.return_value = {"atifs": [{"atif": {"steps": []}}]}
    storage["/evaluations/output/runs/8/.runner/config.json"] = json.dumps(
        {"run_id": 8, "extra_params": {"model_path": model_path}}
    ).encode()
    storage["/evaluations/output/runs/8/metrics.json"] = (
        b'{"accuracy":0.6,"step":99,"earlier_step":-99,'
        b'"identity":{"step":99,"model_path":null,"served_model":"default"}}'
    )

    result = work.inspect(client)

    if model_path != request.model_path:
        assert result["phase"] == "failed" and result["result_validation_failed"]
        assert "uses a different model" in result["error"]
        client.evaluations.update_job.assert_not_called()
        return
    assert result["phase"] == "report_ready"
    identity = result["verified_execution"]
    assert identity["step"] == request.step and identity["model_path"] == model_path
    metrics = json.loads(storage[result["metrics_path"]])
    assert metrics["accuracy"] == 0.6
    assert metrics["step"] == request.step
    assert metrics["earlier_step"] == -request.step
    assert metrics["identity"] == {"served_model": "default", **identity}


@pytest.mark.parametrize(
    "evidence,accepted",
    [
        ({"prediction_source": "inference"}, True),
        (
            {"prediction_source": "reused", "reuse_source": "/runs/previous"},
            False,
        ),
        ({"reuse_source": "/runs/previous"}, False),
        ({"model_id": "reused-prior-predictions"}, False),
        ({"model_id": "cached_predictions"}, False),
        ({"model_id": "reused-checkpoint-v2"}, True),
        ({"prediction_source": "inference_with_cached_tokenizer"}, True),
        ({"metrics": {"prediction_source": "precomputed"}}, False),
        ({"prediction_source": "prior_run:REUSED"}, False),
        ({"metrics": {"prediction_source": "cached"}}, False),
        ({"prediction_source": "inference", "model_path": "/workspace/wrong"}, False),
        ({"baseline": {"model_path": "/workspace/baseline"}}, True),
        ({"served_model_path": "/workspace/other-model"}, False),
        ({"checkpoint_path": "/workspace/other-checkpoint"}, False),
    ],
)
def test_inference_report_rejects_substituted_predictions(
    environment, evidence, accepted
):
    request, storage, create, client = environment
    work = create(request)
    work.submit(client, "pass")
    client.evaluations.get_run.return_value = {"task_status": "Succeeded"}
    client.evaluations.read_atifs.return_value = {"atifs": [{"atif": {"steps": []}}]}
    storage["/evaluations/output/runs/8/.runner/config.json"] = json.dumps(
        {"run_id": 8, "extra_params": {"model_path": request.model_path}}
    ).encode()
    storage["/evaluations/output/runs/8/metrics.json"] = json.dumps(
        {"accuracy": 0.6, "served_model_path": request.model_path, **evidence}
    ).encode()

    result = work.inspect(client)

    if accepted:
        assert result["phase"] == "report_ready"
        assert result["verified_execution"]["model_path"] == request.model_path
        # Reusing the same verified task never submits or infers again.
        client.evaluations.get_run.reset_mock()
        assert work.inspect(client) == result
        client.evaluations.get_run.assert_not_called()
        client.evaluations.create_run.assert_called_once()
    else:
        assert result["phase"] == "failed" and result["result_validation_failed"]
        assert "verified_execution" not in result
        assert "/evaluations/reports/run-8/report.html" not in storage
        client.evaluations.update_job.assert_not_called()


def test_cached_report_is_rechecked_for_prediction_reuse(environment):
    request, storage, create, client = environment
    work = create(request)
    work.submit(client, "pass")
    work.receipt.write_text(
        json.dumps(
            {
                **work.read(),
                "phase": "report_ready",
                "verified_execution": {"model_path": request.model_path},
            }
        )
    )
    storage["/evaluations/output/runs/8/metrics.json"] = (
        b'{"prediction_source":"reused","reuse_source":"/runs/previous"}'
    )

    result = work.inspect(client)

    assert result["phase"] == "failed" and result["result_validation_failed"]
    assert "verified_execution" not in result
    assert "reused prior predictions" in result["error"]
    client.evaluations.get_run.assert_not_called()


@pytest.mark.parametrize("validation_failed", [False, True])
def test_completed_attempt_changes_only_after_result_revalidation(
    tmp_path, validation_failed
):
    store = CheckpointEvaluations(tmp_path)
    scope = dict(owner="user", conversation="chat", project="project", route="pre2")
    key, _ = store.register(
        **scope,
        training_run="train",
        node="test",
        checkpoint="/workspace/model",
        step=1,
        kind="test",
        attempt=1,
        config={},
    )
    store.record(key, {"phase": "report_ready", "run_id": 8})
    store.record(
        key,
        {
            "phase": "failed",
            "run_id": 8,
            "error": "Inference evaluation reused prior predictions",
            "result_validation_failed": validation_failed,
        },
    )

    [row] = store.attempts(**scope)
    assert row["status"] == ("failed" if validation_failed else "completed")
    assert can_repair_evaluation(row) is validation_failed


def test_failed_evaluation_can_publish_new_script_version_for_later_steps(environment):
    request, storage, create, client = environment
    first = create(request)
    original = first.submit(client, "print('original')")
    retry = create(request.model_copy(update={"attempt": 2}))
    reused = create(
        request.model_copy(
            update={"step": 2, "checkpoint": "/workspace/ck-2", "attempt": 2}
        )
    )
    client.evaluations.create_run.side_effect = [{"id": 9}, {"id": 10}]

    failed_sha = original["script_sha256"]
    assert retry.previous_script(failed_sha) == "print('original')"
    assert not retry.restore_script(exclude_sha256=failed_sha)
    with pytest.raises(ValueError, match="changed scoring script"):
        retry.submit(client, "print('original')", failed_script_sha256=failed_sha)
    repaired = retry.submit(
        client, "print('corrected')", failed_script_sha256=failed_sha
    )
    assert reused.restore_script(exclude_sha256=failed_sha)
    later = reused.submit(client, None, failed_script_sha256=failed_sha)

    assert repaired["run_id"] == 9 and later["run_id"] == 10
    assert repaired["script_sha256"] != original["script_sha256"]
    assert later["script_sha256"] == repaired["script_sha256"]
    assert storage[
        f"{first.storage_root}/versions/{original['script_sha256']}/score.py"
    ]


def test_explicit_checkpoint_repair_freezes_the_file_and_keeps_attempt_identity(
    environment,
):
    request, storage, create, client = environment
    storage["/data/valid.jsonl"] = b'{"id":"one"}\n'
    original = create(request).submit(client, "print('cached')")
    settings = {**request.model_dump(), "attempt": 2}
    retry_request = CheckpointEvalRequest.model_validate(
        {**settings, "scoring_script_path": "public_data/eval_repair/score.py"}
    )
    retry = create(retry_request)
    assert retry.key == create(CheckpointEvalRequest.model_validate(settings)).key
    with pytest.raises(ValueError, match="public_data"):
        CheckpointEvalRequest.model_validate(
            {**settings, "scoring_script_path": "public_data/../score.py"}
        )
    with pytest.raises(ValueError, match="explicit checkpoint retry"):
        CheckpointEvalRequest.model_validate(
            {**settings, "attempt": 1, "scoring_script_path": "public_data/score.py"}
        )

    source = (
        "config = echomind_read_runner_config('config.json')\n"
        "samples = echomind_load_samples(config['sample_data'])\n"
        "endpoint = echomind_openai_endpoint(config)\n"
    )
    previously_exported = executable_evaluation_script(
        source, require_sample_loader=True
    )
    client.evaluations.create_run.return_value = {"id": 9}
    repaired = retry.submit(
        client,
        previously_exported,
        failed_script_sha256=original["script_sha256"],
        use_repair_script=True,
        require_sample_loader=True,
    )
    submitted = client.evaluations.create_job.call_args.args[0].script_content
    assert submitted.count("def echomind_load_samples(") == 1
    assert submitted == previously_exported
    assert retry.previous_script(repaired["script_sha256"]) == submitted
    assert (
        retry.submit(client, "raise RuntimeError", use_repair_script=True) == repaired
    )
    assert client.evaluations.create_job.call_count == 2


def test_no_second_post_after_uncertain_run(environment):
    request, _, create, client = environment
    work = create(request)
    client.evaluations.create_run.side_effect = TimeoutError
    with pytest.raises(TimeoutError):
        work.submit(client, "pass")
    client.evaluations.list_runs.return_value = {
        "items": [{"id": 19, "workflow_id": "w19"}]
    }
    assert work.submit(client, None)["workflow_id"] == "w19"
    client.evaluations.create_run.assert_called_once()


def test_restore_recovers_an_escaped_multiline_scoring_script(environment):
    request, storage, create, client = environment
    work = create(request)
    script = '#!/usr/bin/env python3\nprint("line\\nnext")\n'
    saved = script.replace("\\", r"\\").replace("\n", r"\n")
    path = work.storage_root + "/score.py"
    storage[path] = saved.encode()

    assert work.restore_script()
    assert work.script.read_text() == script
    assert storage[path] == script.encode()
    work.submit(client, None)
    assert client.evaluations.create_job.call_args.args[0].script_content == script


def test_comment_only_script_is_not_submitted(environment):
    request, _, create, client = environment
    with pytest.raises(ValueError, match="no executable Python statements"):
        create(request).submit(client, "# plain comment")
    client.evaluations.create_job.assert_not_called()


def test_undefined_scoring_variable_does_not_reach_platform(environment):
    request, storage, create, client = environment
    work = create(request)
    with pytest.raises(ValueError, match="undefined name 's'"):
        work.submit(client, "rows = [{}]\nnext((s.get('prompt') for row in rows), '')")
    assert not storage
    client.evaluations.create_job.assert_not_called()
    assert (
        work.submit(
            client, "rows = [{}]\nnext((row.get('prompt') for row in rows), '')"
        )["run_id"]
        == 8
    )


def test_completed_sdk_baseline_supplies_verified_preparation_predictions(environment):
    _, storage, _, _ = environment
    root = "/evaluations/reports/run-76"
    row = {
        "kind": "baseline",
        "status": "completed",
        "config": {
            "sample_data": '{"id":"a"}\n{"id":"b"}',
            "model_path": "/workspace/models/base",
            "rubric": "Parse JSON",
        },
        "receipt": {
            "phase": "report_ready",
            "task_status": "Succeeded",
            "run_id": 76,
            "task_id": 1671,
            "report_path": f"{root}/report.html",
        },
    }
    storage[f"{root}/atifs.json"] = json.dumps(
        [
            {"atif": {"sample_id": "a", "final": {"raw_reply": '{"answer":1}'}}},
            {
                "atif": {
                    "trajectory_id": "b",
                    "steps": [{"source": "agent", "message": "ok"}],
                }
            },
        ]
    ).encode()
    baseline = import_sdk_baseline(row, "cn-east-1#pre2", storage)
    assert baseline is not None and baseline.status == "completed"
    assert (baseline.run_id, baseline.task_id, baseline.sample_ids) == (
        "76",
        "1671",
        ("a", "b"),
    )
    assert b'{"id": "b", "prediction": "ok"' in storage[f"{root}/predictions.jsonl"]
    row["config"]["sample_data"] = '{"id":"a"}\n{"id":"foreign"}'
    assert import_sdk_baseline(row, "cn-east-1#pre2", storage) is None


def test_gpu_waits_without_post(environment):
    request, _, create, client = environment
    client.get_gpu_info.return_value = []
    assert create(request).submit(client, "pass")["status"] == "waiting"
    client.evaluations.create_job.assert_not_called()


def test_stopped_sdk_run_reaches_terminal_status(environment):
    request, _, create, client = environment
    work = create(request)
    work.submit(client, "pass")
    client.evaluations.get_run.return_value = {"task_status": "Stopped", "live": False}
    receipt = work.inspect(client)
    assert receipt["phase"] == "failed" and receipt["task_status"] == "Stopped"
    client.evaluations.read_atifs.assert_not_called()


def test_run_lookup_failure_preserves_the_submitted_run(environment):
    request, _, create, client = environment
    work = create(request)
    submitted = work.submit(client, "pass")
    client.evaluations.get_run.side_effect = [
        PyroMindAPIError("Gateway unavailable", status_code=502),
        {"task_status": "Running", "live": True},
    ]

    pending = work.inspect(client)
    assert pending["phase"] == "submitted" and pending["run_id"] == submitted["run_id"]
    assert pending["stage"] == "get_run" and pending["http_status"] == 502

    recovered = work.inspect(client)
    assert recovered["run_id"] == submitted["run_id"]
    assert recovered["task_status"] == "Running" and "reason" not in recovered
    client.evaluations.create_run.assert_called_once()


def test_terminal_run_needs_readable_atif(environment):
    request, storage, create, client = environment
    work = create(request)
    state = work.submit(client, "pass")
    client.evaluations.get_run.return_value = {
        "task_status": "Succeeded",
        "live": False,
    }
    client.evaluations.read_atifs.return_value = {"atifs": []}
    assert work.inspect(client)["phase"] == "waiting_report"
    client.evaluations.read_atifs.return_value = {
        "atifs": [
            {
                "index": 0,
                "path": "trajectory.atif.json",
                "atif": {
                    "steps": [
                        {
                            "name": "load_sample",
                            "output": {
                                "images_loaded": [
                                    {"source": "/workspace/data/board.jpg"}
                                ]
                            },
                        }
                    ],
                    "extra": {"eval": {"score": 0}, "image": "assets/a.png"},
                },
            }
        ]
    }
    client.evaluations.read_asset.return_value = SimpleNamespace(content=b"png")
    result = work.inspect(client)
    assert result["phase"] == "report_ready"
    assert b'"score": 0' in storage[result["metrics_path"]]
    output = "/evaluations/reports/run-8"
    assert result["report_path"] == output + "/report.html"
    assert storage[output + "/assets/a.png"] == b"png"
    asset_reads = [
        call.args[1] for call in client.evaluations.read_asset.call_args_list
    ]
    assert asset_reads == ["/workspace/data/board.jpg", "assets/a.png"]
    (asset,) = (
        path for path in storage if path.startswith(output + "/workspace-assets/")
    )
    assert storage[asset] == b"png"
    assert asset.removeprefix(output + "/").encode() in storage[result["report_path"]]
    assert b"/workspace/data/board.jpg" in storage[output + "/atifs.json"]
    assert b"trajectory.atif.json" in storage[output + "/report.html"]
    template = client.evaluations.create_job.call_args.args[0].html_template
    assert '"hosted": true' in template
    assert '"placeholder": true' in template
    assert "pyromind-asset-request" in template
    assert '<script type="application/json" id="records">[]</script>' in template
    assert result["placeholder_report_path"] == state["placeholder_report_path"]
    assert work.inspect(client) == result
    client.evaluations.update_job.assert_called_once()
    assert (
        '"placeholder": false'
        in (client.evaluations.update_job.call_args.args[1]["html_template"])
    )


@pytest.mark.parametrize("count", [50, 51])
def test_restore_atif_manifest_respects_preview_limit(environment, count):
    _, storage, _, _ = environment
    output = "/evaluations/output/runs/8"
    default = output + "/trajectory.atif.json"
    run = {
        "result_atif_source": "job_input",
        "result_atif_path": f"/workspace{default}",
    }
    paths = [f"/workspace{output}/atif/{i}/atif.json" for i in range(count)]
    manifest = json.dumps({"atif_files": paths}).encode()
    storage[output + "/atif_manifest.json"] = manifest
    assert restore_default_atif_manifest(storage, 8, run) is (count == 50)
    if count == 50:
        assert storage[default] == manifest
    else:
        assert default not in storage


def test_succeeded_run_recovers_its_default_manifest_after_platform_fallback(
    environment,
):
    request, storage, create, client = environment
    work = create(request)
    work.submit(client, "pass")
    output = "/evaluations/output/runs/8"
    default = output + "/trajectory.atif.json"
    path = f"/workspace{output}/atif/sample/atif.json"
    run = {
        "task_status": "Succeeded",
        "live": False,
        "error_message": "ATIF was not registered",
        "result_atif_source": "job_input",
        "result_atif_path": f"/workspace{default}",
    }
    client.evaluations.get_run.return_value = run
    client.evaluations.read_atifs.side_effect = PyroMindAPIError(
        "Missing", status_code=400
    )
    manifest = output + "/atif_manifest.json"
    storage[manifest] = b'{"atif_files": ["/workspace/another-run/atif.json"]}'
    assert work.inspect(client)["phase"] == "waiting_report"
    assert default not in storage

    storage[manifest] = json.dumps({"atif_files": [path]}).encode()
    assert work.inspect(client)["recovered_atif_manifest"]
    assert storage[default] == storage[manifest]
    assert not restore_default_atif_manifest(storage, 8, run)

    client.evaluations.read_atifs.side_effect = None
    client.evaluations.read_atifs.return_value = {
        "atifs": [
            {
                "path": f"/workspace{output}/metrics.json",
                "atif": {"num_samples": 100, "metrics": {"accuracy": 0.7}},
            },
            {"path": path, "atif": {"steps": []}},
        ]
    }
    report = work.inspect(client)
    assert report["phase"] == "report_ready"
    assert report["atif_paths"] == [path]


def test_failed_hosted_update_keeps_storage_report_and_waits_for_platform(environment):
    request, storage, create, client = environment
    work = create(request)
    submitted = work.submit(client, "pass")
    submitted.pop("hosted_template_sha256")
    work.receipt.write_text(json.dumps(submitted))
    client.evaluations.get_run.return_value = {
        "task_status": "Succeeded",
        "live": False,
    }
    client.evaluations.read_atifs.return_value = {"atifs": [{"atif": {"steps": []}}]}
    client.evaluations.update_job.side_effect = PyroMindAPIError(
        "Gateway unavailable", status_code=502
    )

    report = work.inspect(client)

    assert report["phase"] == "waiting_report"
    assert report["report_path"] in storage
    assert report["platform_html_update_error"]["http_status"] == 502
    client.evaluations.update_job.assert_called_once()

    client.evaluations.update_job.side_effect = None
    report = work.inspect(client)
    assert report["phase"] == "report_ready"
    assert "platform_html_update_error" not in report


def test_invalid_report_blocks_platform_submission_and_storage_delivery(
    environment, monkeypatch
):
    request, storage, create, client = environment
    work = create(request)
    calls = Mock(side_effect=InvalidEvaluationHtml("Invalid report"))
    with monkeypatch.context() as patch:
        patch.setattr(
            "pyromind_common.platform.evaluation_jobs.render_evaluation", calls
        )
        waiting = work.submit(client, "pass")
        assert waiting["reason"] == "Platform HTML validation failed"
        client.evaluations.create_job.assert_not_called()

    work.submit(client, None)
    client.evaluations.get_run.return_value = {
        "task_status": "Succeeded",
        "live": False,
    }
    client.evaluations.read_atifs.return_value = {"atifs": [{"atif": {"steps": []}}]}
    monkeypatch.setattr(
        "pyromind_common.platform.evaluation_jobs.render_evaluation", calls
    )
    waiting = work.inspect(client)
    assert waiting["reason"] == "Report HTML validation failed"
    assert "/evaluations/reports/run-8/report.html" not in storage
    client.evaluations.update_job.assert_not_called()


def test_sandbox_browser_receipt_precedes_eval_submission_and_report_delivery(
    environment,
):
    request, storage, create, client = environment
    work = create(request)
    browser = Mock(side_effect=InvalidEvaluationHtml("Sandbox browser unavailable"))
    waiting = work.submit(client, "pass", validate_html=browser)
    assert waiting["phase"] == "waiting_submission"
    client.evaluations.create_job.assert_not_called()

    browser.side_effect = None
    browser.return_value = {"engine": "chromium", "sample_count": 0}
    submitted = work.submit(client, None, validate_html=browser)
    assert submitted["placeholder_browser_validation"] == browser.return_value
    candidate = browser.call_args.args[0]
    assert not candidate.records and candidate.local is None
    assert (
        candidate.hosted
        == client.evaluations.create_job.call_args.args[0].html_template
    )

    client.evaluations.get_run.return_value = {
        "task_status": "Succeeded",
        "live": False,
    }
    records = [{"atif": {"steps": []}}]
    client.evaluations.read_atifs.return_value = {"atifs": records}
    browser.side_effect = InvalidEvaluationHtml("Template failed inside browser")
    waiting = work.inspect(client, validate_html=browser)
    assert waiting["phase"] == "waiting_report"
    assert "/evaluations/reports/run-8/report.html" not in storage
    client.evaluations.update_job.assert_not_called()

    browser.side_effect = None
    browser.return_value = {"engine": "chromium", "sample_count": 1}
    result = work.inspect(client, validate_html=browser)
    candidate = browser.call_args.args[0]
    assert candidate.records == records and candidate.local is not None
    assert storage[result["report_path"]] == candidate.local.encode()
    assert result["report_browser_validation"] == browser.return_value


@pytest.mark.parametrize("layout", ["defect", "pcb"])
def test_legacy_pcb_chat_selects_multimodal_report_before_browser_validation(
    environment,
    layout,
):
    request, _, create, client = environment
    work = create(request.model_copy(update={"layout": layout}))
    browser = Mock(return_value={"engine": "chromium", "sample_count": 1})
    work.submit(client, "pass", validate_html=browser)
    client.evaluations.get_run.return_value = {
        "task_status": "Succeeded",
        "live": False,
    }
    client.evaluations.read_atifs.return_value = {
        "atifs": [
            {
                "atif": {
                    "schema_version": "atif-1.0",
                    "steps": [
                        {
                            "role": "user",
                            "content": [{"type": "image", "path": "images/p.jpg"}],
                        },
                        {"role": "assistant", "content": "Inspection result"},
                    ],
                    "extra": {"eval": {"score": 1, "json_valid": True}},
                }
            }
        ]
    }
    client.evaluations.read_asset.return_value = SimpleNamespace(content=b"jpg")

    result = work.inspect(client, validate_html=browser)

    assert result["report_layout"] == "multimodal"
    generated = browser.call_args.args[0]
    assert '"layout": "multimodal"' in generated.local
    assert (
        client.evaluations.update_job.call_args.args[1]["html_template"]
        == generated.hosted
    )


def test_copy_report_assets_preserves_collisions_and_retries(tmp_path):
    root = tmp_path / "mount"
    root.mkdir()
    (root / "a").write_bytes(b"a")
    (root / "b").write_bytes(b"b")
    (root / "link").symlink_to(root / "b")
    (root / "outside").symlink_to(tmp_path)
    base = "/evaluations/reports/run-1"

    def copy(files):
        return json.loads(
            subprocess.check_output(
                [
                    sys.executable,
                    "-I",
                    "-c",
                    COPY_EVALUATION_ASSETS,
                    str(root),
                    json.dumps(files),
                ]
            )
        )

    files = {
        "/b": base + "/b",
        "/a": base + "/a",
        "/missing": base + "/c",
        "/link": base + "/link",
        "/outside/a": base + "/out",
        "/evaluations/reports/run-1/../a": base + "/other",
    }
    assert copy(files) == ["/b", "/a"]
    dest = root / base.lstrip("/")
    existing = (dest / "b").stat().st_ino
    (root / "missing").write_bytes(b"c")
    assert copy(files) == ["/b", "/a", "/missing"]
    assert (dest / "b").stat().st_ino == existing
    assert sorted(p.name for p in dest.iterdir()) == ["a", "b", "c"]
    assert copy({"/a": base + "/x", "/b": base + "/x", base + "/x": base + "/y"}) == [
        "/a",
        "/b",
        base + "/x",
    ]
    assert (dest / "y").read_bytes() == b"b"


@pytest.mark.parametrize("failure", [None, "metrics.json", "atifs.json"])
def test_concurrent_score_reads_and_report_uploads_still_gate_html(
    environment, monkeypatch, failure
):
    request, storage, create, client = environment
    work = create(request)
    work.submit(client, "pass")
    client.evaluations.get_run.return_value = {
        "task_status": "Succeeded",
        "live": False,
    }
    client.evaluations.read_atifs.return_value = {"atifs": [{"atif": {"steps": []}}]}
    prefix = "/evaluations/output/runs/8"
    storage[prefix + "/.runner/config.json"] = json.dumps(
        {"run_id": 8, "extra_params": {"model_path": request.model_path}}
    ).encode()
    storage[prefix + "/metrics.json"] = b'{"accuracy":0.6}'
    read, write = storage.read, storage.write
    readers, writers = Barrier(2, timeout=4), Barrier(2, timeout=4)
    output = "/evaluations/reports/run-8/"

    def concurrent_read(path):
        if path.endswith(("/config.json", "/metrics.json")):
            readers.wait()
        return read(path)

    def concurrent_write(path, data):
        if path.endswith(("/metrics.json", "/atifs.json")):
            writers.wait()
            if failure and path.endswith(failure):
                raise EvaluationStorageUnavailableError("write failed")
        if path.endswith("/report.html"):
            assert (
                output + "metrics.json" in storage and output + "atifs.json" in storage
            )
        write(path, data)

    monkeypatch.setattr(storage, "parallel_evaluation_io", True, raising=False)
    monkeypatch.setattr(storage, "read", concurrent_read)
    monkeypatch.setattr(storage, "write", concurrent_write)
    validate = Mock(return_value={"engine": "chromium", "sample_count": 1})
    result = work.inspect(client, validate_html=validate)
    if failure:
        assert (
            result["phase"] == "waiting_report"
            and output + "report.html" not in storage
        )
        client.evaluations.update_job.assert_not_called()
        failure = None
        result = work.inspect(client, validate_html=validate)
    client.evaluations.update_job.assert_called_once()
    assert result["phase"] == "report_ready" and output + "report.html" in storage
    assert set(result["report_timings_ms"]) == {
        "atif_fetch",
        "asset_copy",
        "render",
        "browser_validation",
        "storage_write",
        "platform_update",
    }
    assert all(type(v) is int and v >= 0 for v in result["report_timings_ms"].values())


def test_report_asset_copy_keeps_the_completed_batch_after_a_transport_error():
    files = {
        f"/evaluations/output/image-{index}.jpg": (
            f"/evaluations/reports/run-8/workspace-assets/image-{index}.jpg"
        )
        for index in range(150)
    }
    copied = list(files)[:100]
    workspace = Mock(storage_path="/workspace")
    workspace.execute_command.side_effect = [
        SimpleNamespace(
            exit_code=0,
            timeout_occurred=False,
            stdout=json.dumps(copied),
        ),
        ConnectionError("Second batch connection dropped"),
    ]

    assert copy_report_assets(workspace, files) == set(copied)
    assert workspace.execute_command.call_count == 2


def test_report_keeps_scoring_when_preview_assets_are_unavailable(environment):
    request, storage, create, client = environment
    work = create(request)
    work.submit(client, "pass")
    client.evaluations.get_run.return_value = {
        "task_status": "Succeeded",
        "live": False,
    }
    client.evaluations.read_atifs.return_value = {
        "atifs": [
            {
                "path": f"/workspace/runs/eval/{record}/trajectory.json",
                "atif": {"steps": [], "extra": {"image": "images/photo.jpg"}},
            }
            for record in ("one", "two", "missing")
        ]
    }
    storage["/runs/eval/one/images/photo.jpg"] = b"first"
    storage["/runs/eval/two/images/photo.jpg"] = b"second"
    client.evaluations.read_asset.side_effect = PyroMindAPIError(
        message="Platform asset locator rejected", status_code=400
    )
    report = work.inspect(client)
    assert report["phase"] == "report_ready"
    assert report["preview_assets_missing"] == 1
    assert {value for key, value in storage.items() if "/workspace-assets/" in key} == {
        b"first",
        b"second",
    }
    html = storage[report["report_path"]]
    assert b"/workspace/runs/eval/one/trajectory.json:images/photo.jpg" in html
    assert b"/workspace/runs/eval/two/trajectory.json:images/photo.jpg" in html


@pytest.mark.parametrize(
    "sample_key,predictions_key,answer_key",
    [
        ("sample_path", "predictions_path", "prediction"),
        ("dataset_path", "result_predictions_path", "raw_response"),
        (None, "predictions_path", "prediction"),
    ],
)
def test_sdk_baseline_imports_all_predictions_beyond_preview(
    environment, sample_key, predictions_key, answer_key
):
    _, storage, _, _ = environment
    storage["/data/baseline.jsonl"] = b'{"id":"first"}\n{"id":"second"}\n'
    root = "/evaluations/output/runs/80"
    storage[f"{root}/.runner/result.json"] = json.dumps(
        {predictions_key: "predictions.jsonl"}
    ).encode()
    additional = (
        {"prediction": {"result": "fail"}} if answer_key == "raw_response" else {}
    )
    storage[f"{root}/predictions.jsonl"] = b"\n".join(
        json.dumps(
            {**additional, "id": sample, answer_key: answer, "weighted_score": score}
        ).encode()
        for sample, answer, score in (
            ("first", "answer 1", 1),
            ("second", "answer 2", 0),
        )
    )
    report = "/evaluations/reports/run-80"
    dataset = "/workspace/data/baseline.jsonl"
    if sample_key is None:
        storage[f"{report}/metrics.json"] = json.dumps({"dataset": dataset}).encode()
    baseline = import_sdk_baseline(
        {
            "kind": "baseline",
            "status": "completed",
            "config": {
                "sample_data": json.dumps({sample_key: dataset})
                if sample_key is not None
                else f"验证集：{dataset}。使用整份数据。",
                "model_path": "/workspace/models/base",
                "rubric": "Frozen rubric",
            },
            "receipt": {
                "phase": "report_ready",
                "task_status": "Succeeded",
                "run_id": 80,
                "task_id": 1706,
                "report_path": f"{report}/report.html",
            },
        },
        "cn-east-1#pre2",
        storage,
    )
    assert baseline and baseline.sample_ids == ("first", "second")
    assert baseline.request.dataset_path == "/data/baseline.jsonl"
    assert b"answer 2" in storage[f"{report}/predictions.jsonl"]


def test_atif_retry_drops_stale_401_while_waiting_for_data(environment):
    request, _, create, client = environment
    work = create(request)
    work.submit(client, "pass")
    client.evaluations.get_run.return_value = {
        "task_status": "Succeeded",
        "live": False,
    }
    client.evaluations.read_atifs.side_effect = [
        TokenError("token exchange rejected (HTTP 401)"),
        {"atifs": []},
    ]
    assert work.inspect(client)["http_status"] == 401
    waiting = work.inspect(client)
    assert waiting["phase"] == "waiting_report"
    assert waiting["reason"] == "ATIF not available"
    assert "http_status" not in waiting
    assert work.read() == waiting
    client.evaluations.create_run.assert_called_once()


@pytest.mark.parametrize("http_status", [400, 404])
def test_missing_atif_reconciles_the_same_platform_run(environment, http_status):
    request, _, create, client = environment
    work = create(request)
    work.submit(client, "pass")
    client.evaluations.get_run.return_value = {
        "task_status": "Succeeded",
        "live": False,
        "error_message": "Workflow finished without ATIF output",
    }
    client.evaluations.read_atifs.side_effect = [
        PyroMindAPIError(message="ATIF is missing", status_code=http_status),
        {"atifs": [{"atif": {"steps": []}}]},
    ]
    waiting = work.inspect(client)
    assert waiting["phase"] == "waiting_report" and waiting["run_id"] == 8
    assert waiting["stage"] == "read_atifs" and waiting["http_status"] == http_status
    assert work.read() == waiting
    delivered = work.inspect(client)
    assert delivered["phase"] == "report_ready" and delivered["run_id"] == 8
    assert "http_status" not in delivered
    client.evaluations.create_run.assert_called_once()


@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        (EvaluationStorageUnavailableError, "Storage report upload failed"),
        (
            EvaluationStorageAuthenticationError,
            "Update the platform login to publish the evaluation report",
        ),
    ],
)
def test_storage_failure_keeps_platform_run_for_delivery_retry(
    environment, monkeypatch, failure, reason
):
    request, storage, create, client = environment
    work = create(request)
    work.submit(client, "pass")
    client.evaluations.get_run.return_value = {
        "task_status": "Succeeded",
        "live": False,
    }
    client.evaluations.read_atifs.return_value = {"atifs": [{"atif": {"steps": []}}]}
    write = storage.write
    monkeypatch.setattr(
        storage,
        "write",
        Mock(side_effect=failure("storage down")),
    )
    waiting = work.inspect(client)
    assert waiting["phase"] == "waiting_report"
    assert waiting["reason"] == reason
    assert waiting["task_status"] == "Succeeded" and waiting["run_id"] == 8
    client.evaluations.update_job.assert_not_called()

    monkeypatch.setattr(storage, "write", write)
    delivered = work.inspect(client)
    assert delivered["phase"] == "report_ready" and "reason" not in delivered
    assert delivered["report_path"] == "/evaluations/reports/run-8/report.html"
    client.evaluations.create_run.assert_called_once()


@pytest.mark.parametrize(
    "layout", ["single-turn", "multi-turn", "multimodal", "pcb", "defect", "web-agent"]
)
def test_self_contained_layout(layout):
    records = [{"atif": {"steps": [], "extra": {"eval": {"task": "</script><x>"}}}}]
    local = render_evaluation(layout, records, hosted=False)
    assert "registerLayout" in local and r"\u003c/script>" in local
    assert len(render_evaluation(layout, [], hosted=True).encode()) < 2 * 1024 * 1024


def test_evaluation_html_checks_viewer_structure_and_javascript():
    html = render_evaluation("defect", [], hosted=True)
    with pytest.raises(InvalidEvaluationHtml, match="unique viewer"):
        validate_evaluation_html(
            html.replace('id="view"', 'id="missing"'), "defect", hosted=True, records=[]
        )
    with pytest.raises(InvalidEvaluationHtml, match="SyntaxError"):
        validate_evaluation_html(
            html.replace("<script>", "<script>const = ;", 1),
            "defect",
            hosted=True,
            records=[],
        )


@pytest.mark.parametrize("asset", ["images/a.jpg", "image-01", "assets/preview.jpg"])
def test_report_assets_copy_from_the_owner_mount_before_sdk_download(
    environment, asset
):
    _, storage, _, client = environment
    path = "/workspace/evaluations/output/runs/8/atif/sample/atif.json"
    records = [{"path": path, "atif": {"extra": {"image": asset}}}]
    source = f"/evaluations/output/runs/8/atif/sample/{asset}"
    copied = Mock(return_value={source})
    result, missing = stage_report_assets(
        client, storage, 8, "/evaluations/reports/run-8", records, copy_assets=copied
    )
    target = result[f"{path}:{asset}"]
    copied.assert_called_once_with({source: f"/evaluations/reports/run-8/{target}"})
    client.evaluations.read_asset.assert_not_called()
    assert missing == 0


@pytest.mark.parametrize(
    "path",
    [
        "/workspace/evaluations/output/runs/8/atif/sample/atif.json",
        "/evaluations/output/runs/8/atif/sample/atif.json",
        "atif/sample/atif.json",
    ],
)
@pytest.mark.parametrize("mounted_copy", [False, True])
def test_report_assets_resolve_platform_rewritten_run_root_references(
    environment, path, mounted_copy
):
    _, storage, _, client = environment
    asset = "assets/image.jpg"
    source = "/evaluations/output/runs/8/assets/image.jpg"
    storage[source] = b"original-image"
    client.evaluations.read_asset.side_effect = PyroMindAPIError(
        "not found", status_code=404
    )
    records = [{"path": path, "atif": {"extra": {"image": asset}}}]
    first_mount = path.startswith("/workspace/")
    copier = (
        Mock(side_effect=[set(), {source}] if first_mount else [{source}])
        if mounted_copy
        else None
    )
    result, missing = stage_report_assets(
        client, storage, 8, "/reports/run-8", records, copy_assets=copier
    )
    target = result[f"{path}:{asset}"]
    assert missing == 0
    if copier:
        assert copier.call_count == (2 if first_mount else 1)
        assert copier.call_args.args == ({source: f"/reports/run-8/{target}"},)
        client.evaluations.read_asset.assert_not_called()
    else:
        assert storage[f"/reports/run-8/{target}"] == b"original-image"


def test_shared_run_asset_is_written_for_every_report_target(environment):
    _, storage, _, client = environment
    source = "/evaluations/output/runs/8/assets/shared.jpg"
    storage[source] = b"shared-image"
    client.evaluations.read_asset.side_effect = PyroMindAPIError(
        "not found", status_code=404
    )
    records = [
        {
            "path": f"/workspace/evaluations/output/runs/8/atif/{index}/atif.json",
            "atif": {"extra": {"image": "assets/shared.jpg"}},
        }
        for index in range(2)
    ]

    def copy_assets(files):
        copied = set()
        for src, target in files.items():
            if src in storage:
                storage[target] = storage[src]
                copied.add(src)
        return copied

    assets, missing = stage_report_assets(
        client, storage, 8, "/reports/run-8", records, copy_assets=copy_assets
    )
    assert missing == 0
    assert len(assets) == 2
    assert all(
        storage[f"/reports/run-8/{target}"] == b"shared-image"
        for target in assets.values()
    )


def test_report_uses_run_root_for_platform_published_assets(environment):
    request, storage, create, client = environment
    work = create(request)
    work.submit(client, "pass")
    atif_path = "/workspace/evaluations/output/runs/8/atif/sample/atif.json"
    asset = f"assets/asset_{'a' * 32}"
    published = f"/workspace/evaluations/output/runs/8/{asset}"
    client.evaluations.get_run.return_value = {
        "task_status": "Succeeded",
        "live": False,
    }
    client.evaluations.read_atifs.return_value = {
        "atifs": [
            {"path": atif_path, "atif": {"steps": [], "extra": {"image": asset}}}
        ],
    }
    copy = Mock(return_value={published.removeprefix("/workspace")})
    validate = Mock(return_value={"engine": "chromium"})
    result = work.inspect(client, copy_assets=copy, validate_html=validate)

    assert result["phase"] == "report_ready"
    candidate = validate.call_args.args[0]
    key = f"{atif_path}:{asset}"
    assert candidate.hosted_asset_paths == {key: published}
    assert candidate.storage_assets[key].startswith("workspace-assets/")
    assert published in candidate.hosted
    copy.assert_called_once_with(
        {
            published.removeprefix(
                "/workspace"
            ): f"/evaluations/reports/run-8/{candidate.storage_assets[key]}"
        }
    )
    client.evaluations.read_asset.assert_not_called()


@pytest.mark.parametrize("suffix", ["", ".jpg"])
def test_report_shares_run_assets_across_nested_trajectories(environment, suffix):
    _, storage, _, client = environment
    root = "/evaluations/output/runs/8"
    asset = f"assets/asset_58abcb669ed845a32aad75718645edaa{suffix}"
    paths = [f"/workspace{root}/atif/{name}/atif.json" for name in ("a", "b")]
    records = [{"path": path, "atif": {"extra": {"image": asset}}} for path in paths]
    source = f"{root}/{asset}"
    copied = Mock(return_value={source})
    result, missing = stage_report_assets(
        client, storage, 8, "/evaluations/reports/run-8", records, copy_assets=copied
    )
    target = result[f"/workspace{source}"]
    assert all(result[f"{path}:{asset}"] == target for path in paths)
    copied.assert_called_once_with({source: f"/evaluations/reports/run-8/{target}"})
    client.evaluations.read_asset.assert_not_called()
    assert missing == 0


def test_extensionless_images_require_explicit_image_context():
    records = [
        {
            "atif": {
                "steps": [
                    {
                        "content": [
                            {"type": "image", "path": "image-01"},
                            {"type": "image_url", "image_url": {"url": "image-02"}},
                            {"type": "image", "source": {"path": "image-03"}},
                            {"type": "input_image", "src": "media/hash"},
                            {"type": "text", "path": "ordinary-file"},
                            {"type": "image", "path": "../outside"},
                            {"type": "image", "path": "/tmp/outside"},
                            {"type": "image", "url": "https://external/image"},
                        ]
                    }
                ],
                "extra": {
                    "image": "/workspace/media/hash",
                    "screenshot": "screenshot-no-suffix",
                    "path": "ordinary-path",
                    "url": "ordinary-url",
                    "image_url": "/workspace/../outside",
                },
            }
        }
    ]
    assert report_media_paths(records) == {
        "image-01",
        "image-02",
        "image-03",
        "media/hash",
        "/workspace/media/hash",
        "screenshot-no-suffix",
    }


def test_only_stage_run_or_workspace_media():
    records = [
        {
            "atif": {
                "image": "../run.png",
                "steps": [
                    {"source": {"path": "a/b.png"}},
                    {"url": "https://x/image.png"},
                    {"image": "/tmp/unsafe.png"},
                    {"image": "/workspace/../tmp/unsafe.png"},
                    {"image": "/workspace//unsafe.png"},
                    {"image": "/workspace/good.png"},
                ],
            }
        }
    ]
    assert report_media_paths(records) == {"a/b.png", "/workspace/good.png"}


def test_gpu_transport_failure_precedes_both_posts(environment):
    request, _, create, client = environment
    client.get_gpu_info.side_effect = ConnectionError("preflight unavailable")
    with pytest.raises(ConnectionError):
        create(request).submit(client, "pass")
    client.evaluations.create_job.assert_not_called()
    client.evaluations.create_run.assert_not_called()


def test_external_model_skips_gpu_and_still_returns_run_id(environment):
    request, _, create, client = environment
    request = request.model_copy(
        update={
            "inference_mode": "external",
            "model": "pcb",
            "openai_endpoint": "https://model.example/v1",
        }
    )
    result = create(request).submit(client, "pass")
    client.get_gpu_info.assert_not_called()
    assert result["run_id"] == 8
    assert client.evaluations.create_job.call_args.args[0].extra_params == {
        "inference_mode": "external",
        "output_path_mode": "auto",
        "openai_endpoint": "https://model.example/v1",
        "model": "pcb",
        "checkpoint_step": request.step,
    }


def test_preflight_distinguishes_tls_from_platform_authorization(environment):
    _, _, _, client = environment
    client.evaluations.cluster = "cn-east-1#pre2"
    client.evaluations.base_url = "https://pre2-api-portal.pyromind.ai/api/v1"
    transport = TokenError("redacted transport diagnostic")
    transport.__cause__ = SSLError("private exception")
    client.get_gpu_info.side_effect = transport
    client.evaluations.list_jobs.side_effect = PyroMindAPIError(
        "Unauthorized", status_code=401
    )
    result = check_evaluation_routes(client)
    assert result["gpu"] == {"stage": "token_exchange", "error": "SSLError"}
    assert result["jobs"]["stage"] == "jobs"
    assert result["jobs"]["http_status"] == 401
    assert "private exception" not in str(result)
    client.evaluations.create_run.assert_not_called()


def test_create_run_token_failure_resumes_existing_job(environment):
    request, _, create, client = environment
    work = create(request)
    client.evaluations.create_run.side_effect = [
        TokenError("token exchange rejected (HTTP 401)"),
        {"id": 8},
    ]
    blocked = work.submit(client, "pass")
    assert blocked["stage"] == "token_exchange"
    assert blocked["job_id"] == 31
    assert blocked["http_status"] == 401
    assert work.submit(client, None)["run_id"] == 8
    client.evaluations.create_job.assert_called_once()
    client.evaluations.list_runs.assert_not_called()


def test_create_job_failure_remains_visible_while_reconciling(environment):
    request, _, create, client = environment
    work = create(request)
    client.evaluations.create_job.side_effect = PyroMindAPIError(
        "gateway response", status_code=503
    )
    client.evaluations.list_jobs.return_value = {"items": []}

    first = work.submit(client, "pass")
    pending = work.submit(client, None)
    assert first["http_status"] == 503
    assert pending["reason"] == "Job submission awaits reconciliation"
    assert pending["submission_failure"]["http_status"] == 503
    assert pending["submission_failure"]["stage"] == "create_job"
    client.evaluations.create_job.assert_called_once()


@pytest.mark.parametrize("existing", [False, True])
def test_lost_job_response_waits_for_exact_absence_before_retry(environment, existing):
    request, _, create, client = environment
    api = client.evaluations
    api.create_job.side_effect = [
        PyroMindAPIError("connection lost", status_code=None),
        {"id": 32},
    ]
    api.list_jobs.return_value = {"items": [], "total": 0}
    work = create(request)
    first = work.submit(client, "pass")
    with patch("time.time", return_value=100):
        assert work.submit(client, None)["phase"] == "creating_job"
    api.create_job.assert_called_once()
    if existing:
        api.list_jobs.return_value = {
            "items": [{"name": "different", "id": 42}],
            "total": 1,
        }
    with patch("time.time", return_value=200):
        result = create(request).submit(client, None)
    api.list_jobs.assert_called_with(out_id=first["out_id"])
    if existing:
        assert result["phase"] == "creating_job"
        api.create_job.assert_called_once()
        api.create_run.assert_not_called()
    else:
        assert result["run_id"] == 8
        assert api.create_job.call_count == 2
        assert api.create_job.call_args_list[0] == api.create_job.call_args_list[1]
        api.create_run.assert_called_once_with(32)


def test_tls_eof_rechecks_exact_job_before_one_bounded_retry(environment):
    request, _, create, client = environment
    api = client.evaluations
    error = PyroMindAPIError("transport", status_code=None)
    error.__context__ = SSLError("unexpected EOF")
    api.create_job.side_effect = error
    api.list_jobs.return_value = {"items": [], "total": 0}
    first = create(request).submit(client, "pass")
    assert first["submission_failure"]["error"] == "SSLError"
    assert "delivery" not in first["submission_failure"]
    with patch("time.time", return_value=100):
        pending = create(request).submit(client, None)
    assert pending["job_missing_since"] == 100
    api.list_jobs.assert_called_with(out_id=first["out_id"])
    with patch("time.time", return_value=189):
        create(request).submit(client, None)
    api.create_job.assert_called_once()
    api.list_jobs.return_value = {"items": []}
    with patch("time.time", return_value=200):
        create(request).submit(client, None)
    api.create_job.assert_called_once()
    api.list_jobs.return_value = {"items": [], "total": 0}
    for timestamp in (210, 220, 320, 430):
        with patch("time.time", return_value=timestamp):
            result = create(request).submit(client, None)
    assert result["phase"] == "failed"
    assert api.create_job.call_count == 2
    assert api.create_job.call_args_list[0] == api.create_job.call_args_list[1]
    api.create_run.assert_not_called()


def test_tls_eof_adopts_late_job_without_posting_again(environment):
    request, _, create, client = environment
    api = client.evaluations
    error = PyroMindAPIError("transport", status_code=None)
    error.__context__ = SSLError("unexpected EOF")
    api.create_job.side_effect = error
    work = create(request)
    first = work.submit(client, "pass")
    api.list_jobs.return_value = {"items": [], "total": 0}
    work.submit(client, None)
    api.list_jobs.return_value = {
        "items": [{"out_id": first["out_id"], "name": work.job_name, "id": 81}],
        "total": 1,
    }
    assert create(request).submit(client, None)["run_id"] == 8
    api.create_job.assert_called_once()
    api.create_run.assert_called_once_with(81)


def test_missing_job_retry_is_bounded_and_never_repeats_a_run(environment):
    request, _, create, client = environment
    api = client.evaluations
    api.create_job.side_effect = PyroMindAPIError("connection lost", status_code=None)
    api.list_jobs.return_value = {"items": [], "total": 0}
    create(request).submit(client, "pass")
    for timestamp in (100, 120, 200, 220, 320):
        with patch("time.time", return_value=timestamp):
            result = create(request).submit(client, None)
    assert result["phase"] == "failed"
    assert api.create_job.call_count == 2
    api.create_run.assert_not_called()


@pytest.mark.parametrize("legacy", [False, True])
def test_resume_uncertain_job_reuses_the_existing_platform_job(environment, legacy):
    request, _, create, client = environment
    work = create(request)
    client.evaluations.create_job.side_effect = PyroMindAPIError(
        "gateway response", status_code=503
    )
    work.submit(client, "pass")
    receipt = work.read()
    if legacy:
        receipt.pop("out_id")
        write_receipt(work.receipt, receipt)
    client.evaluations.list_jobs.return_value = {
        "items": [{"name": work.job_name, "id": 31}, {"name": "another", "id": 32}]
    }

    assert create(request).submit(client, None)["run_id"] == 8
    client.evaluations.list_jobs.assert_called_once_with(
        search_key=work.job_name, out_id=receipt.get("out_id")
    )
    client.evaluations.create_job.assert_called_once()
    client.evaluations.create_run.assert_called_once_with(31)


def test_sdk_task_id_reconciles_kafka_with_owner_and_route(environment, tmp_path):
    request, _, create, client = environment
    work = create(request)
    client.evaluations.create_run.return_value = {
        "id": 69,
        "task_id": 1639,
        "user_id": 10000633,
    }
    receipt = work.submit(client, "pass")
    assert receipt["task_id"] == 1639 and receipt["workflow_id"] is None

    wake = Mock()
    store = CheckpointEvaluations(tmp_path, on_event=wake)
    scope = dict(
        owner="account",
        conversation="conversation",
        project="project",
        route="cn-east-1#pre2",
    )
    attempt, _ = store.register(
        **scope,
        training_run="train",
        node="eval",
        checkpoint="/workspace/ck-1",
        step=1,
        kind="checkpoint",
        attempt=1,
        config={},
    )
    store.record(attempt, receipt)
    event: dict[str, Any] = dict(
        route=scope["route"],
        owner="10000633",
        workflow_id="1639",
        message_id="event-1",
        node="infer",
        payload={"status": "Succeeded"},
    )
    assert not store.add_event(**{**event, "route": "cn-east-1"})
    assert not store.add_event(**{**event, "owner": scope["owner"]})
    assert not store.add_event(**{**event, "owner": "other"})
    wake.assert_not_called()
    assert store.add_event(**event)
    assert store.add_event(**event)
    wake.assert_called_once_with("conversation")
    assert store.add_event(
        **{
            **event,
            "workflow_id": "wf-eval-69",
            "task_id": "1639",
            "message_id": "event-2",
        }
    )
    store.record(attempt, {**receipt, "workflow_id": "wf-eval-69"})
    assert store.add_event(**{**event, "message_id": "event-3"})
    assert not store.add_event(
        **{
            **event,
            "workflow_id": "wrong-workflow",
            "task_id": "1639",
            "message_id": "event-4",
        }
    )
    assert store.attempts(**scope)[0]["status"] == "running"
    retry: dict[str, Any] = dict(
        **scope,
        training_run="train",
        node="eval",
        checkpoint="/workspace/ck-1",
        step=1,
        kind="checkpoint",
        attempt=2,
        config={},
    )
    with pytest.raises(ValueError, match="attempt 1 is still active"):
        store.register(**retry)
    store.record(attempt, {**receipt, "task_status": "Pending"})
    assert store.attempts(**scope)[0]["status"] == "waiting"
    with pytest.raises(ValueError, match="attempt 1 is still active"):
        store.register(**retry)
    store.record(attempt, {**receipt, "phase": "failed"})
    new_attempt, _ = store.register(**retry)
    assert new_attempt != attempt


def test_retry_supersedes_only_unsubmitted_waiting_attempts(tmp_path):
    store = CheckpointEvaluations(tmp_path)
    scope = dict(
        owner="user", conversation="conversation", project="project", route="pre2"
    )
    config: dict[str, Any] = dict(
        **scope,
        training_run="train",
        node="eval",
        checkpoint="/workspace/ck-1",
        step=1,
        kind="checkpoint",
        attempt=1,
        config={"gpu_product": "H20"},
    )
    key, worker = store.register(**config)
    store.record(key, {"status": "waiting", "reason": "gpu_unavailable"})
    next_key, next_worker = store.register(
        **{**config, "attempt": 2, "config": {"gpu_product": "NVIDIA-H20"}}
    )
    assert worker == next_worker and key != next_key
    terminal = store.terminal_receipt(key)
    assert terminal is not None and terminal["reason"] == "superseded"
    assert store.terminal_receipt(next_key) is None
    store.record(key, {"phase": "submitted", "run_id": 99})
    assert [row["status"] for row in store.attempts(**scope)] == ["failed", "waiting"]


def test_checkpoint_watch_is_idempotent_and_skips_bad_manifests(tmp_path):
    store = CheckpointEvaluations(tmp_path)
    storage = Storage()
    scope = dict(
        owner="user", conversation="conversation", project="project", route="pre2"
    )
    store.watch(
        **scope,
        training_run="train",
        training_node="sft",
        directory="/workspace/train",
        config={
            "training_run": "train",
            "node_id": "eval",
            "recipe": "pcb",
            "rubric": "JSON",
            "sample_data": "/workspace/data.jsonl",
            "gpu_product": "NVIDIA-H20",
        },
    )
    (watch,) = store.watches("user", "pre2", conversation="conversation")
    store.watch(**watch)
    with pytest.raises(ValueError, match="operation=submit"):
        store.watch(
            **{**watch, "config": {**watch["config"], "sample_data": "/other.jsonl"}}
        )
    assert store.watches("user", "pre2", conversation="conversation") == [watch]
    evidence = {
        "training_run": "train",
        "training_node": "sft",
        "step": 4,
        "checkpoint": "/workspace/train/checkpoint-4",
        "model_path": "/workspace/models/step-4",
    }
    storage.write(
        "/train/checkpoint-2/checkpoint-ready.json", json.dumps(evidence).encode()
    )
    storage.write(
        "/train/checkpoint-4/checkpoint-ready.json", json.dumps(evidence).encode()
    )
    for _ in range(2):
        assert refresh_watch(store, watch, storage) == ["checkpoint-2"]
    (row,) = store.attempts(**scope)
    assert row["step"] == 4 and row["status"] == "waiting"
    assert row["config"]["model_path"] == "/workspace/models/step-4"
    assert store.remember_watch_steps(watch, {4, 6}) == {4, 6}
    restarted = CheckpointEvaluations(tmp_path)
    current_steps = {4, 8}
    observed = restarted.remember_watch_steps(watch, current_steps)
    assert observed == {4, 6, 8}
    record_missing_checkpoints(restarted, watch, observed - current_steps)
    record_missing_checkpoints(restarted, watch, observed - current_steps)
    remaining, missing = restarted.attempts(**scope)
    assert (remaining["step"], remaining["status"]) == (4, "waiting")
    assert (missing["step"], missing["status"]) == (6, "failed")
    assert missing["receipt"]["error"] == "Saved checkpoint disappeared before Eval"


@pytest.mark.parametrize("unavailable", [False, True])
def test_remote_manifest_reads_overlap_but_reconcile_in_order(
    tmp_path, monkeypatch, unavailable
):
    store = CheckpointEvaluations(tmp_path)
    storage = Storage()
    scope = dict(owner="u", conversation="c", project="p", route="r")
    store.watch(
        **scope,
        training_run="train",
        training_node="sft",
        directory="/workspace/run",
        config=dict(
            training_run="train",
            node_id="eval",
            recipe="fixed",
            rubric="json",
            sample_data="/workspace/data.jsonl",
            gpu_product="NVIDIA-H20",
        ),
    )
    [watch] = store.watches("u", "r", conversation="c")
    barrier = Barrier(3, timeout=4)

    def read(path):
        step = int(path.split("/")[2].split("-")[1])
        assert path == f"/run/checkpoint-{step}/checkpoint-ready.json"
        barrier.wait()
        if step == 1 and unavailable:
            raise EvaluationStorageUnavailableError("temporary", retryable=True)
        checkpoint = f"/workspace/run/checkpoint-{step}"
        return json.dumps(
            dict(
                training_run="train",
                training_node="sft",
                step=step,
                checkpoint=checkpoint,
                model_path=checkpoint,
            )
        ).encode()

    monkeypatch.setattr(storage, "parallel_evaluation_io", True, raising=False)
    monkeypatch.setattr(storage, "read", read)
    if unavailable:
        with pytest.raises(EvaluationStorageUnavailableError):
            refresh_watch(store, watch, storage, steps={1, 2, 3})
    else:
        assert not refresh_watch(store, watch, storage, steps={1, 2, 3})
    assert [r["step"] for r in store.attempts(**scope)] == (
        [2, 3] if unavailable else [1, 2, 3]
    )
    assert store.summary(watch) is None


@pytest.mark.parametrize("kind", ["full", "lora"])
def test_native_checkpoint_starts_each_evaluation_after_its_own_model_is_ready(
    tmp_path, kind
):
    store = CheckpointEvaluations(tmp_path)
    storage = Storage()
    scope = dict(
        owner="user", conversation="conversation", project="project", route="pre2"
    )
    store.watch(
        **scope,
        training_run="project:sft:1",
        training_node="sft",
        directory="/workspace/train",
        config={
            "managed": True,
            "training_run": "project:sft:1",
            "node_id": "eval",
            "recipe": "fixed",
            "rubric": "JSON",
            "sample_data": "/workspace/data.jsonl",
            "gpu_product": "NVIDIA-H20",
        },
    )
    [watch] = store.watches("user", "pre2", conversation="conversation")
    nodes = [
        {
            "id": "trainer",
            "data": {
                "nodeType": "ModelTrainSFTNode",
                "config": {"output_path": "/workspace/train"},
            },
        },
        {
            "id": "base",
            "data": {
                "nodeType": "ModelConfigBuilderNode",
                "config": {"model_path": "/workspace/base"},
            },
        },
        {"id": "adapter", "data": {"nodeType": "LoraConfigBuilderNode"}},
    ]
    edges = [
        {"source": "base", "target": "trainer", "targetHandle": "model_config"},
    ]
    if kind == "lora":
        edges.append(
            {"source": "adapter", "target": "trainer", "targetHandle": "lora_config"}
        )
    producer = checkpoint_producer({"nodes": nodes, "edges": edges})
    assert producer.kind == kind
    if kind == "lora":
        assert producer.base_model == "/workspace/base"
    expected = {
        18: "/workspace/train/checkpoint-18" + ("/merged" if kind == "lora" else ""),
        36: "/workspace/train/checkpoint-36" + ("/merged" if kind == "lora" else ""),
    }
    merged = {36}  # Step 36 can become ready before the merge for step 18.
    merge = Mock(side_effect=lambda _, step: expected[step] if step in merged else None)
    for step in expected:
        path = f"/train/checkpoint-{step}"
        if kind == "full":
            storage.write(f"{path}/config.json", b"{}")
            storage.write(f"{path}/model.safetensors", b"weights")
        else:
            storage.write(f"{path}/adapter_config.json", b"{}")
            storage.write(f"{path}/adapter_model.safetensors", b"weights")
    assert (
        refresh_watch(store, watch, storage, producer=producer, prepare_adapter=merge)
        == []
    )
    assert store.attempts(**scope) == []
    storage.write("/train/checkpoint-36/trainer_state.json", b'{"global_step":36}')
    refresh_watch(store, watch, storage, producer=producer, prepare_adapter=merge)
    [row] = store.attempts(**scope)
    assert row["step"] == 36 and row["config"]["model_path"] == expected[36]
    assert comparison_evidence(watch, [row], {18, 36}) is None
    storage.write("/train/checkpoint-18/trainer_state.json", b'{"global_step":18}')
    refresh_watch(store, watch, storage, producer=producer, prepare_adapter=merge)
    if kind == "lora":
        assert len(store.attempts(**scope)) == 1
        merged.add(18)
    for _ in range(2):
        refresh_watch(store, watch, storage, producer=producer, prepare_adapter=merge)
    rows = store.attempts(**scope)
    assert {row["step"]: row["config"]["model_path"] for row in rows} == expected
    if kind == "full":
        merge.assert_not_called()
    assert all(
        f"/train/checkpoint-{step}/checkpoint-ready.json" in storage
        for step in expected
    )
    for item in rows:
        step = item["step"]
        store.record(
            item["id"],
            {
                "phase": "report_ready",
                "run_id": step,
                "report_path": f"/report/{step}",
                "verified_execution": {
                    "run_id": step,
                    "training_run": watch["training_run"],
                    "stage": item["node"],
                    "step": step,
                    "checkpoint": item["checkpoint"],
                    "model_path": expected[step],
                },
            },
        )
    rows = store.attempts(**scope)
    reports = comparison_evidence(watch, rows, {18, 36})
    assert reports is not None
    assert checkpoint_comparison_error(watch, reports) is None
    assert comparison_evidence(watch, rows, {18, 36, 54}) is None
    for key in ("script_sha256", "verified_sample_ids_sha256"):
        incomplete = [{**reports[0], key: "a" * 64}, reports[1]]
        assert checkpoint_comparison_error(watch, incomplete)
    for field, value, step in (("model_path", expected[36], 18), ("run_id", 36, 36)):
        invalid = {**reports[0]["verified_execution"], field: value}
        with pytest.raises(ValueError, match=rf"{step}.*重试"):
            deliver_checkpoint_comparison(
                storage,
                watch,
                [{**reports[0], "verified_execution": invalid}, reports[1]],
                {"selected_step": 36, "summary": "Step 36", "findings": []},
            )
    next(row for row in rows if row["step"] == 18)["receipt"]["run_id"] = 999
    mismatched = comparison_evidence(watch, rows, {18, 36})
    assert mismatched is not None
    assert "18" in (checkpoint_comparison_error(watch, mismatched) or "")
    result = deliver_checkpoint_comparison(
        storage,
        watch,
        reports,
        {"selected_step": 36, "summary": "Step 36", "findings": []},
    )
    store.record_summary(watch, result)
    receipt = store.summary(watch)
    assert receipt is not None and receipt["selected_model"] == expected[36]
    assert result["path"] in storage


@pytest.mark.parametrize("model_type", ["qwen3", "qwen3_vl"])
def test_full_qwen_checkpoint_exports_legacy_metadata_before_inference(
    environment, model_type
):
    request, _, _, _ = environment
    directory = "/workspace/train"
    checkpoint = f"{directory}/checkpoint-{request.step}"
    path = checkpoint.removeprefix("/workspace")
    request = request.model_copy(
        update={"checkpoint": checkpoint, "model_path": checkpoint}
    )
    watch = {
        "training_run": request.training_run,
        "training_node": "sft",
        "directory": directory,
        "config": {"node_id": request.node_id, "managed": True},
    }
    metadata = {
        "checkpoint-ready.json": {
            "training_run": request.training_run,
            "training_node": watch["training_node"],
            "step": request.step,
            "checkpoint": checkpoint,
            "model_path": checkpoint,
        },
        "config.json": {"model_type": model_type, "transformers_version": "5.2.0"},
        "tokenizer_config.json": {
            "eos_token": "<|im_end|>",
            "extra_special_tokens": ["<|im_end|>", "<|image_pad|>"],
            "additional_special_tokens": ["<|im_end|>"],
        },
        "processor_config.json": {
            "processor_class": "Qwen3VLProcessor",
            "image_processor": {"patch_size": 16, "merge_size": 2},
            "video_processor": {"fps": 2},
        },
    }
    storage = Storage(
        {
            f"{path}/{name}": json.dumps(value).encode()
            for name, value in metadata.items()
        }
    )
    storage.write(f"{path}/tokenizer.json", b"original tokenizer")
    storage.write(f"{path}/model.safetensors", b"original weights")
    original = dict(storage)

    prepare_full_checkpoint_for_inference(
        storage, {**watch, "training_run": "unrelated"}, request
    )
    assert storage == original
    prepare_full_checkpoint_for_inference(storage, watch, request)
    assert json.loads(storage[f"{path}/tokenizer_config.json"]) == {
        "eos_token": "<|im_end|>",
        "additional_special_tokens": ["<|im_end|>", "<|image_pad|>"],
    }
    image = f"{path}/preprocessor_config.json"
    video = f"{path}/video_preprocessor_config.json"
    if model_type == "qwen3_vl":
        assert json.loads(storage[image]) == {
            "patch_size": 16,
            "merge_size": 2,
            "processor_class": "Qwen3VLProcessor",
        }
        assert json.loads(storage[video]) == {
            "fps": 2,
            "processor_class": "Qwen3VLProcessor",
        }
    else:
        assert image not in storage and video not in storage
    for name in (
        "checkpoint-ready.json",
        "processor_config.json",
        "tokenizer.json",
        "model.safetensors",
    ):
        assert storage[f"{path}/{name}"] == original[f"{path}/{name}"]
    storage.write(video, b'{"fps": 5}')
    prepared = dict(storage)
    prepare_full_checkpoint_for_inference(storage, watch, request)
    assert storage == prepared


def test_frozen_metric_order_rejects_a_disagreeing_selection(tmp_path):
    ledger, storage = CheckpointEvaluations(tmp_path), Storage()
    scope = {"owner": "owner", "conversation": "scope", "route": "pre2"}
    watch = {
        **scope,
        "project": "project",
        "training_run": "train",
        "config": {"node_id": "eval"},
    }
    order = ["macro_f1", "fail_recall", "box_f1"]
    reports = [
        {
            "attempt_id": str(step),
            "step": step,
            "checkpoint": f"/workspace/checkpoint-{step}",
            "model_path": f"/workspace/model-{step}",
            "status": "completed",
            "metrics": dict(zip(order, values, strict=True), ranking_order=order),
        }
        for step, values in ((9, (0.283, 0.294, 0.052)), (18, (0.272, 0.735, 0.19)))
    ]
    result = {"selected_step": 18, "summary": "Higher fail recall", "findings": []}
    ledger.record_summary(watch, {**result, "reports": reports})
    assert ledger.has_active_attempts(**scope)
    with pytest.raises(ValueError, match="frozen checkpoint ranking order"):
        deliver_checkpoint_comparison(storage, watch, reports, result)
    assert not storage

    corrected = deliver_checkpoint_comparison(
        storage,
        watch,
        reports,
        {**result, "selected_step": 9, "summary": "Higher Macro-F1"},
    )
    ledger.record_summary(watch, corrected)
    assert corrected["ranking_order"] == order
    assert corrected["selected_model"] == "/workspace/model-9"
    assert not corrected["path"].endswith("/comparison.json")
    assert not ledger.has_active_attempts(**scope)


def test_checkpoint_comparison_retains_prior_report_when_unranked_eval_is_retried():
    storage = Storage()
    watch = {"training_run": "train", "config": {"node_id": "eval"}}
    rows = [
        {
            "attempt_id": f"attempt-{step}",
            "step": step,
            "checkpoint": f"/workspace/checkpoint-{step}",
            "model_path": f"/workspace/model-{step}",
            "status": "completed",
            "metrics": {"macro_f1": 0.5},
        }
        for step in (9, 18)
    ]
    first = deliver_checkpoint_comparison(
        storage, watch, rows, {"selected_step": 9, "summary": "First", "findings": []}
    )
    retried = [{**rows[0], "attempt_id": "step-9-retry"}, rows[1]]
    selection = {"selected_step": 18, "summary": "Retried", "findings": []}
    second = deliver_checkpoint_comparison(storage, watch, retried, selection)

    assert second["path"] != first["path"]
    assert json.loads(storage.read(first["path"]))["selected_step"] == 9
    assert json.loads(storage.read(second["path"]))["selected_step"] == 18
    assert deliver_checkpoint_comparison(storage, watch, retried, selection) == second


def test_approved_checkpoint_order_overrides_scorer_order(tmp_path):
    ledger, storage = CheckpointEvaluations(tmp_path), Storage()
    scope = {"owner": "owner", "conversation": "scope", "route": "pre2"}
    watch = {
        **scope,
        "project": "project",
        "training_run": "train",
        "config": {"node_id": "eval"},
    }
    criteria = "Rank by Macro-F1, breaking ties by fail recall, then label accuracy."
    order = ["macro_f1", "per_class.fail.recall", "label_accuracy"]
    reports = [
        {
            "attempt_id": str(step),
            "step": step,
            "checkpoint": f"/workspace/checkpoint-{step}",
            "model_path": f"/workspace/model-{step}",
            "status": "completed",
            "metrics": {
                "ranking_order": ["label_accuracy"],
                "macro_f1": 0.4,
                "label_accuracy": accuracy,
                "per_class": {"fail": {"recall": recall}},
            },
        }
        for step, accuracy, recall in ((9, 0.4, 0.8), (18, 0.5, 0.6))
    ]
    result = {"selected_step": 18, "summary": "Selected checkpoint", "findings": []}
    with pytest.raises(ValueError, match="frozen checkpoint ranking order"):
        deliver_checkpoint_comparison(
            storage,
            watch,
            reports,
            result,
            approved_order=order,
            selection_criteria=criteria,
        )
    with pytest.raises(ValueError, match="numeric value for each metric"):
        deliver_checkpoint_comparison(
            storage,
            watch,
            reports,
            result,
            approved_order=["missing_metric"],
            selection_criteria=criteria,
        )
    comparison = deliver_checkpoint_comparison(
        storage,
        watch,
        reports,
        {**result, "selected_step": 9},
        approved_order=order,
        selection_criteria=criteria,
    )
    assert comparison["ranking_order"] == order
    assert comparison["selected_step"] == 9
    ledger.record_summary(watch, comparison)
    assert not ledger.has_active_attempts(**scope)


def test_signed_nested_ranking_reports_measured_zero_init_without_inverting(
    environment,
):
    _, storage, _, _ = environment
    watch = {"training_run": "train", "config": {"node_id": "eval"}}
    winner = {
        "attempt_id": "a",
        "status": "completed",
        "step": 42,
        "model_path": "/model",
        "checkpoint": "/checkpoint",
        "metrics": {"num_samples": 225, "defect": {"error_rate": 0.02}},
        "script_sha256": "a" * 64,
        "dataset_sha256": "b" * 64,
        "verified_sample_ids_sha256": "c" * 64,
    }
    replay = {
        "scoring_status": "scored",
        "scoring_source": "checkpoint_replay",
        "script_sha256": "a" * 64,
        "dataset_sha256": "b" * 64,
        "sample_ids_sha256": "c" * 64,
        "num_samples": 225,
        "metrics": [{"label": "defect.error_rate", "value": 0.0}],
    }
    result = {"selected_step": 42, "summary": "ready", "findings": ["original"]}
    report = deliver_checkpoint_comparison(
        storage,
        watch,
        [winner],
        result,
        approved_order=["-defect.error_rate"],
        baseline=replay,
    )
    assert report["findings"] == [
        "用本轮评分脚本复算了 Init 保存的 225 条预测。"
        "基模的 defect.error_rate 为 0.00%，第 42 步为 2.00%。",
        "original",
    ]
    assert json.loads(storage[report["path"]])["findings"] == report["findings"]
    assert result["findings"] == ["original"]


def test_approved_checkpoint_ranking_minimizes_error_rate():
    reports = [
        {
            "status": "completed",
            "step": step,
            "metrics": {"macro_f1": 0.5, "business": {"false_accept_rate": rate}},
        }
        for step, rate in ((9, 0.2), (18, 0.1))
    ]
    order = ["macro_f1", "-business.false_accept_rate"]
    assert rank_checkpoint_reports(reports, approved_order=order) == {
        "order": order,
        "eligible_steps": [18],
    }
    assert (
        rank_checkpoint_reports(
            reports,
            approved_order=[
                "business.false_accept_rate",
                "-business.false_accept_rate",
            ],
        )
        is None
    )


@pytest.mark.parametrize(
    ("classification_rubric", "json_rubric"),
    [
        ("quality_class", "json_format"),
        ("result_accuracy", "json_valid"),
        ("classification", "json"),
    ],
)
def test_checkpoint_comparison_uses_baseline_only_for_matching_samples(
    classification_rubric,
    json_rubric,
):
    path = "/init/metrics.json"
    storage = Storage(
        {
            path: json.dumps(
                {
                    "total": 100,
                    "evaluated_cases": [{"prediction": "a" * 60_000}],
                    "rubric_metrics": {
                        classification_rubric: {
                            "classification": {
                                "accuracy": 0.32,
                                "macro_f1": 0.223,
                                "confusion_matrix": {
                                    "pass": {"pass": 20},
                                    "defect": {"pass": 1, "defect": 20},
                                    "fail": {"fail": 10},
                                },
                                "per_class": {
                                    "defect": {"support": 25},
                                    "fail": {"support": 25},
                                },
                            },
                        },
                        "localization": {"localization": {"f1": 0.021}},
                        "defect_name": {"classification": {"accuracy": 0.0}},
                        json_rubric: {"valid_rate": 0.99},
                    },
                }
            ).encode(),
        }
    )
    reference = {
        "metrics_path": path,
        "num_samples": 100,
        "sample_ids_sha256": "same-samples",
        "studio_task_id": "1871",
    }
    reports = [{"status": "completed", "verified_sample_ids_sha256": "same-samples"}]
    baseline = load_checkpoint_baseline(storage, reference, reports)
    assert baseline is not None
    assert baseline["studio_task_id"] == "1871"
    assert {item["label"]: item["value"] for item in baseline["metrics"]} == {
        "evaluated_samples": 100,
        "label_accuracy": 0.32,
        "macro_f1": 0.223,
        "box_f1": 0.021,
        "name_match": 0.0,
        "json_valid_rate": 0.99,
        "false_accept_rate": 0.02,
    }
    reports[0]["verified_sample_ids_sha256"] = "different-samples"
    assert load_checkpoint_baseline(storage, reference, reports) is None


def test_scored_init_keeps_pass_rate_and_rejects_changed_data_with_same_ids():
    path = "/init/metrics.json"
    storage = Storage({path: b'{"total":2,"pass_rate":0.5,"mean_overall_score":0.6}'})
    reference = {
        "metrics_path": path,
        "num_samples": 2,
        "dataset_sha256": "original",
        "sample_ids_sha256": "ids",
    }
    report = {
        "status": "completed",
        "verified_sample_ids_sha256": "ids",
        "dataset_sha256": "original",
    }
    result = load_checkpoint_baseline(storage, reference, [report])
    assert result and {m["label"]: m["value"] for m in result["metrics"]} == {
        "evaluated_samples": 2,
        "pass_rate": 0.5,
        "mean_overall_score": 0.6,
    }
    report["dataset_sha256"] = "changed"
    assert load_checkpoint_baseline(storage, reference, [report]) is None


@pytest.mark.parametrize("case_sensitive,expected", [(True, 0.5), (False, 1.0)])
def test_unscored_init_is_scored_offline_only_with_matching_evidence(
    case_sensitive, expected
):
    raw = (
        b'{"id":"a","prediction":" yes ","sample":{"key":"a","truth":"YES"}}\n'
        b'{"id":"b","prediction":"NO","sample":{"key":"b","truth":"NO"}}\n'
    )
    checksum = hashlib.sha256(raw).hexdigest()
    ids = sample_ids_digest([{"id": "a"}, {"id": "b"}])
    reference = {
        "metrics_path": "/init/metrics.json",
        "predictions_sha256": checksum,
        "sample_ids_sha256": ids,
        "dataset_sha256": "fixed",
        "num_samples": 2,
        "id_field": "key",
    }
    path = "/evaluations/output/runs/42/predictions.jsonl"
    storage = Storage(
        {
            "/init/report.json": json.dumps(
                {
                    "status": "succeeded",
                    "scoring_status": "unscored",
                    "predictions_sha256": checksum,
                }
            ).encode(),
            "/init/predictions.jsonl": raw,
            path: b'{"id":"b","prediction":"NO"}\n{"id":"a","prediction":"YES"}\n',
        }
    )
    rule = {
        "metric": "accuracy",
        "reference_field": "truth",
        "case_sensitive": case_sensitive,
    }
    report = {
        "status": "completed",
        "verified_execution": {"run_id": 42},
        "predictions_path": "/workspace" + path,
        "verified_sample_ids_sha256": ids,
        "dataset_sha256": "fixed",
        "metrics": {"accuracy": 1.0, "exact_match_rule": rule},
    }
    before = storage.copy()
    result = load_checkpoint_baseline(storage, reference, [report])
    assert result and result["predictions_sha256"] == checksum
    assert {m["label"]: m["value"] for m in result["metrics"]} == {
        "evaluated_samples": 2,
        "accuracy": expected,
    }
    assert storage == before
    other_rule = {**rule, "case_sensitive": not case_sensitive}
    other = {**report, "metrics": {"accuracy": 1.0, "exact_match_rule": other_rule}}
    assert load_checkpoint_baseline(storage, reference, [report, other]) is None
    for change in (
        {"dataset_sha256": "another"},
        {"verified_sample_ids_sha256": None},
        {"verified_execution": {"run_id": 43}},
        {"metrics": {"accuracy": 1.0}},
        {"metrics": {"accuracy": 0.5, "exact_match_rule": rule}},
        {
            "metrics": {
                "accuracy": 1.0,
                "exact_match_rule": {**rule, "reference_field": "missing"},
            }
        },
    ):
        assert (
            load_checkpoint_baseline(storage, reference, [{**report, **change}]) is None
        )
    storage[path] = b'{"id":"a","prediction":"YES"}\n' * 2
    assert load_checkpoint_baseline(storage, reference, [report]) is None
    storage[path] = before[path]
    storage["/init/predictions.jsonl"] = raw + b"\n"
    assert load_checkpoint_baseline(storage, reference, [report]) is None


@pytest.mark.parametrize(
    ("declared_type", "base_type", "loader"),
    [
        ("qwen3vl", None, "qwen3vl"),
        ("qwen3_vl", None, "qwen3vl"),
        ("qwen3_5", None, "qwen3.5"),
        (None, "qwen3_vl", "qwen3vl"),
        (None, "qwen3_5", "qwen3.5"),
        ("auto", "qwen3_vl", "auto"),
        (None, None, "auto"),
    ],
)
def test_lora_merge_reuses_task_and_checks_deployable_output(
    tmp_path, checkpoint_merge_node_schema, declared_type, base_type, loader
):
    client, storage = Mock(), Storage()
    if base_type is not None:
        storage.write(
            "/base/config.json", json.dumps({"model_type": base_type}).encode()
        )
    client.studio.get_node_info.return_value = checkpoint_merge_node_schema
    client.studio.create.return_value = SimpleNamespace(task_id="1678")
    client.studio.get_task.return_value = SimpleNamespace(status="Running")
    context = RequestContext(
        user_id="owner",
        profile_id="echomind",
        x_cluster="cn-east-1#pre2",
    )
    producer = CheckpointProducer(
        "/workspace/train", "lora", "/workspace/base", declared_type
    )

    def prepare():
        return checkpoint_merge.prepare_checkpoint_adapter(
            client,
            context,
            storage,
            tmp_path,
            producer,
            training_task="54",
            checkpoint="/workspace/train/checkpoint-36",
            gpu_product="NVIDIA-H20",
        )

    assert prepare() is None
    client.studio.get_node_info.assert_called_once_with(names="ModelMergeLoraNode")
    workflow = client.studio.create.call_args.args[0].workflow
    config = workflow["nodes"][0]["data"]["config"]
    assert config["model_path"] == "/workspace/base"
    assert config["lora_path"] == "/workspace/train/checkpoint-36"
    assert config["model_type"] == loader
    client.studio.get_task.return_value = SimpleNamespace(
        status="Running",
        created_at="2026-12-26T08:10:00Z",
        started_at="2026-12-26T08:11:00Z",
        metadata={"unrelated": 123},
    )
    assert prepare() is None
    model = config["output_path"]
    client.studio.get_task.return_value = SimpleNamespace(
        status="Succeeded", completed_at="2026-12-26T08:12:00Z"
    )
    client.studio.get_node_output.return_value = {
        "exit_code": "0",
        "parameters": [{"name": "merged_model_path", "value": model}],
    }
    storage.write(model.removeprefix("/workspace") + "/config.json", b"{}")
    assert prepare() is None
    storage.write(model.removeprefix("/workspace") + "/model.safetensors", b"weights")
    assert prepare() == prepare() == model
    [receipt] = tmp_path.glob("*.json")
    assert json.loads(receipt.read_bytes()) == {
        "task_id": "1678",
        "status": "succeeded",
        "ready": True,
        "created_at": "2026-12-26T08:10:00Z",
        "started_at": "2026-12-26T08:11:00Z",
        "completed_at": "2026-12-26T08:12:00Z",
    }
    client.studio.create.assert_called_once()


def test_remote_adapter_checks_overlap_but_still_require_output(
    tmp_path, monkeypatch, checkpoint_merge_node_schema
):
    from pyromind_runtime.application.checkpoint_ready import _native_checkpoint

    client, storage = Mock(), Storage()
    client.studio.get_node_info.return_value = checkpoint_merge_node_schema
    client.studio.create.return_value = SimpleNamespace(task_id="51")
    producer = CheckpointProducer(
        "/workspace/train", "lora", "/workspace/base", "qwen3vl"
    )
    ctx = RequestContext(user_id="owner", x_cluster="route")
    path = "/train/checkpoint-15"
    storage[path + "/adapter_config.json"] = b"{}"
    storage[path + "/adapter_model.safetensors"] = b"weights"
    storage[path + "/trainer_state.json"] = b'{"global_step":15}'
    listing, read = storage.list, storage.read
    native, merged = Barrier(2, timeout=3), Barrier(2, timeout=3)

    def wait_list(location):
        if location == path:
            native.wait()
        elif "/merged-model-" in location:
            merged.wait()
        return listing(location)

    def read_state(location):
        if location.endswith("/trainer_state.json"):
            native.wait()
        return read(location)

    def prepare(ck, _step):
        return checkpoint_merge.prepare_checkpoint_adapter(
            client,
            ctx,
            storage,
            tmp_path,
            producer,
            training_task="23",
            checkpoint=ck,
            gpu_product="GPU",
        )

    monkeypatch.setattr(storage, "parallel_evaluation_io", True, raising=False)
    monkeypatch.setattr(storage, "list", wait_list)
    monkeypatch.setattr(storage, "read", read_state)

    def probe():
        return _native_checkpoint(
            storage,
            {"training_run": "run", "training_node": "sft"},
            producer,
            path,
            15,
            prepare,
        )

    assert probe() is None
    task = client.studio.create.call_args.args[0]
    model = task.workflow["nodes"][0]["data"]["config"]["output_path"]
    client.studio.get_task.return_value = SimpleNamespace(status="Succeeded")
    storage[model.removeprefix("/workspace") + "/config.json"] = b"{}"
    storage[model.removeprefix("/workspace") + "/model.safetensors"] = b"weights"
    returned = model + "-other"

    def output(*_):
        merged.wait()
        return {"parameters": [{"name": "merged_model_path", "value": returned}]}

    client.studio.get_node_output.side_effect = output
    assert probe() is None
    returned = model
    verified = probe()
    assert verified is not None and verified["model_path"] == model
    client.studio.create.assert_called_once()


def test_lora_merge_poll_only_skips_file_checks_for_its_own_live_task(tmp_path):
    from functools import cache

    context = RequestContext(user_id="owner", profile_id="echomind", x_cluster="east")
    checkpoint = "/workspace/run/checkpoint-36"
    api = Mock()

    def pending(task="54", lookup=None):
        return checkpoint_merge.checkpoint_merge_pending(
            context, tmp_path, task, checkpoint, lookup or api.studio.get_task
        )

    assert not pending()
    key = hashlib.sha256(f"east:54:{checkpoint}".encode()).hexdigest()
    path = tmp_path / f"{key}.json"
    path.write_text('{"creating":true}')
    assert not pending()
    path.write_text('{"task_id":"merge"}')
    assert not pending("other")
    api.studio.get_task.assert_not_called()
    for status in ("Pending", "Running"):
        api.studio.get_task.return_value = SimpleNamespace(
            status=status, created_at="2026-12-26T08:11:00Z"
        )
        assert pending()
        assert json.loads(path.read_bytes())["status"] == status.lower()
    api.studio.get_task.return_value = SimpleNamespace(status="Succeeded")
    api.studio.get_task.reset_mock()
    lookup = cache(api.studio.get_task)
    assert not pending(lookup=lookup)
    api.studio.get_node_output.return_value = {}
    assert (
        checkpoint_merge.prepare_checkpoint_adapter(
            api,
            context,
            Storage(),
            tmp_path,
            CheckpointProducer("/workspace/run", "lora", "/workspace/base"),
            training_task="54",
            checkpoint=checkpoint,
            gpu_product="Test GPU",
            lookup=lookup,
        )
        is None
    )
    api.studio.get_task.assert_called_once_with("merge")
    assert not json.loads(path.read_bytes()).get("ready")
    for status in ("Failed", "Cancelled", "Unknown"):
        api.studio.get_task.return_value = SimpleNamespace(status=status)
        assert not pending()
    api.studio.create.assert_not_called()


def test_lora_merge_retry_creates_a_separate_task_after_confirmed_failure(
    tmp_path, checkpoint_merge_node_schema
):
    client = Mock()
    client.studio.create.side_effect = [
        SimpleNamespace(task_id="first-merge"),
        SimpleNamespace(task_id="second-merge"),
    ]
    client.studio.get_node_info.return_value = checkpoint_merge_node_schema
    context = RequestContext(user_id="owner", x_cluster="cn-east-1#pre2")
    producer = CheckpointProducer("/workspace/train", "lora", "/workspace/base", "auto")

    def prepare(attempt):
        return checkpoint_merge.prepare_checkpoint_adapter(
            client,
            context,
            Storage(),
            tmp_path,
            producer,
            training_task="training-1",
            checkpoint="/workspace/train/checkpoint-10",
            gpu_product="test-gpu",
            attempt=attempt,
        )

    assert prepare(1) is None
    first_name = client.studio.create.call_args.args[0].name
    first_workflow = client.studio.create.call_args.args[0].workflow
    client.studio.get_task.return_value = SimpleNamespace(status="Failed")
    with pytest.raises(CheckpointMergeFailed):
        prepare(1)
    assert prepare(2) is None
    second_name = client.studio.create.call_args.args[0].name
    second_workflow = client.studio.create.call_args.args[0].workflow
    assert first_name != second_name
    assert first_workflow != second_workflow
    client.studio.get_task.return_value = SimpleNamespace(status="Running")
    assert prepare(2) is None
    assert client.studio.get_task.call_args.args == ("second-merge",)
    assert client.studio.create.call_count == 2
    with pytest.raises(CheckpointMergeFailed):
        prepare(1)
    assert client.studio.create.call_count == 2


@pytest.mark.parametrize("unavailable", [True, False])
def test_lora_merge_requires_authoritative_schema_before_submission(
    tmp_path, checkpoint_merge_node_schema, unavailable
):
    client = Mock()
    if unavailable:
        client.studio.get_node_info.return_value = {}
    else:
        checkpoint_merge_node_schema["ModelMergeLoraNode"]["input"]["required"][
            "required_new_parameter"
        ] = ["STRING"]
        client.studio.get_node_info.return_value = checkpoint_merge_node_schema
    with pytest.raises(CheckpointMergeFailed, match="schema"):
        checkpoint_merge.prepare_checkpoint_adapter(
            client,
            RequestContext(user_id="owner", x_cluster="cn-east-1#pre2"),
            Storage(),
            tmp_path,
            CheckpointProducer("/workspace/train", "lora", "/workspace/base", "auto"),
            training_task="training-1",
            checkpoint="/workspace/train/checkpoint-10",
            gpu_product="test-gpu",
        )
    client.studio.create.assert_not_called()


@pytest.mark.parametrize(
    "change,repair",
    [
        ({}, True),
        ({"task_id": 123}, False),
        ({"live": True}, False),
        ({"task_status": "Running"}, False),
        ({"error": "unknown creation result"}, False),
        ({"live": None}, False),
        ({"error": "  INSTANCE QUOTA EXCEEDED: capacity exhausted"}, True),
    ],
)
def test_only_confirmed_quota_rejection_without_a_task_is_repairable(change, repair):
    receipt = {
        "phase": "failed",
        "run_id": 9,
        "task_status": "Error",
        "live": False,
        "error": "Instance quota exceeded: studio allows 5 instances, already have 5",
        **change,
    }
    assert (
        can_repair_evaluation({"attempt": 1, "status": "failed", "receipt": receipt})
        is repair
    )


def test_quota_retry_reuses_validated_scoring_script(environment):
    request, storage, create, client = environment
    first = create(request)
    submitted = first.submit(client, "print('verified scorer')")
    client.evaluations.create_run.return_value = {"id": 9}
    retry = create(request.model_copy(update={"attempt": 2}))
    assert retry.restore_script()
    result = retry.submit(client, None)
    assert result["script_sha256"] == submitted["script_sha256"]


@pytest.fixture
def frozen_eval(environment, tmp_path):
    request, storage, create, client = environment
    directory = tmp_path / "frozen"
    directory.mkdir()
    files = {
        "reward.py": (
            "def parse_record(row): return {'answer': row['gt']}\n"
            "def score_case(case, prediction):\n"
            "    return 0.75 if prediction == case['answer'] else 0.25\n"
        ),
        "rubric.json": '{"aggregation":"from project"}',
        "task_prompt.md": "Approved task",
    }
    for name, value in files.items():
        (directory / name).write_text(value)
    manifest = {
        "schema_version": 1,
        "judge_kind": "code",
        "files": {
            name: hashlib.sha256(value.encode()).hexdigest()
            for name, value in files.items()
        },
    }
    raw = json.dumps(manifest).encode()
    (directory / "manifest.json").write_bytes(raw)
    binding = {
        "directory": "/frozen",
        "manifest_sha256": hashlib.sha256(raw).hexdigest(),
    }
    request = CheckpointEvalRequest.model_validate(
        {
            **request.model_dump(),
            "checkpoint": "/workspace/checkpoint-1",
            "frozen_reward": binding,
        }
    )
    dataset = tmp_path / "valid.jsonl"
    storage["/data/valid.jsonl"] = (
        b'{"id":"1","user_prompt":"Check","images":["a.png"],"gt":" one "}\n'
        b'{"id":"2","user_prompt":"Verify","images":["a.png"],"gt":"two"}\n'
    )
    dataset.write_bytes(storage["/data/valid.jsonl"])
    (tmp_path / "a.png").write_bytes(b"test media")
    work = create(request)
    assert work.restore_script()
    state = work.submit(client, None)
    script = client.evaluations.create_job.call_args.args[0].script_content
    worker: dict[str, Any] = {"__name__": "test_worker"}
    exec(script, worker)
    return work, worker, state, binding


@pytest.mark.parametrize("count", [50, 51])
def test_frozen_eval_caps_both_atif_previews_without_sampling_scores(
    frozen_eval, tmp_path, count
):
    _, worker, _, binding = frozen_eval
    dataset = tmp_path / "valid.jsonl"
    dataset.write_text(
        "".join(
            json.dumps({"id": str(i), "user_prompt": "Check", "gt": "one"}) + "\n"
            for i in range(count)
        )
    )
    root = tmp_path / "run"
    config = {
        "output_path": str(root),
        "atif_output_path": str(root / "trajectory.atif.json"),
        "runner_result_path": str(root / ".runner" / "result.json"),
        "sample_data": {"dataset": {"path": str(dataset)}},
        "openai_endpoint": "http://eval.invalid/v1",
    }
    worker["api"] = lambda base, route, controls, payload=None: (
        {"data": [{"id": "model"}]}
        if route == "/models"
        else {"choices": [{"message": {"content": "one"}}]}
    )
    worker["run"](config, binding, tmp_path)
    manifest = json.loads((root / "trajectory.atif.json").read_text())
    result = json.loads((root / ".runner" / "result.json").read_text())
    preview = result["result_atif_paths"]
    assert len(preview) == len(set(preview)) == 50
    assert manifest["atif_files"] == [str(root / ref) for ref in preview]
    assert all((root / ref).is_file() for ref in preview)
    assert len(list(root.glob("atif/*/atif.json"))) == count
    assert len((root / "predictions.jsonl").read_text().splitlines()) == count
    metrics = json.loads((root / "metrics.json").read_text())
    assert result["num_samples"] == metrics["num_samples"] == count


@pytest.mark.parametrize(
    "tamper",
    [
        None,
        "dataset_sha256",
        "mean_overall_score",
        "reward_manifest_sha256",
        "partial",
        "stale_preflight",
        "legacy",
    ],
)
def test_frozen_eval_platform_inference_and_report(
    frozen_eval, environment, tmp_path, monkeypatch, tamper
):
    work, worker, state, binding = frozen_eval
    _, storage, _, client = environment
    job = client.evaluations.create_job.call_args.args[0]
    root = tmp_path / "run"
    config = {
        "run_id": 8,
        "output_path": str(root),
        "atif_output_path": str(root / "trajectory.atif.json"),
        "runner_result_path": str(root / ".runner" / "result.json"),
        "extra_params": job.extra_params,
        "sample_data": {"dataset": {"path": str(tmp_path / "valid.jsonl")}},
        "openai_endpoint": "http://eval.invalid/v1",
    }

    def inference(request, timeout):
        if request.full_url == "http://eval.invalid/v1/models":
            return BytesIO(b'{"data":[{"id":"served-model","max_model_len":4096}]}')
        assert request.full_url == "http://eval.invalid/v1/chat/completions"
        payload = json.loads(request.data)
        assert payload["model"] == "served-model"
        system, user = payload["messages"]
        assert system == {"role": "system", "content": "Approved task"}
        assert user["content"][0]["image_url"]["url"].startswith("data:image/png")
        assert "gt" not in user
        return BytesIO(b'{"choices":[{"message":{"content":" one "}}]}')

    monkeypatch.setattr("urllib.request.urlopen", inference)
    (root / ".runner").mkdir(parents=True)
    config_path = root / ".runner" / "config.json"
    config_path.write_text(json.dumps(config))
    worker["run"](worker["echomind_read_runner_config"](config_path), binding, tmp_path)
    for artifact in root.rglob("*"):
        if artifact.is_file():
            storage[f"/evaluations/output/runs/8/{artifact.relative_to(root)}"] = (
                artifact.read_bytes()
            )
    metrics_key = "/evaluations/output/runs/8/metrics.json"
    metrics = json.loads(storage[metrics_key])
    assert metrics["mean_overall_score"] == 0.5
    assert metrics["pass_rate"] == 0
    assert metrics["reward_manifest_sha256"] == binding["manifest_sha256"]
    assert metrics["dataset_sha256"] == state["dataset_sha256"]
    invalid = tamper in {
        "dataset_sha256",
        "mean_overall_score",
        "reward_manifest_sha256",
    }
    if invalid or tamper == "partial":
        metrics["per_sample" if tamper == "partial" else tamper] = 1
        storage[metrics_key] = json.dumps(metrics).encode()
    if tamper != "legacy":
        state["preflight"] = {
            "frozen": True,
            "validation_failures": 0,
            "script_sha256": "old"
            if tamper == "stale_preflight"
            else state["script_sha256"],
            "sample_count": state["expected_sample_count"],
            "sample_ids_sha256": state["expected_sample_ids_sha256"],
            "dataset_sha256": state["dataset_sha256"],
        }
        write_receipt(work.receipt, state)
    client.evaluations.get_run.return_value = {"task_status": "Succeeded"}
    client.evaluations.read_atifs.return_value = {"atifs": [{"atif": {"steps": []}}]}
    request = work.request
    watch = {
        "training_run": request.training_run,
        "directory": "/workspace",
        "config": {
            "managed": True,
            "node_id": request.node_id,
            "frozen_reward": binding,
        },
    }
    attempt = {
        "id": "attempt",
        "node": request.node_id,
        "config": request.model_dump(),
        **request.model_dump(),
    }
    drafts = []

    def progress(receipt):
        if candidate := receipt.pop("comparison_candidate", None):
            assert "comparison_candidate" not in work.read()
            assert not receipt.get("report_path") and not receipt.get(
                "aggregate_metrics"
            )
            client.evaluations.update_job.assert_not_called()
            row = {**attempt, "status": "waiting", "receipt": receipt}
            assert comparison_evidence(watch, [row], {1}) is None
            draft = verified_comparison_inputs(
                watch, [row], {1}, {"attempt": candidate}
            )
            assert draft is not None
            drafts.append(draft)

    result = work.inspect(client, status_changed=progress)
    assert "comparison_candidate" not in result
    assert len(drafts) == int(tamper is None)
    if invalid:
        assert result["phase"] == "failed" and result["result_validation_failed"]
        client.evaluations.update_job.assert_not_called()
    else:
        assert result["phase"] == "report_ready"
        assert result["aggregate_metrics"]["mean_overall_score"] == 0.5
        assert result["verified_sample_ids_sha256"]
        row = {**attempt, "status": "completed", "receipt": result}
        actual = verified_comparison_inputs(watch, [row], {1})
        if drafts:
            assert actual == drafts[0] == comparison_evidence(watch, [row], {1})
            result["reward_manifest_sha256"] = "0" * 64
            assert verified_comparison_inputs(watch, [row], {1}) is None
        else:
            assert actual is None


def test_frozen_eval_bundles_extensionless_images_only(frozen_eval, tmp_path):
    _, worker, _, _ = frozen_eval
    image = tmp_path / "sha256"
    output = tmp_path / "atif.json"
    row = {
        "id": "sample",
        "prediction": "no objects",
        "overall_score": 0,
        "passed": False,
        "diagnostics": {},
    }

    def write_trajectory(content, expected_type):
        image.write_bytes(content)
        url = worker["_media_url"](str(image), tmp_path / "val.jsonl", {})
        assert url.startswith(f"data:{expected_type};base64,")
        part = {"type": "image_url", "image_url": {"url": url}}
        worker["trajectory"](output, row, [{"content": [part]}])

    with pytest.raises(ValueError, match="expects images"):
        write_trajectory(b"not an image", "application/octet-stream")
    assert not output.exists()
    jpeg = b"\xff\xd8\xff\xe0" + b"\0" * 32
    write_trajectory(jpeg, "image/jpeg")
    record = json.loads(output.read_text())
    relative = record["steps"][0]["content"][0]["path"]
    assert relative == record["extra"]["image"]
    assert relative.endswith((".jpg", ".jpeg"))
    assert (tmp_path / relative).read_bytes() == jpeg


@pytest.mark.parametrize(
    ("uploaded", "tag"),
    [(False, None), (True, None), (False, "think"), (True, "analysis")],
)
def test_frozen_eval_binds_uploaded_descriptor_to_dataset_and_generation(
    frozen_eval, environment, tmp_path, uploaded, tag
):
    work, _, _, binding = frozen_eval
    _, _, create, _ = environment
    dataset = tmp_path / "valid.jsonl"
    descriptor = {"dataset_path": str(dataset), "temperature": 0, "max_tokens": 8}
    if not uploaded or tag:
        descriptor = {
            "dataset": {"path": str(dataset)},
            "generation": {"temperature": 0, "max_tokens": 8},
        }
    if tag:
        descriptor["generation"].update(
            chat_template_kwargs={"enable_thinking": True}, require_reasoning=True
        )
    if tag == "analysis":
        descriptor["generation"]["response_parser"] = {"tag": tag}
    retry = create(
        work.request.model_copy(update={"sample_data": json.dumps(descriptor)})
    )
    assert retry.restore_script()
    worker: dict[str, Any] = {"__name__": "test_worker"}
    exec(retry.script.read_text(), worker)
    if tag == "think":
        assert "_response_fields" not in worker
        previous = previous_length_worker(retry.script.read_text())
        assert previous and "finish_reason" not in previous
        checksum = hashlib.sha256(previous.encode()).hexdigest()
        assert retry._ensure_frozen_script(previous, pinned=checksum) == previous
        legacy = previous_thinking_worker(retry.script.read_text())
        assert legacy and "ambiguous thinking boundaries" not in legacy
        checksum = hashlib.sha256(legacy.encode()).hexdigest()
        assert retry._ensure_frozen_script(legacy, pinned=checksum) == legacy
    upload = tmp_path / "evaluations/uploads/sample-upload.json"
    upload.parent.mkdir(parents=True)
    upload.write_text(json.dumps(descriptor, sort_keys=True))
    root = tmp_path / "result"
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "sample_data": str(upload) if uploaded else descriptor,
                "output_path": str(root),
                "atif_output_path": str(root / "trajectory.atif.json"),
                "runner_result_path": str(root / ".runner" / "result.json"),
                "openai_endpoint": "http://eval.invalid/v1",
            }
        )
    )
    requests = []

    def inference(base, route, controls, payload=None):
        if route == "/models":
            return {"data": [{"id": "model"}]}
        assert payload is not None
        image = payload["messages"][1]["content"][0]["image_url"]["url"]
        assert image.startswith("data:image/png")
        requests.append(payload)
        if tag:
            assert payload["chat_template_kwargs"] == {"enable_thinking": True}
            assert "require_reasoning" not in payload
            assert "response_parser" not in payload
            choice = {"message": {"content": generated}, "finish_reason": finish}
            return {"choices": [choice]}
        return {"choices": [{"message": {"content": "one"}}]}

    worker["api"] = inference
    runner = worker["echomind_read_runner_config"](config)
    finish = "stop"
    if tag:
        generated = "one"
        with pytest.raises(ValueError, match="reasoning"):
            worker["run"](runner, binding, tmp_path)
        assert len(requests) == 1
        requests.clear()
    generated = "<analysis>why</analysis>one" if tag == "analysis" else "why</think>one"
    if tag:
        finish = "length"
        with pytest.raises(ValueError, match="truncated"):
            worker["run"](runner, binding, tmp_path)
        assert len(requests) == 1
        assert not (root / "metrics.json").exists()
        requests.clear()
        finish = "stop"
    worker["run"](runner, binding, tmp_path)
    metrics = json.loads((root / "metrics.json").read_text())
    assert metrics["dataset_sha256"] == hashlib.sha256(dataset.read_bytes()).hexdigest()
    assert [(req["temperature"], req["max_tokens"]) for req in requests] == [(0, 8)] * 2
    if tag:
        rows = (root / "predictions.jsonl").read_text().splitlines()
        assert all(
            (row["reasoning"], row["prediction"]) == ("why", "one")
            for row in map(json.loads, rows)
        )
    if uploaded:
        if tag:
            descriptor["generation"]["response_parser"] = {"tag": "thoughts"}
        else:
            descriptor["max_tokens"] = 1024
        upload.write_text(json.dumps(descriptor))
        with pytest.raises(ValueError, match="descriptor changed"):
            worker["run"](runner, binding, tmp_path)
        assert len(requests) == 2


@pytest.mark.parametrize("source", ["path", "descriptor", "upload", "legacy_upload"])
def test_frozen_descriptor_retry_migrates_only_trusted_legacy_worker(
    frozen_eval, environment, source
):
    work, _, original, binding = frozen_eval
    _, storage, create, client = environment
    request = work.request.model_copy(
        update={
            "attempt": 2,
            "sample_data": json.dumps(
                {"dataset_path": work.request.sample_data, "max_tokens": 8}
            ),
        }
    )
    retry = create(request)
    legacy = work.script.read_text()
    if source != "path":
        legacy = executable_evaluation_script(
            frozen_checkpoint_script(
                binding,
                descriptor=json.loads(request.sample_data)
                if source == "descriptor"
                else None,
                envelope_sha256=hashlib.sha256(request.sample_data.encode()).hexdigest()
                if source in {"upload", "legacy_upload"}
                else None,
                legacy_media=source != "upload",
            ),
            require_sample_loader=True,
        )
    checksum = hashlib.sha256(legacy.encode()).hexdigest()
    retry.script.write_text(legacy + "\npass")
    with pytest.raises(InvalidEvaluationScript, match="stored script"):
        retry.submit(client, None)
    retry._store_script(legacy, upload=True)
    assert retry._ensure_frozen_script(legacy, pinned_sha256=checksum) == legacy
    assert retry.script.read_text() == legacy
    key = f"{retry.storage_root}/versions/{checksum}/score.py"
    state = retry.submit(client, None)
    assert state["script_sha256"] != checksum
    assert state["dataset_sha256"] == original["dataset_sha256"]
    assert storage[key] == legacy.encode()
    assert (
        client.evaluations.create_job.call_args.args[0].sample_data
        == request.sample_data
    )
    assert retry.submit(client, None) == state
    pinned = create(request.model_copy(update={"attempt": 1}))
    write_receipt(pinned.receipt, {"script_sha256": checksum})
    assert pinned.restore_script()
    assert (
        retry.script.read_text()
        == client.evaluations.create_job.call_args.args[0].script_content
    )


def test_frozen_eval_reuses_only_the_trusted_worker(frozen_eval, environment):
    work, _, state, _ = frozen_eval
    _, _, create, client = environment
    request = work.request.model_copy(
        update={
            "step": 2,
            "checkpoint": "/workspace/ck-2",
            "model_path": "/workspace/m2",
        }
    )
    retry = create(request)
    with pytest.raises(InvalidEvaluationScript, match="custom scripts"):
        retry.submit(client, "pass")
    assert retry.submit(client, None)["script_sha256"] == state["script_sha256"]
    work.script.write_text("pass")
    with pytest.raises(InvalidEvaluationScript, match="stored script"):
        create(request.model_copy(update={"attempt": 2})).submit(client, None)
    assert work.script.read_text() == "pass"


def test_frozen_eval_rejects_changed_member_and_missing_judge(
    frozen_eval, tmp_path, monkeypatch
):
    _, worker, _, binding = frozen_eval
    directory = tmp_path / "frozen"
    (directory / "reward.py").write_text("raise AssertionError()")
    with pytest.raises(ValueError, match="member digest"):
        worker["run"]({}, binding, tmp_path)
    for key in ("PYROMIND_DATAFLOW_PROFILES", "DF_API_URL", "DF_MODEL_NAME"):
        monkeypatch.delenv(key, raising=False)
    calibration = b'[{"judge_model":"test-judge","judge_profile":"vision"}]'
    (directory / "calibration.json").write_bytes(calibration)
    manifest = {
        "judge_kind": "llm",
        "files": {"calibration.json": hashlib.sha256(calibration).hexdigest()},
    }
    raw = json.dumps(manifest).encode()
    (directory / "manifest.json").write_bytes(raw)
    binding = {**binding, "manifest_sha256": hashlib.sha256(raw).hexdigest()}
    with pytest.raises(ValueError, match="no matching frozen Judge"):
        worker["run"]({}, binding, tmp_path)


@pytest.mark.parametrize("descriptor", [False, True])
def test_frozen_worker_before_label_mapping_stays_pinned(
    frozen_eval, environment, descriptor
):
    work, _, _, _ = frozen_eval
    _, _, create, _ = environment
    request = work.request.model_copy(update={"attempt": 2})
    if descriptor:
        request = request.model_copy(
            update={
                "sample_data": json.dumps(
                    {
                        "dataset_path": request.sample_data,
                        "temperature": 0,
                        "max_tokens": 8,
                    }
                )
            }
        )
    retry = create(request)
    assert retry.restore_script()
    current = retry.script.read_text()
    # fde04ef5 predates the mapped-label adapter in frozen_reward.py.
    prefix, rest = current.split("    def parse_record(raw, context):", 1)
    _, suffix = rest.split("        case = reward.parse_record(record)\n", 1)
    old = (
        prefix
        + (
            "    def parse_record(raw, _context):\n"
            "        case = reward.parse_record(raw)\n"
        )
        + suffix
    )
    checksum = hashlib.sha256(old.encode()).hexdigest()
    retry.script.write_text(old)
    write_receipt(retry.receipt, {"script_sha256": checksum})
    assert retry.restore_script()
    assert retry.script.read_text() == old
    fresh = create(request.model_copy(update={"attempt": 3}))
    assert fresh.restore_script()
    assert fresh.script.read_text() == current
    assert retry.restore_script()
    assert retry.script.read_text() == current
    fresh.script.write_text(old + "\npass")
    with pytest.raises(InvalidEvaluationScript, match="stored script"):
        fresh.restore_script()


def test_preflight_preserves_embedded_loader_across_host_update(environment):
    request, storage, create, client = environment
    work = create(request)
    source = """def main(path):
    config = echomind_read_runner_config(path)
    samples = echomind_load_samples(config["sample_data"])
    return echomind_openai_endpoint(config), samples
"""
    current = executable_evaluation_script(source, require_sample_loader=True)
    approved = current.replace(
        "def echomind_load_samples(", "def echomind_load_samples(\n    ", 1
    )
    assert approved != current
    checksum = hashlib.sha256(approved.encode()).hexdigest()
    client.get_gpu_info.return_value = []
    result = work.submit(
        client,
        approved,
        use_repair_script=True,
        require_sample_loader=True,
        preflight={"script_sha256": checksum},
    )
    assert result["reason"] == "gpu_unavailable"
    assert work.script.read_text() == approved
    assert (
        storage[f"{work.storage_root}/versions/{checksum}/score.py"]
        == approved.encode()
    )
    client.evaluations.create_job.assert_not_called()


def test_preflight_rejects_changed_worker_before_touching_shared_version(environment):
    request, storage, create, client = environment
    work = create(request)
    approved = "print('approved')"
    alias = f"{work.storage_root}/score.py"
    storage[alias] = approved.encode()
    with pytest.raises(InvalidEvaluationScript, match="preflight version"):
        work.submit(
            client,
            "print('unexpected')",
            use_repair_script=True,
            preflight={"script_sha256": hashlib.sha256(approved.encode()).hexdigest()},
        )
    assert not work.script.exists()
    assert storage == {alias: approved.encode()}
    client.get_gpu_info.assert_not_called()
    client.evaluations.create_job.assert_not_called()


def test_preflight_pilot_writes_both_copies_without_reading_unusable_alias(
    environment, monkeypatch
):
    request, storage, create, client = environment
    work = create(request)
    approved = "print('approved')"
    checksum = hashlib.sha256(approved.encode()).hexdigest()
    client.get_gpu_info.return_value = []
    monkeypatch.setattr(storage, "read", Mock(side_effect=AssertionError))
    result = work.submit(
        client,
        approved,
        use_repair_script=True,
        preflight={"script_sha256": checksum},
    )
    assert result["reason"] == "gpu_unavailable"
    assert work.script.read_text() == approved
    assert storage[f"{work.storage_root}/score.py"] == approved.encode()
    assert (
        storage[f"{work.storage_root}/versions/{checksum}/score.py"]
        == approved.encode()
    )
    client.evaluations.create_job.assert_not_called()


def test_verified_scorer_ignores_unverified_edits_and_fails_closed(environment):
    request, storage, create, client = environment
    first = create(request)
    checksum = first.submit(client, "print('approved')")["script_sha256"]
    first.script.write_text("print('changed')")
    second = create(
        request.model_copy(update={"step": 2, "checkpoint": "/workspace/ck-2"})
    )
    later = second.submit(client, None, verified_script_sha256=checksum)
    assert later["script_sha256"] == checksum
    third = create(
        request.model_copy(update={"step": 3, "checkpoint": "/workspace/ck-3"})
    )
    storage[f"{first.storage_root}/versions/{checksum}/score.py"] = b"pass"
    with pytest.raises(ValueError, match="missing or changed"):
        third.submit(client, None, verified_script_sha256=checksum)
    assert client.evaluations.create_job.call_count == 2


def test_report_rewrites_bound_parent_image_for_both_views(environment):
    request, storage, create, client = environment
    storage["/data/valid.jsonl"] = b'{"id":"x","images":["p.png"]}'
    work = create(request)
    work.submit(client, "pass")
    client.evaluations.get_run.return_value = {
        "task_status": "Succeeded",
        "live": False,
    }
    path = "/workspace/evaluations/output/runs/8/atif/example.json"
    asset = "../../../../../data/p.png"
    record = {
        "path": path,
        "atif": {
            "steps": [
                {
                    "source": "user",
                    "message": [{"type": "image", "source": {"path": asset}}],
                }
            ]
        },
    }
    client.evaluations.read_atifs.return_value = {"atifs": [record]}
    browser = Mock(return_value={"engine": "chromium"})
    client.evaluations.read_asset.side_effect = PyroMindAPIError(
        "missing", status_code=404
    )
    failed = work.inspect(client, validate_html=browser)
    assert (
        failed["phase"] == "waiting_report"
        and failed["report_error_code"] == "report_media"
    )
    assert failed["report_retry_at"] and failed["report_failures"] == 1
    browser.assert_not_called()
    storage["/data/p.png"] = b"example"
    result = work.inspect(client, validate_html=browser)
    assert result["phase"] == "report_ready" and "report_retry_at" not in result
    candidate = browser.call_args.args[0]
    key = f"{path}:{asset}"
    target = candidate.storage_assets[key]
    assert target.startswith("workspace-assets/") and ".." not in target
    assert (
        candidate.hosted_asset_paths[key]
        == f"/workspace/evaluations/reports/run-8/{target}"
    )
    assert storage[f"/evaluations/reports/run-8/{target}"] == b"example"
    assert client.evaluations.create_run.call_count == 1


@pytest.mark.parametrize(
    "code",
    [
        "step = 66 if not step else step",
        "require(step == 66)",
        "model='/work/checkpoint-66/merged'",
    ],
)
def test_checkpoint_scripts_must_be_portable(environment, code):
    from pyromind_common.platform.evaluation_jobs import validate_checkpoint_binding

    request, _, _, _ = environment
    with pytest.raises(ValueError, match="reusable"):
        validate_checkpoint_binding(code, request)
    validate_checkpoint_binding("step = config['checkpoint_step']", request)


def test_checkpoint_does_not_retry_context_errors(frozen_eval, tmp_path, monkeypatch):
    _, worker, _, binding = frozen_eval
    calls = []

    def serve(request, timeout):
        if request.full_url.endswith("/models"):
            return BytesIO(b'{"data":[{"id":"model","max_model_len":4096}]}')
        calls.append(request.full_url)
        body = b"Input plus output exceeds the maximum context length of 4096."
        raise urllib.error.HTTPError(request.full_url, 400, "", Mock(), BytesIO(body))

    monkeypatch.setattr("urllib.request.urlopen", serve)
    dataset = tmp_path / "valid.jsonl"
    dataset.write_text(dataset.read_text().splitlines()[0] + "\n")
    config = {
        "output_path": str(tmp_path / "output"),
        "sample_data": {"dataset": {"path": str(dataset)}},
        "openai_endpoint": "http://eval.invalid/v1",
    }
    with pytest.raises(ValueError, match="maximum context length of 4096"):
        worker["run"](config, binding, tmp_path)
    assert calls == ["http://eval.invalid/v1/chat/completions"]
    assert not (tmp_path / "output" / "metrics.json").exists()


def test_pre_length_check_worker_keeps_pinned_source(frozen_eval):
    from pyromind_common.platform.frozen_checkpoint import frozen_checkpoint_script

    work, _, _, binding = frozen_eval
    source = frozen_checkpoint_script(binding, legacy=True)
    old = executable_evaluation_script(source, require_sample_loader=True)
    assert "_context_overflow" not in old
    checksum = hashlib.sha256(old.encode()).hexdigest()
    assert work._ensure_frozen_script(old, pinned=checksum) == old
    assert "_context_overflow" in work._ensure_frozen_script(old)


def test_trusted_pre_descriptor_worker_is_pinned_across_restart(frozen_eval):
    from pyromind_common.platform.frozen_checkpoint import previous_descriptor_worker

    work, _, _, _ = frozen_eval
    legacy = previous_descriptor_worker(work.script.read_text())
    assert legacy and "_uploaded_sample_data" not in legacy
    checksum = hashlib.sha256(legacy.encode()).hexdigest()
    assert work._ensure_frozen_script(legacy, pinned=checksum) == legacy
    with pytest.raises(InvalidEvaluationScript, match="stored script"):
        work._ensure_frozen_script(legacy + "\npass", pinned=checksum)


def test_checkpoint_init_is_only_a_fallback_for_missing_runner_keys(
    environment, tmp_path
):
    request, storage, create, client = environment
    raw = storage["/data/valid.jsonl"] = b'{"id":"one"}\n'
    sha = hashlib.sha256(raw).hexdigest()
    path = "/init/evaluation_config.json"
    storage[path] = json.dumps(
        {
            "mode": "baseline_predictions",
            "baseline_dataset_sha256": sha,
            "generation": {
                "max_tokens": 1024,
                "temperature": 0.0,
                "workers": 4,
                "timeout_seconds": 240,
                "max_retries": 3,
                "limit": 0,
            },
        }
    ).encode()
    work = create(request)
    source = (
        "def score(path, approved):\n"
        "    config = echomind_read_runner_config(path)\n"
        "    samples = echomind_load_samples(config['sample_data'])\n"
        "    echomind_openai_endpoint(config)\n"
        "    return echomind_checkpoint_options(config, len(samples), approved)\n"
    )
    baseline = {"evaluation_config_path": path, "dataset_sha256": sha}
    incompatible = source.split("    return ")[0] + (
        "    body, opts = echomind_split_generation(approved)\n"
        "    assert set(opts) <= {'concurrency', 'timeout', 'limit', 'max_retries'}\n"
        "    assert opts['limit'] == len(samples) and opts['max_retries'] == 0\n"
    )
    for repair in (False, True):
        with pytest.raises(
            InvalidEvaluationScript, match="echomind_checkpoint_options"
        ):
            work.submit(
                client,
                incompatible,
                require_sample_loader=True,
                init_baseline=baseline,
                use_repair_script=repair,
            )
    client.evaluations.create_job.assert_not_called()
    client.evaluations.create_run.assert_not_called()
    assert not work.script.exists()
    work.submit(
        client,
        source,
        require_sample_loader=True,
        init_baseline=baseline,
    )
    job = client.evaluations.create_job.call_args.args[0]
    approved = json.loads(storage[path])["generation"]
    namespace = {}
    exec(job.script_content, namespace)
    filename = tmp_path / "config.json"

    def read(runner, nested=False):
        config = {
            "sample_data": [json.loads(raw)],
            "openai_endpoint": "http://inference.test/v1",
            "extra_params": dict(job.extra_params),
        }
        if nested:
            config["extra_params"].update(runner)
        else:
            config.update(runner)
        filename.write_text(json.dumps(config))
        result = namespace["echomind_read_runner_config"](filename)
        return {
            k: result[k] for k in ("generation", "generation_config") if k in result
        }

    assert read({}) == {
        "generation": {k: v for k, v in approved.items() if k != "limit"}
    }
    matches = namespace["echomind_generation_matches"]
    runtime = read({})["generation"]
    assert namespace["score"](filename, approved) == (
        {"max_tokens": 1024, "temperature": 0.0},
        4,
        240,
        3,
    )
    assert matches(approved, runtime)
    assert "limit" not in runtime and approved["limit"] == 0
    assert not matches({**approved, "limit": 100}, runtime)
    assert not matches(approved, {**runtime, "limit": 100})
    assert not matches(approved, {**runtime, "temperature": 0.7})
    assert not matches(approved, {**runtime, "limit": None})
    assert not matches(approved, {**runtime, "limit": False})
    assert not matches(approved, {})
    assert not matches(approved, None)
    assert matches(approved, dict(approved))
    assert work.repair_source(work.read()["script_sha256"]) == source
    for supplied in (
        {"generation": {"max_tokens": 16}},
        {"generation_config": {"temperature": 0.1}},
        {"generation": {}, "generation_config": {"limit": 0}},
        {"generation": {}},
        {"generation_config": None},
    ):
        assert read(supplied) == supplied
        assert read(supplied, nested=True) == supplied


def test_checkpoint_options_apply_controls_without_changing_model_parameters():
    from pyromind_common.platform.evaluation_dataset_loader import (
        echomind_checkpoint_options,
    )

    options = {
        "workers": 2,
        "timeout_seconds": 90,
        "max_retries": 0,
        "limit": 0,
        "max_tokens": 128,
        "temperature": 0.25,
    }
    request = {"max_tokens": 128, "temperature": 0.25}
    for key in ("generation", "generation_config"):
        assert echomind_checkpoint_options({key: options}, 10) == (request, 2, 90, 0)
        assert echomind_checkpoint_options({key: request}, 10) == (request, 4, 240, 3)
        with pytest.raises(ValueError, match="protocol"):
            echomind_checkpoint_options(
                {key: {**options, "temperature": 1}}, 10, options
            )
    for invalid in (
        {"workers": 0},
        {"max_retries": -1},
        {"timeout_seconds": False},
        {"limit": 5},
    ):
        with pytest.raises(ValueError):
            echomind_checkpoint_options({"generation": {**options, **invalid}}, 10)


@pytest.mark.parametrize("changed", [False, True])
@pytest.mark.parametrize("examples", [False, True])
def test_checkpoint_overlaps_init_and_dataset_reads_only_trusting_matching_digest(
    environment, monkeypatch, changed, examples
):
    from pyromind_common.platform.evaluation_jobs import read_checkpoint_inputs

    request, storage, _, _ = environment
    raw = b'{"id":"one","label":"A"}'
    checksum = hashlib.sha256(raw).hexdigest()
    config = "/init/config.json"
    generation = {"max_tokens": 512}
    baseline = {"dataset_sha256": checksum, "evaluation_config_path": config}
    storage[config] = json.dumps(
        {
            "mode": "baseline_predictions",
            "baseline_dataset_sha256": checksum,
            "generation": generation,
        }
    ).encode()
    storage["/data/valid.jsonl"] = raw + (b" " if changed else b"")
    original = storage.read
    readers = Barrier(2, timeout=4)

    def concurrent(path):
        readers.wait()
        return original(path)

    monkeypatch.setattr(storage, "parallel_evaluation_io", True, raising=False)
    monkeypatch.setattr(storage, "read", concurrent)
    identity, sample, options = read_checkpoint_inputs(
        storage, request.sample_data, baseline, examples=examples
    )
    assert identity["expected_sample_count"] == 1
    assert (identity["dataset_sha256"] == checksum) is not changed
    assert bool(sample) is examples
    assert options == (None if changed else generation)


@pytest.mark.parametrize("case", ["ready", "changed", "unavailable", "busy"])
def test_fresh_checkpoint_overlaps_input_reads_with_gpu_snapshot(
    environment, monkeypatch, case
):
    request, storage, create, client = environment
    raw = b'{"id":"one","label":"A"}'
    checksum = hashlib.sha256(raw).hexdigest()
    config = "/init/config.json"
    baseline = {"dataset_sha256": checksum, "evaluation_config_path": config}
    storage[config] = json.dumps(
        {
            "mode": "baseline_predictions",
            "baseline_dataset_sha256": checksum,
            "generation": {"max_tokens": 512},
        }
    ).encode()
    storage["/data/valid.jsonl"] = raw + (b" " if case == "changed" else b"")
    source = (
        "config = echomind_read_runner_config('config.json')\n"
        "rows = echomind_load_samples(config['sample_data'])\n"
        "endpoint = echomind_openai_endpoint(config)\n"
        "options = echomind_checkpoint_options(config, len(rows))"
    )
    read = storage.read
    inputs = []
    barrier = Barrier(3, timeout=4)

    def load(path):
        if path in {config, "/data/valid.jsonl"}:
            inputs.append(path)
            barrier.wait()
            if case in ("unavailable", "busy"):
                raise EvaluationStorageUnavailableError("unavailable")
        return read(path)

    def gpu(**kw):
        barrier.wait()
        return [] if case == "busy" else [SimpleNamespace(display_name="Test GPU")]

    client.get_gpu_info.side_effect = gpu
    monkeypatch.setattr(storage, "parallel_evaluation_io", True, raising=False)
    monkeypatch.setattr(storage, "read", load)
    work = create(request)

    def submit():
        return work.submit(
            client,
            source,
            require_sample_loader=True,
            init_baseline=baseline,
            verified_dataset_sha256=checksum,
        )

    if case == "changed":
        with pytest.raises(InvalidEvaluationScript, match="dataset has changed"):
            submit()
    elif case == "ready":
        result = submit()
        assert result["run_id"] == 8
        assert result["dataset_sha256"] == checksum
        assert result["submission_timings_ms"]["input_read_total"] >= 0
        assert submit() == result
        client.evaluations.create_job.assert_called_once()
        client.evaluations.create_run.assert_called_once()
    elif case == "unavailable":
        assert submit()["reason"] == "The bound evaluation dataset is unavailable"
    else:
        assert submit()["reason"] == "gpu_unavailable"
        client.get_gpu_info.side_effect = None
        client.get_gpu_info.return_value = []
        assert submit()["reason"] == "gpu_unavailable"
    if case != "ready":
        client.evaluations.create_job.assert_not_called()
        client.evaluations.create_run.assert_not_called()
    assert sorted(inputs) == ["/data/valid.jsonl", config]


def test_checkpoint_never_guesses_init_generation(environment):
    from pyromind_common.platform.evaluation_jobs import _init_generation

    _, storage, _, _ = environment
    path = "/init/evaluation_config.json"
    sha = "a" * 64
    baseline = {"evaluation_config_path": path, "dataset_sha256": sha}
    assert _init_generation(storage, baseline, sha) is None
    config = {
        "mode": "baseline_predictions",
        "baseline_dataset_sha256": sha,
        "generation": {"limit": 20, "max_tokens": 512},
    }
    storage[path] = json.dumps(config).encode()
    assert _init_generation(storage, baseline, "b" * 64) is None
    assert _init_generation(storage, baseline, sha) == config["generation"]
    storage[path] = json.dumps(
        {"mode": "agent_rubric", "generation": config["generation"]}
    ).encode()
    assert _init_generation(storage, baseline, sha) == config["generation"]
    for replacement in (
        {"baseline_dataset_sha256": "b" * 64},
        {"mode": "other"},
        {"generation": {}},
        {"generation": {"max_tokens": -1}},
    ):
        storage[path] = json.dumps({**config, **replacement}).encode()
        assert _init_generation(storage, baseline, sha) is None
    storage[path] = b"not JSON"
    assert _init_generation(storage, baseline, sha) is None


def test_pre_media_worker_stays_pinned(frozen_eval):
    from pyromind_common.platform.frozen_checkpoint import previous_media_worker

    work, _, _, _ = frozen_eval
    script = work.script.read_text()
    assert "def _image_reference(" in script
    legacy = previous_media_worker(script)
    assert legacy and "_image_reference" not in legacy
    checksum = hashlib.sha256(legacy.encode()).hexdigest()
    assert work._ensure_frozen_script(legacy, pinned=checksum) == legacy


def test_pre_generation_worker_stays_pinned(frozen_eval):
    from pyromind_common.platform.frozen_checkpoint import previous_generation_worker

    work, _, _, _ = frozen_eval
    legacy = previous_generation_worker(work.script.read_text())
    assert legacy and "echomind_init_generation" not in legacy
    checksum = hashlib.sha256(legacy.encode()).hexdigest()
    assert work._ensure_frozen_script(legacy, pinned=checksum) == legacy


def _proxy_before_dispatch():
    from requests.exceptions import ProxyError
    from urllib3.exceptions import MaxRetryError, ProxyError as ProxyConnectError

    transport = ProxyConnectError(
        "Unable to connect to proxy", ConnectionResetError(54, "reset")
    )
    try:
        raise ProxyError(MaxRetryError(Mock(), "/evaluations/jobs", transport))
    except ProxyError:
        try:
            raise PyroMindAPIError("sensitive proxy details", status_code=None)
        except PyroMindAPIError as error:
            return error


@pytest.mark.parametrize("stage", ["create_job", "create_run"])
@pytest.mark.parametrize("status", [None, 400, 429])
def test_submission_retries_only_after_exact_empty_lookup(
    environment, stage, monkeypatch, status
):
    from pyromind_common.platform import evaluation_jobs

    request, storage, create, client = environment
    storage["/data/valid.jsonl"] = b'{"id":"a"}\n'
    work = create(request)
    api = client.evaluations
    send = getattr(api, stage)
    error = (
        _proxy_before_dispatch()
        if status is None
        else PyroMindAPIError(
            "sensitive",
            status,
            {"detail": {"error": {"message": "Instance quota exceeded: studio busy"}}},
        )
    )
    send.side_effect = [error, send.return_value]
    lookup = api.list_jobs if stage == "create_job" else api.list_runs
    lookup.return_value = {"items": [], "total": 0}
    monkeypatch.setattr(evaluation_jobs.time, "time", lambda: 1000.0)
    result = work.submit(client, "pass")
    assert result["submission_failure"]["delivery"] == (
        "not_sent" if status is None else "capacity_rejected"
    )
    assert result["error"] == ("ProxyError" if status is None else "PyroMindAPIError")
    assert "sensitive" not in work.receipt.read_text()
    deadline = 1005 if status is None else 1030
    assert create(request).submit(client, None)["submission_retry_at"] == deadline
    lookup.assert_not_called()
    monkeypatch.setattr(evaluation_jobs.time, "time", lambda: deadline)
    result = create(request).submit(client, None)
    assert result["run_id"] == 8
    assert "submission_failure" not in result and "submission_retry_at" not in result
    assert send.call_count == 2
    if stage == "create_job":
        lookup.assert_called_once_with(out_id=result["out_id"])
        assert api.create_job.call_args_list[0] == api.create_job.call_args_list[1]
        api.create_run.assert_called_once_with(31)
    else:
        lookup.assert_called_once_with(31)
        api.create_job.assert_called_once()
    assert work.submit(client, None) == result
    assert send.call_count == 2


@pytest.mark.parametrize("stage", ["create_job", "create_run"])
def test_eval_uses_shared_submission_and_ignores_throttling_with_accepted_id(
    environment, stage, monkeypatch
):
    from pyromind_common.platform import evaluation_jobs, workflows

    request, _, create, client = environment
    api = client.evaluations
    send = getattr(api, stage)
    send.side_effect = PyroMindAPIError("busy", 429, {"data": {"task_id": 55}})
    shared = Mock(wraps=workflows.submit_workflow_request)
    monkeypatch.setattr(evaluation_jobs, "submit_workflow_request", shared)
    result = create(request).submit(client, "pass")
    assert "submission_retry_at" not in result
    assert "delivery" not in result["submission_failure"]
    assert shared.call_count == (1 if stage == "create_job" else 2)
    assert all(c.kwargs["deferred_retries"] == 0 for c in shared.call_args_list)
    send.assert_called_once()


@pytest.mark.parametrize("stage", ["create_job", "create_run"])
def test_exhausted_quota_stops_after_bounded_retries(environment, stage, monkeypatch):
    from pyromind_common.platform import evaluation_jobs, workflows

    monkeypatch.setattr(workflows, "sleep", pytest.fail)
    request, _, create, client = environment
    api = client.evaluations
    send = getattr(api, stage)
    send.side_effect = PyroMindAPIError("busy", 429)
    lookup = api.list_jobs if stage == "create_job" else api.list_runs
    lookup.return_value = {"items": [], "total": 0}
    now = 1000
    monkeypatch.setattr(evaluation_jobs.time, "time", lambda: now)
    result = create(request).submit(client, "pass")
    for delay in [30, 60] + [120] * 10:
        assert result["submission_retry_at"] == now + delay
        now += delay
        result = create(request).submit(client, None)
    assert result["phase"] == "failed"
    assert create(request).submit(client, None)["phase"] == "failed"
    assert send.call_count == 13


def test_connect_retry_adopts_existing_job_and_blocks_partial_lookup(environment):
    request, _, create, client = environment
    work = create(request)
    api = client.evaluations
    api.create_job.side_effect = _proxy_before_dispatch()
    result = work.submit(client, "pass")
    receipt = work.read()
    receipt["submission_retry_at"] = 0
    write_receipt(work.receipt, receipt)
    item = {"id": 77, "name": work.job_name, "out_id": result["out_id"]}
    for page in (
        {"items": []},
        {"items": [], "total": 2},
        {"items": [item, item], "total": 2},
        {"items": [{**item, "out_id": "other"}], "total": 1},
    ):
        api.list_jobs.return_value = page
        assert "ambiguous" in work.submit(client, None)["reason"]
        api.create_job.assert_called_once()
        api.create_run.assert_not_called()
    api.list_jobs.return_value = {"items": [item], "total": 1}
    assert work.submit(client, None)["job_id"] == 77
    api.create_job.assert_called_once()
    api.create_run.assert_called_once_with(77)


def test_connect_retry_crash_does_not_leave_permission_to_repost(environment):
    request, _, create, client = environment
    work = create(request)
    api = client.evaluations
    api.create_job.side_effect = [_proxy_before_dispatch(), TimeoutError]
    work.submit(client, "pass")
    receipt = work.read()
    receipt["submission_retry_at"] = 0
    write_receipt(work.receipt, receipt)
    api.list_jobs.return_value = {"items": [], "total": 0}
    with pytest.raises(TimeoutError):
        work.submit(client, None)
    assert "submission_failure" not in work.read()
    assert create(request).submit(client, None)["phase"] == "creating_job"
    assert api.create_job.call_count == 2


def test_read_timeout_or_unclassified_proxy_failure_never_authorizes_post(environment):
    from requests.exceptions import ProxyError, ReadTimeout

    from pyromind_common.platform.evaluation_jobs import evaluation_sdk_failure

    for cause in (ReadTimeout(), ProxyError("reset"), ConnectionResetError()):
        error = PyroMindAPIError("Unable to connect to proxy", status_code=None)
        error.__context__ = cause
        assert "delivery" not in evaluation_sdk_failure(error, "create_job")


def test_checkpoint_wait_distinguishes_submission_from_script_gate():
    from pyromind_runtime.application.checkpoint_summary import (
        checkpoint_submission_blocker,
    )

    receipt = {"phase": "creating_job", "submission_failure": {"delivery": "not_sent"}}
    assert "自动重试" in str(checkpoint_submission_blocker(receipt))
    assert "暂不重复提交" in str(
        checkpoint_submission_blocker({"phase": "creating_run"})
    )
    follower = {
        "phase": "waiting_submission",
        "reason": "awaiting_checkpoint_script_verification",
        "pilot_step": 88,
    }
    assert "88" in str(checkpoint_submission_blocker(follower))


def test_installed_sdk_keeps_proxy_connect_evidence(monkeypatch):
    from pyromind_common.platform.evaluation_jobs import evaluation_sdk_failure

    # Exercise requests -> urllib3 -> SDK exception wrapping without network I/O.
    connect = Mock(side_effect=ConnectionResetError(54, "Connection reset by peer"))
    monkeypatch.setattr("urllib3.connection.HTTPSConnection._new_conn", connect)
    with EvaluationClient(
        api_key="offline-test",
        base_url="https://example.invalid/api/v1",
        cluster="cn-east-1",
        timeout=2,
        max_retries=0,
    ) as api:
        monkeypatch.setattr(api, "_tokens", None)
        api.session.trust_env = False
        api.session.proxies = {"https": "http://127.0.0.1:1"}
        with pytest.raises(PyroMindAPIError) as caught:
            api.post("/evaluations/jobs", json_data={})
    connect.assert_called_once()
    failure = evaluation_sdk_failure(caught.value, "create_job")
    assert failure["error"] == "ProxyError"
    assert failure["delivery"] == "not_sent"


def test_connect_retry_backoff_is_durable_and_capped(environment, monkeypatch):
    from pyromind_common.platform import evaluation_jobs

    request, _, create, client = environment
    now = 1000
    monkeypatch.setattr(evaluation_jobs.time, "time", lambda: now)
    api = client.evaluations
    api.list_jobs.return_value = {"items": [], "total": 0}
    api.create_job.side_effect = [_proxy_before_dispatch() for _ in range(5)]
    for n, delay in enumerate((5, 15, 60, 300, 300), 1):
        result = create(request).submit(client, "pass" if n == 1 else None)
        assert result["submission_retry_at"] == now + delay
        now += delay - 1
        create(request).submit(client, None)
        assert api.create_job.call_count == n
        now += 1
    api.create_run.assert_not_called()


@pytest.mark.parametrize(
    ("role", "content"), [("role", "content"), ("source", "message")]
)
def test_pcb_comparison_keeps_both_message_images(role, content):
    parts = [
        {"type": "image", "source": {"path": f"assets/{name}.jpg"}}
        for name in ("reference", "test")
    ]
    record = {"atif": {"steps": [{role: "user", content: parts}]}}
    assert report_layout("pcb", [record]) == "multimodal"
    native = {"atif": {"steps": [], "extra": {"image": "assets/input.jpg"}}}
    assert report_layout("pcb", [native]) == "pcb"


@pytest.mark.parametrize("scenario", ["legacy", "edited", "response_lost", "invalid"])
def test_inspect_old_pcb_only_refreshes_unmodified_report(environment, scenario):
    request, storage, create, client = environment
    work = create(request)
    initial = work.submit(client, "pass")
    record = {
        "path": "/workspace/evaluations/output/runs/8/trajectory.json",
        "atif": {
            "steps": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {"path": f"assets/{i}.jpg"}}
                        for i in range(2)
                    ],
                }
            ]
        },
    }
    path = "/evaluations/reports/run-8/report.html"
    old_local = render_evaluation("pcb", [record], hosted=False)
    old_hosted = render_evaluation("pcb", [record], hosted=True)
    storage[path] = old_local.encode()
    platform_path = "/evaluations/jobs/31/report.html"
    storage[platform_path] = old_hosted.encode()
    if scenario == "edited":
        storage[platform_path] = b"user-edited HTML"
    if scenario == "response_lost":
        storage[platform_path] = render_evaluation(
            "multimodal", [record], hosted=True
        ).encode()
    client.evaluations.get_job.return_value = {
        "out_id": initial["out_id"],
        "html_template": "/workspace" + platform_path,
    }
    old_hash = hashlib.sha256(old_hosted.encode()).hexdigest()
    state = {
        **initial,
        "phase": "report_ready",
        "report_path": path,
        "report_layout": "pcb",
        "scoring_verified": True,
        "aggregate_metrics": {"micro_f1": 0.5},
        "hosted_template_sha256": old_hash,
        "report_browser_validation": {
            "engine": "chromium",
            "sha256": {
                "hosted": old_hash,
                "local": hashlib.sha256(old_local.encode()).hexdigest(),
            },
        },
    }
    work.receipt.write_text(json.dumps(state))
    browser = Mock(return_value={"verified_message_images": {"hosted": 2, "local": 2}})
    if scenario == "invalid":
        browser.side_effect = InvalidEvaluationHtml("Missing message image")
    result = work.inspect(client, validate_html=browser)
    assert result["phase"] == "report_ready" and result["run_id"] == 8
    assert result["aggregate_metrics"] == state["aggregate_metrics"]
    assert result["scoring_verified"]
    client.evaluations.create_run.assert_called_once()
    client.evaluations.create_job.assert_called_once()
    client.evaluations.get_run.assert_not_called()
    if scenario in {"edited", "invalid"}:
        assert work.read() == state
        assert storage[path] == old_local.encode()
        client.evaluations.update_job.assert_not_called()
        return
    assert result["report_layout"] == "multimodal"
    assert storage[path] == browser.call_args.args[0].local.encode()
    assert work.inspect(client, validate_html=browser) == result
    browser.assert_called_once()
    assert client.evaluations.update_job.call_count == int(scenario == "legacy")


def test_completed_report_upgrade_cannot_replace_scoring(tmp_path):
    store = CheckpointEvaluations(tmp_path)
    key, _ = store.register(
        owner="user",
        conversation="chat",
        project="project",
        route="pre2",
        training_run="train",
        node="eval",
        checkpoint="/workspace/model",
        step=10,
        kind="checkpoint",
        attempt=1,
        config={},
    )
    old = {
        "phase": "report_ready",
        "run_id": 8,
        "report_layout": "pcb",
        "aggregate_metrics": {"micro_f1": 0.5},
    }
    store.record(key, old)
    new = {
        **old,
        "report_layout": "multimodal",
        "hosted_template_sha256": "f" * 64,
        "report_browser_validation": {
            "verified_message_images": {"hosted": 2, "local": 2}
        },
    }
    store.record(key, {**new, "aggregate_metrics": {"micro_f1": 1.0}})
    assert store.terminal_receipt(key) == old
    store.record(key, new)
    assert store.terminal_receipt(key) == new


def test_numbered_xyxy_runner_and_repair_round_trip():
    from pyromind_common.platform.evaluation_jobs import authored_scoring_script

    source = """def main(config_path, text):
    config = echomind_read_runner_config(config_path)
    samples = echomind_load_samples(config["sample_data"])
    endpoint = echomind_openai_endpoint(config)
    return echomind_parse_numbered_xyxy(text, ("open", "pin-hole"), "无缺陷模板")
"""
    script = executable_evaluation_script(source, require_sample_loader=True)
    assert authored_scoring_script(script) == source
    assert (
        executable_evaluation_script(
            script, require_sample_loader=True, replace_embedded_loader=True
        )
        == script
    )
    for helper in ("echomind_checkpoint_options", "echomind_generation_matches"):
        combined = source.replace(
            "    return echomind_parse",
            f"    {helper}(config, len(samples))\n    return echomind_parse",
        )
        executable = executable_evaluation_script(
            combined,
            require_sample_loader=True,
            require_checkpoint_options=helper == "echomind_checkpoint_options",
        )
        assert authored_scoring_script(executable) == combined
        assert executable.count("def echomind_parse_numbered_xyxy(") == 1
        assert executable.count(f"def {helper}(") == 1
    namespace = {}
    exec(script, namespace)
    parse = namespace["echomind_parse_numbered_xyxy"]
    args = (("open", "pin-hole"), "无缺陷模板")
    gold = (
        "0. open xyxy=[186.00, 401.00, 227.00, 428.00]\r\n"
        "1. pin-hole xyxy=[567.00, 320.00, 598.00, 347.00]\r\n"
    )
    prediction = "1. open xyxy=[186,401,227,428]\n2. pin-hole xyxy=[567,320,598,347]"
    assert (
        parse(gold, *args)
        == parse(prediction, *args)
        == (
            [("open", 186, 401, 227, 428), ("pin-hole", 567, 320, 598, 347)],
            False,
            [],
        )
    )
    assert parse("无缺陷模板\n", *args) == ([], True, [])
    # A scorer may need per-line errors to account for malformed predictions.
    third = "2. open xyxy=[186.00,401,227,428]"
    fourth = "3. pin-hole xyxy=[567,320,598,347]"
    assert parse(third + "\n" + fourth, *args, first_index=2) == parse(gold, *args)
    # The generated adapter can pass the fourth argument positionally,
    # including explicit None for auto-detection of the starting index.
    assert parse(gold, *args, None) == parse(gold, *args)
    assert parse(third + "\n" + fourth, *args, 2) == parse(gold, *args)
    assert parse(third, *args, 0) == parse(third, *args, first_index=0)
    for position, line in enumerate((third, fourth), start=2):
        assert parse(line, *args, first_index=position) == (
            [parse(gold, *args)[0][position - 2]],
            False,
            [],
        )
    for invalid in (-1, True, 1.0, "2"):
        with pytest.raises(ValueError, match="first_index"):
            parse(third, *args, first_index=invalid)
        with pytest.raises(ValueError, match="first_index"):
            parse(third, *args, invalid)
    assert parse(third, *args)[2] == [
        {"line": 1, "reason": "incorrect_sequence_number"}
    ]
    assert parse(fourth, *args, first_index=2)[2] == [
        {"line": 1, "reason": "incorrect_sequence_number"}
    ]
    assert parse(third + "\nbad\n" + fourth, *args, first_index=2)[2] == [
        {"line": 2, "reason": "invalid_line"},
        {"line": 3, "reason": "incorrect_sequence_number"},
    ]
    assert (
        parse(gold, *args, first_index=1)[2][0]["reason"] == "incorrect_sequence_number"
    )
    for wrong, reason in (
        (gold.replace("186.00", "186.01"), "invalid_line"),
        (gold.replace("open", "unknown"), "invalid_line"),
        (gold.replace("1. pin", "2. pin"), "incorrect_sequence_number"),
        (gold.replace("227.00", "100.00"), "non_positive_box"),
        ("", "empty_answer"),
    ):
        assert parse(wrong, *args)[2][0]["reason"] == reason
    with pytest.raises(InvalidEvaluationScript, match="local definition"):
        executable_evaluation_script(
            source + "def echomind_parse_numbered_xyxy(*args): pass\n",
            require_sample_loader=True,
        )
    unrelated = source.replace("echomind_parse_numbered_xyxy", "tuple")
    assert "echomind_parse_numbered_xyxy" not in executable_evaluation_script(
        unrelated, require_sample_loader=True
    )


@pytest.mark.parametrize("code", ["413", "422"])
def test_scored_run_unblocks_queue_before_atif_preview(environment, code):
    request, storage, create, client = environment
    root = "/evaluations/output/runs/8/"
    work = create(request)
    samples = [{"id": str(i), "prediction": "answer"} for i in range(51)]
    body = "".join(json.dumps(row) + "\n" for row in samples).encode()
    storage["/data/valid.jsonl"] = body
    storage[root + "predictions.jsonl"] = body
    storage[root + "metrics.json"] = json.dumps(
        {
            "model_path": request.model_path,
            "accuracy": 0.5,
            "baseline": {
                "model_path": "/workspace/base",
                "prediction_source": "registered_baseline_predictions",
            },
        }
    ).encode()
    paths = [f"atif_{i}.json" for i in range(len(samples))]
    storage[root + ".runner/result.json"] = json.dumps(
        {
            "num_samples": len(samples),
            "predictions_path": "predictions.jsonl",
            "result_atif_paths": paths,
        }
    ).encode()
    storage[root + ".runner/config.json"] = json.dumps(
        {
            "run_id": 8,
            "extra_params": {
                "model_path": request.model_path,
                "checkpoint_step": request.step,
            },
        }
    ).encode()
    for i in range(8):
        storage[root + paths[i]] = json.dumps(
            {
                "trajectory_id": str(i),
                "steps": [{"role": "assistant", "content": "answer"}],
            }
        ).encode()
    client.evaluations.get_run.return_value = {
        "task_status": "Succeeded",
        "live": False,
    }
    client.evaluations.read_atifs.side_effect = PyroMindAPIError(
        "invalid", status_code=400, error_code=code
    )
    source = (
        "config = echomind_read_runner_config('config.json')\n"
        "rows = echomind_load_samples(config['sample_data'])\n"
        "endpoint = echomind_openai_endpoint(config)"
    )
    work.submit(client, source, require_sample_loader=True)
    first = work.inspect(client, defer_report=True)
    assert first["phase"] == "waiting_report" and first["scoring_verified"]
    proof = first["scoring_proof"]
    assert proof["execution"]["model_path"] == request.model_path
    assert proof["sample_ids_sha256"] == first["expected_sample_ids_sha256"]
    assert proof["metrics_sha256"] and proof["verified_at"]
    read = storage.read
    storage.read = Mock(side_effect=EvaluationStorageAuthenticationError("expired"))
    try:
        blocked = work.inspect(client, defer_report=True)
        assert blocked["phase"] == "waiting_report"
        assert blocked["scoring_verified"] and work.read()["scoring_proof"] == proof
    finally:
        storage.read = read
    client.evaluations.read_atifs.assert_not_called()
    browser = Mock(return_value={"engine": "chromium", "sample_count": 8})
    result = work.inspect(client, defer_report=True, validate_html=browser)
    candidate = browser.call_args.args[0]
    assert candidate.scored_sample_count == 51
    assert len(candidate.records) == 8
    assert result["phase"] == "report_ready"
    assert result["atif_source"] == "verified_run_storage"
    assert len(result["atif_paths"]) == 8
    assert result["aggregate_metrics"]["num_samples"] == 51
    assert result["verified_sample_ids_sha256"]
    assert result["scoring_proof"] == proof
    work.receipt.write_text(json.dumps(first))
    storage[root + "metrics.json"] = b'{"accuracy":0.8}'
    revoked = work.inspect(client)
    assert revoked["result_validation_failed"]
    assert "scoring_verified" not in revoked and "scoring_proof" not in revoked
    client.evaluations.create_run.assert_called_once()


@pytest.mark.parametrize(
    "ref",
    [
        "../9/atif.json",
        "/workspace/another.json",
        ".runner/config.json",
        "a/%2e%2e/secret.json",
        "atif.json",
    ],
)
def test_preview_does_not_trust_other_paths_or_predictions(ref):
    from pyromind_common.platform.evaluation_jobs import _storage_atif_preview

    storage = Mock()
    storage.read.return_value = (
        b'{"trajectory_id":"one","steps":[{"role":"assistant","content":"wrong"}]}'
    )
    assert not _storage_atif_preview(
        storage,
        8,
        {"result_atif_paths": [ref]},
        [{"id": "one", "prediction": "answer"}],
    )
    if ref != "atif.json":
        storage.read.assert_not_called()


def test_baseline_exception_does_not_relax_checkpoint_identity(environment):
    from pyromind_common.platform.evaluation_jobs import validate_inference_metrics

    request, *_ = environment
    for bad in (
        {
            "model_path": "/workspace/other",
            "prediction_source": "registered_baseline_predictions",
        },
        {
            "metrics": {
                "model_path": "/workspace/other",
                "prediction_source": "registered_baseline_predictions",
            }
        },
        {
            "baseline": {
                "checkpoint_path": "/workspace/other",
                "prediction_source": "registered_baseline_predictions",
            }
        },
        {"baseline": {"prediction_source": "reused"}},
    ):
        with pytest.raises(ValueError):
            validate_inference_metrics(bad, request)


def test_frozen_preflight_has_no_inference_and_validates_all_cases(
    frozen_eval, tmp_path
):
    import subprocess
    import sys

    from pyromind_common.platform.frozen_checkpoint import frozen_probe_script

    work, _, state, binding = frozen_eval
    descriptor = {
        "dataset_path": "/workspace/valid.jsonl",
        "dataset_mapping": {
            "id_field": "id",
            "user_prompt_field": "user_prompt",
            "media_field": "images",
        },
        "task_prompt": "Approved task",
        "generation": {
            "temperature": 0,
            "max_tokens": 1024,
            "limit": 0,
            "chat_template_kwargs": {"enable_thinking": True},
            "require_reasoning": True,
            "response_parser": {"tag": "analysis"},
        },
    }
    script = tmp_path / "probe.py"
    script.write_text(
        frozen_probe_script(work.script.read_text(), descriptor, binding, state)
    )

    def attempt():
        response = subprocess.run(
            [sys.executable, "-I", str(script), "--preflight", str(tmp_path)],
            cwd=tmp_path,
            check=True,
            text=True,
            capture_output=True,
        )
        return json.loads(response.stdout.split("EVAL_PREFLIGHT=")[1])

    result = attempt()
    assert result["mock_scored"] == result["probe_count"] == result["sample_count"] == 2
    (tmp_path / "frozen/reward.py").write_text("raise AssertionError()")
    assert "member digest changed" in attempt()["error"]


@pytest.mark.parametrize("parse", [True, False])
def test_box_assignment_helper_preserves_worker_and_repair_round_trip(parse):
    from pyromind_common.platform.evaluation_jobs import authored_scoring_script

    source = """def main(config_path, predictions, targets):
    config = echomind_read_runner_config(config_path)
    samples = echomind_load_samples(config["sample_data"])
    endpoint = echomind_openai_endpoint(config)
    opts = echomind_checkpoint_options(config, len(samples))
    return echomind_match_xyxy(predictions, targets, iou_threshold=0.5)
"""
    if parse:
        source += """
def parse(text):
    return echomind_parse_numbered_xyxy(text, ("open", "short"), "empty")
"""
    script = executable_evaluation_script(source, require_sample_loader=True)
    assert script.count("def echomind_match_xyxy(") == 1
    assert script.count("def echomind_parse_numbered_xyxy(") == int(parse)
    assert authored_scoring_script(script) == source
    assert (
        executable_evaluation_script(
            script, require_sample_loader=True, replace_embedded_loader=True
        )
        == script
    )
    with pytest.raises(InvalidEvaluationScript, match="local definition"):
        executable_evaluation_script(
            source + "def echomind_match_xyxy(*args): pass\n",
            require_sample_loader=True,
        )
    namespace = {}
    exec(script, namespace)
    matching = namespace["echomind_match_xyxy"]
    a = ("c", 0, 0, 10, 10)
    b = ("c", 5, 0, 15, 10)
    # Greedy matching picks (0,0) and cannot assign the second prediction.
    assert matching([("c", 0, 0, 15, 10), a], [a, b], iou_threshold=0.5) == [
        (0, 1),
        (1, 0),
    ]
    assert matching([a, a], [a], iou_threshold=1) == [(0, 0)]
    assert matching([a], [("z", *a[1:])], iou_threshold=0.5) == []
    assert matching([a], [("c", 0, 0, 7, 10)], iou_threshold=0.7) == [(0, 0)]
    assert matching([a], [("c", 0, 0, 7, 10)], iou_threshold=0.7001) == []
    assert matching([], [], iou_threshold=0.5) == []
    for bad in (0, 1.1, float("nan"), True):
        with pytest.raises(ValueError, match="iou_threshold"):
            matching([], [], iou_threshold=bad)
    for box in (("c", 0, 0, 0, 5), ("x", 0.5, 0, 1, 2), None):
        with pytest.raises(ValueError, match="whole pixels"):
            matching([], [box], iou_threshold=0.5)


def test_detection_scores_use_injected_matching_and_keep_old_scripts_unchanged():
    from pyromind_common.platform.evaluation_jobs import authored_scoring_script

    source = """def main(path, cases):
    config = echomind_read_runner_config(path)
    samples = echomind_load_samples(config["sample_data"])
    endpoint = echomind_openai_endpoint(config)
    opts = echomind_checkpoint_options(config, len(samples))
    return echomind_score_xyxy(cases, ["a", "b", "c"], iou_threshold=0.5)
"""
    script = executable_evaluation_script(source, require_sample_loader=True)
    assert script.count("def echomind_score_xyxy(") == 1
    assert script.count("def echomind_match_xyxy(") == 1
    assert "echomind_parse_numbered_xyxy" not in script
    assert authored_scoring_script(script) == source
    assert (
        executable_evaluation_script(
            script, require_sample_loader=True, replace_embedded_loader=True
        )
        == script
    )
    legacy = executable_evaluation_script(
        source.replace(
            'echomind_score_xyxy(cases, ["a", "b", "c"]', "echomind_match_xyxy([], []"
        ),
        require_sample_loader=True,
    )
    assert "echomind_score_xyxy" not in legacy
    for symbol in ("echomind_score_xyxy", "echomind_match_xyxy"):
        with pytest.raises(InvalidEvaluationScript, match="local definition"):
            executable_evaluation_script(
                source + f"def {symbol}(*args): pass\n", require_sample_loader=True
            )
    namespace = {}
    exec(script, namespace)
    score = namespace["echomind_score_xyxy"]
    a = ("a", 0, 0, 10, 10)
    b = ("b", 0, 0, 10, 10)
    cases = {
        "partial": ([a, a, b], [a, ("b", 0, 0, 5, 10)], ["b", None]),
        "wrong": ([b], [a], []),
        "miss": ([], [a], []),
        "empty": ([], [], []),
    }
    m, rows, pairs = score(cases, ["a", "b", "c"], iou_threshold=0.5)
    assert list(rows) == list(pairs) == list(cases)
    assert pairs["partial"] == [(0, 0), (2, 1)]
    assert pairs["wrong"] == []
    assert m["tp"] == m["fn"] == 2
    assert m["fp"] == 4
    assert m["unclassified_fp"] == 1
    assert m["micro_precision"] == pytest.approx(1 / 3)
    assert m["micro_recall"] == 0.5
    assert m["micro_f1"] == 0.4
    assert m["per_class"]["a"]["f1"] == 0.4
    assert m["per_class"]["b"]["fp"] == 2
    assert not any(m["per_class"]["c"].values())
    assert not any(rows["empty"].values())
    assert rows["partial"]["fp"] == 3
    assert rows["partial"]["f1"] == pytest.approx(4 / 7)
    for name in ("tp", "fp", "fn"):
        assert sum(v[name] for v in rows.values()) == m[name]
        assert (
            sum(v[name] for v in m["per_class"].values())
            + (m["unclassified_fp"] if name == "fp" else 0)
            == m[name]
        )
    for invalid in (
        {},
        {1: ([], [], [])},
        {"1": ([b], [], [])},
        {"1": ([], [b], [])},
        {"1": ([], [], 1)},
        {"1": ([], [], ["b"])},
    ):
        with pytest.raises(ValueError):
            score(invalid, ["a"], iou_threshold=0.5)
    for classes in ([], "abc", ["a", "a"], [1]):
        with pytest.raises(ValueError):
            score(cases, classes, iou_threshold=0.5)
