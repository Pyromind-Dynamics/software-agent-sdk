"""Exercise the worker with synthetic scoring code only."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from harness_adapter.pi_adapter import checkpoint_preflight, focused_reads
from pyromind_common.platform.evaluation_dataset_loader import (
    echomind_checkpoint_options,
)
from pyromind_common.platform.evaluation_jobs import (
    InvalidEvaluationScript,
    sample_ids_digest,
    validated_submission_script,
)
from pyromind_common.platform.standard_checkpoint import (
    prepare_protocol,
    standard_checkpoint_script,
)
from pyromind_common.platform.workflow_replay import workflow_sha256


GENERATION = {
    "max_tokens": 1024,
    "temperature": 0,
    "workers": 4,
    "max_retries": 3,
    "timeout_seconds": 240,
}
TASK = r"""def load_references(samples):
    labels = load_table("/workspace/targets.jsonl")
    return {row["id"]: row["answer"] for row in labels}


def score_predictions(samples, references, predictions):
    targets = [{"id": k, "answer": v} for k, v in references.items()]
    outputs = [{"id": k, "prediction": v} for k, v in predictions.items()]
    response = run_scorer("/workspace/score.py", targets, outputs)
    return {
        "metrics": json.loads(response),
        "ranking_order": ["accuracy"],
        "per_sample": {
            key: {"passed": v == references[key]} for key, v in predictions.items()
        },
    }
"""
CLI_CALL = 'run_scorer("/workspace/score.py", targets, outputs)'
INLINE_SCORE = (
    'json.dumps({"accuracy": sum(predictions[k].casefold() == v.casefold() '
    "for k, v in references.items()) / len(references)})"
)
CLI = r"""import sys, json

targets = [json.loads(line) for line in open(sys.argv[1])]
predictions = [json.loads(line) for line in open(sys.argv[2])]
assert len(sys.argv) == 3 and len(targets) == len(predictions)
print(
    json.dumps(
        {
            "accuracy": sum(
                t["answer"] == p["prediction"] for t, p in zip(targets, predictions)
            )
            / len(targets)
        }
    )
)
"""


@pytest.fixture
def protocol(tmp_path):
    return make_protocol(tmp_path, "Run /workspace/score.py")


def make_protocol(tmp_path, rubric):
    samples = [
        {"id": str(i), "prompt": "detect", "answer": "never in inputs"}
        for i in range(6)
    ]
    data = "\n".join(json.dumps(row) for row in samples).encode()
    (tmp_path / "valid.jsonl").write_bytes(data)
    (tmp_path / "targets.jsonl").write_text(
        "\n".join(json.dumps({"id": str(i), "answer": "ok"}) for i in range(6))
    )
    (tmp_path / "score.py").write_text(CLI)
    sha = hashlib.sha256(data).hexdigest()
    (tmp_path / "init.json").write_text(
        json.dumps(
            {
                "generation": {**GENERATION, "limit": 0},
                "mode": "baseline_predictions",
                "baseline_dataset_sha256": sha,
            }
        )
    )
    storage = Mock()
    storage.read.side_effect = lambda path: (tmp_path / path.lstrip("/")).read_bytes()
    baseline = {
        "dataset_mapping": {"user_prompt_field": "prompt", "id_field": "id"},
        "task_prompt": "instruction",
        "evaluation_config_path": "/init.json",
        "dataset_sha256": sha,
        "num_samples": 6,
        "sample_ids_sha256": sample_ids_digest(samples),
    }
    storage.read_evidence_range = Mock(
        return_value=(
            b'{"id":"1","answer":"do not include","unexpected key":""}\n{"id":'
        )
    )
    result = prepare_protocol(
        storage,
        "/workspace/valid.jsonl",
        f"{rubric} /workspace/targets.jsonl /workspace/valid.jsonl",
        baseline,
    )
    assert result
    hints = result[1]
    assert hints["table_first_row_columns"] == {
        "/workspace/targets.jsonl": ["answer", "id"]
    }
    storage.read_evidence_range.assert_called_once_with("/targets.jsonl", 0, 16_384)
    assert hints["input_mapping"] == baseline["dataset_mapping"]
    assert (
        "json" in hints["allowed_imports"]
        and "posixpath" not in hints["allowed_imports"]
    )
    return result[0]


def probe(tmp_path, source):
    path = tmp_path / "test_worker.py"
    path.write_text(source)
    result = subprocess.run(
        [sys.executable, "-I", str(path), "--preflight", str(tmp_path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(result.stdout.split("EVAL_PREFLIGHT=")[1])


def paired_inputs(tmp_path, protocol, count=6):
    samples = []
    for i in range(count):
        images = [f"{i}-ref.png", f"{i}-test.png"]
        for image in images:
            (tmp_path / image).write_bytes(image.encode())
        samples.append({"id": str(i), "prompt": "detect", "images": images})
    data = "\n".join(json.dumps(row) for row in samples).encode()
    (tmp_path / "valid.jsonl").write_bytes(data)
    (tmp_path / "targets.jsonl").write_text(
        "\n".join(json.dumps({"id": str(i), "answer": "ok"}) for i in range(count))
    )
    return {
        **protocol,
        "dataset_mapping": {**protocol["dataset_mapping"], "media_field": "images"},
        "dataset_sha256": hashlib.sha256(data).hexdigest(),
        "expected_sample_count": len(samples),
        "expected_sample_ids_sha256": sample_ids_digest(samples),
    }


def runner_config(protocol, output):
    return {
        "sample_data": {"dataset": {"path": protocol["dataset_path"]}},
        "generation": protocol["generation"],
        "checkpoint_path": "/workspace/ck",
        "checkpoint_step": 1,
        "model_path": "/workspace/ck/model",
        "openai_endpoint": "http://localhost:9001/v1",
        "output_path": str(output),
        "atif_output_path": str(output / "atif.json"),
        "runner_result_path": str(output / "result.json"),
    }


@pytest.mark.parametrize("fail", [False, True])
def test_trajectory_reuses_exact_request_images_in_input_order(
    tmp_path, protocol, monkeypatch, fail
):
    protocol = paired_inputs(tmp_path, protocol)
    if fail:
        protocol["generation"] = {**protocol["generation"], "workers": 1}
    receipt = probe(tmp_path, standard_checkpoint_script(protocol, TASK))
    binding = {
        **protocol,
        "references_sha256": receipt["references_sha256"],
        "ranking_order": receipt["ranking_order"],
    }
    namespace: dict = {"__name__": "synthetic"}
    exec(
        compile(standard_checkpoint_script(binding, TASK), "worker.py", "exec"),
        namespace,
    )
    requests = []
    reads = []
    original = Path.read_bytes

    def read_bytes(path):
        if path.suffix == ".png":
            reads.append(path.name)
        return original(path)

    def inference(base, route, timeout, retries, payload=None, retry_codes=None):
        if route == "/models":
            return {"data": [{"id": "default"}]}
        requests.append(payload)
        # Simulate a source change between inference and scoring.
        if len(requests) == 6:
            (tmp_path / "0-ref.png").write_bytes(b"replaced")
        return {"choices": [{"message": {"content": "ok"}}]}

    namespace["api"] = inference
    config = runner_config(protocol, tmp_path / "run")
    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_bytes", read_bytes)
        if fail:
            patch.setattr(Path, "write_bytes", Mock(side_effect=OSError("no space")))
            with pytest.raises(OSError, match="no space"):
                namespace["run"](config, binding, tmp_path, False)
            assert 1 <= len(requests) <= 2
            assert not Path(config["runner_result_path"]).exists()
            return
        namespace["run"](config, binding, tmp_path, False)
    assert len(reads) == len(set(reads)) == 12
    assert len(requests) == 6 and all("image_url" in str(req) for req in requests)
    result = json.loads(Path(config["runner_result_path"]).read_text())
    assert type(result["worker_started_at_ms"]) is int
    timings = result["worker_timings_ms"]
    assert timings["first_response"] <= timings["inference"] <= timings["total"]
    assert all(type(v) is int and v >= 0 for v in timings.values())
    assert "worker_timings_ms" not in json.loads(
        (tmp_path / "run/metrics.json").read_text()
    )
    assert len(result["result_atif_paths"]) == 6
    for i, name in enumerate(result["result_atif_paths"]):
        atif = tmp_path / "run" / name
        record = json.loads(atif.read_text())
        assert record["trajectory_id"] == str(i)
        assert record["extra"]["eval"]["reference"] == "ok"
        paths = [
            p["path"] for p in record["steps"][0]["content"] if p["type"] == "image"
        ]
        assert [(atif.parent / path).read_bytes() for path in paths] == [
            f"{i}-ref.png".encode(),
            f"{i}-test.png".encode(),
        ]


@pytest.mark.parametrize("failure", [None, 400, 503])
def test_gt_transport_counts_recovered_retries_and_stops_after_fatal_errors(
    tmp_path, protocol, monkeypatch, failure
):
    import urllib.error
    from email.message import Message
    from io import BytesIO

    protocol = paired_inputs(tmp_path, protocol)
    protocol["generation"] = {**protocol["generation"], "workers": 1}
    source = standard_checkpoint_script(protocol, TASK)
    binding = {**protocol, **probe(tmp_path, source)}
    namespace: dict = {"__name__": "synthetic"}
    exec(compile(source, "gt_worker.py", "exec"), namespace)
    calls = []

    def urlopen(request, timeout):
        if request.full_url.endswith("/models"):
            return BytesIO(b'{"data":[{"id":"base"}]}')
        calls.append(request.get_method())
        if failure or len(calls) in (1, 3):
            raise urllib.error.HTTPError(
                request.full_url, failure or 429, "error", Message(), BytesIO(b"bad")
            )
        if len(calls) == 2:
            raise TimeoutError()
        return BytesIO(b'{"choices":[{"message":{"content":"ok"}}]}')

    monkeypatch.setattr(namespace["urllib"].request, "urlopen", urlopen)
    namespace["time"] = Mock(wraps=namespace["time"], sleep=Mock())
    config = runner_config(protocol, tmp_path / "run")
    result = Path(config["runner_result_path"])
    if failure:
        with pytest.raises(
            RuntimeError, match="HTTP 400" if failure == 400 else "retries exhausted"
        ):
            namespace["run"](config, binding, tmp_path, False)
        assert len(calls) == (1 if failure == 400 else 4)
        assert not result.exists()
        return

    namespace["run"](config, binding, tmp_path, False)
    assert len(calls) == 9 and namespace["time"].sleep.call_count == 3
    manifest = json.loads(result.read_bytes())
    assert manifest["request_counts"] == {
        "samples": 6,
        "retried_samples": 1,
        "retries": 3,
        "rate_limited": 2,
    }
    durations = manifest["worker_timings_ms"]
    assert (
        0
        <= durations["request_p50"]
        <= durations["request_p95"]
        <= durations["request_max"]
        <= durations["inference"]
    )
    scored = json.loads((tmp_path / "run/metrics.json").read_bytes())
    assert scored["accuracy"] == 1 and "request_counts" not in scored


def test_gt_preview_samples_match_registered_trajectories(tmp_path, protocol):
    count = 225
    data = [{"id": str(i), "prompt": "detect"} for i in range(count)]
    raw = json.dumps(data).encode()
    (tmp_path / "valid.jsonl").write_bytes(raw)
    (tmp_path / "targets.jsonl").write_text(
        json.dumps([{"id": row["id"], "answer": "答案 " + row["id"]} for row in data])
    )
    protocol.update(
        dataset_sha256=hashlib.sha256(raw).hexdigest(),
        expected_sample_ids_sha256=sample_ids_digest(data),
        expected_sample_count=count,
    )
    source = standard_checkpoint_script(protocol, TASK)
    receipt = probe(tmp_path, source)
    assert receipt.get("probe_count") == 3, receipt
    namespace: dict = {"__name__": "synthetic"}
    exec(compile(source, "gt_worker.py", "exec"), namespace)
    namespace["api"] = lambda base, route, *args: (
        {"data": [{"id": "default"}]}
        if route == "/models"
        else {"choices": [{"message": {"content": "ok"}}]}
    )
    binding = {**protocol, **receipt}
    namespace["run"](runner_config(protocol, tmp_path), binding, tmp_path, False)
    paths = json.loads((tmp_path / "result.json").read_text())["result_atif_paths"]
    rows = [json.loads((tmp_path / path).read_bytes()) for path in paths]
    labels = {r["trajectory_id"]: r["extra"]["eval"]["reference"] for r in rows}
    assert len(labels) == 50 and "0" in labels and "224" in labels
    assert namespace["fingerprint"](labels) == receipt["preview_references_sha256"]
    assert receipt["preview_references_sha256"] != receipt["references_sha256"]


@pytest.mark.parametrize(
    ("message", "reasoning", "parser"),
    [
        (
            {"content": "<think>private</think>ok", "reasoning_content": "trace"},
            "trace",
            None,
        ),
        (
            {"content": "<think>private</think>ok", "reasoning_content": "  "},
            "private",
            None,
        ),
        ({"content": "private</think>ok"}, "private", None),
        ({"content": "ok"}, None, None),
        (
            {"analysis_text": "trace", "output_text": "ok"},
            "trace",
            {"reasoning_field": "analysis_text", "answer_field": "output_text"},
        ),
        ({"content": "<reasoning>trace</reasoning>ok"}, None, {"tag": "analysis"}),
    ],
)
def test_checkpoint_inherits_verified_thinking_and_only_scores_final_text(
    tmp_path, protocol, message, reasoning, parser
):
    config = json.loads((tmp_path / "init.json").read_bytes())
    generation = config["generation"]
    generation.update(
        chat_template_kwargs={"enable_thinking": True}, require_reasoning=True
    )
    if parser:
        generation["response_parser"] = parser
    storage = Mock()
    storage.read.side_effect = lambda path: (tmp_path / path.lstrip("/")).read_bytes()
    baseline = {
        **protocol,
        "evaluation_config_path": "/init.json",
        "evaluation_config_sha256": workflow_sha256(config),
        "num_samples": protocol["expected_sample_count"],
        "sample_ids_sha256": protocol["expected_sample_ids_sha256"],
    }
    args = (storage, "/workspace/valid.jsonl", "/workspace/score.py", baseline)
    with pytest.raises(InvalidEvaluationScript, match="configuration"):
        prepare_protocol(*args)
    (tmp_path / "init.json").write_text(json.dumps(config))
    if parser:
        with pytest.raises(InvalidEvaluationScript, match="verified Init"):
            prepare_protocol(*args[:-1], {**baseline, "evaluation_config_sha256": None})
    result = prepare_protocol(*args)
    assert result
    binding, _ = result
    source = standard_checkpoint_script(binding, TASK)
    binding.update(probe(tmp_path, source))
    worker: dict = {"__name__": "test"}
    exec(source, worker)
    requests = []

    def infer(base, route, timeout, retries, payload=None, retry_codes=None):
        if route == "/models":
            return {"data": [{"id": "default"}]}
        assert payload is not None
        requests.append(payload)
        assert payload["chat_template_kwargs"] == {"enable_thinking": True}
        assert "require_reasoning" not in payload
        assert "response_parser" not in payload
        return {"choices": [{"message": message}]}

    worker["api"] = infer
    options = runner_config(binding, tmp_path)
    if parser:
        changed = {**options["generation"], "response_parser": {"tag": "thoughts"}}
        with pytest.raises(ValueError, match="Checkpoint generation differs"):
            worker["run"]({**options, "generation": changed}, binding, tmp_path, False)
        assert not requests
    if reasoning is None:
        with pytest.raises(
            ValueError, match="verified Init parser" if parser else "reasoning"
        ):
            worker["run"](options, binding, tmp_path, False)
        assert len(requests) == 1
        assert not (tmp_path / "metrics.json").exists()
        return
    worker["run"](options, binding, tmp_path, False)
    saved = (tmp_path / "predictions.jsonl").read_text().splitlines()
    assert len(requests) == 6
    assert [json.loads(line) for line in saved] == [
        {"id": str(i), "prediction": "ok", "reasoning": reasoning} for i in range(6)
    ]
    assert json.loads((tmp_path / "metrics.json").read_bytes())["accuracy"] == 1


def test_gt_preflight_and_worker_use_same_protocol(tmp_path, protocol):
    assert protocol["generation"] == GENERATION
    source = standard_checkpoint_script(protocol, TASK)
    receipt = probe(tmp_path, source)
    assert receipt.get("probe_count") == 3, receipt
    assert receipt["sample_count"] == 6 and receipt["cli_count"] == 1
    assert receipt["preview_references_sha256"] == receipt["references_sha256"]
    binding = {
        **protocol,
        "references_sha256": receipt["references_sha256"],
        "ranking_order": receipt["ranking_order"],
    }
    worker = standard_checkpoint_script(binding, TASK)
    assert (
        validated_submission_script(
            worker,
            failed_script_sha256=None,
            require_sample_loader=True,
            use_repair_script=True,
            require_checkpoint_options=True,
        )
        == worker
    )
    namespace: dict = {"__name__": "synthetic"}
    exec(compile(worker, "gt_worker.py", "exec"), namespace)
    messages = []

    def inference(base, route, timeout, retries, payload=None, retry_codes=None):
        if route == "/models":
            return {"data": [{"id": "default"}]}
        assert payload is not None
        messages.append(payload)
        assert "never in inputs" not in str(payload)
        assert payload["messages"][0] == {"role": "system", "content": "instruction"}
        assert payload["max_tokens"] == 1024 and payload["temperature"] == 0
        assert not {"workers", "timeout_seconds", "max_retries", "limit"}.intersection(
            payload
        )
        return {"choices": [{"message": {"content": "ok"}}]}

    namespace["api"] = inference
    config = runner_config(protocol, tmp_path)
    namespace["run"](config, binding, tmp_path, False)
    assert len(messages) == 6
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert metrics["accuracy"] == 1 and metrics["prediction_source"] == "inference"
    assert metrics["model_path"] == config["model_path"]
    assert (
        len(json.loads((tmp_path / "result.json").read_text())["result_atif_paths"])
        == 6
    )
    (tmp_path / "targets.jsonl").write_text(
        (tmp_path / "targets.jsonl").read_text().replace("ok", "different")
    )
    with pytest.raises(ValueError, match="References changed"):
        namespace["run"](config, binding, tmp_path, False)
    assert len(messages) == 6


@pytest.fixture
def joined_scorer(tmp_path, protocol):
    scorer = tmp_path / "score.py"
    scorer.write_text(
        """import json, sys
assert sys.argv[1::2] == ["--manifest", "--gold", "--predictions"]
manifest, gold, outputs = sys.argv[2::2]
assert manifest == gold != outputs
matches = 0
rows = zip(open(manifest), open(gold), open(outputs), strict=True)
for i, (meta, truth, output) in enumerate(rows):
    row, prediction = json.loads(meta), json.loads(output)
    answer = json.loads(json.loads(truth)["messages"][-1]["content"])
    assert row["id"] == prediction["id"] == str(i)
    assert row["label"] == answer["result"] and row["category"] == answer["reason"]
    matches += json.loads(prediction["output"]) == answer
print(json.dumps({"matches": matches}))
"""
    )
    protocol["scorers"]["/workspace/score.py"] = hashlib.sha256(
        scorer.read_bytes()
    ).hexdigest()
    adapter = r"""def load_references(samples):
    return {s["id"]: json.dumps(json.loads(s["answer"]), ensure_ascii=False)
            for s in samples}


def score_predictions(samples, references, predictions):
    targets, outputs = [], []
    for sample in samples:
        key = sample["id"]
        truth = json.loads(references[key])
        targets.append({
            "id": key, "label": truth["result"], "category": truth["reason"],
            "messages": [{"role": "assistant", "content": references[key]}],
        })
        outputs.append({"id": key, "output": predictions[key]})
    result = run_scorer("/workspace/score.py", targets, outputs, [
        "--manifest", "targets", "--gold", "targets", "--predictions", "predictions"
    ])
    return {"metrics": json.loads(result), "ranking_order": ["matches"],
            "per_sample": {key: {} for key in references}}
"""
    samples = [
        {"id": str(i), "prompt": "detect", "answer": '{"result":"ok","reason":"正常"}'}
        for i in range(6)
    ]
    data = "\n".join(json.dumps(row) for row in samples).encode()
    (tmp_path / "valid.jsonl").write_bytes(data)
    protocol["dataset_sha256"] = hashlib.sha256(data).hexdigest()
    return samples, adapter


def test_joined_manifest_and_gold_use_one_file_and_separate_predictions(
    tmp_path, protocol, joined_scorer
):
    samples, adapter = joined_scorer
    scorer = tmp_path / "score.py"
    source = standard_checkpoint_script(protocol, adapter)
    proof = probe(tmp_path, source)
    assert proof["probe_count"] == 3 and proof["cli_count"] == 1
    worker: dict = {"__name__": "synthetic"}
    exec(source, worker)
    load, score = worker["task_adapter"](tmp_path, protocol, set())
    references = load(samples)
    predictions = {s["id"]: s["answer"] for s in samples}
    assert score(samples, references, predictions)["metrics"] == {"matches": 6}
    for change in (
        'targets[0]["label"] = "wrong"',
        "outputs.pop()",
        "targets.reverse()",
    ):
        broken = adapter.replace("    result =", f"    {change}\n    result =")
        error = probe(tmp_path, standard_checkpoint_script(protocol, broken))["error"]
        assert "Scorer CLI failed" in error
    scorer.write_text("raise AssertionError()")
    assert "approved program" in probe(tmp_path, source)["error"]


@pytest.mark.parametrize("change", ["none", "criteria", "draft", "unverified"])
async def test_reprobe_unsubmitted_cli_draft_with_current_worker(
    tmp_path, protocol, joined_scorer, monkeypatch, change
):
    preflight = checkpoint_preflight
    _, source = joined_scorer
    watch = {"training_run": "t", "config": {"sample_data": "valid", "rubric": "gt"}}
    criteria = {"baseline": {"num_samples": protocol["expected_sample_count"]}}
    key = preflight.preflight_key(watch, 2)
    context = preflight.digest(json.dumps([key, criteria], sort_keys=True))
    error = "No complete adapter returned. Implement both required functions."
    failure = preflight.validation_failure(
        source, preflight.LEGACY_CLI_ERROR, context, {}
    )
    previous = tmp_path / f"{key}.json"
    previous.write_text(
        json.dumps(
            {
                "context": context,
                "phase": "failed",
                "reason": "script_validation_failed",
                "failure_category": "script_preflight",
                "failures": {failure["failure_fingerprint"]: failure["error"]},
                "error": error,
                "rejected_adapter": source
                if change != "draft"
                else source.replace("matches", "other"),
            }
        )
    )
    old_bytes = previous.read_bytes()
    if change == "criteria":
        criteria["baseline"]["max_tokens"] = 512
    monkeypatch.setattr(preflight, "prepare_protocol", lambda *_: (protocol, {}))
    probe_worker = Mock(side_effect=lambda _, script, count: probe(tmp_path, script))
    monkeypatch.setattr(preflight, "probe_scorer", probe_worker)
    generate = AsyncMock(return_value={"phase": "waiting_submission"})
    result = await preflight.prepare_checkpoint(
        tmp_path,
        watch,
        criteria,
        3,
        Mock(),
        AsyncMock(),
        generate,
        previous_failure=error,
        allow_worker_reuse=change != "unverified",
    )
    assert previous.read_bytes() == old_bytes
    if change == "none":
        generate.assert_not_awaited()
        probe_worker.assert_called_once()
        assert result["phase"] == "preflight_ready"
        assert result["reused_attempt"] == 2 and result["cli_count"] == 1
        assert result["script_sha256"] == preflight.digest(result["script"])
    else:
        generate.assert_awaited_once()
        probe_worker.assert_not_called()
        assert "reused_attempt" not in result


@pytest.mark.parametrize(
    ("replacement", "error"),
    [
        (
            "outputs, ['--targets','targets','--predictions','predictions'])",
            "Scorer CLI failed",
        ),
        ("outputs).replace('accuracy','other')", "non-numeric ranking metric"),
        ("outputs, ['targets', 'targets', 'predictions'])", "targets=2, predictions=1"),
        ("outputs, ['targets', 'predictions', 'predictions'])", "predictions=2"),
        ("outputs, ['--manifest', 'targets', '--gold', 'targets'])", "predictions=0"),
        (
            "outputs, '--manifest targets --other targets "
            "--predictions predictions'.split())",
            "targets=2, predictions=1",
        ),
    ],
)
def test_cli_and_metric_fail_before_inference(tmp_path, protocol, replacement, error):
    task = TASK.replace("outputs)", replacement)
    assert error in probe(tmp_path, standard_checkpoint_script(protocol, task))["error"]


def test_required_cli_cannot_be_replaced_by_case_insensitive_scoring(
    tmp_path, protocol
):
    task = TASK.replace(CLI_CALL, INLINE_SCORE)
    assert (
        "Use run_scorer"
        in probe(tmp_path, standard_checkpoint_script(protocol, task))["error"]
    )

    # An adapter can invoke the CLI on the three probe rows but skip it at scale.
    task = TASK.replace(
        CLI_CALL, f"{CLI_CALL} if len(samples) <= 3 else {INLINE_SCORE}"
    )
    proof = probe(tmp_path, standard_checkpoint_script(protocol, task))
    assert proof["cli_count"] == 1
    binding = {**protocol, **proof}
    worker: dict = {"__name__": "synthetic"}
    exec(standard_checkpoint_script(binding, task), worker)
    worker["api"] = lambda base, route, *args: (
        {"data": [{"id": "default"}]}
        if route == "/models"
        else {"choices": [{"message": {"content": "OK"}}]}
    )
    with pytest.raises(ValueError, match="Use run_scorer"):
        worker["run"](runner_config(protocol, tmp_path), binding, tmp_path, False)


def test_preflight_checks_all_labels_and_scoring_program(tmp_path, protocol):
    source = standard_checkpoint_script(protocol, TASK)
    labels = tmp_path / "targets.jsonl"
    original = labels.read_text()
    labels.write_text("\n".join(original.splitlines()[:-1]))
    assert "all original" in probe(tmp_path, source)["error"]
    labels.write_text(original)
    (tmp_path / "score.py").write_text("raise AssertionError()")
    assert "approved program" in probe(tmp_path, source)["error"]
    with pytest.raises(InvalidEvaluationScript, match="Remove import"):
        standard_checkpoint_script(protocol, "import subprocess\n" + TASK)
    with pytest.raises(InvalidEvaluationScript, match="rsplit"):
        standard_checkpoint_script(protocol, "import posixpath\n" + TASK)


@pytest.mark.parametrize(
    "options",
    [
        {"max_tokens": 1024, "temperature": 0},
        {"max_completion_tokens": 1024, "temperature": 0},
    ],
)
def test_generation_mismatch_lists_exact_fields(options):
    with pytest.raises(ValueError, match="missing=.*workers") as error:
        echomind_checkpoint_options({"generation": options}, 220, GENERATION)
    if "max_completion_tokens" in options:
        assert "extra=['max_completion_tokens']" in str(error.value)


def test_claim_rejects_stale_updates_and_tracks_phase_times(tmp_path):
    from pyromind_runtime.infrastructure.sqlite_checkpoint_evaluations import (
        CheckpointEvaluations,
    )
    from pyromind_runtime.ports.checkpoint_evaluations import current_eval_claim

    ledger = CheckpointEvaluations(tmp_path)
    scope = dict(owner="u", conversation="c", project="p", route="cluster")
    watch = {**scope, "training_run": "t", "config": {"node_id": "s"}}
    assert ledger.mark_progress(watch, "merge", 20, status="running")
    key, _ = ledger.register(
        owner=scope["owner"],
        conversation=scope["conversation"],
        project=scope["project"],
        route=scope["route"],
        training_run="t",
        node="s",
        checkpoint="ck",
        step=20,
        kind="checkpoint",
        attempt=1,
        config={},
    )
    lease = ledger.claim_attempt(key, {})
    assert lease
    assert ledger.claim_attempt(key, {}) is None
    ledger.release_attempt(key, lease)
    valid = ledger.claim_attempt(key, {})
    assert valid
    token = current_eval_claim.set((key, lease))
    try:
        ledger.record(key, {"phase": "failed"})
    finally:
        current_eval_claim.reset(token)
    assert ledger.terminal_receipt(key) is None
    ledger.record(
        key, {"phase": "waiting_submission", "pilot_attempt_id": "a", "pilot_step": 10}
    )
    pilot = ledger.attempts(**scope)[0]["receipt"]
    assert ledger.claim_attempt(key, pilot) is None
    ledger.release_attempt(key, valid)
    assert ledger.claim_attempt(key, {}) is None
    # A watch created by an older host may still have a capacity wait on disk.
    # Resuming it must settle both historical waits without creating a new one.
    assert ledger.mark_progress(
        watch, "capacity", 20, status="waiting", reason="evaluation_capacity"
    )
    waiting = {"phase": "waiting_submission", "reason": "evaluation_capacity"}
    ledger.record(key, waiting)
    valid = ledger.claim_attempt(key, waiting)
    assert valid
    assert ledger.mark_progress(watch, "submission", 20, status="running")
    ledger.record(key, {"status": "waiting", "reason": "gpu_unavailable"})
    assert ledger.progress(**scope)[-1]["reason"] == "gpu_unavailable"
    assert ledger.mark_progress(watch, "submission", 20, status="running")
    ledger.record(key, {"phase": "submitted", "run_id": 42})
    ledger.record(key, {"phase": "waiting_report", "run_id": 42})
    verifying = ledger.progress(**scope)[-1]
    assert (verifying["phase"], verifying["status"]) == ("verified", "running")
    assert verifying["ended_at"] is None
    ledger.record(
        key, {"phase": "waiting_report", "run_id": 42, "scoring_verified": True}
    )
    ledger.record(key, {"phase": "submitted", "run_id": 42})
    assert ledger.attempts(**scope)[0]["receipt"]["scoring_verified"]
    ledger.record(
        key, {"phase": "report_ready", "run_id": 42, "scoring_verified": True}
    )
    progress = ledger.progress(**scope)
    assert [item["phase"] for item in progress] == [
        "merge",
        "pilot",
        "capacity",
        "submission",
        "execution",
        "verified",
        "publish",
    ]
    assert all(item["ended_at"] >= item["started_at"] for item in progress)
    assert progress[1]["pilot_step"] == 10
    assert progress[1]["ended_at"] <= progress[3]["started_at"]
    assert progress[2]["ended_at"] <= progress[3]["started_at"]
    assert progress[3]["ended_at"] <= progress[4]["started_at"]
    assert progress[5]["started_at"] == verifying["started_at"]
    assert progress[4]["ended_at"] <= progress[5]["started_at"]
    assert progress[5]["ended_at"] <= progress[6]["started_at"]
    assert ledger.claim_attempt(key, pilot) is None
    assert not ledger.progress(**{**scope, "owner": "other"})
    ledger.release_attempt(key, valid)


@pytest.mark.parametrize(
    "change",
    [
        "none",
        "script",
        "missing_cli",
        "criteria",
        "references",
        "dataset",
        "other_error",
        "unverified",
    ],
)
async def test_preflight_rechecks_exact_worker_only_on_unsubmitted_version_mismatch(
    tmp_path, protocol, monkeypatch, change
):
    from unittest.mock import AsyncMock

    from harness_adapter.pi_adapter import checkpoint_preflight as preflight
    from pyromind_common.platform.evaluation_jobs import PREFLIGHT_VERSION_MISMATCH

    watch = {"training_run": "t", "config": {"sample_data": "valid", "rubric": "gt"}}
    criteria = {"baseline": {"num_samples": protocol["expected_sample_count"]}}
    monkeypatch.setattr(preflight, "prepare_protocol", lambda *args: (protocol, {}))
    proof = probe(tmp_path, standard_checkpoint_script(protocol, TASK))
    sandbox = Mock(return_value=proof)
    monkeypatch.setattr(preflight, "probe_scorer", sandbox)

    async def generate(evidence, validate):
        return await validate("submit_checkpoint", {"script_content": TASK})

    runner = AsyncMock(side_effect=generate)
    common = (tmp_path, watch, criteria)
    deps = (Mock(), AsyncMock(), runner)
    first = await preflight.prepare_checkpoint(*common, 1, *deps)
    file = tmp_path / (preflight.preflight_key(watch, 1) + ".json")
    error = PREFLIGHT_VERSION_MISMATCH
    if change == "script":
        file.write_text(json.dumps({**first, "script": "# unverified"}))
    elif change == "missing_cli":
        file.write_text(json.dumps({**first, "cli_count": 0}))
    elif change == "criteria":
        criteria["baseline"]["max_tokens"] = 270
    elif change == "references":
        sandbox.return_value = {**proof, "references_sha256": "2" * 64}
    elif change == "dataset":
        protocol["dataset_sha256"] = "3" * 64
    elif change == "other_error":
        error = "Wrong results"
    original = file.read_bytes()
    second = await preflight.prepare_checkpoint(
        *common,
        2,
        *deps,
        previous_failure=error,
        allow_worker_reuse=change != "unverified",
    )
    assert second["phase"] == "preflight_ready"
    assert file.read_bytes() == original
    assert second["context"] != first["context"]
    assert runner.await_count == (1 if change == "none" else 2)
    assert sandbox.call_count == (3 if change == "references" else 2)
    if change == "none":
        assert second["reused_attempt"] == 1
        assert second["script"] == first["script"]
        assert sandbox.call_args.args[1] == first["script"]
    else:
        assert "reused_attempt" not in second
    assert second == await preflight.prepare_checkpoint(*common, 2, *deps)


async def test_preflight_recovers_candidate_without_regeneration(
    tmp_path, protocol, monkeypatch
):
    from unittest.mock import AsyncMock

    from harness_adapter.pi_adapter import checkpoint_preflight as preflight

    watch = {"training_run": "t", "config": {"sample_data": "valid", "rubric": "gt"}}
    monkeypatch.setattr(preflight, "prepare_protocol", lambda *args: (protocol, {}))
    proof = probe(tmp_path, standard_checkpoint_script(protocol, TASK))
    sandbox = Mock(side_effect=[RuntimeError("unavailable"), proof])
    monkeypatch.setattr(preflight, "probe_scorer", sandbox)

    async def generate(evidence, validate):
        assert evidence["preflight"]
        return await validate("submit_checkpoint", {"script_content": TASK})

    runner = AsyncMock(side_effect=generate)
    params = (tmp_path, watch, {"baseline": {}}, 1, Mock(), AsyncMock(), runner)
    waiting = await preflight.prepare_checkpoint(*params)
    assert waiting["phase"] == "waiting_submission" and waiting["candidate"] == TASK
    with monkeypatch.context() as override:
        override.setattr(preflight, "time", Mock(time=lambda: waiting["retry_at"] + 1))
        ready = await preflight.prepare_checkpoint(*params)
    assert ready["phase"] == "preflight_ready"
    assert ready == await preflight.prepare_checkpoint(*params)
    runner.assert_awaited_once()
    assert sandbox.call_count == 2
    assert not {"run_id", "job_id"}.intersection(ready)

    # A cached probe from an older host may have skipped the mandatory CLI.
    path = tmp_path / (preflight.preflight_key(watch, 1) + ".json")
    path.write_text(json.dumps({**ready, "cli_count": 0}))
    sandbox.side_effect = [proof]
    assert (await preflight.prepare_checkpoint(*params))["cli_count"] == 1
    assert sandbox.call_count == 3


def test_preflight_failure_fingerprints_ignore_whitespace_but_bind_criteria():
    from harness_adapter.pi_adapter.checkpoint_preflight import validation_failure

    rejected = {}
    first = validation_failure("x=1", "bad CLI", "a", rejected)
    rejected[first["failure_fingerprint"]] = first["error"]
    assert validation_failure("x = 1\n", "bad CLI", "a", rejected)["repeated_failure"]
    assert not validation_failure("x=1", "bad CLI", "b", rejected)["repeated_failure"]
    assert not validation_failure("x=1", "bad GT", "a", rejected)["repeated_failure"]


def test_changed_init_file_never_falls_back_to_an_unbound_scorer(tmp_path, protocol):
    storage = Mock()
    storage.read.return_value = b'{"id":"changed"}\n'
    baseline = {
        **protocol,
        "dataset_path": "/valid.jsonl",
        "evaluation_config_path": "/init.json",
    }
    with pytest.raises(InvalidEvaluationScript, match="dataset has changed"):
        prepare_protocol(storage, "/workspace/valid.jsonl", "score", baseline)


async def test_replay_verified_worker_on_saved_init_without_inference(
    tmp_path, protocol, monkeypatch
):
    from unittest.mock import AsyncMock

    from harness_adapter.pi_adapter import checkpoint_preflight as preflight
    from harness_adapter.pi_adapter.sandbox_workspace import RemoteSandboxWorkspace

    watch = {"training_run": "t", "config": {"managed": True}}
    protocol["evaluation_config_sha256"] = workflow_sha256(
        json.loads((tmp_path / "init.json").read_bytes())
    )
    result = probe(tmp_path, standard_checkpoint_script(protocol, TASK))
    binding = {
        **protocol,
        "references_sha256": result["references_sha256"],
        "ranking_order": result["ranking_order"],
    }
    worker = standard_checkpoint_script(binding, TASK)
    worker_digest = hashlib.sha256(worker.encode()).hexdigest()
    candidate = {"binding": binding, "script": worker, "script_sha256": worker_digest}
    path = tmp_path / "preflight" / (preflight.preflight_key(watch, 1) + ".json")
    path.parent.mkdir()
    path.write_text(json.dumps(candidate))
    reports = [
        {
            "verified_execution": {"run_id": 1},
            "script_sha256": worker_digest,
            "verified_sample_ids_sha256": binding["expected_sample_ids_sha256"],
            "dataset_sha256": binding["dataset_sha256"],
            "attempt_id": "1",
        }
    ]
    rows = [
        {
            "id": str(i),
            "sample": {"id": str(i)},
            "prediction": "ok" if i < 3 else "wrong",
            "reasoning": "not part of the answer",
        }
        for i in reversed(range(6))
    ]
    saved = tmp_path / "predictions.jsonl"

    def save(items):
        saved.write_text("\n".join(map(json.dumps, items)))
        sha = hashlib.sha256(saved.read_bytes()).hexdigest()
        (tmp_path / "report.json").write_text(
            json.dumps(
                {
                    "status": "succeeded",
                    "scoring_status": "unscored",
                    "predictions_sha256": sha,
                }
            )
        )
        return sha

    ref = {
        "metrics_path": "/metrics.json",
        "evaluation_config_sha256": binding["evaluation_config_sha256"],
        "predictions_sha256": save(rows),
        "num_samples": 6,
        "sample_ids_sha256": binding["expected_sample_ids_sha256"],
        "dataset_sha256": binding["dataset_sha256"],
    }
    get = AsyncMock(return_value=Mock(spec=RemoteSandboxWorkspace))

    def run(workspace, script, *, worker):
        (tmp_path / "worker.py").write_text(worker)
        return probe(tmp_path, script)

    monkeypatch.setattr(preflight, "_sandbox_result", run)

    async def replay():
        return await preflight.score_init_predictions(
            tmp_path, watch, ref, reports, [{"id": "1", "attempt": 1}], get
        )

    saved.write_text("changed")
    assert await replay() is None
    ref["predictions_sha256"] = save([rows[0], *rows[:-1]])
    assert await replay() is None
    ref["predictions_sha256"] = save([{**rows[0], "error": "timeout"}, *rows[1:]])
    assert await replay() is None
    ref["predictions_sha256"] = save(rows)
    baseline = await replay()
    assert baseline and baseline["metrics"][-1] == {
        "label": "accuracy",
        "value": 0.5,
        "unit": "number",
    }
    assert baseline["script_sha256"] == worker_digest
    assert baseline["scoring_status"] == "scored"
    assert baseline["scoring_source"] == "checkpoint_replay"
    assert "metrics_path" not in baseline
    get.reset_mock()
    assert await replay() == baseline
    ref["evaluation_config_sha256"] = "0" * 64
    assert await replay() is None
    ref["evaluation_config_sha256"] = binding["evaluation_config_sha256"]
    reports[0]["script_sha256"] = "different"
    assert await replay() is None
    get.assert_not_awaited()

    # Even a previously accepted worker must use the approved CLI on Init.
    worker = standard_checkpoint_script(binding, TASK.replace(CLI_CALL, INLINE_SCORE))
    candidate["script"] = worker
    candidate["script_sha256"] = reports[0]["script_sha256"] = preflight.digest(worker)
    path.write_text(json.dumps(candidate))
    with monkeypatch.context() as legacy:
        legacy.setattr(
            preflight, "_INIT_SCORE", """print('EVAL_PREFLIGHT={"accuracy": 1}')"""
        )
        assert await replay()  # Populate the old, permissive replay cache.
    get.reset_mock()
    assert await replay() is None
    get.assert_awaited_once()


def test_parity_reference_does_not_become_a_mandatory_cli(tmp_path):
    from pyromind_common.platform.standard_checkpoint import is_parity_reference

    ref = "/workspace/score.py"
    rubric = f"Validate parser and matcher parity against {ref} on edge cases."
    assert is_parity_reference(rubric, ref, "def parse(text): pass")
    assert is_parity_reference(f"Use the same scoring as {ref}:parse", ref, CLI)
    assert is_parity_reference(ref, ref, "def score(text): return text")
    assert not is_parity_reference(ref, ref, CLI)
    assert not is_parity_reference(f"See {ref}:parse and execute {ref}.", ref, CLI)
    assert not is_parity_reference(f"Run {ref}:42", ref, CLI)
    assert not is_parity_reference(f"{ref}:请执行", ref, CLI)
    assert not is_parity_reference(rubric, ref, "from sys import argv")
    assert not is_parity_reference(rubric + f" Execute {ref}", ref, "pass")
    assert not is_parity_reference(f"run {ref}", ref, "pass")
    protocol = make_protocol(tmp_path, f"Compare {ref}:parse and {ref}:match")
    task = TASK.replace(CLI_CALL, INLINE_SCORE)
    proof = probe(tmp_path, standard_checkpoint_script(protocol, task))
    assert proof["sample_count"] > 0 and proof["cli_count"] == 0
    protocol["parity_references"][ref] = "0" * 64
    result = probe(tmp_path, standard_checkpoint_script(protocol, task))
    assert "Parity reference changed" in str(result)


@pytest.mark.parametrize("explicit", [False, True])
async def test_retry_reprobes_adapter_without_requiring_cli_or_worker_checksum(
    tmp_path, monkeypatch, explicit
):
    from unittest.mock import AsyncMock

    from harness_adapter.pi_adapter import checkpoint_preflight as pf

    protocol = make_protocol(tmp_path, "Match /workspace/score.py:parse")
    assert not protocol["scorers"] and protocol["parity_references"]
    source = TASK.replace(CLI_CALL, INLINE_SCORE)
    watch = {"training_run": "t", "config": {"sample_data": "valid", "rubric": "gt"}}
    criteria = {"baseline": {}}
    key = pf.preflight_key(watch, 1)
    previous = {
        "phase": "failed",
        "context": pf.digest(json.dumps([key, criteria], sort_keys=True)),
        "rejected_adapter": "bad" if explicit else source,
    }
    (tmp_path / f"{key}.json").write_text(json.dumps(previous))
    monkeypatch.setattr(pf, "prepare_protocol", lambda *args: (protocol, {}))
    monkeypatch.setattr(
        pf, "probe_scorer", lambda _, worker, count: probe(tmp_path, worker)
    )
    args = (
        tmp_path,
        watch,
        criteria,
        2,
        Mock(),
        AsyncMock(),
        AsyncMock(side_effect=AssertionError),
    )
    if explicit:
        with monkeypatch.context() as patch:
            patch.setattr(pf, "prepare_protocol", Mock(side_effect=TimeoutError))
            waiting = await pf.prepare_checkpoint(*args, adapter_source=source)
            assert waiting["phase"] == "waiting_submission"
        monkeypatch.setattr(pf, "time", Mock(time=lambda: waiting["retry_at"] + 1))
    result = await pf.prepare_checkpoint(
        *args, previous_failure="No complete adapter returned"
    )
    assert result["phase"] == "preflight_ready" and result["cli_count"] == 0
    assert pf.read_preflight(tmp_path, watch, 1, criteria) == previous
    assert not pf.read_preflight(tmp_path, watch, 1, {"baseline": {"num_samples": 123}})


async def test_preflight_repair_starts_on_first_failure_without_checkpoint(
    tmp_path, protocol, monkeypatch
):
    from unittest.mock import AsyncMock

    from harness_adapter.pi_adapter import checkpoint_preflight as preflight

    watch = {"training_run": "t", "config": {"sample_data": "valid", "rubric": "gt"}}
    monkeypatch.setattr(preflight, "prepare_protocol", lambda *args: (protocol, {}))
    proof = probe(tmp_path, standard_checkpoint_script(protocol, TASK))
    monkeypatch.setattr(preflight, "probe_scorer", Mock(return_value=proof))
    calls = []
    bad = "def invalid_script(): pass"

    async def generate(evidence, validate):
        calls.append(evidence.get("repair_round", 0))
        if len(calls) == 1:
            return await validate("submit_checkpoint", {"script_content": bad})
        assert evidence["previous_script"] == bad
        assert "load_references" in evidence["previous_failure"]
        assert "load_references" in evidence["prior_validation_errors"][-1]
        return await validate("submit_checkpoint", {"script_content": TASK})

    params = (tmp_path, watch, {"baseline": {}}, 1, Mock(), AsyncMock(), generate)
    result = await preflight.prepare_checkpoint(
        *params, on_repair=AsyncMock(side_effect=lambda n: calls.append(-n))
    )
    assert calls == [0, -1, 1]
    assert result["phase"] == "preflight_ready" and result["validation_failures"] == 1
    assert result["preview_references_sha256"] == proof["preview_references_sha256"]
    assert not {"run_id", "job_id", "rejected_adapter", "error"}.intersection(result)
    assert result == await preflight.prepare_checkpoint(*params)
    assert calls == [0, -1, 1]


@pytest.mark.parametrize("stop_repair", [False, True])
async def test_preflight_persists_repair_limit_and_never_retries_invalid_inputs(
    tmp_path, protocol, monkeypatch, stop_repair
):
    from unittest.mock import AsyncMock

    from harness_adapter.pi_adapter import checkpoint_preflight as preflight

    watch = {"training_run": "t", "config": {"sample_data": "valid", "rubric": "gt"}}
    monkeypatch.setattr(preflight, "prepare_protocol", lambda *args: (protocol, {}))
    calls = []

    async def generate(evidence, validate) -> dict:
        calls.append(evidence.get("repair_round", 0))
        if stop_repair and evidence.get("repair_round"):
            assert "load_references" in evidence["previous_failure"]
            return {
                "phase": "failed",
                "reason": "script_validation_failed",
                "error": "No complete adapter returned",
            }
        return await validate("submit_checkpoint", {"script_content": "invalid"})

    params = (tmp_path, watch, {"baseline": {}}, 1, Mock(), AsyncMock(), generate)
    result = await preflight.prepare_checkpoint(*params)
    assert (
        result["phase"] == "failed" and result["reason"] == "script_validation_failed"
    )
    assert await preflight.prepare_checkpoint(*params) == result
    assert calls == [0, 1, 2, 3]
    assert result["validation_failures"] == 4
    assert len(result["failures"]) == 1
    assert "load_references" in result["error"]
    monkeypatch.setattr(
        preflight,
        "prepare_protocol",
        Mock(side_effect=preflight.InvalidEvaluationScript("changed")),
    )
    result = await preflight.prepare_checkpoint(*(*params[:3], 2, *params[4:]))
    assert result["reason"] == "preflight_input_invalid"
    assert calls == [0, 1, 2, 3]


@pytest.mark.parametrize(
    "error",
    [
        None,
        "ValueError: Specify targets and predictions exactly once in CLI arguments",
        "ValueError: Expected one targets and one predictions argument or "
        "--manifest targets --gold targets --predictions predictions, "
        "got targets=2, predictions=0",
    ],
)
async def test_generation_stops_preserve_the_last_probe_failure(
    tmp_path, protocol, monkeypatch, error
):
    watch = {"training_run": "t", "config": {"sample_data": "valid", "rubric": "gt"}}
    monkeypatch.setattr(
        checkpoint_preflight, "prepare_protocol", lambda *_: (protocol, {})
    )
    monkeypatch.setattr(
        checkpoint_preflight,
        "probe_scorer",
        Mock(side_effect=InvalidEvaluationScript(error)),
    )

    async def generate(evidence, validate) -> dict:
        if error and not evidence.get("repair_round"):
            return await validate("submit_checkpoint", {"script_content": TASK})
        if error:
            assert evidence["previous_script"] == TASK
            assert evidence["previous_failure"] == error
        return {
            "phase": "failed",
            "reason": "script_validation_failed",
            "generation_issue": "model_stopped",
            "error": "untrusted generation detail",
        }

    args = (tmp_path, watch, {"baseline": {}}, 1, Mock(), AsyncMock(), generate)
    result = await checkpoint_preflight.prepare_checkpoint(*args)
    assert result == await checkpoint_preflight.prepare_checkpoint(*args)
    assert result["phase"] == "failed"
    assert result["validation_failures"] == 4
    assert result["generation_stops"] == (3 if error else 4)
    if error:
        assert result["error"] == error
    else:
        assert "STOP" in result["error"]
    summary = focused_reads.failure_summary({"status": "failed", "receipt": result})
    assert summary["generation_stops"] == result["generation_stops"]
    assert summary["validation_issue"] == (
        "scorer_cli_arguments" if error else "incomplete_adapter"
    )
    if error and "got targets=" in error:
        assert summary["targets_count"] == 2 and summary["predictions_count"] == 0
    assert "untrusted generation detail" not in json.dumps(result)
    assert "rejected_adapter" not in summary and "error" not in summary


@pytest.mark.parametrize("failure", ["disconnect", "stop", "resume_candidate"])
async def test_first_rejection_is_durable_even_without_a_runner_receipt(
    tmp_path, protocol, monkeypatch, failure
):
    from unittest.mock import AsyncMock

    from harness_adapter.pi_adapter import checkpoint_preflight as preflight

    watch = {"training_run": "t", "config": {"sample_data": "valid", "rubric": "gt"}}
    monkeypatch.setattr(preflight, "prepare_protocol", lambda *args: (protocol, {}))
    proof = probe(tmp_path, standard_checkpoint_script(protocol, TASK))
    outcomes = [proof]
    if failure == "resume_candidate":
        outcomes = [RuntimeError("busy"), InvalidEvaluationScript("bad output"), proof]
    monkeypatch.setattr(preflight, "probe_scorer", Mock(side_effect=outcomes))
    calls = []
    file = tmp_path / (preflight.preflight_key(watch, 1) + ".json")

    async def generate(evidence, validate) -> dict:
        calls.append(evidence.get("repair_round", 0))
        if len(calls) == 1:
            if failure == "stop":
                return {
                    "phase": "failed",
                    "reason": "script_validation_failed",
                    "error": "STOP",
                }
            if failure == "resume_candidate":
                return await validate("submit_checkpoint", {"script_content": TASK})
            await validate("submit_checkpoint", {"script_content": "invalid"})
            assert json.loads(file.read_text())["repair_round"] == 1
            raise RuntimeError("disconnected after rejection")
        assert evidence["previous_failure"]
        if failure != "stop":
            assert evidence["previous_script"]
        return await validate("submit_checkpoint", {"script_content": TASK})

    params = (tmp_path, watch, {"baseline": {}}, 1, Mock(), AsyncMock(), generate)
    repair = AsyncMock()
    result = await preflight.prepare_checkpoint(*params, on_repair=repair)
    if failure == "resume_candidate":
        assert result["phase"] == "waiting_submission"
        with monkeypatch.context() as override:
            override.setattr(
                preflight, "time", Mock(time=lambda: result["retry_at"] + 1)
            )
            result = await preflight.prepare_checkpoint(*params, on_repair=repair)
    assert result["phase"] == "preflight_ready" and result["validation_failures"] == 1
    assert calls == [0, 1]
    if failure == "stop":
        assert result["generation_stops"] == 1 and "error" not in result
    repair.assert_awaited_once_with(1)


@pytest.mark.parametrize(
    "issue,expected_calls",
    [
        ("model_idle", 2),
        ("model_disconnected", 2),
        ("model_rejected", 1),
        ("model_aborted", 1),
        ("model_interrupted", 1),
        ("private raw details", 1),
    ],
)
async def test_generation_fast_reconnect_is_bounded_across_restarts(
    tmp_path, protocol, monkeypatch, issue, expected_calls
):
    from unittest.mock import AsyncMock

    from harness_adapter.pi_adapter import checkpoint_preflight as preflight

    watch = {"training_run": "t", "config": {"sample_data": "valid", "rubric": "gt"}}
    monkeypatch.setattr(preflight, "prepare_protocol", lambda *args: (protocol, {}))
    calls = []

    async def generate(evidence, validate) -> dict:
        calls.append(evidence.get("generation_retry", 0))
        return {
            "phase": "waiting_submission",
            "generation_issue": issue,
            "reason": "private raw details",
        }

    workspace = AsyncMock()
    params = (tmp_path, watch, {"baseline": {}}, 1, Mock(), workspace, generate)
    with monkeypatch.context() as override:
        override.setattr(preflight, "time", Mock(time=lambda: 1000))
        result = await preflight.prepare_checkpoint(*params)
        assert calls == list(range(expected_calls))
        assert result["reason"] == "preflight_model_unavailable"
        assert result["retry_at"] == 1015
        assert await preflight.prepare_checkpoint(*params) == result
        assert len(calls) == expected_calls
        override.setattr(preflight, "time", Mock(time=lambda: 1016))
        result = await preflight.prepare_checkpoint(*params)
        assert len(calls) == expected_calls + 1
        assert result["retry_at"] == 1046
        assert not {
            "candidate",
            "repair_round",
            "validation_failures",
            "job_id",
            "run_id",
        }.intersection(result)
        assert "private raw details" not in json.dumps(result)
    workspace.assert_not_awaited()


async def test_disconnect_during_repair_keeps_validation_budget_and_previous_script(
    tmp_path, protocol, monkeypatch
):
    from unittest.mock import AsyncMock

    from harness_adapter.pi_adapter import checkpoint_preflight as preflight

    watch = {"training_run": "t", "config": {"sample_data": "valid", "rubric": "gt"}}
    monkeypatch.setattr(preflight, "prepare_protocol", lambda *args: (protocol, {}))
    proof = probe(tmp_path, standard_checkpoint_script(protocol, TASK))
    monkeypatch.setattr(preflight, "probe_scorer", Mock(return_value=proof))
    calls = []

    async def generate(evidence, validate) -> dict:
        calls.append(
            (evidence.get("repair_round", 0), evidence.get("generation_retry", 0))
        )
        if len(calls) == 1:
            return await validate("submit_checkpoint", {"script_content": "invalid"})
        assert evidence["previous_script"] == "invalid"
        if len(calls) == 2:
            return {
                "phase": "waiting_submission",
                "generation_issue": "model_disconnected",
            }
        return await validate("submit_checkpoint", {"script_content": TASK})

    params = (tmp_path, watch, {"baseline": {}}, 1, Mock(), AsyncMock(), generate)
    result = await preflight.prepare_checkpoint(*params)
    assert calls == [(0, 0), (1, 0), (1, 1)]
    assert (
        result["validation_failures"]
        == result["repair_round"]
        == result["generation_retries"]
        == 1
    )
    assert result["phase"] == "preflight_ready"
    assert "generation_pending" not in result


def test_generation_telemetry_allows_only_machine_categories():
    from harness_adapter.pi_adapter.checkpoint_observations import (
        checkpoint_observation,
        record_submission_result,
    )

    observation = checkpoint_observation(
        "checkpoint_evaluation",
        {
            "preflight": True,
            "generation_retry": 1,
            "repair_round": 2,
            "private": "secret",
        },
    )
    assert observation and observation.inputs["generation_retry"] == 1
    assert observation.inputs["repair_round"] == 2
    record_submission_result(
        observation, {"phase": "waiting_submission", "generation_issue": "secret"}
    )
    assert "error_category" not in observation.outputs
    record_submission_result(
        observation, {"phase": "waiting_submission", "generation_issue": "model_idle"}
    )
    assert observation.outputs["error_category"] == "model_idle"
    assert "secret" not in str(observation)


async def test_unsubmitted_version_repair_is_durable_scoped_and_bounded(
    tmp_path, protocol, monkeypatch
):
    from unittest.mock import AsyncMock

    from harness_adapter.pi_adapter import checkpoint_preflight as preflight

    watch = {"training_run": "t", "config": {"sample_data": "valid", "rubric": "gt"}}
    criteria = {"baseline": {}}
    monkeypatch.setattr(preflight, "prepare_protocol", lambda *args: (protocol, {}))
    proof = probe(tmp_path, standard_checkpoint_script(protocol, TASK))
    monkeypatch.setattr(preflight, "probe_scorer", Mock(return_value=proof))
    rounds = []

    async def generate(evidence, validate):
        rounds.append(evidence.get("repair_round", 0))
        return await validate("submit_checkpoint", {"script_content": TASK})

    params = (tmp_path, watch, criteria, 1, Mock(), AsyncMock(), generate)
    first = await preflight.prepare_checkpoint(*params)
    reopen = preflight.reopen_unsubmitted_preflight
    sha = first["script_sha256"]
    assert not reopen(tmp_path, watch, {}, 1, sha)
    assert not reopen(tmp_path, watch, criteria, 1, "b" * 64)
    assert reopen(tmp_path, watch, criteria, 1, sha)
    assert not reopen(tmp_path, watch, criteria, 1, sha)
    result = await preflight.prepare_checkpoint(*params)
    assert result["phase"] == "preflight_ready"
    assert rounds == [0, 1]
    assert not reopen(tmp_path, watch, criteria, 1, result["script_sha256"])
    assert result == await preflight.prepare_checkpoint(*params)


@pytest.mark.parametrize(
    "change",
    [
        "none",
        "scope",
        "data",
        "rubric",
        "proof",
        "tamper",
        "drift",
        "repaired",
        "worker",
    ],
)
async def test_selected_scorer_requires_matching_scope_protocol_and_fresh_probe(
    tmp_path, protocol, monkeypatch, change
):
    from unittest.mock import AsyncMock

    from harness_adapter.pi_adapter import checkpoint_preflight as preflight

    prior = {
        "owner": "u",
        "conversation": "c",
        "project": "p",
        "route": "r",
        "training_run": "sft",
        "config": {
            "node_id": "v1",
            "managed": True,
            "recipe": "same",
            "sample_data": "valid",
            "rubric": "gt",
        },
    }
    watch = {
        **prior,
        "training_run": "grpo",
        "config": {**prior["config"], "node_id": "v2"},
    }
    criteria = {"baseline": {"num_samples": protocol["expected_sample_count"]}}
    monkeypatch.setattr(preflight, "prepare_protocol", lambda *args: (protocol, {}))
    proof = probe(tmp_path, standard_checkpoint_script(protocol, TASK))
    sandbox = Mock(return_value=proof)
    monkeypatch.setattr(preflight, "probe_scorer", sandbox)

    async def generate(evidence, validate):
        if change == "repaired" and runner.await_count == 1:
            return await validate("submit_checkpoint", {"script_content": "def bad():"})
        return await validate("submit_checkpoint", {"script_content": TASK})

    runner = AsyncMock(side_effect=generate)
    deps = (criteria, 1, Mock(), AsyncMock(), runner)
    first = await preflight.prepare_checkpoint(tmp_path, prior, *deps)
    ledger = Mock()
    ledger.watches.return_value = [prior, watch]
    report = {
        "status": "completed",
        "step": 2,
        "script_sha256": first["script_sha256"],
        "verified_execution": {"training_run": "sft", "stage": "v1", "step": 2},
        "dataset_sha256": protocol["dataset_sha256"],
        "verified_sample_ids_sha256": protocol["expected_sample_ids_sha256"],
    }
    ledger.summary.return_value = {"selected_step": 2, "reports": [report]}
    if change == "scope":
        watch["project"] = "other"
    elif change == "data":
        protocol["generation"] = {**protocol["generation"], "max_tokens": 931}
    elif change == "rubric":
        watch["config"]["rubric"] = "new"
    elif change == "proof":
        report["verified_sample_ids_sha256"] = "3" * 64
    elif change in ("tamper", "worker"):
        field = "script" if change == "worker" else "adapter"
        file = tmp_path / (preflight.preflight_key(prior, 1) + ".json")
        file.write_text(json.dumps({**first, field: first[field] + "\n# changed"}))
    elif change == "drift":
        sandbox.return_value = {**proof, "references_sha256": "4" * 64}
    second = await preflight.prepare_checkpoint(tmp_path, watch, *deps, ledger=ledger)
    ledger.watches.assert_called_once_with("u", "r", conversation="c")
    if change == "drift":
        assert second["phase"] == "failed"
        assert second["reason"] == "scoring_protocol_changed"
        assert runner.await_count == 1
    elif change in ("none", "repaired"):
        assert first["validation_failures"] == int(change == "repaired")
        assert second["validation_failures"] == 0
        assert (
            second["selected_script_sha256"]
            == first["script_sha256"]
            == second["script_sha256"]
        )
        assert runner.await_count == (2 if change == "repaired" else 1)
    else:
        assert "selected_script_sha256" not in second
        assert runner.await_count == 2
    assert sandbox.call_count == 2
    assert second == await preflight.prepare_checkpoint(
        tmp_path, watch, *deps, ledger=ledger
    )
    assert sandbox.call_count == 2
