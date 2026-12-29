import json
from types import SimpleNamespace

import pytest

from pyromind_common.platform.evaluation_jobs import (
    digest,
    executable_evaluation_script,
)
from pyromind_common.platform.frozen_checkpoint import (
    frozen_checkpoint_script,
    previous_descriptor_worker,
    previous_diagnostic_worker,
    previous_generation_worker,
    previous_length_worker,
    previous_media_worker,
)
from pyromind_runtime.application.checkpoint_summary import checkpoint_comparison_error

from .test_checkpoint_platform_eval import (
    environment as environment,
    frozen_eval as frozen_eval,
)


@pytest.mark.parametrize("second", [0.5, None, True, "0.5", 1.5])
def test_frozen_diagnostics_preserve_custom_scores_independently_of_strict_f1(
    frozen_eval, tmp_path, second
):
    _, worker, _, binding = frozen_eval
    details = {
        "components": {"内容覆盖": 30.0},
        "metrics": {"accuracy": 0.5, "count": 0},
        "pairs": [{"prediction": 1, "reference": 1, "points": {"内容覆盖": 30}}],
        "false_positives": 0,
        "false_negatives": 1,
        "invalid_segments": 0,
    }

    def score(case, spec):
        result = {
            "overall_score": 0.75,
            "passed": False,
            "private": "not a diagnostic",
            **details,
            "metrics": {
                **details["metrics"],
                "missing": float("nan"),
                "infinite": float("inf"),
                "numeric_string": "0.8",
                "flag": True,
                "nested": {"input": "private"},
            },
            "pairs": [{**details["pairs"][0], "input": "private"}, "invalid"],
        }
        if case["id"] == "1" or second is not None:
            result["strict_dimension_f1"] = 0 if case["id"] == "1" else second
        return result

    def inference(base, route, controls, payload=None):
        if route == "/models":
            return {"data": [{"id": "model"}]}
        assert payload is not None
        assert "strict_dimension_f1" not in json.dumps(payload)
        assert "metrics" not in payload
        return {"choices": [{"message": {"content": "one"}}]}

    reward = SimpleNamespace(parse_record=lambda row, _: dict(row), score_case=score)
    worker["load_reward"] = lambda *args: (reward, {}, "Approved task")
    worker["api"] = inference
    root = tmp_path / "results"
    config = {
        "output_path": str(root),
        "atif_output_path": str(root / "trajectory.atif.json"),
        "runner_result_path": str(root / ".runner" / "result.json"),
        "sample_data": {"dataset": {"path": str(tmp_path / "valid.jsonl")}},
        "openai_endpoint": "http://eval.invalid/v1",
    }
    worker["run"](config, binding, tmp_path)
    metrics = json.loads((root / "metrics.json").read_text())
    assert metrics["ranking_order"] == ["mean_overall_score", "pass_rate"]
    assert metrics["mean_overall_score"] == 0.75
    first, last = [
        json.loads(path.read_text())["extra"]["eval"]
        for path in sorted(root.glob("atif/*/atif.json"))
    ]
    main = {"overall_score": 0.75, "passed": False}
    assert first == {**main, **details, "strict_dimension_f1": 0}
    if second == 0.5:
        assert last == {**main, **details, "strict_dimension_f1": second}
        assert metrics["mean_strict_dimension_f1"] == 0.25
    else:
        assert last == {**main, **details}
        assert "mean_strict_dimension_f1" not in metrics
    assert [
        json.loads(line)
        for line in (root / "predictions.jsonl").read_text().splitlines()
    ] == [{**main, "id": key, "prediction": "one"} for key in ("1", "2")]


def test_frozen_worker_keeps_pinned_script_and_upgrades_new_attempt(environment):
    request, _, create, _ = environment
    binding = {"directory": "/frozen", "manifest_sha256": "a" * 64}
    descriptor = {
        "dataset_path": "/data/valid.jsonl",
        "generation": {"max_tokens": 8192},
    }
    work = create(
        request.model_copy(
            update={
                "sample_data": json.dumps(descriptor),
                "frozen_reward": binding,
            }
        )
    )
    worker = executable_evaluation_script(
        frozen_checkpoint_script(
            binding, descriptor=descriptor, legacy_diagnostics=True, legacy=True
        ),
        require_sample_loader=True,
    )
    before_media = previous_media_worker(worker)
    assert before_media is not None
    before_generation = previous_generation_worker(before_media)
    assert before_generation is not None
    legacy = previous_descriptor_worker(before_generation)
    assert legacy is not None
    original = "3f95c5e434cf4f0d806d071abd686cccaef710440f5526d293fc1c3ef2c584f5"
    assert digest(legacy) == original
    work._store_script(legacy, upload=True)
    newest = work._ensure_frozen_script(legacy)
    assert "mean_strict_dimension_f1" in newest
    assert work._ensure_frozen_script(newest, pinned_sha256=original) == legacy
    previous = previous_diagnostic_worker(newest)
    assert previous is not None
    assert digest(previous) == (
        "cee4cb89613012b15aa219abb5718a48faa193cc19f6f5491e0e2bbbed628f34"
    )
    assert (
        work._ensure_frozen_script(newest, pinned_sha256=digest(previous)) == previous
    )
    assert work.script.read_text() == newest


def test_managed_comparison_accepts_only_known_frozen_worker_changes():
    binding = {"directory": "/frozen", "manifest_sha256": "a" * 64}
    descriptor = {
        "dataset_path": "/data/valid.jsonl",
        "generation": {"max_tokens": 8192},
    }
    watch = {
        "training_run": "train",
        "directory": "/workspace/train",
        "config": {
            "managed": True,
            "node_id": "eval",
            "frozen_reward": binding,
            "sample_data": json.dumps(descriptor),
        },
    }

    def checksum(data, *, legacy=False, previous=False):
        script = frozen_checkpoint_script(
            binding, descriptor=data, legacy_diagnostics=legacy
        )
        if previous:
            script = previous_diagnostic_worker(script)
            assert script is not None
        return digest(executable_evaluation_script(script, require_sample_loader=True))

    def report(step, script):
        model = {
            "step": step,
            "checkpoint": f"/workspace/train/checkpoint-{step}",
            "model_path": f"/workspace/merged-{step}",
        }
        return {
            **model,
            "status": "completed",
            "report_path": f"/reports/{step}.html",
            "verified_execution": {
                **model,
                "run_id": step,
                "training_run": "train",
                "stage": "eval",
            },
            "script_sha256": script,
            "reward_manifest_sha256": binding["manifest_sha256"],
            "dataset_sha256": "b" * 64,
            "verified_sample_ids_sha256": "c" * 64,
            "metrics": {
                "ranking_order": ["mean_overall_score", "pass_rate"],
                "mean_overall_score": 0.8,
                "pass_rate": 0.5,
            },
        }

    old = report(60, checksum(descriptor, legacy=True))
    new = report(120, checksum(descriptor))
    prior = report(90, checksum(descriptor, previous=True))
    assert old["script_sha256"] == (
        "d0bf531f5df5e085e1009cd22f0917b290bf478b2a679412304eabc6b125aad3"
    )
    assert len({r["script_sha256"] for r in (old, prior, new)}) == 3
    other = checksum({**descriptor, "generation": {"max_tokens": 512}})
    for change in (
        {"script_sha256": digest("pass")},
        {"script_sha256": other},
        {"verified_sample_ids_sha256": "d" * 64},
    ):
        assert checkpoint_comparison_error(watch, [old, prior, {**new, **change}])
    assert checkpoint_comparison_error(watch, [old, new]) is None
    assert checkpoint_comparison_error(watch, [prior, new]) is None
    assert checkpoint_comparison_error(watch, [old, prior, new]) is None

    descriptor["generation"]["require_reasoning"] = True
    watch["config"]["sample_data"] = json.dumps(descriptor)
    current = executable_evaluation_script(
        frozen_checkpoint_script(binding, descriptor=descriptor),
        require_sample_loader=True,
    )
    previous = previous_length_worker(current)
    assert previous is not None
    guarded = report(180, digest(current))
    before = report(150, digest(previous))
    assert checkpoint_comparison_error(watch, [before, guarded]) is None
    assert checkpoint_comparison_error(watch, [new, guarded])
