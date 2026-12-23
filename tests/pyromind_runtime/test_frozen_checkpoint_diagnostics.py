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
    previous_generation_worker,
    previous_media_worker,
)
from pyromind_runtime.application.checkpoint_summary import checkpoint_comparison_error

from .test_checkpoint_platform_eval import (
    environment as environment,
    frozen_eval as frozen_eval,
)


@pytest.mark.parametrize("second", [0.5, None, True, "0.5", 1.5])
def test_frozen_diagnostics_only_aggregate_complete_numeric_scores(
    frozen_eval, tmp_path, second
):
    _, worker, _, binding = frozen_eval
    details = {
        "components": {"geometry": 30.0},
        "pairs": [{"prediction": 1, "reference": 1}],
        "false_positives": 0,
        "false_negatives": 1,
        "invalid_segments": 0,
    }

    def score(case, spec):
        return {
            "overall_score": 0.75,
            "passed": False,
            "strict_dimension_f1": 0 if case["id"] == "1" else second,
            "private": "not a diagnostic",
            **details,
        }

    def inference(base, route, controls, payload=None):
        if route == "/models":
            return {"data": [{"id": "model"}]}
        assert payload is not None
        assert "strict_dimension_f1" not in json.dumps(payload)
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
        assert last == main
        assert "mean_strict_dimension_f1" not in metrics
    assert "strict_dimension_f1" not in (root / "predictions.jsonl").read_text()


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
    assert work.script.read_text() == newest


def test_managed_comparison_accepts_only_diagnostics_changes():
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

    def checksum(data, *, legacy=False):
        script = frozen_checkpoint_script(
            binding, descriptor=data, legacy_diagnostics=legacy
        )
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
    assert old["script_sha256"] != new["script_sha256"]
    other = checksum({**descriptor, "generation": {"max_tokens": 512}})
    for change in (
        {"script_sha256": digest("pass")},
        {"script_sha256": other},
        {"verified_sample_ids_sha256": "d" * 64},
    ):
        assert checkpoint_comparison_error(watch, [old, {**new, **change}])
    assert checkpoint_comparison_error(watch, [old, new]) is None
