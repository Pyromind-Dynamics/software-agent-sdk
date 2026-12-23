import json

import pytest

from pyromind_runtime.infrastructure.sqlite_checkpoint_evaluations import (
    CheckpointEvaluations,
)


VALIDATION = "/workspace/validation.jsonl"
SAMPLES = json.dumps(
    {
        "dataset_path": VALIDATION,
        "dataset_mapping": {"media_field": "images", "user_prompt_field": "prompt"},
        "generation": {"max_tokens": 8192, "temperature": 0, "limit": 0},
        "task_prompt": "Locate dimensions",
    }
)


@pytest.fixture
def watch():
    return {
        "owner": "owner",
        "conversation": "chat",
        "project": "project",
        "route": "cluster",
        "training_run": "project:train:1",
        "training_node": "train",
        "directory": "/workspace/checkpoints",
        "config": {
            "node_id": "eval",
            "managed": True,
            "frozen_reward": {"directory": "/reward", "manifest_sha256": "a" * 64},
            "sample_data": VALIDATION,
            "layout": "pcb",
            "recipe": "custom",
            "rubric": "冻结评分",
            "gpu_count": 1,
            "gpu_product": "NVIDIA-H20",
        },
    }


def test_inherit_only_samples_and_layout_once_in_exact_watch_scope(tmp_path, watch):
    ledger = CheckpointEvaluations(tmp_path)
    other = {**watch, "conversation": "other", "directory": "/workspace/other"}
    ledger.watch(**watch)
    ledger.watch(**other)
    expected = {
        **watch,
        "config": {**watch["config"], "sample_data": SAMPLES, "layout": "multimodal"},
    }
    assert ledger.inherit_watch_samples(watch, SAMPLES, "multimodal")
    assert not ledger.inherit_watch_samples(watch, SAMPLES, "single-turn")
    assert ledger.watches("owner", "cluster", conversation="chat") == [expected]
    assert ledger.watches("owner", "cluster", conversation="other") == [other]


def test_even_an_unsubmitted_attempt_locks_watch_samples(tmp_path, watch):
    ledger = CheckpointEvaluations(tmp_path)
    ledger.watch(**watch)
    ledger.register(
        owner=watch["owner"],
        conversation=watch["conversation"],
        project=watch["project"],
        route=watch["route"],
        training_run=watch["training_run"],
        node="selection_task_alias",
        checkpoint="/workspace/checkpoints/checkpoint-20",
        step=20,
        kind="checkpoint",
        attempt=1,
        config=watch["config"],
    )
    assert not ledger.inherit_watch_samples(watch, SAMPLES, "multimodal")
    assert ledger.watches("owner", "cluster") == [watch]


@pytest.mark.parametrize(
    "config",
    [
        {"managed": False},
        {"frozen_reward": None},
        {"sample_data": SAMPLES},
        {"sample_data": "/workspace/other.jsonl"},
    ],
)
def test_watch_inheritance_requires_managed_frozen_path(tmp_path, watch, config):
    ledger = CheckpointEvaluations(tmp_path)
    watch["config"].update(config)
    ledger.watch(**watch)
    assert not ledger.inherit_watch_samples(watch, SAMPLES, "multimodal")
    assert ledger.watches("owner", "cluster") == [watch]
