import json
import subprocess
import sys

import pytest
from PIL import Image

from pyromind_common.platform.training_data import (
    VERIFIER,
    TrainingDataSpec,
    check_base_cache,
    check_grpo_epoch,
    estimate_sft_schedule,
    inspect_training_model,
    verify_training_data,
)


@pytest.mark.parametrize("validation_first", [False, True])
def test_reviewed_oversampling_only_allows_repeats_inside_train(
    tmp_path, validation_first
):
    train = {"question": "training question", "answer": "True"}
    validation = {"question": "validation question", "answer": "False"}
    (tmp_path / "train.jsonl").write_text("\n".join([json.dumps(train)] * 2))
    (tmp_path / "val.jsonl").write_text(json.dumps(validation))
    splits = {"train": "/workspace/train.jsonl", "val": "/workspace/val.jsonl"}
    if validation_first:
        splits = dict(reversed(list(splits.items())))
    spec = TrainingDataSpec(
        splits=splits,
        train_fields={
            "user_prompt_field": "question",
            "assistant_response_field": "answer",
        },
        split_unit="record",
    )
    with pytest.raises(ValueError, match="duplicated"):
        verify_training_data(spec, str(tmp_path))
    approved = spec.model_copy(update={"allow_train_oversampling": True})
    report = verify_training_data(approved, str(tmp_path))
    assert report["splits"]["train"]["n_records"] == 2
    result = subprocess.run(
        [sys.executable, *approved.verification_command(str(tmp_path))],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(result.stdout) == report
    (tmp_path / "train.jsonl").write_text(
        json.dumps(train) + "\n" + json.dumps({**train, "answer": "False"})
    )
    with pytest.raises(ValueError, match="conflicting supervision"):
        verify_training_data(approved, str(tmp_path))
    (tmp_path / "train.jsonl").write_text("\n".join([json.dumps(train)] * 2))
    for rows in ([validation, validation], [train]):
        (tmp_path / "val.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
        with pytest.raises(ValueError, match="duplicated"):
            verify_training_data(approved, str(tmp_path))


def test_frozen_training_and_replay_use_bundled_verifier(tmp_path):
    verifier = (
        tmp_path / ".agents/skills/data-processing/scripts/preparation" / VERIFIER.name
    )
    verifier.parent.mkdir(parents=True)
    verifier.write_bytes(VERIFIER.read_bytes())
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from pathlib import Path

sys.frozen = True
sys._MEIPASS = sys.argv[1]
from pyromind_common.platform import dataset_replay, training_data

assert training_data.VERIFIER == dataset_replay.VERIFIER == Path(sys.argv[2])
""",
            str(tmp_path),
            str(verifier),
        ],
        check=True,
    )


def test_planning_command_and_submission_check_use_the_same_reader(tmp_path):
    Image.new("RGB", (2, 2)).save(tmp_path / "image.png")
    path = tmp_path / "train.jsonl"
    path.write_text(
        json.dumps(
            {"images": ["image.png"], "question": "Is it red?", "answer": "False"}
        )
        + "\n"
    )
    original = path.read_bytes()
    spec = TrainingDataSpec(
        splits={"train": "/workspace/train.jsonl"},
        train_fields={
            "image_field": "images",
            "user_prompt_field": "question",
            "assistant_response_field": "answer",
        },
        split_unit="record",
    )
    receipt = verify_training_data(spec, str(tmp_path))
    result = subprocess.run(
        [sys.executable, *spec.verification_command(str(tmp_path))],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(result.stdout) == receipt
    assert receipt["image_validation"] == "decoded"
    assert receipt["splits"]["train"]["n_records"] == 1
    assert path.read_bytes() == original

    Image.new("RGB", (2, 2), "red").save(tmp_path / "image.png")
    changed = verify_training_data(spec, str(tmp_path))
    assert changed["splits"] == receipt["splits"]
    assert changed["media_sha256"] != receipt["media_sha256"]


def test_custom_reader_and_group_policy_survive_the_planning_command(tmp_path):
    import pytest

    with pytest.raises(ValueError, match="custom collator"):
        TrainingDataSpec(
            splits={"train": "/workspace/train.jsonl"},
            train_fields={"messages_field": "messages"},
            split_unit="record",
            message_media="top_level",
        )
    Image.new("RGB", (2, 2)).save(tmp_path / "image.png")
    row = {
        "images": ["image.png"],
        "group": "A",
        "messages": [
            {"role": "user", "content": "<image>Inspect"},
            {"role": "assistant", "content": "defect"},
        ],
    }
    (tmp_path / "train.jsonl").write_text(json.dumps(row))
    spec = TrainingDataSpec(
        splits={"train": "/workspace/train.jsonl"},
        train_fields={"messages_field": "messages"},
        split_unit="record",
        group_fields=("group",),
        message_media="top_level",
        collator_entry="project.collator:create",
    )
    result = subprocess.run(
        [sys.executable, *spec.verification_command(str(tmp_path))],
        check=True,
        capture_output=True,
        text=True,
    )
    receipt = json.loads(result.stdout)
    assert receipt == verify_training_data(spec, str(tmp_path))
    assert receipt["group_fields"] == ["group"]
    assert receipt["group_count"] == 1


def test_sft_schedule_counts_partial_updates_and_explicit_cadence():
    args = dict(
        train_rows=1050, batch_size=2, grad_accum=2, data_parallel=1, num_epochs=2
    )
    assert estimate_sft_schedule(**args, save_steps=250, target_checkpoints=5) == {
        "effective_batch_size": 4,
        "updates_per_epoch": 263,
        "total_updates": 526,
        "save_steps": 250,
        "periodic_saves": 2,
        "updates_after_last_interval": 26,
        "checkpoints_if_final_saved": 3,
    }
    balanced = estimate_sft_schedule(**args, target_checkpoints=3)
    assert balanced["save_steps"] == 176
    assert balanced["updates_after_last_interval"] == 174
    assert balanced["checkpoints_if_final_saved"] == 3
    short = estimate_sft_schedule(**args, max_steps=3, target_checkpoints=6)
    assert short["save_steps"] == 1
    assert short["periodic_saves"] == short["checkpoints_if_final_saved"] == 3


def test_short_sft_uses_the_connected_dataset_limit_without_a_step_override():
    args = dict(
        train_rows=2101,
        batch_size=2,
        grad_accum=8,
        data_parallel=1,
        num_epochs=1,
        save_steps=2,
    )
    result = estimate_sft_schedule(**args, train_max_samples=32)
    assert result["total_updates"] == 2
    assert result["checkpoints_if_final_saved"] == result["periodic_saves"] == 1
    assert estimate_sft_schedule(**args, train_max_samples=33)["total_updates"] == 3
    for cap in (0, 3000):
        assert estimate_sft_schedule(
            **args, train_max_samples=cap
        ) == estimate_sft_schedule(**args)


def test_sft_schedule_distinguishes_replica_count_and_final_save():
    args = dict(
        train_rows=1050, batch_size=1, grad_accum=4, data_parallel=2, num_epochs=3
    )
    estimate = estimate_sft_schedule(**args, save_steps=66, max_steps=-1)
    assert estimate["effective_batch_size"] == 8
    assert estimate["total_updates"] == 396
    assert estimate["checkpoints_if_final_saved"] == estimate["periodic_saves"] == 6
    short = estimate_sft_schedule(**args, save_steps=66, max_steps=23)
    assert short["periodic_saves"] == 0
    assert short["checkpoints_if_final_saved"] == 1
    assert estimate_sft_schedule(**{**args, "num_epochs": 0.5})["total_updates"] == 66
    assert "save_steps" not in estimate_sft_schedule(**args)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("train_rows", 0),
        ("batch_size", True),
        ("data_parallel", -1),
        ("grad_accum", 0),
        ("num_epochs", float("nan")),
        ("num_epochs", 0),
        ("num_epochs", True),
        ("save_steps", 0),
        ("target_checkpoints", -2),
        ("max_steps", 3.5),
        ("train_max_samples", -1),
        ("train_max_samples", True),
        ("train_max_samples", 1.5),
    ],
)
def test_sft_schedule_rejects_invalid_inputs(key, value):
    args = dict(
        train_rows=17, batch_size=2, grad_accum=2, data_parallel=1, num_epochs=2
    )
    with pytest.raises(ValueError, match=key):
        estimate_sft_schedule(**{**args, key: value})


@pytest.mark.parametrize(
    "template",
    ["chat_template.json", "chat_template.jinja", "tokenizer_config.json", None],
)
def test_inspect_model_treats_template_as_a_hint_and_checks_distinct_shards(
    tmp_path, template
):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps({"model_type": "vl", "architectures": ["VLM"], "internal": "hidden"})
    )
    for name in ("first.safetensors", "last.safetensors"):
        (model / name).write_bytes(b"abc")
    (model / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "x": "first.safetensors",
                    "y": "first.safetensors",
                    "z": "last.safetensors",
                }
            }
        )
    )
    if template:
        (model / template).write_text(
            "hidden"
            if template.endswith("jinja")
            else json.dumps({"chat_template": "hidden"})
        )
    assert inspect_training_model("/workspace/model", mount=str(tmp_path)) == {
        "model_path": "/workspace/model",
        "model_type": "vl",
        "architectures": ["VLM"],
        "weight_files": 2,
        "weight_bytes": 6,
        "template_sources": [template] if template else [],
    }
    (model / "last.safetensors").write_bytes(b"")
    with pytest.raises(ValueError, match="weight shard"):
        inspect_training_model("/model", mount=str(tmp_path))


@pytest.mark.parametrize("name", ["model.safetensors", "pytorch_model.bin"])
def test_inspect_monolithic_model(tmp_path, name):
    model = tmp_path / "base"
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"text"}')
    with pytest.raises(ValueError, match="base weights"):
        inspect_training_model("/base", mount=str(tmp_path))
    (model / name).write_bytes(b"ok")
    assert inspect_training_model("/base", mount=str(tmp_path))["weight_bytes"] == 2


def test_inspect_training_model_rejects_untrusted_references(tmp_path):
    root = tmp_path / "mount"
    model = root / "base"
    model.mkdir(parents=True)
    (model / "config.json").write_text('{"model_type":"vl"}')
    outside = tmp_path / "weights.safetensors"
    outside.write_bytes(b"outside")
    index = model / "model.safetensors.index.json"
    for name in ("../../weights.safetensors", str(outside), "config.json", None):
        index.write_text(json.dumps({"weight_map": {"x": name}}))
        with pytest.raises(ValueError, match="weight_map"):
            inspect_training_model("/base", mount=str(root))
    index.unlink()
    (model / "model.safetensors").symlink_to(outside)
    with pytest.raises(ValueError, match="outside"):
        inspect_training_model("/base", mount=str(root))
    (root / "alias").symlink_to(tmp_path)
    for path in ("vendor/base", "/alias", "/../base"):
        with pytest.raises(ValueError):
            inspect_training_model(path, mount=str(root))


def test_check_base_cache_only_checks_named_candidates(tmp_path):
    provider = tmp_path / "models" / "vendor"
    (provider / "base").mkdir(parents=True)
    (provider / "broken").mkdir()
    (provider / "link").symlink_to(provider / "base", target_is_directory=True)
    (provider / "base/config.json").write_text('{"model_type":"vl"}')
    (provider / "base/model.safetensors").write_bytes(b"123")
    (provider / "broken/config.json").write_text('{"model_type":"vl"}')
    names = ["vendor/base", "vendor/missing", "vendor/link", "vendor/broken"]
    result = check_base_cache(names + names, mount=str(tmp_path))
    assert list(result) == names
    assert result["vendor/base"]["weight_bytes"] == 3
    mounted = ["/workspace/models/" + name for name in names]
    assert check_base_cache(mounted + names, mount=str(tmp_path)) == result
    assert [item["status"] for item in result.values()] == [
        "weights_present",
        "not_found",
        "unverified",
        "unverified",
    ]
    for invalid in [
        [],
        ["../base"],
        ["vendor/.."],
        ["/models/base"],
        ["/workspace/models/../base"],
        ["/workspace/models//vendor/base"],
        ["/workspace/modelstore/vendor/base"],
        ["/workspace/models/vendor/base/checkpoint-2"],
        ["vendor/run/checkpoint-1"],
        [f"a/m{i}" for i in range(13)],
    ]:
        with pytest.raises(ValueError, match="provider/model"):
            check_base_cache(invalid, mount=str(tmp_path))


def test_grpo_epoch_distinguishes_tail_prompts_from_complete_updates():
    args = dict(train_rows=1050, batch_size=2, data_parallel=1, num_generations=4)
    assert check_grpo_epoch(**args, grad_accum=16) == {
        "prompts_per_update": 8,
        "full_updates": 131,
        "tail_prompts": 2,
        "exact_updates_per_epoch": None,
    }
    assert check_grpo_epoch(**args, grad_accum=14)["exact_updates_per_epoch"] == 150
    assert (
        check_grpo_epoch(**{**args, "data_parallel": 2}, grad_accum=7)[
            "exact_updates_per_epoch"
        ]
        == 150
    )
    with pytest.raises(ValueError, match="divisible"):
        check_grpo_epoch(**args, grad_accum=13)
    with pytest.raises(ValueError, match="grad_accum"):
        check_grpo_epoch(**args, grad_accum=True)
