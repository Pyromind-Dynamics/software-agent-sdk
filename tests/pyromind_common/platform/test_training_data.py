import json
import subprocess
import sys

import pytest
from PIL import Image

from pyromind_common.platform.training_data import (
    VERIFIER,
    TrainingDataSpec,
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
