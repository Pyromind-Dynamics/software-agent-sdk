import json
import subprocess
import sys
from pathlib import Path
from runpy import run_path

import pytest
from PIL import Image

from pyromind_common.platform.preparation import (
    _local_dataset_failure,
    _verify_local_train_splits,
)


VERIFIER = (
    Path(__file__).resolve().parents[2]
    / ".agents/skills/data-processing/scripts/preparation/verify_training_splits.py"
)


def test_moved_sample_reports_missing_relative_image_in_input_manifest(tmp_path):
    original = tmp_path / "original"
    original.mkdir()
    image = original / "sample.png"
    Image.new("RGB", (2, 2), "red").save(image)
    source = tmp_path / "sample.jsonl"
    source.write_text(json.dumps({"id": "one", "images": [image.name]}) + "\n")
    output = tmp_path / "output"
    output.mkdir()
    result = subprocess.run(
        [
            sys.executable,
            str(VERIFIER),
            "--source-batch",
            str(source),
            "--output-dir",
            str(output),
            "--train-only",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert str(tmp_path / image.name) in result.stderr
    error = _local_dataset_failure(result, output, {}, "verification")
    assert "resolve relative image paths against the original dataset directory" in str(
        error
    )
    assert not (output / "verification.json").exists()


@pytest.mark.parametrize("field", ["image", "image_url"])
def test_message_train_reader_failure_preserves_the_required_image_field(
    tmp_path, field
):
    result = subprocess.CompletedProcess(
        ["verify_training_splits"],
        1,
        "",
        f"ValueError: The Message Train reader requires an {field} field "
        "on each image block.",
    )
    error = _local_dataset_failure(result, tmp_path, {}, "verification")
    assert f"requires an {field} field on each image block" in str(error)


def test_verifier_identifies_multimodal_message_sources_by_inline_media(tmp_path):
    source = tmp_path / "source.jsonl"
    output = tmp_path / "output"
    output.mkdir()
    records = []
    for color in ("red", "blue"):
        image = tmp_path / f"{color}.png"
        Image.new("RGB", (2, 2), color).save(image)
        records.append(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": str(image)},
                            {"type": "text", "text": "Inspect"},
                        ],
                    },
                    {
                        "role": "assistant",
                        "content": [{"type": "text", "text": "Defect"}],
                    },
                ]
            }
        )
    data = "".join(json.dumps(row) + "\n" for row in records)
    source.write_text(data)
    (output / "train_messages.jsonl").write_text(data)
    result = subprocess.run(
        [
            sys.executable,
            str(VERIFIER),
            "--source-batch",
            str(source),
            "--output-dir",
            str(output),
            "--mount-root",
            str(tmp_path),
            "--train-fields",
            '{"messages_field":"messages"}',
            "--train-only",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert (output / "verification.json").is_file()


@pytest.mark.parametrize(
    ("problem", "error"),
    [
        (None, None),
        ("filtered", None),
        ("missing_optional_val", None),
        ("fixed_filtered", None),
        ("fixed_overlap", "Fixed validation overlaps with this batch"),
        ("empty", "Empty training split"),
        ("wrong_filename", "Missing required Storage file:"),
        (
            "mixed_unused_column",
            "Incompatible Train reader types in messages.[].content",
        ),
        ("duplicate", "Sample duplicated"),
        ("split_overlap", "Sample duplicated"),
        ("other_source", "does not identify one source"),
        ("symlink", "without symlinks"),
        ("outside", "Media resolves outside Storage"),
    ],
)
def test_flat_vision_verifier_keeps_storage_and_lineage_checks(
    tmp_path, problem, error
):
    mount = tmp_path / "mount"
    source = mount / "source"
    source.mkdir(parents=True)
    image = source / "sample.png"
    Image.new("RGB", (2, 2), "red").save(image)
    if problem in {"filtered", "fixed_filtered"}:
        Image.new("RGB", (2, 2), "green").save(source / "unconsumed.png")
    output = mount / "output"
    output.mkdir()
    media = image
    if problem == "other_source":
        media = mount / "unrelated.png"
        Image.new("RGB", (2, 2), "blue").save(media)
    elif problem == "symlink":
        media = mount / "link.png"
        media.symlink_to(image)
    elif problem == "outside":
        media = tmp_path / "outside.png"
        Image.new("RGB", (2, 2), "blue").save(media)
    row = {"media": [str(media)], "prompt": "Inspect", "answer": "Defect"}
    if problem == "mixed_unused_column":
        row["messages"] = [
            {"role": "system", "content": "Inspect"},
            {"role": "user", "content": [{"type": "image", "image": str(media)}]},
        ]
    rows = [] if problem == "empty" else [row, row] if problem == "duplicate" else [row]
    training_file = (
        "train.jsonl" if problem == "wrong_filename" else "train_messages.jsonl"
    )
    (output / training_file).write_text("".join(json.dumps(row) + "\n" for row in rows))
    validation = (
        {**row, "media": [str(source / "unconsumed.png")]}
        if problem == "fixed_filtered"
        else row
    )
    val_path = output / "val_messages.jsonl"
    if problem != "missing_optional_val":
        val_path.write_text(
            json.dumps(validation) + "\n"
            if problem in {"split_overlap", "fixed_filtered", "fixed_overlap"}
            else ""
        )
    fields = {
        "image_field": "media",
        "user_prompt_field": "prompt",
        "assistant_response_field": "answer",
    }
    fixed_args = []
    if problem in {"fixed_filtered", "fixed_overlap"}:
        fixed_path = mount / "fixed.jsonl"
        fixed_path.write_bytes(val_path.read_bytes())
        fixed_args = ["--fixed-validation", str(fixed_path)]
    result = subprocess.run(
        [
            sys.executable,
            str(VERIFIER),
            "--source-batch",
            str(source),
            "--output-dir",
            str(output),
            "--mount-root",
            str(mount),
            "--train-fields",
            json.dumps(fields),
            *fixed_args,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if error:
        assert result.returncode != 0
        assert error in result.stderr
        if problem == "wrong_filename":
            assert str(output / "train_messages.jsonl") in result.stderr
        assert not (output / "verification.json").exists()
        return
    assert result.returncode == 0, result.stderr
    receipt = json.loads((output / "verification.json").read_text())
    assert receipt["train_rows"] == 1
    assert receipt["val_rows"] == (1 if problem == "fixed_filtered" else 0)
    if problem in {None, "missing_optional_val"}:
        _verify_local_train_splits(output, uses_validation=False, fields=fields)
        with pytest.raises(ValueError, match="val_messages.jsonl must be nonempty"):
            _verify_local_train_splits(output, uses_validation=True, fields=fields)
    if problem == "filtered":
        assert (
            "PYROMIND_DATASET_COUNTS source=2 retained=1 train=1 val=0 unconsumed=1"
            in result.stderr
        )


def test_message_reader_uses_its_configured_column_and_still_requires_messages(
    tmp_path,
):
    read = run_path(str(VERIFIER))["read_training_row"]
    dialogue: list[dict[str, object]] = [
        {"role": "user", "content": "Inspect"},
        {"role": "assistant", "content": "Defect"},
    ]
    row: dict[str, object] = {"dialogue": dialogue}
    assert read(
        row, tmp_path, None, lambda path: path.name, {"messages_field": "dialogue"}
    )
    with pytest.raises(ValueError, match="Missing messages"):
        read(row, tmp_path, None, lambda path: path.name, {})

    picture = tmp_path / "pcb.png"
    Image.new("RGB", (2, 2)).save(picture)
    row["images"] = [str(picture)]
    dialogue[0]["content"] = "<image>Inspect"
    with pytest.raises(ValueError, match="requires inline image blocks"):
        read(
            row,
            tmp_path,
            tmp_path,
            lambda path: path.name,
            {"messages_field": "dialogue"},
        )
    dialogue[0]["content"] = [
        {"type": "image", "value": str(picture)},
        {"type": "text", "value": "Inspect"},
    ]
    with pytest.raises(ValueError, match="requires an image field"):
        read(
            row,
            tmp_path,
            tmp_path,
            lambda path: path.name,
            {"messages_field": "dialogue"},
        )
    dialogue[0]["content"] = [
        {"type": "image", "image": str(picture)},
        {"type": "text", "value": "Inspect"},
    ]
    assert read(
        row, tmp_path, tmp_path, lambda path: path.name, {"messages_field": "dialogue"}
    )


def test_train_only_verifies_existing_export_without_a_validation_split(tmp_path):
    source = tmp_path / "source.jsonl"
    source.write_text('{"user_prompt":"Inspect"}\n')
    output = tmp_path / "output"
    output.mkdir()
    rows = output / "train_messages.jsonl"
    rows.write_text(
        '{"messages":[{"role":"user","content":"Inspect"},'
        '{"role":"assistant","content":"Defect"}]}\n'
    )
    result = subprocess.run(
        [
            sys.executable,
            str(VERIFIER),
            "--source-batch",
            str(source),
            "--output-dir",
            str(output),
            "--mount-root",
            str(tmp_path),
            "--read-only",
            "--train-only",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    receipt = json.loads(result.stdout)
    assert receipt["train_rows"] == 1
    assert receipt["val_rows"] == 0
    assert receipt["val_sha256"] is None
    assert list(output.iterdir()) == [rows]
