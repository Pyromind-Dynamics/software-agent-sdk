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


@pytest.mark.parametrize("with_image", [False, True])
def test_renamed_message_export_still_recognizes_standard_source(tmp_path, with_image):
    verify = run_path(str(VERIFIER))["verify"]
    content = [{"type": "text", "text": "Inspect"}]
    if with_image:
        image = tmp_path / "image.png"
        Image.new("RGB", (2, 2)).save(image)
        content.insert(0, {"type": "image", "image": str(image)})
    messages = [
        {"role": "user", "content": content},
        {"role": "assistant", "content": [{"type": "text", "text": "Defect"}]},
    ]
    source = tmp_path / "source.jsonl"
    source.write_text(json.dumps({"messages": messages}))
    output = tmp_path / "out"
    output.mkdir()
    (output / "train_messages.jsonl").write_text(json.dumps({"dialogue": messages}))
    fields = {"messages_field": "dialogue"}
    result = verify(source, output, None, tmp_path, train_fields=fields)
    assert result["train_rows"] == 1
    with pytest.raises(ValueError, match="missing source 'dialogue'"):
        verify(
            source, output, None, tmp_path, train_fields=fields, source_fields=fields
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


@pytest.mark.parametrize("source_format", ["flat", "messages", "blocks"])
@pytest.mark.parametrize("export_format", ["flat", "messages"])
@pytest.mark.parametrize(
    ("change", "error"),
    [
        (None, None),
        ("question", "does not identify one source"),
        ("duplicate", "Sample duplicated"),
        ("source_duplicate", "Duplicate source sample"),
        ("cross_split", None),
        ("fixed_validation", None),
        ("cross_duplicate", "Sample duplicated"),
        ("fixed_duplicate", "Fixed validation overlaps"),
    ],
)
def test_multimodal_records_follow_source_sample_identity(
    tmp_path, source_format, export_format, change, error
):
    verify = run_path(str(VERIFIER))["verify"]
    image = tmp_path / "shared.png"
    Image.new("RGB", (2, 2), "red").save(image)
    prompts = ["Is the object red?", "Is the object round?"]

    def record(index, mode):
        prompt = prompts[index]
        if mode == "blocks":
            return {
                "id": str(index),
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": str(image)}},
                            {"type": "text", "text": prompt},
                        ],
                    },
                    {"role": "assistant", "content": "yes"},
                ],
            }
        if mode == "messages":
            return {
                "id": str(index),
                "images": [str(image)],
                "messages": [
                    {"role": "system", "content": "Answer the question."},
                    {"role": "user", "content": "<image>\n" + prompt},
                    {"role": "assistant", "content": "yes"},
                ],
            }
        return {
            "id": str(index),
            "images": [str(image)],
            "user_prompt": prompt,
            "response": "yes",
        }

    source_rows = [record(i, source_format) for i in range(2)]
    exported = [record(i, export_format) for i in range(2)]
    if change == "source_duplicate":
        source_rows[1] = {**source_rows[0], "id": "different-id"}
    elif change == "duplicate":
        exported[1] = {**exported[0], "id": "different-id"}
    elif change == "question":
        source_rows, exported = source_rows[:1], exported[:1]
        if export_format == "messages":
            exported[0]["messages"][1]["content"] = "<image>Is the object blue?"
        else:
            exported[0]["user_prompt"] = "Is the object blue?"
    source = tmp_path / "source.jsonl"
    source.write_text("".join(json.dumps(r) + "\n" for r in source_rows))
    output = tmp_path / "output"
    output.mkdir()
    train, val = exported, []
    fixed = None
    if change == "cross_split":
        train, val = exported[:1], exported[1:]
    elif change == "cross_duplicate":
        train, val = exported[:1], exported[:1]
    elif change in {"fixed_validation", "fixed_duplicate"}:
        val = [record(0, export_format)]
        if change == "fixed_validation":
            if export_format == "messages":
                val[0]["messages"][1]["content"] = "<image>Is the object blue?"
            else:
                val[0]["user_prompt"] = "Is the object blue?"
        fixed = tmp_path / "fixed.jsonl"
        fixed.write_text(json.dumps(val[0]) + "\n")
    (output / "train_messages.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in train)
    )
    (output / "val_messages.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in val)
    )
    fields = (
        {}
        if export_format == "messages"
        else {
            "image_field": "images",
            "user_prompt_field": "user_prompt",
            "assistant_response_field": "response",
        }
    )
    if error:
        with pytest.raises(ValueError, match=error):
            verify(source, output, fixed, tmp_path, train_fields=fields)
    else:
        report = verify(source, output, fixed, tmp_path, train_fields=fields)
        assert report["train_rows"] == len(train)
        assert report["val_rows"] == len(val)
        if change in {"cross_split", "fixed_validation"}:
            assert report["image_overlap"]["shared_images"] == 1
            assert report["image_overlap"]["ratio"] == 1


@pytest.mark.parametrize("order", ["images", "questions"])
def test_multimodal_identity_preserves_media_and_question_order(tmp_path, order):
    verify = run_path(str(VERIFIER))["verify"]
    first, second = tmp_path / "first.png", tmp_path / "second.png"
    for image, color in ((first, "red"), (second, "blue")):
        Image.new("RGB", (2, 2), color).save(image)
    row = {
        "images": [str(first), str(second)],
        "messages": [
            {"role": "user", "content": "<image><image>Describe the first image."},
            {"role": "user", "content": "Now compare it with the second."},
            {"role": "assistant", "content": "yes"},
        ],
    }
    source = tmp_path / "source.jsonl"
    source.write_text(json.dumps(row) + "\n")
    output = tmp_path / "output"
    output.mkdir()
    if order == "images":
        row["images"].reverse()
    else:
        row["messages"][:2] = reversed(row["messages"][:2])
    (output / "train_messages.jsonl").write_text(json.dumps(row) + "\n")
    (output / "val_messages.jsonl").write_text("")
    with pytest.raises(ValueError, match="does not identify one source"):
        verify(source, output, None, tmp_path)


def test_dataset_export_verifies_declared_top_level_message_media(tmp_path):
    image = tmp_path / "image.png"
    Image.new("RGB", (2, 2)).save(image)
    row = {
        "images": [str(image)],
        "messages": [
            {"role": "user", "content": "<image>Inspect"},
            {"role": "assistant", "content": "defect"},
        ],
    }
    source = tmp_path / "source.jsonl"
    source.write_text(json.dumps(row) + "\n")
    output = tmp_path / "output"
    output.mkdir()
    (output / "train_messages.jsonl").write_bytes(source.read_bytes())
    result = subprocess.run(
        [
            sys.executable,
            str(VERIFIER),
            "--source-batch",
            str(source),
            "--output-dir",
            str(output),
            "--train-only",
            "--message-media",
            "top_level",
            "--train-fields",
            '{"messages_field":"messages"}',
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads((output / "verification.json").read_text())["train_rows"] == 1


@pytest.mark.parametrize(
    "change", [None, "image", "question", "system", "order", "duplicate", "mapping"]
)
def test_explicit_source_mapping_checks_multimodal_conversion(tmp_path, change):
    image_paths = []
    for color in ("red", "blue", "green"):
        image = tmp_path / f"{color}.png"
        Image.new("RGB", (2, 2), color).save(image)
        image_paths.append(str(image))
    original = {
        "id": "sample-1",
        "media": [{"url": p} for p in image_paths[:2]],
        "prompt": "Is the object inside?",
        "instructions": "Answer yes or no.",
        "answer": "yes",
    }
    source = tmp_path / "source.jsonl"
    source.write_text(json.dumps(original) + "\n")
    record = {
        "id": original["id"],
        "images": image_paths[:2],
        "user_prompt": original["prompt"],
        "system_prompt": original["instructions"],
        "response": original["answer"],
    }
    if change == "image":
        record["images"] = [image_paths[2], image_paths[1]]
    elif change == "question":
        record["user_prompt"] = "Different question"
    elif change == "system":
        record["system_prompt"] = "Different instruction"
    elif change == "order":
        record["images"] = image_paths[:2][::-1]
    output = tmp_path / "out"
    output.mkdir()
    data = json.dumps(record) + "\n"
    (output / "train_messages.jsonl").write_text(
        data * (2 if change == "duplicate" else 1)
    )
    mapping = {
        "image_field": "media",
        "image_path_field": "url",
        "user_prompt_field": "prompt",
        "system_prompt_field": "instructions",
    }
    if change == "mapping":
        mapping["user_prompt_field"] = "missing"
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
            "--train-only",
            "--source-fields",
            json.dumps(mapping),
            "--train-fields",
            json.dumps(
                {
                    "image_field": "images",
                    "user_prompt_field": "user_prompt",
                    "system_prompt_field": "system_prompt",
                    "assistant_response_field": "response",
                }
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if change is None:
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode == 1
        assert not (output / "verification.json").exists()
        if change not in {"duplicate", "mapping"}:
            error = _local_dataset_failure(result, output, {}, "verification")
            assert "source_fields" in str(error)
            assert "line 1" in str(error)


@pytest.mark.parametrize(("train_only", "prepared"), [(True, 5), (True, 6), (False, 5)])
def test_train_only_preparation_cannot_hide_truncation(tmp_path, train_only, prepared):
    verify = run_path(str(VERIFIER))["verify"]
    source = tmp_path / "source.jsonl"
    records = [
        json.dumps({"question": str(i), "answer": "yes"}) + "\n" for i in range(6)
    ]
    source.write_text("\n".join(records))
    output = tmp_path / "out"
    output.mkdir()
    manifest = output / "manifest.jsonl"
    manifest.write_text("".join(records[:prepared]))
    (output / "train_messages.jsonl").write_text(manifest.read_text() + records[0])

    def check():
        return verify(
            source,
            output,
            None,
            prepared_manifest=manifest,
            train_fields={
                "user_prompt_field": "question",
                "assistant_response_field": "answer",
            },
            train_only=train_only,
            allow_train_oversampling=True,
        )

    if train_only and prepared < len(records):
        with pytest.raises(
            ValueError, match="Prepared manifest dropped source records"
        ):
            check()
    else:
        assert check()["train_rows"] == prepared + 1


def test_replay_limit_reports_actual_prepared_manifest_count(tmp_path):
    from pyromind_common.platform.recipe import _REPLAY_LIMIT

    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("{}\n" * 6)
    result = subprocess.run(
        ["sh", "-c", 'recipe_input="$1"; ' + _REPLAY_LIMIT, "check", str(manifest)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert "got 6" in result.stderr
    error = _local_dataset_failure(result, tmp_path, {}, "processing")
    assert "got 6" in str(error)


def test_local_dataset_failure_surfaces_report_validation_error(tmp_path):
    (tmp_path / "report.json").write_text(
        json.dumps(
            {
                "status": "failed",
                "validation": {
                    "status": "failed",
                    "schema": "vision",
                    "error": "line 1: vision messages must contain 3 items",
                },
            }
        ),
        encoding="utf-8",
    )
    result = subprocess.CompletedProcess(
        args=["sh"],
        returncode=1,
        stdout="",
        stderr="PYROMIND_DATASET_FAILURE stage=processing exit=1\n",
    )
    error = _local_dataset_failure(result, tmp_path, {}, "processing")
    assert "schema=vision: line 1: vision messages must contain 3 items" in str(error)


def test_allow_train_oversampling_permits_train_duplicates_but_keeps_val_isolated(
    tmp_path,
):
    from pyromind_common.platform.dataset_replay import DatasetReplayPaths

    source = tmp_path / "source.jsonl"
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    r1 = {"question": "Is A left of B?", "answer": "True"}
    r2 = {"question": "Is C above D?", "answer": "False"}
    source.write_text(json.dumps(r1) + "\n" + json.dumps(r2) + "\n", encoding="utf-8")
    (out_dir / "train_messages.jsonl").write_text(
        json.dumps(r1) + "\n" + json.dumps(r1) + "\n", encoding="utf-8"
    )
    (out_dir / "val_messages.jsonl").write_text(json.dumps(r2) + "\n", encoding="utf-8")
    fields = json.dumps(
        {"user_prompt_field": "question", "assistant_response_field": "answer"}
    )
    base_cmd = [
        sys.executable,
        str(VERIFIER),
        "--source-batch",
        str(source),
        "--output-dir",
        str(out_dir),
        "--train-fields",
        fields,
    ]
    strict = subprocess.run(base_cmd, capture_output=True, text=True, check=False)
    assert strict.returncode == 1
    assert "Sample duplicated across training or validation" in strict.stderr

    allowed = subprocess.run(
        [*base_cmd, "--allow-train-oversampling"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert allowed.returncode == 0, allowed.stderr
    receipt = json.loads((out_dir / "verification.json").read_text(encoding="utf-8"))
    assert receipt["train_rows"] == 2
    assert receipt["val_rows"] == 1

    # Train/val overlap must still be rejected even when allow_train_oversampling=True.
    (out_dir / "val_messages.jsonl").write_text(json.dumps(r1) + "\n", encoding="utf-8")
    overlap = subprocess.run(
        [*base_cmd, "--allow-train-oversampling"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert overlap.returncode == 1
    assert "Sample duplicated across training or validation" in overlap.stderr

    cmd = DatasetReplayPaths(
        approved_source="/s.jsonl",
        source_batch="/s.jsonl",
        output_dir="/out",
        probe_train_reader=False,
        allow_train_oversampling=True,
    ).verification_command("/workspace")
    assert "--allow-train-oversampling" in cmd


def test_training_media_type_error_identifies_field_without_dumping_record(tmp_path):
    training = tmp_path / "train.jsonl"
    training.write_text(
        json.dumps(
            {
                "images": [{"url": "/workspace/image.png"}],
                "question": "private prompt",
                "answer": "yes",
            }
        )
        + "\n"
    )
    result = subprocess.run(
        [
            sys.executable,
            str(VERIFIER),
            "existing-splits",
            "--train",
            str(training),
            "--mount-root",
            str(tmp_path),
            "--train-fields",
            json.dumps(
                {
                    "image_field": "images",
                    "user_prompt_field": "question",
                    "assistant_response_field": "answer",
                }
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert "Image field 'images' item 0" in result.stderr
    assert "received dict" in result.stderr
    assert "private prompt" not in result.stderr
    error = _local_dataset_failure(result, tmp_path, {}, "verification")
    assert "received dict" in str(error)


@pytest.mark.parametrize("messages", [False, True])
@pytest.mark.parametrize("changed_prompt", [False, True])
def test_explicit_source_mapping_also_verifies_text_inputs(
    tmp_path, messages, changed_prompt
):
    verify = run_path(str(VERIFIER))["verify"]
    source = tmp_path / "source.jsonl"
    dialogue = [
        {"role": "system", "content": "Follow instructions"},
        {"role": "user", "content": "Original question"},
        {"role": "assistant", "content": "Answer"},
    ]
    if messages:
        record = {"id": "one", "conversation": dialogue}
        fields = {"messages_field": "conversation"}
    else:
        record = {
            "id": "one",
            "utterance": "Original question",
            "context": "Follow instructions",
            "answer": "Answer",
        }
        fields = {"user_prompt_field": "utterance", "system_prompt_field": "context"}
    source.write_text(json.dumps(record) + "\n")
    dialogue[1]["content"] = (
        "Changed question" if changed_prompt else "Original question"
    )
    output = tmp_path / "out"
    output.mkdir()
    (output / "train_messages.jsonl").write_text(
        json.dumps({"id": "one", "messages": dialogue}) + "\n"
    )
    if changed_prompt:
        with pytest.raises(ValueError, match="does not identify one source record"):
            verify(
                source, output, None, tmp_path, train_only=True, source_fields=fields
            )
    else:
        result = verify(
            source, output, None, tmp_path, train_only=True, source_fields=fields
        )
        assert result["train_rows"] == 1


@pytest.mark.parametrize(
    "change",
    [
        None,
        "label",
        "question",
        "image",
        "order",
        "drop",
        "extra",
        "overlap",
        "missing_answer_mapping",
        "missing_template",
        "invalid_template",
    ],
)
def test_wrapped_prompt_and_fixed_validation_conversion_preserve_records(
    tmp_path, change
):
    verify = run_path(str(VERIFIER))["verify"]
    image = tmp_path / "image.png"
    other = tmp_path / "other.png"
    Image.new("RGB", (2, 2), "red").save(image)
    Image.new("RGB", (2, 2), "blue").save(other)
    prefix = "Answer yes or no. Statement: "
    train_record = {
        "media": [{"url": str(image)}],
        "prompt": "training question",
        "answer": "yes",
    }
    heldout = [
        {"media": [{"url": str(image)}], "prompt": f"heldout {i}", "answer": answer}
        for i, answer in enumerate(("yes", "no"))
    ]
    source = tmp_path / "source.jsonl"
    fixed = tmp_path / "fixed.jsonl"
    source.write_text(json.dumps(train_record) + "\n")
    fixed.write_text("".join(json.dumps(row) + "\n" for row in heldout))
    original_fixed = fixed.read_bytes()

    def convert(row):
        return {
            "images": [m["url"] for m in row["media"]],
            "user_prompt": prefix + row["prompt"],
            "response": row["answer"],
        }

    validation = [convert(row) for row in heldout]
    if change == "label":
        validation[0]["response"] = "no"
    elif change == "question":
        validation[0]["user_prompt"] = prefix + "changed question"
    elif change == "image":
        validation[0]["images"] = [str(other)]
    elif change == "order":
        validation.reverse()
    elif change == "drop":
        validation.pop()
    elif change == "extra":
        validation.append(convert({**heldout[0], "prompt": "extra question"}))
    elif change == "overlap":
        heldout[0] = train_record
        fixed.write_text("".join(json.dumps(row) + "\n" for row in heldout))
        original_fixed = fixed.read_bytes()
        validation[0] = convert(train_record)
    fields = {
        "image_field": "images",
        "user_prompt_field": "user_prompt",
        "assistant_response_field": "response",
    }
    source_fields = {
        "image_field": "media",
        "image_path_field": "url",
        "user_prompt_field": "prompt",
        "assistant_response_field": "answer",
        "user_prompt_template": prefix + "{value}",
    }
    if change == "missing_answer_mapping":
        del source_fields["assistant_response_field"]
    elif change == "missing_template":
        del source_fields["user_prompt_template"]
    elif change == "invalid_template":
        source_fields["user_prompt_template"] = "a replacement question"
    output = tmp_path / "out"
    output.mkdir()
    (output / "train_messages.jsonl").write_text(
        json.dumps(convert(train_record)) + "\n"
    )
    (output / "val_messages.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in validation)
    )
    if change is None:
        report = verify(
            source,
            output,
            fixed,
            tmp_path,
            train_fields=fields,
            source_fields=source_fields,
        )
        assert (report["train_rows"], report["val_rows"]) == (1, 2)
    else:
        with pytest.raises(ValueError):
            verify(
                source,
                output,
                fixed,
                tmp_path,
                train_fields=fields,
                source_fields=source_fields,
            )
    assert fixed.read_bytes() == original_fixed


def test_source_manifest_selector_cannot_escape_and_preserves_approved_membership(
    tmp_path,
):
    functions = run_path(str(VERIFIER))
    root = tmp_path / "raw"
    (root / "splits").mkdir(parents=True)
    train = root / "splits/train.jsonl"
    train.write_text('{"prompt":"one","answer":"yes"}\n')
    sample = tmp_path / "sample.jsonl"
    sample.write_bytes(train.read_bytes())
    fields = {
        "records_path": "splits/train.jsonl",
        "user_prompt_field": "prompt",
        "assistant_response_field": "answer",
    }
    assert functions["approved_members"](sample, root, tmp_path, fields)
    with pytest.raises(ValueError, match="records_path"):
        functions["source_ids"](
            root,
            tmp_path,
            {**fields, "records_path": "../sample.jsonl"},
            strict_fields=True,
        )
    with pytest.raises(ValueError, match="select records_path"):
        functions["source_ids"](
            root, tmp_path, {"user_prompt_field": "prompt"}, strict_fields=True
        )


def test_multiturn_oversampling_uses_same_label_at_export_and_submit(tmp_path):
    verifier = run_path(str(VERIFIER))
    fields = {"messages_field": "dialogue"}

    def row(label, origin):
        return {
            "dialogue": [
                {"role": "user", "content": "Compute 5 minus 2"},
                {"role": "assistant", "content": "3"},
                {"role": "user", "content": "Is the result positive?"},
                {"role": "assistant", "content": label, "origin": origin},
            ]
        }

    source = tmp_path / "source.jsonl"
    source.write_text(json.dumps(row("Yes", "first")) + "\n")
    train = tmp_path / "train_messages.jsonl"

    def export():
        verifier["verify"](
            source,
            tmp_path,
            None,
            train_only=True,
            train_fields=fields,
            source_fields=fields,
            allow_train_oversampling=True,
        )

    def submit():
        verifier["verify_existing_splits"](
            {"train": train},
            tmp_path,
            train_fields=fields,
            allow_train_oversampling=True,
        )

    train.write_text(source.read_text() + json.dumps(row("Yes", "repeat")) + "\n")
    export()
    submit()
    train.write_text(source.read_text() + json.dumps(row("No", "repeat")) + "\n")
    for check in (export, submit):
        with pytest.raises(ValueError, match="(?i)conflicting supervision"):
            check()
