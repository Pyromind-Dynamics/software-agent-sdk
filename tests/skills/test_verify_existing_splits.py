import json
import runpy
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest


VERIFIER = (
    Path(__file__).resolve().parents[2]
    / ".agents/skills/data-processing/scripts/preparation/verify_training_splits.py"
)


@pytest.mark.parametrize("problem", [None, "overlap", "new_question", "missing"])
def test_verify_existing_splits_reads_relative_media_in_place(tmp_path, problem):
    command = [
        sys.executable,
        "-S",
        str(VERIFIER),
        "existing-splits",
        "--mount-root",
        str(tmp_path),
    ]
    originals = {}
    for split in ("train", "val", "test"):
        directory = tmp_path / split
        directory.mkdir()
        image = directory / "sample.jpg"
        if not (split == "test" and problem == "missing"):
            shared = split == "test" and problem in {"overlap", "new_question"}
            content = "train" if shared else split
            image.write_bytes(content.encode())
        changed = split == "test" and problem == "new_question"
        prompt = "New question" if changed else "Choose"
        manifest = directory / "messages.jsonl"
        manifest.write_text(
            json.dumps({"images": ["sample.jpg"], "user_prompt": prompt, "gt": "A"})
            + "\n"
        )
        originals[manifest] = manifest.read_bytes()
        command.extend([f"--{split}", str(manifest)])

    result = subprocess.run(command, capture_output=True, text=True, check=False)

    assert all(path.read_bytes() == content for path, content in originals.items())
    if problem in {"overlap", "missing"}:
        assert result.returncode == 1
        assert "test (messages.jsonl) row 1" in result.stderr
        if problem == "overlap":
            assert "also appears in train" in result.stderr
        else:
            assert "sample.jpg" in result.stderr
        return

    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["schema_version"] == 1
    if problem == "new_question":
        assert report["unique_images"] == 2
        assert report["image_overlap"]["shared_images"] == 1
        assert report["image_overlap"]["ratio"] == 0.5
        assert report["image_overlap"]["warning"]
        override = subprocess.run(
            [*command, "--split-unit", "media"], capture_output=True, text=True
        )
        assert override.returncode != 0
        assert "--split-unit" in override.stderr
    assert {split: row["n_records"] for split, row in report["splits"].items()} == {
        "train": 1,
        "val": 1,
        "test": 1,
    }


def _verifier():
    from runpy import run_path

    return run_path(str(VERIFIER))


def _manifest(path, records):
    path.write_text("".join(json.dumps(row) + "\n" for row in records))
    return path


def _vision_record(
    image, question, representation
) -> tuple[dict[str, Any], dict[str, str]]:
    if representation == "flat":
        return (
            {"media": [str(image)], "question": question, "label": "True"},
            {
                "image_field": "media",
                "user_prompt_field": "question",
                "assistant_response_field": "label",
            },
        )
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "<image>\n" + question},
        {"role": "assistant", "content": "True"},
    ]
    if representation in {"inline", "custom_messages"}:
        messages[1]["content"] = [{"type": "text", "text": "True"}]
    if representation == "inline":
        messages[0]["content"] = [
            {"type": "image_url", "image_url": {"url": str(image)}},
            {"type": "text", "text": question},
        ]
        return {"messages": messages}, {"messages_field": "messages"}
    if representation == "custom_messages":
        messages[0]["content"] = [
            {"type": "image", "image": str(image)},
            {"type": "text", "text": question},
        ]
        return {"dialogue": messages}, {
            "messages_field": "dialogue",
            "image_field": "media",
        }
    return {"messages": messages, "images": [str(image)]}, {}


@pytest.mark.parametrize(
    "representation", ["flat", "messages", "inline", "custom_messages"]
)
@pytest.mark.parametrize("split_unit", ["media", "record"])
@pytest.mark.parametrize("same_question", [False, True])
def test_multimodal_split_policy_uses_the_declared_unit(
    tmp_path, representation, split_unit, same_question
):
    from PIL import Image

    verify = _verifier()["verify_existing_splits"]
    image = tmp_path / "shared.png"
    Image.new("RGB", (2, 2), "red").save(image)
    first, fields = _vision_record(image, "Is it red?", representation)
    second, _ = _vision_record(
        image, "Is it red?" if same_question else "Is it round?", representation
    )
    first["id"], second["id"] = "first", "second"
    paths = {
        "train": _manifest(tmp_path / "train.jsonl", [first]),
        "val": _manifest(tmp_path / "val.jsonl", [second]),
    }
    originals = {path: path.read_bytes() for path in paths.values()}
    if same_question or split_unit == "media":
        with pytest.raises(ValueError, match="also appears in train"):
            verify(
                paths,
                tmp_path,
                train_fields=fields,
                split_unit=split_unit,
                decode_images=True,
            )
    else:
        report = verify(
            paths,
            tmp_path,
            train_fields=fields,
            split_unit=split_unit,
            decode_images=True,
        )
        assert report["split_unit"] == "record"
        assert report["image_validation"] == "decoded"
        assert report["unique_images"] == 1
        assert report["splits"]["train"]["n_records"] == 1
        assert report["splits"]["val"]["n_records"] == 1
    assert all(path.read_bytes() == original for path, original in originals.items())


@pytest.mark.parametrize(
    "problem", ["duplicate", "empty_answer", "missing_image", "corrupt_image"]
)
def test_existing_multimodal_inputs_reject_invalid_training_records(tmp_path, problem):
    from PIL import Image

    verify = _verifier()["verify_existing_splits"]
    image = tmp_path / "sample.png"
    Image.new("RGB", (2, 2), "red").save(image)
    row, fields = _vision_record(image, "Is it red?", "flat")
    records = [row]
    expected = {
        "duplicate": "Sample duplicated",
        "empty_answer": "cannot read label",
        "missing_image": "sample.png",
        "corrupt_image": "cannot identify image",
    }[problem]
    if problem == "duplicate":
        records.append({**row, "id": "another-id", "label": "False"})
    elif problem == "empty_answer":
        row["label"] = ""
    elif problem == "missing_image":
        image.unlink()
    else:
        image.write_bytes(b"not an image")
    path = _manifest(tmp_path / "train.jsonl", records)
    with pytest.raises(ValueError, match=expected):
        verify(
            {"train": path},
            tmp_path,
            train_fields=fields,
            split_unit="record",
            decode_images=True,
        )


def test_media_split_policy_detects_one_shared_image_in_different_image_groups(
    tmp_path,
):
    from PIL import Image

    verify = _verifier()["verify_existing_splits"]
    images = [tmp_path / name for name in ["shared.png", "first.png", "second.png"]]
    for image, color in zip(images, ["red", "blue", "green"], strict=True):
        Image.new("RGB", (2, 2), color).save(image)
    first = {
        "images": [str(images[0]), str(images[1])],
        "user_prompt": "Compare first pair",
        "gt": "yes",
    }
    second = {
        "images": [str(images[0]), str(images[2])],
        "user_prompt": "Compare second pair",
        "gt": "yes",
    }
    paths = {
        "train": _manifest(tmp_path / "train.jsonl", [first]),
        "val": _manifest(tmp_path / "val.jsonl", [second]),
    }
    with pytest.raises(ValueError, match="Image also appears in train"):
        verify(paths, tmp_path, split_unit="media", decode_images=True)
    report = verify(paths, tmp_path, decode_images=True)
    assert report["unique_images"] == 3
    assert report["image_overlap"]["ratio"] == pytest.approx(1 / 3)


def test_existing_text_inputs_use_configured_fields_without_optional_splits(tmp_path):
    verify = _verifier()["verify_existing_splits"]
    path = _manifest(
        tmp_path / "train.jsonl", [{"question": "What is red?", "answer": "A color"}]
    )
    fields = {"user_prompt_field": "question", "assistant_response_field": "answer"}
    report = verify({"train": path}, tmp_path, train_fields=fields, split_unit="record")
    assert list(report["splits"]) == ["train"]
    assert report["image_validation"] == "bytes"
    assert report["unique_images"] == 0


def test_existing_splits_cli_accepts_reader_mapping_and_record_policy(tmp_path):
    from PIL import Image

    image = tmp_path / "sample.png"
    Image.new("RGB", (2, 2), "red").save(image)
    row, fields = _vision_record(image, "Is it red?", "flat")
    path = _manifest(tmp_path / "train.jsonl", [row])
    result = subprocess.run(
        [
            sys.executable,
            str(VERIFIER),
            "existing-splits",
            "--train",
            str(path),
            "--mount-root",
            str(tmp_path),
            "--train-fields",
            json.dumps(fields),
            "--split-unit",
            "record",
            "--decode-images",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["train_fields"] == fields
    assert report["image_validation"] == "decoded"


def test_missing_file_is_not_reported_as_a_symlink(tmp_path):
    regular_file = _verifier()["regular_file"]
    with pytest.raises(FileNotFoundError, match="Missing required Storage file"):
        regular_file(tmp_path / "missing.jsonl")
    link = tmp_path / "link.jsonl"
    link.symlink_to(tmp_path / "missing.jsonl")
    with pytest.raises(ValueError, match="without symlinks"):
        regular_file(link)


@pytest.mark.parametrize("representation", ["flat", "messages", "vision"])
def test_same_question_with_different_system_context_is_not_a_duplicate(
    tmp_path, representation
):
    from PIL import Image

    image = tmp_path / "image.png"
    Image.new("RGB", (2, 2)).save(image)
    records = []
    for system in ("Answer about document A", "Answer about document B"):
        if representation == "messages":
            row = {
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": "Summarize"},
                    {"role": "assistant", "content": "Result"},
                ]
            }
            fields = {"messages_field": "messages"}
        else:
            row: dict[str, Any] = {
                "system": system,
                "question": "Summarize",
                "answer": "Result",
            }
            fields = {
                "system_prompt_field": "system",
                "user_prompt_field": "question",
                "assistant_response_field": "answer",
            }
            if representation == "vision":
                row["images"] = [str(image)]
                fields["image_field"] = "images"
        records.append(row)
    paths = {
        split: _manifest(tmp_path / f"{split}.jsonl", [row])
        for split, row in zip(("train", "val"), records, strict=True)
    }
    result = _verifier()["verify_existing_splits"](
        paths, tmp_path, train_fields=fields, split_unit="record", decode_images=True
    )
    assert result["splits"]["val"]["n_records"] == 1


def test_message_identity_includes_prior_assistant_context_but_not_final_target(
    tmp_path,
):
    messages = [
        {"role": "user", "content": "Remember a number"},
        {"role": "assistant", "content": "The number is 1"},
        {"role": "user", "content": "What is it?"},
        {"role": "assistant", "content": "1"},
    ]
    other = json.loads(json.dumps(messages))
    other[1]["content"] = "The number is 2"
    paths = {
        "train": _manifest(tmp_path / "train.jsonl", [{"messages": messages}]),
        "val": _manifest(tmp_path / "val.jsonl", [{"messages": other}]),
    }
    verify = _verifier()["verify_existing_splits"]
    fields = {"messages_field": "messages"}
    assert verify(paths, tmp_path, train_fields=fields, split_unit="record")
    other[1]["content"] = messages[1]["content"]
    other[-1]["content"] = "A different answer"
    _manifest(paths["val"], [{"messages": other, "id": "another-id"}])
    with pytest.raises(ValueError, match="Sample duplicated"):
        verify(paths, tmp_path, train_fields=fields, split_unit="record")


@pytest.mark.parametrize("prompt", [None, ""])
def test_flat_image_supervision_allows_an_unconfigured_or_empty_prompt(
    tmp_path, prompt
):
    from PIL import Image

    image = tmp_path / "image.png"
    Image.new("RGB", (2, 2)).save(image)
    fields = {"image_field": "images", "assistant_response_field": "answer"}
    row = {"images": [str(image)], "answer": "defect"}
    if prompt is not None:
        fields["user_prompt_field"] = "question"
        row["question"] = prompt
    path = _manifest(tmp_path / "train.jsonl", [row])
    assert _verifier()["verify_existing_splits"](
        {"train": path},
        tmp_path,
        train_fields=fields,
        split_unit="record",
        decode_images=True,
    )


def test_system_only_text_input_and_image_only_user_message_are_valid(tmp_path):
    from PIL import Image

    verify = _verifier()["verify_existing_splits"]
    path = _manifest(
        tmp_path / "train.jsonl",
        [{"system": "Translate to French", "answer": "Bonjour"}],
    )
    assert verify(
        {"train": path},
        tmp_path,
        train_fields={
            "system_prompt_field": "system",
            "assistant_response_field": "answer",
        },
    )
    image = tmp_path / "image.png"
    Image.new("RGB", (2, 2)).save(image)
    row = {
        "messages": [
            {"role": "user", "content": [{"type": "image", "image": str(image)}]},
            {"role": "assistant", "content": [{"type": "text", "text": "defect"}]},
        ]
    }
    _manifest(path, [row])
    assert verify(
        {"train": path},
        tmp_path,
        train_fields={"messages_field": "messages"},
        decode_images=True,
    )


@pytest.mark.parametrize("problem", [None, "overlap", "missing"])
def test_business_group_isolation_is_explicit_and_checks_whole_groups(
    tmp_path, problem
):
    fields = {"user_prompt_field": "question", "assistant_response_field": "answer"}
    first = {"id": 0, "document": "A", "page": 1, "question": "First?", "answer": "yes"}
    second = {
        "id": 0,
        "document": "A" if problem == "overlap" else "B",
        "page": 1,
        "question": "Second?",
        "answer": "yes",
    }
    if problem == "missing":
        del second["document"]
    paths = {
        "train": _manifest(tmp_path / "train.jsonl", [first]),
        "val": _manifest(tmp_path / "val.jsonl", [second]),
    }
    verify = _verifier()["verify_existing_splits"]
    # IDs are row identifiers and may restart in each official split.
    assert verify(paths, tmp_path, train_fields=fields)
    if problem:
        with pytest.raises(
            ValueError,
            match="Group also appears"
            if problem == "overlap"
            else "group field document",
        ):
            verify(paths, tmp_path, train_fields=fields, group_fields=("document",))
    else:
        result = verify(
            paths, tmp_path, train_fields=fields, group_fields=("document", "page")
        )
        assert result["group_count"] == 2


def test_declared_custom_message_media_keeps_context_and_decodes_images(tmp_path):
    from PIL import Image

    image = tmp_path / "image.png"
    Image.new("RGB", (2, 2)).save(image)
    row = {
        "dialogue": [
            {"role": "user", "content": "<image>Inspect"},
            {"role": "assistant", "content": "defect"},
        ],
        "media": [str(image)],
    }
    fields = {"messages_field": "dialogue", "image_field": "media"}
    path = _manifest(tmp_path / "train.jsonl", [row])
    verify = _verifier()["verify_existing_splits"]
    with pytest.raises(ValueError, match="requires inline image"):
        verify({"train": path}, tmp_path, train_fields=fields)
    receipt = verify(
        {"train": path},
        tmp_path,
        train_fields=fields,
        message_media="top_level",
        decode_images=True,
    )
    assert receipt["image_validation"] == "decoded"
    assert receipt["unique_images"] == 1
    image.unlink()
    with pytest.raises(ValueError, match="Missing required Storage file"):
        verify(
            {"train": path},
            tmp_path,
            train_fields=fields,
            message_media="top_level",
            decode_images=True,
        )


def test_image_only_record_identity_preserves_image_order_and_ignores_unused_text(
    tmp_path,
):
    from PIL import Image

    images = [tmp_path / "red.png", tmp_path / "blue.png"]
    for path, color in zip(images, ("red", "blue"), strict=True):
        Image.new("RGB", (2, 2), color).save(path)
    first = {
        "images": [str(path) for path in images],
        "answer": "yes",
        "question": "unused first question",
    }
    other = {
        "images": list(reversed(first["images"])),
        "answer": "yes",
        "question": "unused second question",
    }
    fields = {"image_field": "images", "assistant_response_field": "answer"}
    path = _manifest(tmp_path / "train.jsonl", [first, other])
    verify = _verifier()["verify_existing_splits"]
    assert verify(
        {"train": path},
        tmp_path,
        train_fields=fields,
        split_unit="record",
        decode_images=True,
    )
    other["images"] = first["images"]
    _manifest(path, [first, other])
    with pytest.raises(ValueError, match="Sample duplicated"):
        verify(
            {"train": path},
            tmp_path,
            train_fields=fields,
            split_unit="record",
            decode_images=True,
        )


def test_text_identity_preserves_literal_special_tag_text(tmp_path):
    fields = {"user_prompt_field": "question", "assistant_response_field": "answer"}
    records = [
        {"question": text, "answer": "Result"}
        for text in ("Use <image> tags", "Use  tags")
    ]
    path = _manifest(tmp_path / "train.jsonl", records)
    assert _verifier()["verify_existing_splits"](
        {"train": path}, tmp_path, train_fields=fields, split_unit="record"
    )


def test_flat_reader_error_identifies_missing_answer_mapping():
    validate = runpy.run_path(str(VERIFIER))["validate_train_fields"]
    fields = {"user_prompt_field": "prompt", "image_field": "images"}
    with pytest.raises(ValueError, match="train_fields.assistant_response_field"):
        validate(fields)
    validate({**fields, "assistant_response_field": "answer"})
    validate({"messages_field": "messages"})


def test_parallel_media_checks_preserve_order_and_read_each_file_once(tmp_path):
    import hashlib
    from collections import Counter
    from threading import Barrier, Lock

    verify = _verifier()["verify_existing_splits"]
    images = [tmp_path / f"{n}.jpg" for n in range(15)]
    for path in images:
        path.write_bytes(path.name.encode())
    records = [
        {"images": [path.name], "user_prompt": str(i), "gt": "A"}
        for i, path in enumerate([images[0], *images, *images])
    ]
    source = _manifest(tmp_path / "train.jsonl", records)
    original = verify({"train": source}, tmp_path)
    calls = Counter()
    guard = Lock()
    active = peak = 0
    barrier = Barrier(2, timeout=5)

    def decode(path):
        nonlocal active, peak
        with guard:
            calls[path] += 1
            active += 1
            peak = max(peak, active)
            started = sum(calls.values())
        if started <= 2:
            barrier.wait()
        with guard:
            active -= 1
        return hashlib.sha256(path.read_bytes()).hexdigest()

    verify.__globals__["decoded_image_sha"] = decode
    result = verify({"train": source}, tmp_path, decode_images=True)
    assert 2 <= peak <= 4
    assert calls == Counter(images)
    assert result == {**original, "image_validation": "decoded"}


def test_parallel_checks_prioritize_first_bad_row_before_later_parse_error(tmp_path):
    source = _manifest(
        tmp_path / "train.jsonl",
        [
            {"images": ["missing.jpg"], "user_prompt": "detect", "gt": "A"},
            {"images": ["other.jpg"], "user_prompt": "detect", "gt": "B"},
        ],
    )
    source.write_text(source.read_text() + "bad json")
    with pytest.raises(
        ValueError, match=r"train \(train.jsonl\) row 1: .*missing\.jpg"
    ):
        _verifier()["verify_existing_splits"](
            {"train": source}, tmp_path, decode_images=True
        )


@pytest.mark.parametrize("large", [False, True])
def test_decode_and_digest_cover_every_byte(tmp_path, monkeypatch, large):
    import hashlib

    from PIL import Image

    path = tmp_path / "sample.png"
    Image.new("RGB", (3, 3)).save(path)
    if large:
        with path.open("ab") as out:
            out.write(bytes(4 * 1024 * 1024))
    expected = hashlib.sha256(path.read_bytes()).hexdigest()
    decode = runpy.run_path(str(VERIFIER))["decoded_image_sha"]
    original = Image.open
    sources = []

    def traced(source, *args, **kwargs):
        sources.append(source)
        return original(source, *args, **kwargs)

    monkeypatch.setattr(Image, "open", traced)
    assert decode(path) == expected
    assert len(sources) == 1
    if large:
        assert sources[0] == path
    else:
        assert sources[0].getvalue() == path.read_bytes()


def test_decode_rejects_image_changed_after_read(tmp_path, monkeypatch):
    from PIL import Image

    path = tmp_path / "sample.png"
    Image.new("RGB", (3, 3)).save(path)
    decode = runpy.run_path(str(VERIFIER))["decoded_image_sha"]
    original = Image.open

    def swap(*args, **kwargs):
        image = original(*args, **kwargs)
        path.write_bytes(b"replaced")
        return image

    monkeypatch.setattr(Image, "open", swap)
    with pytest.raises(ValueError, match="changed during verification"):
        decode(path)
