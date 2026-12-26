import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from PIL import Image

from pyromind_common.platform.dataset_scan import preview_jsonl_schemas, scan_jsonl


def test_schema_preview_does_not_assume_shared_label_or_image_columns(tmp_path):
    (tmp_path / "sft.jsonl").write_text(
        '{"answer":"hidden","images":["no-file"]}\n{"images":[1,2]}\n'
    )
    (tmp_path / "pairs.jsonl").write_text('{"chosen":"private","images":[1,2,3]}')
    (tmp_path / "invalid.jsonl").write_text("bad json")
    result = preview_jsonl_schemas(
        tmp_path, ["invalid.jsonl", "sft.jsonl", "missing.jsonl", "pairs.jsonl"]
    )
    assert result["sft.jsonl"] == {
        "sampled": 2,
        "fields": {"answer": 1, "images": 2},
        "array_lengths": {"images": [1, 2]},
    }
    assert result["pairs.jsonl"]["fields"] == {"chosen": 1, "images": 1}
    assert result["pairs.jsonl"]["array_lengths"] == {"images": [3]}
    assert "private" not in str(result) and "hidden" not in str(result)
    assert result["invalid.jsonl"]["error"] == "invalid_json"
    assert result["missing.jsonl"]["error"] == "unreadable"
    assert (
        preview_jsonl_schemas(tmp_path, ["sft.jsonl"], rows=1)["sft.jsonl"]["sampled"]
        == 1
    )


def test_schema_preview_caps_records_and_stays_inside_dataset(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    outside = tmp_path / "other.jsonl"
    outside.write_text('{"private":1}')
    (root / "alias.jsonl").symlink_to(outside)
    (root / "huge.jsonl").write_text(" " * 1_048_577)
    result = preview_jsonl_schemas(str(root), ["alias.jsonl", "huge.jsonl"])
    assert result["alias.jsonl"]["error"] == "expected_jsonl_inside_root"
    (root / "wide.jsonl").write_text(
        json.dumps(dict.fromkeys(range(128))) + '\n{"extra":true}'
    )
    wide = preview_jsonl_schemas(root, ["wide.jsonl"])["wide.jsonl"]
    assert wide["error"] == "oversize_schema"
    assert wide["sampled"] == 1
    assert result["huge.jsonl"]["error"] == "oversize_line"
    with pytest.raises(ValueError):
        preview_jsonl_schemas(root, ["alias.jsonl"], rows=0)


def test_scan_resumes_after_failure_and_invalidates_changed_inputs(tmp_path: Path):
    source = tmp_path / "samples.jsonl"
    paths = [tmp_path / f"{i}.png" for i in range(4)]
    rows = [{"image": p.name} for p in paths]

    def write():
        source.write_text("".join(json.dumps(row) + "\n" for row in rows))

    def scan(**kwargs):
        return scan_jsonl(
            source,
            cache=tmp_path / "state",
            media_field="image",
            shard_size=2,
            **kwargs,
        )

    write()
    for path in paths:
        Image.new("RGB", (2, 2)).save(path)
    paths[-1].write_bytes(b"corrupt")
    assert scan(limit=1)["scope"] == "sample"
    with pytest.raises(ValueError, match="Invalid image"):
        scan()
    Image.new("RGB", (4, 4)).save(paths[-1])
    recovered = scan()
    assert recovered["scope"] == "full" and recovered["rows"] == 4
    assert recovered["reused_shards"] == 1
    assert scan()["reused_shards"] == 2
    rows[0]["label"] = "new"
    write()
    assert scan()["reused_shards"] == 1
    assert scan(refresh=True)["reused_shards"] == 0
    paths[0].write_bytes(b"corrupt again")
    with pytest.raises(ValueError, match="Invalid image"):
        scan()


def test_scan_rejects_media_escape_and_unsupported_shapes(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    (tmp_path / "outside").write_text("private")
    (root / "link").symlink_to(tmp_path / "outside")
    source = root / "rows.jsonl"
    for data in [[], {}, {"image": []}, {"image": "link"}, {"image": "../outside"}]:
        source.write_text(json.dumps(data))
        with pytest.raises(ValueError):
            scan_jsonl(source, media_field="image", cache=tmp_path / "cache")


def test_image_split_audit_reads_once_and_separates_role_reuse(tmp_path, monkeypatch):
    from pyromind_common.platform import dataset_scan as scan

    a, b, c = [tmp_path / f"{name}.png" for name in "abc"]
    Image.new("RGB", (2, 2), "blue").save(a)
    Image.new("RGB", (2, 2), "red").save(b)
    c.write_bytes(a.read_bytes())

    def write(name, rows):
        path = tmp_path / name
        path.write_text(
            "".join(
                json.dumps({"q": q, "images": [f.name for f in files]}) + "\n"
                for q, files in rows
            )
        )
        return path

    train = write("train", [("x", [a, b]), ("x", [a])])
    val = write("val", [("x", [b, a]), ("y", [a]), ("x", [c]), ("x", [c])])

    def audit(fields=("q",)):
        return scan.audit_image_splits(
            train, val, media_field="images", prompt_fields=fields, media_root=tmp_path
        )

    fingerprint = Mock(wraps=scan._fingerprint)
    monkeypatch.setattr(scan, "_fingerprint", fingerprint)
    summary = audit()
    assert fingerprint.call_count == summary["unique_paths"] == 3
    assert summary["validation"] == dict(
        rows=4, duplicates=1, media_count_histogram={1: 3, 2: 1}
    )
    assert summary["overlapping_inputs"] == 2
    assert summary["first_validation_lines"] == [3, 4]
    assert summary["shared_media_by_position"] == {1: 4, 2: 1}
    c.write_bytes(b"corrupt")
    with pytest.raises(OSError):
        audit()
    with pytest.raises(
        ValueError, match="train: Line 1: expected prompt string in absent"
    ):
        audit(("absent",))
    val.write_text(json.dumps({"images": [b.name]}))
    with pytest.raises(ValueError, match="val: Line 1: expected prompt string in q"):
        audit()


def test_split_audit_matches_explicit_ordered_media_despite_different_columns(tmp_path):
    from pyromind_common.platform.dataset_scan import audit_image_splits

    root = tmp_path / "data"
    root.mkdir()
    a, b, c = [root / name for name in ("a.png", "b.png", "copy.png")]
    Image.new("RGB", (3, 3), "red").save(a)
    Image.new("RGB", (3, 3), "blue").save(b)
    c.write_bytes(a.read_bytes())
    train = tmp_path / "train.jsonl"
    val = tmp_path / "validation.jsonl"
    train.write_text(json.dumps({"prompt": "p", "images": [str(a), "b.png"]}))

    def audit():
        return audit_image_splits(
            train,
            val,
            media_root=root,
            media_field="images",
            validation_media_field="media[].url",
            prompt_fields=("prompt",),
        )

    def record(*paths):
        return json.dumps(
            {"prompt": "p", "media": [{"type": "image", "url": p} for p in paths]}
        )

    val.write_text(record("b.png", "copy.png") + "\n" + record("copy.png", "b.png"))
    result = audit()
    assert result["overlapping_inputs"] == 1
    assert result["first_validation_lines"] == [2]
    assert result["unique_paths"] == 3
    with pytest.raises(ValueError, match="validation.jsonl: Line 1"):
        audit_image_splits(
            train, val, media_root=root, media_field="images", prompt_fields=("prompt",)
        )

    (root / "escape.png").symlink_to(train)
    for media in (
        [],
        ["a.png"],
        [{"url": "escape.png"}],
        [{"type": "video", "url": "b.png"}],
        [{"url": "https://example.invalid/a"}],
        [{"url": "../train.jsonl"}],
        [{"url": "b.png"}, {"path": "a.png"}],
    ):
        val.write_text(json.dumps({"prompt": "p", "media": media}))
        with pytest.raises(ValueError, match="validation.jsonl: Line 1"):
            audit()


def test_prepare_image_splits_checks_actual_output_and_fresh_names(
    tmp_path, monkeypatch, capsys
):
    import sys

    from pyromind_common.platform import dataset_scan as scan

    monkeypatch.chdir(tmp_path)
    root = tmp_path / "data"
    root.mkdir()
    for key in ("a", "b", "c"):
        Image.new("RGB", (1, 2), {"a": "red", "b": "blue", "c": "green"}[key]).save(
            root / (key + ".png")
        )
    train = root / "train_source.jsonl"
    val = root / "eval_source.jsonl"

    def record(key, images, **extra):
        return (
            json.dumps(
                dict(id=key, images=images, prompt="what?", answer="ok", **extra)
            )
            + "\n"
        )

    train.write_text(
        record("t", ["a.png", "b.png"], system_prompt="role") + record("ref", ["b.png"])
    )
    val.write_text(record("v", ["c.png", "b.png"]) + record("aux", ["b.png"]))
    originals = [p.read_bytes() for p in (train, val)]

    def run(*flags):
        args = [
            "scan",
            str(train),
            "--validation",
            str(val),
            "--media-field",
            "images",
            "--media-root",
            str(root),
            *flags,
        ]
        monkeypatch.setattr(sys, "argv", args)
        scan.main()
        return json.loads(capsys.readouterr().out)

    original = run()
    assert original["overlapping_inputs_by_image_count"] == {"1": 1}
    paired = original["paired_input_option"]
    assert paired["train_rows"] == paired["validation_rows"] == 1
    assert paired["overlapping_inputs"] == 0
    assert paired["append_flags"] == ["--select-images", "2", "--copy-train-system"]
    assert "role" not in json.dumps(paired)
    assert not (Path.cwd() / "public_data/image-splits").exists()
    val.write_text(
        record("v", ["c.png", "b.png"], system_prompt="different")
        + record("aux", ["b.png"])
    )
    assert run()["paired_input_option"]["append_flags"] == ["--select-images", "2"]
    val.write_bytes(originals[1])
    with pytest.raises(ValueError, match="expected prompt string in system_prompt"):
        run("--select-images", "2")
    with pytest.raises(SystemExit):
        run("--select-images", "2", "--limit", "1")
    flags = ("--select-images", "2", "--copy-train-system")
    result = run(*paired["append_flags"])
    assert "paired_input_option" not in result["audit"]
    assert result["validation_system_prompts_copied"] == 1
    assert result["excluded_by_image_count"] == {
        "train": {"1": 1},
        "validation": {"1": 1},
    }
    assert result["audit"]["overlapping_inputs"] == 0
    assert result["audit"]["shared_media_by_position"] == {"2": 1}
    assert result["prompt_fields"] == ["prompt", "system_prompt"]
    assert result["mapping"] == dict(
        user_prompt_field="prompt",
        media_field="images",
        id_field="id",
        system_prompt_field="system_prompt",
    )
    path = Path(result["manifests"]["validation"])
    selected = json.loads(path.read_text())
    assert selected == json.loads(
        record("v", [str(root / "c.png"), str(root / "b.png")], system_prompt="role")
    )
    assert [p.read_bytes() for p in (train, val)] == originals
    before = path.read_bytes()
    assert run(*flags)["manifests"]["validation"] != str(path)
    assert path.read_bytes() == before
    with monkeypatch.context() as m:
        audit = scan.audit_image_splits

        def changed(**options):
            target = Path(options["validation"])
            target.write_text(target.read_text().replace('"ok"', '"no"'))
            return audit(**options)

        m.setattr(scan, "audit_image_splits", changed)
        with pytest.raises(ValueError, match="Derived JSONL"):
            run(*flags)
    val.write_text(record("v", ["a.png", "b.png"], system_prompt="different"))
    with pytest.raises(ValueError, match="Conflicting system"):
        run(*flags)
    val.write_text(record("v", ["a.png", "b.png"]) * 2)
    with pytest.raises(ValueError, match="duplicate id"):
        run(*flags)
    val.write_text(record("v", ["a.png", "b.png"])[:-4])
    with pytest.raises(ValueError):
        run(*flags)


def test_split_audit_rechecks_content_on_stamp_change(tmp_path, monkeypatch):
    from pyromind_common.platform import dataset_scan as scan

    image = tmp_path / "a.png"
    Image.new("RGB", (1, 1), "red").save(image)
    a, b = tmp_path / "train", tmp_path / "val"
    for p in (a, b):
        p.write_text(json.dumps({"images": ["a.png"], "prompt": "one"}))
    original = scan._fingerprint

    def audit(change):
        def fingerprint(path):
            if change:
                b.write_text(b.read_text().replace("one", "two"))
            else:
                import os

                os.utime(b, (12345678, 12345679))
            return original(path)

        monkeypatch.setattr(scan, "_fingerprint", fingerprint)
        return scan.audit_image_splits(
            a, b, media_root=tmp_path, media_field="images", prompt_fields=("prompt",)
        )

    assert audit(False)["overlapping_inputs"] == 1
    with pytest.raises(ValueError, match="JSONL changed during verification"):
        audit(True)


def test_training_preview_finds_nested_labeled_pairs_without_reading_images(
    tmp_path, monkeypatch, capsys
):
    import sys

    from pyromind_common.platform import dataset_scan as scan

    root = tmp_path / "data"
    pairs = root / "prepared_paired"
    pairs.mkdir(parents=True)
    paths = [str(pairs / "media" / "unopened.jpg"), "media/second.jpg"]
    sample = {"images": paths, "prompt": "hidden question", "answer": "hidden answer"}
    (root / "sft_train.jsonl").write_text(
        (json.dumps({**sample, "images": paths[:1]}) + "\n") * 9 + json.dumps(sample)
    )
    (pairs / "validation.jsonl").write_text(json.dumps(sample))
    (root / "validation_init.jsonl").write_text(
        json.dumps({"images": [str(tmp_path / "other" / "external.jpg")]})
    )
    (root / "validation_old.jsonl").write_text(
        json.dumps({"media": [{"url": "../untrusted/a.jpg"}]})
    )
    (root / "test.jsonl").write_text("must not preview")
    (root / "train_test.jsonl").write_text("must not preview")
    (root / "train2.jsonl").symlink_to(tmp_path / "outside.jsonl")
    (root / "validation0.jsonl").write_text(
        '{"images":["https://example.org/file.jpg"]}'
    )
    (root / "val.jsonl").write_text('{"images":["media/a.jpg"]}\n' * 4097)
    (root / "external").symlink_to(tmp_path)
    (tmp_path / "outside.jsonl").write_text("private")
    (tmp_path / "val.jsonl").write_text("private")
    monkeypatch.setattr(sys, "argv", ["scan", str(root), "--preview"])
    scan.main()
    got = json.loads(capsys.readouterr().out)
    assert not got["truncated"]
    assert "--select-images 2" in got["mixed_image_counts"]
    manifests = got["manifests"]
    assert set(manifests) == {
        "sft_train.jsonl",
        "prepared_paired/validation.jsonl",
        "validation_init.jsonl",
        "validation_old.jsonl",
        "validation0.jsonl",
        "val.jsonl",
    }
    assert manifests["val.jsonl"]["partial"]
    assert manifests["sft_train.jsonl"]["media_counts"] == {"images": {"1": 9, "2": 1}}
    paired = manifests["prepared_paired/validation.jsonl"]
    assert (
        not paired["partial"]
        and paired["fields"]["answer"] == 1
        and "outside_root_rows" not in paired
    )
    for path, field in [
        ("validation_old.jsonl", "media"),
        ("validation_init.jsonl", "images"),
        ("validation0.jsonl", "images"),
    ]:
        assert manifests[path]["outside_root_rows"] == {field: 1}
    assert not any(
        text in str(got) for text in ("hidden", ".jpg", str(tmp_path), "example.org")
    )
    assert not (tmp_path / "public_data").exists()
    monkeypatch.setattr(sys, "argv", ["scan", str(root), "--preview", "--limit", "0"])
    with pytest.raises(SystemExit):
        scan.main()


def test_training_preview_bounds_candidates_and_reports_partial_reads(tmp_path):
    from pyromind_common.platform.dataset_scan import preview_training_manifests

    for index in range(25):
        (tmp_path / f"train_{index:03}.jsonl").write_text('{"images":["a.png"]}\n')
    got = preview_training_manifests(tmp_path)
    assert got["truncated"] and len(got["manifests"]) == 24
    assert "train_024.jsonl" not in got["manifests"]
    assert "mixed_image_counts" not in got
