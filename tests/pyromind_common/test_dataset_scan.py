import hashlib
import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from PIL import Image

from pyromind_common.platform import dataset_scan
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


def test_fingerprint_buffers_small_images_once_and_streams_large_ones(
    tmp_path, monkeypatch
):
    path = tmp_path / "image.png"
    Image.new("RGB", (32, 32), "red").save(path)
    data = path.read_bytes()
    expected = hashlib.sha256(data).digest()
    monkeypatch.setattr(dataset_scan, "_IMAGE_BUFFER_LIMIT", len(data))
    with (
        path.open("rb") as stream,
        patch.object(Path, "open", return_value=stream),
        patch.object(stream, "read", wraps=stream.read) as read,
        patch.object(stream, "seek", wraps=stream.seek) as seek,
    ):
        assert dataset_scan._fingerprint(path) == expected
        read.assert_called_once_with(len(data) + 1)
        seek.assert_not_called()

    monkeypatch.setattr(dataset_scan, "_IMAGE_BUFFER_LIMIT", len(data) - 1)
    with patch.object(hashlib, "file_digest", wraps=hashlib.file_digest) as digest:
        assert dataset_scan._fingerprint(path) == expected
        digest.assert_called_once()


@pytest.mark.parametrize("change", ["grew", "replaced"])
def test_fingerprint_rejects_file_changes(tmp_path, monkeypatch, change):
    path = tmp_path / "image.png"
    Image.new("RGB", (1, 1), "blue").save(path)
    before = dataset_scan._stamp(path)
    if change == "grew":
        path.write_bytes(path.read_bytes() + b"extra")
        after = before  # Simulate stale metadata on the mount.
    else:
        other = tmp_path / "other.png"
        other.write_bytes(path.read_bytes())
        other.replace(path)
        after = dataset_scan._stamp(path)
    monkeypatch.setattr(dataset_scan, "_stamp", Mock(side_effect=[before, after]))
    with pytest.raises(ValueError, match="Image changed"):
        dataset_scan._fingerprint(path)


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
    for name, paths in (("train", (a, b)), ("validation", (b, a))):
        assert summary["first_pair"][name] == {
            "line": 1,
            "ordered_media": [
                {
                    "path": str(path),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
                for path in paths
            ],
        }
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


def test_exact_validation_count_applies_after_image_filter_only(
    tmp_path, monkeypatch, capsys
):
    import sys

    from pyromind_common.platform import dataset_scan as scan

    monkeypatch.chdir(tmp_path)
    for key, color in enumerate(("red", "green", "blue", "yellow", "black")):
        Image.new("RGB", (2, 2), color).save(f"{key}.png")

    def row(i, *images):
        return (
            json.dumps(
                dict(
                    id=i,
                    images=[f"{k}.png" for k in images],
                    prompt="p",
                    answer="label",
                )
            )
            + "\n"
        )

    train = Path("train.jsonl")
    val = Path("val.jsonl")
    train.write_text(row("t1", 0, 1) + row("t2", 1, 0))
    source = row("aux", 1) + row("z", 2, 3) + row("a", 3, 4)
    val.write_text(source)
    args = [
        "scan",
        str(train),
        "--validation",
        str(val),
        "--media-root",
        ".",
        "--media-field",
        "images",
    ]
    for flags in (
        ["--validation-count", "1"],
        ["--select-images", "2", "--validation-count", "0"],
    ):
        monkeypatch.setattr(sys, "argv", args + flags)
        with pytest.raises(SystemExit):
            scan.main()
    args.extend(["--select-images", "2", "--validation-count"])
    monkeypatch.setattr(sys, "argv", [*args, "1"])
    scan.main()
    result = json.loads(capsys.readouterr().out)
    assert result["validation_selection"] == {"count": 1, "order": "source"}
    assert val.read_text() == source
    assert len(Path(result["manifests"]["train"]).read_text().splitlines()) == 2
    selected = json.loads(Path(result["manifests"]["validation"]).read_text())
    assert selected["id"] == "z" and selected["answer"] == "label"
    assert [Path(im).name for im in selected["images"]] == ["2.png", "3.png"]
    monkeypatch.setattr(sys, "argv", [*args, "3"])
    with pytest.raises(ValueError, match="found 2"):
        scan.main()
    val.write_text(source + row("z", 4, 3))
    monkeypatch.setattr(sys, "argv", [*args, "1"])
    with pytest.raises(ValueError, match="duplicate id"):
        scan.main()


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
    with pytest.raises(
        ValueError, match="expected prompt string in system_prompt.*--copy-train-system"
    ):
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
    assert result["selected_split_audit"]["shared_media_occurrences"] == 1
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
    assert "TRAIN --validation VAL" in got["mixed_image_counts"]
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
    assert manifests["sft_train.jsonl"]["first_paired_row_1based"] == 10
    assert "first_paired_row_1based" not in manifests["validation_init.jsonl"]
    paired = manifests["prepared_paired/validation.jsonl"]
    assert paired["first_paired_row_1based"] == 1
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


@pytest.mark.parametrize(
    "issue",
    [
        None,
        "non-square",
        "different-size",
        "overlap",
        "missing-gt",
        "conflicting-system",
        "existing-layout",
        "mixed-roles",
        "same-id",
        "label-input",
        "bare-model",
        "freeze",
    ],
)
@pytest.mark.parametrize("validation_flag", [[], ["--validation"]])
def test_box_init_runs_only_after_full_paired_audit(
    tmp_path, monkeypatch, capsys, issue, validation_flag
):
    import sys

    from pyromind_common.platform import evaluation
    from pyromind_common.platform.evaluation_html import validate_report_fragment

    monkeypatch.chdir(tmp_path)
    root = tmp_path / "data"
    root.mkdir()
    for i, name in enumerate(("a", "b", "c", "d")):
        size = (9, 9)
        if name == "d" and issue in ("non-square", "different-size"):
            size = (9, 8) if issue == "non-square" else (8, 8)
        Image.new("RGB", size, ["blue", "red", "green", "white"][i]).save(
            root / f"{name}.png"
        )
    system = "Localize on the first image, second is reference."
    train = {
        "id": "train",
        "prompt": "Locate",
        "system_prompt": system,
        "images": ["a.png", "b.png"],
        "answer": "train label",
    }
    val = {
        "id": "val",
        "prompt": "Locate",
        "images": ["c.png", "d.png"],
        "answer": "val label",
    }
    if issue == "missing-gt":
        val.pop("answer")
    if issue == "overlap":
        val["images"][0] = "a.png"
    if issue == "conflicting-system":
        val["system_prompt"] = "unrelated"
    if issue == "same-id":
        val["id"] = "train"
    template = {
        "id": "template",
        "images": ["b.png"],
        "answer": "none",
        "prompt": "Observe",
    }
    if issue == "mixed-roles":
        template["images"] = ["a.png", "b.png", "c.png"]
    files = [root / "train.jsonl", root / "val.jsonl"]
    for path, row in zip(files, (train, val), strict=True):
        path.write_text(json.dumps(row) + "\n" + json.dumps(template) + "\n")
    before = [p.read_bytes() for p in files]
    layout = Path("public_data/eval-report-layout.html")
    if issue == "existing-layout":
        layout.parent.mkdir()
        layout.write_text("user layout")
    args = [
        "scan",
        str(files[0]),
        *validation_flag,
        str(files[1]),
        "--media-root",
        str(root),
        "--media-field",
        "images",
        "--select-images",
        "2",
        "--copy-train-system",
        "--stage-box-init",
        "org/chosen" if issue == "bare-model" else "/workspace/models/chosen",
        "--gpu-product",
        "NVIDIA-H20",
        "--reference-field",
        ("prompt" if issue == "label-input" else "answer"),
    ]
    monkeypatch.setattr(sys, "argv", args)
    if issue == "freeze":
        from pyromind_common.platform import token_budget
        from pyromind_common.platform.preparation import StagingDirectory

        (tmp_path / ".agents").symlink_to(
            Path(__file__).resolve().parents[2] / ".agents"
        )
        original = token_budget._input_request

        def local_request(stage, model, datasets, fields, instruction, mount):
            source = Path(str(next(iter(datasets))).removeprefix("/workspace"))
            return original(
                stage, str(tmp_path), {source: 0}, fields, instruction, str(tmp_path)
            )

        def mounted(cls, path):
            return cls(Path(path), f"/workspace/{Path(path).relative_to(tmp_path)}")

        def measure(request):
            [(name, line, _, vision)] = request["samples"]
            assert vision and request["instruction"] == system
            assert "val label" not in str(request["samples"])
            return [[name, line, 973, 4096]], "python"

        monkeypatch.setattr(StagingDirectory, "mounted", classmethod(mounted))
        monkeypatch.setattr(token_budget, "_input_request", local_request)
        monkeypatch.setattr(token_budget, "_measure_inputs", measure)
        dataset_scan.main()
        result = json.loads(capsys.readouterr().out)
        workflow = Path(result["init"]["workflow_path"])
        assert workflow.is_file()
        definition = json.loads(
            (workflow.parent / "evaluation-definition.json").read_text()
        )
        assert (
            definition["evaluation_config"]["baseline_dataset_sha256"]
            == result["audit"]["sha256"]["validation"]
        )
        assert definition["report_reference_field"] == "answer"
        assert definition["report_html"] == layout.read_text()
        assert definition["measured_input_tokens"] == 973
        assert definition["inference"]["max_model_len"] == 2304
        return
    stage = Mock(
        return_value={"name": "prediction", "run_id": "staged", "workflow_path": "test"}
    )
    monkeypatch.setattr(evaluation, "stage_prediction_init", stage)
    if issue:
        match = (
            "--stage-box-init.*absolute mounted model"
            if issue == "bare-model"
            else None
        )
        with pytest.raises(ValueError, match=match):
            dataset_scan.main()
        stage.assert_not_called()
        if issue == "existing-layout":
            assert layout.read_text() == "user layout"
        else:
            assert not layout.exists()
        return
    with patch.object(Image, "open", wraps=Image.open) as opened:
        dataset_scan.main()
        assert opened.call_count == 4
    result = json.loads(capsys.readouterr().out)
    assert result["init"] == stage.return_value
    import inspect

    from pyromind_common.platform.workflows import submit_prediction_init

    params_in_order = ", ".join(inspect.signature(submit_prediction_init).parameters)
    assert f"submit_prediction_init({params_in_order})" in result["init_submission"]
    assert "No client or out_id" in result["init_submission"]
    assert result["audit"]["unique_paths"] == 4
    assert result["selected_split_audit"]["shared_media_occurrences"] == 0
    assert (
        result["selected_split_audit"]["validation_sha256"]
        == result["audit"]["sha256"]["validation"]
    )
    assert result["validation_system_prompts_copied"] == 1
    assert [p.read_bytes() for p in files] == before
    stage.assert_called_once()
    params = stage.call_args.kwargs
    assert params["source_path"] == result["manifests"]["validation"]
    assert params["mapping"] == result["mapping"]
    assert params["expected_dataset_sha256"] == result["audit"]["sha256"]["validation"]
    assert params["task_prompt"] == system
    assert params["report_reference_field"] == "answer"
    assert "reference_field" not in params["mapping"]
    assert "val label" not in str(params)
    assert params["max_model_len"] == "auto"
    assert params["gpu_count"] == 1
    assert params["model_source"] == {"type": "storage"}
    assert params["model_path"] == "/workspace/models/chosen"
    assert params["gpu_product"] == "NVIDIA-H20"
    assert 'data-scale="9"' in validate_report_fragment(params["report_html"])
    assert layout.read_text() == params["report_html"]
    assert "label" not in json.dumps(result)


@pytest.mark.parametrize(
    "extra",
    [
        ["val.jsonl", "--validation", "other.jsonl"],
        ["--validation", "val.jsonl", "--validation", "other.jsonl"],
        ["val.jsonl", "--preview"],
        ["val.jsonl", "--media-root", ".", "--media-field", "images", "--limit", "1"],
    ],
)
def test_split_cli_rejects_ambiguous_or_partial_validation(monkeypatch, extra):
    monkeypatch.setattr("sys.argv", ["scan", "train.jsonl", *extra])
    with pytest.raises(SystemExit) as exc:
        dataset_scan.main()
    assert exc.value.code == 2


def test_preview_checks_instruction_and_text_labels_only_on_paired_rows(tmp_path):
    from pyromind_common.platform.dataset_scan import preview_training_manifests

    def write(path, *rows):
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    root = tmp_path / "dataset"
    folder = root / "paired"
    folder.mkdir(parents=True)
    pair = {"images": ["a", "b"], "answer": "private label"}
    training = {**pair, "system_prompt": "private shared"}
    write(root / "sft_train.jsonl", {"images": ["a"]}, training, training)
    write(folder / "train.jsonl", pair, pair)
    write(folder / "validation.jsonl", pair, {**pair, "answer": " "})
    write(folder / "validation_init.jsonl", {"images": ["a", "b"]})
    write(root / "train_partial.jsonl", *([training] * 4097))
    (root / "train_invalid.jsonl").write_text(json.dumps(training) + "\n{}")
    for i, other in enumerate(
        [
            pair,
            {**pair, "system_prompt": "private other"},
            {**pair, "system_prompt": " "},
        ]
    ):
        write(root / f"train_{i}.jsonl", other, training)

    data = preview_training_manifests(root)["manifests"]
    assert "private" not in str(data)
    assert data["sft_train.jsonl"]["paired_images"] == {
        "system_prompt": "uniform_nonempty",
        "nonempty_text_answers": 2,
    }
    assert data["paired/train.jsonl"]["paired_images"]["system_prompt"] == "absent"
    assert (
        data["paired/validation.jsonl"]["paired_images"]["nonempty_text_answers"] == 1
    )
    assert (
        data["paired/validation_init.jsonl"]["paired_images"]["nonempty_text_answers"]
        == 0
    )
    for i in range(3):
        assert (
            data[f"train_{i}.jsonl"]["paired_images"]["system_prompt"]
            == "inconsistent_or_empty"
        )
    for name in ["partial", "invalid"]:
        assert "paired_images" not in data[f"train_{name}.jsonl"]


def test_preview_reports_optional_layout_without_writing_or_following_links(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["scan", ".", "--preview"])
    layout = Path("public_data/eval-report-layout.html")
    dataset_scan.main()
    assert json.loads(capsys.readouterr().out)["report_layout"] == "absent"
    assert not layout.parent.exists()
    layout.parent.mkdir()
    layout.write_text("custom layout")
    dataset_scan.main()
    assert json.loads(capsys.readouterr().out)["report_layout"] == "occupied"
    assert layout.read_text() == "custom layout"
    layout.unlink()
    layout.symlink_to("missing")
    dataset_scan.main()
    assert json.loads(capsys.readouterr().out)["report_layout"] == "occupied"
    assert layout.is_symlink()


def test_vision_grpo_copies_uniform_instruction_in_order(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    sft = Path("sft.jsonl")
    sft.write_text('{"system_prompt":"检查"}\n' * 2)
    source = Path("rl.jsonl")
    row = {"id": 3, "images": ["b", "a"], "prompt": "q", "gt": "label", "extra": 1}
    last = {**row, "id": 1, "system_prompt": "检查"}
    data = b"".join((json.dumps(x) + "\n").encode() for x in [row, last])
    source.write_bytes(data)
    monkeypatch.setattr(
        "sys.argv",
        ["scan", str(source), "--grpo-system-from", str(sft), "--expect-images", "2"],
    )
    dataset_scan.main()
    result = json.loads(capsys.readouterr().out)
    target = Path(result["manifest"])
    assert source.read_bytes() == data
    assert [json.loads(x) for x in target.read_text().splitlines()] == [
        {**row, "system_prompt": "检查"},
        last,
    ]
    assert result["source_sha256"] == hashlib.sha256(data).hexdigest()
    assert result["sha256"] == hashlib.sha256(target.read_bytes()).hexdigest()
    assert result["system_prompts_copied"] == 1
    assert result["rows"] == 2
    assert dataset_scan.prepare_vision_grpo(source, sft, 2)["manifest"] != str(target)


@pytest.mark.parametrize(
    "change",
    [
        {"system_prompt": "other"},
        {"system_prompt": None},
        {"id": "1"},
        {"images": ["a"]},
        {"gt": ""},
        {"prompt": None},
        {"images": ["a", 5]},
    ],
)
def test_vision_grpo_never_leaves_partial_export(tmp_path, monkeypatch, change):
    monkeypatch.chdir(tmp_path)
    sft = Path("sft.jsonl")
    sft.write_text('{"system_prompt":"check"}\n')
    source = Path("rl.jsonl")
    row = {"id": 1, "images": ["a", "b"], "prompt": "q", "gt": "label"}
    source.write_text(json.dumps(row) + "\n" + json.dumps({**row, "id": 2, **change}))
    with pytest.raises(ValueError, match="line 2"):
        dataset_scan.prepare_vision_grpo(source, sft, 2)
    assert not list(Path("public_data").iterdir())


def test_vision_grpo_rejects_conflicting_sft_or_mixed_modes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sft = Path("sft.jsonl")
    sft.write_text('{"system_prompt":"one"}\n{"system_prompt":"two"}\n')
    source = Path("rl.jsonl")
    source.touch()
    with pytest.raises(ValueError, match="uniform"):
        dataset_scan.prepare_vision_grpo(source, sft, 2)
    monkeypatch.setattr(
        "sys.argv",
        [
            "scan",
            str(source),
            "--grpo-system-from",
            str(sft),
            "--expect-images",
            "2",
            "--validation",
            "val.jsonl",
        ],
    )
    with pytest.raises(SystemExit):
        dataset_scan.main()
    assert not Path("public_data").exists()


def test_dataset_cli_refuses_shared_root_before_export(monkeypatch, capsys):
    monkeypatch.setattr(Path, "cwd", lambda: Path("/workspace"))
    monkeypatch.setattr(
        "sys.argv",
        [
            "scan",
            "/workspace/datasets/train.jsonl",
            "--grpo-system-from",
            "sft.jsonl",
            "--expect-images",
            "2",
        ],
    )
    with pytest.raises(SystemExit):
        dataset_scan.main()
    assert "Remove cd /workspace" in capsys.readouterr().err


def test_grpo_optional_media_root_checks_every_file(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "data"
    root.mkdir()
    (root / "a").touch()
    (root / "b").touch()
    sft = root / "sft.jsonl"
    sft.write_text(json.dumps({"system_prompt": "check"}))
    source = root / "grpo.jsonl"
    row = {"id": 1, "images": ["a", str(root / "b")], "prompt": "q", "gt": "x"}
    source.write_text(json.dumps(row))
    monkeypatch.setattr(
        "sys.argv",
        [
            "scan",
            str(source),
            "--grpo-system-from",
            str(sft),
            "--expect-images",
            "2",
            "--media-root",
            str(root),
        ],
    )
    dataset_scan.main()
    result = json.loads(capsys.readouterr().out)
    assert result["media_paths_checked"] is True
    exported = Path(result["manifest"])
    assert json.loads(exported.read_text())["images"] == row["images"]
    (root / "b").unlink()
    (root / "b").symlink_to(exported)
    with pytest.raises(ValueError, match="inside the media root"):
        dataset_scan.main()
    assert list(exported.parent.iterdir()) == [exported]


def test_remote_audit_matches_serial_and_reports_first_invalid_row(
    tmp_path, monkeypatch
):
    train, val = tmp_path / "train", tmp_path / "val"
    for i in range(2):
        Image.new("RGB", (1, 1), (i, 0, 0)).save(tmp_path / f"{i}.png")
    rows = [
        json.dumps({"prompt": str(i), "images": [f"{i % 2}.png", f"{1 - i % 2}.png"]})
        + "\n"
        for i in range(45)
    ]
    train.write_text("".join(rows))
    val.write_text("".join(reversed(rows)))

    def audit(seconds):
        ticks = iter([0, seconds, 1, 1 + seconds])
        monkeypatch.setattr(dataset_scan, "monotonic", lambda: next(ticks))
        return dataset_scan.audit_image_splits(
            train,
            val,
            media_root=tmp_path,
            media_field="images",
            prompt_fields=("prompt",),
            check_square_size=True,
        )

    assert audit(0) == audit(0.1)
    train.write_text("".join(rows[:12]) + '{"images":[],"prompt":"bad"}\nnot-json\n')
    for delay in (0, 0.1):
        with pytest.raises(ValueError, match="train: Line 13"):
            audit(delay)


def test_paired_preview_disambiguates_media_and_images_across_directories(tmp_path):
    paired = tmp_path / "prepared_paired"
    paired.mkdir()
    row = {"images": ["a", "b"], "answer": "secret", "prompt": "private"}
    for location, data in [
        ("sft_train.jsonl", dict(row, system_prompt="instruction")),
        ("grpo_train.jsonl", dict(images=["a", "b"], gt="secret")),
        ("validation.jsonl", dict(media=["a", "b"], answer="secret")),
        ("prepared_paired/validation_init.jsonl", dict(images=["a", "b"])),
    ]:
        (tmp_path / location).write_text(json.dumps(data) + "\n")
    assert "paired_split_candidates" not in dataset_scan.preview_training_manifests(
        tmp_path
    )
    (paired / "validation.jsonl").write_text(json.dumps(row) + "\n")
    result = dataset_scan.preview_training_manifests(tmp_path)[
        "paired_split_candidates"
    ]
    assert result["train"] == ["sft_train.jsonl"]
    assert result["validation"] == ["prepared_paired/validation.jsonl"]
    assert "secret" not in str(result)


def test_grpo_combined_export_audits_ordered_content_before_publish(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    for name, color in (("a", "blue"), ("b", "yellow"), ("alias", "blue")):
        Image.new("RGB", (2, 2), color).save(tmp_path / f"{name}.png")
    Path("sft.jsonl").write_text(json.dumps({"system_prompt": "check"}))
    row = dict(id=1, images=["a.png", "b.png"], prompt="inspect", gt="one")
    Path("rl.jsonl").write_text(json.dumps(row))
    val = Path("val.jsonl")
    args = [
        "scan",
        "rl.jsonl",
        "--grpo-system-from",
        "sft.jsonl",
        "--expect-images",
        "2",
        "--validation",
        "val.jsonl",
        "--media-field",
        "images",
        "--prompt-field",
        "prompt",
        "--media-root",
        str(tmp_path),
    ]
    monkeypatch.setattr("sys.argv", args)

    def validation(images):
        val.write_text(json.dumps(dict(id="other", images=images, prompt="inspect")))

    validation(["alias.png", "b.png"])
    with pytest.raises(ValueError, match="share inputs"):
        dataset_scan.main()
    validation(["a.png"])
    with pytest.raises(ValueError, match="images per validation row"):
        dataset_scan.main()
    validation(["a.png", "missing.png"])
    with pytest.raises((ValueError, FileNotFoundError)):
        dataset_scan.main()
    assert not list(Path("public_data").iterdir())
    validation(["b.png", "a.png"])
    dataset_scan.main()
    result = json.loads(capsys.readouterr().out)
    audit = result["split_audit"]
    assert audit["overlapping_inputs"] == 0
    assert audit["sha256"]["train"] == result["sha256"]
    assert audit["sha256"]["validation"] == hashlib.sha256(val.read_bytes()).hexdigest()
    assert json.loads(Path(result["manifest"]).read_text()) == {
        **row,
        "system_prompt": "check",
    }
    for flag, value in [
        ("--media-field", "media"),
        ("--prompt-field", "gt"),
        ("--limit", "1"),
    ]:
        monkeypatch.setattr("sys.argv", args + [flag, value])
        with pytest.raises(SystemExit):
            dataset_scan.main()
    assert len(list(Path("public_data").iterdir())) == 1
