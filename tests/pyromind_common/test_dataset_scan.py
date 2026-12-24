import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from PIL import Image

from pyromind_common.platform.dataset_scan import scan_jsonl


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
    with pytest.raises(ValueError, match="prompt"):
        audit(("absent",))
