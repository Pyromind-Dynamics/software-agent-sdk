import json
import stat
import subprocess
import sys
from pathlib import Path

import pytest


SCRIPT = (
    Path(__file__).resolve().parents[3]
    / ".agents/skills/data-processing/scripts/preparation/verify_export_contract.py"
)
EXPORTER_HEADER = (
    "import json, sys\n"
    "from pathlib import Path\n"
    "source, output = map(Path, sys.argv[1:3])\n"
    "rows = [json.loads(line) for line in source.read_text().splitlines()]\n"
)
SAFE_EXPORTER = (
    EXPORTER_HEADER
    + "(output / 'seen.json').write_text(json.dumps(rows))\n"
    + "(output / 'train_messages.jsonl').write_text("
    "json.dumps({'id': 'exported'}) + '\\n')\n"
)


@pytest.fixture
def export_probe(tmp_path):
    output = tmp_path / "run"
    output.mkdir()
    schema = {
        "type": "object",
        "properties": {
            "result": {"type": "string"},
            "tag": {"type": ["string", "null"]},
        },
        "required": ["result"],
        "additionalProperties": False,
    }
    (output / "runtime_metadata.json").write_text(
        json.dumps({"output_format": "structured", "response_json_schema": schema})
    )
    row = {
        "id": "sample-0",
        "source_images": {"inspection": "image.jpg"},
        "result": "ok",
        "tag": "visible-label",
    }
    (output / "processed.jsonl").write_text(json.dumps(row) + "\n")
    (output / "source_manifest.jsonl").write_text('{"upstream":true}\n')
    (output / "image.jpg").write_bytes(b"source image")
    for name in ("train_messages.jsonl", "val_messages.jsonl", "verification.json"):
        (output / name).write_bytes(b'{"id":"original artifact"}\n')
    exporter = tmp_path / "frozen" / "export.py"
    exporter.parent.mkdir()
    return output, exporter


def run_probe(output, exporter, fixed_validation=None):
    command = [
        sys.executable,
        str(SCRIPT),
        "--exporter",
        str(exporter),
        "--output-dir",
        str(output),
    ]
    if fixed_validation is not None:
        command += ["--fixed-validation", str(fixed_validation)]
    return subprocess.run(command, capture_output=True, text=True, timeout=30)


@pytest.mark.parametrize("split", ["train", "val"])
def test_probe_rejects_unreadable_unused_columns_before_export(export_probe, split):
    output, exporter = export_probe
    path = output / f"{split}_messages.jsonl"
    row = {
        "images": ["image.jpg"],
        "user_prompt": "Inspect",
        "gt": "ok",
        "messages": [
            {"role": "system", "content": "private-content"},
            {"role": "user", "content": [{"type": "text", "text": "Inspect"}]},
        ],
    }
    path.write_text(json.dumps(row) + "\n")
    original = path.read_bytes()
    exporter.write_text("raise AssertionError('exporter must not run')\n")

    result = run_probe(output, exporter)

    assert result.returncode == 1
    assert "Train reader cannot load exported JSONL" in result.stderr
    assert f"file={path.name}" in result.stderr
    assert "private-content" not in result.stderr + result.stdout
    log = output / "export-contract" / f"{split}-reader.log"
    assert "cannot mix list and non-list" in log.read_text()
    assert stat.S_IMODE(log.stat().st_mode) == 0o600
    assert path.read_bytes() == original
    assert not (output / "export-contract" / "missing").exists()


def test_probe_preserves_readable_unused_columns(export_probe):
    output, exporter = export_probe
    path = output / "train_messages.jsonl"
    row = {
        "user_prompt": "Inspect",
        "gt": "ok",
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "Inspect"}]}
        ],
    }
    path.write_text(json.dumps(row) + "\n")
    original = path.read_bytes()
    exporter.write_text(SAFE_EXPORTER)

    result = run_probe(output, exporter)

    assert result.returncode == 0, result.stderr
    assert path.read_bytes() == original


@pytest.mark.parametrize(
    ("expression", "failed_case"),
    [("row['tag']", "missing"), ("row.get('tag', 'fallback').upper()", "null")],
)
def test_probe_detects_optional_field_export_errors(
    export_probe, expression, failed_case
):
    output, exporter = export_probe
    exporter.write_text(
        EXPORTER_HEADER
        + "try:\n"
        + " for row in rows:\n"
        + f"  {expression}\n"
        + "except (KeyError, AttributeError):\n"
        + " print('private-export-detail', file=sys.stderr)\n"
        + " raise SystemExit(17)\n"
    )

    result = run_probe(output, exporter)

    assert result.returncode == 17
    assert "Optional-field export check failed" in result.stderr
    assert f"case={failed_case}" in result.stderr
    log = output / "export-contract" / failed_case / "export.log"
    assert str(log) in result.stderr
    assert "private-export-detail" not in result.stdout + result.stderr
    assert "private-export-detail" in log.read_text()
    assert stat.S_IMODE(log.stat().st_mode) == 0o600


def test_safe_exporter_preserves_original_artifacts_and_fixed_validation(
    export_probe, tmp_path
):
    output, exporter = export_probe
    row = json.loads((output / "processed.jsonl").read_text())
    (output / "processed.jsonl").write_text(
        "".join(json.dumps({**row, "id": f"sample-{i}"}) + "\n" for i in range(6))
    )
    fixed_validation = tmp_path / "fixed-val.jsonl"
    fixed_validation.write_bytes(b"fixed validation\n")
    originals = {path: path.read_bytes() for path in output.iterdir() if path.is_file()}
    exporter.write_text(
        SAFE_EXPORTER
        + "assert len(rows) == 6\n"
        + "fixed = Path(sys.argv[3])\n"
        + "(output / 'fixed-path.txt').write_text(str(fixed))\n"
        + "fixed.write_text('modified probe copy')\n"
        + "(output / 'source_manifest.jsonl').write_text('modified probe copy')\n"
        + "(output / 'exporter-path.txt').write_text(str(Path(__file__).resolve()))\n"
    )

    result = run_probe(output, exporter, fixed_validation)

    assert result.returncode == 0, result.stderr
    for case in ("missing", "null"):
        directory = output / "export-contract" / case
        rows = json.loads((directory / "seen.json").read_text())
        assert len(rows) == 6
        for i, candidate in enumerate(rows[:5]):
            assert candidate["id"] == f"sample-{i}"
            assert candidate["source_images"] == row["source_images"]
            assert candidate["result"] == row["result"]
            if case == "missing":
                assert "tag" not in candidate
            else:
                assert candidate["tag"] is None
        assert rows[5] == {**row, "id": "sample-5"}
        assert (directory / "image.jpg").read_bytes() == b"source image"
        assert Path((directory / "fixed-path.txt").read_text()) != fixed_validation
        assert (directory / "exporter-path.txt").read_text() == str(exporter.resolve())
    assert {path: path.read_bytes() for path in originals} == originals
    assert fixed_validation.read_bytes() == b"fixed validation\n"


def test_probe_changes_only_schema_valid_optional_fields(export_probe):
    output, exporter = export_probe
    schema = {
        "type": "object",
        "properties": {
            "mode": {"const": "strict"},
            "required_value": {"type": ["string", "null"]},
            "nonnull": {"type": "string"},
            "conditional": {"type": "string"},
            "optional": {"type": ["string", "null"]},
        },
        "required": ["mode", "required_value"],
        "allOf": [
            {
                "if": {"properties": {"mode": {"const": "strict"}}},
                "then": {"required": ["conditional"]},
            }
        ],
        "additionalProperties": False,
    }
    (output / "runtime_metadata.json").write_text(
        json.dumps({"output_format": "structured", "response_json_schema": schema})
    )
    row = {
        "id": "sample-0",
        "source_images": {"inspection": "image.jpg"},
        "mode": "strict",
        "required_value": "keep-required-value",
        "nonnull": "keep-nonnull",
        "conditional": "keep-conditionally-required",
        "optional": "can-change",
    }
    (output / "processed.jsonl").write_text(json.dumps(row) + "\n")
    exporter.write_text(SAFE_EXPORTER)

    result = run_probe(output, exporter)

    assert result.returncode == 0, result.stderr
    for case in ("missing", "null"):
        directory = output / "export-contract" / case
        candidate = json.loads((directory / "seen.json").read_text())[0]
        for field in ("mode", "required_value", "conditional"):
            assert candidate[field] == row[field]
        if case == "null":
            assert candidate["nonnull"] == row["nonnull"]
            assert candidate["optional"] is None
        else:
            assert "nonnull" not in candidate
            assert "optional" not in candidate


def test_free_object_schema_uses_annotation_fields(export_probe):
    output, exporter = export_probe
    (output / "runtime_metadata.json").write_text(
        json.dumps(
            {"output_format": "structured", "response_json_schema": {"type": "object"}}
        )
    )
    exporter.write_text(SAFE_EXPORTER)

    result = run_probe(output, exporter)

    assert result.returncode == 0, result.stderr
    for case in ("missing", "null"):
        candidate = json.loads(
            (output / "export-contract" / case / "seen.json").read_text()
        )[0]
        assert candidate["id"] == "sample-0"
        assert candidate["source_images"] == {"inspection": "image.jpg"}
        if case == "missing":
            assert set(candidate) == {"id", "source_images"}
        else:
            assert candidate["result"] is None
            assert candidate["tag"] is None
