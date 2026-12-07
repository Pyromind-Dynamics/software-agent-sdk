"""Smoke-test a Dataset exporter with Schema-valid optional-field variants."""

from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Literal

import pyarrow as pa
from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError


Case = Literal["missing", "null"]
SOURCE_FIELDS = {"id", "source_images"}
EXCLUDED_FILES = (
    "export-contract",
    "train_messages.jsonl",
    "val_messages.jsonl",
    "verification.json",
)


def verify_train_reader(output: Path) -> bool:
    for split in ("train", "val"):
        path = output / f"{split}_messages.jsonl"
        if not path.is_file():
            continue
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        try:
            pa.Table.from_pylist(rows)
        except pa.ArrowException as exc:
            directory = output / "export-contract"
            directory.mkdir(mode=0o700, exist_ok=True)
            directory.chmod(0o700)
            log_path = directory / f"{split}-reader.log"
            descriptor = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(descriptor, "w", encoding="utf-8") as log:
                os.fchmod(log.fileno(), 0o600)
                log.write(str(exc))
            print(
                f"Train reader cannot load exported JSONL file={path.name} "
                f"error={type(exc).__name__} log={log_path}",
                file=sys.stderr,
            )
            return False
    return True


def annotation(row: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in row.items() if key not in SOURCE_FIELDS}


def candidates(
    rows: list[dict[str, Any]],
    schema: dict[str, Any],
    validator: Draft202012Validator,
    case: Case,
) -> tuple[list[dict[str, Any]], bool]:
    result = copy.deepcopy(rows)
    changed = False
    required = set(schema.get("required", []))
    properties = schema.get("properties", {})
    for row in result[:5]:
        value = annotation(row)
        for key in dict.fromkeys([*value, *properties]):
            if key in required or key in SOURCE_FIELDS:
                continue
            if case == "missing" and key not in value:
                continue
            if case == "null" and key in value and value[key] is None:
                continue
            trial = dict(value)
            if case == "missing":
                del trial[key]
            else:
                trial[key] = None
            if validator.is_valid(trial):
                value = trial
                changed = True
        for key in list(row):
            if key not in SOURCE_FIELDS:
                del row[key]
        row.update(value)
    return result, changed


def prepare_case(
    output: Path,
    case: Case,
    rows: list[dict[str, Any]],
    fixed_validation: Path | None,
) -> tuple[Path, Path | None]:
    root = output / "export-contract"
    root.mkdir(mode=0o700, exist_ok=True)
    root.chmod(0o700)
    directory = root / case
    if directory.exists():
        shutil.rmtree(directory)
    shutil.copytree(output, directory, ignore=shutil.ignore_patterns(*EXCLUDED_FILES))
    directory.chmod(0o700)
    (directory / "processed.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    fixed_copy = None
    if fixed_validation is not None:
        fixed_copy = directory / "fixed-validation.jsonl"
        shutil.copyfile(fixed_validation, fixed_copy)
    return directory, fixed_copy


def run_exporter(
    exporter: Path, directory: Path, fixed_validation: Path | None, case: Case
) -> int:
    command = [
        sys.executable,
        str(exporter),
        str(directory / "processed.jsonl"),
        str(directory),
    ]
    if fixed_validation is not None:
        command.append(str(fixed_validation))
    log_path = directory / "export.log"
    descriptor = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "wb") as log:
        os.fchmod(log.fileno(), 0o600)
        try:
            completed = subprocess.run(
                command, stdout=log, stderr=subprocess.STDOUT, timeout=60, check=False
            )
            code = completed.returncode
        except subprocess.TimeoutExpired:
            log.write(b"Export contract probe timed out.\n")
            code = 124
    if code:
        print(
            f"Optional-field export check failed case={case} log={log_path}",
            file=sys.stderr,
        )
    return code


def verify(exporter: Path, output: Path, fixed_validation: Path | None) -> int:
    if not verify_train_reader(output):
        return 1
    metadata_path = output / "runtime_metadata.json"
    if not metadata_path.is_file():
        print(json.dumps({"status": "skipped", "reason": "no_structured_schema"}))
        return 0
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    schema = metadata.get("response_json_schema")
    if metadata.get("output_format") != "structured" or schema is None:
        print(json.dumps({"status": "skipped", "reason": "no_structured_schema"}))
        return 0
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    rows = []
    with (output / "processed.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("Expected annotation object")
                validator.validate(annotation(row))
                rows.append(row)
    cases = []
    for case in ("missing", "null"):
        variant, changed = candidates(rows, schema, validator, case)
        if not changed:
            continue
        directory, fixed_copy = prepare_case(output, case, variant, fixed_validation)
        code = run_exporter(exporter, directory, fixed_copy, case)
        if code:
            return code
        cases.append(case)
    print(
        json.dumps(
            {
                "status": "passed" if cases else "skipped",
                "cases": cases,
                "sample_rows": min(5, len(rows)),
            }
        )
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exporter", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--fixed-validation", type=Path)
    args = parser.parse_args()
    try:
        return verify(
            args.exporter.resolve(strict=True),
            args.output_dir.resolve(strict=True),
            args.fixed_validation.resolve(strict=True)
            if args.fixed_validation
            else None,
        )
    except (OSError, ValueError, SchemaError, ValidationError):
        print("Optional-field export check failed case=setup", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
