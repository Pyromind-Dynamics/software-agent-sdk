"""Server-owned read-only Dataset verification on a mounted Storage volume."""

import json
from collections.abc import Mapping
from dataclasses import dataclass

from pyromind_common.platform.training_data import VERIFIER


MAX_DECODE_IMAGES = 64
MAX_IMAGE_BYTES = 4 * 1024 * 1024
MAX_DECODE_BYTES = 12 * 1024 * 1024


@dataclass(frozen=True)
class DatasetReplayPaths:
    """Canonical Storage-relative paths selected by the replay compiler."""

    approved_source: str
    source_batch: str
    output_dir: str
    fixed_validation: str | None = None
    probe_train_reader: bool = True
    train_fields: Mapping[str, str] | None = None
    message_media: str = "inline"
    source_fields: Mapping[str, str] | None = None
    train_uses_validation: bool = True
    allow_train_oversampling: bool = False

    def verification_command(self, mount_root: str) -> list[str]:
        verification = [
            "-I",
            "-c",
            VERIFIER.read_text(),
            "--read-only",
            "--defer-image-decode",
            str(MAX_DECODE_IMAGES),
            str(MAX_IMAGE_BYTES),
            str(MAX_DECODE_BYTES),
            "--mount-root",
            mount_root,
            "--approved-source",
            mount_root + self.approved_source,
            "--source-batch",
            mount_root + self.source_batch,
            "--output-dir",
            mount_root + self.output_dir,
        ]
        if self.fixed_validation:
            verification.extend(
                ["--fixed-validation", mount_root + self.fixed_validation]
            )
        if not self.train_uses_validation:
            verification.append("--train-only")
        if self.allow_train_oversampling:
            verification.append("--allow-train-oversampling")
        verification.extend(["--message-media", self.message_media])
        if self.source_fields is not None:
            verification.extend(
                [
                    "--source-fields",
                    json.dumps(dict(self.source_fields), sort_keys=True),
                ]
            )
        if self.train_fields:
            verification.extend(
                ["--train-fields", json.dumps(dict(self.train_fields), sort_keys=True)]
            )
        if not self.probe_train_reader:
            return ["python3", *verification]
        command = [
            "sh",
            "-c",
            'probe="$1"; output="$2"; shift 2; '
            "for py in /workspace/.conda/bin/python "
            "/opt/pyromind/dataflow-venv/bin/python "
            "/home/openhands/dataflow-venv/bin/python "
            "/tmp/pyromind-dataflow-venv-1.0.13-cpu/bin/python python3; do "
            '"$py" -I -c "from datasets import Dataset" >/dev/null 2>&1 || continue; '
            'receipt=$("$py" "$@") || exit $?; '
            'printf %s "$receipt" | "$py" -I -c "$probe" "$output"; exit $?; '
            "done; echo reader_probe_environment_missing >&2; exit 1",
            "verify-dataset",
            VERIFIER.with_name("probe_sft_train_reader.py").read_text(),
            mount_root + self.output_dir,
            *verification,
        ]
        return command
