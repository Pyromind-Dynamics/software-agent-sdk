"""Resolve explicitly published, weight-preserving serving copies."""

import re
from pathlib import PurePosixPath

from pyromind_runtime.domain.storage_paths import StoragePathError, to_storage_api_path
from pyromind_runtime.domain.versions import ArtifactVersion


def registered_serving_copies(
    artifacts: tuple[ArtifactVersion, ...],
    *,
    receipt_pair: tuple[str, str] | None = None,
) -> frozenset[tuple[str, str]]:
    """Use owner-scoped version records, never directory names or loose ancestry.

    Publishers verify every weight file before declaring serving_copy_of. Both
    versions record the complete filename -> SHA256 map in weight_files_sha256;
    metadata and the verification evidence remain available in their manifests.
    """
    models = {
        item.id: item
        for item in artifacts
        if item.kind == "model" and item.state in {"ready", "reference_only"}
    }
    if receipt_pair is not None:
        try:
            receipt_pair = (
                to_storage_api_path(receipt_pair[0]),
                to_storage_api_path(receipt_pair[1]),
            )
        except StoragePathError:
            return frozenset()
    bindings = set()
    for target in models.values():
        weights = target.manifest.summary.get("weight_files_sha256")
        if not isinstance(weights, dict) or not weights:
            continue
        if any(
            not name
            or PurePosixPath(name).is_absolute()
            or ".." in PurePosixPath(name).parts
            or not isinstance(value, str)
            or re.fullmatch(r"[0-9a-f]{64}", value) is None
            for name, value in weights.items()
        ):
            continue
        parents = set()
        for parent in target.manifest.parents:
            source = models.get(parent.version_id)
            if (
                parent.relation != "serving_copy_of"
                or source is None
                or source.project_id != target.project_id
                or source.manifest.summary.get("weight_files_sha256") != weights
            ):
                continue
            src, dst = source.manifest.storage_ref, target.manifest.storage_ref
            if not src or not dst or not src.startswith("/") or not dst.startswith("/"):
                continue
            try:
                parents.add((to_storage_api_path(src), to_storage_api_path(dst)))
            except StoragePathError:
                continue
        # An approved export and a checkpoint can name identical weights.
        # Never combine parent evidence across different serving versions.
        if receipt_pair is not None:
            if receipt_pair not in parents:
                continue
            if bindings:
                return frozenset()
        bindings.update(parents)
    return frozenset(bindings)


def model_copy_binding(
    checkpoint: str, model: str, copies: frozenset[tuple[str, str]]
) -> frozenset[tuple[str, str]]:
    """A serving copy cannot substitute for a different checkpoint receipt."""
    try:
        pair = to_storage_api_path(checkpoint), to_storage_api_path(model)
    except StoragePathError:
        return frozenset()
    return frozenset({pair}) if pair in copies else frozenset()
