"""Platform Storage transport for the product snapshot port."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from uuid import uuid4

import httpx

from pyromind_common.tools.pyromind_dataset.definition import (
    StorageFileNotFoundError,
    StorageReadError,
    StorageTransfer,
    _default_storage_base_url,
    _extract_api_data,
    download_file_from_pyromind,
    storage_file_names,
    upload_local_file_to_pyromind,
)
from pyromind_common.tools.utils.platform_env import (
    platform_headers,
    platform_portal_url,
)
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.storage_paths import to_storage_api_path
from pyromind_runtime.domain.versions import SnapshotResult, SnapshotSource, fingerprint
from pyromind_runtime.infrastructure.file_artifact_snapshots import (
    FileArtifactSnapshots,
    storage_path,
)
from pyromind_runtime.ports.observability import stage_step


_REVIEW_TARGET = re.compile(
    r"/\.pyromind-agent/[^/]+/(?:review-evidence|prepared)/[0-9a-f]{64}(?=/|$)"
)


def _snapshot_timeout(path: str) -> float | httpx.Timeout:
    if _REVIEW_TARGET.match(path):
        return httpx.Timeout(60, connect=5)
    return 60


@contextmanager
def _snapshot_step(operation: str) -> Iterator[None]:
    try:
        with stage_step(f"version.snapshot_{operation}"):
            yield
    except Exception as error:
        error.add_note(f"artifact_snapshot_step={operation}")
        raise


class PlatformArtifactSnapshots:
    """Retain a durable local staging receipt so retries upload identical bytes."""

    def __init__(self, staging_root: Path) -> None:
        self.staging = FileArtifactSnapshots(staging_root)

    @staticmethod
    def _headers(context: RequestContext) -> dict[str, str]:
        return {
            key: value
            for key, value in (
                ("cookie", context.cookie),
                ("authorization", context.authorization),
                ("x-cluster", context.x_cluster),
            )
            if value
        }

    def _download(
        self,
        reference: str,
        context: RequestContext,
        transfer: StorageTransfer | None = None,
    ) -> bytes:
        path = to_storage_api_path(reference)
        return download_file_from_pyromind(
            storage_path=path,
            storage_base_url=_default_storage_base_url(),
            headers=self._headers(context),
            timeout=_snapshot_timeout(path),
            max_bytes=32 * 1024 * 1024,
            transfer=transfer,
        )

    def save(
        self, source: SnapshotSource, target: str, context: RequestContext
    ) -> SnapshotResult:
        if source.reference_only:
            if source.storage_ref is None:
                raise ValueError("reference-only input requires a Storage path")
            return SnapshotResult(
                storage_ref=storage_path(source.storage_ref), reference_only=True
            )
        with httpx.Client() as portal, httpx.Client() as objects:
            return self._save_snapshot(
                source, target, context, StorageTransfer(portal, objects)
            )

    def _save_snapshot(
        self,
        source: SnapshotSource,
        target: str,
        context: RequestContext,
        transfer: StorageTransfer,
    ) -> SnapshotResult:
        receipt = self.staging.path(target + "/manifest.json", context)
        staged = receipt.exists()
        if staged:
            result = SnapshotResult.model_validate_json(receipt.read_text())
            with _snapshot_step("local_snapshot"):
                self.staging.verify(result, context)
        elif source.text is not None or source.files is not None:
            with _snapshot_step("local_snapshot"):
                result = self.staging.save(source, target, context)
        else:
            assert source.storage_ref is not None
            filename = PurePosixPath(storage_path(source.storage_ref)).name
            temporary_ref = f"/.version-downloads/{uuid4()}/{filename}"
            temporary = self.staging.path(temporary_ref, context)
            temporary.parent.mkdir(parents=True)
            try:
                with _snapshot_step("source_download"):
                    temporary.write_bytes(
                        self._download(source.storage_ref, context, transfer)
                    )
                with _snapshot_step("local_snapshot"):
                    result = self.staging.save(
                        SnapshotSource(storage_ref=temporary_ref), target, context
                    )
            finally:
                temporary.unlink(missing_ok=True)
                temporary.parent.rmdir()
        root = receipt.parent

        # Content precedes the receipt. The persistent staging tree is immutable,
        # so retries (including after a process crash) never upload new content.
        def upload(path: Path) -> None:
            relative = path.relative_to(root)
            upload_local_file_to_pyromind(
                local_path=path,
                target_dir=to_storage_api_path(
                    target + "/" + relative.parent.as_posix()
                ),
                storage_base_url=_default_storage_base_url(),
                headers=self._headers(context),
                timeout=_snapshot_timeout(target),
                transfer=transfer,
            )

        if (
            staged
            and source.text is not None
            and source.filename == "case.html"
            and _REVIEW_TARGET.fullmatch(target)
            and PurePosixPath(target).parent.name == "review-evidence"
        ):
            with _snapshot_step("reuse_evidence"):
                missing = self._missing_evidence(
                    source.text, target, result, context, transfer
                )
            if missing:
                with _snapshot_step("upload"):
                    for name in missing:
                        upload(root / name)
                with _snapshot_step("verification"):
                    if self._missing_evidence(
                        source.text, target, result, context, transfer
                    ):
                        raise StorageFileNotFoundError("review evidence still missing")
            return result

        with _snapshot_step("upload"):
            content = sorted(p for p in (root / "content").rglob("*") if p.is_file())
            if source.files and len(content) > 1:
                with ThreadPoolExecutor(max_workers=4) as pool:
                    list(pool.map(upload, content))
            else:
                for path in content:
                    upload(path)
            upload(root / "files.json")
        if len(content) == 1:
            # All object names come from verified local staging. The remote
            # index and the content must both match before the version is ready.
            name = content[0].relative_to(root / "content").as_posix()
            with ThreadPoolExecutor(max_workers=2) as pool:
                receipt_write = pool.submit(upload, receipt)
                with _snapshot_step("verification"):
                    self.verify(result, context, transfer=transfer, single=(pool, name))
                with _snapshot_step("receipt_wait"):
                    receipt_write.result()
        else:
            with _snapshot_step("receipt"):
                upload(receipt)
            with _snapshot_step("verification"):
                self.verify(result, context, transfer=transfer)
        return result

    def _missing_evidence(
        self,
        html: str,
        target: str,
        result: SnapshotResult,
        context: RequestContext,
        transfer: StorageTransfer,
    ) -> list[str]:
        digest = hashlib.sha256(html.encode()).hexdigest()
        receipt = target + "/manifest.json"
        if PurePosixPath(target).name != digest or result != SnapshotResult(
            storage_ref=target + "/content/case.html",
            manifest_ref=receipt,
            digest=fingerprint({"case.html": digest}),
        ):
            raise ValueError("review evidence differs from the staged snapshot")

        def missing(name: str) -> bool:
            try:
                remote = self._download(target + "/" + name, context, transfer)
            except StorageFileNotFoundError:
                return True
            if name == "manifest.json":
                if SnapshotResult.model_validate_json(remote) != result:
                    raise ValueError("remote review receipt changed")
            elif name == "files.json":
                if json.loads(remote) != {"case.html": digest}:
                    raise ValueError("snapshot manifest changed")
            elif hashlib.sha256(remote).hexdigest() != digest:
                raise ValueError("snapshot missing or content digest changed")
            return False

        # An absent sibling must not hide a denied or corrupted object. Wait
        # for every check before writing, with the receipt always last.
        names = ("content/case.html", "files.json", "manifest.json")
        with ThreadPoolExecutor(max_workers=3) as pool:
            return [
                name
                for name, absent in zip(names, pool.map(missing, names), strict=True)
                if absent
            ]

    @staticmethod
    def _snapshot_root(result: SnapshotResult) -> str:
        if result.reference_only or not result.manifest_ref:
            raise ValueError("reference-only artifact cannot be restored")
        return str(PurePosixPath(result.manifest_ref).parent)

    def _manifest(
        self,
        root: str,
        result: SnapshotResult,
        context: RequestContext,
        transfer: StorageTransfer | None = None,
    ) -> dict[str, str]:
        files = json.loads(self._download(root + "/files.json", context, transfer))
        if (
            not isinstance(files, dict)
            or not files
            or fingerprint(files) != result.digest
        ):
            raise ValueError("snapshot manifest changed")
        for name in files:
            path = PurePosixPath(name)
            if path.is_absolute() or ".." in path.parts or "\\" in name:
                raise ValueError("invalid snapshot manifest path")
        return files

    def _verify_files(
        self,
        root: str,
        files: dict[str, str],
        context: RequestContext,
        transfer: StorageTransfer | None = None,
    ) -> None:
        def verify_file(name: str) -> None:
            digest = files[name]
            actual = hashlib.sha256(
                self._download(root + "/content/" + name, context, transfer)
            ).hexdigest()
            if actual != digest:
                raise ValueError("snapshot missing or content digest changed")

        if len(files) > 1:
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(verify_file, files))
        else:
            for name in files:
                verify_file(name)

    def verify(
        self,
        result: SnapshotResult,
        context: RequestContext,
        *,
        transfer: StorageTransfer | None = None,
        single: tuple[ThreadPoolExecutor, str] | None = None,
    ) -> None:
        root = self._snapshot_root(result)
        if single is not None:
            pool, name = single
            pending = pool.submit(
                self._download, root + "/content/" + name, context, transfer
            )
            files = self._manifest(root, result, context, transfer)
            if files != {name: hashlib.sha256(pending.result()).hexdigest()}:
                raise ValueError("snapshot missing or content digest changed")
            return
        files = self._manifest(root, result, context, transfer)
        self._verify_files(root, files, context, transfer)

    def verify_reference(self, storage_ref: str, context: RequestContext) -> None:
        path = PurePosixPath(to_storage_api_path(storage_ref))
        if path.name not in storage_file_names(
            directory=str(path.parent),
            search=path.name,
            headers=self._headers(context),
            storage_base_url=_default_storage_base_url(),
            timeout=8,
        ):
            raise ValueError("Registered Storage reference is unavailable")

    def read_text(
        self,
        result: SnapshotResult,
        context: RequestContext,
        *,
        max_bytes: int = 2 * 1024 * 1024,
    ) -> str:
        root = self._snapshot_root(result)
        reference = storage_path(result.storage_ref)
        relative = PurePosixPath(reference).relative_to(root + "/content").as_posix()
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                manifest = pool.submit(self._manifest, root, result, context)
                content = self._download(reference, context)
                files = manifest.result()
            if hashlib.sha256(content).hexdigest() != files.pop(relative, None):
                raise ValueError("snapshot missing or content digest changed")
            self._verify_files(root, files, context)
        except StorageReadError as exc:
            if exc.status_code in {401, 403}:
                raise PermissionError("Snapshot storage access denied") from exc
            if exc.retryable:
                raise OSError("Snapshot storage is temporarily unavailable") from exc
            raise
        if len(content) > max_bytes:
            raise ValueError(f"snapshot text exceeds the {max_bytes} byte read limit")
        return content.decode("utf-8")

    def file_sizes(
        self, references: tuple[str, ...], context: RequestContext
    ) -> dict[str, int]:
        headers = platform_headers(self._headers(context))
        base = platform_portal_url(_default_storage_base_url(), headers).rstrip("/")
        by_parent: dict[str, dict[str, str]] = {}
        for reference in references:
            path = PurePosixPath(to_storage_api_path(reference))
            by_parent.setdefault(str(path.parent), {})[path.name] = reference

        def metadata(route: str, body: dict[str, str]) -> dict:
            try:
                response = httpx.post(
                    f"{base}/{route}",
                    headers=headers,
                    json=body,
                    timeout=2,
                )
                response.raise_for_status()
                payload = response.json()
                data = (
                    _extract_api_data(route, payload)
                    if isinstance(payload, dict)
                    else None
                )
                return data if isinstance(data, dict) else {}
            except (httpx.HTTPError, ValueError):
                return {}

        def file_size(item: dict) -> int | None:
            value = item.get("size")
            if isinstance(value, str) and value.isdecimal() and len(value) <= 16:
                value = int(value)
            if (
                type(value) is int
                and 0 <= value < 2**53
                and item.get("is_dir") is not True
            ):
                return value
            return None

        def sizes_in_directory(directory: str, names: dict[str, str]) -> dict[str, int]:
            entries = metadata("file_list", {"path": directory, "search": ""}).get(
                "list"
            )
            if not isinstance(entries, list):
                return {}
            sizes: dict[str, int] = {}
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                name = entry.get("name")
                if not isinstance(name, str) or name not in names:
                    continue
                if (size := file_size(entry)) is not None:
                    sizes[names[name]] = size
            return sizes

        with ThreadPoolExecutor(max_workers=4) as pool:
            sizes = {
                ref: size
                for sizes in pool.map(sizes_in_directory, by_parent, by_parent.values())
                for ref, size in sizes.items()
            }
            missing = [ref for ref in references if ref not in sizes]
            fallback = pool.map(
                lambda ref: file_size(
                    metadata("get_file_metadata", {"path": to_storage_api_path(ref)})
                ),
                missing,
            )
            sizes.update(
                (ref, size)
                for ref, size in zip(missing, fallback, strict=True)
                if size is not None
            )
            return sizes
