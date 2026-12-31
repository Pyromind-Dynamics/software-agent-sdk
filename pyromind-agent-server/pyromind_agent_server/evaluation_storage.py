"""Request-scoped Pyromind Storage adapter for evaluation artifacts."""

from __future__ import annotations

import logging
import os
import re
import tempfile
import time
from pathlib import Path, PurePosixPath

import httpx

from pyromind_common.tools.pyromind_dataset.definition import (
    StorageFileNotFoundError,
    StorageFileTooLargeError,
    StorageReadError,
    UploadLoginRequired,
    _default_storage_base_url,
    _extract_api_data,
    download_file_from_pyromind,
    request_storage_url,
    upload_local_file_to_pyromind,
)
from pyromind_common.tools.utils.platform_env import (
    platform_headers,
    platform_portal_url,
)
from pyromind_runtime.application.evaluation_annotations import RUN_MANIFEST_NAME
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.ports.storage import (
    WORKFLOW_ARTIFACT_MAX_BYTES,
    EvaluationStorage,
    EvaluationStorageAuthenticationError,
    EvaluationStorageMissingError,
    EvaluationStorageTooLargeError,
    EvaluationStorageUnavailableError,
    EvaluationUploadLoginRequired,
)


logger = logging.getLogger(__name__)

REPORT_MAX_BYTES = WORKFLOW_ARTIFACT_MAX_BYTES
STORAGE_TIMEOUT_SECONDS = 60.0
_CHECKPOINT_PROBE_TIMEOUT_SECONDS = 5.0


def _checkpoint_probe(path: str) -> bool:
    file = PurePosixPath(path)
    directory = file.parent
    if file.name in {"model.safetensors.index.json", "pytorch_model.bin.index.json"}:
        if directory.name.startswith("merged-model-"):
            directory = directory.parent
    elif file.name not in {"trainer_state.json", "checkpoint-ready.json"}:
        return False
    return re.fullmatch(r"checkpoint-[0-9]+", directory.name) is not None


def _retry_checkpoint_listing(exc: Exception) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in {408, 502, 503, 504}
    if isinstance(exc, httpx.RemoteProtocolError):
        # HTTPX reports a premature EOF as a protocol error on some connections.
        return any(
            marker in str(exc).lower()
            for marker in ("eof", "disconnected", "closed connection")
        )
    return isinstance(exc, (httpx.NetworkError, httpx.TimeoutException))


class PyromindEvaluationStorage(EvaluationStorage):
    """EvaluationStorage over the Pyromind Storage API, caller's identity.

    Objects are read through pre-signed GETs and written through the
    presigned-upload flow under their final basename. Deletion is not
    implemented (the Storage API has no delete contract here), so protocol
    GC quietly skips — objects accumulate.

    Failure classification follows the port contract: only an explicit
    "not found" from the backend becomes
    :class:`EvaluationStorageMissingError`; every transport, permission, or
    payload failure becomes :class:`EvaluationStorageUnavailableError` with
    the cause logged and kept out of the exception message.
    """

    # Each operation has independent HTTP state and its own staging directory.
    parallel_evaluation_io = True

    def __init__(
        self,
        *,
        base_url: str,
        headers: dict[str, str],
        timeout: float = STORAGE_TIMEOUT_SECONDS,
        max_read_bytes: int = REPORT_MAX_BYTES,
        read_attempts: int = 3,
        max_manifest_bytes: int | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._headers = headers
        self._timeout = timeout
        self._max_read_bytes = max_read_bytes
        self._read_attempts = read_attempts
        self._max_manifest_bytes = max_manifest_bytes

    def preview_url(self, path: str) -> str:
        return request_storage_url(
            storage_path=path,
            storage_base_url=self._base_url,
            headers=self._headers,
            timeout=self._timeout,
            force_download=False,
        )

    def read(self, path: str) -> bytes:
        max_bytes = self._max_read_bytes
        if self._max_manifest_bytes is not None and path.endswith(
            f"/{RUN_MANIFEST_NAME}"
        ):
            max_bytes = self._max_manifest_bytes
        return self._read(path, max_bytes, self._read_attempts)

    def read_bounded(self, path: str, max_bytes: int) -> bytes:
        # Retry only the failed metadata read before deferring a whole watch scan.
        if _checkpoint_probe(path):
            return self._read(
                path,
                max_bytes,
                attempts=min(2, self._read_attempts),
                timeout=min(self._timeout, _CHECKPOINT_PROBE_TIMEOUT_SECONDS),
            )
        return self._read(path, max_bytes, attempts=1)

    def _read(
        self, path: str, max_bytes: int, attempts: int, *, timeout: float | None = None
    ) -> bytes:
        try:
            return download_file_from_pyromind(
                storage_path=path,
                storage_base_url=self._base_url,
                headers=self._headers,
                timeout=self._timeout if timeout is None else timeout,
                max_bytes=max_bytes,
                attempts=attempts,
            )
        except StorageFileNotFoundError as exc:
            raise EvaluationStorageMissingError(
                f"storage object {path} does not exist"
            ) from exc
        except StorageFileTooLargeError as exc:
            raise EvaluationStorageTooLargeError(
                "Storage object exceeds the read limit", retryable=False
            ) from exc
        except Exception as exc:
            if (
                isinstance(exc, StorageReadError)
                and exc.status_code == 401
                and exc.reason in {"get_url", "authentication"}
            ):
                raise EvaluationStorageAuthenticationError(
                    "Storage requires an updated platform login", retryable=False
                ) from exc
            logger.error("evaluation storage read failed for %s: %s", path, exc)
            raise EvaluationStorageUnavailableError(
                f"storage read failed for {path}"
            ) from exc

    def read_evidence_range(self, path: str, offset: int, size: int) -> bytes:
        if offset < 0 or not 0 < size <= 64 * 1024:
            raise ValueError("Invalid evidence range")
        try:
            return self._read_range(path, offset, size)
        except StorageFileNotFoundError as exc:
            raise EvaluationStorageMissingError(path) from exc
        except StorageReadError as exc:
            if exc.status_code == 401 or exc.reason == "authentication":
                raise EvaluationStorageAuthenticationError(
                    "Storage requires an updated platform login", retryable=False
                ) from exc
            raise EvaluationStorageUnavailableError(
                "Evidence URL unavailable", retryable=exc.retryable
            ) from exc
        except httpx.TransportError as exc:
            raise EvaluationStorageUnavailableError(
                "Evidence range transport failed", retryable=True
            ) from exc
        except ValueError as exc:
            raise EvaluationStorageUnavailableError(
                "Invalid evidence URL response", retryable=False
            ) from exc

    def _read_range(self, path: str, offset: int, size: int) -> bytes:
        url = request_storage_url(
            storage_path=path,
            storage_base_url=self._base_url,
            headers=self._headers,
            timeout=self._timeout,
        )
        with httpx.stream(
            "GET",
            url,
            headers={
                "range": f"bytes={offset}-{offset + size - 1}",
                "accept-encoding": "identity",
            },
            timeout=self._timeout,
            follow_redirects=True,
        ) as response:
            if response.status_code == 416:
                return b""
            if response.status_code == 404:
                raise EvaluationStorageMissingError(path)
            if response.status_code == 206:
                if not response.headers.get("content-range", "").startswith(
                    f"bytes {offset}-"
                ):
                    raise EvaluationStorageUnavailableError(
                        "Invalid evidence range response"
                    )
            elif response.status_code != 200 or offset:
                raise EvaluationStorageUnavailableError(
                    "Storage did not serve the requested evidence range",
                    retryable=response.status_code in {502, 503, 504},
                )
            data = bytearray()
            for chunk in response.iter_bytes(chunk_size=8192):
                data.extend(chunk[: size - len(data)])
                if len(data) == size:
                    break
            return bytes(data)

    def write(self, path: str, payload: bytes) -> None:
        target_dir = str(PurePosixPath(path).parent)
        try:
            with tempfile.TemporaryDirectory(prefix="eval-annotation-") as staged_dir:
                staged = Path(staged_dir) / PurePosixPath(path).name
                # The uploader stores files under their local basename, so the
                # staged name must equal the canonical artifact name.
                staged.write_bytes(payload)
                upload_local_file_to_pyromind(
                    local_path=staged,
                    target_dir=target_dir,
                    storage_base_url=self._base_url,
                    headers=self._headers,
                    timeout=self._timeout,
                )
        except UploadLoginRequired as exc:
            raise EvaluationUploadLoginRequired(
                "Refresh the owning account login before uploading", retryable=False
            ) from exc
        except Exception as exc:
            logger.error("evaluation storage write failed for %s: %s", path, exc)
            raise EvaluationStorageUnavailableError(
                f"storage write failed for {path}"
            ) from exc

    def list(self, prefix: str) -> set[str]:
        return self._list(prefix, timeout=self._timeout)

    def list_checkpoints(self, prefix: str) -> set[str]:
        # A slow directory read is valid. Limit only connection establishment.
        timeout = httpx.Timeout(
            self._timeout, connect=min(self._timeout, _CHECKPOINT_PROBE_TIMEOUT_SECONDS)
        )
        return self._list(prefix, timeout=timeout, retry=self._read_attempts > 1)

    def _list(
        self, prefix: str, *, timeout: float | httpx.Timeout, retry: bool = False
    ) -> set[str]:
        # Unlike the advisory storage helper, failures raise:
        # an unreachable listing must never be mistaken for an empty one.
        while True:
            try:
                response = httpx.post(
                    f"{self._base_url}/file_list",
                    headers=self._headers,
                    json={"path": prefix, "search": ""},
                    timeout=timeout,
                )
                response.raise_for_status()
                payload = response.json()
                break
            except (httpx.RequestError, httpx.HTTPStatusError, ValueError) as exc:
                if retry and _retry_checkpoint_listing(exc):
                    retry = False
                    time.sleep(0.5)
                    continue
                logger.error("storage file_list failed for %s: %s", prefix, exc)
                raise EvaluationStorageUnavailableError(
                    f"storage listing failed for {prefix}",
                    retryable=isinstance(exc, httpx.RequestError)
                    or (
                        isinstance(exc, httpx.HTTPStatusError)
                        and exc.response.status_code in {408, 429, 502, 503, 504}
                    ),
                ) from exc
        if not isinstance(payload, dict):
            raise EvaluationStorageUnavailableError(
                f"storage file_list returned a non-object payload for {prefix}"
            )
        # Business failures ride HTTP 200 with success=false / isLoggedIn
        # flags; the repo-wide checks make those raise like transport errors.
        data = _extract_api_data("storage file_list", payload)
        if isinstance(data, str):
            raise EvaluationStorageUnavailableError(
                f"storage file_list failed for {prefix}: {data}"
            )
        entries = data.get("list")
        if not isinstance(entries, list):
            raise EvaluationStorageUnavailableError(
                f"storage file_list returned an unexpected payload for {prefix}"
            )
        names: set[str] = set()
        for item in entries:
            if isinstance(item, str):
                names.add(item)
            elif isinstance(item, dict):
                name = item.get("name") or item.get("path")
                if isinstance(name, str):
                    names.add(name.rsplit("/", 1)[-1])
        return names


def build_evaluation_storage(
    context: RequestContext,
    *,
    timeout: float = STORAGE_TIMEOUT_SECONDS,
    max_read_bytes: int = REPORT_MAX_BYTES,
    read_attempts: int = 3,
    max_manifest_bytes: int | None = None,
) -> PyromindEvaluationStorage:
    headers = {"accept": "*/*"}
    if context.cookie:
        headers["cookie"] = context.cookie
    if context.authorization:
        headers["authorization"] = context.authorization
    headers = platform_headers(headers, route=context.x_cluster)
    base_url = os.getenv("PYROMIND_STORAGE_BASE_URL") or _default_storage_base_url()
    return PyromindEvaluationStorage(
        base_url=platform_portal_url(base_url, headers),
        headers=headers,
        timeout=timeout,
        max_read_bytes=max_read_bytes,
        read_attempts=read_attempts,
        max_manifest_bytes=max_manifest_bytes,
    )


def build_observation_evaluation_storage(context: RequestContext) -> EvaluationStorage:
    return build_evaluation_storage(
        context,
        timeout=5,
        max_read_bytes=48 * 1024,
        max_manifest_bytes=4 * 1024 * 1024,
        read_attempts=2,
    )
