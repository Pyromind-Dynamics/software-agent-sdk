from __future__ import annotations

import logging
from pathlib import PurePosixPath
from typing import Any

import httpx
from minio.error import S3Error
from pydantic import BaseModel, ConfigDict, Field, SecretStr
from pyromind_sdk.client import StorageClient
from pyromind_sdk.client.base import DEFAULT_API_BASE_URL, PyroMindAPIError

from pyromind_agent_server.echomind_runtime_access import platform_request_token
from pyromind_agent_server.echomind_runtime_contracts import (
    RuntimeCredentialUnavailableError,
)
from pyromind_agent_server.echomind_runtime_credentials import (
    RuntimeCredentialStore,
    RuntimeCredentialStoreError,
)
from pyromind_agent_server.evaluation_storage import STORAGE_TIMEOUT_SECONDS
from pyromind_common.tools.utils.platform_env import (
    platform_cluster_route,
    platform_headers,
    platform_portal_url,
)
from pyromind_runtime.application.conversation_storage_cleanup import (
    StorageDeleter,
    validate_explicit_cluster,
)
from pyromind_runtime.domain.context import RequestContext


logger = logging.getLogger(__name__)


class _StorageCredentials(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True, str_strip_whitespace=True)

    access_key: SecretStr = Field(min_length=1)
    secret_key: SecretStr = Field(min_length=1)
    url: str = Field(min_length=1)
    bucket_name: str = Field(min_length=1)


def _to_object_key(path: str) -> str:
    normalized = PurePosixPath(path).as_posix().lstrip("/")
    if not normalized or normalized == ".":
        raise ValueError(f"Refusing to delete empty or root Storage path: {path!r}")
    return normalized


def _is_not_found(exc: Exception) -> bool:
    if isinstance(exc, S3Error) and exc.code in {
        "NoSuchKey",
        "NoSuchBucket",
        "NoSuchObject",
    }:
        return True
    if isinstance(exc, PyroMindAPIError) and exc.status_code == 404:
        return True
    text = str(exc).lower()
    return "404" in text or "not found" in text or "does not exist" in text


def _is_protected(object_path: str, protected_prefixes: tuple[str, ...]) -> bool:
    candidate = PurePosixPath("/" + object_path.lstrip("/"))
    for prefix in protected_prefixes:
        ref = PurePosixPath("/" + prefix.lstrip("/"))
        if candidate == ref or candidate.is_relative_to(ref):
            return True
    return False


def _extract_partial_failures(result: Any) -> list[str]:
    if not isinstance(result, dict):
        return []
    failures: list[str] = []
    for key in ("failed", "errors", "failed_files", "failed_objects"):
        value = result.get(key)
        if isinstance(value, list) and value:
            failures.extend(str(item) for item in value[:5])
        elif isinstance(value, dict) and value:
            failures.extend(f"{k}: {v}" for k, v in list(value.items())[:5])
    if result.get("success") is False and not failures:
        failures.append(str(result.get("message") or result.get("error") or result))
    return failures


def _fetch_storage_credentials(
    *,
    owner_user_id: str,
    cluster: str,
    request: RequestContext | None = None,
    credential_store: RuntimeCredentialStore | None = None,
) -> _StorageCredentials:
    explicit_cluster = validate_explicit_cluster(cluster)
    route = platform_cluster_route(explicit_cluster)
    raw_headers: dict[str, str] = {}
    if request is not None and (
        request.cookie or request.authorization or platform_request_token(request)
    ):
        if request.cookie:
            raw_headers["Cookie"] = request.cookie
        if request.authorization:
            raw_headers["Authorization"] = request.authorization
        elif token := platform_request_token(request):
            raw_headers["Authorization"] = f"Bearer {token}"
    else:
        try:
            key = (
                credential_store.load(owner_user_id, route)
                if credential_store is not None
                else None
            )
        except RuntimeCredentialStoreError:
            key = None
        if not key:
            raise RuntimeCredentialUnavailableError(
                "无法获取会话所有者的 Storage 删除凭证，请由所有者重试删除。"
            )
        raw_headers["Authorization"] = f"Bearer {key}"

    headers = platform_headers(raw_headers, route=route)
    base_url = platform_portal_url(DEFAULT_API_BASE_URL, headers).rstrip("/")
    response = httpx.post(
        f"{base_url}/storage_info",
        headers=headers,
        timeout=STORAGE_TIMEOUT_SECONDS,
    )
    if response.status_code in {401, 403}:
        raise RuntimeCredentialUnavailableError(
            "Storage 拒绝了当前身份凭证，请重新登录后重试删除。"
        )
    response.raise_for_status()
    body = response.json()
    if not isinstance(body, dict) or body.get("success") is False:
        raise RuntimeError("获取 Storage 凭证失败。")
    data = body.get("data", body)
    if isinstance(data, dict) and (
        data.get("credentials_masked") is True or data.get("has_credentials") is False
    ):
        raise RuntimeCredentialUnavailableError(
            "当前凭证无法访问 Storage，请由会话所有者在浏览器重试删除。"
        )
    return _StorageCredentials.model_validate(data)


class PlatformStorageDeleter(StorageDeleter):
    """Delete conversation-owned Storage files/folders via SDK StorageClient."""

    def __init__(self, storage_factory) -> None:
        self._storage_factory = storage_factory

    def delete_path(
        self, path: str, *, protected_prefixes: tuple[str, ...] = ()
    ) -> None:
        key = _to_object_key(path)
        storage: StorageClient = self._storage_factory()
        try:
            if protected_prefixes:
                self._delete_non_protected_objects(storage, key, protected_prefixes)
                return
            self._delete_unprotected_target(storage, key)
        finally:
            close = getattr(storage, "close", None)
            if callable(close):
                close()

    def _delete_non_protected_objects(
        self,
        storage: StorageClient,
        folder_key: str,
        protected_prefixes: tuple[str, ...],
    ) -> None:
        prefix = folder_key.rstrip("/") + "/"
        bucket = storage.default_bucket
        if not bucket:
            raise ValueError("Storage deletion requires an explicit bucket")
        try:
            # Use raw MinIO list_objects so a missing bucket is never created.
            objects = list(
                storage.client.list_objects(bucket, prefix=prefix, recursive=True)
            )
        except Exception as exc:
            if _is_not_found(exc):
                return
            raise
        failures: list[str] = []
        for obj in objects:
            object_name = getattr(obj, "object_name", None)
            if not object_name or getattr(obj, "is_dir", False):
                continue
            if _is_protected(object_name, protected_prefixes):
                continue
            try:
                storage.delete_file(object_name, bucket_name=bucket)
            except Exception as exc:
                if _is_not_found(exc):
                    continue
                failures.append(f"{object_name}: {exc}")
        if failures:
            raise RuntimeError(
                f"按对象删除失败（{len(failures)} 项）：" + "; ".join(failures[:3])
            )

    def _delete_unprotected_target(self, storage: StorageClient, key: str) -> None:
        bucket = storage.default_bucket
        if not bucket:
            raise ValueError("Storage deletion requires an explicit bucket")
        try:
            is_file = storage.file_exists(key, bucket_name=bucket)
        except Exception as exc:
            if _is_not_found(exc):
                is_file = False
            else:
                raise
        if is_file:
            try:
                storage.delete_file(key, bucket_name=bucket)
            except Exception as exc:
                if not _is_not_found(exc):
                    raise
            return

        # Target is either a folder or already absent.
        try:
            result = storage.delete_folder(key, bucket_name=bucket, recursive=True)
        except Exception as exc:
            if _is_not_found(exc):
                return
            raise
        failures = _extract_partial_failures(result)
        if failures:
            raise RuntimeError("批量删除部分失败：" + "; ".join(failures[:3]))


def build_storage_deleter(
    *,
    owner_user_id: str,
    cluster: str,
    request: RequestContext | None = None,
    credential_store: RuntimeCredentialStore | None = None,
) -> PlatformStorageDeleter:
    def _factory() -> StorageClient:
        creds = _fetch_storage_credentials(
            owner_user_id=owner_user_id,
            cluster=cluster,
            request=request,
            credential_store=credential_store,
        )
        return StorageClient(
            endpoint=creds.url,
            access_key=creds.access_key.get_secret_value(),
            secret_key=creds.secret_key.get_secret_value(),
            bucket_name=creds.bucket_name,
        )

    return PlatformStorageDeleter(_factory)
