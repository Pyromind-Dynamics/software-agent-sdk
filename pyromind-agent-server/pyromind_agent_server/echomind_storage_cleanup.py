"""Owner-scoped portal operations. Credentials never enter the cleanup ledger."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Any
from uuid import UUID

import httpx

from pyromind_agent_server.echomind_runtime_contracts import (
    RuntimeCredentialUnavailableError,
)
from pyromind_agent_server.evaluation_storage import STORAGE_TIMEOUT_SECONDS
from pyromind_common.platform.credentials import redact_failure_text
from pyromind_common.sdk.utils.redact import redact_text_secrets
from pyromind_common.tools.pyromind_dataset.definition import (
    _default_storage_base_url,
    request_storage_url,
    upload_local_file_to_pyromind,
)
from pyromind_common.tools.utils.platform_env import (
    platform_headers,
    platform_portal_url,
)
from pyromind_runtime.application.conversation_storage_cleanup import (
    StorageDeleteResult,
    validate_explicit_cluster,
)
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.storage_paths import (
    ADOPTED_MODEL_ROOT,
    is_adopted_model_path,
    to_storage_api_path,
)


logger = logging.getLogger(__name__)
_LOGIN = "未登录或登录已失效，请重新登录项目所属账号后重试。"
_DENIED = (
    "Storage 权限不足，请确认当前账号对目标目录有操作权限，或联系管理员授权后重试。"
)


class StorageCleanupError(RuntimeError):
    """Only sanitized Storage diagnostics may be returned to the owner."""


class StorageClusterMismatch(StorageCleanupError):
    def __init__(self, cluster: str):
        target = f"「{cluster}」" if re.fullmatch(r"[\w.#-]{1,100}", cluster) else ""
        super().__init__(
            f"当前集群与项目所属集群不匹配，请切换到项目所属集群{target}后重试。"
        )


class _StorageLoginError(RuntimeCredentialUnavailableError, StorageCleanupError):
    pass


class _InvalidListing(ValueError, StorageCleanupError):
    pass


class _StorageResultUnknown(StorageCleanupError):
    """The portal did not confirm either success or failure."""


def _logged_out(payload: object) -> bool:
    return isinstance(payload, dict) and any(
        isinstance(part, dict) and part.get("isLoggedIn") is False
        for part in (payload, payload.get("data"))
    )


def _portal_reason(response: httpx.Response) -> str:
    """Only extract a diagnostic, never a raw JSON dump or an HTML error page."""
    try:
        body = response.json()
    except (ValueError, RecursionError):
        if response.headers.get("content-type", "").startswith("text/plain"):
            text = response.text.strip()
            if text and not text.startswith(("<", "{", "[")):
                return text.splitlines()[0]
        return ""
    if not isinstance(body, dict):
        return ""
    code = body.get("error_code")
    code = str(code) if isinstance(code, (str, int)) and code else ""
    fields = ("detail", "message", "msg", "reason", "error", "errors")
    for part in (body.get("data"), body):
        if not isinstance(part, dict):
            continue
        for key in (*fields, "failed", "failed_files", "failed_objects"):
            value = part.get(key)
            if isinstance(value, list) and value:
                value = value[0]
            if isinstance(value, dict):
                value = next(
                    (value[k] for k in fields if isinstance(value.get(k), str)), ""
                )
            elif key not in fields:
                continue  # A list of filenames isn't a diagnostic.
            if isinstance(value, str) and value.strip():
                return " · ".join(filter(None, (code, value)))
    return code


def _canonical(path: str) -> str:
    if not path.startswith("/") or path.startswith("//") or "%" in path:
        raise ValueError("Storage 路径不明确。")
    return to_storage_api_path(path)


class PlatformStorageDeleter:
    def __init__(self, cluster: str, cookie: str):
        self.headers = platform_headers({"cookie": cookie}, route=cluster)
        base = os.getenv("PYROMIND_STORAGE_BASE_URL") or _default_storage_base_url()
        self.url = platform_portal_url(base, self.headers).rstrip("/")
        self._client: httpx.Client | None = None
        self._folders: set[str] = set()

    @contextmanager
    def cleanup_session(self) -> Iterator[None]:
        with httpx.Client() as client:
            self._client = client
            try:
                yield
            finally:
                self._client = None
                self._folders.clear()

    def _redact(self, reason: str) -> str:
        cookie = self.headers.get("cookie", "")
        secrets = [
            cookie,
            *(part.partition("=")[2].strip() for part in cookie.split(";")),
        ]
        safe = redact_text_secrets(redact_failure_text(reason, secrets))
        return " ".join(safe.split())[:360]

    def _failure_detail(
        self, operation: str, response: httpx.Response | None, exc: Exception
    ) -> str:
        stage = "查询目录" if operation == "file_list" else "删除目录"
        status = (
            f"HTTP {response.status_code}"
            if response is not None
            else "未收到 HTTP 响应"
        )
        reason = str(exc)
        if isinstance(exc, httpx.TimeoutException) and not reason:
            reason = "Storage 请求超时。"
        if response is not None and not isinstance(exc, ValueError):
            if isinstance(exc, httpx.HTTPStatusError):
                reason = response.reason_phrase
            reason = " · ".join(filter(None, (reason, _portal_reason(response))))
        return (
            f"Storage {stage}失败（{operation}，{status}，{type(exc).__name__}）"
            f"{self._redact(reason)}"
        )

    def _post(self, operation: str, **params: str) -> tuple[int, dict[str, Any]]:
        started = monotonic()
        response = None
        error = None
        detail = ""
        try:
            post = self._client.post if self._client else httpx.post
            response = post(
                f"{self.url}/{operation}",
                json=params,
                headers=self.headers,
                timeout=STORAGE_TIMEOUT_SECONDS,
            )
            return response.status_code, self._response_data(response)
        except Exception as exc:
            error = type(exc).__name__
            self._folders.clear()
            if isinstance(exc, httpx.HTTPStatusError):
                response = exc.response
            detail = self._failure_detail(operation, response, exc)
            if isinstance(exc, RuntimeCredentialUnavailableError):
                raise _StorageLoginError(detail) from None
            if isinstance(exc, (httpx.RequestError, ValueError, _StorageResultUnknown)):
                raise _StorageResultUnknown(detail) from None
            raise StorageCleanupError(detail) from None
        finally:
            if self._client is not None:
                logger.log(
                    logging.WARNING if error else logging.INFO,
                    "Storage operation=%s path=%r elapsed_ms=%.1f status=%s error=%s%s",
                    operation,
                    redact_text_secrets(params["path"]),
                    (monotonic() - started) * 1000,
                    response.status_code if response is not None else None,
                    error,
                    f" detail={detail}" if detail else "",
                )

    @staticmethod
    def _response_data(response: httpx.Response) -> dict[str, Any]:
        if response.status_code == 401:
            raise RuntimeCredentialUnavailableError(_LOGIN)
        if response.status_code == 403:
            # A non-JSON 403 is still a definitive denial, never an ambiguous delete.
            try:
                logged_out = _logged_out(response.json())
            except (ValueError, RecursionError):
                logged_out = False
            if logged_out:
                raise RuntimeCredentialUnavailableError(_LOGIN)
            raise StorageCleanupError(_DENIED)
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise _StorageResultUnknown("Storage 返回格式异常。")
        data = payload.get("data")
        if _logged_out(payload):
            raise RuntimeCredentialUnavailableError(_LOGIN)
        for part in (payload, data):
            if not isinstance(part, dict):
                continue
            if part.get("success") is False or any(
                part.get(k)
                for k in ("failed", "errors", "failed_files", "failed_objects")
            ):
                raise RuntimeError("Storage 未完成操作，请核查后重试。")
        if data is False:
            raise RuntimeError("Storage 未确认本次操作。")
        if response.status_code == 202 or payload.get("success") is not True:
            raise _StorageResultUnknown("Storage 未确认本次操作。")
        return data if isinstance(data, dict) else {}

    def entries(self, folder: str) -> dict[str, dict[str, Any]]:
        status, data = self._post("file_list", path=folder, search="")
        try:
            return self._validate_entries(folder, data)
        except (RuntimeError, ValueError, TypeError, OverflowError) as exc:
            error = (
                StorageCleanupError
                if isinstance(exc, RuntimeError)
                else _InvalidListing
            )
            raise error(
                f"Storage 目录清单校验失败（file_list，HTTP {status}，"
                f"{type(exc).__name__}）{self._redact(str(exc))}"
            ) from None

    @staticmethod
    def _validate_entries(
        folder: str, data: dict[str, Any]
    ) -> dict[str, dict[str, Any]]:
        rows = data.get("list")
        if (
            not isinstance(rows, list)
            or data.get("has_more")
            or data.get("hasMore")
            or int(data.get("total", len(rows))) != len(rows)
        ):
            raise RuntimeError("Storage 目录清单不完整。")
        result = {}
        for item in rows:
            if (
                not isinstance(item, dict)
                or not isinstance(item.get("type"), str)
                or not isinstance(item.get("path"), str)
            ):
                raise RuntimeError("Storage 对象信息不完整。")
            # Nested lists may return the full Storage key without the leading
            # slash. Never join a basename to the requested folder or strip a
            # literal root directory named "workspace".
            path = item["path"].rstrip("/")
            if folder != "/" and not path.startswith("/"):
                path = "/" + path
            child = PurePosixPath(path)
            if (
                not child.is_absolute()
                or not child.name
                or child.name == ".."
                or str(child) != path
            ):
                raise ValueError("Storage 目录清单包含格式异常的路径。")
            if str(child.parent) != folder:
                raise ValueError("Storage 返回的路径不属于所查询目录的直接子项。")
            if path in result:
                raise ValueError("Storage 清单包含重复路径，无法确认目标。")
            result[path] = item
        return result

    def _lookup(self, path: str) -> dict[str, Any] | None:
        parent = str(PurePosixPath(path).parent)
        if parent != "/" and parent not in self._folders and not self._lookup(parent):
            return None
        # Only ancestors may be reused. Verify the target's current type every time.
        rows = self.entries(parent)
        if self._client is not None:
            self._folders.update(
                p for p, item in rows.items() if item["type"].lower() == "folder"
            )
        return rows.get(path)

    def delete_path(
        self, path: str, *, protected_prefixes: tuple[str, ...] = ()
    ) -> StorageDeleteResult:
        path = _canonical(path)
        if (
            len(PurePosixPath(path).parts) < 3
            or path.startswith("/models/")
            or is_adopted_model_path(path)
        ):
            raise ValueError("禁止删除 Storage 根目录或持久化模型。")
        # Older cleanup jobs may still carry exclusions. Never split a folder.
        if protected_prefixes:
            return "retained"
        item = self._lookup(path)
        if item is None:
            return None
        if item["type"].lower() != "folder":
            return "retained"
        self._folders = {
            p for p in self._folders if p != path and not p.startswith(path + "/")
        }
        try:
            self._post("delete", path=path, type=item["type"])
        except _StorageResultUnknown as original:
            # Only reconcile ambiguous replies. Never repeat the delete or walk
            # a directory tree that the portal may still display after deletion.
            try:
                entries = self.entries(str(PurePosixPath(path).parent))
            except StorageCleanupError as check:
                raise type(check)(f"{original} · 删除后复查失败，{check}") from None
            if path in entries:
                raise _StorageResultUnknown(
                    f"{original} · 复查时目录仍存在。"
                ) from None
        return None

    def _files(self, root: str) -> set[str]:
        pending = [root]
        files = set()
        while pending:
            for path, item in self.entries(pending.pop()).items():
                if _canonical(path) != path:
                    raise ValueError("Storage 模型文件路径不明确。")
                if item["type"].lower() == "folder":
                    pending.append(path)
                else:
                    files.add(path[len(root) + 1 :])
        return files

    def _digest(self, path: str, dest: Path | None = None) -> str:
        url = request_storage_url(
            storage_path=path,
            storage_base_url=self.url,
            headers=self.headers,
            timeout=STORAGE_TIMEOUT_SECONDS,
        )
        sha = hashlib.sha256()
        with (
            httpx.stream("GET", url, timeout=120) as response,
            (dest or Path(os.devnull)).open("wb") as out,
        ):
            response.raise_for_status()
            for part in response.iter_bytes(1024 * 1024):
                sha.update(part)
                out.write(part)
        return sha.hexdigest()

    def persist_model(self, project_id: str, candidate_id: str, uri: str) -> str:
        source = _canonical(uri.rstrip("/"))
        version = hashlib.sha256(
            json.dumps([candidate_id, source]).encode()
        ).hexdigest()[:32]
        target = f"{ADOPTED_MODEL_ROOT}/{UUID(project_id)}/{version}"
        if source.startswith(target + "/") or target.startswith(source + "/"):
            raise ValueError("模型源与目标目录重叠。")
        try:
            self._copy(source, target, candidate_id)
        except (ValueError, RuntimeCredentialUnavailableError):
            raise
        except Exception:
            raise RuntimeError("权重复制或校验未完成，原服务保持不变。") from None
        return "/workspace" + target

    def _copy(self, source: str, target: str, candidate_id: str) -> None:
        receipt = "echomind-source.json"
        files = self._files(source) - {receipt}
        hashes = {}
        if "config.json" not in files or not files.intersection(
            {
                "model.safetensors",
                "pytorch_model.bin",
                "model.safetensors.index.json",
                "pytorch_model.bin.index.json",
            }
        ):
            raise ValueError("需要完整的可部署权重，不能只采纳适配器。")
        existing = self._files(target) if self._lookup(target) else set()
        if existing - files - {receipt}:
            raise ValueError("持久化目录存在其他文件。")
        with TemporaryDirectory() as tmp:
            for name in sorted(files):
                local = Path(tmp) / PurePosixPath(name).name
                sha = self._digest(f"{source}/{name}", local)
                if name in {
                    "model.safetensors.index.json",
                    "pytorch_model.bin.index.json",
                }:
                    shards = set(json.loads(local.read_text())["weight_map"].values())
                    if not shards or not shards <= files:
                        raise ValueError("模型权重分片缺失。")
                if not local.stat().st_size and name.endswith(
                    (".bin", ".safetensors", "config.json")
                ):
                    raise ValueError("权重或配置文件为空。")
                hashes[name] = sha
                self._upload_verified(local, f"{target}/{name}", sha, name in existing)
            if (
                self._files(target) - {receipt} != files
                or self._files(source) - {receipt} != files
            ):
                raise ValueError("复制期间模型清单发生变化。")
            local = Path(tmp) / receipt
            local.write_text(
                json.dumps(
                    {
                        "candidate_id": candidate_id,
                        "source": "/workspace" + source,
                        "sha256": hashes,
                    },
                    sort_keys=True,
                )
            )
            self._upload_verified(
                local,
                f"{target}/{receipt}",
                hashlib.sha256(local.read_bytes()).hexdigest(),
                receipt in existing,
            )

    def _upload_verified(self, local: Path, dest: str, sha: str, exists: bool) -> None:
        if not exists:
            upload_local_file_to_pyromind(
                local_path=local,
                target_dir=str(PurePosixPath(dest).parent),
                storage_base_url=self.url,
                headers=self.headers,
                timeout=300,
            )
        local.unlink()
        if sha != self._digest(dest):
            raise ValueError("持久化模型与来源不一致，已取消切换。")


def build_storage_deleter(
    *, owner_user_id: str, cluster: str, request: RequestContext | None = None
) -> PlatformStorageDeleter:
    cluster = validate_explicit_cluster(cluster)
    if not request or not request.cookie:
        raise _StorageLoginError(f"Storage 登录凭据检查失败。{_LOGIN}")
    if request.user_id != owner_user_id:
        raise StorageCleanupError("当前账号权限不足，请切换到项目所属账号后重试。")
    if request.x_cluster and request.x_cluster != cluster:
        raise StorageClusterMismatch(cluster)
    return PlatformStorageDeleter(cluster, request.cookie)
