"""Owner-scoped portal operations. Credentials never enter the cleanup ledger."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Any
from uuid import UUID

import httpx

from pyromind_agent_server.echomind_runtime_contracts import (
    RuntimeCredentialUnavailableError,
)
from pyromind_agent_server.evaluation_storage import STORAGE_TIMEOUT_SECONDS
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


_LOGIN = "请重新登录项目所属账号后重试 Storage 操作。"


class _StorageResultUnknown(RuntimeError):
    """The portal did not confirm either success or failure."""


def _canonical(path: str) -> str:
    if not path.startswith("/") or path.startswith("//") or "%" in path:
        raise ValueError("Storage 路径不明确。")
    return to_storage_api_path(path)


class PlatformStorageDeleter:
    def __init__(self, cluster: str, cookie: str):
        self.headers = platform_headers({"cookie": cookie}, route=cluster)
        base = os.getenv("PYROMIND_STORAGE_BASE_URL") or _default_storage_base_url()
        self.url = platform_portal_url(base, self.headers).rstrip("/")

    def _post(self, operation: str, **params: str) -> dict[str, Any]:
        try:
            response = httpx.post(
                f"{self.url}/{operation}",
                json=params,
                headers=self.headers,
                timeout=STORAGE_TIMEOUT_SECONDS,
            )
            if response.status_code in (401, 403):
                raise RuntimeCredentialUnavailableError(_LOGIN)
            response.raise_for_status()
            payload = response.json()
        except (httpx.RequestError, ValueError):
            raise _StorageResultUnknown("Storage 请求未完成，请重试。") from None
        except httpx.HTTPStatusError:
            raise RuntimeError("Storage 请求未完成，请重试。") from None
        if not isinstance(payload, dict):
            raise _StorageResultUnknown("Storage 返回格式异常。")
        data = payload.get("data")
        for part in (payload, data):
            if not isinstance(part, dict):
                continue
            if part.get("isLoggedIn") is False:
                raise RuntimeCredentialUnavailableError(_LOGIN)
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
        data = self._post("file_list", path=folder, search="")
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
        if parent != "/" and not self._lookup(parent):
            return None
        return self.entries(parent).get(path)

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
        protected = tuple(PurePosixPath(_canonical(p)) for p in protected_prefixes)
        item = self._lookup(path)
        if item is None:
            return None
        self._delete(PurePosixPath(path), item, protected)
        return None

    def _delete(
        self,
        path: PurePosixPath,
        item: dict[str, Any],
        protected: tuple[PurePosixPath, ...],
    ) -> None:
        if any(path.is_relative_to(p) for p in protected):
            return
        if _canonical(str(path)) != str(path):
            raise ValueError("Storage 删除路径不明确。")
        if any(p.is_relative_to(path) for p in protected):
            if item["type"].lower() != "folder":
                raise ValueError("受保护路径的父目录类型异常。")
            for child, entry in self.entries(str(path)).items():
                self._delete(PurePosixPath(child), entry, protected)
            return

        try:
            self._post("delete", path=str(path), type=item["type"])
        except _StorageResultUnknown:
            # Only reconcile ambiguous replies. Never repeat the delete or walk
            # a directory tree that the portal may still display after deletion.
            if str(path) in self.entries(str(path.parent)):
                raise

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
    if not request or not request.cookie or request.user_id != owner_user_id:
        raise RuntimeCredentialUnavailableError(_LOGIN)
    if request.x_cluster and request.x_cluster != cluster:
        raise PermissionError("会话集群不匹配。")
    return PlatformStorageDeleter(cluster, request.cookie)
