from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Never, Protocol
from uuid import UUID

from pyromind_sdk.client.base import PyroMindAPIError
from pyromind_sdk.client.models import (
    ResourceConfig,
    SandboxExecResponse,
    SandboxRequest,
    SandboxResponse,
    SandboxType,
    VolumeMount,
)
from pyromind_sdk.client.sandbox import SandboxClient

from pyromind_agent_server.echomind_projects import ProjectStore
from pyromind_agent_server.echomind_runtime_access import (
    platform_request_token,
    refresh_runtime_access,
)
from pyromind_agent_server.echomind_runtime_credentials import RuntimeCredentialStore
from pyromind_agent_server.echomind_snapshot_media import (
    MAX_SNAPSHOT_MEDIA_BYTES,
    SNAPSHOT_MEDIA_WORKER,
    SnapshotMediaFile,
)
from pyromind_agent_server.evaluation_storage import (
    REPORT_MAX_BYTES,
    build_evaluation_storage,
)
from pyromind_common.platform.evaluation_assets import COPY_EVALUATION_ASSETS
from pyromind_common.platform.sample_batch import (
    sample_batch_command,
    sampled_source_path,
)
from pyromind_common.tools.sandbox.definition import default_sandbox_image
from pyromind_common.tools.utils.platform_env import (
    platform_cluster_route,
    platform_cluster_target,
)
from pyromind_common.tools.utils.pyromind_api_client import (
    get_api_key,
    get_pyromind_api_client,
)
from pyromind_runtime.application.project_storage import ProjectStorageBindings
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.project_storage import (
    ProjectStorageBinding,
    StorageProxyConfig,
)
from pyromind_runtime.domain.storage_paths import (
    from_storage_api_path,
    to_storage_api_path,
)
from pyromind_runtime.infrastructure.file_project_storage import (
    FileProjectStorageBindingStore,
)
from pyromind_runtime.ports.project_storage import StorageBindingBlocked
from pyromind_runtime.ports.storage import (
    EvaluationStorage,
    EvaluationStorageMissingError,
    EvaluationStorageUnavailableError,
)


_PROBE_SCRIPT = """
import json, os, pathlib, sys
root, target, operation = sys.argv[1:]
try:
    mount = pathlib.Path(root)
    root = mount.resolve(strict=True)
    requested = root / pathlib.Path(target).relative_to(mount)
    target = requested.resolve(strict=False)
    if not root.is_dir() or not target.is_relative_to(root):
        result = {'error': 'outside_mount'}
    elif operation == 'write':
        if requested != target or target.is_dir():
            result = {'error': 'unsafe_write_target'}
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            result = {'ok': True}
    elif not target.exists():
        result = {'error': 'missing'}
    elif operation == 'mount':
        result = {'ok': target.is_dir()}
    elif operation == 'list':
        if not target.is_dir():
            result = {'error': 'not_directory'}
        else:
            names = []
            with os.scandir(target) as entries:
                for entry in entries:
                    names.append(entry.name)
                    if len(names) > 10000:
                        raise ValueError('listing limit')
            result = {'names': names}
    elif target.is_file():
        result = {'size': target.stat().st_size}
    else:
        result = {'error': 'not_file'}
except FileNotFoundError:
    result = {'error': 'missing'}
except Exception:
    result = {'error': 'unavailable'}
print(json.dumps(result))
"""


class SandboxStorageClient(Protocol):
    def get_sandbox(self, sandbox_id: str) -> SandboxResponse: ...

    def exec_command(
        self, sandbox_id: str, command: list[str], *, timeout: int
    ) -> SandboxExecResponse: ...

    def read_file(self, sandbox_id: str, path: str) -> bytes: ...

    def write_file(
        self, sandbox_id: str, path: str, source: bytes
    ) -> dict[str, Any]: ...


class _ScopedSandboxClient:
    def __init__(
        self, factory: Callable[[], AbstractContextManager[SandboxStorageClient]]
    ) -> None:
        self.factory = factory

    def get_sandbox(self, sandbox_id: str) -> SandboxResponse:
        with self.factory() as client:
            try:
                return client.get_sandbox(sandbox_id)
            except PyroMindAPIError as exc:
                if exc.status_code not in {None, 429, 502, 503, 504}:
                    raise
        with self.factory() as client:
            return client.get_sandbox(sandbox_id)

    def exec_command(
        self, sandbox_id: str, command: list[str], *, timeout: int
    ) -> SandboxExecResponse:
        with self.factory() as client:
            return client.exec_command(sandbox_id, command, timeout=timeout)

    def read_file(self, sandbox_id: str, path: str) -> bytes:
        with self.factory() as client:
            return client.read_file(sandbox_id, path)

    def write_file(self, sandbox_id: str, path: str, source: bytes) -> dict[str, Any]:
        with self.factory() as client:
            return client.write_file(sandbox_id, path, source)


def _require_sandbox(
    client: SandboxStorageClient,
    config: StorageProxyConfig,
    *,
    require_writable: bool = True,
) -> None:
    try:
        sandbox = client.get_sandbox(config.sandbox_id)
    except Exception:
        raise StorageBindingBlocked(
            "The bound Sandbox is unavailable in this Project cluster; "
            "check its existence and owner access."
        ) from None
    if sandbox.id != config.sandbox_id or sandbox.type != SandboxType.CUSTOM:
        raise StorageBindingBlocked(
            "Storage requires the explicitly bound CUSTOM Sandbox."
        )
    if sandbox.status.lower() != "running":
        raise StorageBindingBlocked(
            "The bound Storage Sandbox is not running. "
            "Restore it or explicitly bind another Sandbox."
        )
    mount = next(
        (
            item
            for item in sandbox.volume_mounts or []
            if item.mount_path.rstrip("/") == config.mount_root
        ),
        None,
    )
    if mount is None or mount.host_path.rstrip("/") != "/workspace":
        raise StorageBindingBlocked(
            "Sandbox must mount the owner's /workspace Storage."
        )
    if require_writable and mount.read_only:
        raise StorageBindingBlocked(
            "Sandbox must mount the owner's /workspace Storage read-write "
            "at the configured mount root."
        )


def _probe(
    client: SandboxStorageClient,
    config: StorageProxyConfig,
    path: str,
    operation: str,
) -> dict[str, Any]:
    try:
        response = client.exec_command(
            config.sandbox_id,
            ["python3", "-c", _PROBE_SCRIPT, config.mount_root, path, operation],
            timeout=20,
        )
        if response.returncode != 0 or len(response.output) > 2 * 1024 * 1024:
            raise ValueError("Invalid metadata response")
        data = json.loads(response.output)
        if not isinstance(data, dict):
            raise ValueError("Invalid metadata response")
    except Exception:
        raise EvaluationStorageUnavailableError(
            "Storage Sandbox metadata is unavailable; check owner access, "
            "Python and the server TLS trust configuration."
        ) from None
    if data.get("error") == "missing":
        raise EvaluationStorageMissingError("Storage object does not exist")
    if data.get("error"):
        raise EvaluationStorageUnavailableError(
            "Storage object is inaccessible or resolves outside the bound mount"
        )
    return data


class SandboxBindingVerifier:
    def __init__(
        self, cluster: str, client_factory: Callable[[], SandboxStorageClient]
    ) -> None:
        self.cluster = cluster
        self.client_factory = client_factory

    def verify(
        self, config: StorageProxyConfig, *, require_writable: bool = True
    ) -> None:
        client = self.client_factory()
        _require_sandbox(client, config, require_writable=require_writable)
        result = _probe(client, config, config.mount_root, "mount")
        if result.get("ok") is not True:
            raise StorageBindingBlocked("The configured Storage mount is unavailable")


class SandboxEvaluationStorage:
    def __init__(
        self,
        *,
        client: SandboxStorageClient,
        binding: ProjectStorageBinding,
        write_prefixes: tuple[str, ...] = (),
        write_paths: tuple[str, ...] = (),
        max_read_bytes: int = 8 * 1024 * 1024,
        on_unavailable: Callable[[str], None] | None = None,
        require_writable_mount: bool = True,
    ) -> None:
        self.client = client
        self.binding = binding
        self.write_prefixes = tuple(to_storage_api_path(p) for p in write_prefixes)
        self.write_paths = tuple(to_storage_api_path(p) for p in write_paths)
        self.max_read_bytes = max_read_bytes
        self.on_unavailable = on_unavailable
        self.require_writable_mount = require_writable_mount

    def with_write_prefixes(
        self, *prefixes: str, write_paths: tuple[str, ...] = ()
    ) -> SandboxEvaluationStorage:
        if not self.require_writable_mount:
            raise ValueError("A development Storage proxy is read-only")
        return SandboxEvaluationStorage(
            client=self.client,
            binding=self.binding,
            write_prefixes=(*self.write_prefixes, *prefixes),
            write_paths=(*self.write_paths, *write_paths),
            max_read_bytes=self.max_read_bytes,
            on_unavailable=self.on_unavailable,
            require_writable_mount=self.require_writable_mount,
        )

    def _path(self, path: str) -> str:
        return self.binding.config.mount_root + to_storage_api_path(path)

    def _check(self, path: str, operation: str) -> dict[str, Any]:
        try:
            _require_sandbox(
                self.client,
                self.binding.config,
                require_writable=self.require_writable_mount,
            )
            return _probe(self.client, self.binding.config, path, operation)
        except StorageBindingBlocked as exc:
            self._unavailable(str(exc))
        except EvaluationStorageUnavailableError as exc:
            self._unavailable(str(exc))

    def _unavailable(self, message: str) -> Never:
        if self.on_unavailable is not None:
            self.on_unavailable(message)
        raise EvaluationStorageUnavailableError(message)

    def read(self, path: str) -> bytes:
        mapped = self._path(path)
        metadata = self._check(mapped, "read")
        size = metadata.get("size")
        if type(size) is not int or not 0 <= size <= self.max_read_bytes:
            raise EvaluationStorageUnavailableError(
                "Storage object exceeds the read limit"
            )
        try:
            payload = self.client.read_file(self.binding.config.sandbox_id, mapped)
        except Exception:
            self._unavailable(
                "Storage Sandbox read failed; check owner access and status"
            )
        if len(payload) != size or len(payload) > self.max_read_bytes:
            raise EvaluationStorageUnavailableError(
                "Storage object changed while reading"
            )
        return payload

    def _write_path(self, path: str) -> str:
        storage_path = to_storage_api_path(path)
        if storage_path not in self.write_paths and not any(
            PurePosixPath(storage_path).is_relative_to(prefix)
            and storage_path != prefix
            for prefix in self.write_prefixes
        ):
            raise EvaluationStorageUnavailableError(
                "Storage writes are restricted to authorized Project artifacts"
            )
        return storage_path

    def materialize_sample_batch(
        self,
        *,
        source_path: str,
        output_root: str,
        offset: int,
        limit: int,
        train_fields: dict[str, str] | None = None,
    ) -> str:
        target = self._write_path(output_root)
        config = self.binding.config
        command = sample_batch_command(
            config.mount_root,
            to_storage_api_path(source_path),
            target,
            offset,
            limit,
            train_fields=train_fields,
        )
        try:
            _require_sandbox(self.client, config)
        except StorageBindingBlocked as exc:
            self._unavailable(str(exc))
        try:
            result = self.client.exec_command(config.sandbox_id, command, timeout=180)
            if result.returncode != 0 or len(result.output) > 8192:
                raise ValueError("Invalid sample batch response")
        except Exception as exc:
            raise EvaluationStorageUnavailableError("准备采集批次失败。") from exc
        return sampled_source_path(
            result.output, source_path=source_path, output_root=output_root
        )

    def copy_report_assets(self, files: dict[str, str]) -> set[str]:
        entries = [
            (source, to_storage_api_path(source), self._write_path(target))
            for source, target in files.items()
        ]
        copied: set[str] = set()
        for start in range(0, len(entries), 100):
            batch = {
                source: target for _, source, target in entries[start : start + 100]
            }
            try:
                _require_sandbox(self.client, self.binding.config)
            except StorageBindingBlocked as exc:
                self._unavailable(str(exc))
            try:
                response = self.client.exec_command(
                    self.binding.config.sandbox_id,
                    [
                        "python3",
                        "-c",
                        COPY_EVALUATION_ASSETS,
                        self.binding.config.mount_root,
                        json.dumps(batch),
                    ],
                    timeout=25,
                )
                if response.returncode != 0 or len(response.output) > 2 * 1024 * 1024:
                    continue
                names = json.loads(response.output)
                if isinstance(names, list):
                    copied.update(
                        name
                        for name in names
                        if isinstance(name, str) and name in batch
                    )
            except Exception:
                continue
        return {original for original, source, _ in entries if source in copied}

    def _snapshot_path(self, path: str) -> str:
        try:
            storage_path = to_storage_api_path(path)
        except (TypeError, ValueError):
            raise EvaluationStorageUnavailableError(
                "Invalid snapshot media path"
            ) from None
        parts = PurePosixPath(storage_path).parts
        if (
            len(parts) < 6
            or parts[1] != ".pyromind-agent"
            or parts[3] != "tracer-batches"
        ):
            raise EvaluationStorageUnavailableError(
                "Snapshot media must stay in authorized tracer-batches"
            )
        return self._write_path(storage_path)

    def _snapshot_media(
        self, operation: str, files: list[Any], *, directory: str | None = None
    ) -> Iterator[dict[str, Any]]:
        def execute(batch: list[Any]) -> dict[str, Any]:
            request: dict[str, Any] = {"operation": operation, "files": batch}
            if directory is not None:
                request["directory"] = directory
            encoded = json.dumps(request, ensure_ascii=False)
            if len(encoded.encode()) > 96 * 1024:
                raise EvaluationStorageUnavailableError(
                    "Snapshot media argument exceeds the limit"
                )
            try:
                _require_sandbox(
                    self.client,
                    self.binding.config,
                    require_writable=operation == "copy",
                )
                response = self.client.exec_command(
                    self.binding.config.sandbox_id,
                    [
                        "python3",
                        "-c",
                        SNAPSHOT_MEDIA_WORKER,
                        self.binding.config.mount_root,
                        encoded,
                        str(MAX_SNAPSHOT_MEDIA_BYTES),
                    ],
                    timeout=120,
                )
                if response.returncode != 0 or len(response.output) > 2 * 1024 * 1024:
                    raise ValueError
                result = json.loads(response.output)
                if (
                    not isinstance(result, dict)
                    or result.get("ok") is not True
                    or not isinstance(result.get("files"), dict)
                ):
                    raise ValueError
                return result["files"]
            except Exception:
                raise EvaluationStorageUnavailableError(
                    "Snapshot media copy or checksum verification failed"
                ) from None

        batch: list[Any] = []
        for item in files:
            candidate = [*batch, item]
            size = len(
                json.dumps(
                    {
                        "operation": operation,
                        "directory": directory,
                        "files": candidate,
                    },
                    ensure_ascii=False,
                ).encode()
            )
            if batch and (len(candidate) > 100 or size > 96 * 1024):
                yield execute(batch)
                batch = [item]
            else:
                batch = candidate
        if batch:
            yield execute(batch)

    def copy_snapshot_media(
        self, sources: list[str], directory: str
    ) -> dict[str, SnapshotMediaFile]:
        if not self.require_writable_mount:
            raise EvaluationStorageUnavailableError(
                "Read-only Storage cannot create media snapshots"
            )
        try:
            target = to_storage_api_path(directory).rstrip("/")
        except (TypeError, ValueError):
            raise EvaluationStorageUnavailableError(
                "Invalid snapshot media directory"
            ) from None
        self._snapshot_path(target + "/.snapshot-media")
        if not any(
            PurePosixPath(target).is_relative_to(prefix)
            for prefix in self.write_prefixes
        ):
            raise EvaluationStorageUnavailableError(
                "Snapshot media requires an authorized destination directory"
            )
        try:
            entries = {source: to_storage_api_path(source) for source in sources}
        except (TypeError, ValueError):
            raise EvaluationStorageUnavailableError(
                "Invalid snapshot media source"
            ) from None
        copied: dict[str, Any] = {}
        for result in self._snapshot_media(
            "copy", list(dict.fromkeys(entries.values())), directory=target
        ):
            copied.update(result)
        if set(copied) != set(entries.values()):
            raise EvaluationStorageUnavailableError(
                "Snapshot media response omitted a source"
            )
        files: dict[str, SnapshotMediaFile] = {}
        for original, source in entries.items():
            record = copied[source]
            checksum = record.get("sha256") if isinstance(record, dict) else None
            size = record.get("size") if isinstance(record, dict) else None
            if (
                not isinstance(checksum, str)
                or re.fullmatch(r"[0-9a-f]{64}", checksum) is None
                or type(size) is not int
                or not 0 < size <= MAX_SNAPSHOT_MEDIA_BYTES
            ):
                raise EvaluationStorageUnavailableError(
                    "Invalid snapshot media checksum response"
                )
            path = f"{target}/{checksum}{PurePosixPath(source).suffix.lower()}"
            if record.get("path") != path:
                raise EvaluationStorageUnavailableError(
                    "Snapshot media response changed the destination"
                )
            self._snapshot_path(path)
            files[original] = {
                "path": from_storage_api_path(path),
                "sha256": checksum,
                "size": size,
            }
        return files

    def verify_snapshot_media(self, files: list[dict]) -> None:
        records = []
        for item in files:
            checksum, size = item.get("sha256"), item.get("size")
            if (
                not isinstance(item.get("path"), str)
                or not isinstance(checksum, str)
                or re.fullmatch(r"[0-9a-f]{64}", checksum) is None
                or type(size) is not int
                or not 0 < size <= MAX_SNAPSHOT_MEDIA_BYTES
            ):
                raise EvaluationStorageUnavailableError(
                    "Invalid snapshot media manifest"
                )
            records.append(
                {
                    "path": self._snapshot_path(item["path"]),
                    "sha256": checksum,
                    "size": size,
                }
            )
        for result in self._snapshot_media("verify", records):
            if result:
                raise EvaluationStorageUnavailableError(
                    "Invalid snapshot media verification response"
                )

    def write(self, path: str, payload: bytes) -> None:
        self._write_path(path)
        if len(payload) > self.max_read_bytes:
            raise EvaluationStorageUnavailableError(
                "Storage payload exceeds the write limit"
            )
        mapped = self._path(path)
        self._check(mapped, "write")
        try:
            result = self.client.write_file(
                self.binding.config.sandbox_id, mapped, payload
            )
        except Exception:
            result = None

        # The platform can write the file before its upload response fails.
        try:
            stored = self.read(path)
        except EvaluationStorageMissingError:
            stored = None
        if stored == payload:
            return
        if result is None:
            self._unavailable("Storage Sandbox write failed; its result is unconfirmed")
        if result.get("path") != mapped or result.get("size") != len(payload):
            raise EvaluationStorageUnavailableError(
                "Storage write acknowledgment is invalid"
            )
        raise EvaluationStorageUnavailableError("Storage write verification failed")

    def list(self, prefix: str) -> set[str]:
        result = self._check(self._path(prefix), "list")
        names = result.get("names")
        if not isinstance(names, list) or any(
            not isinstance(name, str)
            or name in {"", ".", ".."}
            or "/" in name
            or "\\" in name
            for name in names
        ):
            raise EvaluationStorageUnavailableError(
                "Storage directory listing is invalid"
            )
        return set(names)


class _ProjectSandboxProvisioner:
    def __init__(
        self,
        cluster: str,
        client: Callable[[], AbstractContextManager[SandboxClient]],
    ) -> None:
        self.cluster = cluster
        self.client = client

    def create_or_find(self, project_id: str) -> StorageProxyConfig:
        name = f"echomind-storage-{UUID(project_id).hex}"
        try:
            with self.client() as client:
                # A create request can succeed before its response reaches us.
                existing = [
                    box
                    for box in client.list()
                    if box.type == SandboxType.CUSTOM and box.name == name
                ]
                if len(existing) > 1:
                    raise StorageBindingBlocked(
                        "发现多个同名项目沙箱，请在后台 Storage 访问中明确绑定。"
                    )
                box = (
                    existing[0]
                    if existing
                    else client.create(
                        SandboxRequest(
                            name=name,
                            sandbox_type=SandboxType.CUSTOM,
                            image=default_sandbox_image(self.cluster),
                            resources=ResourceConfig(cpu="4", memory="8Gi"),
                            volume_mounts=[
                                VolumeMount(
                                    host_path="/workspace",
                                    mount_path="/workspace",
                                    read_only=False,
                                )
                            ],
                        )
                    )
                )
                return StorageProxyConfig(sandbox_id=box.id)
        except StorageBindingBlocked:
            raise
        except Exception as exc:
            code = exc.status_code if isinstance(exc, PyroMindAPIError) else None
            reason = f" (HTTP {code})" if code else ""
            raise StorageBindingBlocked(
                f"无法确认项目 Storage 沙箱是否创建成功{reason}，"
                "请检查登录状态、镜像和 CPU 配额后继续本次采集。"
            ) from None

    def wait_until_running(self, config: StorageProxyConfig) -> None:
        try:
            with self.client() as client:
                if client.wait_for_sandbox_status(
                    config.sandbox_id, target_status="running", timeout=600
                ):
                    return
        except Exception:
            pass
        raise StorageBindingBlocked(
            f"项目 Storage 沙箱 {config.sandbox_id} 尚未就绪，"
            "请检查实例状态后继续本次采集。"
        )


def build_project_storage_bindings(
    *,
    projects_root: Path | str,
    project_id: str,
    context: RequestContext,
    credential_store: RuntimeCredentialStore | None,
) -> ProjectStorageBindings:
    projects = ProjectStore(Path(projects_root))
    project = projects.load(project_id, owner_user_id=context.user_id)
    if context.x_cluster:
        projects.require_cluster(project, context.x_cluster)
    if not project.project.cluster:
        raise ValueError("Select the Project cluster before binding Storage")
    route = platform_cluster_route(project.project.cluster)

    @contextmanager
    def sdk_client() -> Iterator[SandboxClient]:
        refresh_runtime_access(credential_store, project, context)
        key = (
            credential_store.load(context.user_id, route) if credential_store else None
        )
        env, _ = platform_cluster_target(route)
        if not key:
            token = platform_request_token(context)
            if not token:
                raise StorageBindingBlocked(
                    "Current owner platform credentials are required"
                )
            headers = {
                name: value
                for name, value in (
                    ("cookie", context.cookie),
                    ("authorization", context.authorization),
                    ("x-cluster", route),
                )
                if value
            }
            key = get_api_key(env, token, headers, timeout=5)
        with get_pyromind_api_client(
            env=env, cluster=route, api_key=key, max_retries=0
        ) as client:
            yield client.sandboxes

    def client_factory() -> SandboxStorageClient:
        return _ScopedSandboxClient(sdk_client)

    def verifier_factory(requested_project: str, owner: str) -> SandboxBindingVerifier:
        if UUID(requested_project) != UUID(project_id) or owner != context.user_id:
            raise PermissionError("Storage binding context belongs to another Project")
        return SandboxBindingVerifier(route, client_factory)

    return ProjectStorageBindings(
        FileProjectStorageBindingStore(projects_root),
        verifier_factory,
        _ProjectSandboxProvisioner(route, sdk_client),
    )


def build_bound_evaluation_storage(
    *,
    projects_root: Path | str,
    project_id: str,
    context: RequestContext,
    credential_store: RuntimeCredentialStore | None,
    max_read_bytes: int = 8 * 1024 * 1024,
    write_prefixes: tuple[str, ...] = (),
    acquisition_simulation_id: str | None = None,
    development_proxy: StorageProxyConfig | None = None,
    provision_if_missing: bool = False,
) -> EvaluationStorage | None:
    if provision_if_missing and not acquisition_simulation_id:
        raise ValueError("Only a collection may provision Storage")
    if write_prefixes or acquisition_simulation_id is not None:
        project = ProjectStore(Path(projects_root)).load(
            project_id, owner_user_id=context.user_id
        )
        conversation = UUID(project.project.conversation_id).hex
        allowed = PurePosixPath(f"/.pyromind-agent/{conversation}/project-batches")
        if any(
            not PurePosixPath(to_storage_api_path(prefix)).is_relative_to(allowed)
            for prefix in write_prefixes
        ):
            raise ValueError(
                "Storage write prefix must belong to this Project's batches"
            )
        if acquisition_simulation_id is not None:
            simulation = UUID(acquisition_simulation_id)
            write_prefixes = (
                *write_prefixes,
                f"/.pyromind-agent/{conversation}/tracer-batches/{simulation}",
            )
    service = build_project_storage_bindings(
        projects_root=projects_root,
        project_id=project_id,
        context=context,
        credential_store=credential_store,
    )
    if not provision_if_missing and service.get(project_id, context.user_id) is None:
        if development_proxy is None:
            return None
        if write_prefixes:
            raise ValueError("A development Storage proxy is read-only.")
        verifier = service.verifier_factory(project_id, context.user_id)
        assert isinstance(verifier, SandboxBindingVerifier)
        try:
            verifier.verify(development_proxy, require_writable=False)
        except StorageBindingBlocked as exc:
            raise EvaluationStorageUnavailableError(str(exc)) from exc
        return SandboxEvaluationStorage(
            client=verifier.client_factory(),
            binding=ProjectStorageBinding(
                project_id=project_id,
                owner_user_id=context.user_id,
                cluster=verifier.cluster,
                config=development_proxy,
                status="ready",
                last_checked_at=datetime.now(UTC),
            ),
            max_read_bytes=max_read_bytes,
            require_writable_mount=False,
        )
    try:
        binding = service.refresh(
            project_id, context.user_id, provision_if_missing=provision_if_missing
        )
    except StorageBindingBlocked as exc:
        raise EvaluationStorageUnavailableError(str(exc)) from exc
    except BlockingIOError as exc:
        raise EvaluationStorageUnavailableError(
            "后台 Storage 正在准备，请稍后继续本次采集。"
        ) from exc
    if binding.status != "ready":
        raise EvaluationStorageUnavailableError(
            binding.last_error or "Project Storage binding is not ready."
        )
    verifier = service.verifier_factory(project_id, context.user_id)
    assert isinstance(verifier, SandboxBindingVerifier)

    def mark_blocked(message: str) -> None:
        with service.store.lease(project_id):
            current = service.get(project_id, context.user_id)
            if current is not None and current.config == binding.config:
                service.store.save(
                    current.model_copy(
                        update={
                            "status": "blocked",
                            "last_error": message,
                            "last_checked_at": datetime.now(UTC),
                        }
                    )
                )

    return SandboxEvaluationStorage(
        client=verifier.client_factory(),
        binding=binding,
        write_prefixes=write_prefixes,
        max_read_bytes=max_read_bytes,
        on_unavailable=mark_blocked,
    )


def build_acquisition_storage(
    *,
    projects_root: Path | str,
    project_id: str,
    simulation_id: str,
    context: RequestContext,
    credential_store: RuntimeCredentialStore | None,
    provision_if_missing: bool = False,
) -> EvaluationStorage:
    storage = build_bound_evaluation_storage(
        projects_root=projects_root,
        project_id=project_id,
        acquisition_simulation_id=simulation_id,
        provision_if_missing=provision_if_missing,
        context=context,
        credential_store=credential_store,
        max_read_bytes=REPORT_MAX_BYTES,
    )
    return storage if storage is not None else build_evaluation_storage(context)
