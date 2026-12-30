from __future__ import annotations

import asyncio
import fcntl
import hashlib
import hmac
import json
import os
import threading
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime
from functools import lru_cache
from pathlib import Path

from pydantic import Field, TypeAdapter, ValidationError, model_serializer

from pyromind_runtime.application.snapshot_projector import (
    SnapshotProjector,
    context_sample,
    run_timing,
)
from pyromind_runtime.domain.base import ContractModel
from pyromind_runtime.domain.capabilities import HarnessCapabilities
from pyromind_runtime.domain.commands import (
    CommandReceipt,
    InputResponseCommand,
    ProductCommand,
)
from pyromind_runtime.domain.evaluation import EvaluationCommitState
from pyromind_runtime.domain.events import ProductEvent, WorkflowRunState
from pyromind_runtime.domain.experiment_plans import PlanOwner
from pyromind_runtime.domain.pipeline import PipelineRun
from pyromind_runtime.domain.preparation import (
    BaselineReportReceipt,
    PreparationPolicy,
    ProjectReportLayouts,
)
from pyromind_runtime.domain.recovery import TurnRecovery
from pyromind_runtime.domain.session_policy import SessionPolicy
from pyromind_runtime.domain.snapshot import (
    CONTEXT_HISTORY_LIMIT,
    ContextSample,
    ConversationSnapshot,
    RunTiming,
)
from pyromind_runtime.domain.task_correlation import (
    ProjectTaskReference,
    SignedTaskReference,
    TaskCorrelation,
    parse_task_correlation,
    task_correlation_reference_signature,
)
from pyromind_runtime.domain.user_input import UserInputResolution
from pyromind_runtime.domain.workflow_execution import WorkflowExecutionRequest


@lru_cache(maxsize=32)
def _legacy_context_history(
    path: Path, inode: int, conversation_id: str, through_seq: int
) -> tuple[ContextSample, ...]:
    # Pre-series snapshots stored the latest measurement only. Cache just the
    # numeric projection of an immutable prefix and never rewrite on a read.
    points: deque[ContextSample] = deque(maxlen=CONTEXT_HISTORY_LIMIT)
    with path.open("rb") as stream:
        if os.fstat(stream.fileno()).st_ino != inode:
            return ()
        for seq, line in enumerate(stream, 1):
            if seq > through_seq:
                break
            if b'"context_usage"' not in line or not line.endswith(b"\n"):
                continue
            event = ProductEvent.model_validate_json(line)
            if event.conversation_id != conversation_id or event.seq != seq:
                return ()
            if sample := context_sample(event):
                points.append(sample)
    return tuple(points)


@lru_cache(maxsize=32)
def _legacy_run_times(
    path: Path, inode: int, conversation_id: str, runs: frozenset[str]
) -> dict[str, RunTiming]:
    # Cache only closed runs. Never retain prompts or scan the log on every refresh.
    result: dict[str, RunTiming] = {}
    with path.open("rb") as stream:
        if os.fstat(stream.fileno()).st_ino != inode:
            return {}
        for line in stream:
            if b'"status.changed"' not in line or not line.endswith(b"\n"):
                continue
            event = ProductEvent.model_validate_json(line)
            if (
                event.conversation_id == conversation_id
                and event.type == "status.changed"
                and event.run_id
                and event.run_id in runs
            ):
                timing = run_timing(result.get(event.run_id), event)
                if timing:
                    result[event.run_id] = timing
    return {k: v for k, v in result.items() if v.completed_at}


@lru_cache(maxsize=32)
def _legacy_operation_times(
    path: Path, inode: int, conversation_id: str, sequences: tuple[int, ...]
) -> dict[int, tuple[str, str, datetime]]:
    # Only immutable prefixes of the append-only log are cached. Never retain
    # arguments, output, or other event data when opening an old conversation.
    wanted = set(sequences)
    times = {}
    with path.open("rb") as stream:
        if os.fstat(stream.fileno()).st_ino != inode:
            return {}
        for seq, line in enumerate(stream, 1):
            if seq not in wanted:
                continue
            event = ProductEvent.model_validate_json(line)
            if event.seq != seq or event.conversation_id != conversation_id:
                return {}
            key = event.payload.get("operation_id")
            if isinstance(key, str):
                times[seq] = (key, event.type, event.occurred_at)
            wanted.remove(seq)
            if not wanted:
                break
    return times


_DIR_MODE = 0o700
_FILE_MODE = 0o600
_TASK_CORRELATION_REFERENCE_DIR = ".task-correlation-references"

# Appending an event only needs the trailing window of the log: the tail doubles
# as the idempotency guard for redelivered records. Anything longer is read
# forwards instead, which stays reserved for recovery rather than the hot path.
# 1024 records is roughly six minutes of streaming traffic, far wider than the
# redelivery window a reconnect can produce, since reconnects resync via
# ``history.synced`` rather than replaying deltas through the append path.
_TAIL_WINDOW = 1024
_TAIL_CHUNK_BYTES = 65536


class ProductStoreError(RuntimeError):
    pass


class ProductStoreCorruptionError(ProductStoreError):
    pass


class CommandConflictError(ProductStoreError):
    pass


LEGACY_HARNESS_ID = "openhands"


class _LegacyPreparationPolicy(PreparationPolicy):
    """Keep this retired flag on disk without exposing it in the API."""

    require_baseline_analysis: bool = Field(strict=True)


class _Metadata(ContractModel):
    preparation_policy: _LegacyPreparationPolicy | PreparationPolicy | None = None
    delegated_roles: tuple[str, ...] | None = None
    configuration_version: int = 0
    conversation_id: str
    user_id: str
    x_cluster: str | None = None
    harness_id: str = Field(default=LEGACY_HARNESS_ID, min_length=1)
    profile_id: str | None = None
    tool_allowlist: tuple[str, ...] | None = None
    skill_allowlist: tuple[str, ...] | None = None
    development_tool_allowlist: tuple[str, ...] | None = None
    development_skill_allowlist: tuple[str, ...] | None = None
    development_product_instructions: str | None = None
    development_prompt_active: bool = False
    command_allowlist: tuple[str, ...] | None = None
    capabilities: HarnessCapabilities
    last_sequence: int = Field(default=0, ge=0)
    workspace_archived: bool = Field(default=False, exclude_if=lambda value: not value)

    def current_preparation_policy(self) -> PreparationPolicy | None:
        policy = self.preparation_policy
        if isinstance(policy, _LegacyPreparationPolicy):
            return PreparationPolicy.model_validate(
                policy.model_dump(exclude={"require_baseline_analysis"})
            )
        return policy

    def development_policy(self) -> SessionPolicy:
        return SessionPolicy(
            product_instructions=self.development_product_instructions,
            tool_allowlist=self.development_tool_allowlist
            if self.development_tool_allowlist is not None
            else self.tool_allowlist,
            skill_allowlist=self.development_skill_allowlist
            if self.development_skill_allowlist is not None
            else self.skill_allowlist,
        )


class CommandIntent(ContractModel):
    """Recoverable description of a claimed command.

    The intent carries the minimum needed to reconcile input-response receipts
    after a crash.
    """

    type: str = Field(min_length=1)
    request_id: str | None = None


class _BusinessAttempt(ContractModel):
    task_id: str = Field(min_length=1)
    attempt: int = Field(ge=1)


class _StoredCommand(ContractModel):
    command_id: str
    fingerprint: str
    receipt: CommandReceipt
    intent: CommandIntent | None = None
    business_attempt: _BusinessAttempt | None = None

    @model_serializer(mode="wrap")
    def _omit_empty_intent(self, handler):
        data = handler(self)
        if self.intent is None:
            data.pop("intent", None)
        if self.business_attempt is None:
            data.pop("business_attempt", None)
        return data


class FileProductStore:
    """Conversation-owned ProductEvent store under ``<conversation>/product``."""

    def read_execution_evidence(self, digest: str) -> bytes:
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise FileNotFoundError("Invalid evidence digest")
        directory = self.conversation_dir / ".observability"
        path = directory / f"{digest}.json"
        if directory.is_symlink() or path.is_symlink():
            raise FileNotFoundError("Evidence must not be a symlink")
        with path.open("rb") as stream:
            data = stream.read(2 * 1024 * 1024 + 1)
        if len(data) > 2 * 1024 * 1024 or hashlib.sha256(data).hexdigest() != digest:
            raise FileNotFoundError("Evidence content does not match digest")
        return data

    def __init__(
        self,
        conversation_dir: Path | str,
        *,
        on_workflow_receipt: Callable[
            [FileProductStore, WorkflowExecutionRequest], None
        ]
        | None = None,
    ) -> None:
        self._on_workflow_receipt = on_workflow_receipt
        self.conversation_dir = Path(conversation_dir)
        self.directory = self.conversation_dir / "product"
        self.metadata_path = self.directory / "meta.json"
        self.events_path = self.directory / "events.jsonl"
        self.snapshot_path = self.directory / "snapshot.json"
        self.commands_path = self.directory / "commands.jsonl"
        self.lock_path = self.directory / ".lock"
        self._thread_lock = threading.RLock()
        self._lock_depth = threading.local()
        self._projector = SnapshotProjector()
        self._append_stamp: tuple[int, ...] | None = None
        self._recent_ids: deque[tuple[str, tuple[str, str] | None]] = deque(
            maxlen=_TAIL_WINDOW
        )

    @asynccontextmanager
    async def lock_chat_creation(self):
        fd = os.open(
            self.directory / ".chat-creation.lock", os.O_CREAT | os.O_WRONLY, _FILE_MODE
        )
        try:
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    await asyncio.sleep(0.05)
            yield
        finally:
            os.close(fd)

    def create(
        self,
        snapshot: ConversationSnapshot,
        *,
        user_id: str,
        harness_id: str = "pi",
        profile_id: str | None = None,
        tool_allowlist: tuple[str, ...] | None = None,
        skill_allowlist: tuple[str, ...] | None = None,
        development_tool_allowlist: tuple[str, ...] | None = None,
        development_skill_allowlist: tuple[str, ...] | None = None,
        development_product_instructions: str | None = None,
        command_allowlist: tuple[str, ...] | None = None,
        preparation_policy: PreparationPolicy | None = None,
        delegated_roles: tuple[str, ...] | None = None,
    ) -> None:
        if not self.conversation_dir.is_dir():
            raise ProductStoreError("conversation directory does not exist")
        try:
            self.directory.mkdir(mode=_DIR_MODE)
        except FileExistsError:
            metadata = self._load_metadata()
            if metadata.conversation_id != snapshot.conversation_id:
                raise ProductStoreCorruptionError(
                    "product store belongs to another conversation"
                )
            if metadata.user_id != user_id or metadata.profile_id != profile_id:
                raise PermissionError("conversation does not belong to current user")
            return
        metadata = _Metadata(
            conversation_id=snapshot.conversation_id,
            user_id=user_id,
            harness_id=harness_id,
            profile_id=profile_id,
            tool_allowlist=tool_allowlist,
            skill_allowlist=skill_allowlist,
            development_tool_allowlist=development_tool_allowlist,
            development_skill_allowlist=development_skill_allowlist,
            development_product_instructions=development_product_instructions,
            command_allowlist=command_allowlist,
            preparation_policy=preparation_policy,
            delegated_roles=delegated_roles,
            capabilities=snapshot.capabilities,
        )
        try:
            self._atomic_write(self.metadata_path, metadata.model_dump_json())
            self._atomic_write(self.snapshot_path, snapshot.model_dump_json())
            self._create_log(self.events_path)
            self._create_log(self.commands_path)
        except Exception:
            for path in (
                self.metadata_path,
                self.snapshot_path,
                self.events_path,
                self.commands_path,
                self.lock_path,
            ):
                path.unlink(missing_ok=True)
            self.directory.rmdir()
            raise

    def authorize(
        self,
        user_id: str,
        profile_id: str | None = None,
        *,
        include_archived: bool = False,
    ) -> None:
        metadata = self._load_metadata()
        if (
            metadata.user_id != user_id
            or metadata.profile_id != profile_id
            or (metadata.workspace_archived and not include_archived)
        ):
            raise PermissionError("conversation does not belong to current user")

    def is_workspace_archived(self, *, owner_user_id: str | None = None) -> bool:
        metadata = self._load_metadata()
        return metadata.workspace_archived and (
            owner_user_id is None or metadata.user_id == owner_user_id
        )

    def archive_workspace(
        self,
        user_id: str,
        profile_id: str,
        *,
        expected_sequence: int,
        expected_command_bytes: int,
    ) -> bool:
        with self._lock():
            self.authorize(user_id, profile_id, include_archived=True)
            metadata = self._load_metadata()
            if metadata.workspace_archived:
                return True
            if (
                metadata.last_sequence != expected_sequence
                or self.commands_path.stat().st_size != expected_command_bytes
            ):
                return False
            archived = metadata.model_copy(update={"workspace_archived": True})
            self._atomic_write(self.metadata_path, archived.model_dump_json())
            return True

    def plan_owner(self) -> PlanOwner:
        metadata = self._load_metadata()
        return PlanOwner(
            user_id=metadata.user_id,
            conversation_id=metadata.conversation_id,
            profile_id=metadata.profile_id,
        )

    def issue_task_correlation(self, correlation: TaskCorrelation) -> TaskCorrelation:
        metadata = self._load_metadata()
        if correlation.conversation_id != metadata.conversation_id:
            raise PermissionError("task correlation belongs to another conversation")
        key_path = self._task_correlation_key_path()
        with self._lock():
            key_path.parent.mkdir(mode=_DIR_MODE, exist_ok=True)
            if not key_path.exists():
                self._atomic_write(key_path, os.urandom(32).hex())
            signature = self._task_signature(correlation, key_path.read_text())
            # Task kinds share one context. Publish it before an early SDK callback.
            path = self.directory / "task-correlations" / correlation.context_id()
            if not path.exists():
                path.parent.mkdir(mode=_DIR_MODE, exist_ok=True)
                self._atomic_write(path, correlation.context_json())
        return correlation.model_copy(update={"signature": signature})

    def issued_evaluation_address(self, run_id: str, cluster: str) -> str | None:
        """Find an issued evaluation address without creating one."""
        context = TaskCorrelation(
            conversation_id=self._load_metadata().conversation_id,
            task_kind="evaluation",
            origin_run_id=run_id,
            cluster=cluster,
        )
        path = self.directory / "task-correlations" / context.context_id()
        try:
            if json.loads(path.read_bytes()) != json.loads(context.context_json()):
                return None
            key = self._task_correlation_key_path().read_text()
        except FileNotFoundError:
            return None
        return context.model_copy(
            update={"signature": self._task_signature(context, key)}
        ).to_out_id()

    def training_out_ids(
        self, execution: ProjectTaskReference, cluster: str
    ) -> tuple[str, ...]:
        return self.execution_out_ids(execution, cluster, "workflow_run")

    def execution_out_ids(
        self, execution: ProjectTaskReference, cluster: str, task_kind: str
    ) -> tuple[str, ...]:
        """Each issuing turn has its own signed address for the same attempt."""
        key = None
        conversation_id = self._load_metadata().conversation_id
        addresses = []
        for path in (self.directory / "task-correlations").glob("*"):
            if len(path.name) != 32:
                continue
            data = json.loads(path.read_bytes())
            if data.get("execution") != execution.model_dump():
                continue
            correlation = TaskCorrelation.model_validate(
                {**data, "task_kind": task_kind}
            )
            if (
                correlation.conversation_id != conversation_id
                or correlation.cluster != cluster
                or correlation.context_id() != path.name
            ):
                raise ValueError("Invalid Studio execution context")
            if key is None:
                key = self._task_correlation_key_path().read_text()
            signature = self._task_signature(correlation, key)
            addresses.append(
                correlation.model_copy(update={"signature": signature}).to_out_id()
            )
        return tuple(sorted(addresses))

    def issue_task_out_id(self, correlation: TaskCorrelation) -> str:
        return self.issue_task_correlation(correlation).to_out_id()

    @staticmethod
    def _read_task_address(
        conversation_root: Path, out_id: object
    ) -> SignedTaskReference | TaskCorrelation | None:
        signature = task_correlation_reference_signature(out_id)
        if signature is None:
            return parse_task_correlation(out_id)
        path = conversation_root / _TASK_CORRELATION_REFERENCE_DIR / signature
        try:
            address = parse_task_correlation(path.read_text())
        except (FileNotFoundError, UnicodeError):
            return None
        if isinstance(address, TaskCorrelation) and address.signature == signature:
            return address
        return None

    @classmethod
    def resolve_task_out_id(
        cls, conversation_root: Path, out_id: object
    ) -> TaskCorrelation | None:
        address = cls._read_task_address(conversation_root, out_id)
        if address is None or address.signature is None:
            return address
        store = cls(conversation_root / address.conversation_id)
        if not store.metadata_path.is_file():
            return None
        try:
            return store.resolve_task_correlation(address)
        except ValueError:
            return None

    def resolve_task_correlation(self, out_id: object) -> TaskCorrelation:
        reference = (
            out_id
            if isinstance(out_id, SignedTaskReference | TaskCorrelation)
            else self._read_task_address(self.conversation_dir.parent, out_id)
        )
        if isinstance(reference, TaskCorrelation):
            if self.verify_task_correlation(reference):
                return reference
            raise ValueError("Invalid Studio task signature")
        if reference is None:
            raise ValueError("Expected a signed Studio task reference")
        path = self.directory / "task-correlations" / reference.ref
        try:
            context = json.loads(path.read_bytes())
        except FileNotFoundError:
            raise ValueError("Unknown Studio task reference") from None
        if not isinstance(context, dict):
            raise ValueError("Invalid Studio task context")
        correlation = TaskCorrelation.model_validate(
            {
                **context,
                "task_kind": reference.task_kind,
                "signature": reference.signature,
            }
        )
        if (
            correlation.conversation_id != reference.conversation_id
            or correlation.context_id() != reference.ref
            or not self.verify_task_correlation(correlation)
        ):
            raise ValueError("Invalid Studio task reference")
        return correlation

    def verify_task_correlation(self, correlation: TaskCorrelation) -> bool:
        if correlation.signature is None:
            return False
        key_path = self._task_correlation_key_path()
        if not key_path.is_file():
            return False
        expected = self._task_signature(correlation, key_path.read_text())
        return hmac.compare_digest(correlation.signature, expected)

    def _task_correlation_key_path(self) -> Path:
        identity = hashlib.sha256(
            self._load_metadata().conversation_id.encode()
        ).hexdigest()
        return self.conversation_dir.parent / ".task-correlation-keys" / identity

    def _task_signature(self, correlation: TaskCorrelation, key: str) -> str:
        metadata = self._load_metadata()
        payload = json.dumps(
            {
                "user_id": metadata.user_id,
                "profile_id": metadata.profile_id,
                "correlation": correlation.model_dump(
                    mode="json", exclude={"signature"}, exclude_none=True
                ),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hmac.new(
            bytes.fromhex(key), payload.encode(), hashlib.sha256
        ).hexdigest()

    def permits_tool(self, name: str) -> bool:
        allowed = self._load_metadata().tool_allowlist
        return allowed is not None and name in allowed

    def owner_id(self) -> str:
        return self._load_metadata().user_id

    def execution_notice_cursor(self, baseline: int) -> int:
        path = self.directory / "execution-notice-cursor"
        with self._lock():
            if path.is_file():
                return int(path.read_text())
            self._atomic_write(path, str(baseline))
            return baseline

    def save_execution_notice_cursor(self, seq: int) -> None:
        path = self.directory / "execution-notice-cursor"
        with self._lock():
            current = int(path.read_text()) if path.is_file() else 0
            if seq > current:
                self._atomic_write(path, str(seq))

    def needs_development_policy(self) -> bool:
        metadata = self._load_metadata()
        target = metadata.development_policy()
        return (
            target.tool_allowlist != metadata.tool_allowlist
            or target.skill_allowlist != metadata.skill_allowlist
            or (
                target.product_instructions is not None
                and not metadata.development_prompt_active
            )
        )

    def development_policy(self) -> SessionPolicy:
        return self._load_metadata().development_policy()

    def activate_development_policy(self) -> SessionPolicy:
        with self._lock():
            metadata = self._load_metadata()
            policy = metadata.development_policy()
            updated = metadata.model_copy(
                update={
                    "tool_allowlist": policy.tool_allowlist,
                    "skill_allowlist": policy.skill_allowlist,
                    "development_prompt_active": policy.product_instructions
                    is not None,
                }
            )
            if updated != metadata:
                self._atomic_write(self.metadata_path, updated.model_dump_json())

            return policy

    def access_policy(self) -> dict:
        metadata = self._load_metadata()
        return {
            "preparation_policy": metadata.current_preparation_policy(),
            "delegated_roles": metadata.delegated_roles,
            "profile_id": metadata.profile_id,
            "tool_allowlist": metadata.tool_allowlist,
            "skill_allowlist": metadata.skill_allowlist,
            "command_allowlist": metadata.command_allowlist,
        }

    def preparation_policy(self) -> PreparationPolicy | None:
        return self._load_metadata().current_preparation_policy()

    def configuration_version(self) -> int:
        return self._load_metadata().configuration_version

    def apply_configuration(self, policy: SessionPolicy) -> None:
        with self._lock():
            metadata = self._load_metadata()
            development_prompt = policy.development_product_instructions
            updated = metadata.model_copy(
                update={
                    "configuration_version": policy.configuration_version,
                    "preparation_policy": policy.preparation_policy
                    or metadata.preparation_policy,
                    "delegated_roles": tuple(
                        role["name"] for role in policy.delegated_roles
                    )
                    if policy.delegated_roles is not None
                    else metadata.delegated_roles,
                    "tool_allowlist": policy.tool_allowlist,
                    "skill_allowlist": policy.skill_allowlist,
                    "command_allowlist": policy.command_allowlist,
                    "development_tool_allowlist": policy.development_tool_allowlist,
                    "development_skill_allowlist": policy.development_skill_allowlist,
                    "development_product_instructions": development_prompt,
                    "development_prompt_active": policy.product_instructions is not None
                    and policy.product_instructions == development_prompt,
                }
            )
            self._atomic_write(self.metadata_path, updated.model_dump_json())

    def require_command(self, command_type: str) -> None:
        allowed = self._load_metadata().command_allowlist
        if allowed is not None and command_type not in allowed:
            raise PermissionError("command is not enabled for this conversation")

    def load_x_cluster(self) -> str | None:
        return self._load_metadata().x_cluster

    def save_x_cluster(self, x_cluster: str | None) -> None:
        if not x_cluster or not x_cluster.strip() or self.load_x_cluster() == x_cluster:
            return
        with self._lock():
            metadata = self._load_metadata()
            if metadata.x_cluster == x_cluster:
                return
            metadata = metadata.model_copy(update={"x_cluster": x_cluster})
            self._atomic_write(self.metadata_path, metadata.model_dump_json())

    def assign_profile_id_if_missing(self, *, user_id: str, profile_id: str) -> bool:
        metadata = self._load_metadata()
        if metadata.profile_id is not None:
            return metadata.user_id == user_id and metadata.profile_id == profile_id
        with self._lock():
            metadata = self._load_metadata()
            if metadata.user_id != user_id:
                return False
            if metadata.profile_id == profile_id:
                return True
            if metadata.profile_id is not None:
                return False
            metadata = metadata.model_copy(update={"profile_id": profile_id})
            self._atomic_write(self.metadata_path, metadata.model_dump_json())
            return True

    def load_workflow_execution_requests(self) -> dict[str, WorkflowExecutionRequest]:
        with self._lock():
            return self._load_workflow_execution_requests()

    def _load_workflow_execution_requests(self) -> dict[str, WorkflowExecutionRequest]:
        path = self.directory / "workflow-execution-requests.json"
        if not path.exists():
            return {}
        return TypeAdapter(dict[str, WorkflowExecutionRequest]).validate_json(
            path.read_text(encoding="utf-8")
        )

    def save_workflow_execution_request(
        self,
        state: WorkflowExecutionRequest,
        *,
        expected_revision: int | None,
        reuse_duplicate: bool = False,
    ) -> tuple[WorkflowExecutionRequest, bool]:
        """Save a receipt and indicate whether this call created it."""
        with self._lock():
            requests = self._load_workflow_execution_requests()
            if self._load_metadata().conversation_id != state.conversation_id:
                raise ValueError(
                    "workflow execution request belongs to another conversation"
                )
            previous = requests.get(state.request_id)
            if previous is not None and expected_revision is None and reuse_duplicate:
                if (
                    previous.correlation != state.correlation
                    or previous.workflow_path != state.workflow_path
                    or previous.fingerprint != state.fingerprint
                ):
                    raise ValueError("request id already belongs to another workflow")
                return previous, False
            if (previous.revision if previous else None) != expected_revision:
                raise ValueError("workflow execution request changed concurrently")
            if (
                reuse_duplicate
                and previous is None
                and state.correlation is not None
                and state.correlation.type == "subagent"
                and state.status == "submitting"
            ):
                duplicate = self._duplicate_child_workflow(state, requests)
                if duplicate is not None:
                    return duplicate, False
            requests[state.request_id] = state
            self._atomic_write(
                self.directory / "workflow-execution-requests.json",
                TypeAdapter(dict[str, WorkflowExecutionRequest])
                .dump_json(requests)
                .decode(),
            )
        if self._on_workflow_receipt is not None:
            self._on_workflow_receipt(self, state)
        return state, previous is None

    def _duplicate_child_workflow(
        self,
        state: WorkflowExecutionRequest,
        requests: dict[str, WorkflowExecutionRequest],
    ) -> WorkflowExecutionRequest | None:
        """Match a frozen submission across child sessions in the conversation."""
        candidates = [
            request
            for request in requests.values()
            if request.request_id != state.request_id
            and request.correlation is not None
            and request.correlation.type == "subagent"
            and request.workflow_path == state.workflow_path
            and request.fingerprint == state.fingerprint
            and request.workflow == state.workflow
        ]
        if not candidates:
            return None
        failed_tasks = {
            task.task_id
            for task in self.load_snapshot().external_tasks
            if task.status in {"failed", "terminated", "stopped"}
        }
        for request in candidates:
            if request.status in {"submitting", "uncertain"} or (
                request.status == "submitted" and request.task_id not in failed_tasks
            ):
                return request
        return None

    def load_pipeline_runs(self) -> dict[str, PipelineRun]:
        with self._lock():
            return self._load_pipeline_runs()

    def _load_pipeline_runs(self) -> dict[str, PipelineRun]:
        path = self.directory / "pipeline-runs.json"
        if not path.exists():
            return {}
        return TypeAdapter(dict[str, PipelineRun]).validate_json(path.read_text())

    def save_pipeline_run(
        self, state: PipelineRun, *, expected_revision: int | None
    ) -> None:
        with self._lock():
            runs = self._load_pipeline_runs()
            previous = runs.get(str(state.run_id))
            revision = previous.revision if previous else None
            if revision != expected_revision:
                raise ValueError("pipeline run changed concurrently; reload its state")
            if self._load_metadata().conversation_id != state.conversation_id:
                raise ValueError("pipeline run belongs to another conversation")
            runs[str(state.run_id)] = state
            self._atomic_write(
                self.directory / "pipeline-runs.json",
                TypeAdapter(dict[str, PipelineRun]).dump_json(runs).decode(),
            )

    def load_workflow_runs(self) -> dict[str, WorkflowRunState]:
        with self._lock():
            return self._load_workflow_runs()

    def save_workflow_run(self, state: WorkflowRunState) -> None:
        with self._lock():
            runs = self._load_workflow_runs()
            runs[state.run_id] = state
            self._atomic_write(
                self.directory / "workflow-runs.json",
                TypeAdapter(dict[str, WorkflowRunState]).dump_json(runs).decode(),
            )

    def _load_workflow_runs(self) -> dict[str, WorkflowRunState]:
        path = self.directory / "workflow-runs.json"
        if not path.exists():
            return {}
        return TypeAdapter(dict[str, WorkflowRunState]).validate_json(
            path.read_text(encoding="utf-8")
        )

    def load_evaluation_commit(self, run_id: str) -> EvaluationCommitState | None:
        with self._lock():
            return self._load_evaluation_commits().get(run_id)

    def save_evaluation_commit(self, state: EvaluationCommitState) -> None:
        with self._lock():
            commits = self._load_evaluation_commits()
            commits[state.run_id] = state
            self._atomic_write(
                self.directory / "evaluation-commits.json",
                TypeAdapter(dict[str, EvaluationCommitState])
                .dump_json(commits)
                .decode(),
            )

    def _load_evaluation_commits(self) -> dict[str, EvaluationCommitState]:
        path = self.directory / "evaluation-commits.json"
        if not path.exists():
            return {}
        return TypeAdapter(dict[str, EvaluationCommitState]).validate_json(
            path.read_text(encoding="utf-8")
        )

    def harness_id(self) -> str:
        """Return the original harness ID of the persisted conversation."""
        if not self.metadata_path.is_file():
            return LEGACY_HARNESS_ID
        return self._load_metadata().harness_id

    def harness_capabilities(self) -> HarnessCapabilities:
        return self._load_metadata().capabilities

    @contextmanager
    def lock_cleanup(
        self, user_id: str, profile_id: str
    ) -> Iterator[ConversationSnapshot]:
        with self._lock():
            self.authorize(user_id, profile_id)
            yield self.load_snapshot()

    def load_snapshot(self) -> ConversationSnapshot:
        with self._lock():
            metadata = self._load_metadata()
            current = self._current_snapshot(metadata)
            if current is not None:
                return current
            events = self._load_events(repair_tail=True)
            metadata = self._reconcile(metadata, events)
            return self._recover_snapshot(metadata, events)

    def replay(self, after_seq: int = 0) -> tuple[ProductEvent, ...]:
        if after_seq < 0:
            raise ValueError("after_seq must be non-negative")
        with self._lock():
            marker = self._tail_marker()
            metadata = self._load_metadata()
            if (
                marker is not None
                and marker.seq == metadata.last_sequence
                and marker.conversation_id == metadata.conversation_id
            ):
                remaining = marker.seq - after_seq
                if remaining <= 0:
                    return ()
                if remaining <= _TAIL_WINDOW:
                    suffix = self._load_events_tail(remaining)
                    if (
                        suffix is not None
                        and len(suffix) == remaining
                        and all(
                            event.seq == seq
                            and event.conversation_id == metadata.conversation_id
                            for seq, event in enumerate(suffix, after_seq + 1)
                        )
                    ):
                        return tuple(suffix)
            return tuple(
                event
                for event in self._load_events(repair_tail=True)
                if event.seq > after_seq
            )

    def _current_snapshot(self, metadata: _Metadata) -> ConversationSnapshot | None:
        """Return the on-disk snapshot when replaying the log could not change it.

        Reads only the tail marker and the snapshot file, so listing and opening
        conversations stay proportional to the snapshot rather than to the whole
        event log. This is the read-side counterpart of ``_append_within_window``
        and trusts the same invariant: once a record's seq matches the watermark
        and the snapshot already covers that watermark, no record outside the
        window can influence the projection.

        Returns ``None`` when the tail cannot be trusted or the snapshot is
        missing, stale, or half-written, handing the caller the full
        self-healing read instead of guessing.
        """
        marker = self._tail_marker()
        if marker is None or marker.seq != metadata.last_sequence:
            return None
        snapshot = self._read_snapshot(metadata)
        if (
            snapshot is None
            or snapshot.through_seq != metadata.last_sequence
            or snapshot.updated_at is None
        ):
            return None
        return snapshot

    def _tail_marker(self) -> ProductEvent | None:
        """Return the last persisted event by reading only the log's tail."""
        records = self._load_events_tail(1)
        return records[-1] if records else None

    def append(self, event: ProductEvent) -> tuple[ProductEvent, ConversationSnapshot]:
        if event.seq != 0:
            raise ValueError("event seq must be zero before persistence")
        with self._lock():
            metadata = self._load_metadata()
            if event.conversation_id != metadata.conversation_id:
                raise ValueError("event belongs to another conversation")
            window = self._admission_window(event, metadata.last_sequence)
            if window:
                snapshot = self._read_snapshot(metadata)
                if (
                    snapshot is not None
                    and window[-1].seq == metadata.last_sequence
                    and snapshot.through_seq == metadata.last_sequence
                ):
                    return self._append_within_window(metadata, snapshot, window, event)
            return self._append_from_full_log(metadata, event)

    def _log_stamp(self, sequence: int) -> tuple[int, ...]:
        info = self.events_path.stat()
        return (
            sequence,
            info.st_dev,
            info.st_ino,
            info.st_size,
            info.st_mtime_ns,
            info.st_ctime_ns,
        )

    def _admission_window(
        self, event: ProductEvent, sequence: int
    ) -> list[ProductEvent] | None:
        # Under the store lock, a successful append can rule out a duplicate
        # on the next write. Keep only identities, never messages or tool data.
        stamp, self._append_stamp = self._append_stamp, None
        if stamp is not None and stamp == self._log_stamp(sequence):
            source = self._source_identity(event)
            if not any(
                key == event.event_id or (source is not None and source == prior)
                for key, prior in self._recent_ids
            ):
                return self._load_events_tail(1)
        window = self._load_events_tail(_TAIL_WINDOW)
        self._recent_ids.clear()
        self._recent_ids.extend(
            (item.event_id, self._source_identity(item)) for item in window or ()
        )
        return window

    def _append_within_window(
        self,
        metadata: _Metadata,
        snapshot: ConversationSnapshot,
        window: list[ProductEvent],
        event: ProductEvent,
    ) -> tuple[ProductEvent, ConversationSnapshot]:
        """Admit an event using only the trailing window of the log.

        The caller checks the latest sequence and snapshot. A one-record
        window is sufficient when the identity check already ruled out a
        duplicate in the full trailing window.
        """
        duplicate = self._find_duplicate(window, event)
        if duplicate is not None:
            return duplicate, snapshot
        if event.type == "external_task.completed" and any(
            task.task_id == event.payload.get("task_id")
            and task.status not in {"pending", "running", "waiting"}
            for task in snapshot.external_tasks
        ):
            # A delayed callback can follow a terminal poll beyond the tail window.
            return self._append_from_full_log(metadata, event)
        if event.type in {
            "task.queued",
            "task.dispatched",
            "artifact.registered",
            "project_stage_analysis.changed",
        }:
            # Redelivery after a restart can fall outside the tail deduplication window.
            return self._append_from_full_log(metadata, event)
        if event.event_id.startswith("execution-notice:"):
            return self._append_from_full_log(metadata, event)
        result = self._commit(metadata, snapshot, event, metadata.last_sequence + 1)
        self._recent_ids.append((event.event_id, self._source_identity(event)))
        try:
            self._append_stamp = self._log_stamp(metadata.last_sequence + 1)
        except OSError:
            self._append_stamp = None
        return result

    def _append_from_full_log(
        self, metadata: _Metadata, event: ProductEvent
    ) -> tuple[ProductEvent, ConversationSnapshot]:
        events = self._load_events(repair_tail=True)
        metadata = self._reconcile(metadata, events)
        snapshot = self._recover_snapshot(metadata, events)
        duplicate = self._find_duplicate(events, event)
        if duplicate is not None:
            return duplicate, snapshot
        return self._commit(metadata, snapshot, event, len(events) + 1)

    def _find_duplicate(
        self, events: list[ProductEvent], event: ProductEvent
    ) -> ProductEvent | None:
        source_identity = self._source_identity(event)
        for persisted in events:
            if persisted.event_id == event.event_id:
                return persisted
            if (
                source_identity is not None
                and self._source_identity(persisted) == source_identity
            ):
                return persisted
        return None

    def _commit(
        self,
        metadata: _Metadata,
        snapshot: ConversationSnapshot,
        event: ProductEvent,
        seq: int,
    ) -> tuple[ProductEvent, ConversationSnapshot]:
        persisted = event.model_copy(update={"seq": seq})
        updated = self._projector.reduce(snapshot, persisted)
        self._append_line(self.events_path, persisted.model_dump_json())
        self._atomic_write(self.snapshot_path, updated.model_dump_json())
        self._atomic_write(
            self.metadata_path,
            metadata.model_copy(
                update={"last_sequence": persisted.seq}
            ).model_dump_json(),
        )
        return persisted, updated

    @property
    def recovery_path(self) -> Path:
        return self.directory / "recovery" / "current.json"

    def recovery_record(self) -> TurnRecovery | None:
        try:
            return TurnRecovery.model_validate_json(self.recovery_path.read_bytes())
        except FileNotFoundError:
            return None

    def save_recovery(
        self, previous: TurnRecovery | None, record: TurnRecovery | None
    ) -> bool:
        with self._lock():
            if self.recovery_record() != previous:
                return False
            if record is None:
                self.recovery_path.unlink(missing_ok=True)
            else:
                self.recovery_path.parent.mkdir(mode=0o700, exist_ok=True)
                self._atomic_write(self.recovery_path, record.model_dump_json())
            return True

    def existing_command(self, command: ProductCommand) -> CommandReceipt | None:
        with self._lock():
            existing = self._load_commands(repair_tail=True).get(command.command_id)
            if not existing:
                return None
            if existing.fingerprint != self._fingerprint(command):
                raise CommandConflictError("command_id reused with different payload")
            return existing.receipt

    def claim_command(
        self, command: ProductCommand, *, recovery: TurnRecovery | None = None
    ) -> tuple[CommandReceipt, bool]:
        fingerprint = self._fingerprint(command)
        intent = None
        if isinstance(command, InputResponseCommand):
            intent = CommandIntent(type="input_response", request_id=command.request_id)
        with self._lock():
            if self.is_workspace_archived():
                raise PermissionError(
                    "conversation has been deleted from the workspace"
                )
            commands = self._load_commands(repair_tail=True)
            existing = commands.get(command.command_id)
            if existing is not None:
                if existing.fingerprint != fingerprint:
                    raise CommandConflictError(
                        "command_id reused with different payload: "
                        f"{command.command_id}"
                    )
                return existing.receipt, False
            if recovery is not None:
                self.save_recovery(self.recovery_record(), recovery)
            receipt = CommandReceipt(command_id=command.command_id, status="accepted")
            self._append_line(
                self.commands_path,
                _StoredCommand(
                    command_id=command.command_id,
                    fingerprint=fingerprint,
                    receipt=receipt,
                    intent=intent,
                ).model_dump_json(),
            )
            return receipt, True

    def command_receipts(self, prefix: str) -> tuple[CommandReceipt, ...]:
        with self._lock():
            return tuple(
                entry.receipt
                for key, entry in self._load_commands(repair_tail=True).items()
                if key.startswith(prefix)
            )

    def load_input_command_receipts(
        self,
    ) -> dict[str, tuple[CommandReceipt, str | None]]:
        """command_id -> (receipt, request_id) for every input-response command."""
        with self._lock():
            commands = self._load_commands(repair_tail=True)
            return {
                record.command_id: (
                    record.receipt,
                    record.intent.request_id if record.intent is not None else None,
                )
                for record in commands.values()
                if record.intent is not None and record.intent.type == "input_response"
            }

    def resolve_pending_input(
        self, resolution: UserInputResolution
    ) -> tuple[ProductEvent | None, ConversationSnapshot]:
        """Append one input resolution if its request is still pending.

        Runs under the store lock so the pending check and the append are one
        step: exactly one resolution ever wins for a request. Returns the
        persisted event and updated snapshot, or ``(None, snapshot)`` when the
        request was already resolved.
        """
        with self._lock():
            metadata = self._load_metadata()
            snapshot = self.load_snapshot()
            pending = next(
                (
                    item
                    for item in snapshot.pending_inputs
                    if item.request_id == resolution.request_id
                ),
                None,
            )
            if pending is None:
                return None, snapshot
            payload = dict(resolution.model_dump(mode="json"))
            if pending.operation_id is not None:
                payload.setdefault("operation_id", pending.operation_id)
            if pending.task_run_id is not None:
                payload["task_run_id"] = pending.task_run_id
            event = ProductEvent(
                conversation_id=metadata.conversation_id,
                event_id=f"input:{resolution.request_id}:{resolution.outcome}",
                type="input.resolved",
                run_id=pending.run_id,
                payload=payload,
                # All resolutions for one request share this identity, so the
                # command path, the event pump and recovery dedupe to one record.
                source_event_id=f"input:{resolution.request_id}:resolution",
            )
            persisted, updated = self.append(event)
            return persisted, updated

    def complete_command(self, receipt: CommandReceipt) -> CommandReceipt:
        if receipt.status == "accepted":
            raise ValueError("terminal receipt required")
        with self._lock():
            commands = self._load_commands(repair_tail=True)
            existing = commands.get(receipt.command_id)
            if existing is None:
                raise CommandConflictError("command was not claimed")
            if existing.receipt.status != "accepted":
                if existing.receipt == receipt:
                    return receipt
                raise CommandConflictError("command already completed")
            self._append_line(
                self.commands_path,
                existing.model_copy(update={"receipt": receipt}).model_dump_json(),
            )
            return receipt

    @contextmanager
    def lock_sdk_submission(self, task_id: str) -> Iterator[None]:
        identity = hashlib.sha256(task_id.encode()).hexdigest()
        path = self.directory / f"sdk-metadata-{identity}.lock"
        fd = os.open(path, os.O_RDWR | os.O_CREAT, _FILE_MODE)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)

    @contextmanager
    def claim_stage_analysis(self, job_id: str) -> Iterator[bool]:
        identity = hashlib.sha256(job_id.encode()).hexdigest()
        path = self.directory / f"stage-analysis-{identity}.lock"
        fd = os.open(path, os.O_RDWR | os.O_CREAT, _FILE_MODE)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                yield False
            else:
                yield True
        finally:
            os.close(fd)

    @contextmanager
    def _lock(self) -> Iterator[None]:
        """Serialize store access per thread and across processes.

        ``flock`` guards one open file description, so a nested acquisition on
        the same thread must reuse the outer lock instead of opening a second
        descriptor — that would block against itself.
        """
        if not self.directory.is_dir():
            raise ProductStoreError("product store does not exist")
        with self._thread_lock:
            depth = getattr(self._lock_depth, "value", 0)
            fd = None
            if depth == 0:
                fd = os.open(self.lock_path, os.O_RDWR | os.O_CREAT, _FILE_MODE)
                fcntl.flock(fd, fcntl.LOCK_EX)
            self._lock_depth.value = depth + 1
            try:
                yield
            finally:
                self._lock_depth.value = depth
                if fd is not None:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_UN)
                    finally:
                        os.close(fd)

    def _load_metadata(self) -> _Metadata:
        try:
            return _Metadata.model_validate_json(self.metadata_path.read_bytes())
        except (OSError, ValidationError, ValueError) as exc:
            raise ProductStoreCorruptionError("product meta.json is invalid") from exc

    def _load_events(self, *, repair_tail: bool) -> list[ProductEvent]:
        return self._load_jsonl(
            self.events_path,
            ProductEvent.model_validate_json,
            repair_tail=repair_tail,
        )

    def _load_events_tail(self, limit: int) -> list[ProductEvent] | None:
        """Parse at most ``limit`` trailing records by reading backwards.

        Returns ``None`` when the tail cannot be trusted — an unparseable
        record, or an empty log — leaving the caller to take the full,
        self-healing read instead of guessing.
        """
        records: list[ProductEvent] = []
        for line in self._read_trailing_lines(self.events_path, limit):
            if not line.strip():
                continue
            try:
                records.append(ProductEvent.model_validate_json(line))
            except (ValidationError, ValueError):
                return None
        return records or None

    @staticmethod
    def _read_trailing_lines(path: Path, limit: int) -> list[bytes]:
        with path.open("rb") as stream:
            stream.seek(0, os.SEEK_END)
            position = stream.tell()
            chunks: list[bytes] = []
            newline_count = 0
            while position > 0 and newline_count <= limit:
                size = min(_TAIL_CHUNK_BYTES, position)
                position -= size
                stream.seek(position)
                chunk = stream.read(size)
                chunks.append(chunk)
                newline_count += chunk.count(b"\n")
            lines = b"".join(reversed(chunks)).splitlines(keepends=True)
            if position > 0 and lines:
                # The oldest line sits on a chunk boundary and may be partial.
                lines = lines[1:]
        return lines[-limit:]

    def _load_commands(self, *, repair_tail: bool) -> dict[str, _StoredCommand]:
        records = self._load_jsonl(
            self.commands_path,
            _StoredCommand.model_validate_json,
            repair_tail=repair_tail,
        )
        return {record.command_id: record for record in records}

    def _load_jsonl(self, path: Path, validator, *, repair_tail: bool):
        try:
            raw = path.read_bytes()
        except OSError as exc:
            raise ProductStoreCorruptionError(f"{path.name} is missing") from exc
        lines = raw.splitlines(keepends=True)
        records = []
        valid_bytes = 0
        for index, line in enumerate(lines):
            if not line.strip():
                valid_bytes += len(line)
                continue
            try:
                records.append(validator(line))
            except (ValidationError, ValueError) as exc:
                if any(remaining.strip() for remaining in lines[index + 1 :]):
                    raise ProductStoreCorruptionError(
                        f"invalid record in {path.name} at line {index + 1}"
                    ) from exc
                if repair_tail:
                    with path.open("r+b") as stream:
                        stream.truncate(valid_bytes)
                break
            valid_bytes += len(line)
        return records

    def _reconcile(self, metadata: _Metadata, events: list[ProductEvent]) -> _Metadata:
        # The log is already as long as the persisted watermark, so the per-event
        # sweep below has nothing left to learn. Verify the tail only instead: this
        # runs on every appended event, and a full sweep there is O(n) each time.
        if metadata.last_sequence == len(events):
            if events and (
                events[-1].seq != len(events)
                or events[-1].conversation_id != metadata.conversation_id
            ):
                raise ProductStoreCorruptionError("ProductEvent tail mismatch")
            return metadata
        for index, event in enumerate(events, start=1):
            if event.seq != index:
                raise ProductStoreCorruptionError(
                    f"expected ProductEvent seq {index}, found {event.seq}"
                )
            if event.conversation_id != metadata.conversation_id:
                raise ProductStoreCorruptionError("ProductEvent conversation mismatch")
        reconciled = metadata.model_copy(update={"last_sequence": len(events)})
        self._atomic_write(self.metadata_path, reconciled.model_dump_json())
        return reconciled

    def with_workflow_names(
        self, snapshot: ConversationSnapshot
    ) -> ConversationSnapshot:
        """Project verified Studio receipt names without rewriting archived turns."""
        if not any(
            t.correlation and t.correlation.signature for t in snapshot.external_tasks
        ):
            return snapshot
        try:
            receipts = self.load_workflow_execution_requests()
        except (OSError, ValueError):
            return snapshot
        tasks = list(snapshot.external_tasks)
        for i, task in enumerate(tasks):
            receipt = receipts.get("sdk:" + task.task_id)
            if (
                receipt is None
                or receipt.status != "submitted"
                or receipt.task_id != task.task_id
                or receipt.conversation_id != snapshot.conversation_id
                or receipt.correlation != task.correlation
                or receipt.summary.get("metadata_source") != "studio_task"
            ):
                continue
            name = receipt.workflow.get("name")
            if isinstance(name, str) and name.strip():
                tasks[i] = task.model_copy(update={"workflow_name": name.strip()})
        return snapshot.model_copy(update={"external_tasks": tuple(tasks)})

    def with_run_timings(self, snapshot: ConversationSnapshot) -> ConversationSnapshot:
        missing = frozenset(
            item.run_id
            for item in snapshot.timeline
            if (item.kind == "message" or item.kind == "operation")
            and item.run_id
            and item.run_id != snapshot.active_run_id
            and item.run_id not in snapshot.run_timings
        )
        if not missing:
            return snapshot
        try:
            times = _legacy_run_times(
                self.events_path,
                self.events_path.stat().st_ino,
                snapshot.conversation_id,
                missing,
            )
        except (ValueError, OSError):
            return snapshot
        return snapshot.model_copy(
            update={"run_timings": {**times, **snapshot.run_timings}}
        )

    @staticmethod
    def needs_operation_times(snapshot: ConversationSnapshot) -> bool:
        return any(
            item.kind == "operation"
            and item.category != "observation"
            and (
                item.started_at is None
                or (item.completed_seq and item.completed_at is None)
            )
            for item in snapshot.timeline
        )

    def with_operation_times(
        self, snapshot: ConversationSnapshot
    ) -> ConversationSnapshot:
        """Enrich only the requested view, without replaying or rewriting old state."""
        missing = {}
        for item in snapshot.timeline:
            if item.kind != "operation" or item.category == "observation":
                continue
            if item.started_at is None:
                missing[item.started_seq] = (
                    item.item_id,
                    "operation.started",
                    "started_at",
                )
            if item.completed_seq and item.completed_at is None:
                missing[item.completed_seq] = (
                    item.item_id,
                    f"operation.{item.status}",
                    "completed_at",
                )
        if not missing:
            return snapshot
        try:
            times = _legacy_operation_times(
                self.events_path,
                self.events_path.stat().st_ino,
                snapshot.conversation_id,
                tuple(missing),
            )
        except (OSError, ValueError):
            return snapshot
        updates: dict[str, dict[str, datetime]] = {}
        for seq, (key, kind, timestamp) in times.items():
            expected_key, expected_kind, field = missing[seq]
            if key == expected_key and kind == expected_kind:
                updates.setdefault(key, {})[field] = timestamp
        return snapshot.model_copy(
            update={
                "timeline": tuple(
                    item.model_copy(update=updates[item.item_id])
                    if item.kind == "operation" and item.item_id in updates
                    else item
                    for item in snapshot.timeline
                )
            }
        )

    def _read_snapshot(self, metadata: _Metadata) -> ConversationSnapshot | None:
        try:
            snapshot = ConversationSnapshot.model_validate_json(
                self.snapshot_path.read_bytes()
            )
        except (OSError, ValidationError, ValueError):
            return None
        if snapshot.conversation_id != metadata.conversation_id:
            raise ProductStoreCorruptionError("snapshot conversation mismatch")
        if snapshot.task_origins and snapshot.task_runs is None:
            return None
        if any(
            item.kind == "message" and item.started_at is None
            for item in snapshot.timeline
        ):
            # Older snapshots omitted message times. The original events retain them.
            return None
        if snapshot.context_usage and not snapshot.context_history:
            try:
                history = _legacy_context_history(
                    self.events_path,
                    self.events_path.stat().st_ino,
                    snapshot.conversation_id,
                    snapshot.through_seq,
                )
            except (OSError, ValueError):
                history = ()
            if history:
                snapshot = snapshot.model_copy(update={"context_history": history})
        if snapshot.created_at is None and snapshot.through_seq:
            # Pre-existing snapshots can recover the start without replaying the log.
            try:
                with self.events_path.open("rb") as stream:
                    first = ProductEvent.model_validate_json(stream.readline())
            except (OSError, ValueError):
                return snapshot
            if first.seq == 1 and first.conversation_id == snapshot.conversation_id:
                return snapshot.model_copy(update={"created_at": first.occurred_at})
        return snapshot

    @staticmethod
    def _empty_snapshot(metadata: _Metadata) -> ConversationSnapshot:
        return ConversationSnapshot(
            conversation_id=metadata.conversation_id,
            capabilities=metadata.capabilities,
        )

    def _recover_snapshot(
        self, metadata: _Metadata, events: list[ProductEvent]
    ) -> ConversationSnapshot:
        duplicate_sources = self._has_duplicate_sources(events)
        snapshot = self._read_snapshot(metadata)
        if snapshot is None:
            snapshot = self._empty_snapshot(metadata)
            dirty = True
        else:
            dirty = False
        if (
            snapshot.through_seq > len(events)
            or duplicate_sources
            or snapshot.updated_at is None
        ):
            snapshot = self._empty_snapshot(metadata)
            dirty = True
        # An empty tail means the on-disk snapshot already reflects the log. Skip the
        # source set and the 1 MB rewrite on that path: they only pay for themselves
        # when there is something left to fold in.
        if snapshot.through_seq < len(events):
            seen_sources = {
                identity
                for event in events[: snapshot.through_seq]
                if (identity := self._source_identity(event)) is not None
            }
            for event in events[snapshot.through_seq :]:
                identity = self._source_identity(event)
                if identity is not None and identity in seen_sources:
                    snapshot = snapshot.model_copy(update={"through_seq": event.seq})
                    dirty = True
                    continue
                snapshot = self._projector.reduce(snapshot, event)
                if identity is not None:
                    seen_sources.add(identity)
                dirty = True
        if snapshot.through_seq != metadata.last_sequence:
            raise ProductStoreCorruptionError("snapshot recovery did not reach tail")
        if dirty:
            self._atomic_write(self.snapshot_path, snapshot.model_dump_json())
        return snapshot

    @classmethod
    def _has_duplicate_sources(cls, events: list[ProductEvent]) -> bool:
        seen: set[tuple[str, str]] = set()
        for event in events:
            identity = cls._source_identity(event)
            if identity is None:
                continue
            if identity in seen:
                return True
            seen.add(identity)
        return False

    @staticmethod
    def _source_identity(event: ProductEvent) -> tuple[str, str] | None:
        if event.source_event_id is None:
            return None
        return event.type, event.source_event_id

    @staticmethod
    def _fingerprint(command: ProductCommand) -> str:
        payload = command.model_dump_json(exclude={"command_id"})
        return hashlib.sha256(payload.encode()).hexdigest()

    @staticmethod
    def _create_log(path: Path) -> None:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, _FILE_MODE)
        os.close(fd)

    @staticmethod
    def _append_line(path: Path, payload: str) -> None:
        with path.open("a", encoding="utf-8") as stream:
            stream.write(payload)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())

    def _report_layouts_path(self, cluster: str) -> Path:
        key = hashlib.sha256(cluster.encode()).hexdigest()
        return self.directory / f"eval-layouts-{key}.json"

    def report_layouts(self, cluster: str) -> ProjectReportLayouts:
        try:
            data = self._report_layouts_path(cluster).read_bytes()
        except FileNotFoundError:
            return ProjectReportLayouts()
        return ProjectReportLayouts.model_validate_json(data)

    def record_baseline_report(
        self,
        cluster: str,
        run_id: str,
        receipt: BaselineReportReceipt,
        expected_revision: int,
        new_layout: str | None,
    ) -> None:
        with self._lock():
            state = self.report_layouts(cluster)
            if len(state.revisions) != expected_revision:
                raise ValueError("Report layout changed during verification")
            revisions = state.revisions
            if new_layout is not None:
                revisions = (*revisions, new_layout)
            updated = ProjectReportLayouts(
                revisions=revisions, reports={**state.reports, run_id: receipt}
            )
            self._atomic_write(
                self._report_layouts_path(cluster), updated.model_dump_json()
            )

    @staticmethod
    def _atomic_write(path: Path, payload: str) -> None:
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, _FILE_MODE)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(payload)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
