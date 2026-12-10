from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from pathlib import Path
from uuid import NAMESPACE_URL, uuid4, uuid5

from harness_adapter.codex_adapter.execution import ExecutionServices
from harness_adapter.codex_adapter.rpc import CodexRpcClient, CodexRpcError
from harness_adapter.codex_adapter.settings import CodexSettings
from harness_adapter.codex_adapter.stages import CodexStageRunner
from harness_adapter.codex_adapter.state import (
    CodexSessionStore,
    SessionRecord,
    session_extra,
)
from harness_adapter.codex_adapter.thread import CodexThread, RpcFactory
from harness_adapter.codex_adapter.workspace import initialize, read_persisted
from harness_adapter.session_files import SessionFiles
from pyromind_common.tools.data_preparation.platform_submit import (
    TASK_ASSOCIATION_DIRNAME,
    DataPreparationTaskStore,
)
from pyromind_common.tools.utils.platform_env import platform_cluster_route
from pyromind_common.tools.utils.workspace_files import (
    WorkspaceFileNotFoundError,
    read_workspace_text,
)
from pyromind_common.tools.workflow.dsl_to_xyflow import convert_dsl_to_xyflow
from pyromind_common.workflow_canvas.models import (
    SaveWorkflowCanvasEventSnapshotRequest,
)
from pyromind_common.workflow_canvas.store import FileWorkflowCanvasStore
from pyromind_runtime.domain.capabilities import HarnessCapabilities
from pyromind_runtime.domain.commands import (
    CancelCommand,
    InputResponseCommand,
    PermissionResponseCommand,
    ProductCommand,
    UserMessageCommand,
)
from pyromind_runtime.domain.content import JsonObject, TextContent
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.events import HarnessEvent
from pyromind_runtime.domain.project_storage import StorageProxyConfig
from pyromind_runtime.domain.session_policy import SessionPolicy
from pyromind_runtime.domain.snapshot import WorkflowState
from pyromind_runtime.ports.harness import (
    AttachRecovery,
    ExternalTaskNotification,
    ForkSpec,
    ProductCheckpoint,
    RestoreWorkflowResult,
    RestoreWorkflowSpec,
    SessionHandle,
    SessionSpec,
)


CAPABILITIES = HarnessCapabilities(
    resume=True,
    cancel=True,
    partial_message=True,
    external_task_resume=True,
    permission_reply=True,
    agent_stages=True,
)


class CodexAdapter:
    def __init__(
        self,
        conversation_root: Path,
        *,
        settings: CodexSettings | None = None,
        services: ExecutionServices,
        rpc_factory: RpcFactory = CodexRpcClient,
        settings_provider: Callable[[], CodexSettings] = CodexSettings.from_environment,
        public_reply_markers: Mapping[str, str] | None = None,
    ) -> None:
        self._root = conversation_root.resolve()
        self._settings_value = settings
        self._settings_provider = settings_provider
        self._reply_markers = dict(public_reply_markers or {})
        self._services = services
        self._rpc_factory = rpc_factory
        self._sessions: dict[str, CodexThread] = {}
        self._lock = asyncio.Lock()

    @property
    def _settings(self) -> CodexSettings:
        if self._settings_value is None:
            self._settings_value = self._settings_provider()
        return self._settings_value

    async def describe(self) -> tuple[str, HarnessCapabilities]:
        return "codex", CAPABILITIES

    async def create_session(
        self, spec: SessionSpec, context: RequestContext
    ) -> SessionHandle:
        self._settings.validate_model_request(spec.model_configuration)
        store = CodexSessionStore(self._root, spec.conversation_id)
        if Path(spec.workspace_root).resolve() != store.directory.parent:
            raise ValueError("Workspace root must be the conversation directory")
        safe_spec = spec.model_copy(
            update={
                "model_configuration": {"model": self._settings.model},
                "initial_message": (),
                "extra": session_extra(spec.extra),
            }
        )
        record = SessionRecord(
            spec=safe_spec, cluster=platform_cluster_route(context.x_cluster)
        )
        record.authorize(context)
        async with self._lock:
            if store.path.exists() or spec.conversation_id in self._sessions:
                raise ValueError("Conversation already has Codex execution state")
            store.save(record)
            session = self._thread(record, store, context)
            self._sessions[spec.conversation_id] = session
        if spec.initial_message:
            run_id = uuid4().hex
            session.record.queued_user_inputs[run_id] = spec.initial_message
            session.store.save(session.record)
            session._user_message(run_id, spec.initial_message)
            session.begin_start()
        return self._handle(session)

    async def attach_session(
        self,
        conversation_id: str,
        context: RequestContext,
        recovery: AttachRecovery | None = None,
    ) -> SessionHandle:
        async with self._lock:
            current = self._sessions.get(conversation_id)
            if (
                current is not None
                and not current._closing
                and not current.startup_failed
                and (
                    current.rpc.running
                    or current.initialization is None
                    or not current.initialization.done()
                )
            ):
                current.record.authorize(context)
                self.refresh_execution_context(self._handle(current), context)
                return self._handle(current)
            if current is not None:
                current.record.authorize(context)
                await current.close(keep_resources=True)
            store = CodexSessionStore(self._root, conversation_id)
            record = store.load(context)
            if recovery is not None and recovery.automatic_turns_suspended:
                record.automatic_turns_suspended = True
            session = self._thread(record, store, context)
            if current is not None:
                session.events = current.events
            if record.thread_id or record.active_run or record.pending_completion:
                await session.wait_started()
            elif record.queued_inputs or record.queued_user_inputs:
                for run_id, content in record.queued_user_inputs.items():
                    session._user_message(run_id, content)
                session.begin_start()
            self._sessions[conversation_id] = session
            return self._handle(session)

    def refresh_execution_context(
        self, handle: SessionHandle, context: RequestContext
    ) -> None:
        session = self._session(handle)
        session.record.authorize(context)
        session.context = context
        if (
            session.execution is not None
            and session.execution.refresh_context is not None
        ):
            session.execution.refresh_context(context)

    def can_recover_on_read(self, context: RequestContext) -> bool:
        return bool(context.cookie or context.authorization)

    async def session_model_id(self, conversation_id: str) -> str | None:
        # The Runtime authorizes this metadata read before invoking the port.
        store = CodexSessionStore(self._root, conversation_id)
        if not store.path.is_file():
            return None
        record = SessionRecord.model_validate_json(store.path.read_text())
        model = record.spec.model_configuration.get("model")
        return model if isinstance(model, str) else None

    async def send(
        self, handle: SessionHandle, command: ProductCommand, context: RequestContext
    ) -> JsonObject:
        session = self._session(handle)
        session.record.authorize(context)
        if (
            session.initialization is not None
            and session.initialization.done()
            and not session.rpc.running
        ):
            await self.attach_session(handle.session_id, context)
            session = self._session(handle)
        allowlist = session.record.spec.command_allowlist
        if allowlist is not None and command.type not in allowlist:
            raise PermissionError("Command is not authorized for this conversation")
        if isinstance(command, UserMessageCommand):
            if session.startup_failed:
                raise CodexRpcError("Execution initialization failed; reconnect first")
            if command.workflow_xyflow is not None:
                raise ValueError("Import workflow state before starting a native turn")
            if command.command_id in {
                session.record.active_run,
                session.record.last_run,
            }:
                return await session.run(command.command_id, command.content, context)
            if session.record.active_run and session.record.active_turn is None:
                raise CodexRpcError("Previous turn receipt is unresolved")
            if (
                not session.ready
                or session.record.active_run
                or session.record.pending_completion
            ):
                session.record.queued_user_inputs.setdefault(
                    command.command_id, command.content
                )
                session.record.automatic_turns_suspended = False
                session.context = context
                session.store.save(session.record)
                if not session.ready:
                    session.events.put_nowait(
                        session.translator.event(
                            "status.changed", {"status": "running"}
                        )
                    )
                session._user_message(command.command_id, command.content)
                session.begin_start()
                return {"accepted": True, "queued": True}
            return await session.run(command.command_id, command.content, context)
        if isinstance(command, CancelCommand):
            session.record.automatic_turns_suspended = True
            session.record.queued_user_inputs.clear()
            session.interactions.cancel_pending()
            session.store.save(session.record)
            return await session.interrupt(context)
        if isinstance(command, InputResponseCommand):
            session.interactions.answer(command)
            if command.status == "cancelled":
                await session.interrupt(context)
            return {"resolved": True}
        if isinstance(command, PermissionResponseCommand):
            session.interactions.decide(command)
            return {"resolved": True}
        raise ValueError("Command is not supported by the active harness capabilities")

    async def update_session_policy(
        self, handle: SessionHandle, policy: SessionPolicy, context: RequestContext
    ) -> None:
        async with self._lock:
            session = self._sessions.get(handle.session_id)
            record = (
                session.record
                if session is not None
                else CodexSessionStore(self._root, handle.session_id).load(context)
            )
            record.authorize(context)
            changes = policy.model_dump(exclude_unset=True, exclude_none=True)
            changes.pop("configuration_version", None)
            updated = SessionSpec.model_validate(
                {**record.spec.model_dump(mode="json"), **changes}
            )
            if updated == record.spec:
                return
            if session is None:
                raise CodexRpcError("Reconnect before changing the native tool policy")
            if session.record.active_run:
                raise CodexRpcError(
                    "Finish the current turn before changing its policy"
                )
            history = await session.rpc.request(
                "thread/read",
                {"threadId": session.record.thread_id, "includeTurns": True},
            )
            messages = []
            for turn in history["thread"].get("turns", [])[-8:]:
                for item in turn.get("items", []):
                    if (
                        item.get("type") == "agentMessage"
                        and item.get("phase") == "final_answer"
                    ):
                        messages.append(str(item.get("text", "")))
            previous = session.record.previous_threads + (
                str(session.record.thread_id),
            )
            record = session.record.model_copy(
                update={
                    "spec": updated,
                    "thread_id": None,
                    "previous_threads": previous[-64:],
                    "pending_context": "Previous phase results:\n"
                    + "\n".join(messages)[-24000:],
                }
            )
            await session.close(keep_resources=True)
            replacement = self._thread(record, session.store, context)
            replacement.events = session.events
            try:
                await replacement.wait_started()
            except BaseException:
                session.store.save(session.record)
                self._sessions[handle.session_id] = session
                raise
            self._sessions[handle.session_id] = replacement

    async def read_workspace_text(
        self,
        handle: SessionHandle,
        path: str,
        context: RequestContext,
        *,
        max_bytes: int | None = None,
    ) -> str | None:
        session = self._session(handle)
        session.record.authorize(context)
        if session.execution is None:
            raise CodexRpcError("Execution environment is not connected")
        try:
            return await asyncio.to_thread(
                read_workspace_text,
                session.execution.workspace,
                path,
                max_bytes=max_bytes,
            )
        except WorkspaceFileNotFoundError:
            return None

    async def initialize_workspace_text(
        self, handle: SessionHandle, path: str, text: str, context: RequestContext
    ) -> None:
        session = self._session(handle)
        session.record.authorize(context)
        if session.execution is None:
            raise CodexRpcError("Execution environment is not connected")
        await initialize(session.execution.workspace, path, text)

    async def read_persisted_workspace_text(
        self,
        handle: SessionHandle,
        path: str,
        context: RequestContext,
        *,
        max_bytes: int | None = None,
    ) -> str | None:
        CodexSessionStore(self._root, handle.session_id).load(context)
        return await read_persisted(handle.session_id, path, context, max_bytes)

    async def development_storage_proxy(
        self, conversation_id: str
    ) -> StorageProxyConfig | None:
        store = CodexSessionStore(self._root, conversation_id)
        record = await asyncio.to_thread(
            SessionFiles(store.directory.parent, namespace="codex-tools").load_sandbox
        )
        if not record or record.get("storage_host_path") != "/workspace":
            return None
        sandbox_id, mount = record.get("sandbox_id"), record.get("mount_path")
        if not isinstance(sandbox_id, str) or not isinstance(mount, str):
            return None
        return StorageProxyConfig(sandbox_id=sandbox_id, mount_root=mount)

    async def read_submission_receipt(
        self,
        handle: SessionHandle,
        tool_name: str,
        operation_id: str,
        context: RequestContext,
    ) -> JsonObject | None:
        CodexSessionStore(self._root, handle.session_id).load(context)
        if tool_name != "df_submit_pipeline":
            return None
        store = DataPreparationTaskStore(self._root / TASK_ASSOCIATION_DIRNAME)
        run_id = str(uuid5(NAMESPACE_URL, f"{handle.session_id}:{operation_id}"))
        receipt = await asyncio.to_thread(store.get_by_run_id, run_id)
        if receipt is None or receipt.conversation_id != handle.session_id:
            return None
        return {
            "task_id": receipt.task_id,
            "run_id": receipt.run_id,
            "output_dir": receipt.output_dir,
            "status": receipt.status,
        }

    async def notify_external_task(
        self,
        handle: SessionHandle,
        notification: ExternalTaskNotification,
        context: RequestContext,
    ) -> JsonObject:
        session = self._session(handle)
        session.record.authorize(context)
        session.context = context
        if (
            session.execution is not None
            and session.execution.external_task is not None
        ):
            await session.execution.external_task(notification, context)
        if not notification.trigger_turn:
            combined = session.record.pending_context + "\n" + notification.hidden_text
            if len(combined.encode()) > 256000:
                raise ValueError("Pending execution context exceeds the delivery limit")
            session.record.pending_context = combined
            session.store.save(session.record)
            return {"accepted": True}
        run_id = f"callback:{notification.task_id}:{notification.status}"
        if run_id == session.record.last_run or run_id == session.record.active_run:
            return {"accepted": True}
        if len(session.record.queued_inputs) >= 64:
            raise ValueError("Execution input queue is full")
        session.record.queued_inputs[run_id] = notification.hidden_text
        session.store.save(session.record)
        session.begin_start()
        await self._next_input(session)
        return {"accepted": True}

    async def execute_stage(
        self, handle: SessionHandle, request: JsonObject, context: RequestContext
    ) -> JsonObject:
        session = self._session(handle)
        session.record.authorize(context)
        request_id = request.get("request_id")
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("Stage execution requires a request_id")
        run_id = f"stage:{request_id}"
        if session.record.last_run == run_id:
            return self._stage_receipt(run_id, session.record.last_status)
        text = json.dumps(request, ensure_ascii=False, allow_nan=False)
        queued = session.record.queued_inputs.get(run_id)
        if queued is not None and queued != text:
            raise ValueError("Stage request conflicts with an existing request")
        waiter = session.completion_waiters.get(run_id)
        if waiter is None:
            waiter = asyncio.get_running_loop().create_future()
            session.completion_waiters[run_id] = waiter
        try:
            if session.record.active_run != run_id:
                session.record.queued_inputs[run_id] = text
                session.store.save(session.record)
                session.begin_start()
                await self._next_input(session)
            completion = await asyncio.shield(waiter)
            return self._stage_receipt(run_id, str(completion.payload.get("status")))
        except asyncio.CancelledError:
            if session.record.active_run == run_id:
                await session.interrupt(context)
            else:
                session.record.queued_inputs.pop(run_id, None)
                session.store.save(session.record)
            raise
        finally:
            if session.completion_waiters.get(run_id) is waiter:
                session.completion_waiters.pop(run_id, None)
            if not waiter.done():
                waiter.cancel()

    @staticmethod
    def _stage_receipt(run_id: str, status: str | None) -> JsonObject:
        return {
            "execution_id": run_id,
            "status": {"idle": "completed", "paused": "cancelled"}.get(
                str(status), "failed"
            ),
        }

    async def analyze_project_stage(
        self,
        handle: SessionHandle,
        role: str,
        evidence: JsonObject,
        context: RequestContext,
    ) -> JsonObject:
        store = CodexSessionStore(self._root, handle.session_id)
        store.load(context)
        return await CodexStageRunner(self._settings, self._rpc_factory).run(
            store.directory / "stages", role, evidence
        )

    async def prepare_project_report(
        self,
        handle: SessionHandle,
        role: str,
        evidence: JsonObject,
        context: RequestContext,
        tool: Callable[[str, JsonObject], Awaitable[JsonObject]],
    ) -> None:
        store = CodexSessionStore(self._root, handle.session_id)
        store.load(context)
        await CodexStageRunner(self._settings, self._rpc_factory).run(
            store.directory / "stages", role, evidence, tool
        )

    async def fork(
        self,
        handle: SessionHandle,
        spec: ForkSpec,
        checkpoint: ProductCheckpoint,
        context: RequestContext,
    ) -> SessionHandle:
        del spec, checkpoint
        self._session(handle).record.authorize(context)
        raise NotImplementedError("Fork capability is not enabled")

    async def restore_workflow(
        self,
        handle: SessionHandle,
        spec: RestoreWorkflowSpec,
        context: RequestContext,
    ) -> RestoreWorkflowResult:
        del spec
        self._session(handle).record.authorize(context)
        raise NotImplementedError("Workflow rollback capability is not enabled")

    async def finalize_run(
        self,
        handle: SessionHandle,
        completion: HarnessEvent,
        workflow_event_id: str | None,
    ) -> WorkflowState | None:
        session = self._session(handle)
        workflow = None
        dsl = completion.payload.get("dsl")
        if workflow_event_id and completion.payload.get("snapshot_error"):
            raise OSError("The final workflow file could not be read")
        if workflow_event_id and isinstance(dsl, str):
            canvas = await asyncio.to_thread(convert_dsl_to_xyflow, dsl)
            snapshot = await asyncio.to_thread(
                FileWorkflowCanvasStore(
                    session.record.spec.workspace_root, handle.session_id
                ).save_event_snapshot,
                SaveWorkflowCanvasEventSnapshotRequest(
                    sessionId=handle.session_id,
                    eventId=workflow_event_id,
                    snapshotRole="out",
                    workflowDslData=dsl,
                    workflowXyflowData=canvas,
                    eventType="workflow.updated",
                ),
            )
            workflow = WorkflowState(
                resource_id="pyromind_workflow",
                version=snapshot.version_id,
                dsl=dsl,
                canvas=canvas,
            )
        pending = session.record.pending_completion
        if pending is not None and pending.event_id == completion.event_id:
            session.record.pending_completion = None
            session.store.save(session.record)
        await self._next_input(session)
        return workflow

    async def _next_input(self, session: CodexThread) -> None:
        if (
            not session.ready
            or session.record.active_run
            or session.record.pending_completion
        ):
            return
        if session.record.queued_user_inputs:
            run_id, content = next(iter(session.record.queued_user_inputs.items()))
            await session.run(run_id, content, session.context)
            session.record.queued_user_inputs.pop(run_id, None)
            session.store.save(session.record)
            return
        if session.record.automatic_turns_suspended:
            return
        if session.record.queued_inputs:
            run_id, text = next(iter(session.record.queued_inputs.items()))
            await session.run(
                run_id, (TextContent(text=text),), session.context, visible_input=False
            )
            session.record.queued_inputs.pop(run_id, None)
            session.store.save(session.record)

    def subscribe(self, handle: SessionHandle) -> AsyncIterator[HarnessEvent]:
        session = self._session(handle)

        async def stream() -> AsyncIterator[HarnessEvent]:
            if not session.ready and session.record.thread_id is None:
                yield session.translator.event("history.synced", {})
                if session.record.queued_user_inputs:
                    yield session.translator.event(
                        "status.changed", {"status": "running"}
                    )
            while (event := await session.events.get()) is not None:
                yield event
                if event.type == "history.synced":
                    await self._next_input(session)

        return stream()

    async def has_pending_session_work(self, handle: SessionHandle) -> bool:
        session = self._session(handle)
        record = session.record
        initialization = session.initialization
        return bool(
            (initialization is not None and not initialization.done())
            or record.active_run
            or record.pending_completion
            or record.queued_inputs
            or record.queued_user_inputs
        )

    async def close(self, handle: SessionHandle) -> None:
        async with self._lock:
            session = self._sessions.pop(handle.session_id, None)
            if session is not None:
                try:
                    await session.close()
                finally:
                    session.events.put_nowait(None)

    async def purge(self, handle: SessionHandle, context: RequestContext) -> None:
        record = CodexSessionStore(self._root, handle.session_id).load(context)
        await self.close(handle)
        await self._services.purge(record.spec, context)

    def _session(self, handle: SessionHandle) -> CodexThread:
        if handle.harness_id != "codex":
            raise PermissionError("Session belongs to a different harness")
        return self._sessions[handle.session_id]

    def _thread(
        self,
        record: SessionRecord,
        store: CodexSessionStore,
        context: RequestContext,
    ) -> CodexThread:
        return CodexThread(
            record=record,
            store=store,
            settings=self._settings,
            services=self._services,
            context=context,
            rpc_factory=self._rpc_factory,
            public_reply_marker=self._reply_markers.get(record.spec.profile_id or ""),
        )

    @staticmethod
    def _handle(session: CodexThread) -> SessionHandle:
        return SessionHandle(
            session_id=session.record.spec.conversation_id,
            adapter_session_ref=(
                session.record.thread_id or session.record.spec.conversation_id
            ),
            harness_id="codex",
            capabilities=CAPABILITIES.model_copy(
                update={"user_input_reply": session.record.spec.user_input_enabled}
            ),
        )
