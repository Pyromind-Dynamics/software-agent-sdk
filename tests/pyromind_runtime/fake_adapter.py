from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from typing import TYPE_CHECKING

from pyromind_common.sdk.workspace.local import LocalWorkspace
from pyromind_common.tools.utils.workspace_files import (
    WorkspaceFileNotFoundError,
    read_workspace_text,
)
from pyromind_runtime.domain.capabilities import HarnessCapabilities
from pyromind_runtime.domain.commands import InputResponseCommand, ProductCommand
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.events import HarnessEvent, HarnessEventType
from pyromind_runtime.domain.session_policy import SessionPolicy
from pyromind_runtime.domain.snapshot import WorkflowState
from pyromind_runtime.domain.task_correlation import TaskCorrelation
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


if TYPE_CHECKING:
    from pyromind_runtime.application.conversation_runtime import ConversationRuntime


def sdk_task_correlation(
    runtime: ConversationRuntime, out_id: object
) -> TaskCorrelation:
    correlation = runtime.resolve_task_out_id(out_id)
    assert correlation is not None
    return correlation


class FakeAdapter:
    capabilities = HarnessCapabilities(
        resume=True,
        cancel=True,
        permission_reply=True,
        partial_message=True,
        fork=True,
        workflow_rollback=True,
        external_task_resume=True,
    )

    def __init__(self, harness_id: str = "pi") -> None:
        self.harness_id = harness_id
        self.queues: dict[str, asyncio.Queue[HarnessEvent | None]] = {}
        self.sent: list[tuple[str, ProductCommand, RequestContext]] = []
        self.attached: list[str] = []
        self.closed: list[str] = []
        self.purged: list[str] = []
        self.created_specs: list[SessionSpec] = []
        self.external_task_notifications: list[
            tuple[str, ExternalTaskNotification, RequestContext]
        ] = []
        self.forks: list[tuple[ForkSpec, ProductCheckpoint]] = []
        self.restores: list[RestoreWorkflowSpec] = []
        self.session_policies: list[tuple[str, SessionPolicy]] = []
        # Test seams for the user-input flow.
        self.input_responses: list[tuple[str, InputResponseCommand]] = []
        self.fail_input_delivery = False

    async def describe(self):
        return "fake", self.capabilities

    async def finalize_run(
        self,
        handle: SessionHandle,
        completion: HarnessEvent,
        workflow_event_id: str | None,
    ) -> WorkflowState | None:
        workflow = completion.payload.get("workflow")
        if workflow_event_id is None or workflow is None:
            return None
        return WorkflowState.model_validate(workflow)

    async def execute_stage(
        self, handle: SessionHandle, request: JsonObject, context: RequestContext
    ) -> JsonObject:
        del handle, request, context
        raise NotImplementedError("The fake harness does not support Agent stages")

    async def create_session(
        self, spec: SessionSpec, context: RequestContext
    ) -> SessionHandle:
        self.created_specs.append(spec)
        conversation_id = spec.conversation_id
        conversation_dir = Path(spec.workspace_root)
        if conversation_dir.name != conversation_id:
            conversation_dir /= conversation_id
        (conversation_dir / "public_data").mkdir(parents=True)
        handle = self._open(conversation_id)
        for block in spec.initial_message:
            self.emit(
                conversation_id,
                "message.started",
                {
                    "message_id": "initial-message",
                    "role": "user",
                    "content": [block.model_dump(mode="json")],
                },
                event_id="initial-message:start",
            )
            self.emit(
                conversation_id,
                "message.completed",
                {
                    "message_id": "initial-message",
                    "role": "user",
                    "content": [block.model_dump(mode="json")],
                },
                event_id="initial-message:complete",
            )
        self.synced(conversation_id)
        return handle

    async def attach_session(
        self,
        conversation_id: str,
        context: RequestContext,
        recovery: AttachRecovery | None = None,
    ) -> SessionHandle:
        self.attached.append(conversation_id)
        handle = self._open(conversation_id)
        self.synced(conversation_id)
        return handle

    async def send(
        self,
        handle: SessionHandle,
        command: ProductCommand,
        context: RequestContext,
    ) -> JsonObject:
        self.sent.append((handle.session_id, command, context))
        if isinstance(command, InputResponseCommand):
            self.input_responses.append((handle.session_id, command))
            if self.fail_input_delivery:
                raise RuntimeError("input delivery failed")
            return {"resolved": True}
        return {"accepted": True}

    async def update_session_policy(
        self,
        handle: SessionHandle,
        policy: SessionPolicy,
        context: RequestContext,
    ) -> None:
        del context
        self.session_policies.append((handle.session_id, policy))

    async def read_workspace_text(
        self,
        handle: SessionHandle,
        path: str,
        context: RequestContext,
        *,
        max_bytes: int | None = None,
    ) -> str | None:
        del context
        spec = next(
            spec
            for spec in self.created_specs
            if spec.conversation_id == handle.session_id
        )
        workspace_root = Path(spec.workspace_root)
        if workspace_root.name != handle.session_id:
            workspace_root /= handle.session_id
        try:
            return await asyncio.to_thread(
                read_workspace_text,
                LocalWorkspace(working_dir=str(workspace_root)),
                path,
                max_bytes=max_bytes,
            )
        except WorkspaceFileNotFoundError:
            return None
        except ValueError as exc:
            raise OSError(str(exc)) from exc

    async def fork(
        self,
        handle: SessionHandle,
        spec: ForkSpec,
        checkpoint: ProductCheckpoint,
        context: RequestContext,
    ) -> SessionHandle:
        self.forks.append((spec, checkpoint))
        source = Path(self.created_specs[0].workspace_root)
        if source.name != spec.source_conversation_id:
            source /= spec.source_conversation_id
        target = source.parent / spec.target_conversation_id
        (target / "public_data").mkdir(parents=True)
        handle = self._open(spec.target_conversation_id)
        self.synced(spec.target_conversation_id)
        return handle

    async def restore_workflow(
        self,
        handle: SessionHandle,
        spec: RestoreWorkflowSpec,
        context: RequestContext,
    ) -> RestoreWorkflowResult:
        self.restores.append(spec)
        return RestoreWorkflowResult(workflow_file_action="updated")

    async def notify_external_task(
        self,
        handle: SessionHandle,
        notification: ExternalTaskNotification,
        context: RequestContext,
    ) -> JsonObject:
        self.external_task_notifications.append(
            (handle.session_id, notification, context)
        )
        return {"accepted": True}

    def subscribe(self, handle: SessionHandle) -> AsyncIterator[HarnessEvent]:
        queue = self.queues[handle.session_id]

        async def stream() -> AsyncIterator[HarnessEvent]:
            while True:
                event = await queue.get()
                if event is None:
                    return
                yield event

        return stream()

    async def close(self, handle: SessionHandle) -> None:
        self.closed.append(handle.session_id)
        # Mirror the real adapters: closing drops the session from the registry
        # and only then terminates its event stream, so a later attach starts
        # from a fresh queue instead of reading a stale terminator.
        queue = self.queues.pop(handle.session_id, None)
        if queue is not None:
            queue.put_nowait(None)

    async def purge(self, handle: SessionHandle, context: RequestContext) -> None:
        self.purged.append(handle.session_id)

    def emit(
        self,
        conversation_id: str,
        event_type: HarnessEventType,
        payload: dict | None = None,
        *,
        event_id: str | None = None,
        run_id: str | None = None,
    ) -> None:
        self.queues[conversation_id].put_nowait(
            HarnessEvent(
                event_id=event_id or f"{conversation_id}:{event_type}",
                session_id=conversation_id,
                type=event_type,
                run_id=run_id,
                payload=payload or {},
            )
        )

    def synced(self, conversation_id: str) -> None:
        self.emit(
            conversation_id,
            "history.synced",
            event_id=f"{conversation_id}:history-synced",
        )

    def _open(self, conversation_id: str) -> SessionHandle:
        self.queues.setdefault(conversation_id, asyncio.Queue())
        return SessionHandle(
            session_id=conversation_id,
            adapter_session_ref=conversation_id,
            harness_id=self.harness_id,
            capabilities=self.capabilities,
        )
