from __future__ import annotations

import asyncio
import logging
import time
from typing import Protocol
from uuid import UUID

from pyromind_agent_server.workflow_status import (
    WorkflowCallbackResult,
    normalize_platform_status,
)
from pyromind_runtime.application.conversation_runtime import ConversationRuntime
from pyromind_runtime.domain.task_correlation import (
    SignedTaskReference,
    TaskCorrelation,
    WorkflowCallbackReceipt,
)


logger = logging.getLogger(__name__)


class GraphTaskHandler(Protocol):
    async def __call__(
        self,
        *,
        task_id: str,
        status: str,
        conversation_id: str,
        task_kind: str | None,
    ) -> str | None: ...


class WorkflowStatusDispatcher:
    """Route Product conversations through one harness-neutral callback path."""

    def __init__(
        self,
        runtime: ConversationRuntime,
        *,
        graph_task_handler: GraphTaskHandler | None = None,
    ) -> None:
        self._runtime = runtime
        self._deliveries: dict[tuple, asyncio.Task[None]] = {}
        self._graph_task_handler = graph_task_handler

    async def dispatch(
        self,
        *,
        task_id: str,
        status: str,
        error_log: str | None = None,
        workflow_name: str | None = None,
        conversation_id: str | None = None,
        auto_run: bool = True,
        from_workflow_debug: bool = False,  # noqa: ARG002
        correlation: TaskCorrelation | SignedTaskReference | None = None,
        out_id: str | None = None,
        trusted_platform: bool = False,
        callback_receipt: WorkflowCallbackReceipt | None = None,
    ) -> WorkflowCallbackResult:
        started = time.monotonic()
        normalized = normalize_platform_status(status)
        if out_id is not None:
            correlation = await asyncio.to_thread(
                self._runtime.resolve_task_out_id, out_id
            )
            if correlation is None:
                return WorkflowCallbackResult(
                    outcome="unknown_task",
                    task_id=task_id,
                    normalized_status=normalized,
                    conversation_id=None,
                )
        if correlation is not None:
            if (
                conversation_id is not None
                and _canonical_conversation_id(conversation_id)
                != correlation.conversation_id
            ):
                raise PermissionError("callback conversation does not match out_id")
            conversation_id = correlation.conversation_id
        graph_correlation = isinstance(correlation, TaskCorrelation) and (
            correlation.signature is None
            and correlation.type == "main"
            and correlation.task_kind.startswith("echomind_")
        )
        if (
            self._graph_task_handler is not None
            and conversation_id is not None
            and (correlation is None or graph_correlation)
        ):
            graph_conversation_id = await self._graph_task_handler(
                task_id=task_id,
                status=status,
                conversation_id=conversation_id,
                task_kind=correlation.task_kind if correlation is not None else None,
            )
            if graph_conversation_id is not None:
                if (
                    correlation is not None
                    and _canonical_conversation_id(graph_conversation_id)
                    != correlation.conversation_id
                ):
                    return WorkflowCallbackResult(
                        outcome="unknown_conversation",
                        task_id=task_id,
                        normalized_status=normalized,
                        conversation_id=graph_conversation_id,
                    )
                return WorkflowCallbackResult(
                    outcome="delivered_async",
                    task_id=task_id,
                    normalized_status=normalized,
                    conversation_id=graph_conversation_id,
                )
        if graph_correlation:
            return WorkflowCallbackResult(
                outcome="unknown_task",
                task_id=task_id,
                normalized_status=normalized,
                conversation_id=conversation_id,
            )
        owner = await asyncio.to_thread(
            self._runtime.resolve_external_task_owner, task_id
        )
        supplied_conversation_id = (
            _canonical_conversation_id(conversation_id)
            if conversation_id is not None
            else None
        )
        if (
            supplied_conversation_id is not None
            and owner is not None
            and supplied_conversation_id != owner
        ):
            return WorkflowCallbackResult(
                outcome="unknown_task",
                task_id=task_id,
                normalized_status=normalized,
                conversation_id=supplied_conversation_id,
            )
        resolved_conversation_id = supplied_conversation_id or owner
        if resolved_conversation_id is None:
            return WorkflowCallbackResult(
                outcome="unknown_task",
                task_id=task_id,
                normalized_status=normalized,
                conversation_id=None,
            )
        try:
            correlation = await asyncio.to_thread(
                self._runtime.resolve_callback_correlation,
                resolved_conversation_id,
                correlation,
            )
        except (FileNotFoundError, ValueError) as exc:
            return WorkflowCallbackResult(
                outcome="unknown_conversation"
                if isinstance(exc, FileNotFoundError)
                else "unknown_task",
                task_id=task_id,
                normalized_status=normalized,
                conversation_id=resolved_conversation_id,
            )
        # Coalesce exact in-flight duplicates only after resolving ownership.
        # Distinct receipts and trust levels must pass the durable checks separately.
        key = (
            resolved_conversation_id,
            task_id,
            status,
            error_log,
            workflow_name,
            auto_run,
            correlation.model_dump_json() if correlation else None,
            trusted_platform,
            callback_receipt.model_dump_json() if callback_receipt else None,
        )

        async def deliver() -> None:
            await self._runtime.deliver_external_task_status(
                resolved_conversation_id,
                task_id=task_id,
                status=status,
                error_summary=error_log,
                workflow_name=workflow_name,
                auto_run=auto_run,
                correlation=correlation,
                trusted_platform=trusted_platform,
                callback_receipt=callback_receipt,
            )

        delivery = self._deliveries.get(key)
        joined = delivery is not None
        if delivery is None:
            delivery = asyncio.create_task(deliver())
            self._deliveries[key] = delivery

            def complete(task: asyncio.Task[None]) -> None:
                self._deliveries.pop(key, None)
                if not task.cancelled():
                    task.exception()

            delivery.add_done_callback(complete)
        await asyncio.shield(delivery)
        logger.info(
            "workflow.callback_ms=%.1f task_id=%s joined=%s status=%s",
            1000 * (time.monotonic() - started),
            task_id,
            joined,
            normalized,
        )
        return WorkflowCallbackResult(
            outcome="delivered_async",
            task_id=task_id,
            normalized_status=normalized,
            conversation_id=resolved_conversation_id,
        )


def _canonical_conversation_id(value: str) -> str:
    try:
        return UUID(value).hex
    except ValueError:
        return value
