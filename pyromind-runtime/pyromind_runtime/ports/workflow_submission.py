from __future__ import annotations

from typing import Protocol

from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.task_correlation import TaskCorrelation


class PlatformSubmissionError(RuntimeError):
    """A platform create error whose message is safe for the caller."""


class WorkflowSubmissionPort(Protocol):
    async def prepare(
        self, workflow_path: str, context: RequestContext
    ) -> JsonObject: ...

    async def validate_resources(
        self, workflow: JsonObject, context: RequestContext
    ) -> None:
        """接纳提交回执前，校验实际生效的工作流定义。"""
        ...

    async def submit(
        self,
        workflow: JsonObject,
        conversation_id: str,
        context: RequestContext,
        *,
        correlation: TaskCorrelation | None = None,
    ) -> str: ...


class ExternalTaskQueryPort(Protocol):
    async def unique_training_receipt(
        self, out_ids: tuple[str, ...], context: RequestContext
    ) -> tuple[str, str] | None: ...

    async def has_tasks_for_out_ids(
        self, out_ids: tuple[str, ...], context: RequestContext
    ) -> bool: ...

    async def query(self, task_id: str, context: RequestContext) -> JsonObject: ...
