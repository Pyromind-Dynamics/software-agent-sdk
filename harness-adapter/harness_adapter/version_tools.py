"""Native tool wrappers for the shared Product Runtime version API."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Coroutine
from typing import Any, Literal, Protocol, Self

from pydantic import Field

from pyromind_common.sdk.tool import (
    Action,
    Observation,
    ToolAnnotations,
    ToolDefinition,
    ToolExecutor,
    register_tool,
)
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.task_correlation import TaskCorrelation
from pyromind_runtime.domain.versions import VersionToolRequest
from pyromind_runtime.domain.workflow_execution import DatasetRecipeReceipt


type VersionCall = Callable[
    [str, VersionToolRequest, str, RequestContext], Coroutine[Any, Any, dict[str, Any]]
]

VERSION_DESCRIPTION = """Manage this conversation's artifact versions.
For Project plan revisions use set_iteration_plan when available, not save
or new_iteration here. For same-round changes set revise_current_round=true.
Do not supply a top-level kind or save a plan as an artifact.
Actions: list (no arguments); read (artifact_id of a frozen text file); save (kind,
logical_key, source with storage_ref OR text and filename, optional parents and
summary (JSON object); for Project task outputs include plan_task_id and
plan_attempt alongside logical_key); compare (left_version_id, right_version_id);
select (slot, version_id, expected_revision, optional reason);
new_iteration (goal, expected_revision); recover (retry unfinished snapshots).
For save, put the artifact kind in arguments.kind, such as "code" or "report".
Retry an unfinished snapshot unchanged only when its error is retryable.
Runtime archives the accepted Studio graph automatically. Never call
bind_execution_metadata routinely after submitting a managed workflow.
Use it only when a trusted callback requires missing SDK metadata.
Pass task_id and the unchanged validated_workflow_path from validate_workflow_dsl.
Optional fields are code, output_dir and dataset_recipe. Keep credentials out of
metadata. Retry only a retryable binding error. Preserve frozen facts.
Never repeat the submission.
Use the revision returned by list for selections and new iterations. Reuse the
same command_id when retrying the same operation. A reference_only record is not
a restorable snapshot. Selection affects future executions, not running tasks.
Use version://<slot> in workflow path fields to consume a selected version.
deliver_plan_outputs: submit plan_task_id, plan_attempt and verified_outputs for
the approved task's named /workspace paths as {output_name: path}, not a list.
When a stage report agent owns delivery, record execution evidence in
workflowPLAN.json so Runtime can hand it off. Set validate_only to check inputs.
The primary JSON report must include schema_version: 1. Repeat the same request
and command_id to read progress. A ready receipt includes report_version_id.
inspect_dashboard: provide project_node_id and optional run_id, report_version_id
or analysis_job_id. Returns the current RSI dashboard context, available SDK
methods, response examples and adopted template. No project or credentials needed.
register_dashboard: provide project_node_id, html, sdk_version="rsi-html-v1" and
the inspected optional execution selectors; optional metrics use MetricConfig.
Read the stage-dashboard skill and inspect first. Generate compact self-contained
HTML that calls injected pyromind methods, never HTTP or parent APIs. This saves
a separate display artifact; it does not submit a report or complete a task.
Use the same command_id and unchanged arguments to retry registration.
"""


class ProductVersionsAction(Action):
    action: Literal[
        "save",
        "list",
        "read",
        "compare",
        "select",
        "new_iteration",
        "recover",
        "bind_execution_metadata",
        "deliver_plan_outputs",
        "inspect_dashboard",
        "register_dashboard",
    ]
    command_id: str = Field(
        min_length=1, description="Stable unique operation ID; reuse on retries."
    )
    arguments: dict[str, Any] = Field(default_factory=dict)


class ProductVersionsObservation(Observation):
    """Result of a product version operation."""


class ProductVersionsExecutor(
    ToolExecutor[ProductVersionsAction, ProductVersionsObservation]
):
    def __init__(
        self,
        callback: VersionCall,
        scope: str,
        context: RequestContext,
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        self.callback, self.scope, self.context, self.loop = (
            callback,
            scope,
            context,
            loop,
        )

    def __call__(
        self,
        action: ProductVersionsAction,
        conversation: Any = None,  # noqa: ARG002
    ) -> ProductVersionsObservation:
        request = VersionToolRequest(action=action.action, arguments=action.arguments)
        try:
            result = asyncio.run_coroutine_threadsafe(
                self.callback(self.scope, request, action.command_id, self.context),
                self.loop,
            ).result()
            return ProductVersionsObservation.from_text(
                json.dumps(result, ensure_ascii=False)
            )
        except Exception as exc:
            return ProductVersionsObservation.from_text(
                str(exc) if isinstance(exc, ValueError) else type(exc).__name__,
                is_error=True,
            )


class ProductVersionsTool(
    ToolDefinition[ProductVersionsAction, ProductVersionsObservation]
):
    @classmethod
    def create(cls, conv_state: Any = None, **params: Any) -> list[Self]:  # noqa: ARG003
        executor = (
            ProductVersionsExecutor(
                params["callback"], params["scope"], params["context"], params["loop"]
            )
            if params
            else None
        )
        return [
            cls(
                description=VERSION_DESCRIPTION,
                action_type=ProductVersionsAction,
                observation_type=ProductVersionsObservation,
                executor=executor,
                annotations=ToolAnnotations(
                    readOnlyHint=False,
                    destructiveHint=False,
                    idempotentHint=True,
                    openWorldHint=True,
                ),
            )
        ]


register_tool(ProductVersionsTool.name, ProductVersionsTool)


class ExecutionCall(Protocol):
    def __call__(
        self,
        scope: str,
        request_id: str,
        workflow: dict[str, Any],
        code: str | None,
        context: RequestContext,
        graph_run_id: str | None,
        correlation: TaskCorrelation | None = None,
        continue_after_completion: bool = False,
        dataset_recipe: DatasetRecipeReceipt | None = None,
    ) -> Coroutine[Any, Any, dict[str, Any]]: ...


def submission_bridge(
    callback: ExecutionCall,
    scope: str,
    request_id: Callable[[], str],
    context: RequestContext,
    loop: asyncio.AbstractEventLoop,
    graph_run_id: str | None = None,
    *,
    continue_after_completion: bool = False,
):
    from pyromind_sdk.client.models import TrainingTaskCreateResponse

    from pyromind_common.tools.workflow.task_submission import (
        current_dataset_recipe,
        current_task_correlation,
    )

    def submit(workflow: dict, name: str, code: str | None):
        effective = {**workflow, "name": name}
        result = asyncio.run_coroutine_threadsafe(
            callback(
                scope,
                request_id(),
                effective,
                code,
                context,
                graph_run_id,
                current_task_correlation(),
                continue_after_completion=continue_after_completion,
                **(
                    {"dataset_recipe": recipe}
                    if (recipe := current_dataset_recipe())
                    else {}
                ),
            ),
            loop,
        ).result()
        return TrainingTaskCreateResponse.model_validate({"name": name, **result})

    return submit
