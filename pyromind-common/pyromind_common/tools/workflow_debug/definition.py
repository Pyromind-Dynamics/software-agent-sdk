"""通过仅供调试的执行服务提交测试工作流。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal, Self, cast

from pydantic import Field

from pyromind_common.sdk.tool import (
    Action,
    Observation,
    ToolAnnotations,
    ToolDefinition,
    ToolExecutor,
    register_tool,
)
from pyromind_common.tools.utils.workspace_files import read_workspace_text
from pyromind_common.tools.workflow.constants import WORKFLOW_RELATIVE_PATH
from pyromind_common.tools.workflow_debug.execution import (
    DEFAULT_MAX_ATTEMPTS,
    WorkflowDebugSubmissionAction,
    WorkflowDebugSubmissionObservation,
    WorkflowDebugSubmissionRunner,
)


if TYPE_CHECKING:
    from pyromind_common.sdk.conversation.base import ToolConversation
    from pyromind_common.sdk.conversation.state import ToolState


class WorkflowDebugAction(Action):
    """Trigger a platform test/debug run of the current Pyromind workflow DSL.

    触发当前 Pyromind 工作流 DSL 的平台测试/调试运行。
    """

    note: str | None = Field(
        default=None,
        description=(
            "Optional short note on what changed since the previous debug "
            "attempt. Not sent to the platform; purely for conversation history."
        ),
    )
    dsl_path: str | None = Field(
        default=None,
        description=(
            "Workspace-relative path to the workflow DSL file to debug. Pass "
            "the path of the declarative workflow script the agent generated "
            "or edited. If omitted, reads "
            "public_data/workflow_canvas/workflow.py from the workspace."
        ),
    )
    name: str = Field(
        default="workflow",
        description="Workflow name passed to the platform when submitting the run.",
    )
    reset_round: bool = Field(
        default=False,
        description=(
            "Start a new debug round by clearing the current round's submission "
            "count after its limit is reached. Continue in a new round when "
            "verified repair evidence and the remaining authorized task budget "
            "justify another attempt. Record the changed approach in note."
        ),
    )


class WorkflowDebugObservation(Observation):
    """单次工作流调试执行结果。

    包含供前端使用的 ``keep_ui_lock`` 字段；正式运行的
    ``submit_workflow`` 观测结果不携带此字段。
    """

    status: Literal[
        "Succeeded", "Pending", "Running", "Failed", "Error", "Terminated"
    ] = Field(
        description=(
            "'Succeeded': 工作流执行完成; "
            "'Pending': 工作流提交成功，等待系统调度中; "
            "'Running': 工作流运行中; "
            "'Failed': 工作流提交失败; "
            "'Error': 工作流运行异常; "
            "'Terminated': 工作流被主动停止"
        )
    )
    error_log: str | None = Field(
        default=None,
        description=("Runtime error output when status is 'Failed' or 'Error'."),
    )
    task_id: str | None = Field(
        default=None,
        description="工作流提交成功，返回的任务 ID",
    )
    attempt: int = Field(description="This debug attempt number for the current round.")
    max_attempts: int = Field(
        description="The maximum number of debug attempts allowed."
    )
    keep_ui_lock: bool = Field(
        default=False,
        description=(
            "When true, the Web UI should stay locked until the platform "
            "callback delivers the terminal workflow status."
        ),
    )


TOOL_DESCRIPTION = """Test-run (debug) the current Pyromind workflow on the platform.

Use this tool whenever the user asks to test, debug, 测试, 调试, or 试跑 a workflow.
This is the only tool for debug/test runs — do **not** use `submit_workflow` for
测试/调试/试跑 (`submit_workflow` has no agent-facing `test_mode` parameter).

`public_data/workflow_canvas/workflow.py` is a declarative DSL, not a runnable Python script. Pass its
workspace-relative path as `dsl_path` (default `public_data/workflow_canvas/workflow.py`); the tool reads the file itself. Do not execute
it locally with bash or Python.

This tool always submits with platform `execution_mode=test`
(platform `execution_mode=test`). `test_mode` is **not** an agent-facing
`submit_workflow` action field — Agents must call this tool for test/debug runs.
Submission is **asynchronous**: it returns a task ID after the platform accepts
the run and sets `keep_ui_lock=true` so the Web UI stays locked until the
Kafka/platform callback delivers the terminal status. That callback injects a
`<system_reminder>` and **auto-continues** this conversation (`auto_run=true`).

Debug submissions use a JSON out_id with task_kind="workflow_debug" so Kafka can tell
them apart from production tasks with task_kind="workflow_run".
Only debug-tagged terminals get the success/fail guidance below.

How to use the result:
- Submission Pending/Running with `keep_ui_lock=true`: tell the user the test was
  submitted; wait for the callback (do not poll).
- Terminal Succeeded (via callback, debug-tagged only): verify its outputs and
  continue remaining work covered by the user's goal. Reuse this successful test
  rather than repeating it. A debug-only request completes with its result.
- Terminal Failed/Error (debug-tagged): the DSL may be wrong. Read `error_log`,
  regenerate or fix `public_data/workflow_canvas/workflow.py` from the error, validate if needed, then call
  `workflow_debug` again to continue testing.
- Round limit reached: reassess the failure, repairs and remaining task budget.
  If a changed approach supports further authorized attempts, record it in note
  and use `reset_round=true`. Respect the user's actual resource and stopping limits.
- Do not use this tool for production run/publish — use `submit_workflow` instead.
  Production `submit_workflow` does not return `keep_ui_lock`.
"""  # noqa: E501


def _to_debug_observation(
    observation: WorkflowDebugSubmissionObservation,
) -> WorkflowDebugObservation:
    """转换 submit_workflow 观测结果，并为异步调试设置 keep_ui_lock。"""
    return WorkflowDebugObservation.from_text(
        text=observation.text,
        is_error=observation.is_error,
        status=observation.status,
        error_log=observation.error_log,
        task_id=observation.task_id,
        attempt=observation.attempt,
        max_attempts=observation.max_attempts,
        keep_ui_lock=not observation.is_error,
    )


class WorkflowDebugRunner:
    """Read a workspace DSL file and submit a bounded test run.

    异步提交成功后始终返回 ``keep_ui_lock=True``，以便前端锁定界面，
    直到平台回调完成。
    """

    def __init__(
        self,
        *,
        cluster: str | None = None,
        env: str | None = None,
        current_user: object | None = None,
        headers: dict[str, str] | None = None,
        submission_runner: WorkflowDebugSubmissionRunner | None = None,
    ) -> None:
        self._run_executor = submission_runner or WorkflowDebugSubmissionRunner(
            cluster=cluster,
            env=env,
            current_user=current_user,
            headers=headers,
        )

    def _resolve_dsl_source(
        self,
        action: WorkflowDebugAction,
        conversation: ToolConversation | None,
    ) -> str:
        """Read the workflow DSL file referenced by ``action.dsl_path``.

        ``dsl_path`` is a workspace-relative path resolved against the
        conversation's working dir; it defaults to
        ``public_data/workflow_canvas/workflow.py``. Reads are confined to the
        workspace so a stray path cannot escape it.

        ``dsl_path`` 为相对工作区的路径，基于 conversation 的 working dir 解析，
        缺省为 ``public_data/workflow_canvas/workflow.py``；读取被限制在工作区内。
        """
        dsl_path = action.dsl_path or WORKFLOW_RELATIVE_PATH
        if conversation is None:
            raise ValueError(
                "Cannot read the workflow DSL file without an active conversation."
            )
        return read_workspace_text(cast(Any, conversation).workspace, dsl_path)

    def run(
        self,
        action: WorkflowDebugAction,
        conversation: ToolConversation | None = None,
    ) -> WorkflowDebugObservation:
        try:
            dsl_source = self._resolve_dsl_source(action, conversation)
        except ValueError as exc:
            return WorkflowDebugObservation.from_text(
                text=str(exc),
                status="Failed",
                attempt=0,
                max_attempts=DEFAULT_MAX_ATTEMPTS,
                is_error=True,
                error_log=str(exc),
            )
        observation = self._run_executor(
            WorkflowDebugSubmissionAction(
                note=action.note,
                dsl=dsl_source,
                name=action.name,
                reset_round=action.reset_round,
            ),
            conversation,
        )
        return _to_debug_observation(observation)


def create_workflow_debug_runner(
    *,
    cluster: str | None = None,
    env: str | None = None,
    current_user: object | None = None,
    headers: dict[str, str] | None = None,
    submission_runner: WorkflowDebugSubmissionRunner | None = None,
) -> WorkflowDebugRunner:
    return WorkflowDebugRunner(
        cluster=cluster,
        env=env,
        current_user=current_user,
        headers=headers,
        submission_runner=submission_runner,
    )


class WorkflowDebugExecutor(
    WorkflowDebugRunner, ToolExecutor[WorkflowDebugAction, WorkflowDebugObservation]
):
    def __init__(
        self,
        *,
        cluster: str | None = None,
        env: str | None = None,
        current_user: object | None = None,
        headers: dict[str, str] | None = None,
        run_executor: WorkflowDebugSubmissionRunner | None = None,
    ) -> None:
        super().__init__(
            cluster=cluster,
            env=env,
            current_user=current_user,
            headers=headers,
            submission_runner=run_executor,
        )

    def __call__(
        self,
        action: WorkflowDebugAction,
        conversation: ToolConversation | None = None,
    ) -> WorkflowDebugObservation:
        return self.run(action, conversation)


class WorkflowDebugTool(ToolDefinition[WorkflowDebugAction, WorkflowDebugObservation]):
    """Tool that submits a Pyromind workflow test/debug run asynchronously."""

    @classmethod
    def create(
        cls,
        conv_state: ToolState | None = None,  # noqa: ARG003
        **params: Any,
    ) -> Sequence[Self]:
        env = params.get("env", None)
        cluster = params.get("cluster", None)
        current_user = params.get("current_user", None)
        headers = params.get("headers", {})

        return [
            cls(
                description=TOOL_DESCRIPTION,
                action_type=WorkflowDebugAction,
                observation_type=WorkflowDebugObservation,
                executor=WorkflowDebugExecutor(
                    cluster=cluster,
                    env=env,
                    current_user=current_user,
                    headers=headers,
                ),
                annotations=ToolAnnotations(
                    title="workflow_debug",
                    readOnlyHint=False,
                    destructiveHint=False,
                    idempotentHint=False,
                    openWorldHint=True,
                ),
            )
        ]


register_tool(WorkflowDebugTool.name, WorkflowDebugTool)
