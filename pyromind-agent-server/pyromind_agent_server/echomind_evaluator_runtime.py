from __future__ import annotations

from pyromind_agent_server.echomind_graph_runs import TaskRun
from pyromind_agent_server.echomind_runtime_contracts import (
    RuntimeNodeExecutor,
    RuntimeStageContext,
    StageCancellationResult,
    StagePollResult,
    StagePreparationResult,
    StageSubmissionResult,
)
from pyromind_agent_server.echomind_train_runtime import (
    TrainRuntimeError,
    TrainRuntimeExecutor,
    TrainTaskState,
    TrainWorkflowBackend,
    TrainWorkflowSpec,
)
from pyromind_runtime.domain.context import RequestContext


EvaluatorRuntimeError = TrainRuntimeError
EvaluatorTaskState = TrainTaskState
EvaluatorWorkflowBackend = TrainWorkflowBackend
EvaluatorWorkflowSpec = TrainWorkflowSpec


class EvaluatorRuntimeExecutor(TrainRuntimeExecutor):
    def __init__(
        self,
        *,
        projects_root: str,
        backend: EvaluatorWorkflowBackend,
        request_context: RequestContext | None = None,
    ) -> None:
        super().__init__(
            projects_root=projects_root,
            backend=backend,
            request_context=request_context,
            provider="pyromind.studio.evaluation",
            output_port="eval_report",
            config_key="evaluator_runtime",
            task_name_prefix="echomind-eval",
            pending_task_name="echomind-eval-pending",
            runtime_name="Evaluator",
            output_input_name="eval_report_uri",
        )


class EvaluatorRuntimeRouter:
    def __init__(
        self, *, workflow: RuntimeNodeExecutor, platform: RuntimeNodeExecutor
    ) -> None:
        self.workflow = workflow
        self.platform = platform

    def _executor(self, context: RuntimeStageContext) -> RuntimeNodeExecutor:
        config = context.node.config.get("evaluator_runtime")
        if isinstance(config, dict) and config.get("provider") == (
            "pyromind.platform.evaluation"
        ):
            return self.platform
        return self.workflow

    def prepare(self, context: RuntimeStageContext) -> StagePreparationResult:
        return self._executor(context).prepare(context)

    def submit(
        self, context: RuntimeStageContext, task_run: TaskRun
    ) -> StageSubmissionResult:
        return self._executor(context).submit(context, task_run)

    def poll(self, context: RuntimeStageContext, task_run: TaskRun) -> StagePollResult:
        return self._executor(context).poll(context, task_run)

    def cancel(
        self, context: RuntimeStageContext, task_run: TaskRun
    ) -> StageCancellationResult:
        return self._executor(context).cancel(context, task_run)
