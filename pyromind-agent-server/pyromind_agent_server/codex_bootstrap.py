from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from harness_adapter.business_tool_host import PlatformBusinessToolHost
from harness_adapter.codex_adapter.adapter import CodexAdapter
from harness_adapter.codex_adapter.platform_services import PlatformExecutionServices
from harness_adapter.codex_adapter.product_tools import ProductHooks
from harness_adapter.session_files import SessionFiles
from harness_adapter.submission_ledger import SubmissionReceipt
from pyromind_agent_server.profiles import ECHOMIND_PRODUCT_PROFILE
from pyromind_runtime.application.conversation_runtime import ConversationRuntime
from pyromind_runtime.application.pipeline_runs import PipelineRuns
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.task_correlation import TaskCorrelation
from pyromind_runtime.ports.harness import ResourceReporter


@dataclass(frozen=True, slots=True)
class CodexInstallation:
    adapter: CodexAdapter
    tools: PlatformBusinessToolHost
    hooks: ProductHooks

    def bind(self, runtime: ConversationRuntime) -> None:
        self.hooks.preparation = runtime.preparation_call
        self.hooks.revision = runtime.preparation_revision
        self.hooks.review = runtime.preparation_review
        self.hooks.sdk_context = runtime.platform_sdk_context
        self.hooks.plan_submission = runtime.bind_plan_submission
        self.hooks.graph_repair = runtime.graph_repair_proposal
        self.tools.set_workflow_preparer(runtime.prepare_workflow_execution)
        self.tools.project_reward = runtime.project_reward
        self.tools.evaluation_reward = runtime.evaluation_reward

        async def record(
            scope: str,
            receipt: SubmissionReceipt,
            correlation: TaskCorrelation,
            context: RequestContext,
        ) -> None:
            await runtime.platform_sdk_context(scope, context)
            runtime.register_external_task(
                scope,
                {
                    "task_id": receipt.task_id,
                    "kind": correlation.external_task_kind,
                    "status": receipt.status,
                    "correlation": correlation.model_dump(mode="json"),
                    "x_cluster": context.x_cluster,
                },
            )
            if correlation.execution is not None:
                await runtime.bind_plan_submission(
                    scope,
                    correlation.execution.task_id,
                    correlation.execution.attempt,
                    context,
                    platform_task_id=receipt.task_id,
                )

        self.hooks.record_receipt = record


def build_codex_installation(
    conversation_root: Path,
    *,
    pipeline_runs: Callable[[str], PipelineRuns],
    resource_reporter: ResourceReporter,
    platform_sdk_enabled: bool,
) -> CodexInstallation:
    configured = os.getenv("PYROMIND_SKILLS_PATH")
    candidates = (
        (Path(configured),)
        if configured
        else (
            Path(__file__).parents[1] / ".agents/skills",
            Path(__file__).parents[2] / ".agents/skills",
        )
    )
    skills = next((path for path in candidates if path.is_dir()), None)
    if skills is None:
        raise RuntimeError("Configured platform skills directory is missing")
    knowledge = Path(
        os.getenv("PYROMIND_KNOWLEDGE_BASE_PATH") or skills.parents[1] / "knowledge"
    )
    tools = PlatformBusinessToolHost(
        (),
        skills_directory=skills,
        pipeline_runs=pipeline_runs,
        files_factory=partial(SessionFiles, namespace="codex-tools"),
    )
    hooks = ProductHooks()
    services = PlatformExecutionServices(
        conversation_root,
        business_tools=tools,
        skills_directory=skills,
        knowledge_directory=knowledge if knowledge.is_dir() else None,
        hooks=hooks,
        platform_sdk_enabled=platform_sdk_enabled,
        resource_reporter=resource_reporter,
    )
    return CodexInstallation(
        CodexAdapter(
            conversation_root,
            services=services,
            public_reply_markers={
                ECHOMIND_PRODUCT_PROFILE.profile_id or "": "[[echomind:reply]]"
            },
        ),
        tools,
        hooks,
    )
