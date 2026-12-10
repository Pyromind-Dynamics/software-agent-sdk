from collections.abc import Callable, Sequence
from pathlib import Path

from harness_adapter.business_tool_host import (
    _MAX_DETAILS_BYTES as _MAX_DETAILS_BYTES,
    DEBUG_STATE_RELATIVE_PATH as DEBUG_STATE_RELATIVE_PATH,
    PLATFORM_SDK_TOOL_NAMES as PLATFORM_SDK_TOOL_NAMES,
    BusinessToolResult as BusinessToolResult,
    PlatformBusinessToolHost,
    RuntimeResourceProposer as RuntimeResourceProposer,
    ToolExecutionContext as ToolExecutionContext,
    _auth_token as _auth_token,
    _debug_attempts as _debug_attempts,
    _execution_target as _execution_target,
    _forward_headers as _forward_headers,
    _ToolConversationFacade as _ToolConversationFacade,
    sandbox_dataflow_environment as sandbox_dataflow_environment,
)
from harness_adapter.pi_adapter.persistence import PiSessionFiles
from harness_adapter.session_files import SessionFiles
from pyromind_runtime.application.pipeline_runs import PipelineRuns


class PyromindBusinessToolHost(PlatformBusinessToolHost):
    def __init__(
        self,
        skill_roots: Sequence[Path],
        *,
        skills_directory: Path | None = None,
        pipeline_runs: Callable[[str], PipelineRuns] | None = None,
    ) -> None:
        super().__init__(
            skill_roots,
            skills_directory=skills_directory,
            pipeline_runs=pipeline_runs,
            files_factory=PiSessionFiles,
        )

    @staticmethod
    def prepare_debug_budget(
        workspace_root: Path,
        *,
        files_factory: Callable[[Path], SessionFiles] = PiSessionFiles,
    ) -> Path:
        return PlatformBusinessToolHost.prepare_debug_budget(
            workspace_root, files_factory=files_factory
        )

    @staticmethod
    def reset_attempt_budget(
        workspace_root: Path,
        *,
        files_factory: Callable[[Path], SessionFiles] = PiSessionFiles,
    ) -> None:
        PlatformBusinessToolHost.reset_attempt_budget(
            workspace_root, files_factory=files_factory
        )
