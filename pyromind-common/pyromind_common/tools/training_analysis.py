"""Controlled Pi bridge for the existing training-analysis runtime."""

from __future__ import annotations

import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
from collections.abc import Sequence
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Self, cast

from pydantic import Field, model_validator

from pyromind_common.sdk.llm import TextContent
from pyromind_common.sdk.tool import (
    Action,
    Observation,
    ToolAnnotations,
    ToolDefinition,
    ToolExecutor,
    register_tool,
)
from pyromind_common.tools.utils.platform_env import (
    platform_endpoint,
    platform_headers,
    platform_portal_url,
)
from pyromind_common.tools.utils.workspace_staging import (
    WorkspaceStagingError,
    is_remote_workspace,
    publish_workspace_path,
    staged_remote_dir,
)
from pyromind_common.tools.workflow.validate_workflow_dsl import (
    PYROMIND_VALIDATE_HEADERS_STATE_KEY,
)


if TYPE_CHECKING:
    from pyromind_common.sdk.conversation.base import ToolConversation
    from pyromind_common.sdk.conversation.state import ToolState


_SENSITIVE_KEY = re.compile(
    r"(?:api[_-]?key|authorization|cookie|password|secret|token|"
    r"credential|private[_-]?key|access[_-]?key|refresh[_-]?token)",
    re.IGNORECASE,
)
_REDACTED_KEY = re.compile(
    r"(?:api[_-]?key|authorization|cookie|password|secret|token|"
    r"credential|private[_-]?key|access[_-]?key|refresh[_-]?token|cluster)",
    re.IGNORECASE,
)
_INLINE_CREDENTIAL = re.compile(
    r"((?:api[_-]?key|authorization|cookie|password|secret|token|cluster)"
    r"\s*[:=]\s*)"
    r"([^\s,;\"']+)",
    re.IGNORECASE,
)
_PRE_API_BASE = "https://pre-api-portal.pyromind.ai/std2/studio_api/"
_PROD_API_BASE = "https://api-portal.pyromind.ai/std2/studio_api/"


def _default_api_base(configured: str | None = None) -> str:
    if configured and configured.strip():
        return configured.strip()
    from_environment = os.environ.get("PYROMIND_API_BASE", "").strip()
    if from_environment:
        return from_environment
    return platform_endpoint(_PROD_API_BASE, _PRE_API_BASE)


def _safe_headers(headers: dict[str, Any]) -> dict[str, str]:
    """Keep non-secret forwarding headers in the persisted tool params."""
    return {
        str(name): str(value)
        for name, value in headers.items()
        if value is not None and not _SENSITIVE_KEY.search(str(name))
    }


def _payload_secrets(payload: Any, key: str = "") -> tuple[str, ...]:
    found: set[str] = set()
    if isinstance(payload, dict):
        for name, child in payload.items():
            name_text = str(name)
            if _REDACTED_KEY.search(name_text) and isinstance(child, str) and child:
                found.add(child)
            else:
                found.update(_payload_secrets(child, name_text))
    elif isinstance(payload, list):
        for child in payload:
            found.update(_payload_secrets(child, key))
    return tuple(sorted(found, key=len, reverse=True))


def _redact_text(value: str, payload: Any) -> str:
    for secret in _payload_secrets(payload):
        value = value.replace(secret, "[REDACTED]")
    return _INLINE_CREDENTIAL.sub(r"\1[REDACTED]", value)


def _redact_value(value: Any, payload: Any, key: str = "", depth: int = 0) -> Any:
    public_count = key in {
        "max_tokens",
        "max_new_tokens",
        "min_tokens",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
    }
    if public_count and isinstance(value, (int, float)) and not isinstance(value, bool):
        return value
    if _REDACTED_KEY.search(key):
        return "[REDACTED]"
    if depth >= 10:
        return "[TRUNCATED]"
    if isinstance(value, dict):
        return {
            str(name): _redact_value(child, payload, str(name), depth + 1)
            for name, child in list(value.items())[:200]
        }
    if isinstance(value, list):
        return [_redact_value(child, payload, key, depth + 1) for child in value[:1000]]
    if isinstance(value, str):
        return _redact_text(value, payload)[:100_000]
    return value


class TrainingAnalysisAction(Action):
    operation: Literal["probe", "analyze", "report", "artifacts"] = Field(
        description="Analysis operation to run."
    )
    task_id: str = Field(
        min_length=1,
        description=(
            "Numeric Pyromind platform task ID as a string, e.g. '1050', "
            "from a confirmed submission or product_versions run source."
        ),
    )
    training_node_id: str | None = Field(
        default=None, description="Select one training node when a task has several."
    )
    run_url: str | None = Field(
        default=None,
        description="Optional W&B run URL hint used while resolving task_id.",
    )
    data_source: str | None = Field(
        default=None,
        description="Optional data-source adapter name; omit to detect it from task.",
    )
    metric: str | None = Field(
        default=None,
        description="Optional primary metric key for analyze or report.",
    )
    keys: list[str] = Field(
        default_factory=list,
        max_length=20,
        description="Optional metric keys to inspect; at most 20.",
    )
    include_history: bool = Field(
        default=False,
        description=(
            "Return every metric point and the full run config. Defaults to a "
            "compact summary; enable only when individual points are needed."
        ),
    )
    output_path: str | None = Field(
        default=None,
        description=(
            "Report-only workspace-relative path under public_data/training-analysis/."
        ),
    )

    @model_validator(mode="after")
    def validate_target(self) -> Self:
        if not self.task_id.strip():
            raise ValueError("task_id is required")
        if self.operation != "analyze" and self.include_history:
            raise ValueError("include_history is only valid for operation=analyze")
        if self.operation != "report" and self.output_path is not None:
            raise ValueError("output_path is only valid for operation=report")
        if self.output_path is not None and not self.output_path.strip():
            raise ValueError("output_path must not be empty")
        return self


class TrainingAnalysisObservation(Observation):
    operation: Literal["probe", "analyze", "report", "artifacts"]
    target: dict[str, Any] = Field(default_factory=dict)
    result: dict[str, Any] = Field(default_factory=dict)
    report_path: str | None = None
    failure_stage: str | None = None
    error_code: str | None = None
    error_message: str | None = None


TOOL_DESCRIPTION = """Analyze a Pyromind training run through a controlled worker.

For checkpoint scores use checkpoint_status when available. Pending scores
come from the Eval callback. On a routine training callback use artifacts only
unless the user or plan requires W&B diagnostics. Use operation=artifacts to resolve
the executed output_path, discover same-step checkpoints/eval JSONL files,
and read checkpoint trainer_state counters and training_log_summary without W&B
or a separate shell scan. Use training_node_id when
multiple training nodes exist. Inspect returned samples before writing scoring code.
Use this tool for W&B metric discovery, loss/NaN/divergence/overfitting analysis,
four-stage reports, and run comparisons. Call operation=probe to discover keys,
operation=analyze for structured diagnostics, and operation=report to write a
Markdown report. Analyze returns compact curve/config summaries by default; set
include_history=true only when individual points or the full config are needed.
Compare runs by analyzing each task separately. Credentials are resolved from
the platform and never returned. Do not run the skill's Python scripts or access
W&B through terminal.
"""


class TrainingAnalysisExecutor(
    ToolExecutor[TrainingAnalysisAction, TrainingAnalysisObservation]
):
    def __init__(
        self,
        *,
        runtime_dir: str,
        api_base: str | None = None,
        headers: dict[str, str] | None = None,
        secret_headers: dict[str, str] | None = None,
        timeout_seconds: float = 180.0,
    ) -> None:
        self.runtime_dir = Path(runtime_dir).resolve()
        self.api_base = _default_api_base(api_base)
        self.headers = dict(headers or {})
        self.secret_headers = dict(secret_headers or {})
        timeout = float(timeout_seconds)
        if timeout <= 0:
            raise ValueError("timeout_seconds must be greater than 0")
        self.timeout_seconds = min(timeout, 600.0)
        self._lock = threading.Lock()
        self._process: subprocess.Popen[str] | None = None

    def __call__(
        self,
        action: TrainingAnalysisAction,
        conversation: ToolConversation | None = None,
    ) -> TrainingAnalysisObservation:
        if re.fullmatch(r"[0-9]+", action.task_id.strip()) is None:
            return self._error(
                action.operation,
                "input_resolution",
                "invalid_platform_task_id",
                "task_id must be the numeric platform task ID, not a workflow "
                "name or output directory. Retrieve it from the confirmed "
                "submission context or product_versions run source before retrying.",
            )
        if conversation is None:
            return self._error(
                action.operation,
                "context",
                "missing_context",
                "training_analysis requires a conversation",
            )
        workspace = cast(Any, conversation).workspace
        with ExitStack() as stack:
            host_root = _host_analysis_root(workspace, stack)
            observation = self._analyze(action, conversation, host_root)
            if action.operation == "artifacts" and not observation.is_error:
                observation = self._discover_artifacts(
                    observation, workspace, host_root
                )
            try:
                _publish_analysis_report(workspace, host_root, observation)
            except WorkspaceStagingError as exc:
                return self._error(
                    action.operation,
                    "workspace_publish",
                    "training_report_publish_failed",
                    str(exc),
                )
            return observation

    def _discover_artifacts(
        self,
        observation: TrainingAnalysisObservation,
        workspace: Any,
        host_root: Path,
    ) -> TrainingAnalysisObservation:
        source = (self.runtime_dir / "training_artifacts.py").read_text()
        discovered = deepcopy(observation.result)
        marker = "__TRAINING_ARTIFACTS__:"
        storage_mount = (
            str(workspace.storage_path)
            if is_remote_workspace(workspace)
            else str(host_root)
        )
        for node in discovered.get("training_nodes", []):
            if not node.get("output_path"):
                continue
            call = (
                "\nprint("
                + repr(marker)
                + " + json.dumps(discover("
                + repr(node["output_path"])
                + ", mount="
                + repr(storage_mount)
                + ", base_model="
                + repr(
                    node.get("inputs", {}).get("base_model")
                    or node.get("inputs", {}).get("model_path")
                )
                + ")))"
            )
            try:
                if is_remote_workspace(workspace):
                    result = workspace.execute_command(
                        "python3 -c " + shlex.quote(source + call),
                        timeout=self.timeout_seconds,
                    )
                    code, stdout, stderr = (
                        result.exit_code,
                        result.stdout,
                        result.stderr,
                    )
                else:
                    result = subprocess.run(
                        [sys.executable, "-c", source + call],
                        cwd=host_root,
                        capture_output=True,
                        text=True,
                        timeout=self.timeout_seconds,
                        check=False,
                    )
                    code, stdout, stderr = (
                        result.returncode,
                        result.stdout,
                        result.stderr,
                    )
                if code != 0:
                    raise ValueError(str(stderr or stdout)[-1000:])
                payload = next(
                    (
                        line.removeprefix(marker)
                        for line in stdout.splitlines()
                        if line.startswith(marker)
                    ),
                    "",
                )
                artifacts = json.loads(payload)
                if not isinstance(artifacts, dict):
                    raise ValueError("Artifact discovery returned a non-object result")
                node.update(artifacts)
            except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
                node.setdefault("issues", []).append(
                    f"artifact_discovery_failed: {exc}"
                )
        return observation.model_copy(
            update={
                "result": discovered,
                "content": [
                    TextContent(text=json.dumps(discovered, ensure_ascii=False))
                ],
            }
        )

    def _analyze(
        self,
        action: TrainingAnalysisAction,
        conversation: ToolConversation,
        host_root: Path,
    ) -> TrainingAnalysisObservation:
        payload: dict[str, Any]
        try:
            payload = self._payload(action, conversation, host_root)
        except ValueError as exc:
            message = str(exc)
            if "required secret header" in message:
                return self._error(
                    action.operation,
                    "credentials",
                    "training_credentials_unavailable",
                    message,
                )
            return self._error(
                action.operation,
                "input_resolution",
                "invalid_training_target",
                message,
            )
        worker = self.runtime_dir / "training_analysis_worker.py"
        if not worker.is_file():
            return self._error(
                action.operation,
                "runtime_dependency",
                "training_worker_missing",
                f"Training worker does not exist: {worker}",
            )
        process: subprocess.Popen[str] | None = None
        try:
            process = subprocess.Popen(
                [sys.executable, str(worker)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=str(host_root),
                env=_worker_environment(),
                start_new_session=True,
            )
            with self._lock:
                self._process = process
            stdout, stderr = process.communicate(
                json.dumps(payload, ensure_ascii=False), timeout=self.timeout_seconds
            )
        except OSError as exc:
            return self._error(
                action.operation,
                "runtime_dependency",
                "training_worker_start_failed",
                f"Could not start training worker: {type(exc).__name__}: {exc}",
            )
        except subprocess.TimeoutExpired:
            self.interrupt()
            # Drain pipes after terminating the process group so a worker child
            # cannot keep the parent's descriptors or become a zombie.
            if process is not None:
                try:
                    process.communicate(timeout=1)
                except (OSError, ValueError, subprocess.TimeoutExpired):
                    self.interrupt()
            return self._error(
                action.operation,
                "timeout",
                "training_analysis_timeout",
                f"Training analysis exceeded {self.timeout_seconds:g} seconds",
            )
        finally:
            with self._lock:
                self._process = None
        if process is None:
            return self._error(
                action.operation,
                "runtime_dependency",
                "training_worker_start_failed",
                "Training worker process was not created",
            )
        try:
            value = json.loads(stdout)
        except (json.JSONDecodeError, TypeError):
            return self._error(
                action.operation,
                "worker_execution",
                "invalid_worker_output",
                _redact_text(
                    str(stderr or "Training worker returned invalid JSON"), payload
                )[:2000],
            )
        if not isinstance(value, dict):
            return self._error(
                action.operation,
                "worker_execution",
                "invalid_worker_output",
                "Training worker returned a non-object result",
            )
        if process.returncode != 0 or value.get("ok") is not True:
            return self._error(
                action.operation,
                _redact_text(
                    str(value.get("failure_stage") or "worker_execution"), payload
                )[:100],
                _redact_text(
                    str(value.get("error_code") or "training_analysis_failed"),
                    payload,
                )[:200],
                _redact_text(
                    str(
                        value.get("error_message")
                        or stderr
                        or "Training analysis failed"
                    ),
                    payload,
                )[:2000],
            )
        target = (
            _redact_value(value.get("target"), payload)
            if isinstance(value.get("target"), dict)
            else {}
        )
        result = (
            _redact_value(value.get("result"), payload)
            if isinstance(value.get("result"), dict)
            else {}
        )
        raw_report_path = value.get("report_path")
        report_path = (
            _redact_text(raw_report_path, payload)[:1000]
            if isinstance(raw_report_path, str)
            else None
        )
        text = json.dumps(
            {
                "operation": action.operation,
                "target": target,
                "result": result,
                "report_path": report_path,
            },
            ensure_ascii=False,
            indent=2,
        )
        return TrainingAnalysisObservation.from_text(
            text=text,
            operation=action.operation,
            target=target,
            result=result,
            report_path=report_path,
        )

    def interrupt(self) -> None:
        with self._lock:
            process = self._process
        if process is None:
            return
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        except OSError:
            return
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except OSError:
                pass
            try:
                process.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                pass

    def close(self) -> None:
        self.interrupt()

    def _payload(
        self,
        action: TrainingAnalysisAction,
        conversation: ToolConversation,
        host_root: Path,
    ) -> dict[str, Any]:
        output_path = self._output_path(action, host_root)
        state = cast("ToolState", conversation.state)
        headers = _safe_headers(self.headers)
        raw_headers = (getattr(state, "agent_state", None) or {}).get(
            PYROMIND_VALIDATE_HEADERS_STATE_KEY
        )
        if isinstance(raw_headers, dict):
            headers.update(_safe_headers(raw_headers))
        secret_registry = getattr(state, "secret_registry", None)
        for name, secret_name in self.secret_headers.items():
            value = (
                secret_registry.get_secret_value(secret_name)
                if secret_registry is not None
                else None
            )
            if not value:
                raise ValueError(f"required secret header is unavailable: {name}")
            headers[name] = value
        return {
            "operation": action.operation,
            "task_id": action.task_id.strip(),
            "training_node_id": action.training_node_id,
            "run_url": action.run_url,
            "data_source": action.data_source,
            "metric": action.metric,
            "keys": action.keys,
            "include_history": action.include_history,
            "output_path": str(output_path) if output_path else None,
            "output_relative": (
                output_path.relative_to(host_root).as_posix() if output_path else None
            ),
            "api_base": platform_portal_url(self.api_base, headers),
            "headers": platform_headers(headers),
        }

    @staticmethod
    def _output_path(action: TrainingAnalysisAction, workspace: Path) -> Path | None:
        if action.operation != "report":
            return None
        identifier = (
            "".join(
                char if char.isalnum() or char in "-_" else "-"
                for char in (action.task_id or action.run_url or "run")
            )[-120:]
            or "run"
        )
        relative = Path(
            action.output_path
            or f"public_data/training-analysis/{identifier}/report.md"
        )
        if relative.is_absolute():
            raise ValueError("output_path must be workspace-relative")
        if ".." in relative.parts:
            raise ValueError(
                "output_path must stay under public_data/training-analysis"
            )
        current = workspace
        for part in relative.parts:
            if part == ".":
                continue
            if part == "..":
                current = current.parent
                continue
            current /= part
            if current.is_symlink():
                raise ValueError(
                    "output_path must not traverse symbolic links under "
                    "public_data/training-analysis"
                )
        root = (workspace / "public_data" / "training-analysis").resolve()
        target = (workspace / relative).resolve()
        if (
            not root.is_relative_to(workspace)
            or target == root
            or not target.is_relative_to(workspace)
            or not target.is_relative_to(root)
        ):
            raise ValueError(
                "output_path must stay under public_data/training-analysis"
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        return target

    @staticmethod
    def _error(
        operation: Literal["probe", "analyze", "report", "artifacts"],
        stage: str,
        code: str,
        message: str,
    ) -> TrainingAnalysisObservation:
        message = message[:2000]
        return TrainingAnalysisObservation.from_text(
            text=f"failure_stage={stage}\nerror_code={code}\nerror_message={message}",
            is_error=True,
            operation=operation,
            failure_stage=stage,
            error_code=code,
            error_message=message,
        )


class TrainingAnalysisTool(
    ToolDefinition[TrainingAnalysisAction, TrainingAnalysisObservation]
):
    @classmethod
    def create(
        cls,
        conv_state: ToolState | None = None,  # noqa: ARG003
        **params: Any,
    ) -> Sequence[Self]:
        runtime_dir = params.pop("runtime_dir", "")
        if not runtime_dir:
            runtime_dir = str(
                Path(__file__).resolve().parents[3]
                / ".agents"
                / "skills"
                / "training-analysis"
                / "scripts"
            )
        executor = TrainingAnalysisExecutor(
            runtime_dir=str(runtime_dir),
            api_base=params.pop("api_base", None),
            headers=params.pop("headers", None),
            secret_headers=params.pop("secret_headers", None),
            timeout_seconds=float(params.pop("timeout_seconds", 180.0)),
        )
        if params:
            raise ValueError(
                f"TrainingAnalysisTool got unknown params: {', '.join(sorted(params))}"
            )
        return [
            cls(
                description=TOOL_DESCRIPTION,
                action_type=TrainingAnalysisAction,
                observation_type=TrainingAnalysisObservation,
                executor=executor,
                annotations=ToolAnnotations(
                    title="training_analysis",
                    readOnlyHint=False,
                    destructiveHint=False,
                    idempotentHint=True,
                    openWorldHint=True,
                ),
            )
        ]


register_tool(TrainingAnalysisTool.name, TrainingAnalysisTool)


def _host_analysis_root(workspace: Any, stack: ExitStack) -> Path:
    """Host directory the training worker runs in.

    Local workspaces run in place. A remote (sandbox) workspace has no host
    filesystem, so the worker runs in a staging directory that mirrors the
    workspace and its report is published back afterwards.
    """
    if not is_remote_workspace(workspace):
        return Path(workspace.working_dir).resolve()
    return stack.enter_context(staged_remote_dir())


def _publish_analysis_report(
    workspace: Any,
    host_root: Path,
    observation: TrainingAnalysisObservation,
) -> None:
    """Copy a report the worker wrote into staging back into the workspace."""
    if observation.is_error or not is_remote_workspace(workspace):
        return
    relative = observation.report_path
    if not isinstance(relative, str) or not relative:
        return
    report = host_root / relative
    if not report.is_file():
        return
    publish_workspace_path(workspace, report, relative)


def _worker_environment() -> dict[str, str]:
    """Keep worker credentials exclusively in its short-lived stdin payload."""
    sensitive_fragments = (
        "API_KEY",
        "APIKEY",
        "AUTHORIZATION",
        "COOKIE",
        "PASSWORD",
        "SECRET",
        "TOKEN",
        "CREDENTIAL",
        "PRIVATE_KEY",
        "ACCESS_KEY",
        "REFRESH_TOKEN",
        "CLUSTER",
    )
    return {
        name: value
        for name, value in os.environ.items()
        if not any(fragment in name.upper() for fragment in sensitive_fragments)
    }
