"""Shared Pyromind Studio workflow submission helpers."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field

import httpx
from pyromind_sdk import PyroMindAPIClient
from pyromind_sdk.client.models import (
    TrainingTaskCreateRequest,
    TrainingTaskCreateResponse,
)

from pyromind_common.platform.workflows import validate_sft_tracking
from pyromind_common.tools.utils.platform_env import (
    platform_client_route,
    platform_cluster_target,
    platform_headers,
)
from pyromind_common.tools.utils.pyromind_api_client import (
    get_api_key,
    get_cached_api_key,
    get_pyromind_api_client,
)
from pyromind_runtime.domain.task_correlation import TaskCorrelation, TaskOrigin
from pyromind_runtime.domain.workflow_execution import DatasetRecipeReceipt


PYROMIND_WORKFLOW_AUTH_TOKEN_SECRET = "auth_token"

_SHANGHAI_PIP_PREAMBLE = (
    "export PIP_INDEX_URL=http://mirrors.cloud.aliyuncs.com/pypi/simple/\n"
    "export PIP_TRUSTED_HOST=mirrors.cloud.aliyuncs.com\n"
)
_CUSTOM_COMMAND_NODES = (
    "CustomCommandCPUNode",
    "CustomCommandNode",
    "CustomCommandGPUNode",
)

# get_api_key raises httpx request errors while pyromind_sdk raises requests
# errors (OSError subclasses); both cover SSL EOF / connection resets, which
# a fresh attempt usually survives.
_TRANSIENT_NETWORK_ERRORS = (
    httpx.RequestError,
    httpx.RemoteProtocolError,
    OSError,
)


@dataclass
class WorkflowSubmissionScope:
    origin: TaskOrigin
    submissions: dict[str, TaskCorrelation] = field(default_factory=dict)
    direct_tasks: set[str] = field(default_factory=set)
    outcome_uncertain: bool = False
    on_submitted: Callable[[str, TaskCorrelation], None] | None = field(
        default=None, repr=False
    )
    on_credential: Callable[[str], None] | None = field(default=None, repr=False)


_current_correlation: ContextVar[TaskCorrelation | None] = ContextVar(
    "current_task_correlation", default=None
)


_current_dataset_recipe: ContextVar[DatasetRecipeReceipt | None] = ContextVar(
    "current_dataset_recipe", default=None
)


def current_dataset_recipe() -> DatasetRecipeReceipt | None:
    return _current_dataset_recipe.get()


def current_task_correlation() -> TaskCorrelation | None:
    return _current_correlation.get()


_submission_scope: ContextVar[WorkflowSubmissionScope | None] = ContextVar(
    "workflow_submission_scope", default=None
)
_resource_validator: ContextVar[Callable[[dict], None] | None] = ContextVar(
    "workflow_resource_validator", default=None
)


@contextmanager
def workflow_submission_scope(
    origin: TaskOrigin,
    *,
    resource_validator: Callable[[dict], None] | None = None,
    on_submitted: Callable[[str, TaskCorrelation], None] | None = None,
    on_credential: Callable[[str], None] | None = None,
) -> Iterator[WorkflowSubmissionScope]:
    scope = WorkflowSubmissionScope(
        origin, on_submitted=on_submitted, on_credential=on_credential
    )
    token = _submission_scope.set(scope)
    resource_token = _resource_validator.set(resource_validator)
    try:
        yield scope
    finally:
        _resource_validator.reset(resource_token)
        _submission_scope.reset(token)


class WorkflowTaskSubmissionError(RuntimeError):
    """Raised when Pyromind does not create a workflow task."""


class WorkflowResourceValidationError(ValueError):
    """资源检查未通过，尚未调用平台创建任务。"""


def _capture_submission(
    operation: Callable[[], TrainingTaskCreateResponse],
    scope: WorkflowSubmissionScope | None,
) -> TrainingTaskCreateResponse:
    try:
        response = operation()
        if response is None or not response.task_id:
            raise WorkflowTaskSubmissionError("Workflow create returned no task ID")
        return response
    except Exception:
        if scope is not None:
            scope.outcome_uncertain = True
        raise


def _retry_transient[T](
    operation: Callable[[], T], *, attempts: int = 3, delay: float = 1.0
) -> T:
    for attempt in range(attempts):
        try:
            return operation()
        except _TRANSIENT_NETWORK_ERRORS:
            if attempt == attempts - 1:
                raise
            time.sleep(delay * 2**attempt)
    raise AssertionError("unreachable")


def create_workflow_api_client(
    *,
    env: str | None,
    cluster: str | None,
    auth_token: str | None,
    headers: dict[str, str],
    timeout: int = 30,
    cache_access_key: bool = False,
) -> PyroMindAPIClient:
    """Create the authenticated client used by every workflow-producing tool."""
    if not auth_token:
        raise ValueError("API key is required.")
    route = platform_client_route(headers, cluster=cluster, env=env)
    env, _ = platform_cluster_target(route)

    resolve_key = get_cached_api_key if cache_access_key else get_api_key
    access_key = _retry_transient(
        lambda: resolve_key(
            env=env,
            auth_token=auth_token,
            origin_headers=platform_headers(headers, route=route),
            timeout=timeout,
        )
    )
    scope = _submission_scope.get()
    if scope is not None and scope.on_credential is not None:
        scope.on_credential(access_key)
    return get_pyromind_api_client(
        env=env,
        cluster=route,
        api_key=access_key,
        timeout=timeout,
        max_retries=0,
    )


def _workflow_for_cluster(workflow: dict, route: str) -> dict:
    if platform_cluster_target(route)[1] != "cn-east-1":
        return workflow
    if not isinstance(workflow.get("nodes"), list):
        return workflow

    prepared = deepcopy(workflow)
    for node in prepared["nodes"]:
        data = node.get("data") if isinstance(node, dict) else None
        if (
            not isinstance(data, dict)
            or data.get("nodeType") not in _CUSTOM_COMMAND_NODES
        ):
            continue
        config = data.get("config")
        if not isinstance(config, dict):
            continue
        command = config.get("command")
        if (
            isinstance(command, str)
            and command.strip()
            and not command.startswith(_SHANGHAI_PIP_PREAMBLE)
        ):
            config["command"] = _SHANGHAI_PIP_PREAMBLE + command
    return prepared


def submit_workflow_task(
    *,
    client: PyroMindAPIClient,
    workflow: dict,
    name: str,
    conversation_id: str,
    test_mode: bool = False,
    task_kind: str = "workflow_run",
    origin: TaskOrigin | None = None,
    retry_create: bool = False,
    correlation: TaskCorrelation | None = None,
    submission_handler: Callable[[dict, str, str | None], TrainingTaskCreateResponse]
    | None = None,
    source_code: str | None = None,
    dataset_recipe: DatasetRecipeReceipt | None = None,
) -> TrainingTaskCreateResponse:
    """Submit a Studio task carrying the caller's return address as JSON text."""
    workflow = _workflow_for_cluster(workflow, str(client.studio.cluster))
    validate_sft_tracking(workflow)
    scope = _submission_scope.get()
    recipient = origin or (scope.origin if scope else TaskOrigin())
    address = TaskCorrelation(
        conversation_id=conversation_id,
        task_kind="workflow_debug" if test_mode else task_kind,
        **recipient.model_dump(),
    )
    if correlation is None:
        correlation = address
    elif (
        correlation.conversation_id != address.conversation_id
        or correlation.task_kind != address.task_kind
        or correlation.origin != address.origin
    ):
        raise ValueError("Workflow return address does not match the submission")
    if submission_handler is not None and not test_mode:
        token = _current_correlation.set(correlation)
        recipe_token = _current_dataset_recipe.set(dataset_recipe)
        # 受托的 Runtime 会检查解析后的实际定义，不能在写回执后重复检查。
        resource_token = _resource_validator.set(None)
        try:
            response = _capture_submission(
                lambda: submission_handler(workflow, name, source_code), scope
            )
        finally:
            _resource_validator.reset(resource_token)
            _current_correlation.reset(token)
            _current_dataset_recipe.reset(recipe_token)
    else:
        validator = _resource_validator.get()
        if validator is not None:
            try:
                validator(workflow)
            except Exception as exc:
                raise WorkflowResourceValidationError(str(exc)) from exc
        request = TrainingTaskCreateRequest(
            name=name, workflow=workflow, out_id=correlation.to_out_id()
        )
        response = _capture_submission(
            lambda: (
                _retry_transient(lambda: client.studio.create(request))
                if retry_create
                else client.studio.create(request)
            ),
            scope,
        )
    if scope is not None:
        scope.submissions[str(response.task_id)] = correlation
        if submission_handler is None or test_mode:
            scope.direct_tasks.add(str(response.task_id))
        if scope.on_submitted is not None:
            try:
                scope.on_submitted(str(response.task_id), correlation)
            except Exception:
                scope.outcome_uncertain = True
                raise
    return response
