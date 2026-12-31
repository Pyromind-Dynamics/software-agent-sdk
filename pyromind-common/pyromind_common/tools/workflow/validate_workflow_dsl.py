from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import TYPE_CHECKING, Any, Literal, Self, cast

import httpx
from pydantic import BaseModel, Field, model_validator
from pydantic.json_schema import SkipJsonSchema
from rich.text import Text

from pyromind_common.platform.scene_core import prepare_debug_workflow
from pyromind_common.sdk.tool.registry import register_tool
from pyromind_common.sdk.tool.tool import (
    Action,
    Observation,
    ToolAnnotations,
    ToolDefinition,
    ToolExecutor,
)
from pyromind_common.tools.utils.platform_env import (
    platform_endpoint,
    platform_headers,
    platform_portal_url,
)
from pyromind_common.tools.utils.workspace_files import read_workspace_text
from pyromind_common.tools.workflow.constants import WORKFLOW_RELATIVE_PATH


if TYPE_CHECKING:
    from pyromind_common.sdk.conversation.base import ToolConversation
    from pyromind_common.sdk.conversation.state import ToolState


PRE_VALIDATE_URL = (
    "https://pre-api-portal.pyromind.ai/std2/studio_api/api/workflows/dsl/validate"
)
PROD_VALIDATE_URL = (
    "https://api-portal.pyromind.ai/std2/studio_api/api/workflows/dsl/validate"
)
PYROMIND_VALIDATE_AUTH_COOKIE_SECRET = "PYROMIND_VALIDATE_AUTH_COOKIE"
PYROMIND_VALIDATE_HEADERS_STATE_KEY = "pyromind_validate_workflow_dsl_headers"
_MAX_DSL_FILE_BYTES = 2 * 1024 * 1024


def _default_validate_url(env: str | None = None) -> str:
    return platform_endpoint(PROD_VALIDATE_URL, PRE_VALIDATE_URL, env)


DEFAULT_VALIDATE_URL = _default_validate_url()


_ISSUE_DETAIL_DESCRIPTION = (
    "Additional backend metadata for locating or debugging the issue. "
    "DSL parse details can include line, column, and raw_error. "
    "Workflow location details can include location, raw_message, source, "
    "and target. DSL source mapping can include target_node_line "
    "and source_node_line as 1-based line numbers in the original DSL. "
    "node_code is the DSL statement for issue.node_id. target_node_code is "
    "the DSL statement for the affected target node, usually the same as "
    "node_code for node-level errors. source_node_code is the DSL statement "
    "for the source node in edge or type validation errors. "
    "Edge and type validation details can include source_node_id, "
    "target_node_id, source_handle, target_handle, available_outputs, "
    "available_inputs, source_types, and target_types."
)

_NON_RETRYABLE_TRANSPORT_GUIDANCE = (
    "retryable=false for this request. "
    "Do not use terminal commands to probe credentials."
)


class WorkflowValidationIssue(BaseModel):
    code: str | None = Field(
        default=None,
        description=(
            "Machine-readable validation issue code, such as DSL_PARSE_FAILED, "
            "NODE_NOT_FOUND, EDGE_HANDLE_INVALID, or TYPE_INCOMPATIBLE."
        ),
    )
    level: str | None = Field(
        default=None,
        description=(
            "Issue severity from the validator. Backend values are error or warning."
        ),
    )
    workflow_id: str | None = Field(
        default=None,
        description="Workflow id associated with the validation issue.",
    )
    node_id: str | None = Field(
        default=None,
        description="Workflow node id associated with the issue, when available.",
    )
    node_type: str | None = Field(
        default=None,
        description="Workflow node type associated with the issue, when available.",
    )
    node_name: str | None = Field(
        default=None,
        description="Workflow node display name associated with the issue.",
    )
    edge_id: str | None = Field(
        default=None,
        description="Workflow edge id associated with the issue, when available.",
    )
    field: str | None = Field(
        default=None,
        description="Affected parameter or location in the workflow.",
    )
    message: str | None = Field(
        default=None,
        description="Human-readable validation issue message from the backend.",
    )
    source: str | None = Field(
        default=None,
        description="Validation layer, such as dsl, platform, or k8s.",
    )
    detail: dict[str, Any] = Field(
        default_factory=dict,
        description=_ISSUE_DETAIL_DESCRIPTION,
    )


class ValidateWorkflowDslAction(Action):
    dsl_path: str | None = Field(
        default=None,
        description=(
            "Optional workspace-relative path to a Python workflow DSL file. "
            f"Defaults to `{WORKFLOW_RELATIVE_PATH}`, the canonical "
            "conversation workflow, so omit it unless validating another file. "
            "Absolute paths, parent traversal, and symlinks are rejected."
        ),
    )
    # Remote workspaces may resolve the source before invoking the executor.
    dsl: SkipJsonSchema[str | None] = Field(default=None, exclude=True)
    name: str = Field(default="workflow", description="Workflow name.")
    test_mode: bool = Field(
        default=False,
        description=(
            "Validate for debugging without submitting or consuming a debug attempt. "
            "Use the resulting receipt only with a debug budget."
        ),
    )

    @model_validator(mode="after")
    def validate_source(self) -> ValidateWorkflowDslAction:
        if self.dsl_path is not None and self.dsl is not None:
            raise ValueError("pass at most one of dsl_path or dsl")
        return self

    @property
    def visualize(self) -> Text:
        content = Text()
        content.append("Validate workflow DSL: ", style="bold blue")
        content.append(self.name)
        return content


class ValidateWorkflowDslObservation(Observation):
    success: bool | None = Field(
        default=None,
        description=(
            "Top-level BizResponse.success from the validation API. True means the "
            "API request was handled; check valid for workflow correctness."
        ),
    )
    valid: bool | None = Field(
        default=None,
        description=(
            "data.valid from WorkflowValidationResult. True means the DSL passed "
            "SDK and platform workflow validation."
        ),
    )
    workflow_id: str | None = Field(
        default=None,
        description="data.workflow_id from WorkflowValidationResult.",
    )
    errors: list[WorkflowValidationIssue] = Field(
        default_factory=list,
        description=(
            "Blocking validation issues from data.errors. Non-empty errors mean "
            "valid is false."
        ),
    )
    warnings: list[WorkflowValidationIssue] = Field(
        default_factory=list,
        description=(
            "Non-blocking validation issues from data.warnings. Warnings can be "
            "present even when valid is true."
        ),
    )
    message: str | None = Field(
        default=None,
        description="Top-level BizResponse.message from the validation API.",
    )
    error_code: str | None = Field(
        default=None,
        description="Top-level BizResponse.error_code from the validation API.",
    )
    raw_response: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Full raw BizResponse JSON returned by the validation API, including "
            "success, data, message, and error_code."
        ),
    )
    retryable: bool = Field(
        default=False,
        description=(
            "Whether retrying the same validation request may recover from a "
            "transient transport failure. True for request errors and 408/429/5xx."
        ),
    )
    failure_stage: (
        Literal["transport", "dsl_parse", "sdk_schema", "platform_schema"] | None
    ) = Field(
        default=None,
        description=(
            "Stage that failed: transport, DSL parsing, SDK workflow schema, or "
            "platform workflow schema. None when validation passes or no stage "
            "can be determined."
        ),
    )

    @property
    def visualize(self) -> Text:
        content = Text()
        if self.is_error:
            content.append("Workflow DSL validation failed", style="bold red")
        elif self.valid is True:
            content.append("Workflow DSL is valid", style="bold green")
        elif self.valid is False:
            content.append("Workflow DSL is invalid", style="bold yellow")
        else:
            content.append("Workflow DSL validation result", style="bold blue")
        if self.workflow_id:
            content.append(f" ({self.workflow_id})")
        if self.errors:
            content.append(f"\nErrors: {len(self.errors)}")
        if self.warnings:
            content.append(f"\nWarnings: {len(self.warnings)}")
        return content


TOOL_DESCRIPTION = """Validate a Python workflow DSL file without starting a task.
Use the default workflow.py or pass dsl_path and the workflow name. Check valid
even when the call succeeds. Fix the indicated DSL line, variable or parameter
and validate again after editing. Avoid repeating the request when retryable=false
and do not use terminal commands to probe credentials.
For an explicitly requested debug run set test_mode=true. Validation consumes no
debug attempts. For SDK submission pass validated_workflow_path unchanged to
submit_validated_workflow or its first prediction Init wrapper
submit_prediction_init. Do not open or edit this receipt.
"""


def _python_dsl(source: str, path: str | None) -> str:
    text = source.removeprefix("\ufeff")
    if text.lstrip().startswith(("{", "[")) or (path or "").lower().endswith(".json"):
        raise ValueError("Provide Python workflow DSL in workflow.py.")
    return text


class ValidateWorkflowDslExecutor(ToolExecutor):
    def __init__(
        self,
        endpoint_url: str | None = None,
        headers: Mapping[str, str] | None = None,
        secret_headers: Mapping[str, str] | None = None,
        timeout: float = 30.0,
        *,
        env: str | None = None,
    ) -> None:
        self._endpoint_url = endpoint_url or _default_validate_url(env)
        self._headers = dict(headers or {})
        self._secret_headers = dict(secret_headers or {})
        self._timeout = timeout

    def __call__(
        self,
        action: ValidateWorkflowDslAction,
        conversation: ToolConversation | None = None,
    ) -> ValidateWorkflowDslObservation:
        try:
            dsl = self._resolve_dsl(action, conversation)
        except ValueError as exc:
            return ValidateWorkflowDslObservation.from_text(
                text=str(exc),
                is_error=True,
            )

        headers = {
            "accept": "*/*",
            "content-type": "application/json",
            **self._headers,
        }
        try:
            headers.update(self._resolve_conversation_headers(conversation))
            headers.update(self._resolve_secret_headers(conversation))
        except ValueError as exc:
            return ValidateWorkflowDslObservation.from_text(
                text=str(exc),
                is_error=True,
            )
        return self._validate_structure(action, dsl, headers)

    def _validate_structure(
        self,
        action: ValidateWorkflowDslAction,
        dsl: str,
        headers: Mapping[str, str],
        client: httpx.Client | None = None,
    ) -> ValidateWorkflowDslObservation:
        try:
            post = client.post if client is not None else httpx.post
            response = post(
                platform_portal_url(self._endpoint_url, headers),
                headers=platform_headers(headers),
                json={"name": action.name, "dsl": dsl},
                timeout=self._timeout,
            )
        except httpx.RequestError as exc:
            return ValidateWorkflowDslObservation.from_text(
                text=(
                    "Failed to call workflow DSL validation API: "
                    f"{type(exc).__name__}: {exc}"
                ),
                is_error=True,
                retryable=True,
                failure_stage="transport",
            )

        if response.status_code >= 400:
            retryable = _is_retryable_http_status(response.status_code)
            guidance = "" if retryable else f"\n{_NON_RETRYABLE_TRANSPORT_GUIDANCE}"
            return ValidateWorkflowDslObservation.from_text(
                text=(
                    "Workflow DSL validation API returned HTTP "
                    f"{response.status_code}: {_truncate_response_text(response.text)}"
                    f"{guidance}"
                ),
                is_error=True,
                retryable=retryable,
                failure_stage="transport",
            )

        try:
            payload = response.json()
        except json.JSONDecodeError as exc:
            return ValidateWorkflowDslObservation.from_text(
                text=(
                    "Workflow DSL validation API returned invalid JSON: "
                    f"{exc.msg}\n{_NON_RETRYABLE_TRANSPORT_GUIDANCE}"
                ),
                is_error=True,
                failure_stage="transport",
            )

        if not isinstance(payload, dict):
            return ValidateWorkflowDslObservation.from_text(
                text=(
                    "Workflow DSL validation API returned a non-object JSON payload.\n"
                    f"{_NON_RETRYABLE_TRANSPORT_GUIDANCE}"
                ),
                is_error=True,
                failure_stage="transport",
            )

        observation = _observation_from_payload(payload)
        if not action.test_mode or observation.valid is not True:
            return observation
        prepared_payload = deepcopy(payload)
        data = prepared_payload.get("data")
        workflow = data.get("workflow") if isinstance(data, dict) else None
        if not isinstance(workflow, dict):
            return ValidateWorkflowDslObservation.from_text(
                text="Validation returned no definition for test-mode preparation.",
                valid=False,
                is_error=True,
                failure_stage="platform_schema",
            )
        assert isinstance(data, dict)
        try:
            data["workflow"] = prepare_debug_workflow(workflow)
        except ValueError as exc:
            return ValidateWorkflowDslObservation.from_text(
                text=str(exc),
                valid=False,
                is_error=True,
                failure_stage="platform_schema",
            )
        return _observation_from_payload(prepared_payload)

    def _resolve_dsl(
        self,
        action: ValidateWorkflowDslAction,
        conversation: ToolConversation | None,
    ) -> str:
        if action.dsl is not None:
            return _python_dsl(action.dsl, None)
        dsl_path = action.dsl_path or WORKFLOW_RELATIVE_PATH
        if conversation is None:
            raise ValueError(
                "Cannot read a workflow DSL path without an active conversation "
                "workspace."
            )

        source = read_workspace_text(
            cast(Any, conversation).workspace,
            dsl_path,
            max_bytes=_MAX_DSL_FILE_BYTES,
            reject_symlinks=True,
        )
        return _python_dsl(source, dsl_path)

    def _resolve_secret_headers(
        self,
        conversation: ToolConversation | None,
    ) -> dict[str, str]:
        secret_headers = dict(self._secret_headers)
        if conversation is not None:
            state = cast("ToolState", conversation.state)
            secret_registry = state.secret_registry
            if secret_registry.get_secret_value(PYROMIND_VALIDATE_AUTH_COOKIE_SECRET):
                secret_headers.setdefault(
                    "cookie", PYROMIND_VALIDATE_AUTH_COOKIE_SECRET
                )
        if not secret_headers:
            return {}
        if conversation is None:
            raise ValueError(
                "Cannot resolve validation API header secrets without an active "
                "conversation."
            )

        resolved: dict[str, str] = {}
        state = cast("ToolState", conversation.state)
        secret_registry = state.secret_registry
        for header_name, secret_name in secret_headers.items():
            value = secret_registry.get_secret_value(secret_name)
            if not value:
                raise ValueError(
                    f"Secret '{secret_name}' required for validation API header "
                    f"'{header_name}' was not found."
                )
            resolved[header_name] = value
        return resolved

    def _resolve_conversation_headers(
        self,
        conversation: ToolConversation | None,
    ) -> dict[str, str]:
        if conversation is None:
            return {}

        state = cast("ToolState", conversation.state)
        headers = state.agent_state.get(PYROMIND_VALIDATE_HEADERS_STATE_KEY)
        if not isinstance(headers, dict):
            return {}
        return {
            str(name): str(value)
            for name, value in headers.items()
            if value is not None
        }


class ValidateWorkflowDslTool(
    ToolDefinition[ValidateWorkflowDslAction, ValidateWorkflowDslObservation]
):
    """Tool for validating Pyromind workflow DSL through the platform API."""

    @classmethod
    def create(
        cls,
        conv_state: ToolState | None = None,  # noqa: ARG003
        **params: Any,
    ) -> Sequence[Self]:
        endpoint_url = str(params.pop("endpoint_url", _default_validate_url()))
        headers = params.pop("headers", None)
        secret_headers = params.pop("secret_headers", None)
        timeout = float(params.pop("timeout", 30.0))
        if params:
            names = ", ".join(sorted(params))
            raise ValueError(f"ValidateWorkflowDslTool got unknown params: {names}")
        if not endpoint_url.strip():
            raise ValueError("endpoint_url must be a non-empty string")
        if timeout <= 0:
            raise ValueError("timeout must be greater than 0")
        if headers is not None and not isinstance(headers, dict):
            raise ValueError("headers must be a dictionary when provided")
        if secret_headers is not None and not isinstance(secret_headers, dict):
            raise ValueError("secret_headers must be a dictionary when provided")

        normalized_headers = (
            {str(k): str(v) for k, v in headers.items()} if headers else None
        )
        normalized_secret_headers = (
            {str(k): str(v) for k, v in secret_headers.items()}
            if secret_headers
            else None
        )

        return [
            cls(
                description=TOOL_DESCRIPTION,
                action_type=ValidateWorkflowDslAction,
                observation_type=ValidateWorkflowDslObservation,
                executor=ValidateWorkflowDslExecutor(
                    endpoint_url=endpoint_url,
                    headers=normalized_headers,
                    secret_headers=normalized_secret_headers,
                    timeout=timeout,
                ),
                annotations=ToolAnnotations(
                    title="validate_workflow_dsl",
                    readOnlyHint=True,
                    destructiveHint=False,
                    idempotentHint=True,
                    openWorldHint=True,
                ),
            )
        ]


def _grpo_issues(workflow: dict[str, Any]) -> list[WorkflowValidationIssue]:
    nodes = {n["id"]: n.get("data", {}) for n in workflow.get("nodes") or []}
    sources = {
        (e["target"], e["targetHandle"]): e["source"]
        for e in workflow.get("edges") or []
        if "targetHandle" in e
    }

    def literal(node_id: str | None, kind: str, field: str) -> int | None:
        data = nodes.get(node_id, {})
        if data.get("nodeType") != kind or (node_id, field) in sources:
            return None
        value = data.get("config", {}).get(field)
        return value if type(value) is int and value > 0 else None

    def missing_vision_collator(dataset_id: str) -> bool:
        dataset = nodes.get(dataset_id, {})
        kind = sources.get((dataset_id, "dataset_kind_config"))
        if (
            dataset.get("nodeType") != "DatasetConfigBuilderNode"
            or nodes.get(kind, {}).get("nodeType") != "DatasetConfigBuilderVisionNode"
        ):
            return False
        extra_id = sources.get((dataset_id, "dataset_extra_config"))
        if extra_id is None:
            return not dataset.get("config", {}).get("dataset_extra_config")
        extra = nodes.get(extra_id, {})
        if (
            extra.get("nodeType") != "DatasetExtraConfigBuilderNode"
            or (extra_id, "grpo_collator_entry") in sources
        ):
            return False
        entry = extra.get("config", {}).get("grpo_collator_entry")
        return isinstance(entry, str) and not entry.strip()

    issues = []
    for node_id, data in nodes.items():
        if data.get("nodeType") == "ModelValidateGRPODataloaderNode":
            if any(
                isinstance(item, dict) and item.get("execution_mode") == "test"
                for item in workflow.get("execution_argos") or []
            ):
                issues.append(
                    WorkflowValidationIssue(
                        code="GRPO_READER_TEST_MODE",
                        level="warning",
                        node_id=str(node_id),
                        message=(
                            "Test mode can succeed with validated_rows=0. Do not "
                            "retry it for real samples. Only if separately authorized, "
                            "validate a reader-only graph with a small positive limit, "
                            "test_mode=False and use the session workflow_run. "
                            "Never switch a debug request to a real run."
                        ),
                    )
                )
            continue
        if data.get("nodeType") != "ModelTrainGRPONode":
            continue
        # Optional in the DSL schema, but Studio training images can still
        # initialize W&B at the first step. Never inject a tracking service.
        if (
            (node_id, "wandb_config") not in sources
            and not (data.get("config") or {}).get("wandb_config")
            and not any(
                isinstance(arg, dict) and arg.get("execution_mode") == "test"
                for arg in workflow.get("execution_argos") or []
            )
        ):
            issues.append(
                WorkflowValidationIssue(
                    code="GRPO_TRACKING_UNBOUND",
                    level="warning",
                    node_id=str(node_id),
                    message=(
                        "GRPO may start W&B even without a wandb_config edge and "
                        "fail before step 1. For Studio training, connect "
                        "PyroMindWandbConfigBuilderNode.wandb_config with a "
                        "wandb_project and wandb_api_key='Auto-fill' before "
                        "registering Watch, unless tracking is explicitly disabled. "
                        "Do not ask for a key."
                    ),
                )
            )
        dataset = sources.get((node_id, "dataset_config"))
        model = sources.get((node_id, "model_config"))
        builder = nodes.get(model, {})
        kind = sources.get((dataset, "dataset_kind_config"))
        if (
            nodes.get(kind, {}).get("nodeType") == "DatasetConfigBuilderVisionNode"
            and builder.get("nodeType") == "ModelConfigBuilderNode"
            and (model, "model_type") not in sources
            and (builder.get("config") or {}).get("model_type", "auto") == "auto"
        ):
            issues.append(
                WorkflowValidationIssue(
                    code="GRPO_VISION_AUTO_MODEL",
                    level="warning",
                    node_id=str(model),
                    field="model_type",
                    message=(
                        "GRPO model_type=auto may select AutoModelForCausalLM. "
                        "Check checkpoint config.json before submission. For "
                        "Qwen3VLForConditionalGeneration set model_type='qwen3vl' "
                        "and validate again."
                    ),
                )
            )
        if dataset is not None and missing_vision_collator(dataset):
            issues.append(
                WorkflowValidationIssue(
                    code="GRPO_VISION_COLLATOR_MISSING",
                    level="error",
                    node_id=str(dataset),
                    node_type="DatasetConfigBuilderNode",
                    field="dataset_extra_config",
                    message=(
                        "Vision GRPO requires grpo_collator_entry. Connect "
                        "DatasetExtraConfigBuilderNode.dataset_extra_config to "
                        f"dataset node {dataset} and keep the default collator "
                        "or supply a custom entry."
                    ),
                )
            )
        training = sources.get((node_id, "training_config"))
        extra = sources.get((node_id, "grpo_extra_config"))
        batch = literal(training, "TrainingConfigBuilderNode", "batch_size")
        accum = literal(training, "TrainingConfigBuilderNode", "grad_accum")
        workers = literal(node_id, "ModelTrainGRPONode", "gpu_count")
        candidates = literal(
            extra, "GRPOTrainingExtraConfigBuilderNode", "num_generations"
        )
        if not (batch and accum and workers and candidates):
            continue
        generation_batch = batch * workers * accum
        if generation_batch % candidates:
            issues.append(
                WorkflowValidationIssue(
                    code="GRPO_GENERATION_BATCH_MISMATCH",
                    level="error",
                    node_id=str(node_id),
                    node_type="ModelTrainGRPONode",
                    field="num_generations",
                    message=(
                        f"generation_batch_size={generation_batch} "
                        f"(batch_size={batch} × gpu_count={workers} × "
                        f"grad_accum={accum}) must be divisible by "
                        f"num_generations={candidates}. Revise the DSL and revalidate "
                        f"(training_config node {training}, "
                        f"grpo_extra_config node {extra})."
                    ),
                )
            )
    return issues


def _observation_from_payload(
    payload: dict[str, Any],
) -> ValidateWorkflowDslObservation:
    success = payload.get("success")
    data = payload.get("data")
    if success is not True:
        return ValidateWorkflowDslObservation.from_text(
            text=(
                f"{_format_api_failure(payload)}\n{_NON_RETRYABLE_TRANSPORT_GUIDANCE}"
            ),
            is_error=True,
            success=success if isinstance(success, bool) else None,
            message=_optional_str(payload.get("message")),
            error_code=_optional_str(payload.get("error_code")),
            raw_response=payload,
            failure_stage="transport",
        )
    if not isinstance(data, dict):
        return ValidateWorkflowDslObservation.from_text(
            text=(
                "Workflow DSL validation API response is missing object field 'data'.\n"
                f"{_NON_RETRYABLE_TRANSPORT_GUIDANCE}"
            ),
            is_error=True,
            success=True,
            raw_response=payload,
            failure_stage="transport",
        )

    valid = data.get("valid")
    workflow_id = _optional_str(data.get("workflow_id"))
    errors = _parse_issues(data.get("errors"))
    warnings = _parse_issues(data.get("warnings"))
    workflow = data.get("workflow")
    if errors:
        valid = False
    if valid is True and isinstance(workflow, dict):
        for issue in _grpo_issues(workflow):
            if issue.level == "warning":
                warnings.append(issue)
            else:
                errors.append(issue)
        if errors:
            valid = False
            payload = {
                **payload,
                "data": {
                    **data,
                    "valid": False,
                    "errors": [issue.model_dump(exclude_none=True) for issue in errors],
                },
            }
    text = _format_validation_summary(valid, workflow_id, errors, warnings)

    return ValidateWorkflowDslObservation.from_text(
        text=text,
        success=True,
        valid=valid if isinstance(valid, bool) else None,
        workflow_id=workflow_id,
        errors=errors,
        warnings=warnings,
        message=_optional_str(payload.get("message")),
        error_code=_optional_str(payload.get("error_code")),
        raw_response=payload,
        failure_stage=(_infer_failure_stage(errors) if valid is not True else None),
    )


def _is_retryable_http_status(status_code: int) -> bool:
    return status_code in {408, 429} or status_code >= 500


def _infer_failure_stage(
    errors: list[WorkflowValidationIssue],
) -> Literal["dsl_parse", "sdk_schema", "platform_schema"]:
    if any(
        issue.code == "DSL_PARSE_FAILED" or issue.source == "dsl" for issue in errors
    ):
        return "dsl_parse"
    if any(
        issue.code in {"SDK_NOT_AVAILABLE", "WORKFLOW_SCHEMA_INVALID"}
        for issue in errors
    ):
        return "sdk_schema"
    return "platform_schema"


def _format_api_failure(payload: dict[str, Any]) -> str:
    message = _optional_str(payload.get("message")) or "unknown API failure"
    error_code = _optional_str(payload.get("error_code"))
    if error_code:
        return f"Workflow DSL validation API failed with {error_code}: {message}"
    return f"Workflow DSL validation API failed: {message}"


def _format_validation_summary(
    valid: Any,
    workflow_id: str | None,
    errors: list[WorkflowValidationIssue],
    warnings: list[WorkflowValidationIssue],
) -> str:
    status = "valid" if valid is True else "invalid"
    parts = [f"Workflow DSL is {status}."]
    if workflow_id:
        parts.append(f"workflow_id={workflow_id}.")
    if errors:
        parts.append(f"errors={len(errors)}.")
        parts.extend(_format_issue(issue) for issue in errors[:5])
    if warnings:
        parts.append(f"warnings={len(warnings)}.")
        parts.extend(f"warning: {_format_issue(issue)}" for issue in warnings[:3])
    return "\n".join(parts)


def _format_issue(issue: WorkflowValidationIssue) -> str:
    location = ", ".join(
        value
        for value in (
            f"node_id={issue.node_id}" if issue.node_id else "",
            f"node_type={issue.node_type}" if issue.node_type else "",
            f"node_name={issue.node_name}" if issue.node_name else "",
            f"edge_id={issue.edge_id}" if issue.edge_id else "",
            f"field={issue.field}" if issue.field else "",
        )
        if value
    )
    source_line = issue.detail.get("source_node_line")
    target_line = issue.detail.get("target_node_line")
    line_location = _format_line_location(
        source_line, target_line or issue.detail.get("line")
    )
    if line_location:
        location = f"{location}, {line_location}" if location else line_location
    code = issue.code or "UNKNOWN"
    message = issue.message or "no message"
    if location:
        summary = f"{code}: {message} ({location})"
    else:
        summary = f"{code}: {message}"
    raw = issue.detail.get("raw_error")
    if code == "DSL_PARSE_FAILED" and isinstance(raw, str):
        # Project known parameter names only. A raw parser message may include
        # untrusted source text, local paths or credentials.
        names = re.findall(
            r"unsupported value type for parameter '([A-Za-z_]\w{0,63})'",
            raw[:4096],
            flags=re.ASCII,
        )
        if names:
            fields = ", ".join(list(dict.fromkeys(names))[:5])
            summary += (
                f" Unsupported parameter values ({fields}). "
                "Use literals or a port on a previously assigned node. "
                "Move nested node constructors to separate top-level assignments."
            )
    dsl_context = _format_dsl_context(issue.detail)
    if dsl_context:
        return f"{summary}\n{dsl_context}"
    return summary


def _format_line_location(source_line: Any, target_line: Any) -> str:
    if source_line and target_line and source_line != target_line:
        return f"source_line={source_line}, target_line={target_line}"
    line = target_line or source_line
    if line:
        return f"line={line}"
    return ""


def _format_dsl_context(detail: dict[str, Any]) -> str:
    entries = []
    seen_code = set()
    for key, label in (
        ("node_code", "dsl_code"),
        ("target_node_code", "target_dsl_code"),
        ("source_node_code", "source_dsl_code"),
    ):
        value = detail.get(key)
        if not value:
            continue
        code = str(value)
        if code in seen_code:
            continue
        seen_code.add(code)
        entries.append(f"{label}: {code}")
    return "\n".join(entries)


def _parse_issues(value: Any) -> list[WorkflowValidationIssue]:
    if not isinstance(value, list):
        return []
    issues: list[WorkflowValidationIssue] = []
    for item in value:
        if isinstance(item, dict):
            issues.append(WorkflowValidationIssue.model_validate(item))
    return issues


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)


def _truncate_response_text(text: str, limit: int = 1000) -> str:
    if len(text) <= limit:
        return text
    return f"{text[:limit]}... [{len(text) - limit} characters truncated]"


register_tool(ValidateWorkflowDslTool.name, ValidateWorkflowDslTool)
