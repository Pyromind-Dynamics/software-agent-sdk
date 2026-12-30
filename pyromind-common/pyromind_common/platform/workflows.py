"""Prepare workflow definitions and submit them with an authenticated SDK client."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shlex
import sys
import tempfile
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from threading import get_ident
from time import monotonic, sleep
from typing import Any, Literal, TypeVar
from urllib.parse import urlsplit
from uuid import UUID

import httpx
from filelock import FileLock
from pydantic import BaseModel, Field, TypeAdapter, ValidationError
from pyromind_sdk import (
    DslSubmissionUnknownError,
    DslSubmissionValidationError,
    PyroMindAPIClient,
)
from pyromind_sdk.client.base import PyroMindAPIError, payload_error_detail
from pyromind_sdk.client.models import (
    TrainingTaskCreateRequest,
    TrainingTaskCreateResponse,
)
from pyromind_sdk.client.storage import StorageClient
from pyromind_sdk.client.workflow import DslConverter
from requests import RequestException
from requests.adapters import HTTPAdapter

from pyromind_common.platform.checkpoint_graph import (
    EVAL_SUBMISSION_SAVED,
    TRAIN_SUBMISSION_ENVIRONMENT,
    checkpoint_producer,
    evaluation_submission_filename,
    has_checkpoint_trainer,
    retain_checkpoints_for_evaluation,
    train_submission_filename,
)
from pyromind_common.platform.credentials import materialize_runtime_environment
from pyromind_common.platform.llm_config import dataflow_command_node
from pyromind_common.platform.paths import WORKSPACE_ROOT, to_storage_api_path
from pyromind_common.platform.recipe import (
    VERIFIED_DATASET_SAMPLE,
    dataset_recipe_fingerprint,
    dataset_submission_filename,
    read_prepared_dataset_recipe,
)
from pyromind_common.platform.reward_worker import (
    bind_training_rewards,
    frozen_task_prompt,
)
from pyromind_common.platform.scene_core import (
    prepare_debug_workflow as prepare_debug_workflow,
)
from pyromind_common.platform.token_budget import check_token_budget
from pyromind_common.platform.training_data import (
    TrainingDataSpec,
    normalized_collator,
    verify_training_data,
)
from pyromind_common.platform.training_replay import training_replay_declaration
from pyromind_common.platform.workflow_paths import (
    inference_runtime_paths,
    init_inference,
    iteration_inference,
    prediction_scorers,
    validate_persistent_output_paths,
)
from pyromind_common.platform.workflow_replay import (
    attach_replay_declaration,
    bind_node_replay,
    detach_replay_declaration,
    strip_studio_out_id,
    workflow_sha256,
)


WORKFLOW_ATTEMPT_STATE_KEY = "pyromind_workflow_attempts"
_GRPO_READER = "ModelValidateGRPODataloaderNode"


@contextmanager
def _submission_phase(name: str) -> Iterator[None]:
    started = monotonic()
    print(f"Workflow submission: {name} started", file=sys.stderr, flush=True)
    try:
        yield
    except BaseException:
        print(
            f"Workflow submission: {name} failed after {monotonic() - started:.1f}s",
            file=sys.stderr,
            flush=True,
        )
        raise
    print(
        f"Workflow submission: {name} completed in {monotonic() - started:.1f}s",
        file=sys.stderr,
        flush=True,
    )


class _SubmissionLogFilter(logging.Filter):
    def __init__(self) -> None:
        super().__init__()
        self.thread = get_ident()

    def filter(self, record: logging.LogRecord) -> bool:
        return record.thread != self.thread


@contextmanager
def sdk_request_logging() -> Iterator[None]:
    # SDK errors can include server-echoed request bodies containing worker keys.
    logger = logging.getLogger("pyromind_sdk")
    log_filter = _SubmissionLogFilter()
    logger.addFilter(log_filter)
    try:
        yield
    finally:
        logger.removeFilter(log_filter)


class WorkflowPreparationError(ValueError):
    def __init__(self, stage: str, details: dict[str, Any]) -> None:
        self.stage = stage
        self.details = details
        super().__init__(f"Workflow {stage} validation failed: {details}")


class WorkflowSubmissionUncertain(RuntimeError):
    """Studio may have accepted the submission. Reconcile before resubmitting."""

    def __init__(
        self, message: str, *, out_id: str, trace_id: str | None = None
    ) -> None:
        self.out_id = out_id
        self.trace_id = trace_id
        super().__init__(
            f"{message}. Check client.studio.list_tasks_by_out_id(out_id) "
            "before submitting again."
        )


_SUBMISSION_ERROR_CATEGORIES = {
    "NameResolutionError": "dns",
    "gaierror": "dns",
    "ConnectTimeout": "connect_timeout",
    "ConnectTimeoutError": "connect_timeout",
    "ReadTimeout": "read_timeout",
    "ReadTimeoutError": "read_timeout",
    "SSLError": "tls",
    "SSLCertVerificationError": "tls",
    "HTTPError": "http",
    "HTTPStatusError": "http",
    "ConnectionError": "unknown",
    "ConnectionRefusedError": "unknown",
    "ConnectionResetError": "unknown",
    "NewConnectionError": "unknown",
    "RetryError": "unknown",
    "MaxRetryError": "unknown",
    "ResponseError": "unknown",
    "Timeout": "unknown",
    "PyroMindAPIError": "unknown",
    "RequestException": "unknown",
    "ValidationError": "unknown",
    "ValueError": "unknown",
}


def _submission_rejection_message(error: PyroMindAPIError) -> str:
    # Only expose counts from the known Studio quota error. Other fields may
    # contain worker credentials echoed from the request.
    _, message = payload_error_detail(error.response)
    quota = re.fullmatch(
        r"Instance quota exceeded: studio allows (?P<limit>[0-9]+) instances?, "
        r"already have (?P<used>[0-9]+)",
        message,
    )
    if quota and submission_capacity_reason(error) == "studio_quota":
        return (
            "Studio 工作流并发配额已满，本次未创建任务。"
            f"当前已占用 {quota['used']}/{quota['limit']} 个名额"
            "（运行中 Running 和排队中 Pending 均计入）。"
            "请等有空余名额后，使用原工作流重试。"
        )
    if submission_capacity_reason(error) == "rate_limit":
        return "Studio 提交频率受限，自动重试次数已用完。"
    return "Platform rejected the submission; inspect validation and permissions"


def _submission_diagnostic(error: Exception, base_url: str) -> str:
    category, cause = "unknown", "unknown"
    status_code = None
    current: BaseException | None = error
    seen: set[int] = set()
    messages = []
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        status = None
        if isinstance(current, PyroMindAPIError):
            status = current.status_code
            messages.append(current.message)
        elif isinstance(current, RequestException) and current.response is not None:
            status = current.response.status_code
        if status_code is None and type(status) is int and 100 <= status <= 599:
            status_code = status
        name = type(current).__name__
        if category == "unknown" and name in _SUBMISSION_ERROR_CATEGORIES:
            category, cause = _SUBMISSION_ERROR_CATEGORIES[name], name
        current = current.__cause__ or current.__context__
    if category == "unknown" and status_code is None:
        for name, kind in _SUBMISSION_ERROR_CATEGORIES.items():
            if any(re.search(rf"\b{name}\b", message) for message in messages):
                category, cause = kind, name
                break
    if category in {"unknown", "http"} and status_code is not None:
        category = "server" if status_code >= 500 else "http"
    try:
        host = urlsplit(base_url).hostname or "unknown"
    except ValueError:
        host = "unknown"
    if not re.fullmatch(r"[A-Za-z0-9_.:-]+", host):
        host = "unknown"
    return (
        f"category={category}; cause={cause}; "
        f"status_code={status_code if status_code is not None else 'unknown'}; "
        f"host={host}"
    )


class DebugBudgetPersistenceError(RuntimeError):
    def __init__(self, response: TrainingTaskCreateResponse) -> None:
        self.response = response
        super().__init__(
            f"Platform accepted debug task {response.task_id}, but saving its "
            "submission budget failed. Keep the task ID; do not submit it again."
        )


class WorkflowBatchSubmissionError(RuntimeError):
    def __init__(
        self, accepted: list[TrainingTaskCreateResponse], error: Exception
    ) -> None:
        self.accepted = tuple(accepted)
        self.error = error
        super().__init__(
            f"Batch stopped after {len(accepted)} accepted tasks; "
            "retain their task IDs and reconcile the failed submission"
        )


class _ValidationResult(BaseModel):
    valid: bool
    workflow: dict[str, Any] | None = None
    errors: list[dict[str, Any]] = Field(default_factory=list)
    warnings: list[dict[str, Any]] = Field(default_factory=list)
    available_resources: list[dict[str, Any]] = Field(default_factory=list)


def _validated_response(response: httpx.Response, stage: str) -> _ValidationResult:
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict) or payload.get("success") is not True:
        raise WorkflowPreparationError(stage, {"error": "invalid validator response"})
    result = _ValidationResult.model_validate(payload.get("data"))
    if not result.valid or result.errors:
        raise WorkflowPreparationError(stage, result.model_dump(exclude_none=True))
    return result


def prepare_workflow(
    validator: httpx.Client, *, dsl: str, name: str = "workflow"
) -> dict[str, Any]:
    """Use a caller-authenticated client rooted at the platform workflows API.

    This prepares the server's actual graph without creating a platform task.
    The caller supplies validation credentials separately from the SDK client.
    """
    if not dsl.strip() or not name.strip():
        raise ValueError("Workflow DSL and name must not be empty")
    result = _validated_response(
        validator.post("dsl/validate", json={"name": name, "dsl": dsl}), "dsl"
    )
    workflow = result.workflow
    if (
        workflow is None
        or not isinstance(workflow.get("nodes"), list)
        or not isinstance(workflow.get("edges"), list)
    ):
        raise WorkflowPreparationError("dsl", {"error": "validated graph is missing"})
    validate_persistent_output_paths(workflow["nodes"])
    return _prepare_resource_checked_workflow(validator, workflow)


def prepare_sft_tracking(workflow: dict[str, Any]) -> dict[str, Any]:
    """Apply the Studio default only to connected SFT or GRPO WORB builders.

    Keep the SDK entry point used by older clients. An optional GRPO edge
    is never created here, and explicitly supplied GRPO settings are preserved.
    """
    missing: set[str] = set()
    nodes = {
        str(node["id"]): node["data"]
        for node in workflow.get("nodes", [])
        if isinstance(node, dict)
        and "id" in node
        and isinstance(node.get("data"), dict)
    }
    for edge in workflow.get("edges", []):
        if edge.get("targetHandle") != "wandb_config":
            continue
        training = nodes.get(str(edge.get("target")), {})
        source = str(edge.get("source"))
        tracking = nodes.get(source, {})
        if (
            training.get("nodeType") not in {"ModelTrainSFTNode", "ModelTrainGRPONode"}
            or tracking.get("nodeType") != "PyroMindWandbConfigBuilderNode"
        ):
            continue
        config = tracking.get("config")
        if isinstance(config, dict) and "wandb_api_key" not in config:
            missing.add(source)
            continue
        if training.get("nodeType") == "ModelTrainGRPONode":
            continue
        key = config.get("wandb_api_key") if isinstance(config, dict) else None
        if not isinstance(key, str) or not key.strip():
            raise ValueError(
                "SFT requires a platform WORB API key. Use the default Auto-fill "
                "for PyroMindWandbConfigBuilderNode.wandb_api_key. The deployed SFT "
                "node cannot disable W&B by leaving this field empty."
            )
    if not missing:
        return workflow
    prepared = deepcopy(workflow)
    for node in prepared["nodes"]:
        if isinstance(node, dict) and str(node.get("id")) in missing:
            node["data"]["config"]["wandb_api_key"] = "Auto-fill"
    return prepared


def validate_sft_tracking(workflow: dict[str, Any]) -> None:
    """Validate the tracking configuration without changing the caller's graph."""
    prepare_sft_tracking(workflow)


def validate_resources(validator: httpx.Client, workflow: dict[str, Any]) -> None:
    """Check resources without returning or modifying the submitted graph."""
    _prepare_resource_checked_workflow(validator, workflow)


def _prepare_resource_checked_workflow(
    validator: httpx.Client, workflow: dict[str, Any]
) -> dict[str, Any]:
    """Check the graph that will actually be submitted, without reserving resources."""
    workflow = prepare_sft_tracking(workflow)
    _validated_response(
        validator.post("resources/validate", json={"workflow": workflow}), "resources"
    )
    return workflow


def _check_inference_storage(
    client: PyroMindAPIClient, workflow: dict[str, Any]
) -> None:
    paths = inference_runtime_paths(workflow.get("nodes"))
    if not paths:
        return
    workspace = Path(WORKSPACE_ROOT)
    missing = []
    if workspace.is_dir():
        root = workspace.resolve()
        for path in paths:
            target = root / to_storage_api_path(path).lstrip("/")
            try:
                if not target.resolve().is_relative_to(root) or not target.is_file():
                    missing.append(path)
                    continue
                with target.open("rb") as file:
                    file.read(1)
            except (OSError, RuntimeError):
                missing.append(path)
    else:
        try:
            with sdk_request_logging():
                info = client.profile.get_storage_info()
            with StorageClient(
                endpoint=info.url,
                access_key=None if info.credentials_masked else info.access_key,
                secret_key=None if info.credentials_masked else info.secret_key,
                bucket_name=info.bucket_name or (str(info.uid) if info.uid else None),
            ) as storage:
                missing = [
                    path
                    for path in paths
                    if not storage.file_exists(to_storage_api_path(path).lstrip("/"))
                ]
        except Exception:
            raise ValueError(
                "Cannot verify inference files in Storage. Check Storage access "
                "or run submission from the mounted /workspace."
            ) from None
    if missing:
        raise FileNotFoundError(
            "Inference files are missing or unreadable in Storage: "
            + ", ".join(missing)
            + ". Publish the files at the paths used by the workflow before submitting."
        )


def _prompt_inputs(record: dict, reader: dict) -> Iterator[str]:
    """Only text visible to the model, never the reference or metadata."""
    config = reader.get("config", {})
    if reader["nodeType"] != "DatasetConfigBuilderMessageNode":
        for key in ("system_prompt_field", "user_prompt_field"):
            if (field := config.get(key)) and isinstance(
                text := record.get(field), str
            ):
                yield text
        return
    messages = record.get(config.get("messages_field", "messages"))
    if not isinstance(messages, list):
        return
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in (
            "system",
            "user",
        ):
            continue
        content = message.get("content")
        if isinstance(content, str):
            yield content
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    text = part.get("text", part.get("value"))
                    if isinstance(text, str):
                        yield text


def _check_grpo_training_prompts(
    workflow: dict[str, Any],
    *,
    manifest_digest: str | None = None,
) -> None:
    """Check each GRPO reader against its own connected, frozen Reward."""
    nodes = {
        str(n["id"]): n["data"]
        for n in workflow.get("nodes", [])
        if "id" in n and isinstance(n.get("data"), dict)
    }
    incoming: dict[str, dict[str, str]] = {}
    for edge in workflow.get("edges", []):
        incoming.setdefault(str(edge.get("target")), {})[
            edge.get("targetHandle", "")
        ] = str(edge.get("source"))
    for trainer, node in nodes.items():
        if node.get("nodeType") != "ModelTrainGRPONode":
            continue
        ports = incoming.get(trainer, {})
        rewards = incoming.get(ports.get("reward_config", ""), {})
        prompts = {
            prompt
            for source in rewards.values()
            if (reward := nodes.get(source, {})).get("nodeType")
            == "RewardItemBuilderCustomNode"
            and (
                prompt := frozen_task_prompt(reward.get("config", {}), manifest_digest)
            )
        }
        if manifest_digest and (len(prompts) != 1 or len(rewards) != 1):
            raise ValueError(
                "GRPO requires the Project's frozen Reward and task prompt"
            )
        if not prompts:
            continue
        dataset = ports.get("dataset_config", "")
        sources = incoming.get(dataset, {})
        reader = nodes.get(sources.get("dataset_kind_config", ""), {})
        if reader.get("nodeType") not in {
            "DatasetConfigBuilderVisionNode",
            "DatasetConfigBuilderTextNode",
            "DatasetConfigBuilderMessageNode",
        }:
            raise ValueError(
                "GRPO prompt verification requires a supported dataset reader"
            )
        config_fields = reader.get("config", {})
        user_field = config_fields.get("user_prompt_field")
        image_field = config_fields.get("image_field")
        image_only_task: bool | None = None
        for port in ("train_data_path", "val_data_path"):
            path = nodes[dataset].get("config", {}).get(port)
            if port in sources:
                upstream = nodes.get(sources[port], {})
                config = upstream.get("config", {})
                base, sub = config.get("base_path"), config.get("subpath")
                if (
                    upstream.get("nodeType") != "PathJoinNode"
                    or not isinstance(base, str)
                    or not isinstance(sub, str)
                ):
                    raise ValueError(
                        f"GRPO {port} needs a resolved file for prompt verification"
                    )
                path = base.rstrip("/") + "/" + sub.lstrip("/")
            if not path and port == "val_data_path":
                continue
            if not isinstance(path, str) or not path.startswith("/workspace/"):
                raise ValueError(f"GRPO {port} requires a Storage file path")
            local = Path(WORKSPACE_ROOT) / to_storage_api_path(path).lstrip("/")
            if (
                not local.resolve().is_relative_to(Path(WORKSPACE_ROOT).resolve())
                or not local.is_file()
            ):
                raise ValueError(f"GRPO {port} must be a mounted Storage file")
            with local.open(encoding="utf-8") as stream:
                count = 0
                for line_number, line in enumerate(stream, 1):
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    if not isinstance(record, dict):
                        raise ValueError(
                            f"GRPO {port} line {line_number} must be an object"
                        )
                    text = " ".join(" ".join(_prompt_inputs(record, reader)).split())
                    if not all(prompt in text for prompt in prompts):
                        raise ValueError(
                            f"GRPO {port} line {line_number}: missing frozen "
                            "task_prompt.md in mapped system/user input. Restore "
                            "the reviewed instruction and original question in "
                            "train and validation data."
                        )
                    if any(text.count(prompt) > 1 for prompt in prompts):
                        raise ValueError(
                            f"GRPO {port} line {line_number}: repeated frozen "
                            "instruction"
                        )
                    if (
                        user_field
                        or reader["nodeType"] == "DatasetConfigBuilderMessageNode"
                    ):
                        question = text
                        for prompt in prompts:
                            question = question.replace(prompt, "")
                        image_only = not question.replace("<image>", "").strip()
                        # In visual extraction, the image itself can be the
                        # only varying input across all reviewed splits.
                        if image_only and not (
                            reader["nodeType"] == "DatasetConfigBuilderVisionNode"
                            and image_field
                            and record.get(image_field)
                            and record.get(user_field)
                        ):
                            raise ValueError(
                                f"GRPO {port} line {line_number}: missing question "
                                "after the frozen instruction"
                            )
                        if image_only_task is None:
                            image_only_task = image_only
                        elif image_only != image_only_task:
                            raise ValueError(
                                f"GRPO {port} line {line_number}: inconsistent "
                                "use of sample questions with the frozen instruction"
                            )
                    count += 1
                if not count:
                    raise ValueError(f"GRPO {port} has no records")


def _check_sft_training_data(
    workflow: dict[str, Any],
    training_data: TrainingDataSpec | None = None,
    digests: dict[str, str] | None = None,
) -> None:
    _check_training_data(workflow, training_data, grpo=False, digests=digests or {})


def _check_training_data(
    workflow: dict[str, Any],
    training_data: TrainingDataSpec | None,
    *,
    grpo: bool,
    digests: dict[str, str],
    reader_probe: bool = False,
) -> None:
    """Review a probe's collator or check all mounted splits for training."""
    method = "GRPO" if grpo else "SFT"
    consumer = _GRPO_READER if reader_probe else f"ModelTrain{method}Node"
    nodes = {
        str(n["id"]): n["data"]
        for n in workflow.get("nodes", [])
        if "id" in n and isinstance(n.get("data"), dict)
    }
    edges = workflow.get("edges", [])

    def source_id(target: str, port: str) -> str | None:
        matches = [
            e
            for e in edges
            if str(e.get("target")) == target and e.get("targetHandle") == port
        ]
        return str(matches[0]["source"]) if len(matches) == 1 else None

    def source(target: str, port: str) -> dict[str, Any] | None:
        found = source_id(target, port)
        return nodes.get(found) if found is not None else None

    checked = False
    for identity, data in nodes.items():
        if data.get("nodeType") != "DatasetConfigBuilderNode":
            continue
        trainers = [
            str(e["target"])
            for e in edges
            if str(e.get("source")) == identity
            and e.get("targetHandle") == "dataset_config"
            and nodes.get(str(e.get("target")), {}).get("nodeType") == consumer
        ]
        if not trainers:
            continue
        reader = source(identity, "dataset_kind_config")
        reader_type = reader.get("nodeType") if reader else None
        if reader_type not in (
            "DatasetConfigBuilderVisionNode",
            "DatasetConfigBuilderMessageNode",
            "DatasetConfigBuilderTextNode",
        ):
            continue
        assert reader is not None
        messages = reader_type == "DatasetConfigBuilderMessageNode"
        config = reader.get("config", {})
        reader_config = config
        splits = {}
        extra = source(identity, "dataset_extra_config") or {}
        collator_entry = normalized_collator(
            extra.get("config", {}).get(
                "grpo_collator_entry" if grpo else "sft_collator_entry"
            )
        )
        if reader_probe:
            # Independent probes may use a different sample file or a dynamic
            # reader. Only bind a literal check of this turn's reviewed split.
            path = data.get("config", {}).get("train_data_path")
            extra_id = source_id(identity, "dataset_extra_config")
            if (
                not training_data
                or not isinstance(path, str)
                or not path.startswith("/workspace/")
                or source_id(identity, "train_data_path") is not None
                or to_storage_api_path(path)
                != to_storage_api_path(training_data.splits["train"])
                or extra.get("nodeType") != "DatasetExtraConfigBuilderNode"
                or extra_id is None
                or source_id(extra_id, "grpo_collator_entry") is not None
            ):
                continue
        if training_data and collator_entry != training_data.collator_entry:
            raise ValueError(
                f"{method} collator differs from the reviewed training_data. "
                "Keep the reviewed entry. If none was declared, omit the "
                "explicit override on DatasetExtraConfigBuilderNode."
            )
        if reader_probe:
            continue
        require_inline_images = messages and collator_entry is None
        field = (
            config.get("messages_field", "messages")
            if messages
            else config.get("assistant_response_field", "gt")
        )
        for port in ("train_data_path", "val_data_path"):
            path = data.get("config", {}).get(port)
            upstream = source(identity, port)
            if upstream:
                if upstream.get("nodeType") != "PathJoinNode":
                    raise ValueError(
                        f"{method} inputs must exist before submission. Complete "
                        "Dataset processing and bind its registered files first."
                    )
                config = upstream.get("config", {})
                base, sub = config.get("base_path"), config.get("subpath")
                if not isinstance(base, str) or not isinstance(sub, str):
                    continue
                path = base.rstrip("/") + "/" + sub.lstrip("/")
            if not path and port == "val_data_path":
                continue
            if not isinstance(path, str) or not path.startswith("/workspace/"):
                raise ValueError(f"{method} {port} requires a Storage file path")
            splits[port.removesuffix("_data_path")] = path
            local = Path(WORKSPACE_ROOT) / to_storage_api_path(path).lstrip("/")
            if not local.is_file():
                raise FileNotFoundError(
                    f"{method} input is not mounted or missing: {path}"
                )
            content_type = None
            with local.open(encoding="utf-8") as stream:
                for line_number, line in enumerate(stream, 1):
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    if not isinstance(record, dict) or field not in record:
                        raise ValueError(
                            f"{method} {port} {path}, line {line_number}: missing "
                            f"{'messages' if messages else 'answer'} field {field!r}. "
                            "Prepare matching datasets or correct the reader."
                        )
                    if messages:
                        if not isinstance(record[field], list):
                            raise ValueError(
                                f"{method} {field!r} must contain a message list"
                            )
                        for message in record[field]:
                            content = (
                                message.get("content")
                                if isinstance(message, dict)
                                else None
                            )
                            if content is None:
                                continue
                            if not isinstance(content, (str, list)) or (
                                content_type is not None
                                and type(content) is not content_type
                            ):
                                raise ValueError(
                                    f"{method} {port} {path}, line {line_number}: "
                                    "messages.content cannot mix strings and lists. "
                                    "For multimodal data wrap text as "
                                    '[{"type":"text","text":value}] for every role.'
                                )
                            content_type = type(content)
                        if require_inline_images and _invalid_message_media(
                            record[field], record.get("images")
                        ):
                            raise ValueError(
                                f"{method} {port} {path}, line {line_number}: "
                                "the Message Train reader requires "
                                "inline image blocks with populated image or "
                                "image_url fields. "
                                "Use the Vision reader for a top-level images column."
                            )

        fields = (
            {"messages_field": reader_config.get("messages_field", "messages")}
            if messages
            else {
                **(
                    {"user_prompt_field": reader_config["user_prompt_field"]}
                    if reader_config.get("user_prompt_field")
                    else {}
                ),
                "assistant_response_field": reader_config.get(
                    "assistant_response_field", "gt"
                ),
                **(
                    {"image_field": reader_config.get("image_field", "")}
                    if reader_type == "DatasetConfigBuilderVisionNode"
                    else {}
                ),
                **(
                    {"system_prompt_field": reader_config["system_prompt_field"]}
                    if reader_config.get("system_prompt_field")
                    else {}
                ),
            }
        )
        if (
            messages
            and collator_entry
            and training_data
            and "image_field" in training_data.train_fields
        ):
            fields["image_field"] = training_data.train_fields["image_field"]
        if training_data is not None:
            if (
                (set(splits) != set(training_data.splits) - {"test"})
                or fields != training_data.train_fields
                or any(
                    to_storage_api_path(path)
                    != to_storage_api_path(training_data.splits.get(split, "/invalid"))
                    for split, path in splits.items()
                )
            ):
                raise ValueError(
                    f"{method} data or reader differs from the reviewed training_data; "
                    "update the plan before submitting"
                )
        spec = training_data or TrainingDataSpec(
            splits=splits,
            train_fields=fields,
            message_media="top_level" if messages and collator_entry else "inline",
            collator_entry=collator_entry,
        )
        result = verify_training_data(spec, WORKSPACE_ROOT)
        for key, digest in digests.items():
            observed = (
                result["media_sha256"]
                if key == "media"
                else result["splits"].get(key, {}).get("sha256")
            )
            if digest != observed:
                raise ValueError(
                    f"{method} {key} changed after review; review the new inputs"
                )
        limits = extra.get("config", {})
        for trainer in trainers:
            model = source(trainer, "model_config") or {}
            rollout = (source(trainer, "grpo_extra_config") or {}).get("config", {})
            check_token_budget(
                stage=method,
                model=model.get("config", {}).get("model_path", ""),
                datasets={
                    path: int(limits.get(f"{split}_max_samples", 0))
                    for split, path in spec.mounted_splits(WORKSPACE_ROOT).items()
                    if split != "test"
                },
                fields=fields,
                capacity=int(limits.get("max_seq_length", 4096)),
                reserve=int(rollout.get("max_completion_length", 2048)) if grpo else 0,
                prompt_limit=int(rollout.get("max_prompt_length", 2048))
                if grpo
                else None,
                mount=WORKSPACE_ROOT,
            )
        checked = True

    if training_data is not None and not checked and not reader_probe:
        raise ValueError(
            f"{method} submission requires a supported, connected training reader"
        )


def _invalid_message_media(messages: list, images: object) -> bool:
    inline_images = False
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, str) and "<image>" in content:
            return True
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict):
                continue
            kind = block.get("type")
            if kind in ("image", "image_url"):
                media = block.get(kind)
                if kind == "image_url" and isinstance(media, dict):
                    media = media.get("url")
                if not isinstance(media, str) or not media.strip():
                    return True
                inline_images = True
            if kind == "text":
                value = block.get("text", block.get("value"))
                if isinstance(value, str) and "<image>" in value:
                    return True
    return bool(images) and not inline_images


class _SftInitContext(BaseModel):
    conversation_id: str
    dataset_sha256: str
    validated_graphs: list[str]


class _ProjectTaskContext(BaseModel):
    is_current_turn: bool = False
    sft_init: _SftInitContext | None = None
    training_digests: dict[str, str] = Field(default_factory=dict)
    reward_manifest_sha256: str | None = None
    grpo_zero_signal_steps: int | None = Field(default=None, ge=1, le=100, strict=True)
    training_review_pending: bool = False
    validated_workflow_sha256: str | None = None
    allow_train_oversampling: bool | None = None
    training_data: TrainingDataSpec | None = None
    project_id: str
    task_id: str
    attempt: int = Field(ge=1, strict=True)
    out_ids: dict[str, str]
    checkpoint_directory: str | None = None
    requires_checkpoint_watch: bool = False
    requires_dataset_studio: bool = False
    dataset_preflight: bool = False


def project_task_out_id(
    *, project_id: str, task_id: str, attempt: int, task_kind: str
) -> str:
    """Read the current signed address for an explicit Project task attempt."""
    if type(attempt) is not int or attempt < 1:
        raise ValueError("Project task attempt must be a positive integer")
    context = os.environ.get("PYROMIND_PROJECT_EXECUTIONS")
    if context is None:
        raise ValueError(
            "Missing PYROMIND_PROJECT_EXECUTIONS. project_task_out_id requires "
            "the current signed Project context from terminal mode=platform. "
            "sdk_local is offline. Check existing receipts before any submission."
        )
    try:
        executions = TypeAdapter(list[_ProjectTaskContext]).validate_json(context)
    except ValidationError:
        raise ValueError(
            "Invalid Project execution context; refresh the current runtime context"
        ) from None
    matches = [
        entry
        for entry in executions
        if (entry.project_id, entry.task_id, entry.attempt)
        == (project_id, task_id, attempt)
    ]
    if len(matches) != 1:
        raise ValueError(
            "No unique current Project/task/attempt context; refresh the runtime "
            "context and use its current attempt, without reusing an older attempt"
        )
    out_id = matches[0].out_ids.get(task_kind)
    if not out_id or not out_id.strip():
        if task_kind == "train_run" and matches[0].out_ids.get("workflow_run"):
            raise ValueError(
                "train_run is a plan kind. For Train, use project_task_out_id "
                "with task_kind='workflow_run' and the same project_id, task_id "
                "and attempt. This lookup created no Studio task."
            )
        raise ValueError("Project task has no recorded association for this task_kind")
    return out_id


class _InitJob(BaseModel):
    run_id: UUID
    task_id: str = Field(min_length=1, coerce_numbers_to_str=True)


class _ScoredInit(_InitJob):
    score: _InitJob


def _archive_scored_init(
    path: Path, previous: dict[str, Any], receipt: dict[str, str]
) -> None:
    context = os.environ.get("PYROMIND_ARCHIVED_INIT")
    if not context:
        raise ValueError("Cannot replace an existing scored Init")
    expected = _ScoredInit.model_validate_json(context)
    incoming = _InitJob.model_validate(receipt)
    if (
        _ScoredInit.model_validate(previous) != expected
        or incoming.run_id in {expected.run_id, expected.score.run_id}
        or incoming.task_id in {expected.task_id, expected.score.task_id}
    ):
        raise ValueError("Init replacement does not match the archived plan")
    archive = path.with_name(
        f"prepare-init.{expected.run_id}.{expected.score.run_id}.json"
    )
    if archive.resolve() != archive:
        raise ValueError("Unexpected Init archive redirection")
    if archive.exists():
        if json.loads(archive.read_bytes()) != previous:
            raise ValueError("Conflicting Init archive")
    else:
        _save_submission_receipt(archive, previous)


def _prepare_init_receipt(
    workflow: dict[str, Any],
    purpose: str,
    prompt: str | None,
) -> tuple[Path, dict[str, str]] | None:
    conversation = os.environ.get("PYROMIND_PREPARATION_CONVERSATION_ID")
    if not conversation:
        return None
    init = init_inference(workflow.get("nodes"), conversation)
    if init is None:
        return None
    root = Path(WORKSPACE_ROOT).resolve(strict=True)
    run = root / to_storage_api_path(init.output_dir).lstrip("/")
    definition = run / "evaluation-definition.json"
    path = root / "agent-runs" / conversation / "prepare-init.json"
    if definition.resolve(strict=True) != definition or path.resolve() != path:
        raise ValueError("Unexpected Init path redirection")
    # Validate the staged definition before Studio allocates a task ID.
    return path, init.receipt(
        json.loads(definition.read_bytes()),
        task_id="",
        purpose=purpose,
        task_prompt=prompt,
    )


def _record_init_submission(path: Path, receipt: dict[str, str], task_id: str) -> None:
    try:
        if path.resolve() != path:
            raise ValueError("Unexpected Init path redirection")
        receipt = {**receipt, "task_id": task_id}
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with FileLock(str(path) + ".lock", timeout=3):
            if path.exists():
                previous = json.loads(path.read_bytes())
                if not isinstance(previous, dict):
                    raise ValueError("Invalid Init receipt")
                if previous.get("score") is not None:
                    _archive_scored_init(path, previous, receipt)
            _save_submission_receipt(path, receipt)
    except (OSError, ValueError, RuntimeError):
        logging.getLogger(__name__).warning(
            "Studio accepted Init task %s. Check prepare-init.json and restore "
            "the receipt from this task and its staged definition. Do not resubmit.",
            task_id,
        )


def studio_task_request(
    *, name: str, workflow: dict[str, Any], out_id: str
) -> TrainingTaskCreateRequest:
    if not out_id.strip() or len(out_id) > 255:
        raise ValueError("Studio out_id must contain 1 to 255 characters")
    graph = strip_studio_out_id(workflow)
    execution_argos = graph.get("execution_argos")
    if execution_argos is None:
        execution_argos = []
    if not isinstance(execution_argos, list):
        raise ValueError("execution_argos must be a list")
    graph["execution_argos"] = [{"out_id": out_id}, *execution_argos]
    return TrainingTaskCreateRequest(
        name=name,
        workflow=graph,
    )


def submission_capacity_reason(error: PyroMindAPIError) -> str | None:
    """Recognize only explicit throttling without evidence of an accepted write."""
    if error.status_code not in {400, 429}:
        return None
    body = error.response
    # Both old and new endpoints can attach accepted IDs to an error.
    pending = [body]
    while pending:
        part = pending.pop()
        if not isinstance(part, dict):
            continue
        if part.get("success") is True or any(
            part.get(key)
            for key in ("task_id", "job_id", "run_id", "workflow_id", "id")
        ):
            return None
        pending.extend(part.get(k) for k in ("data", "detail", "error", "details"))
    if error.status_code == 429:
        return "rate_limit"
    _, message = payload_error_detail(body)
    if message.casefold().startswith("instance quota exceeded: studio "):
        return "studio_quota"
    return None


def _next_capacity_retry(
    retries: int, *, relaunch: bool = False
) -> tuple[int, float] | None:
    """A new Run is more expensive than a rejected POST. Cap relaunches separately."""
    if not 0 <= retries < (3 if relaunch else 12):
        return None
    delay = min(30 * 2**retries, 120)
    return retries + 1, time.time() + delay


def evaluation_capacity_rejected(receipt: dict) -> bool:
    """A terminal quota rejection with no accepted Studio task is safe to retry."""
    return (
        receipt.get("phase") == "failed"
        and str(receipt.get("task_status")).lower() == "error"
        and receipt.get("live") is False
        and not receipt.get("task_id")
        and str(receipt.get("error", ""))
        .lstrip()
        .casefold()
        .startswith("instance quota exceeded:")
    )


def deferred_run_submission(receipt: dict, attempt: int) -> dict | None:
    """Handle a quota rejection reported after Eval already allocated a Run."""
    if (
        not evaluation_capacity_rejected(receipt)
        or not receipt.get("run_id")
        or receipt.get("workflow_id")
        or not receipt.get("script_sha256")
    ):
        return None
    retry = _next_capacity_retry(attempt - 1, relaunch=True)
    if retry is None:
        return None
    return {
        "phase": "waiting_submission",
        "reason": "evaluation_capacity",
        "submission_retry_at": retry[1],
    }


class SubmissionCapacityError(PyroMindAPIError):
    """Sanitized rejection for persistent workers, without the raw SDK response."""

    def __init__(self, error: PyroMindAPIError, reason: str, retries: int) -> None:
        super().__init__(
            reason, status_code=error.status_code, error_code=error.error_code
        )
        self.trace_id = error.trace_id
        self.original_error = type(error).__name__
        self.retry: dict | None = None
        if schedule := _next_capacity_retry(retries):
            self.retry = {
                "reason": reason,
                "status_code": error.status_code,
                "retries": schedule[0],
                "retry_at": schedule[1],
            }


# The terminal helper wheel also runs on Python 3.10.
_Response = TypeVar("_Response")


def submit_workflow_request(  # noqa: UP047
    create: Callable[[], _Response], *, deferred_retries: int | None = None
) -> _Response:
    """Submit a single Studio task, Eval Job or Eval Run.

    Passing the persisted retry count (initially zero) yields one attempt
    and a durable retry decision instead of sleeping inside a worker.
    """
    delays = iter((5, 10, 20, 40))
    while True:
        try:
            return create()
        except PyroMindAPIError as error:
            reason = submission_capacity_reason(error)
            if not reason:
                raise
            if deferred_retries is not None:
                raise SubmissionCapacityError(error, reason, deferred_retries) from None
            delay = next(delays, None)
            if delay is None:
                raise
            logging.getLogger(__name__).warning(
                "Workflow submission rejected (%s), retrying in %ss", reason, delay
            )
        sleep(delay)


def create_studio_task(
    client: PyroMindAPIClient,
    request: TrainingTaskCreateRequest,
    *,
    dsl: str | None = None,
    deferred_retries: int | None = None,
) -> TrainingTaskCreateResponse:
    """Retry only the rejected task, keeping the original out_id."""
    return submit_workflow_request(
        lambda: _create_studio_task_once(client, request, dsl=dsl),
        deferred_retries=deferred_retries,
    )


def _create_studio_task_once(
    client: PyroMindAPIClient,
    request: TrainingTaskCreateRequest,
    *,
    dsl: str | None = None,
) -> TrainingTaskCreateResponse:
    """Submit through the SDK, with compatibility for older Studio deployments."""
    try:
        if dsl is not None:
            return client.studio.submit_dsl(
                dsl,
                name=request.name,
                out_id=request.workflow["execution_argos"][0]["out_id"],
            )
        return client.studio.create(request)
    except PyroMindAPIError as exc:
        if (
            exc.status_code != 422
            or exc.response != {"detail": "Invalid request parameters"}
            or not _studio_requires_top_level_out_id(client)
        ):
            raise

    # The request was rejected during body validation, before task creation.
    response = client.studio.post(
        "/studio/tasks",
        json_data={
            "name": request.name,
            "workflow": strip_studio_out_id(request.workflow),
            "out_id": request.workflow["execution_argos"][0]["out_id"],
        },
    )
    return TrainingTaskCreateResponse.model_validate(response.get("data", response))


def _studio_requires_top_level_out_id(client: PyroMindAPIClient) -> bool:
    try:
        spec = client.studio.get("/openapi.json")
        body = spec["paths"]["/api/v1/studio/tasks"]["post"]["requestBody"]
        schema = body["content"]["application/json"]["schema"]
        name = schema["$ref"].removeprefix("#/components/schemas/")
        required = spec["components"]["schemas"][name]["required"]
    except (PyroMindAPIError, RequestException, KeyError, TypeError, AttributeError):
        return False
    return isinstance(required, list) and "out_id" in required


def _matches_validated_dsl(
    dsl: str, name: str, prepared: dict[str, Any], *, standalone_run: bool
) -> bool:
    # submit_dsl generates a fresh workflow ID and normalizes numeric node IDs.
    # Project, Dataset and Init receipts can depend on the ID from validation.
    expected = prepared.copy()
    if standalone_run:
        expected.pop("id", None)
    if expected.keys() != {"name", "nodes", "edges"}:
        return False
    source = DslConverter().from_python(dsl, name=name)
    if any(re.fullmatch(r"0\d+", node["id"]) for node in source["nodes"]):
        return False
    return workflow_sha256(source) == workflow_sha256(expected)


def require_baseline_score(definition: dict[str, Any]) -> None:
    entries = definition.get("source_manifest", {}).get("evaluations", [])
    if (
        not definition.get("frozen_reward")
        or len(entries) != 1
        or entries[0].get("role") != "baseline"
        or entries[0].get("step") != 0
        or entries[0].get("dataset_role", "validation") != "validation"
    ):
        raise PermissionError(
            "Only rescore Init. Use run_checkpoint_eval for checkpoints."
        )


def matches_iteration_baseline(definition: dict[str, Any]) -> bool:
    """Only reuse the original predictions with the approved iteration Reward."""
    binding = json.loads(os.environ.get("PYROMIND_ITERATION_BASELINE", "{}"))
    sources = definition.get("source_manifest", {}).get("evaluations", [])
    if not binding.get("frozen_reward") or len(sources) != 1:
        return False
    source = sources[0]
    return (
        definition.get("kind") == "prediction_evaluation"
        and definition.get("frozen_reward") == binding["frozen_reward"]
        and source.get("record_format") == "inference_prediction"
        and source.get("role") == "baseline"
        and source.get("step") == 0
        and source.get("dataset_role", "validation") == "validation"
        and source.get("sha256") == binding["predictions_sha256"]
        and source.get("path") == binding["predictions_path"]
    )


def _iteration_init_file(run: Path, name: str) -> dict:
    path = run / name
    if path.resolve(strict=True) != path:
        raise ValueError("Unexpected iteration Init file redirection")
    return json.loads(path.read_bytes())


def _sft_init_submission(workflow: dict, route: _SftInitContext) -> Path:
    graph, _ = detach_replay_declaration(workflow)
    init = init_inference(graph.get("nodes"), route.conversation_id)
    if not init or workflow_sha256(graph) not in route.validated_graphs:
        raise ValueError(
            "Validate a fresh built-in SFT Init for the approved base model and "
            "validation dataset with stage_prediction_init."
        )
    root = Path(WORKSPACE_ROOT).resolve(strict=True)
    run = root / to_storage_api_path(init.output_dir).lstrip("/")
    definition = _iteration_init_file(run, "evaluation-definition.json")
    config = definition["evaluation_config"]
    if (
        definition.get("run_id") != init.run_id
        or definition.get("test_source")
        or definition.get("frozen_reward")
        or config.get("mode") != "baseline_predictions"
        or config.get("baseline_dataset_sha256") != route.dataset_sha256
        or config.get("generation", {}).get("limit") != 0
        or to_storage_api_path(definition["input_path"])
        != to_storage_api_path(init.input_path)
        or _iteration_init_file(run, "evaluation_config.json") != config
        or _iteration_init_file(run, "dataset_config.json")
        != definition["dataset_config"]
    ):
        raise ValueError("SFT Init requires the complete, unchanged validation set")
    return run / "iteration-init.json"


def _iteration_init_submission(workflow: dict, out_id: str) -> Path | None:
    binding = json.loads(os.environ.get("PYROMIND_ITERATION_BASELINE", "{}"))
    route = binding.get("new_init")
    if not route or route["out_id"] != out_id or not binding.get("frozen_reward"):
        return None
    init = iteration_inference(workflow, route["conversation_id"])
    if not init or workflow_sha256(workflow) not in route["validated_graphs"]:
        return None
    root = Path(WORKSPACE_ROOT).resolve(strict=True)
    run = root / to_storage_api_path(init.output_dir).lstrip("/")

    definition = _iteration_init_file(run, "evaluation-definition.json")
    config = definition["evaluation_config"]
    if (
        definition["run_id"] != init.run_id
        or definition.get("frozen_reward") != binding["frozen_reward"]
        or _iteration_init_file(run, "frozen_reward.json") != binding["frozen_reward"]
        or definition.get("test_source")
        or config.get("mode") != "agent_rubric"
        or config.get("generation", {}).get("limit") != 0
        or _iteration_init_file(run, "evaluation_config.json") != config
        or _iteration_init_file(run, "dataset_config.json")
        != definition["dataset_config"]
        or to_storage_api_path(init.input_path)
        != to_storage_api_path(definition["input_path"])
        or init.run_id in route["previous_runs"]
    ):
        raise ValueError(
            "Use a fresh, complete validation Init with the approved Reward"
        )
    return run / "iteration-init.json"


def _iteration_score_submission(nodes: list, out_id: str) -> bool:
    binding = json.loads(os.environ.get("PYROMIND_ITERATION_BASELINE", "{}"))
    if len(nodes) != 1 or binding.get("out_id") != out_id:
        return False
    data = nodes[0].get("data", {})
    if data.get("nodeType") != "CustomCommandCPUNode":
        return False
    args = shlex.split(data.get("config", {}).get("command", ""))
    if len(args) < 6 or args[-4] != "--run-id" or args[-2] != "--output-dir":
        return False
    path = Path(args[-1])
    if not path.is_relative_to(WORKSPACE_ROOT) or ".." in path.parts:
        return False
    if args[-6:-4] != ["python3", str(path / "evaluate_predictions.py")]:
        return False
    definition = json.loads((path / "evaluation-definition.json").read_bytes())
    return (
        args[:-6] == shlex.split(definition.get("reward_environment", ""))
        and definition.get("run_id") == args[-3]
        and matches_iteration_baseline(definition)
    )


def submit_workflow(
    client: PyroMindAPIClient,
    workflow: dict[str, Any],
    *,
    out_id: str,
    name: str | None = None,
    dataset_sample_dir: str | Path | None = None,
    init_purpose: Literal["training_plan", "evaluation_only"] = "training_plan",
    init_task_prompt: str | None = None,
    dsl: str | None = None,
) -> TrainingTaskCreateResponse:
    """Submit once and save the accepted Init, dataset or training receipt."""
    if not out_id.strip():
        raise ValueError("out_id must come from the current execution context")
    if init_purpose not in ("training_plan", "evaluation_only"):
        raise ValueError("Invalid Init purpose")
    try:
        executions = TypeAdapter(list[_ProjectTaskContext]).validate_json(
            os.environ.get("PYROMIND_PROJECT_EXECUTIONS", "[]")
        )
    except ValidationError:
        if any(
            n.get("data", {}).get("nodeType") in {"ModelTrainGRPONode", _GRPO_READER}
            for n in workflow.get("nodes", [])
        ):
            raise ValueError("Invalid Project context for GRPO") from None
        executions = []
    execution = next(
        (entry for entry in executions if out_id in entry.out_ids.values()),
        None,
    )
    addresses = (
        execution.out_ids
        if execution is not None
        else TypeAdapter(dict[str, str]).validate_json(
            os.environ.get("PYROMIND_TASK_CONTEXTS", "{}")
        )
    )
    # Init staging returns a run UUID, not the callback address. Only this
    # conversation's own Init can resolve that UUID to its evaluation context.
    if (
        not executions
        and (owner := os.environ.get("PYROMIND_PREPARATION_CONVERSATION_ID"))
        and out_id not in addresses.values()
        and (init := init_inference(workflow.get("nodes"), owner))
        and out_id == init.run_id
    ):
        if not (address := addresses.get("evaluation", "").strip()):
            raise ValueError(
                "Init requires PYROMIND_TASK_CONTEXTS['evaluation']. "
                "The staged run_id cannot receive callbacks."
            )
        out_id = address
    test_mode = any(
        isinstance(item, dict) and item.get("execution_mode") == "test"
        for item in workflow.get("execution_argos") or []
    )
    if "workflow_debug" in addresses and test_mode != (
        addresses["workflow_debug"] == out_id
    ):
        raise ValueError("Test mode requires the workflow_debug callback address")
    managed_eval = os.environ.get("PYROMIND_EVAL_SUBAGENT_ONLY") == "1"
    if (
        managed_eval
        and has_checkpoint_trainer(workflow)
        and (
            execution is None
            or not execution.requires_checkpoint_watch
            or execution.out_ids.get("workflow_run") != out_id
        )
    ):
        raise ValueError(
            "Use the current Train task workflow_run and register its Eval "
            "checkpoint watch before submitting training"
        )
    if (
        dataset_sample_dir is not None
        and any(entry.requires_dataset_studio for entry in executions)
        and (
            execution is None
            or not execution.requires_dataset_studio
            or out_id != execution.out_ids.get("data_preparation")
        )
    ):
        raise ValueError(
            "Use the current Dataset task data_preparation out_id before submitting"
        )
    if execution is not None and execution.requires_dataset_studio:
        if execution.allow_train_oversampling is not None:
            _, config = dataflow_command_node(workflow)
            command = config.get("command")
            recipe = (
                read_prepared_dataset_recipe(command)
                if isinstance(command, str)
                else None
            )
            if (
                recipe is None
                or recipe.allow_train_oversampling != execution.allow_train_oversampling
            ):
                raise ValueError(
                    "Dataset recipe oversampling differs from the confirmed "
                    "Train policy"
                )
        _check_dataset_sample(workflow, dataset_sample_dir)
    if not has_checkpoint_trainer(workflow) and any(
        node.get("data", {}).get("nodeType") == _GRPO_READER
        for node in workflow.get("nodes", [])
    ):
        if execution is not None and execution.requires_checkpoint_watch:
            raise ValueError(
                "GRPO reader validation cannot use Train's callback. For an "
                "authorized real sample check use a separate reader-only graph, "
                "test_mode=False and PYROMIND_TASK_CONTEXTS['workflow_run']. "
                "workflow_debug is only for authorized tests and can read zero "
                "rows. Keep the Train attempt and Watch unchanged."
            )
        if managed_eval:
            kind = "workflow_debug" if test_mode else "workflow_run"
            if execution is not None or addresses.get(kind) != out_id:
                raise ValueError(f"Use the session {kind} for a standalone GRPO reader")
            if not test_mode:
                for entry in executions:
                    if (
                        entry.is_current_turn
                        and entry.reward_manifest_sha256
                        and entry.training_data
                    ):
                        _check_training_data(
                            workflow,
                            entry.training_data,
                            grpo=True,
                            digests={},
                            reader_probe=True,
                        )
    if execution is not None and execution.requires_checkpoint_watch:
        if execution.checkpoint_directory is None:
            raise ValueError(
                "Register the Eval checkpoint watch before starting training"
            )
        if checkpoint_producer(workflow).directory != execution.checkpoint_directory:
            raise ValueError(
                "The training graph output_path differs from the Eval watch"
            )
    init_receipt = None
    scoring = list(prediction_scorers(workflow.get("nodes"))) if managed_eval else []
    if execution and execution.sft_init and out_id == addresses.get("evaluation"):
        init_receipt = _sft_init_submission(workflow, execution.sft_init)
    elif managed_eval and inference_runtime_paths(workflow.get("nodes")):
        init_receipt = _iteration_init_submission(workflow, out_id)
        if init_receipt is None:
            raise PermissionError(
                "Submit model evaluations through run_checkpoint_eval. For a new "
                "RL Init validate a full frozen Reward workflow and use "
                "PYROMIND_ITERATION_BASELINE.new_init.out_id."
            )
    elif (
        managed_eval
        and os.environ.get("PYROMIND_ITERATION_BASELINE")
        and (scoring or out_id == addresses.get("baseline_score"))
    ):
        if not scoring or not _iteration_score_submission(workflow["nodes"], out_id):
            raise PermissionError(
                "Only rescore Init. Use run_checkpoint_eval for checkpoints."
            )
    elif managed_eval and out_id == addresses.get("baseline_score"):
        if len(scoring) != 1 or len(workflow["nodes"]) != 1:
            raise PermissionError("The baseline address requires one Init scoring job")
        command = scoring[0]
        output = command[command.index("--output-dir") + 1]
        root = Path(WORKSPACE_ROOT) / to_storage_api_path(output).lstrip("/")
        require_baseline_score(
            json.loads((root / "prediction_evaluation.json").read_bytes())
        )
    elif managed_eval and (
        scoring
        or any(
            node.get("data", {}).get("nodeType") == "ModelEvalApiNode"
            for node in workflow.get("nodes", [])
        )
    ):
        raise PermissionError("Submit model evaluations through run_checkpoint_eval")
    _, replay_declaration = detach_replay_declaration(workflow)
    if (
        name is not None
        and name != workflow.get("name")
        and (
            replay_declaration is not None
            or inference_runtime_paths(workflow.get("nodes"))
        )
    ):
        raise ValueError(
            "Do not override the validated evaluation or replay workflow name; "
            "omit name to use workflow['name'], "
            "or rename and revalidate before submission"
        )
    workflow_name = name or workflow.get("name")
    if not isinstance(workflow_name, str) or not workflow_name.strip():
        raise ValueError("Workflow name must not be empty")
    for node in workflow.get("nodes", []):
        if node.get("data", {}).get("nodeType") == "WandbConfigBuilderNode":
            raise ValueError(
                "WandbConfigBuilderNode uses the public W&B service. "
                "Use PyroMindWandbConfigBuilderNode for the platform WORB instance "
                "before submitting this workflow."
            )
    validated_workflow = workflow
    workflow = prepare_sft_tracking(workflow)
    adapter = client.studio.session.get_adapter(client.studio.base_url)
    if not isinstance(adapter, HTTPAdapter) or adapter.max_retries.total != 0:
        raise ValueError("Construct the SDK client with max_retries=0 for submission")
    is_dataset_studio = execution is not None and (
        execution.requires_dataset_studio
        or out_id == execution.out_ids.get("data_preparation")
    )
    grpo = any(
        node.get("data", {}).get("nodeType") == "ModelTrainGRPONode"
        for node in workflow.get("nodes", [])
    )
    with _submission_phase("training_data_validation"):
        if (
            grpo
            and executions
            and (
                execution is None
                or is_dataset_studio
                or execution.out_ids.get("workflow_run") != out_id
                or execution.training_review_pending
                or (
                    not execution.reward_manifest_sha256
                    and any(item.reward_manifest_sha256 for item in executions)
                )
            )
        ):
            raise ValueError("GRPO requires the confirmed Train workflow_run")
        if not is_dataset_studio:
            spec = execution.training_data if execution else None
            if execution and execution.validated_workflow_sha256:
                encoded = json.dumps(
                    validated_workflow,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode()
                if (
                    hashlib.sha256(encoded).hexdigest()
                    != execution.validated_workflow_sha256
                ):
                    raise ValueError("GRPO workflow changed after confirmation")
            if grpo:
                _check_grpo_training_prompts(
                    workflow,
                    manifest_digest=execution.reward_manifest_sha256
                    if execution
                    else None,
                )
                _check_training_data(
                    workflow,
                    spec,
                    grpo=True,
                    digests=execution.training_digests if execution else {},
                )
            else:
                _check_sft_training_data(
                    workflow, spec, execution.training_digests if execution else None
                )
    with _submission_phase("inference_storage_validation"):
        _check_inference_storage(client, workflow)
        prepare_receipt = None
        if (
            not init_receipt
            and execution is None
            and addresses.get("evaluation") == out_id
        ):
            prepare_receipt = _prepare_init_receipt(
                workflow, init_purpose, init_task_prompt
            )
    _, declaration = detach_replay_declaration(workflow)
    if declaration is None:
        declaration = training_replay_declaration(workflow)
    if declaration is not None:
        workflow = attach_replay_declaration(workflow, declaration)
    prepared = materialize_runtime_environment(workflow)
    guard = execution.grpo_zero_signal_steps if grpo and execution else None
    if guard is not None:
        settings = [
            node["data"].get("config", {})
            for node in prepared["nodes"]
            if node.get("data", {}).get("nodeType") == "TrainingConfigBuilderNode"
        ]
        if (
            len(settings) != 1
            or settings[0].get("logging_steps") != 1
            or settings[0].get("resume_from_checkpoint")
        ):
            raise ValueError("GRPO guard requires a fresh run with logging_steps=1")
    bind_training_rewards(prepared, zero_signal_steps=guard)
    if execution is not None and execution.requires_checkpoint_watch:
        retain_checkpoints_for_evaluation(prepared)
    request = studio_task_request(name=workflow_name, workflow=prepared, out_id=out_id)
    if execution is not None or (
        dsl is not None
        and not _matches_validated_dsl(
            dsl,
            workflow_name,
            prepared,
            standalone_run=addresses.get("workflow_run") == out_id,
        )
    ):
        dsl = None
    # Claim after validation, before the first network write. Prepare Init
    # has a shared receipt that may be absent after an accepted submission.
    # Keep a separate marker in the validated run directory so a concurrent
    # call or an uncertain response cannot submit the same staged run again.
    claim_path = init_receipt
    if init_receipt:
        dsl = None
    elif prepare_receipt is not None:
        output = to_storage_api_path(prepare_receipt[1]["output_dir"])
        run_dir = Path(WORKSPACE_ROOT).resolve(strict=True) / output.lstrip("/")
        claim_path = run_dir / ".prepare-init.claim"
    if claim_path:
        try:
            with claim_path.open("x") as claim:
                json.dump(
                    {"status": "unconfirmed", "workflow_id": workflow["id"]}
                    if init_receipt
                    else {"run_id": claim_path.parent.name},
                    claim,
                )
        except FileExistsError:
            if prepare_receipt is not None:
                raise ValueError(
                    "Check prepare-init.json and Studio status. Do not resubmit."
                ) from None
            raise ValueError(
                "Check iteration-init.json and Studio status before resubmitting"
            ) from None
    try:
        with _submission_phase("platform_create"), sdk_request_logging():
            response = create_studio_task(client, request, dsl=dsl)
    except DslSubmissionValidationError:
        if claim_path:
            claim_path.unlink(missing_ok=True)
        raise
    except DslSubmissionUnknownError as exc:
        raise WorkflowSubmissionUncertain(
            "DSL submission result is unconfirmed",
            out_id=exc.out_id,
            trace_id=exc.trace_id,
        ) from None
    except PyroMindAPIError as exc:
        if exc.status_code is not None and 400 <= exc.status_code < 500:
            if claim_path and (
                exc.status_code not in {408, 409, 429}
                or submission_capacity_reason(exc)
            ):
                claim_path.unlink(missing_ok=True)
            raise PyroMindAPIError(
                _submission_rejection_message(exc),
                status_code=exc.status_code,
            ) from None
        diagnostic = _submission_diagnostic(exc, client.studio.base_url)
        raise WorkflowSubmissionUncertain(
            f"Submission result is unconfirmed ({diagnostic})", out_id=out_id
        ) from None
    except (RequestException, ValidationError, ValueError) as exc:
        diagnostic = _submission_diagnostic(exc, client.studio.base_url)
        raise WorkflowSubmissionUncertain(
            f"Submission result is unconfirmed ({diagnostic})", out_id=out_id
        ) from None
    if not response.task_id:
        raise WorkflowSubmissionUncertain("Platform returned no task ID", out_id=out_id)
    if init_receipt:
        try:
            _save_submission_receipt(
                init_receipt,
                {
                    "run_id": init_receipt.parent.name,
                    "task_id": str(response.task_id),
                    "output_dir": str(init_receipt.parent),
                },
            )
        except OSError:
            logging.getLogger(__name__).warning(
                "Studio accepted Init %s. Recover its receipt without resubmitting.",
                response.task_id,
            )
        if execution is None:
            return response
    if prepare_receipt is not None:
        _record_init_submission(*prepare_receipt, task_id=str(response.task_id))
    directory = os.environ.get(TRAIN_SUBMISSION_ENVIRONMENT)
    if execution is not None and directory:
        run_id = f"{execution.project_id}:{execution.task_id}:{execution.attempt}"
        receipt: dict[str, Any] = {
            "task_id": str(response.task_id),
            "out_id": out_id,
        }
        evaluation = out_id == execution.out_ids.get("evaluation")
        if evaluation:
            filename = evaluation_submission_filename(run_id)
            receipt["workflow_id"] = workflow.get("id")
        elif is_dataset_studio or (
            execution.dataset_preflight
            and out_id == execution.out_ids.get("workflow_run")
        ):
            filename = dataset_submission_filename(run_id)
            receipt["workflow_id"] = workflow.get("id")
        elif execution.requires_checkpoint_watch:
            filename = train_submission_filename(run_id)
            receipt["checkpoint_directory"] = execution.checkpoint_directory
        else:
            return response
        path = Path(directory) / filename
        try:
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            _save_submission_receipt(path, receipt)
            if evaluation:
                print(EVAL_SUBMISSION_SAVED, filename, file=sys.stderr, flush=True)
        except OSError:
            logging.getLogger(__name__).warning(
                "Could not save accepted Studio submission receipt"
            )
    return response


def _check_dataset_sample(
    workflow: dict[str, Any], sample_dir: str | Path | None
) -> None:
    try:
        _, config = dataflow_command_node(workflow)
    except ValueError as exc:
        raise ValueError(f"Dataset workflow topology is invalid: {exc}") from exc
    command = config.get("command")
    recipe = read_prepared_dataset_recipe(command) if isinstance(command, str) else None
    if recipe is None or recipe.replay_of_task_id:
        raise ValueError(
            "Prepare the formal Dataset Studio graph with prepare_pipeline"
        )
    if sample_dir is None:
        raise ValueError(
            "Run run_pipeline_locally and pass its output_dir as dataset_sample_dir"
        )
    proof = Path(sample_dir) / VERIFIED_DATASET_SAMPLE
    if not (
        proof.is_relative_to(WORKSPACE_ROOT)
        and proof.resolve() == proof
        and proof.is_file()
        and proof.stat().st_size == 64
    ) or proof.read_bytes() != dataset_recipe_fingerprint(recipe).encode("ascii"):
        raise ValueError(
            "The Dataset Studio recipe differs from the successful local sample, "
            "or the local sample proof is missing. Use run_pipeline_locally with the "
            "same scripts and Train reader contract before submitting."
        )
    root = Path(WORKSPACE_ROOT).resolve()
    for asset in recipe.assets:
        path = root / to_storage_api_path(asset.path).lstrip("/")
        try:
            source = path.resolve(strict=True)
            if not source.is_relative_to(root) or not source.is_file():
                raise ValueError("Recipe asset must be a regular file on Storage")
            with source.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
        except (OSError, ValueError) as exc:
            raise ValueError(
                f"Frozen Dataset asset {asset.role} is missing or unreadable "
                "on Storage. "
                "Use StagingDirectory.mounted with the formal output directory, "
                "or publish the frozen staging files before submitting."
            ) from exc
        if actual != asset.sha256:
            raise ValueError(
                f"Frozen Dataset asset {asset.role} changed on Storage. "
                "Rebuild the formal recipe from the validated scripts."
            )


def _save_submission_receipt(path: Path, receipt: dict[str, Any]) -> None:
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            json.dump(receipt, output)
            output.flush()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def submit_workflow_batch(
    client: PyroMindAPIClient,
    workflows: Iterable[dict[str, Any]],
    *,
    out_id: str,
) -> list[TrainingTaskCreateResponse]:
    """Stop at the first failed shard and preserve every accepted platform ID."""
    accepted = []
    try:
        for workflow in workflows:
            accepted.append(submit_workflow(client, workflow, out_id=out_id))
    except Exception as exc:
        raise WorkflowBatchSubmissionError(accepted, exc) from exc
    return accepted


@dataclass
class DebugBudget:
    """Round state supplied and persisted by the caller, independent of a Tool."""

    accepted: int = 0
    maximum: int = 10
    state_path: Path | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.maximum < 1 or self.accepted < 0:
            raise ValueError("Debug budget must have nonnegative usage and a limit")

    @classmethod
    def load(cls, path: Path, *, maximum: int = 10) -> DebugBudget:
        path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(path) + ".lock"):
            state = _debug_state(path)
        return cls(
            accepted=state.get(WORKFLOW_ATTEMPT_STATE_KEY, 0),
            maximum=maximum,
            state_path=path,
        )

    def save(self) -> None:
        if self.state_path is None:
            raise ValueError("Debug budget has no state file")
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(self.state_path) + ".lock"):
            self._save()

    def _save(self) -> None:
        assert self.state_path is not None
        state = _debug_state(self.state_path)
        state[WORKFLOW_ATTEMPT_STATE_KEY] = self.accepted
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.state_path.parent, delete=False
            ) as destination:
                temporary = Path(destination.name)
                json.dump(state, destination)
                destination.flush()
                os.fsync(destination.fileno())
            os.replace(temporary, self.state_path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def _debug_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    state = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(state, dict):
        raise ValueError("Debug state must be a JSON object")
    attempts = state.get(WORKFLOW_ATTEMPT_STATE_KEY, 0)
    if type(attempts) is not int or attempts < 0:
        raise ValueError("Debug submission count must be a nonnegative integer")
    return state


def submit_debug_workflow(
    client: PyroMindAPIClient,
    workflow: dict[str, Any],
    *,
    out_id: str,
    budget: DebugBudget,
    validator: httpx.Client | None = None,
    validated: bool = False,
    name: str | None = None,
) -> TrainingTaskCreateResponse:
    """Submit a fixed test graph and consume budget only after an accepted task."""
    if budget.state_path is not None:
        budget.state_path.parent.mkdir(parents=True, exist_ok=True)
    lock = (
        FileLock(str(budget.state_path) + ".lock")
        if budget.state_path is not None
        else nullcontext()
    )
    with lock:
        if budget.state_path is not None:
            budget.accepted = _debug_state(budget.state_path).get(
                WORKFLOW_ATTEMPT_STATE_KEY, 0
            )
        if budget.accepted >= budget.maximum:
            raise ValueError("Debug submission limit reached for the current round")
        prepared = prepare_debug_workflow(workflow)
        if validator is not None:
            prepared = _prepare_resource_checked_workflow(validator, prepared)
        elif not validated or prepared != workflow:
            raise ValueError("Pass the already-validated fixed test graph")
        response = submit_workflow(client, prepared, out_id=out_id, name=name)
        budget.accepted += 1
        if budget.state_path is not None:
            try:
                budget._save()
            except (OSError, ValueError) as exc:
                raise DebugBudgetPersistenceError(response) from exc
        return response


def parse_validation_receipt(
    receipt: Path, document: bytes, *, debug: bool = False
) -> dict[str, Any]:
    """Verify the issued content digest before loading execution parameters."""
    if (
        receipt.suffix != ".json"
        or hashlib.sha256(document).hexdigest() != receipt.stem
    ):
        raise ValueError("The validation receipt changed. Revalidate workflow.py.")
    workflow = json.loads(document)
    if (
        not isinstance(workflow, dict)
        or not isinstance(workflow.get("nodes"), list)
        or not isinstance(workflow.get("edges"), list)
    ):
        raise ValueError("Invalid validation receipt. Revalidate workflow.py.")
    modes = [
        item["execution_mode"]
        for item in workflow.get("execution_argos") or []
        if isinstance(item, dict) and "execution_mode" in item
    ]
    if (debug and modes != ["test"]) or (not debug and "test" in modes):
        raise ValueError(
            "Debug requires both a test_mode=True receipt and a debug budget."
        )
    return workflow


def submit_validated_workflow(
    client: PyroMindAPIClient,
    validated_workflow_path: str | Path,
    *,
    out_id: str,
    dsl_path: str | Path | None = None,
    budget: DebugBudget | None = None,
    replay_declaration_path: str | Path | None = None,
    dataset_sample_dir: str | Path | None = None,
    init_purpose: Literal["training_plan", "evaluation_only"] = "training_plan",
    init_task_prompt: str | None = None,
) -> TrainingTaskCreateResponse:
    """Submit once. For Prepare Init, use PYROMIND_TASK_CONTEXTS['evaluation']
    as out_id. The staged run_id identifies files, not the Studio callback.
    """
    path = Path(validated_workflow_path)
    workflow = parse_validation_receipt(
        path, path.read_bytes(), debug=budget is not None
    )
    if budget is not None:
        if replay_declaration_path is not None or dataset_sample_dir is not None:
            raise ValueError(
                "Debug does not accept production replay or dataset inputs"
            )
        return submit_debug_workflow(
            client, workflow, out_id=out_id, budget=budget, validated=True
        )
    if replay_declaration_path is not None:
        workflow = bind_node_replay(
            workflow, json.loads(Path(replay_declaration_path).read_bytes())
        )
    return submit_workflow(
        client,
        workflow,
        out_id=out_id,
        dsl=Path(dsl_path).read_text(encoding="utf-8-sig")
        if dsl_path is not None
        else None,
        dataset_sample_dir=dataset_sample_dir,
        init_purpose=init_purpose,
        init_task_prompt=init_task_prompt,
    )


def submit_prediction_init(
    validated_workflow_path: str | Path, replay_declaration_path: str | Path
) -> None:
    """Submit one first, prediction-only training Init and verify its local receipt."""
    owner = os.environ.get("PYROMIND_PREPARATION_CONVERSATION_ID", "")
    try:
        contexts = TypeAdapter(dict[str, str]).validate_json(
            os.environ.get("PYROMIND_TASK_CONTEXTS", "{}")
        )
        out_id = contexts.get("evaluation")
        project = json.loads(os.environ.get("PYROMIND_PROJECT_EXECUTIONS", "[]"))
    except ValueError:
        raise ValueError("Invalid Init execution context") from None
    if not owner or not out_id or not out_id.strip() or project != []:
        raise ValueError("Use the current preparation session's evaluation context")

    # Check scope first. The common submitter verifies the same content-addressed
    # file again and binds the staged declaration before any Studio request.
    path = Path(validated_workflow_path)
    graph = parse_validation_receipt(path, path.read_bytes())
    init = init_inference(graph["nodes"], owner)
    kinds = [
        n.get("data", {}).get("nodeType")
        for n in graph["nodes"]
        if isinstance(n, dict) and isinstance(n.get("data"), dict)
    ]
    if (
        not init
        or len(kinds) != len(graph["nodes"])
        or kinds.count("VLLMInference") != 1
        or kinds.count("CustomCommandCPUNode") != 1
        or len(kinds) not in (2, 3)
        or set(kinds)
        - {
            "VLLMInference",
            "CustomCommandCPUNode",
            "CloneAndCacheModel",
            "DownloadAndCacheModel",
            "ModelMergeLoraNode",
        }
    ):
        raise ValueError(
            "Use a validated stage_prediction_init workflow for this session"
        )
    root = Path(WORKSPACE_ROOT).resolve(strict=True)
    run = root / to_storage_api_path(init.output_dir).lstrip("/")
    declaration = run / "replay-declaration.json"
    config = _iteration_init_file(run, "evaluation_config.json")
    if (
        Path(replay_declaration_path).resolve(strict=True) != declaration
        or not isinstance(config, dict)
        or config.get("mode") != "baseline_predictions"
    ):
        raise ValueError(
            "Use this prediction Init's original staged declaration and config"
        )

    folder = root / "agent-runs" / owner
    if (folder / "prepare-init.json").exists():
        prior = _iteration_init_file(folder, "prepare-init.json")
        if not isinstance(prior, dict) or prior.get("run_id") == init.run_id:
            raise ValueError("Check the existing Init receipt. Do not resubmit.")
    with PyroMindAPIClient(max_retries=0) as client:
        task = submit_validated_workflow(
            client, path, out_id=out_id, replay_declaration_path=declaration
        )
        print(json.dumps({"task_id": task.task_id, "status": task.status}), flush=True)
        try:
            receipt = _iteration_init_file(folder, "prepare-init.json")
            if (
                isinstance(receipt, dict)
                and receipt.get("task_id") == str(task.task_id)
                and receipt.get("run_id") == init.run_id
                and receipt.get("output_dir") == init.output_dir
                and receipt.get("purpose") == "training_plan"
            ):
                return
        except (OSError, ValueError, RuntimeError):
            pass
        raise RuntimeError(
            "Studio accepted this Init. Reconcile prepare-init.json with the "
            "reported task. Do not resubmit."
        )


def submit_validated_workflows(
    client: PyroMindAPIClient,
    validated_workflow_paths: Iterable[str | Path],
    *,
    out_id: str,
) -> list[TrainingTaskCreateResponse]:
    return submit_workflow_batch(
        client,
        (
            parse_validation_receipt(path, path.read_bytes())
            for path in map(Path, validated_workflow_paths)
        ),
        out_id=out_id,
    )
