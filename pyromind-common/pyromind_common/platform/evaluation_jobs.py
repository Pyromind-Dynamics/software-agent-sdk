"""Submit and reconcile one custom Evaluation SDK run per checkpoint attempt."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from copy import copy
from importlib.metadata import version
from inspect import getsource
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

from filelock import FileLock
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)
from pyflakes.checker import Checker
from pyflakes.messages import (
    UndefinedExport,
    UndefinedLocal,
    UndefinedName,
)
from pyromind_sdk import EvaluationJobCreateRequest, PyroMindAPIClient
from pyromind_sdk.client.base import PyroMindAPIError
from pyromind_sdk.token import TokenError
from requests.exceptions import ConnectTimeout, ProxyError, RequestException
from urllib3.exceptions import (
    MaxRetryError,
    NewConnectionError,
    ProxyError as ProxyConnectError,
)

from pyromind_common.platform.evaluation_core import GenerationOptions
from pyromind_common.platform.evaluation_dataset_loader import (
    echomind_checkpoint_options,
    echomind_extract_json_object,
    echomind_generation_matches,
    echomind_load_samples,
    echomind_match_xyxy,
    echomind_openai_endpoint,
    echomind_parse_numbered_xyxy,
    echomind_read_runner_config,
    echomind_score_xyxy,
    echomind_split_generation,
    evaluation_sample_source,
)
from pyromind_common.platform.evaluation_html import (
    EvaluationHtml,
    InvalidEvaluationHtml,
    Layout,
    preview_references,
    render_evaluation,
    report_error_kind,
    stored_report_inputs,
    validate_report_fragment,
)
from pyromind_common.platform.evaluation_timing import start_task_timings
from pyromind_common.platform.frozen_checkpoint import (
    MAX_ATIF_PREVIEW_FILES,
    frozen_checkpoint_script,
    previous_descriptor_worker,
    previous_diagnostic_worker,
    previous_generation_worker,
    previous_label_worker,
    previous_length_worker,
    previous_media_worker,
    previous_thinking_worker,
)
from pyromind_common.platform.inspection import workflow_execution_state
from pyromind_common.platform.paths import to_storage_api_path
from pyromind_common.platform.workflow_replay import workflow_sha256
from pyromind_common.platform.workflows import (
    SubmissionCapacityError,
    evaluation_capacity_rejected,
    submit_workflow_request,
)
from pyromind_runtime.ports.storage import (
    EvaluationStorage,
    EvaluationStorageAuthenticationError,
    EvaluationStorageMissingError,
    EvaluationStorageTooLargeError,
    EvaluationStorageUnavailableError,
)


_EVAL_LEGACY_HELPERS = (
    evaluation_sample_source,
    echomind_load_samples,
    echomind_read_runner_config,
    echomind_openai_endpoint,
)
_EVAL_ANSWER_HELPERS = (*_EVAL_LEGACY_HELPERS, echomind_extract_json_object)
_EVAL_HOST_HELPERS = (*_EVAL_ANSWER_HELPERS, echomind_split_generation)
_EVAL_COMPARISON_HELPERS = (*_EVAL_HOST_HELPERS, echomind_generation_matches)
_EVAL_CHECKPOINT_HELPERS = (*_EVAL_COMPARISON_HELPERS, echomind_checkpoint_options)


class ClusterPreflightRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expected_cluster: str | None = None
    wait_for_available: bool = True
    purpose: Literal["evaluation", "workflow"] = "evaluation"

    @field_validator(
        "purpose",
        mode="before",
        json_schema_input_type=Literal["evaluation", "workflow", "eval"],
    )
    @classmethod
    def normalize_purpose(cls, value: object) -> object:
        # The plan stage is called Eval. Canonicalize its short name before
        # constructing the shared probe key and deciding whether to check Jobs.
        return "evaluation" if value == "eval" else value


class CheckpointEvalRetry(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    operation: Literal["retry_failed"]
    expected_cluster: str | None = None
    training_run: str = Field(min_length=1, max_length=128)
    step: int | None = Field(default=None, ge=0)


class CheckpointEvalInspection(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    operation: Literal["inspect", "retry"]
    expected_cluster: str | None = None
    run_id: int | None = Field(default=None, ge=1)
    attempt_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")
    scoring_script_path: str | None = Field(default=None, exclude=True, max_length=512)

    @model_validator(mode="after")
    def verify_identity(self):
        if (self.run_id is None) == (self.attempt_id is None):
            raise ValueError("Provide exactly one run_id or attempt_id")
        if self.scoring_script_path is not None and self.operation != "retry":
            raise ValueError(
                "A script requires an explicit checkpoint retry or test retry"
            )
        return self


def evaluation_sdk_failure(error: PyroMindAPIError | TokenError, stage: str) -> dict:
    """Expose a credential-free platform failure through the Eval receipt."""
    detail: dict[str, str | int | None] = {
        "stage": "token_exchange" if isinstance(error, TokenError) else stage,
        "error": type(error.__cause__ or error).__name__,
    }
    if isinstance(error, PyroMindAPIError):
        # SDK raises inside an except block without an explicit "from".
        cause = error.__cause__ or error.__context__
        if cause is not None and error.status_code is None:
            detail["error"] = type(cause).__name__
        if isinstance(cause, RequestException) and error.status_code is None:
            transport = cause.args[0] if cause.args else None
            reason = transport.reason if isinstance(transport, MaxRetryError) else None
            # Only retry failures before the HTTP request was sent. A reset
            # reading a response or a 5xx can already have created the resource.
            if (
                isinstance(cause, ConnectTimeout)
                or isinstance(reason, NewConnectionError)
                or (
                    isinstance(cause, ProxyError)
                    and isinstance(reason, ProxyConnectError)
                    and reason.args[0] == "Unable to connect to proxy"
                )
            ):
                detail["delivery"] = "not_sent"
        detail.update(
            http_status=error.status_code,
            error_code=error.error_code,
            trace_id=error.trace_id,
        )
    elif match := re.search(r"\(HTTP ([1-5]\d\d)\)", str(error)):
        detail["http_status"] = int(match.group(1))
    return detail


def _record_submission_failure(
    state: dict, error: PyroMindAPIError, stage: str
) -> dict:
    failure = evaluation_sdk_failure(error, stage)
    state["submission_failure"] = failure
    if isinstance(error, SubmissionCapacityError):
        # Keep the existing receipt format, including the original SDK error type.
        failure.update(delivery="capacity_rejected", error=error.original_error)
        if error.retry:
            state["capacity_retries"] = error.retry["retries"]
            state["submission_retry_at"] = error.retry["retry_at"]
        else:
            state.update(
                phase="failed", error="Evaluation submission quota retries exhausted"
            )
    elif failure.get("delivery") == "not_sent":
        count = state.get("connect_failures", 0) + 1
        state["connect_failures"] = count
        state["submission_retry_at"] = time.time() + (5, 15, 60, 300)[min(count - 1, 3)]
    return failure


def _available_gpu_products(client: PyroMindAPIClient) -> list[str]:
    return [
        card.display_name
        for card in client.get_gpu_info(available_only=True)
        if card.display_name
    ]


def check_evaluation_routes(
    client: PyroMindAPIClient, *, include_jobs: bool = True
) -> dict:
    """Probe the selected account and route without creating platform resources."""

    result: dict[str, Any] = {
        "sdk_version": version("pyromind-sdk"),
        "cluster": client.evaluations.cluster,
        "portal": client.evaluations.base_url,
    }

    if not include_jobs:
        try:
            result["gpu"] = _available_gpu_products(client)
        except (TokenError, PyroMindAPIError) as error:
            result["gpu"] = evaluation_sdk_failure(error, "gpu")
        return result

    # The GPU and Eval Jobs SDK clients own distinct HTTP sessions.
    with ThreadPoolExecutor(max_workers=1) as pool:
        gpu = pool.submit(_available_gpu_products, client)
        try:
            jobs = client.evaluations.list_jobs(page_size=1)
            result["jobs"] = {"reachable": isinstance(jobs["items"], list)}
        except (TokenError, PyroMindAPIError) as error:
            result["jobs"] = evaluation_sdk_failure(error, "jobs")
        try:
            result["gpu"] = gpu.result()
        except (TokenError, PyroMindAPIError) as error:
            result["gpu"] = evaluation_sdk_failure(error, "gpu")
    return result


_ReportHtml = Annotated[
    str,
    Field(min_length=1, max_length=12288),
    AfterValidator(validate_report_fragment),
]


class CheckpointEvalWatch(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    operation: Literal["watch"]
    expected_cluster: str | None = None
    layout: Layout = "single-turn"
    report_html: _ReportHtml | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    training_run: str = Field(min_length=1, max_length=128)
    training_node: str = Field(min_length=1, max_length=128)
    directory: str
    node_id: str = Field(min_length=1, max_length=128)
    recipe: str = Field(min_length=1, max_length=128)
    rubric: str = Field(min_length=1, max_length=24000)
    sample_data: str = Field(min_length=1, max_length=1000000)
    gpu_product: str = Field(min_length=1)
    max_model_len: int | None = Field(
        default=None, gt=0, exclude_if=lambda value: value is None
    )
    gpu_count: int = Field(default=1, ge=1, le=8)

    @model_validator(mode="after")
    def verify_directory(self):
        path = PurePosixPath(self.directory)
        if (
            not self.directory.startswith("/workspace/")
            or str(path) != self.directory
            or ".." in path.parts
        ):
            raise ValueError("Use a normalized checkpoint directory under /workspace")
        return self


class CheckpointEvalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    expected_cluster: str | None = None
    layout: Layout = "single-turn"
    report_html: _ReportHtml | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    kind: Literal["baseline", "checkpoint", "test"] = "checkpoint"
    training_run: str = Field(
        min_length=1,
        max_length=128,
        description=(
            "Execution binding. Independent planned model evaluations use their own "
            "execution run ID; post-training evaluations may use the model producer's "
            "training run ID."
        ),
    )
    node_id: str = Field(min_length=1, max_length=128)
    step: int | None = Field(default=None, ge=0)

    recipe: str = Field(min_length=1, max_length=128)
    rubric: str = Field(min_length=1, max_length=24000)
    sample_data: str = Field(min_length=1, max_length=1000000)
    inference_mode: Literal["local", "external"] = "local"
    max_model_len: int | None = Field(
        default=None,
        gt=0,
        exclude_if=lambda value: value is None,
        description="Local checkpoint, watch or test context capacity in tokens.",
    )
    model_path: str | None = None
    openai_endpoint: str | None = None
    model: str | None = None
    checkpoint: str
    gpu_product: str | None = Field(default=None, min_length=1)
    gpu_count: int = Field(default=1, ge=1, le=8)
    attempt: int = Field(default=1, ge=1)
    operation: Literal["submit", "inspect"] = "submit"
    frozen_reward: dict[str, str] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    scoring_script_path: str | None = Field(default=None, exclude=True, max_length=512)

    @model_validator(mode="before")
    @classmethod
    def default_baseline_address(cls, data: Any) -> Any:
        if isinstance(data, dict) and data.get("kind") == "baseline":
            baseline = {"training_run": "baseline", "node_id": "init-baseline", **data}
            if (
                baseline.get("inference_mode", "local") == "local"
                and baseline.get("model_path") is None
            ):
                baseline["model_path"] = baseline.get("checkpoint")
            return baseline
        return data

    @model_validator(mode="after")
    def verify_model_paths(self):
        if self.max_model_len is not None and (
            self.kind == "baseline" or self.inference_mode != "local"
        ):
            raise ValueError("max_model_len requires a local checkpoint or test")
        binding = self.frozen_reward
        if binding is not None:
            if (
                self.kind == "baseline"
                or self.inference_mode != "local"
                or binding.keys() != {"directory", "manifest_sha256"}
                or not re.fullmatch("[a-f0-9]{64}", binding["manifest_sha256"])
                or to_storage_api_path(binding["directory"]) != binding["directory"]
            ):
                raise ValueError("Invalid frozen Reward checkpoint binding")
            self.frozen_reward = dict(sorted(binding.items()))
        if self.kind == "checkpoint" and self.step is None:
            raise ValueError("A checkpoint evaluation requires the saved step")
        if self.inference_mode == "local" and (
            not self.model_path or not self.gpu_product
        ):
            raise ValueError("Local inference requires model_path and gpu_product")
        if self.inference_mode == "external":
            url = urlsplit(self.openai_endpoint or "")
            if (
                not self.model
                or not url.hostname
                or url.scheme not in {"https", "http"}
                or url.username
                or url.password
                or url.query
                or url.fragment
            ):
                raise ValueError(
                    "External inference requires a model and an HTTP endpoint "
                    "without credentials"
                )
        for value in filter(None, (self.model_path, self.checkpoint)):
            if (
                not value.startswith("/workspace/")
                or ".." in PurePosixPath(value).parts
            ):
                raise ValueError("Use a bound /workspace model or checkpoint")
        return self

    @model_validator(mode="after")
    def verify_scoring_script_path(self):
        if self.scoring_script_path is None:
            return self
        path = PurePosixPath(self.scoring_script_path)
        if (
            self.operation != "submit"
            or self.kind not in {"checkpoint", "test"}
            or self.attempt < 2
        ):
            raise ValueError(
                "A script requires an explicit checkpoint retry or test retry"
            )
        if (
            str(path) != self.scoring_script_path
            or not path.is_relative_to("public_data")
            or ".." in path.parts
            or "\\" in self.scoring_script_path
            or path.suffix != ".py"
        ):
            raise ValueError(
                "Use a Python file under this conversation's public_data directory"
            )
        return self


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def is_checkpoint_tokenizer_load_error(error: str) -> bool:
    return (
        "self._set_model_specific_special_tokens" in error
        and "AttributeError: 'list' object has no attribute 'keys'" in error
    )


PREFLIGHT_VERSION_MISMATCH = "Scorer differs from the preflight version"


def has_submission_evidence(receipt: dict) -> bool:
    return receipt.get("phase") in {
        "creating_job",
        "job_created",
        "creating_run",
        "submitted",
        "waiting_report",
        "report_ready",
    } or any(
        receipt.get(k)
        for k in (
            "job_id",
            "run_id",
            "task_id",
            "workflow_id",
            "out_id",
            "live",
            "canceled",
            "scoring_proof",
            "scoring_verified",
            "submission_failure",
        )
    )


def can_repair_evaluation(row: dict, *, model_preparation: bool = False) -> bool:
    """Whether a new explicit attempt can reuse the failed script for repair."""
    receipt = row["receipt"]
    if receipt.get("failure_category") == "script_binding":
        # An explicit retry can re-run preflight only before any platform work.
        return (
            row["status"] == "failed"
            and row.get("kind") == "checkpoint"
            and not (row.get("config") or {}).get("frozen_reward")
            and receipt.get("phase") == "failed"
            and receipt.get("error") == PREFLIGHT_VERSION_MISMATCH
            and not has_submission_evidence(receipt)
        )
    if (
        row["status"] == "failed"
        and receipt.get("failure_category") == "script_preflight"
        and not receipt.get("run_id")
        and not receipt.get("job_id")
        and receipt.get("error")
    ):
        return True
    # Editing the evaluation script cannot fix a tokenizer that prevents the
    # inference service from starting. Only a managed model preparation path
    # can repair this failure before the next service launch.
    if not model_preparation and is_checkpoint_tokenizer_load_error(
        str(receipt.get("error", ""))
    ):
        return False
    sample_data = row.get("config", {}).get("sample_data")
    if isinstance(sample_data, str):
        try:
            validate_evaluation_sample_data(sample_data)
        except ValueError:
            return False
    return (
        row["status"] == "failed"
        and bool(receipt.get("run_id"))
        and (
            str(receipt.get("task_status")).lower() == "failed"
            or receipt.get("result_validation_failed") is True
            or evaluation_capacity_rejected(receipt)
        )
        and bool(receipt.get("error"))
    )


def matches_evaluation_retry(row: dict, config: dict) -> bool:
    expected = {**row["config"], "attempt": row["attempt"] + 1}
    if config == expected:
        return True
    # A failed local test can outgrow the runner's default context window.
    if row["kind"] != "test" or expected.get("inference_mode") != "local":
        return False
    capacity = config.get("max_model_len")
    if type(capacity) is not int or config != {**expected, "max_model_len": capacity}:
        return False
    overflow = re.search(
        r"Input length \((\d+)\) exceeds model's maximum context length \((\d+)\)",
        str(row["receipt"].get("error", "")),
    )
    return bool(overflow and capacity >= int(overflow[1]) > int(overflow[2]))


def write_receipt(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False))
    os.replace(temporary, path)


def _report_failure(previous: dict, error: InvalidEvaluationHtml) -> dict:
    # Wall clock for persisted scheduling across restarts. A deliberate inspect
    # can still reconcile the existing Run immediately.
    message = str(error)[:500]
    code = report_error_kind(message)
    same = previous.get("report_error_code") == code
    failures = int(previous.get("report_failures", 0)) + 1 if same else 1
    delays = (
        (60, 300, 900, 1800) if code == "browser_environment" else (15, 60, 300, 900)
    )
    return {
        "error": message,
        "report_error_code": code,
        "report_failures": failures,
        "report_retry_at": int(time.time()) + delays[min(failures - 1, 3)],
    }


def sample_envelope(sample_data: str) -> dict | str:
    if sample_data.lstrip().startswith("{"):
        try:
            return json.loads(sample_data)
        except ValueError:
            pass
    return sample_data


DEFAULT_CHECKPOINT_WINDOW = 8192


def checkpoint_context_length(
    request: CheckpointEvalWatch | CheckpointEvalRequest,
    *,
    frozen: bool,
    inherited_output: int | None = None,
) -> int | None:
    """Use identical runner defaults for Watch admission and actual submission."""
    if request.max_model_len is not None or not frozen:
        return request.max_model_len
    descriptor = sample_envelope(request.sample_data)
    # A path-only frozen Watch inherits the approved Init before its first Run.
    output_tokens = inherited_output
    if isinstance(descriptor, dict) and isinstance(
        generation := descriptor.get("generation", {}), dict
    ):
        output_tokens = generation.get("max_tokens", descriptor.get("max_tokens"))
    if type(output_tokens) is int and output_tokens >= DEFAULT_CHECKPOINT_WINDOW:
        return DEFAULT_CHECKPOINT_WINDOW + output_tokens
    return None


def frozen_sample_data(original: str, supplied: str) -> str:
    """Restore the exact Watch bytes for a re-serialized or expanded descriptor."""
    if original == supplied:
        return original
    source, candidate = sample_envelope(original), sample_envelope(supplied)
    if not isinstance(source, dict) or not isinstance(candidate, dict):
        return supplied
    path = source.get("dataset_path")
    if not isinstance(path, str) or not path:
        return supplied
    # Only strip redundant aliases added to the original. Never accept a changed
    # path, mapping, filter, or decode value as a revision to a frozen Watch.
    if "dataset" not in source and candidate.get("dataset") == {"path": path}:
        candidate.pop("dataset")
    prompt = source.get("prompt_field")
    if (
        isinstance(prompt, str)
        and prompt
        and "dataset_mapping" not in source
        and candidate.get("dataset_mapping") == {"user_prompt_field": prompt}
    ):
        candidate.pop("dataset_mapping")
    generation = candidate.get("generation")
    if "generation" not in source and isinstance(generation, dict) and generation:
        for key in ("temperature", "max_tokens"):
            if key in source and key in generation and key not in candidate:
                candidate[key] = generation.pop(key)
        if not generation:
            candidate.pop("generation")
    if json.dumps(source, sort_keys=True) == json.dumps(candidate, sort_keys=True):
        return original
    return supplied


def validate_evaluation_sample_data(sample_data: str) -> None:
    text = sample_data.strip()
    envelope = sample_envelope(text)
    source = evaluation_sample_source(envelope)
    if text.startswith(("{", "[")) and not isinstance(envelope, dict):
        source = None
    if source is None:
        rows = echomind_load_samples(envelope)
        if rows and all(isinstance(row, dict) for row in rows):
            return
    elif (
        source
        and not any(ord(char) < 32 for char in source)
        and (":" not in source or source.startswith("file:///"))
        and PurePosixPath(source).suffix.lower() in {".json", ".jsonl", ".ndjson"}
        and ".." not in PurePosixPath(source).parts
    ):
        return
    raise ValueError(
        "sample_data requires a dataset file path, JSON/JSONL sample objects, "
        "or a JSON object with dataset_path; put instructions in rubric"
    )


def declared_sample_count(sample_data: str) -> int | None:
    envelope = sample_envelope(sample_data)
    if not isinstance(envelope, dict) or not evaluation_sample_source(envelope):
        return None
    for scope in (envelope.get("dataset"), envelope):
        if not isinstance(scope, dict):
            continue
        for field in ("num_samples", "n_records", "records"):
            count = scope.get(field)
            if type(count) is int and count > 0:
                return count
    return None


def sample_ids_digest(rows: list[dict]) -> str | None:
    ids = [
        value
        for row in rows
        if isinstance(value := row.get("id", row.get("sample_id")), str) and value
    ]
    if len(set(ids)) != len(rows):
        return None
    return digest(json.dumps(sorted(ids), ensure_ascii=False))


def _mounted_evaluation_dataset(
    storage: EvaluationStorage, sample_data: str
) -> tuple[list[dict], bytes]:
    source = evaluation_sample_source(sample_envelope(sample_data))
    if not isinstance(source, str) or not source.startswith("/workspace/"):
        return [], b""
    path = PurePosixPath(source)
    if ".." in path.parts or path.suffix.lower() not in (".json", ".jsonl", ".ndjson"):
        return [], b""
    try:
        raw = storage.read("/" + str(path.relative_to("/workspace")))
    except (EvaluationStorageMissingError, EvaluationStorageTooLargeError):
        return [], b""
    rows = echomind_load_samples(raw.decode("utf-8-sig"))
    if not rows or not all(isinstance(row, dict) for row in rows):
        raise ValueError(
            "The bound evaluation dataset contains no usable sample objects"
        )
    return rows, raw


def _init_generation(
    storage: EvaluationStorage, baseline: dict, dataset_sha256: str
) -> dict | None:
    """Only trust the completed Init for this exact validation dataset."""
    path = baseline.get("evaluation_config_path")
    if not path or baseline.get("dataset_sha256") != dataset_sha256:
        return None
    expected = baseline.get("evaluation_config_sha256")
    try:
        config = json.loads(storage.read(path))
        if (
            not isinstance(config, dict)
            or (expected and workflow_sha256(config) != expected)
            or config.get("mode") not in ("baseline_predictions", "agent_rubric")
            or config.get("baseline_dataset_sha256")
            != (dataset_sha256 if config["mode"] == "baseline_predictions" else None)
            or not config.get("generation")
        ):
            raise ValueError("Invalid Init configuration")
        options = GenerationOptions.model_validate(config["generation"])
    except EvaluationStorageUnavailableError:
        if expected:
            raise
        return None
    except (EvaluationStorageMissingError, ValueError) as exc:
        if expected:
            raise InvalidEvaluationScript(
                "The verified Init configuration is missing or changed"
            ) from exc
        # A runner with its own parameters can still score without an Init file.
        return None
    generation = options.model_dump(exclude_unset=True)
    # Init uses zero for unlimited. Custom scorers may treat it as zero samples.
    if not options.limit:
        generation.pop("limit", None)
    return generation or None


def read_checkpoint_inputs(
    storage: EvaluationStorage,
    sample_data: str,
    baseline: dict,
    *,
    examples: bool = False,
) -> tuple[dict, list[str], dict | None]:
    """Read the two approved inputs concurrently, then bind them by digest."""
    expected = baseline.get("dataset_sha256")
    parallel = (
        expected
        and baseline.get("evaluation_config_path")
        and getattr(storage, "parallel_evaluation_io", False) is True
    )
    with ThreadPoolExecutor(max_workers=1) if parallel else nullcontext() as pool:
        config = (
            pool.submit(_init_generation, storage, baseline, expected)
            if pool and expected
            else None
        )
        rows, raw = _mounted_evaluation_dataset(storage, sample_data)
        identity = _sample_identity(rows, raw, None, baseline)
        generation = None
        if expected and identity.get("dataset_sha256") == expected:
            generation = (
                config.result()
                if config
                else _init_generation(storage, baseline, expected)
            )
        if baseline.get("evaluation_config_sha256") and (
            not generation
            or identity.get("expected_sample_count") != baseline.get("num_samples")
            or identity.get("expected_sample_ids_sha256")
            != baseline.get("sample_ids_sha256")
        ):
            raise InvalidEvaluationScript(
                "Checkpoint inputs differ from the verified Init"
            )
    return identity, _sample_examples(rows) if examples else [], generation


def source_sample_identity(
    storage: EvaluationStorage,
    sample_data: str,
    *,
    frozen_reward: dict[str, str] | None = None,
    init_baseline: dict | None = None,
) -> dict:
    try:
        rows, raw = _mounted_evaluation_dataset(storage, sample_data)
    except ValueError as error:
        if frozen_reward is not None:
            raise InvalidEvaluationScript(
                "Frozen Eval could not parse the bound dataset"
            ) from error
        raise
    return _sample_identity(rows, raw, frozen_reward, init_baseline)


def _sample_identity(
    rows: list[dict],
    raw: bytes,
    frozen_reward: dict[str, str] | None,
    init_baseline: dict | None = None,
) -> dict:
    ids = sample_ids_digest(rows)
    dataset_sha = hashlib.sha256(raw).hexdigest()
    binding = {}
    if frozen_reward is not None:
        if not rows or not ids:
            raise InvalidEvaluationScript(
                "Frozen Eval requires a readable mounted dataset with unique IDs"
            )
        binding = {"reward_manifest_sha256": frozen_reward["manifest_sha256"]}
    elif (
        init_baseline
        and init_baseline.get("dataset_sha256") == dataset_sha
        and init_baseline.get("num_samples") == len(rows)
        and init_baseline.get("sample_ids_sha256") != ids
        and isinstance(field := init_baseline.get("id_field"), str)
        and all(row.get(field) is not None for row in rows)
    ):
        # Init stringifies the mapped sample ID. A native ID may identify a
        # shared input (e.g. an image), not the individual question.
        mapped = sample_ids_digest([{"id": str(row[field])} for row in rows])
        if mapped and mapped == init_baseline.get("sample_ids_sha256"):
            ids = mapped
    if not rows:
        return {}
    return {
        "dataset_sha256": dataset_sha,
        "expected_sample_count": len(rows),
        "expected_sample_ids_sha256": ids,
        **binding,
    }


def source_sample_examples(storage: EvaluationStorage, sample_data: str) -> list[str]:
    """Provide bounded examples of the mounted data to the scoring-script author."""
    try:
        rows, _ = _mounted_evaluation_dataset(storage, sample_data)
    except (EvaluationStorageUnavailableError, ValueError):
        return []
    return _sample_examples(rows)


def source_sample_evidence(
    storage: EvaluationStorage, sample_data: str, *, init_baseline: dict | None = None
) -> tuple[dict, list[str]]:
    """Bind scoring examples and expected sample IDs to the same file read."""
    rows, raw = _mounted_evaluation_dataset(storage, sample_data)
    return _sample_identity(rows, raw, None, init_baseline), _sample_examples(rows)


def _sample_examples(rows: list[dict]) -> list[str]:
    examples = []
    for row in rows[:3]:
        sample = json.dumps(row, ensure_ascii=False)
        if len(sample) > 4096:
            sample = sample[:1536] + "\n[…]\n" + sample[-2555:]
        examples.append(sample)
    return examples


def _revoke_scoring(receipt: dict) -> None:
    for field in (
        "verified_execution",
        "verified_sample_ids_sha256",
        "scoring_verified",
        "scoring_proof",
        "platform_timings_ms",
        "request_counts",
    ):
        receipt.pop(field, None)


def _scoring_proof(receipt: dict, aggregate: dict) -> dict:
    return {
        "execution": receipt["verified_execution"],
        "script_sha256": receipt.get("script_sha256"),
        "dataset_sha256": receipt.get("dataset_sha256"),
        "num_samples": receipt.get("expected_sample_count"),
        "sample_ids_sha256": receipt.get("verified_sample_ids_sha256"),
        "metrics_sha256": digest(json.dumps(aggregate, sort_keys=True)),
    }


def matches_frozen_preflight(receipt: dict) -> bool:
    checked = receipt.get("preflight")
    return (
        isinstance(checked, dict)
        and checked.get("frozen") is True
        and checked.get("validation_failures") == 0
        and all(
            checked.get(source) and checked[source] == receipt.get(target)
            for source, target in (
                ("script_sha256", "script_sha256"),
                ("dataset_sha256", "dataset_sha256"),
                ("sample_ids_sha256", "verified_sample_ids_sha256"),
                ("sample_count", "expected_sample_count"),
            )
        )
    )


def read_run_output_manifest(storage: EvaluationStorage, run_id: int) -> dict:
    try:
        manifest = json.loads(
            storage.read(f"/evaluations/output/runs/{run_id}/.runner/result.json")
        )
    except EvaluationStorageMissingError:
        return {}
    return manifest if isinstance(manifest, dict) else {}


def verified_run_identity(
    storage: EvaluationStorage, run_id: int, request: CheckpointEvalRequest
) -> dict:
    try:
        config = json.loads(
            storage.read(f"/evaluations/output/runs/{run_id}/.runner/config.json")
        )
    except EvaluationStorageMissingError:
        if request.max_model_len is not None:
            raise ValueError("Missing runner configuration for max_model_len") from None
        return {}
    options = config.get("extra_params") if isinstance(config, dict) else None
    if not isinstance(options, dict) or str(config.get("run_id")) != str(run_id):
        raise ValueError("Platform Eval runner configuration has a different run ID")
    field = "model_path" if request.inference_mode == "local" else "model"
    if options.get(field) != getattr(request, field):
        raise ValueError("Platform Eval runner configuration uses a different model")
    if (
        request.max_model_len is not None
        and options.get("max_model_len") != request.max_model_len
    ):
        raise ValueError("Platform Eval runner uses a different max_model_len")
    if (
        request.frozen_reward
        or (
            request.kind in {"checkpoint", "test"}
            and ("checkpoint_step" in options or "checkpoint_path" in options)
        )
    ) and (
        options.get("checkpoint_step") != request.step
        or (request.frozen_reward or "checkpoint_path" in options)
        and options.get("checkpoint_path") != request.checkpoint
    ):
        raise ValueError(
            "Frozen Eval runner uses a different checkpoint"
            if request.frozen_reward
            else "Eval runner uses a different checkpoint"
        )
    return {
        "run_id": run_id,
        "training_run": request.training_run,
        "stage": request.node_id,
        "step": request.step,
        "checkpoint": request.checkpoint,
        field: options[field],
    }


def run_output_path(run_id: int, reference: str) -> str:
    output = PurePosixPath(f"/evaluations/output/runs/{run_id}")
    path = PurePosixPath(reference)
    if path.is_relative_to("/workspace"):
        path = PurePosixPath("/") / path.relative_to("/workspace")
    if not path.is_absolute():
        path = output / path
    if not path.is_relative_to(output) or ".." in path.parts:
        raise ValueError(
            "Evaluation artifacts must be inside the platform run directory"
        )
    return str(path)


def read_run_metrics(
    storage: EvaluationStorage, run_id: int, manifest: dict
) -> dict | None:
    declared = manifest.get("metrics_path") or manifest.get("result_metrics_path")
    reference = declared if isinstance(declared, str) and declared else "metrics.json"
    try:
        metrics = json.loads(storage.read(run_output_path(run_id, reference)))
    except EvaluationStorageMissingError:
        return None
    return metrics if isinstance(metrics, dict) else None


_EVAL_TIMING_FIELDS = {
    "submission": (
        "script_binding",
        "gpu_check",
        "input_read_total",
        "input_binding",
        "placeholder_browser",
        "placeholder_write",
        "create_job",
        "create_run",
    ),
    "execution": ("first_running_observed", "completion_observed"),
    "verified": (
        "input_validation",
        "model_lookup",
        "first_response",
        "request_p50",
        "request_p95",
        "request_max",
        "inference",
        "media_drain",
        "scoring",
        "output",
        "total",
    ),
    "envelope": ("submit_to_worker", "worker_end_to_completion_observed"),
    "platform": (
        "created_to_start",
        "task",
        "start_to_node_18",
        "node_18",
        "node_18_to_10",
        "node_10",
        "node_10_to_finish",
        "finish_to_observed",
    ),
    "publish": (
        "atif_fetch",
        "atif_read_total",
        "asset_copy",
        "render",
        "browser_validation",
        "storage_write",
        "platform_update",
    ),
}


def evaluation_request_counts(
    value: object, expected: int | None = None
) -> dict[str, int]:
    """Only keep complete, consistent transport totals from GT workers."""
    fields = ("samples", "retried_samples", "retries", "rate_limited")
    if not isinstance(value, dict) or not all(
        type(value.get(k)) is int for k in fields
    ):
        return {}
    samples, retried, retries, throttled = (value[k] for k in fields)
    # The runner accepts at most ten retries for any one sample.
    if (
        samples <= 0
        or (expected is not None and samples != expected)
        or not 0 <= retried <= samples
        or not retried <= retries <= 10 * retried
        or not 0 <= throttled <= retries
    ):
        return {}
    return {k: value[k] for k in fields}


def evaluation_timings(value: object, *, phase: str = "verified") -> dict[str, int]:
    """Only numeric stage durations may cross the runner/telemetry boundary."""
    if not isinstance(value, dict):
        return {}
    return {
        key: value[key]
        for key in _EVAL_TIMING_FIELDS.get(phase, ())
        if type(value.get(key)) is int and 0 <= value[key] <= 604_800_000
    }


def _observe_run_time(receipt: dict, event: str) -> None:
    """First host observation after Run creation, including polling latency."""
    created = receipt.get("submitted_at")
    if (
        not isinstance(created, (int, float))
        or isinstance(created, bool)
        or not 0 < created < 10**11
    ):
        return
    elapsed = round(1000 * (time.time() - created))
    if 0 <= elapsed <= 604_800_000:
        receipt.setdefault("execution_timings_ms", {}).setdefault(event, elapsed)


def _worker_envelope(receipt: dict, manifest: dict, timings: dict) -> dict[str, int]:
    """Estimate the time outside the worker only for consistent clocks."""
    created = receipt.get("submitted_at")
    finished = receipt.get("execution_timings_ms", {}).get("completion_observed")
    worker = manifest.get("worker_started_at_ms")
    total = timings.get("total")
    if (
        not isinstance(created, (int, float))
        or isinstance(created, bool)
        or not 0 < created < 10**11
        or type(finished) is not int
        or not 0 <= finished <= 604_800_000
        or type(worker) is not int
        or type(total) is not int
        or total < 0
    ):
        return {}
    before = worker - round(1000 * created)
    after = finished - before - total
    if before < 0 or after < 0:
        return {}
    return {"submit_to_worker": before, "worker_end_to_completion_observed": after}


def _read_scoring_artifacts(
    storage: EvaluationStorage,
    state: dict,
    request: CheckpointEvalRequest,
    manifest: dict,
    expected: int | None,
) -> tuple[list[dict], str | None, dict, dict | None]:
    """Overlap independent reads. Accept nothing until all evidence matches."""
    run_id = state["run_id"]
    expected_ids = state.get("expected_sample_ids_sha256")
    path = None
    if expected_ids:
        reference = manifest.get("predictions_path") or manifest.get(
            "result_predictions_path"
        )
        if not isinstance(reference, str) or not reference:
            raise ValueError("The Evaluation manifest omitted the predictions artifact")
        path = run_output_path(run_id, reference)

    def predictions() -> list[dict]:
        if path is None:
            return []
        try:
            rows = echomind_load_samples(storage.read(path).decode("utf-8-sig"))
        except EvaluationStorageMissingError as exc:
            if state.get("scoring_verified"):
                raise EvaluationStorageUnavailableError("Missing predictions") from exc
            rows = []
        except ValueError:
            rows = []
        if (
            len(rows) != expected
            or not all(isinstance(row, dict) for row in rows)
            or sample_ids_digest(rows) != expected_ids
        ):
            raise ValueError("Prediction IDs do not match the bound dataset")
        return rows

    if getattr(storage, "parallel_evaluation_io", False) is True:
        with ThreadPoolExecutor(max_workers=2) as pool:
            identity = pool.submit(verified_run_identity, storage, run_id, request)
            metrics = pool.submit(read_run_metrics, storage, run_id, manifest)
            return predictions(), path, identity.result(), metrics.result()
    return (
        predictions(),
        path,
        verified_run_identity(storage, run_id, request),
        read_run_metrics(storage, run_id, manifest),
    )


def _write_report_data(
    storage: EvaluationStorage, output: str, metrics: dict | list, records: list[dict]
) -> None:
    def upload(name: str, value: dict | list) -> None:
        storage.write(
            f"{output}/{name}.json", json.dumps(value, ensure_ascii=False).encode()
        )

    if getattr(storage, "parallel_evaluation_io", False) is True:
        with ThreadPoolExecutor(max_workers=1) as pool:
            atifs = pool.submit(upload, "atifs", records)
            upload("metrics", metrics)
            atifs.result()
    else:
        upload("metrics", metrics)
        upload("atifs", records)


def _iter_metric_dicts(payload: dict) -> list[dict]:
    found: list[dict] = []
    stack: list[object] = [payload]
    while stack:
        current = stack.pop()
        if isinstance(current, dict):
            found.append(current)
            stack.extend(current.values())
        elif isinstance(current, list):
            stack.extend(current)
    return found


def _declares_prediction_reuse(node: dict) -> bool:
    """Also handle legacy scorers that put a reuse marker in model_id."""
    if node.get("reuse_source"):
        return True
    markers = {"reuse", "reused", "cached", "precomputed", "copied", "replayed"}
    for field in ("prediction_source", "model_id"):
        value = str(node.get(field, "")).strip().casefold()
        tokens = re.split(r"[\s_:-]+", value)
        if field == "prediction_source" and ("reused" in value or tokens[0] in markers):
            return True
        if markers.intersection(tokens) and {"prediction", "predictions"}.intersection(
            tokens
        ):
            return True
    return False


def validate_inference_metrics(metrics: dict | None, request: CheckpointEvalRequest):
    if not metrics:
        return
    for node in _iter_metric_dicts(metrics):
        if _declares_prediction_reuse(node):
            raise ValueError(
                "Inference evaluation reused prior predictions instead of generating "
                "with the bound model. Reuse a verified existing evaluation through "
                "inspect, or repair the scoring script."
            )
        # A separate comparison baseline may legitimately name another model.
        if (
            request.model_path
            and (
                node is metrics
                or node is metrics.get("metrics")
                or (
                    "prediction_source" in node
                    and not (
                        node is metrics.get("baseline")
                        and node["prediction_source"]
                        == "registered_baseline_predictions"
                    )
                )
            )
            and node.get("model_path") is not None
            and node["model_path"] != request.model_path
        ):
            raise ValueError("Evaluation predictions declare a different model")
        for field, expected in (
            ("served_model_path", request.model_path),
            ("checkpoint_path", request.checkpoint),
        ):
            if node.get(field) is not None and node[field] != expected:
                raise ValueError("Evaluation predictions declare a different model")


def verify_frozen_metrics(
    binding: dict[str, str],
    receipt: dict,
    identity: dict,
    rows: list[dict],
    metrics: dict | None,
) -> None:
    if (
        not identity
        or not rows
        or not metrics
        or metrics.get("prediction_source") != "inference"
        or metrics.get("num_samples") != len(rows)
        or metrics.get("model_path") != identity.get("model_path")
        or metrics.get("checkpoint_path") != identity.get("checkpoint")
        or metrics.get("reward_manifest_sha256") != binding["manifest_sha256"]
        or receipt.get("reward_manifest_sha256") != binding["manifest_sha256"]
        or not receipt.get("dataset_sha256")
        or metrics.get("dataset_sha256") != receipt["dataset_sha256"]
    ):
        raise ValueError("Frozen Eval results do not match the bound run or inputs")
    if any(
        not isinstance(row.get("prediction"), str)
        or type(row.get("overall_score")) not in (int, float)
        or not 0 <= row["overall_score"] <= 1
        or not isinstance(row.get("passed"), bool)
        for row in rows
    ):
        raise ValueError("Frozen Eval predictions lack valid scores")
    expected = {
        "mean_overall_score": sum(row["overall_score"] for row in rows) / len(rows),
        "pass_rate": sum(row["passed"] for row in rows) / len(rows),
    }
    if metrics.get("ranking_order") != list(expected) or any(
        type(metrics.get(name)) not in (int, float)
        or not math.isclose(metrics[name], value, abs_tol=1e-12)
        for name, value in expected.items()
    ):
        raise ValueError("Frozen Eval aggregate does not match per-sample scores")


def bind_checkpoint_metric_step(metrics: dict, step: int | None) -> dict:
    if type(step) is not int:
        return metrics
    nested = metrics.get("metrics")
    values = nested if isinstance(nested, dict) else metrics
    step_metrics = {"step": step, "earlier_step": -step}
    corrected = {
        **values,
        **{key: step_metrics[key] for key in values.keys() & step_metrics},
    }
    return {**metrics, "metrics": corrected} if isinstance(nested, dict) else corrected


def rank_checkpoint_reports(
    reports: list[dict], *, approved_order: list[str] | None = None
) -> dict | None:
    """Rank by the approved metric order, or the shared scoring order."""
    completed = [row for row in reports if row.get("status") == "completed"]
    if not completed or any(
        not isinstance(row.get("metrics"), dict) for row in completed
    ):
        return None
    order = (
        approved_order
        if approved_order is not None
        else completed[0]["metrics"].get("ranking_order")
    )
    if (
        not isinstance(order, list)
        or not order
        or any(not isinstance(name, str) or not name for name in order)
        or (
            approved_order is None
            and any(row["metrics"].get("ranking_order") != order for row in completed)
        )
    ):
        return None

    paths = [name.removeprefix("-") if approved_order else name for name in order]
    if any(not path or path.startswith("-") for path in paths) or len(
        set(paths)
    ) != len(paths):
        return None

    def metric_value(metrics: dict, path: str):
        if path in metrics:
            return metrics[path]
        value = metrics
        for key in path.split("."):
            if not isinstance(value, dict):
                return None
            value = value.get(key)
        return value

    scores_by_step = {}
    for row in completed:
        scores = []
        for name, path in zip(order, paths, strict=True):
            value = metric_value(row["metrics"], path)
            if type(value) is not int and (
                type(value) is not float or not math.isfinite(value)
            ):
                return None
            scores.append(-value if name != path else value)
        scores_by_step[row["step"]] = tuple(scores)
    best = max(scores_by_step.values())
    return {
        "order": order,
        "eligible_steps": sorted(
            step for step, scores in scores_by_step.items() if scores == best
        ),
    }


def _storage_atif_preview(
    storage: EvaluationStorage, run_id: int, manifest: dict, predictions: list[dict]
) -> list[dict]:
    """Read a bounded preview from the verified run, never another run or dataset."""
    paths = manifest.get("result_atif_paths")
    if not isinstance(paths, list) or not 0 < len(paths) <= len(predictions):
        return []
    answers = {
        row.get("id", row.get("sample_id")): row.get("prediction")
        for row in predictions
    }
    records = []
    seen = set()
    try:
        for index, ref in enumerate(paths[:8]):
            if (
                not isinstance(ref, str)
                or not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_./-]{0,507}\.json", ref)
                or any(part.startswith(".") or not part for part in ref.split("/"))
            ):
                return []
            path = run_output_path(run_id, ref)
            payload = storage.read(path)
            if len(payload) > 2 * 1024 * 1024:
                return []
            atif = json.loads(payload)
            if not isinstance(atif, dict) or not isinstance(atif.get("steps"), list):
                return []
            key = atif.get("trajectory_id")
            if (
                not isinstance(key, str)
                or key in seen
                or not isinstance(answers.get(key), str)
            ):
                return []
            replies = [
                step.get("content")
                for step in atif["steps"]
                if isinstance(step, dict) and step.get("role") == "assistant"
            ]
            if replies != [answers[key]] or not isinstance(atif.get("extra", {}), dict):
                return []
            seen.add(key)
            records.append(
                {
                    "index": index,
                    "name": PurePosixPath(path).name,
                    "path": "/workspace" + path,
                    "atif": atif,
                }
            )
    except (EvaluationStorageMissingError, ValueError):
        return []
    return records


def restore_default_atif_manifest(
    storage: EvaluationStorage, run_id: int, run: dict
) -> bool:
    output = PurePosixPath(f"/evaluations/output/runs/{run_id}")
    default = output / "trajectory.atif.json"
    if (
        run.get("result_atif_source") != "job_input"
        or run.get("result_atif_path") != f"/workspace{default}"
    ):
        return False
    try:
        storage.read(str(default))
    except EvaluationStorageMissingError:
        pass
    else:
        return False
    try:
        manifest = storage.read(str(output / "atif_manifest.json"))
        paths = (
            json.loads(manifest).get("atif_files") if len(manifest) <= 65536 else None
        )
    except (EvaluationStorageMissingError, AttributeError, ValueError):
        return False
    if not isinstance(paths, list) or not 1 <= len(paths) <= MAX_ATIF_PREVIEW_FILES:
        return False
    for path in paths:
        if not isinstance(path, str):
            return False
        entry = PurePosixPath(path)
        if (
            not entry.is_relative_to(f"/workspace{output}")
            or ".." in entry.parts
            or entry.suffix != ".json"
            or str(entry) != path
            or str(entry) == f"/workspace{default}"
            or entry.name == "atif_manifest.json"
        ):
            return False
    storage.write(str(default), manifest)
    return True


class InvalidEvaluationScript(ValueError):
    pass


def executable_evaluation_script(
    content: str,
    *,
    require_sample_loader: bool = False,
    replace_embedded_loader: bool = False,
    require_checkpoint_options: bool = False,
) -> str:
    # A tool call can double-escape a complete file into one line. A leading
    # shebang then makes the whole payload a Python comment, which parses cleanly.
    single_line = content.rstrip("\n")
    if (
        single_line.startswith("#!")
        and "\n" not in single_line
        and r"\n" in single_line
    ):
        content = re.sub(
            r"(\\+)n",
            lambda match: "\n" if len(match[1]) == 1 else match[1][1:] + "n",
            single_line,
        )
    try:
        module = ast.parse(content, filename="score.py")
        if require_sample_loader:
            if replace_embedded_loader:
                content = authored_scoring_script(content)
                module = ast.parse(content, filename="score.py")
            # Check authored imports before prepending the runner helper. The
            # submission SDK has requests, the isolated scoring image does not.
            for stmt in module.body:
                if (
                    isinstance(stmt, ast.Import)
                    and any(
                        name.name.split(".")[0] == "requests" for name in stmt.names
                    )
                ) or (
                    isinstance(stmt, ast.ImportFrom)
                    and not stmt.level
                    and (stmt.module or "").split(".")[0] == "requests"
                ):
                    raise InvalidEvaluationScript(
                        f"score.py:{stmt.lineno}: requests is unavailable on the "
                        "Eval worker. Use urllib.request with a timeout and the "
                        "bound echomind_openai_endpoint(config)."
                    )
            content = embed_evaluation_sample_loader(
                content, module, require_checkpoint_options=require_checkpoint_options
            )
            module = ast.parse(content, filename="score.py")
        compile(module, "score.py", "exec")
    except SyntaxError as error:
        raise InvalidEvaluationScript(
            f"score.py:{error.lineno}: {error.msg}"
        ) from error
    if not module.body:
        raise InvalidEvaluationScript(
            "Eval scoring script has no executable Python statements"
        )
    issues = [
        str(issue)
        for issue in Checker(module, "score.py").messages
        if isinstance(issue, (UndefinedName, UndefinedLocal, UndefinedExport))
    ]
    if issues:
        raise InvalidEvaluationScript("\n".join(issues[:8]))
    return content


def validate_checkpoint_binding(content: str, request: CheckpointEvalRequest) -> None:
    """Reject candidate-specific constants before uploading a shared scorer."""
    if request.kind != "checkpoint" or request.step is None or request.frozen_reward:
        return
    step_names = {"step", "checkpoint_step", "ckpt_step", "global_step"}

    def is_step(node):
        return (
            isinstance(node, ast.Name)
            and node.id in step_names
            or isinstance(node, ast.Subscript)
            and isinstance(node.slice, ast.Constant)
            and node.slice.value in step_names
        )

    def literal_number(node):
        return isinstance(node, ast.Constant) and type(node.value) is int

    def pinned(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return (
                node.value in {request.checkpoint, request.model_path}
                or re.search(r"(?:^|/)checkpoint[-_]\d+(?:/|$)", node.value) is not None
            )
        if isinstance(node, ast.Compare) and is_step(node.left):
            return any(
                isinstance(op, (ast.Eq, ast.NotEq)) and literal_number(value)
                for op, value in zip(node.ops, node.comparators, strict=True)
            )
        if isinstance(node, ast.Assign) and any(is_step(t) for t in node.targets):
            value = node.value
            return (
                literal_number(value)
                or isinstance(value, ast.IfExp)
                and (literal_number(value.body) or literal_number(value.orelse))
            )
        return False

    if any(pinned(node) for node in ast.walk(ast.parse(content))):
        raise InvalidEvaluationScript(
            "Checkpoint scoring must be reusable. Read checkpoint_step, "
            "checkpoint_path and model_path from echomind_read_runner_config. "
            "Remove hard-coded checkpoint paths, steps and numeric fallbacks."
        )


def validated_submission_script(
    script: str | None,
    *,
    failed_script_sha256: str | None,
    require_sample_loader: bool,
    use_repair_script: bool,
    require_checkpoint_options: bool = False,
) -> str:
    if not script or len(script.encode()) > 1024 * 1024:
        raise InvalidEvaluationScript(
            "Provide a complete Python scoring script up to 1 MB"
        )
    content = executable_evaluation_script(
        script,
        require_sample_loader=require_sample_loader,
        replace_embedded_loader=use_repair_script,
        require_checkpoint_options=require_checkpoint_options,
    )
    if digest(content) == failed_script_sha256:
        raise InvalidEvaluationScript("Repair requires a changed scoring script")
    return content


def _check_sample_descriptor_paths(module: ast.Module) -> None:
    """Catch direct file access on the runner's mapping before Studio submission."""
    configs = {
        target.id
        for node in ast.walk(module)
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "echomind_read_runner_config"
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    for call in ast.walk(module):
        if not isinstance(call, ast.Call) or not call.args:
            continue
        if not isinstance(call.func, ast.Name) or call.func.id not in {"Path", "open"}:
            continue
        value = call.args[0]
        if (
            isinstance(value, ast.Subscript)
            and isinstance(value.value, ast.Name)
            and value.value.id in configs
            and isinstance(value.slice, ast.Constant)
            and value.slice.value == "sample_data"
        ):
            raise InvalidEvaluationScript(
                f"Line {call.lineno}: sample_data from echomind_read_runner_config "
                "is a descriptor, not a path. Pass it to echomind_load_samples. "
                "Use evaluation_sample_source(descriptor) for a file path only "
                "when it returns a nonempty string."
            )


_OPTIONAL_BOX_HELPERS = (
    echomind_parse_numbered_xyxy,
    echomind_match_xyxy,
    echomind_score_xyxy,
)


def embed_evaluation_sample_loader(
    content: str, module: ast.Module, *, require_checkpoint_options: bool = False
) -> str:
    nodes = list(ast.walk(module))
    calls = {
        node.func.id
        for node in nodes
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    definitions = {
        node.name
        for node in nodes
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    required = (
        echomind_load_samples,
        echomind_read_runner_config,
        echomind_openai_endpoint,
    )
    names = [function.__name__ for function in required]
    missing = [name for name in names if name not in calls]
    redefined = [name for name in names if name in definitions]
    if missing or redefined:
        issues = []
        if missing:
            issues.append(
                "Call the host-provided helpers directly: " + ", ".join(missing)
            )
        if redefined:
            issues.append("Remove local helper definitions: " + ", ".join(redefined))
        raise InvalidEvaluationScript(
            ". ".join(issues)
            + ". Submit the complete scorer, not a wrapper around another script."
        )

    _check_sample_descriptor_paths(module)
    if require_checkpoint_options and (
        echomind_checkpoint_options.__name__ not in calls
        or echomind_split_generation.__name__ in calls
    ):
        raise InvalidEvaluationScript(
            "Use request, workers, timeout_seconds, max_retries = "
            "echomind_checkpoint_options(config, len(samples), approved). "
            "Replace manual generation checks, split and control allowlists. "
            "Missing limit or 0 means all samples. Apply concurrency, timeout "
            "and transient retries locally. Only merge request into the payload."
        )

    lines = content.splitlines(keepends=True)
    header_end = next(
        (
            index
            for index, line in enumerate(lines)
            if line.strip() and not line.lstrip().startswith("#")
        ),
        len(lines),
    )
    for index, node in enumerate(module.body):
        docstring = (
            index == 0
            and isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        )
        future = isinstance(node, ast.ImportFrom) and node.module == "__future__"
        if not (docstring or future):
            break
        header_end = node.end_lineno or header_end
    # Leave existing scripts and their pinned checksums unchanged.
    helpers = _EVAL_HOST_HELPERS
    if echomind_checkpoint_options.__name__ in calls:
        if any(fn.__name__ in definitions for fn in _EVAL_CHECKPOINT_HELPERS):
            raise InvalidEvaluationScript(
                "Do not override host-provided checkpoint helpers"
            )
        helpers = _EVAL_CHECKPOINT_HELPERS
    elif echomind_generation_matches.__name__ in calls:
        helpers = _EVAL_COMPARISON_HELPERS
    if echomind_score_xyxy.__name__ in calls:
        calls.add(echomind_match_xyxy.__name__)
    for extra in _OPTIONAL_BOX_HELPERS:
        if extra.__name__ in calls:
            if extra.__name__ in definitions:
                raise InvalidEvaluationScript(
                    f"Remove the local definition of {extra.__name__}"
                )
            helpers = (*helpers, extra)
    loader = "\n".join(getsource(function) for function in helpers)
    lines.insert(header_end, "\n" + loader + "\n")
    return "".join(lines)


def authored_scoring_script(content: str) -> str:
    """Remove the injected runner helper block before sending a script for repair."""
    nodes = ast.parse(content, filename="score.py").body
    for functions in (
        _EVAL_CHECKPOINT_HELPERS,
        _EVAL_COMPARISON_HELPERS,
        _EVAL_HOST_HELPERS,
        _EVAL_ANSWER_HELPERS,
        _EVAL_LEGACY_HELPERS,
    ):
        helpers = tuple(function.__name__ for function in functions)
        for offset in range(len(nodes) - len(helpers) + 1):
            group = nodes[offset : offset + len(helpers)]
            if tuple(getattr(node, "name", None) for node in group) == helpers and all(
                isinstance(node, ast.FunctionDef) for node in group
            ):
                lines = content.splitlines(keepends=True)
                # Optional helpers follow the base loader in declaration order.
                last = offset + len(helpers) - 1
                for extra in _OPTIONAL_BOX_HELPERS:
                    if last + 1 < len(nodes):
                        item = nodes[last + 1]
                        if (
                            isinstance(item, ast.FunctionDef)
                            and item.name == extra.__name__
                        ):
                            last += 1
                start, end = group[0].lineno - 1, nodes[last].end_lineno
                # Remove the two separators inserted around the loader as well,
                # so exporting and reloading a script preserves its checksum.
                if (
                    start
                    and end
                    and lines[start - 1] == "\n"
                    and lines[end : end + 1] == ["\n"]
                ):
                    start -= 1
                    end += 1
                del lines[start:end]
                return "".join(lines)
    return content


def checkpoint_evaluation_storage_root(
    scope: str, request: CheckpointEvalRequest, conversation_id: str
) -> str:
    recipe = digest(
        json.dumps(
            [
                scope,
                request.training_run,
                request.recipe,
                request.rubric,
                request.sample_data,
                *([request.frozen_reward] if request.frozen_reward else []),
            ]
        )
    )
    return f"/.pyromind-agent/{conversation_id}/evaluations/{recipe}"


def checkpoint_receipt_key(recipe: str, request: CheckpointEvalRequest) -> str:
    return digest(recipe + request.model_dump_json(exclude={"operation"}))


class CheckpointEvaluation:
    def __init__(
        self,
        directory: Path,
        scope: str,
        request: CheckpointEvalRequest,
        *,
        storage: EvaluationStorage,
        conversation_id: str,
    ) -> None:
        self.request = request
        self.storage_root = checkpoint_evaluation_storage_root(
            scope, request, conversation_id
        )
        recipe = self.storage_root.rsplit("/", 1)[-1]
        self.storage = storage
        self.root = directory / recipe
        self.root.mkdir(parents=True, exist_ok=True)
        self.key = checkpoint_receipt_key(recipe, request)
        self.receipt = self.root / (self.key + ".json")
        self.script = self.root / "score.py"
        self.job_name = "echomind-eval-" + self.key[:32]

    def inference_params(self) -> dict:
        params: dict[str, str | int] = {
            "inference_mode": self.request.inference_mode,
            "output_path_mode": "auto",
        }
        if self.request.step is not None:
            params["checkpoint_step"] = self.request.step
        if self.request.inference_mode == "external":
            return {
                **params,
                "model": self.request.model,
                "openai_endpoint": self.request.openai_endpoint,
            }
        # A selected-model test reuses the approved checkpoint scorer. Its
        # output identity needs both the original checkpoint and serving copy.
        if (
            self.request.kind == "checkpoint"
            or self.request.frozen_reward is not None
            or (self.request.kind == "test" and self.request.step is not None)
        ):
            params["checkpoint_path"] = self.request.checkpoint
        capacity = checkpoint_context_length(
            self.request,
            frozen=self.request.kind == "checkpoint"
            and bool(self.request.frozen_reward),
        )
        if capacity is not None:
            params["max_model_len"] = capacity
        return {
            **params,
            "model_path": self.request.model_path,
            "gpu_count": self.request.gpu_count,
            "gpu_product": self.request.gpu_product,
        }

    def read(self) -> dict:
        return json.loads(self.receipt.read_text()) if self.receipt.exists() else {}

    def restore_script(self, *, exclude_sha256: str | None = None) -> bool:
        with FileLock(str(self.root / "script.lock")):
            original = self._read_script()
            if self.request.frozen_reward is not None:
                self._ensure_frozen_script(
                    original, pinned_sha256=self.read().get("script_sha256")
                )
                return True
            try:
                content = executable_evaluation_script(original)
                validate_checkpoint_binding(content, self.request)
            except InvalidEvaluationScript:
                return False
            if digest(content) == exclude_sha256:
                return False
            if content != original or not self.script.is_file():
                self._store_script(content, upload=content != original)
            return True

    def _ensure_frozen_script(
        self,
        original: str,
        *,
        pinned_sha256: str | None = None,
        pinned: str | None = None,
    ) -> str:
        if pinned and pinned_sha256 and pinned != pinned_sha256:
            raise InvalidEvaluationScript("Frozen Reward worker changed")
        pinned_sha256 = pinned_sha256 or pinned
        binding = self.request.frozen_reward
        assert binding is not None
        envelope = sample_envelope(self.request.sample_data)
        descriptor = envelope if isinstance(envelope, dict) else None

        def build(
            descriptor: dict | None = None,
            *,
            envelope_sha256: str | None = None,
            legacy: bool = False,
            legacy_media: bool = False,
            legacy_diagnostics: bool = False,
        ) -> str:
            try:
                source = frozen_checkpoint_script(
                    binding,
                    descriptor=descriptor,
                    envelope_sha256=envelope_sha256,
                    legacy=legacy,
                    legacy_media=legacy_media,
                    legacy_diagnostics=legacy_diagnostics,
                )
            except (OSError, SyntaxError, ValueError) as error:
                raise InvalidEvaluationScript(
                    "The frozen Reward inference adapter is unavailable"
                ) from error
            return executable_evaluation_script(source, require_sample_loader=True)

        content = build(descriptor)
        changed = (bool(original) or self.script.is_file()) and original != content
        if changed or (pinned_sha256 and pinned_sha256 != digest(content)):
            # score.py is shared across attempts. Only rebuild earlier versions
            # from trusted code, with the exact same reward and request.
            inputs: list[tuple[dict | None, str | None]] = [(descriptor, None)]
            if descriptor is not None:
                inputs.append((None, None))
                if evaluation_sample_source(descriptor):
                    inputs.append((None, digest(self.request.sample_data)))
            trusted = [
                build(
                    data,
                    envelope_sha256=checksum,
                    legacy=legacy,
                    legacy_media=media,
                    legacy_diagnostics=diagnostics,
                )
                for data, checksum in inputs
                for legacy in (False, True)
                for media in (False, True)
                for diagnostics in (False, True)
            ]
            trusted += [
                old for script in trusted if (old := previous_thinking_worker(script))
            ]
            trusted += [
                old for script in trusted if (old := previous_length_worker(script))
            ]
            trusted += [
                old for script in trusted if (old := previous_diagnostic_worker(script))
            ]
            trusted += [
                old for script in trusted if (old := previous_media_worker(script))
            ]
            trusted += [
                old for script in trusted if (old := previous_generation_worker(script))
            ]
            trusted += [
                old for script in trusted if (old := previous_descriptor_worker(script))
            ]
            versions = [
                *trusted,
                *(old for script in trusted if (old := previous_label_worker(script))),
            ]
            if changed and original not in versions:
                raise InvalidEvaluationScript(
                    "The stored script does not match the frozen Reward worker"
                )
            if pinned_sha256:
                for version in versions:
                    if pinned_sha256 == digest(version):
                        return version
                raise InvalidEvaluationScript("Frozen Reward worker changed")
        if changed or not self.script.is_file():
            self._store_script(content, upload=original != content)
        return content

    def _read_script(self) -> str:
        if self.script.is_file():
            return self.script.read_text()
        try:
            return self.storage.read(self.storage_root + "/score.py").decode()
        except EvaluationStorageMissingError:
            return ""

    def _store_script(self, content: str, *, upload: bool) -> None:
        temporary = self.script.with_suffix(".tmp")
        temporary.write_text(content)
        if upload:
            self.storage.write(
                f"{self.storage_root}/versions/{digest(content)}/score.py",
                content.encode(),
            )
            self.storage.write(self.storage_root + "/score.py", content.encode())
        os.replace(temporary, self.script)

    def previous_script(self, checksum: str) -> str:
        if re.fullmatch(r"[a-f0-9]{64}", checksum):
            try:
                content = self.storage.read(
                    f"{self.storage_root}/versions/{checksum}/score.py"
                ).decode()
            except EvaluationStorageMissingError:
                pass
            else:
                if digest(content) == checksum:
                    return content
        current = self._read_script()
        return current if digest(current) == checksum else ""

    def repair_source(self, checksum: str) -> str:
        return authored_scoring_script(self.previous_script(checksum))

    def find_submitted_job(
        self, client: PyroMindAPIClient, receipt: dict
    ) -> int | None:
        jobs = client.evaluations.list_jobs(
            out_id=receipt.get("out_id"), search_key=self.job_name
        )["items"]
        matches = [
            job
            for job in jobs
            if job["name"] == self.job_name
            and (
                not receipt.get("out_id")
                or job.get("out_id", receipt["out_id"]) == receipt["out_id"]
            )
        ]
        return matches[0]["id"] if len(matches) == 1 else None

    def _job_absent_after_transport_failure(
        self, client: PyroMindAPIClient, state: dict
    ) -> bool:
        failure = state.get("submission_failure") or {}
        if (
            failure.get("stage") != "create_job"
            or failure.get("http_status") is not None
            or failure.get("error") not in {None, "PyroMindAPIError", "SSLError"}
            or state.get("out_id") != "echomind-eval-" + self.key
            or any(state.get(k) for k in ("job_id", "run_id", "workflow_id", "task_id"))
        ):
            return False
        # A TLS EOF can happen after the POST. Never treat it as unsent.
        # Require two complete, empty exact lookups across the visibility window.
        since = state.get("job_missing_since")
        if since is not None and time.time() - since < 90:
            return False
        page = client.evaluations.list_jobs(out_id=state["out_id"])
        if page.get("total") != 0 or page.get("items") != []:
            return False
        if since is None:
            state["job_missing_since"] = time.time()
            write_receipt(self.receipt, state)
            return False
        return True

    def _timed_checkpoint_inputs(self, baseline: dict) -> tuple[dict, dict | None, int]:
        started = time.monotonic()
        identity, _, generation = read_checkpoint_inputs(
            self.storage, self.request.sample_data, baseline
        )
        return identity, generation, round((time.monotonic() - started) * 1000)

    def submit(
        self,
        client: PyroMindAPIClient,
        script: str | None,
        *,
        failed_script_sha256: str | None = None,
        pinned_script_sha256: str | None = None,
        use_repair_script: bool = False,
        validate_html: Callable[[EvaluationHtml], dict] | None = None,
        require_sample_loader: bool = False,
        verified_script_sha256: str | None = None,
        verified_dataset_sha256: str | None = None,
        preflight: dict | None = None,
        init_baseline: dict | None = None,
    ) -> dict:
        state: dict[str, Any] = self.read()
        if state.get("run_id"):
            return state
        timings = evaluation_timings(
            state.get("submission_timings_ms"), phase="submission"
        )
        last_mark = time.monotonic()

        def mark(name: str) -> None:
            nonlocal last_mark
            now = time.monotonic()
            timings[name] = round(1000 * (now - last_mark))
            last_mark = now

        with FileLock(str(self.root / "script.lock")):
            checksum = state.get("script_sha256")
            # The pilot must use the supplied preflight worker. A cold local
            # cache does not need a remote read of an alias it cannot select.
            replace_alias = (
                preflight
                and use_repair_script
                and not self.request.frozen_reward
                and not verified_script_sha256
                and not checksum
                and not self.script.is_file()
            )
            original = "" if replace_alias else self._read_script()
            save_script = False
            if self.request.frozen_reward is not None:
                if script is not None:
                    raise InvalidEvaluationScript(
                        "Frozen Reward evaluation does not accept custom scripts"
                    )
                content = self._ensure_frozen_script(
                    original,
                    pinned_sha256=(
                        pinned_script_sha256
                        or checksum
                        or verified_script_sha256
                        or (preflight or {}).get("script_sha256")
                    ),
                )
                if checksum and checksum != digest(content):
                    raise InvalidEvaluationScript("Frozen Reward worker changed")
            elif verified_script_sha256 and not state.get("job_id"):
                # Resolve by immutable digest under the script lock. A later edit
                # to the shared score.py is never evidence of a successful Run.
                content = (
                    original
                    if digest(original) == verified_script_sha256
                    else self.previous_script(verified_script_sha256)
                )
                if not content or digest(content) != verified_script_sha256:
                    raise InvalidEvaluationScript(
                        "Verified scoring script is missing or changed"
                    )
                executable_evaluation_script(content)
                validate_checkpoint_binding(content, self.request)
            elif checksum and state.get("phase") != "waiting_submission":
                content = self.previous_script(checksum)
                if not content and not state.get("job_id"):
                    raise InvalidEvaluationScript(
                        "The accepted scoring script is missing"
                    )
            else:
                try:
                    content = executable_evaluation_script(original)
                    if require_sample_loader:
                        validate_checkpoint_binding(content, self.request)
                except InvalidEvaluationScript:
                    content = ""
                if (
                    use_repair_script
                    or not content
                    or digest(content) == failed_script_sha256
                ):
                    content = validated_submission_script(
                        script,
                        failed_script_sha256=failed_script_sha256,
                        # Preflight already embedded the loader. Re-injection
                        # after a host update would change the approved bytes.
                        require_sample_loader=require_sample_loader
                        and preflight is None,
                        use_repair_script=use_repair_script,
                        require_checkpoint_options=bool(init_baseline)
                        and self.request.kind == "checkpoint",
                    )
                if require_sample_loader:
                    validate_checkpoint_binding(content, self.request)
                save_script = content != original or not self.script.is_file()
            if verified_script_sha256 and digest(content) != verified_script_sha256:
                raise InvalidEvaluationScript(
                    "Verified scoring script does not match this checkpoint"
                )
            if preflight and digest(content) != preflight["script_sha256"]:
                raise InvalidEvaluationScript(PREFLIGHT_VERSION_MISMATCH)
            if save_script:
                self._store_script(content, upload=content != original)
        api = client.evaluations
        with FileLock(str(self.receipt) + ".lock"):
            state = self.read()
            if state.get("run_id") or (
                state.get("phase") == "failed"
                and (
                    state.get("job_retried")
                    or state.get("submission_failure", {}).get("delivery")
                    == "capacity_rejected"
                )
            ):
                return state
            placeholder_path = f"{self.storage_root}/{self.key}/report.html"
            failure = state.get("submission_failure", {})
            retryable = failure.get("delivery") in {"not_sent", "capacity_rejected"}
            if retryable and state.get("submission_retry_at", 0) > time.time():
                return state
            out_id = "echomind-eval-" + self.key
            if state.get("phase") == "creating_job":
                if (
                    retryable
                    and failure.get("stage") == "create_job"
                    and state.get("out_id") == out_id
                ):
                    # Use the full stable ID, without a fuzzy name filter. An
                    # ambiguous or incomplete page is never permission to POST.
                    page = api.list_jobs(out_id=out_id)
                    jobs = page["items"]
                    if not jobs and page.get("total") == 0:
                        job_id = None
                    elif (
                        len(jobs) == 1
                        and page.get("total") == 1
                        and jobs[0].get("out_id") == out_id
                        and jobs[0].get("name") == self.job_name
                    ):
                        job_id = jobs[0]["id"]
                    else:
                        return {**state, "reason": "Eval Job lookup is ambiguous"}
                else:
                    job_id = self.find_submitted_job(client, state)
                    if job_id is None:
                        if not self._job_absent_after_transport_failure(client, state):
                            return {
                                **state,
                                "reason": "Job submission awaits reconciliation",
                            }
                        if state.get("job_retried"):
                            state.update(
                                phase="failed", error="Evaluation job was not created"
                            )
                            write_receipt(self.receipt, state)
                            return state
                        state["job_retried"] = True
                if job_id is not None:
                    state.pop("submission_failure", None)
                    state.pop("job_missing_since", None)
                    state.pop("connect_failures", None)
                    state.pop("capacity_retries", None)
                    state.pop("submission_retry_at", None)
                    state.update(job_id=job_id, phase="job_created")
                    write_receipt(self.receipt, state)
            recovered_run = None
            if state.get("phase") == "creating_run":
                page = api.list_runs(state["job_id"])
                runs = page["items"]
                if len(runs) == 1 and page.get("total", 1) == 1:
                    recovered_run = runs[0]
                elif not (
                    retryable
                    and failure.get("stage") == "create_run"
                    and not runs
                    and page.get("total") == 0
                ):
                    return {**state, "reason": "Run submission awaits reconciliation"}
            if recovered_run is not None:
                run = recovered_run
            else:
                mark("script_binding")
                inputs = None
                if self.request.inference_mode == "local":
                    # Fresh managed checkpoints already have a pinned dataset.
                    # Overlap read-only storage I/O with the GPU snapshot only
                    # after binding the scorer and ruling out an existing POST.
                    # Retries, including capacity waits, retain the cheap gate.
                    parallel = (
                        not state
                        and require_sample_loader
                        and init_baseline
                        and init_baseline.get("dataset_sha256")
                        and self.request.kind == "checkpoint"
                        and not self.request.frozen_reward
                        and getattr(self.storage, "parallel_evaluation_io", False)
                        is True
                    )
                    try:
                        with (
                            ThreadPoolExecutor(max_workers=1)
                            if parallel
                            else nullcontext() as pool
                        ):
                            if pool and init_baseline:
                                inputs = pool.submit(
                                    self._timed_checkpoint_inputs, init_baseline
                                )
                            products = _available_gpu_products(client)
                            mark("gpu_check")
                    except (TokenError, PyroMindAPIError) as error:
                        return {**state, **evaluation_sdk_failure(error, "gpu_check")}
                    if self.request.gpu_product not in products:
                        state.update(status="waiting", reason="gpu_unavailable")
                        write_receipt(self.receipt, state)
                        return state
                if not state.get("job_id"):
                    try:
                        generation = None
                        if (
                            require_sample_loader
                            and init_baseline
                            and self.request.kind == "checkpoint"
                            and not self.request.frozen_reward
                        ):
                            if inputs is not None:
                                dataset_identity, generation, elapsed = inputs.result()
                                timings["input_read_total"] = elapsed
                            else:
                                dataset_identity, _, generation = (
                                    read_checkpoint_inputs(
                                        self.storage,
                                        self.request.sample_data,
                                        init_baseline,
                                    )
                                )
                        elif require_sample_loader or self.request.frozen_reward:
                            dataset_identity = source_sample_identity(
                                self.storage,
                                self.request.sample_data,
                                frozen_reward=self.request.frozen_reward,
                                init_baseline=init_baseline,
                            )
                        else:
                            dataset_identity = {}
                        if (
                            verified_dataset_sha256
                            and dataset_identity.get("dataset_sha256")
                            != verified_dataset_sha256
                        ):
                            raise InvalidEvaluationScript(
                                "The dataset has changed since checkpoint verification"
                            )
                        params = self.inference_params()
                        if (
                            self.request.kind == "checkpoint"
                            and init_baseline
                            and init_baseline.get("evaluation_config_sha256")
                            and not self.request.frozen_reward
                            and (not preflight or generation is None)
                        ):
                            raise InvalidEvaluationScript(
                                "Verified Init requires a matching checkpoint preflight"
                            )
                        if generation is not None:
                            try:
                                echomind_checkpoint_options(
                                    {"generation": generation},
                                    dataset_identity["expected_sample_count"],
                                )
                            except ValueError as error:
                                raise InvalidEvaluationScript(str(error)) from error
                            params["echomind_init_generation"] = generation
                        if preflight and preflight.get("frozen"):
                            if (
                                not self.request.frozen_reward
                                or dataset_identity.get("dataset_sha256")
                                != preflight["dataset_sha256"]
                                or dataset_identity.get("expected_sample_ids_sha256")
                                != preflight["sample_ids_sha256"]
                                or dataset_identity.get("expected_sample_count")
                                != preflight["sample_count"]
                            ):
                                raise InvalidEvaluationScript(
                                    "Frozen inputs changed after preflight"
                                )
                            dataset_identity["preflight"] = preflight
                        elif preflight:
                            if "echomind_init_generation" not in params:
                                raise EvaluationStorageUnavailableError(
                                    "Init configuration is unavailable"
                                )
                            if (
                                preflight["generation"]
                                != params["echomind_init_generation"]
                                or not init_baseline
                                or preflight["prompt_sha256"]
                                != digest(
                                    json.dumps(
                                        [
                                            init_baseline.get("task_prompt"),
                                            init_baseline.get("dataset_mapping"),
                                        ],
                                        sort_keys=True,
                                    )
                                )
                                or dataset_identity.get("dataset_sha256")
                                != preflight["dataset_sha256"]
                                or dataset_identity.get("expected_sample_ids_sha256")
                                != preflight["sample_ids_sha256"]
                                or dataset_identity.get("expected_sample_count")
                                != preflight["sample_count"]
                            ):
                                raise InvalidEvaluationScript(
                                    "Init protocol or dataset changed after preflight"
                                )
                            dataset_identity["preflight"] = preflight
                        placeholder = render_evaluation(
                            self.request.layout, [], hosted=True, placeholder=True
                        )
                        mark("input_binding")
                        browser_validation = (
                            validate_html(EvaluationHtml(hosted=placeholder))
                            if validate_html
                            else {}
                        )
                    except EvaluationStorageUnavailableError:
                        state = {
                            **state,
                            "phase": "waiting_submission",
                            "reason": "The bound evaluation dataset is unavailable",
                        }
                        write_receipt(self.receipt, state)
                        return state
                    except InvalidEvaluationHtml as error:
                        state = {
                            **state,
                            "phase": "waiting_submission",
                            "reason": "Platform HTML validation failed",
                            **_report_failure(state, error),
                        }
                        write_receipt(self.receipt, state)
                        return state
                    mark("placeholder_browser")
                    self.storage.write(placeholder_path, placeholder.encode())
                    mark("placeholder_write")
                    if state.get("dataset_sha256") and state[
                        "dataset_sha256"
                    ] != dataset_identity.get("dataset_sha256"):
                        raise InvalidEvaluationScript(
                            "The dataset changed during Eval submission recovery"
                        )
                    state = {
                        **{
                            k: state[k]
                            for k in ("connect_failures", "capacity_retries")
                            if k in state
                        },
                        "phase": "creating_job",
                        **({"job_retried": True} if state.get("job_retried") else {}),
                        "out_id": out_id,
                        "script_sha256": digest(content),
                        "placeholder_report_path": placeholder_path,
                        "submission_timings_ms": timings,
                        "hosted_template_sha256": digest(placeholder),
                        "layout": self.request.layout,
                        **dataset_identity,
                    }
                    if browser_validation:
                        state["placeholder_browser_validation"] = browser_validation

                    write_receipt(self.receipt, state)
                    try:
                        job_request = EvaluationJobCreateRequest(
                            name=self.job_name,
                            out_id=out_id,
                            display_type="custom_html",
                            workflow_name="builtin/custom_html",
                            script_source="custom",
                            script_name=self.script.name,
                            script_content=content,
                            sample_data=self.request.sample_data,
                            html_template_name="report.html",
                            html_template=placeholder,
                            extra_params=params,
                        )
                        job = submit_workflow_request(
                            lambda: api.create_job(job_request),
                            deferred_retries=state.get("capacity_retries", 0),
                        )
                    except TokenError as error:
                        # The SDK only enters token exchange before the POST or
                        # after a 401 response. This attempt can safely be retried.
                        state["phase"] = "waiting_submission"
                        write_receipt(self.receipt, state)
                        return {**state, **evaluation_sdk_failure(error, "create_job")}
                    except PyroMindAPIError as error:
                        failure = _record_submission_failure(state, error, "create_job")
                        write_receipt(self.receipt, state)
                        return {**failure, **state}
                    mark("create_job")
                    state.pop("connect_failures", None)
                    state.pop("capacity_retries", None)
                    state.update(job_id=job["id"], phase="job_created")
                    write_receipt(self.receipt, state)
                # Consume the previous proof before dispatch. A crash after
                # this write must go back to reconciliation, never a blind POST.
                state.pop("submission_failure", None)
                state.pop("submission_retry_at", None)
                state["phase"] = "creating_run"
                write_receipt(self.receipt, state)
                try:
                    run = submit_workflow_request(
                        lambda: api.create_run(state["job_id"]),
                        deferred_retries=state.get("capacity_retries", 0),
                    )
                    mark("create_run")
                    state["submission_timings_ms"] = timings
                except TokenError as error:
                    state["phase"] = "job_created"
                    write_receipt(self.receipt, state)
                    return {**state, **evaluation_sdk_failure(error, "create_run")}
                except PyroMindAPIError as error:
                    failure = _record_submission_failure(state, error, "create_run")
                    write_receipt(self.receipt, state)
                    return {**failure, **state}
            state.pop("submission_failure", None)
            state.pop("submission_retry_at", None)
            state.pop("connect_failures", None)
            state.pop("capacity_retries", None)
            state.update(
                run_id=run["id"],
                workflow_id=run.get("workflow_id"),
                phase="submitted",
                submitted_at=time.time(),
            )
            if run.get("task_status"):
                state["task_status"] = run["task_status"]
                if workflow_execution_state(str(run["task_status"])) == "running":
                    _observe_run_time(state, "first_running_observed")
            if run.get("task_id"):
                state["task_id"] = run["task_id"]
            if run.get("user_id"):
                state["platform_user_id"] = str(run["user_id"])
            write_receipt(self.receipt, state)
            return state

    def _refresh_pcb_report(
        self,
        client: PyroMindAPIClient,
        state: dict,
        validate_html: Callable[[EvaluationHtml], dict],
    ) -> dict:
        """Upgrade an old chat report on inspection without reopening its Run."""
        proof = state.get("report_browser_validation") or {}
        checksums = proof.get("sha256") or {}
        output = f"/evaluations/reports/run-{state['run_id']}"
        path = f"{output}/report.html"
        if (
            state.get("report_layout") != "pcb"
            or "verified_message_images" in proof
            or proof.get("engine") != "chromium"
            or state.get("report_path") != path
            or not state.get("job_id")
            or not state.get("out_id")
            or not checksums.get("hosted")
            or checksums["hosted"] != state.get("hosted_template_sha256")
        ):
            return state

        old = self.storage.read(path).decode()
        if digest(old) != checksums.get("local"):
            return state
        assets, records = stored_report_inputs(old)
        if report_layout("pcb", records) != "multimodal":
            return state
        hosted_paths = _hosted_paths(state["run_id"], output, assets)
        local = render_evaluation(
            "multimodal", records, hosted=False, storage_assets=assets
        )
        hosted = render_evaluation(
            "multimodal", records, hosted=True, storage_assets=hosted_paths
        )
        job = client.evaluations.get_job(state["job_id"])
        current = job.get("html_template")
        if job.get("out_id") != state["out_id"] or not isinstance(current, str):
            return state
        if current.startswith("/"):
            current = self.storage.read(to_storage_api_path(current)).decode()
        # A previous update may have succeeded even if the response timed out.
        if digest(current) not in {checksums["hosted"], digest(hosted)}:
            return state
        validation = validate_html(
            EvaluationHtml(hosted, local, records, output, assets, hosted_paths)
        )
        if current != hosted:
            client.evaluations.update_job(
                state["job_id"],
                {"html_template_name": "report.html", "html_template": hosted},
            )
        self.storage.write(path, local.encode())
        state.update(
            report_layout="multimodal",
            report_browser_validation=validation,
            hosted_template_sha256=digest(hosted),
        )
        write_receipt(self.receipt, state)
        return state

    def inspect(
        self,
        client: PyroMindAPIClient,
        *,
        completion_notified: bool = False,
        status_changed: Callable[[dict], None] | None = None,
        validate_html: Callable[[EvaluationHtml], dict] | None = None,
        copy_assets: Callable[[dict[str, str]], set[str]] | None = None,
        defer_report: bool = False,
    ) -> dict:
        with FileLock(str(self.receipt) + ".lock"):
            return self._inspect(
                client,
                status_changed,
                validate_html,
                copy_assets,
                defer_report,
                completion_notified,
            )

    def _report_atifs(
        self,
        client: PyroMindAPIClient,
        run: dict,
        result: dict,
        manifest: dict,
        rows: list[dict],
        preview: Future[tuple[dict, int]] | None,
    ) -> list[dict]:
        """Return report examples or record why publication must wait."""
        try:
            if preview is not None:
                data, elapsed = preview.result()
                result["report_timings_ms"]["atif_read_total"] = elapsed
            else:
                data = client.evaluations.read_atifs(result["run_id"])
            records = data.get("atifs", [])
        except (TokenError, PyroMindAPIError) as error:
            if isinstance(error, PyroMindAPIError) and (
                error.status_code == 404
                or (error.status_code == 400 and run.get("error_message"))
            ):
                try:
                    restored = restore_default_atif_manifest(
                        self.storage, result["run_id"], run
                    )
                except EvaluationStorageUnavailableError:
                    restored = False
                if restored:
                    result.update(
                        phase="waiting_report",
                        reason="Recovered ATIF manifest at the registered path",
                        recovered_atif_manifest=True,
                    )
                    return []
            detail = evaluation_sdk_failure(error, "read_atifs")
            http_status = detail.get("http_status")
            business_code = str(detail.get("error_code"))
            invalid_preview = http_status in {413, 422} or (
                http_status == 400 and business_code in {"413", "422"}
            )
            records = []
            if invalid_preview and result.get("scoring_verified") and rows:
                records = _storage_atif_preview(
                    self.storage, result["run_id"], manifest, rows
                )
            if records:
                result["atif_source"] = "verified_run_storage"
            else:
                reason = "Platform ATIF read failed"
                if http_status == 404:
                    reason = "ATIF not available"
                    detail.pop("error", None)
                elif http_status == 400 and run.get("error_message"):
                    reason = "The run finished without a readable ATIF"
                    detail.pop("error", None)
                elif invalid_preview:
                    reason = "Invalid or oversized ATIF preview"
                    detail.pop("error", None)
                result.update(phase="waiting_report", reason=reason, **detail)
                return []
        metrics_source = (
            f"/workspace/evaluations/output/runs/{result['run_id']}/metrics.json"
        )
        records = [record for record in records if record.get("path") != metrics_source]
        if not records or not all(
            isinstance(r.get("atif"), dict) and isinstance(r["atif"].get("steps"), list)
            for r in records
        ):
            result.update(phase="waiting_report", reason="ATIF not available")
            return []
        return records

    def _inspect_published_report(
        self,
        state: dict,
        client: PyroMindAPIClient,
        validate_html: Callable[[EvaluationHtml], dict] | None,
    ) -> dict:
        try:
            manifest = read_run_output_manifest(self.storage, state["run_id"])
            validate_inference_metrics(
                read_run_metrics(self.storage, state["run_id"], manifest),
                self.request,
            )
        except ValueError as exc:
            state.update(phase="failed", result_validation_failed=True, error=str(exc))
            _revoke_scoring(state)
            write_receipt(self.receipt, state)
        else:
            if validate_html and state.get("report_layout") == "pcb":
                try:
                    return self._refresh_pcb_report(client, state, validate_html)
                except (
                    EvaluationStorageMissingError,
                    EvaluationStorageUnavailableError,
                    InvalidEvaluationHtml,
                    PyroMindAPIError,
                    TokenError,
                    ValueError,
                ) as exc:
                    # Retry publication on inspection, never scoring.
                    return {**state, "report_refresh_error": type(exc).__name__}
        return state

    def _inspect(
        self,
        client: PyroMindAPIClient,
        status_changed: Callable[[dict], None] | None,
        validate_html: Callable[[EvaluationHtml], dict] | None,
        copy_assets: Callable[[dict[str, str]], set[str]] | None,
        defer_report: bool,
        completion_notified: bool,
    ) -> dict:
        state = self.read()
        if state.get("phase") == "report_ready":
            return self._inspect_published_report(state, client, validate_html)
        if not state.get("run_id"):
            return state
        try:
            evaluations = client.evaluations
            if (
                completion_notified
                and state.get("phase") == "submitted"
                and state.get("reason") != "Platform Eval Run lookup failed"
            ):
                # Use the usual timeout on the next poll after a failed lookup.
                # Keep ATIF reads and publication on the original SDK client.
                evaluations = copy(evaluations)
                evaluations.timeout = min(evaluations.timeout, 5)
            run = evaluations.get_run(state["run_id"])
        except (TokenError, PyroMindAPIError) as error:
            result = {
                **state,
                **evaluation_sdk_failure(error, "get_run"),
                "reason": "Platform Eval Run lookup failed",
            }
            write_receipt(self.receipt, result)
            return result
        # An earlier ATIF read can also leave a 401 in the persisted receipt.
        # Only a rejection from this inspection should invalidate its key.
        if (
            state.get("reason") == "Platform Eval Run lookup failed"
            or state.get("http_status") == 401
        ):
            for field in (
                "reason",
                "stage",
                "error",
                "http_status",
                "error_code",
                "trace_id",
            ):
                state.pop(field, None)
        result = {
            **state,
            "task_status": run.get("task_status"),
            "live": run.get("live"),
        }
        # A transient failure during publication cannot undo a verified run.
        # Revoke only on contradictory evidence, including a different metric set.
        result.pop("atif_source", None)
        # Keep the previous publication proof in state for a PATCH retry.
        if (state.get("platform_html_update_error") or {}).get("http_status") == 401:
            result.pop("platform_html_update_error", None)
        for field in ("workflow_id", "task_id"):
            if run.get(field):
                result[field] = run[field]
        if run.get("user_id"):
            result["platform_user_id"] = str(run["user_id"])
        status = workflow_execution_state(str(result["task_status"] or ""))
        if status == "running":
            _observe_run_time(result, "first_running_observed")
        if run.get("live") or status not in {"succeeded", "failed", "cancelled"}:
            write_receipt(self.receipt, result)
            return result
        _observe_run_time(result, "completion_observed")
        if status != "succeeded":
            _revoke_scoring(result)
            result.update(
                phase="failed", error=str(run.get("error_message") or status)[:4000]
            )
            write_receipt(self.receipt, result)
            return result
        if state.get("phase") != "waiting_report":
            result["phase"] = "waiting_report"
            write_receipt(self.receipt, result)
            if status_changed:
                status_changed(result.copy())

        # Only read from the Run we just observed as successful. The storage
        # proof and its callback never wait for the preview. Recovery writes,
        # media access, browser validation and publishing stay behind the proof.
        with ThreadPoolExecutor(max_workers=1) as pool:
            preview = None
            platform = None
            if (
                self.request.kind == "checkpoint"
                and not defer_report
                and not state.get("scoring_verified")
                and state.get("expected_sample_ids_sha256")
                and getattr(self.storage, "parallel_evaluation_io", False) is True
            ):

                def fetch() -> tuple[dict, int]:
                    start = time.monotonic()
                    data = client.evaluations.read_atifs(state["run_id"])
                    return data, round((time.monotonic() - start) * 1000)

                preview = pool.submit(fetch)
                if self.request.inference_mode == "local" and run.get("task_id"):
                    platform = start_task_timings(
                        client,
                        {
                            **state,
                            "execution_timings_ms": result.get(
                                "execution_timings_ms", {}
                            ),
                        },
                        run,
                    )
            return self._inspect_successful_run(
                client,
                state,
                result,
                run,
                status_changed=status_changed,
                validate_html=validate_html,
                copy_assets=copy_assets,
                defer_report=defer_report,
                preview=preview,
                platform=platform,
            )

    def _inspect_successful_run(
        self,
        client: PyroMindAPIClient,
        state: dict,
        result: dict,
        run: dict,
        *,
        status_changed: Callable[[dict], None] | None,
        validate_html: Callable[[EvaluationHtml], dict] | None,
        copy_assets: Callable[[dict[str, str]], set[str]] | None,
        defer_report: bool,
        preview: Future[tuple[dict, int]] | None,
        platform: Future[dict[str, int]] | None,
    ) -> dict:
        try:
            manifest = read_run_output_manifest(self.storage, state["run_id"])
            expected = state.get("expected_sample_count") or declared_sample_count(
                self.request.sample_data
            )
            if not manifest and state.get("scoring_verified"):
                raise EvaluationStorageUnavailableError("Missing result manifest")
            measured = manifest.get("num_samples")
            try:
                if expected is not None and (
                    type(measured) is not int or measured != expected
                ):
                    actual = measured if type(measured) is int else "unspecified"
                    raise ValueError(
                        f"Evaluation scored {actual} samples; expected {expected} "
                        "from the bound dataset"
                    )
                rows, path, identity, aggregate = _read_scoring_artifacts(
                    self.storage, state, self.request, manifest, expected
                )
                if path:
                    result["verified_sample_ids_sha256"] = state[
                        "expected_sample_ids_sha256"
                    ]
                    result["predictions_path"] = "/workspace" + path
                validate_inference_metrics(aggregate, self.request)
                if not self.request.frozen_reward and (
                    checked := state.get("preflight")
                ):
                    if not aggregate or not identity:
                        raise EvaluationStorageUnavailableError(
                            "Missing verified scoring evidence"
                        )
                    if (
                        aggregate.get("references_sha256")
                        != checked["references_sha256"]
                        or aggregate.get("ranking_order") != checked["ranking_order"]
                        or aggregate.get("dataset_sha256")
                        != state.get("dataset_sha256")
                        or aggregate.get("num_samples") != expected
                        or aggregate.get("prediction_source") != "inference"
                        or aggregate.get("num_inference_failures") != 0
                        or not aggregate.get("model_path")
                    ):
                        raise ValueError("Scoring evidence differs from preflight")
                if self.request.frozen_reward is not None:
                    verify_frozen_metrics(
                        self.request.frozen_reward, state, identity, rows, aggregate
                    )
            except ValueError as exc:
                result.update(
                    phase="failed", result_validation_failed=True, error=str(exc)
                )
                _revoke_scoring(result)
                write_receipt(self.receipt, result)
                return result
            if identity:
                result["verified_execution"] = identity
                if aggregate:
                    aggregate = bind_checkpoint_metric_step(
                        aggregate, identity.get("step")
                    )
                    reported = aggregate.get("identity")
                    aggregate["identity"] = {
                        **(reported if isinstance(reported, dict) else {}),
                        **identity,
                    }
            # Scoring and publishing have distinct completion conditions. In
            # particular a browser outage does not invalidate verified inference.
            if aggregate and identity and expected and measured == expected:
                if counts := evaluation_request_counts(
                    manifest.get("request_counts"), expected
                ):
                    result["request_counts"] = counts
                if timings := evaluation_timings(manifest.get("worker_timings_ms")):
                    result["worker_timings_ms"] = timings
                    if envelope := _worker_envelope(result, manifest, timings):
                        result["envelope_timings_ms"] = envelope
                if platform and platform.done() and (observed := platform.result()):
                    result["platform_timings_ms"] = observed
                proof = _scoring_proof(result, aggregate)
                if previous := state.get("scoring_proof"):
                    if any(previous.get(k) != v for k, v in proof.items()):
                        _revoke_scoring(result)
                        result.update(
                            phase="failed",
                            result_validation_failed=True,
                            error="Verified scores changed during publication",
                        )
                        write_receipt(self.receipt, result)
                        return result
                else:
                    # Only these scores survive publication byte-for-byte.
                    # Other formats can omit per-sample or nested values.
                    if (
                        self.request.kind == "checkpoint"
                        and state.get("preflight")
                        and (
                            not self.request.frozen_reward
                            or matches_frozen_preflight(result)
                        )
                        and not {
                            "per_sample",
                            "samples",
                            "predictions",
                            "metrics",
                        }.intersection(aggregate)
                    ):
                        proof["complete_aggregate"] = True
                    result.update(
                        phase="waiting_report",
                        reason="Scoring verified; report pending",
                        scoring_verified=True,
                        scoring_proof={**proof, "verified_at": time.time()},
                    )
                    # Persist and release followers even if the publisher crashes.
                    write_receipt(self.receipt, result)
                    if status_changed:
                        progress = result.copy()
                        # Only the in-flight callback may offer verified metrics
                        # for an analysis draft. Keep the public receipt and the
                        # recovery file free of unpublished scores and URLs.
                        if not defer_report and proof.get("complete_aggregate"):
                            progress["comparison_candidate"] = aggregate
                        status_changed(progress)
                    if defer_report and not state.get("scoring_verified"):
                        return result
            elif state.get("scoring_proof"):
                raise EvaluationStorageUnavailableError(
                    "Missing verified run artifacts"
                )
            # Only this publication attempt. A retry must not inherit durations.
            report_timings: dict[str, int] = {}
            result["report_timings_ms"] = report_timings
            last = time.monotonic()

            def mark(name: str) -> None:
                nonlocal last
                now = time.monotonic()
                report_timings[name] = round((now - last) * 1000)
                last = now

            records = self._report_atifs(client, run, result, manifest, rows, preview)
            mark("atif_fetch")
            if not records:
                write_receipt(self.receipt, result)
                return result

            # The placeholder and scoring script are internal. Deliver the finished
            # report through the Storage port under a visible, run-scoped prefix.
            output = f"/evaluations/reports/run-{state['run_id']}"
            html_path = output + "/report.html"
            layout = report_layout(self.request.layout, records)
            metrics = []
            for record in records:
                metrics.append(
                    {
                        "index": record.get("index"),
                        "name": record.get("name"),
                        "eval": (record["atif"].get("extra") or {}).get("eval") or {},
                    }
                )
            storage_assets, missing_assets = stage_report_assets(
                client,
                self.storage,
                state["run_id"],
                output,
                records,
                sample_data=self.request.sample_data,
                dataset_sha256=state.get("dataset_sha256"),
                copy_assets=copy_assets,
            )
            mark("asset_copy")
            if missing_assets:
                for index, record in enumerate(records, 1):
                    for asset in report_media_paths([record], include_relative=True):
                        if (
                            ".." in PurePosixPath(asset).parts
                            and f"{record['path']}:{asset}" not in storage_assets
                        ):
                            raise InvalidEvaluationHtml(
                                f"Missing message image at sample {index}: "
                                f"{asset[:160]}"
                            )
            evidence = None
            if self.request.report_html:
                evidence = _report_evidence(
                    self.storage, self.request, state, records, rows, aggregate or {}
                )
            report = render_evaluation(
                layout,
                records,
                hosted=False,
                storage_assets=storage_assets,
                report_html=self.request.report_html,
                evidence=evidence,
            )
            hosted_asset_paths = _hosted_paths(state["run_id"], output, storage_assets)
            template = render_evaluation(
                layout,
                records,
                hosted=True,
                storage_assets=hosted_asset_paths,
                report_html=self.request.report_html,
                evidence=evidence,
            )
            mark("render")
            # A failed platform PATCH does not require Chromium or three
            # uploads again when the stored document and the browser proof
            # still match. Media must always be decoded again if present.
            proof = state.get("report_browser_validation") or {}
            published = False
            if (
                state.get("platform_html_update_error")
                and not storage_assets
                and not missing_assets
                and state.get("published_local_sha256") == digest(report)
                and proof.get("engine") == "chromium"
                and proof.get("sample_count") == len(records)
                and proof.get("sha256")
                == {"local": digest(report), "hosted": digest(template)}
            ):
                try:
                    published = self.storage.read(html_path) == report.encode()
                except (
                    EvaluationStorageMissingError,
                    EvaluationStorageUnavailableError,
                    EvaluationStorageTooLargeError,
                ):
                    pass
            if validate_html and not published:
                result["report_browser_validation"] = validate_html(
                    EvaluationHtml(
                        template,
                        report,
                        records,
                        output,
                        storage_assets,
                        hosted_asset_paths,
                        scored_sample_count=measured if type(measured) is int else None,
                    )
                )
                mark("browser_validation")
            if not published:
                _write_report_data(self.storage, output, aggregate or metrics, records)
                # HTML is the visible artifact and must follow both uploads.
                self.storage.write(html_path, report.encode())
                mark("storage_write")
        except InvalidEvaluationHtml as error:
            result.update(
                phase="waiting_report",
                reason="Report HTML validation failed",
                **_report_failure(state, error),
            )
            write_receipt(self.receipt, result)
            return result
        except (TokenError, PyroMindAPIError) as error:
            result.update(
                phase="waiting_report", reason="Platform report asset download failed"
            )
            result.update(evaluation_sdk_failure(error, "read_asset"))
            write_receipt(self.receipt, result)
            return result
        except EvaluationStorageAuthenticationError:
            result.update(
                phase="waiting_report",
                reason="Update the platform login to publish the evaluation report",
            )
            write_receipt(self.receipt, result)
            return result
        except EvaluationStorageUnavailableError:
            result.update(phase="waiting_report", reason="Storage report upload failed")
            write_receipt(self.receipt, result)
            return result
        # Publish the data-driven template after both browser previews pass.
        template_sha256 = digest(template)
        if state.get("hosted_template_sha256") != template_sha256:
            try:
                client.evaluations.update_job(
                    state["job_id"],
                    {"html_template_name": "report.html", "html_template": template},
                )
            except (TokenError, PyroMindAPIError) as error:
                result.update(
                    phase="waiting_report",
                    reason="Storage report ready; platform HTML update pending",
                    published_local_sha256=digest(report),
                    report_path=html_path,
                    platform_html_update_error=evaluation_sdk_failure(
                        error, "update_job"
                    ),
                )
                write_receipt(self.receipt, result)
                return result
            else:
                result["hosted_template_sha256"] = template_sha256
                mark("platform_update")
        for field in (
            "reason",
            "stage",
            "error",
            "http_status",
            "error_code",
            "trace_id",
            "platform_html_update_error",
            "report_error_code",
            "report_failures",
            "report_retry_at",
            "published_local_sha256",
        ):
            result.pop(field, None)
        result.update(
            phase="report_ready",
            published_at=time.time(),
            report_path=html_path,
            report_layout=layout,
            metrics_path=output + "/metrics.json",
            sample_metrics=metrics,
            atif_paths=[r["path"] for r in records if r.get("path")],
        )
        if aggregate:
            values = aggregate.get("metrics")
            result["aggregate_metrics"] = (
                {
                    **{
                        key: aggregate[key]
                        for key in ("num_samples", "counts", "identity")
                        if key in aggregate
                    },
                    "metrics": values,
                }
                if isinstance(values, dict)
                else {
                    key: value
                    for key, value in aggregate.items()
                    if key not in {"per_sample", "samples", "predictions"}
                }
            )
        if type(measured) is int and measured >= 0:
            result.setdefault("aggregate_metrics", {})["num_samples"] = measured
        if missing_assets:
            result["preview_assets_missing"] = missing_assets
        for field in ("run_url", "console_url", "result_url"):
            if isinstance(link := run.get(field), str) and link.startswith("https://"):
                result["platform_url"] = link
                break
        write_receipt(self.receipt, result)
        return result


def _hosted_paths(
    run_id: int, output: str, storage_assets: dict[str, str]
) -> dict[str, str]:
    hosted_asset_paths = {
        key: path
        for key in storage_assets
        if (path := _published_eval_asset(run_id, key.rsplit(":", 1)[-1]))
    }
    # Hosted ATIF is injected by the platform and still contains
    # the original reference. Redirect only exact per-record matches.
    for key, target in storage_assets.items():
        if ".." in PurePosixPath(key.rsplit(":", 1)[-1]).parts:
            hosted_asset_paths[key] = f"/workspace{output}/{target}"
    return hosted_asset_paths


def _report_evidence(
    storage: EvaluationStorage,
    request: CheckpointEvalRequest,
    state: dict,
    records: list[dict],
    predictions: list[dict],
    metrics: dict,
) -> dict:
    # Only the verified preview gets labels. Model inputs and ATIFs stay untouched.
    result: dict = {
        "step": request.step,
        "metrics": {
            k: v
            for k, v in metrics.items()
            if type(v) in (int, float) and math.isfinite(v)
        },
    }
    if request.frozen_reward:
        result.update(_report_rubric(storage, request.frozen_reward))
    if not predictions or not state.get("dataset_sha256"):
        return result
    checked = state.get("preflight") or {}
    if not request.frozen_reward and (
        proof := checked.get("preview_references_sha256")
    ):
        # The Init file may be label-free, or have different fields from the
        # external GT. Only display what the accepted scorer actually used.
        if (
            checked.get("references_sha256")
            and checked["references_sha256"] == metrics.get("references_sha256")
            and checked.get("dataset_sha256") == state["dataset_sha256"]
        ):
            references = _verified_preview_labels(records, predictions, proof)
            if references:
                result["references"] = references
        return result
    envelope = sample_envelope(request.sample_data)
    mapping = envelope.get("dataset_mapping") if isinstance(envelope, dict) else None
    field = mapping.get("reference_field") if isinstance(mapping, dict) else None
    try:
        samples, raw = _mounted_evaluation_dataset(storage, request.sample_data)
        if samples and hashlib.sha256(raw).hexdigest() == state["dataset_sha256"]:
            result["references"] = preview_references(
                records, samples, predictions, field or "gt"
            )
    except (EvaluationStorageUnavailableError, ValueError):
        pass
    return result


def _verified_preview_labels(
    records: list[dict], predictions: list[dict], proof: str
) -> dict:
    """Bind ATIF labels to the preflight subset, IDs and verified predictions."""
    samples = []
    for record in records:
        atif = record["atif"]
        extra = atif.get("extra")
        score = extra.get("eval") if isinstance(extra, dict) else None
        label = score.get("reference") if isinstance(score, dict) else None
        if not isinstance(label, str):
            return {}
        samples.append({"id": atif.get("trajectory_id"), "label": label})
    labels = preview_references(records, samples, predictions, "label")
    if (
        labels
        and digest(json.dumps(labels, ensure_ascii=False, sort_keys=True)) == proof
    ):
        return labels
    return {}


def _report_rubric(storage: EvaluationStorage, binding: dict[str, str]) -> dict:
    """Expose the names and limits from this execution's verified Reward."""
    directory = binding["directory"].rstrip("/")
    try:
        manifest = storage.read(f"{directory}/manifest.json")
        if hashlib.sha256(manifest).hexdigest() != binding["manifest_sha256"]:
            return {}
        expected = json.loads(manifest)["files"]["rubric.json"]
        raw = storage.read(f"{directory}/rubric.json")
        if hashlib.sha256(raw).hexdigest() != expected:
            return {}
        rubric = json.loads(raw)
        criteria = {}
        for item in rubric["items"]:
            key = item["id"]
            if not isinstance(key, str) or not key or key in criteria:
                return {}
            label = item.get("label") or item.get("criterion") or key
            criteria[key] = {"label": label if isinstance(label, str) else key}
            if not item.get("hard_constraint"):
                weight = item["weight"]
                if type(weight) not in (float, int) or not 0 < weight <= 1:
                    return {}
                criteria[key]["max"] = round(100 * weight, 6)
    except (
        EvaluationStorageMissingError,
        EvaluationStorageUnavailableError,
        ValueError,
        KeyError,
        TypeError,
    ):
        return {}
    if not math.isclose(
        sum(row.get("max", 0) for row in criteria.values()), 100, abs_tol=0.0001
    ):
        return {}
    return {"criteria": criteria, "aggregation": rubric.get("aggregation")}


def report_layout(requested: Layout, records: list[dict]) -> Layout:
    if requested == "pcb":
        # The PCB inspector reads extra.image or load_sample, not chat
        # attachments. In particular a comparison can have two input images.
        for record in records:
            for step in record["atif"]["steps"]:
                if not isinstance(step, dict):
                    continue
                if (step.get("source") or step.get("role")) != "user":
                    continue
                message = step.get("message", step.get("content"))
                if isinstance(message, list) and any(
                    isinstance(part, dict)
                    and part.get("type") in {"image", "image_url", "input_image"}
                    for part in message
                ):
                    return "multimodal"
    if requested != "defect":
        return requested

    # This viewer needs a fail-case comparison, beyond a PCB description or score.
    def has_defect_comparison(atif: dict) -> bool:
        extra = atif.get("extra")
        return (
            isinstance(extra, dict)
            and isinstance(extra.get("stats"), dict)
            and bool(extra["stats"])
            and (
                bool(extra.get("cases"))
                or any(
                    isinstance(step, dict)
                    and step.get("source") == "user"
                    and isinstance(step.get("message"), list)
                    for step in atif["steps"]
                )
            )
        )

    if all(has_defect_comparison(record["atif"]) for record in records):
        return requested
    if report_media_paths(records, include_relative=True):
        return "multimodal"
    if any(
        sum(
            isinstance(step, dict)
            and (step.get("source") or step.get("role")) in ("assistant", "agent")
            for step in record["atif"]["steps"]
        )
        > 1
        for record in records
    ):
        return "multi-turn"
    return "single-turn"


def report_media_paths(
    records: list[dict], *, include_relative: bool = False
) -> set[str]:
    """Read explicit media objects from the run or its user Storage."""
    result: set[str] = set()
    keys = {"image", "url", "src", "path", "image_url", "screenshot"}
    image_keys = {"image", "image_url", "screenshot"}
    suffixes = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".mp4", ".webm"}

    def walk(item: object, key: str = "", image: bool = False) -> None:
        image = image or key in image_keys
        if isinstance(item, dict):
            image = image or item.get("type") in ("image", "image_url", "input_image")
            for k, v in item.items():
                walk(v, k, image and (k in keys or k == "source"))
        elif isinstance(item, list):
            for v in item:
                walk(v, key, image)
        elif isinstance(item, str) and key in keys:
            path = PurePosixPath(item)
            if (
                (image or path.suffix.lower() in suffixes)
                and (not path.is_absolute() or item.startswith("/workspace/"))
                and str(path) == item
                and (
                    ".." not in path.parts
                    or (include_relative and not path.is_absolute())
                )
                and ":" not in item
                and chr(92) not in item
                and item == item.strip()
                and all(ord(char) >= 32 for char in item)
            ):
                result.add(item)

    for record in records:
        atif = record["atif"]
        walk(atif)
        for step in atif.get("steps", []):
            if not isinstance(step, dict) or step.get("name") != "load_sample":
                continue
            output = step.get("output")
            images = output.get("images_loaded", []) if isinstance(output, dict) else []
            if isinstance(images, list):
                for image in images:
                    if isinstance(image, dict):
                        walk(image.get("source"), "image")
    return result


def _dataset_images(
    storage: EvaluationStorage, sample_data: str, checksum: str | None
) -> set[str]:
    """Only expose the concrete files listed as images in the bound samples."""
    envelope = sample_envelope(sample_data)
    source = evaluation_sample_source(envelope)
    if not isinstance(source, str) or not source.startswith("/workspace/"):
        return set()
    rows, raw = _mounted_evaluation_dataset(storage, sample_data)
    if checksum and hashlib.sha256(raw).hexdigest() != checksum:
        raise InvalidEvaluationHtml(
            "Message image dataset has changed since submission"
        )
    mapping = envelope.get("dataset_mapping") if isinstance(envelope, dict) else None
    keys = {"image", "images", "image_path", "image_paths", "image_url", "media"}
    if isinstance(mapping, dict) and isinstance(mapping.get("media_field"), str):
        keys.add(mapping["media_field"])
    images = set()

    def collect(value):
        if isinstance(value, list):
            for item in value:
                collect(item)
        elif isinstance(value, dict):
            for key in ("src", "source", "path", "url", "image", "image_url"):
                collect(value.get(key))
        elif (
            isinstance(value, str)
            and value
            and ":" not in value
            and chr(92) not in value
        ):
            resolved = _resolve_media(PurePosixPath(source).parent, value)
            if resolved:
                images.add(resolved)

    for row in rows:
        for key in keys:
            collect(row.get(key))
    return images


def _resolve_media(parent: PurePosixPath, asset: str) -> str | None:
    path = PurePosixPath(asset)
    if path.is_absolute():
        return (
            str(path)
            if path.is_relative_to("/workspace") and ".." not in path.parts
            else None
        )
    for part in path.parts:
        if part == "..":
            if parent == PurePosixPath("/workspace"):
                return None
            parent = parent.parent
        else:
            parent /= part
    return str(parent) if parent.is_relative_to("/workspace") else None


def stage_report_assets(
    client: PyroMindAPIClient,
    storage: EvaluationStorage,
    run_id: int,
    output: str,
    records: list[dict],
    *,
    sample_data: str = "",
    dataset_sha256: str | None = None,
    copy_assets: Callable[[dict[str, str]], set[str]] | None = None,
) -> tuple[dict[str, str], int]:
    targets: dict[str, str] = {}
    references: dict[str, str] = {}
    run_assets: dict[str, str] = {}
    run_root = PurePosixPath(f"/workspace/evaluations/output/runs/{run_id}")
    dataset_images = None
    for index, record in enumerate(records, 1):
        atif_path = PurePosixPath(str(record.get("path") or ""))
        for asset in sorted(report_media_paths([record], include_relative=True)):
            path = PurePosixPath(asset)
            reference = asset
            published = _published_eval_asset(run_id, asset)
            if ".." in path.parts:
                resolved = None
                if atif_path.is_relative_to(run_root) and ".." not in atif_path.parts:
                    resolved = _resolve_media(atif_path.parent, asset)
                if resolved and not PurePosixPath(resolved).is_relative_to(run_root):
                    if dataset_images is None:
                        dataset_images = _dataset_images(
                            storage, sample_data, dataset_sha256
                        )
                    if resolved not in dataset_images:
                        resolved = None
                if not resolved:
                    raise InvalidEvaluationHtml(
                        "Message image outside this run or its bound dataset "
                        f"at sample {index}: {asset[:160]}"
                    )
                path = PurePosixPath(resolved)
            elif published:
                path = PurePosixPath(published)
                references[published] = published
            elif (
                not path.is_absolute()
                and atif_path.is_relative_to("/workspace")
                and ".." not in atif_path.parts
            ):
                path = atif_path.parent / path
            source = str(path)
            target = (
                f"workspace-assets/{digest(source)}{path.suffix.lower()}"
                if path.is_absolute()
                else reference
            )
            targets[source] = target
            if (
                not published
                and asset.startswith("assets/")
                and ".." not in PurePosixPath(asset).parts
            ):
                run_assets[source] = f"/evaluations/output/runs/{run_id}/{asset}"
            key = (
                reference
                if PurePosixPath(reference).is_absolute()
                else f"{atif_path}:{reference}"
            )
            references[key] = source

    mounted = {
        source.removeprefix("/workspace"): f"{output}/{target}"
        for source, target in targets.items()
        if source.startswith("/workspace/")
    }
    copied = copy_assets(mounted) if copy_assets and mounted else set()
    missing: set[str] = set()
    for source, target in targets.items():
        if (
            source.startswith("/workspace/")
            and source.removeprefix("/workspace") in copied
        ):
            continue
        if run_source := run_assets.get(source):
            destination = f"{output}/{target}"
            if copy_assets and run_source in copy_assets({run_source: destination}):
                continue
            try:
                storage.write(destination, storage.read(run_source))
            except (EvaluationStorageMissingError, EvaluationStorageUnavailableError):
                pass
            else:
                continue
        try:
            payload = client.evaluations.read_asset(run_id, source).content
        except (PyroMindAPIError, TokenError):
            if not source.startswith("/workspace/"):
                missing.add(source)
                continue
            try:
                payload = storage.read(source.removeprefix("/workspace"))
            except (EvaluationStorageMissingError, EvaluationStorageUnavailableError):
                missing.add(source)
                continue
        storage.write(f"{output}/{target}", payload)
    return {
        key: targets[source]
        for key, source in references.items()
        if source not in missing
    }, len(missing)


def _published_eval_asset(run_id: int, reference: str) -> str | None:
    # The platform rewrites uploaded images to run-scoped asset IDs even when
    # the ATIF files are saved in per-sample directories.
    if re.fullmatch(r"assets/asset_[0-9a-f]{32}(?:\.\w+)?", reference):
        return "/workspace" + run_output_path(run_id, reference)
    return None
