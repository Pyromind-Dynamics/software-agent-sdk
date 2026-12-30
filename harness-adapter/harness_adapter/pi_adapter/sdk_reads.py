"""Read-only SDK entry points. Never accept a callable, file path or URL."""

from __future__ import annotations

import ast
import difflib
import hashlib
import json
import os
import re
from functools import lru_cache
from importlib.resources import files
from typing import Annotated, Any, Literal, Self
from zipfile import ZipFile

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pyromind_sdk import PyroMindAPIClient

from harness_adapter.pi_adapter.platform_helper_bundle import HELPER_SOURCE_FILES
from harness_adapter.pi_adapter.sdk_environment import (
    PLATFORM_SDK_SHA256,
    PLATFORM_SDK_VERSION,
    PLATFORM_SDK_WHEEL,
)
from pyromind_common.platform.inspection import inspect_workflow_task
from pyromind_common.platform.training_data import VERIFIER


Name = Annotated[str, Field(pattern=r"^[A-Za-z_][A-Za-z0-9_.]{0,149}$")]


def enabled(feature: str, conversation: str) -> bool:
    setting = os.getenv(f"PYROMIND_SDK_{feature}", "1").strip()
    return setting == "1" or conversation in setting.split(",")


class Describe(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)
    symbols: list[Name] = Field(min_length=1, max_length=12)
    source: bool = False
    offset: int = Field(default=0, ge=0, le=100000)


class Query(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)
    operation: Literal[
        "context",
        "iteration_baseline",
        "checkpoint_status",
        "get_node_info",
        "get_task",
        "list_tasks_by_out_id",
        "list_jobs",
        "inspect_workflow_task",
    ]
    names: list[Name] = Field(default_factory=list, max_length=16)
    task_id: str | None = Field(
        default=None,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,255}$",
        description="Bound Studio ID from context.executions[].platform_task_ids. "
        "inspect_workflow_task also accepts the current signed workflow callback "
        "ID. Only get_task also accepts baseline_task_id. Never use plan task_id, "
        "Eval run_id, attempt_id or out_id.",
    )
    out_id: str | None = Field(default=None, min_length=1, max_length=4096)

    @model_validator(mode="after")
    def inputs(self) -> Self:
        if (self.operation in {"get_task", "inspect_workflow_task"}) != bool(
            self.task_id
        ):
            raise ValueError("Supply a bound Studio task_id only for task lookups")
        if (self.operation in {"list_tasks_by_out_id", "list_jobs"}) != bool(
            self.out_id
        ):
            raise ValueError("Receipt lookups require the original signed out_id")
        if (self.operation == "get_node_info") != bool(self.names):
            raise ValueError("Specify names for get_node_info only")
        self.names = sorted(set(self.names))
        return self


TOOLS = {
    "sdk_describe": (
        Describe,
        "Batch offline source lookup for packaged helpers and "
        "SDK. Pass symbols such as "
        "pyromind_common.platform.preparation.prepare_pipeline, "
        "PipelineOptions, StudioClient.get_task. Use "
        "source=true for code. Use terminal mode=sdk_local for "
        "dynamic signatures or user files.",
    ),
    "sdk_query": (
        Query,
        "Read context for current bindings, training splits and iteration blockers. "
        "Before Project activation, get_task "
        "accepts only the verified baseline_task_id from context. In an active "
        "Project, get_task also accepts bound execution task IDs. "
        "inspect_workflow_task requires a bound execution ID or the current "
        "signed workflow callback ID. It includes grpo_reader metrics when available. "
        "Use iteration_baseline "
        "only for RL iterations of an active Project (exact task_prompt "
        "before review or approved Reward and prediction "
        "metadata). checkpoint_status reads recorded state. Use attempts[].id "
        "as attempt_id for run_checkpoint_eval inspect. get_node_info requires "
        "names. For uncertain submissions only, list_tasks_by_out_id/list_jobs "
        "require the original signed out_id. For managed echomind-eval-* keys use "
        "checkpoint_status. A missing receipt or failed query "
        "never authorizes resubmission.",
    ),
}


@lru_cache(maxsize=1)
def _sdk_files(digest: str) -> dict[str, bytes]:
    if hashlib.sha256(PLATFORM_SDK_WHEEL.read_bytes()).hexdigest() != digest:
        raise ValueError("SDK package version mismatch")
    with ZipFile(PLATFORM_SDK_WHEEL) as archive:
        return {
            name: archive.read(name)
            for name in archive.namelist()
            if name
            in {
                "pyromind_sdk/client/studio.py",
                "pyromind_sdk/client/evaluation.py",
                "pyromind_sdk/client/models.py",
                "pyromind_sdk/client/__init__.py",
                "pyromind_sdk/__init__.py",
            }
        }


@lru_cache(maxsize=2)
def _definitions(sources: tuple[tuple[str, bytes], ...]) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    aliases: dict[str, str] = {}
    for path, raw in sources:
        module = path[:-3].replace("/", ".").removesuffix(".__init__")
        lines = raw.decode().splitlines()

        def record(prefix: str, node: ast.stmt) -> None:
            if not isinstance(
                node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
            ):
                return
            key = prefix + "." + node.name
            row: dict[str, Any] = {
                "definition": key,
                "line": node.lineno,
                "source": "\n".join(lines[node.lineno - 1 : node.end_lineno]),
            }
            if isinstance(node, ast.ClassDef):
                row["fields"] = [
                    item.target.id
                    for item in node.body
                    if isinstance(item, ast.AnnAssign)
                    and isinstance(item.target, ast.Name)
                ]
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        record(key, item)
            else:
                row["signature"] = f"{node.name}({ast.unparse(node.args)})"
            index[key] = row

        for item in ast.parse(raw).body:
            record(module, item)
            if isinstance(item, ast.ImportFrom) and item.module and not item.level:
                for alias in item.names:
                    aliases[module + "." + (alias.asname or alias.name)] = (
                        item.module + "." + alias.name
                    )
    for key, target in aliases.items():
        if target in index:
            index[key] = index[target]
    return index


def describe(request: Describe) -> dict[str, Any]:
    root = files("pyromind_common")
    sources = {
        **_sdk_files(PLATFORM_SDK_SHA256),
        **{
            "pyromind_common/" + name: root.joinpath(name).read_bytes()
            for name in HELPER_SOURCE_FILES
        },
        "verify_training_splits.py": VERIFIER.read_bytes(),
    }
    digest = hashlib.sha256()
    for name, source in sources.items():
        digest.update(name.encode() + b"\0" + source + b"\0")
    hits = _definitions.cache_info().hits
    index = _definitions(tuple(sources.items()))
    result: dict[str, Any] = {}
    for symbol in request.symbols:
        matches = {
            row["definition"]: row
            for key, row in index.items()
            if key == symbol or key.endswith("." + symbol)
        }
        if len(matches) != 1:
            result[symbol] = {
                "candidates": sorted(matches)[:6]
                or difflib.get_close_matches(
                    symbol.split(".")[-1],
                    sorted({key.split(".")[-1] for key in index}),
                    n=5,
                )
            }
            continue
        entry = dict(next(iter(matches.values())))
        text = entry.pop("source")
        if request.source:
            end = request.offset + 16000 // len(request.symbols)
            entry.update(
                source=text[request.offset : end],
                next_offset=end if end < len(text) else None,
            )
        result[symbol] = entry
    return {
        "sdk_version": PLATFORM_SDK_VERSION,
        "index_hit": _definitions.cache_info().hits > hits,
        "source_sha256": digest.hexdigest(),
        "symbols": result,
    }


def read_failure(
    phase: str, operation: str, exc: Exception, *, managed_eval: bool = False
) -> tuple[str, str]:
    """Use fixed hints: exceptions may contain private arguments or credentials."""
    if phase == "arguments":
        return "invalid_arguments", (
            "Check the operation. Use task_id for task reads and the original "
            "signed out_id for receipt reads. Omit empty or unrelated fields."
        )
    if phase == "task":
        return "unbound_task", (
            "task_id is not bound. Check sdk_query(operation='context'). "
            "For Init wait for a verified baseline_task_id or the callback. "
            "For Eval use checkpoint_status."
        )
    if (
        phase == "scope"
        and operation in {"list_tasks_by_out_id", "list_jobs"}
        and isinstance(exc, ValueError)
    ):
        if managed_eval:
            return "managed_eval_reference", (
                "This is an Eval job key. Use sdk_query(operation='checkpoint_status') "
                "for recorded job/run IDs. If a live check is needed, use "
                "run_checkpoint_eval(operation='inspect', attempt_id=...) "
                "with the recorded attempt. Never register a second Watch."
            )
        return "invalid_receipt", (
            "Use the original signed out_id, never a plan ID or training_run. "
            "For managed Eval use checkpoint_status."
        )
    if isinstance(exc, PermissionError) and operation == "iteration_baseline":
        return "access_denied", (
            "iteration_baseline requires an active Project with a verified "
            "baseline and RL review access. During planning use the Init receipt."
        )
    if isinstance(exc, PermissionError) or phase == "binding":
        return (
            "access_denied",
            "Check the active identity, cluster and attempt before another read.",
        )
    if phase == "ledger":
        return (
            "ledger_unavailable",
            "The local receipt store could not be read. Preserve the original attempt.",
        )
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return (
            "transport",
            "Check connectivity. Retry only the same read after backoff.",
        )
    return (
        phase,
        "Check the current context and platform before retrying this read.",
    )


def _receipt_result(items: list) -> dict[str, Any]:
    if items:
        return {"items": items}
    return {
        "items": [],
        "receipt_status": "not_found",
        "next_action": (
            "No matching receipt yet. Keep the original out_id "
            "and reconcile after backoff. Do not resubmit."
        ),
    }


def read_platform(client: PyroMindAPIClient, request: Query) -> dict[str, Any]:
    if request.operation == "get_node_info":
        nodes = client.studio.get_node_info(",".join(request.names))
        return {"nodes": {k: nodes[k] for k in request.names if k in nodes}}
    if request.task_id:
        if request.operation == "get_task":
            task = client.studio.get_task(request.task_id)
            if task.task_id != request.task_id:
                raise ValueError("Unexpected task identity")
            return task.model_dump(
                mode="json",
                include={
                    "task_id",
                    "status",
                    "started_at",
                    "finished_at",
                    "updated_at",
                    "completed_at",
                },
            )
        info = inspect_workflow_task(client, request.task_id)
        if info.task_id != request.task_id:
            raise ValueError("Unexpected inspection identity")
        result = {
            "task_id": info.task_id,
            "state": info.task_state,
            "nodes": [n.model_dump(mode="json", exclude={"error"}) for n in info.nodes],
        }
        readers = [n.grpo_reader for n in info.nodes if n.grpo_reader is not None]
        if readers:
            empty = any(
                reader.metrics.get(key) == 0
                for reader in readers
                for key in ("validated_rows", "total_rows")
            )
            result["next_action"] = (
                "Zero rows. No real samples validated. Stop and check the reader. "
                if empty
                else "Verify the reviewed reader, sample coverage and rollout. "
            ) + (
                "Missing metrics are unknown. inferred_ports is diagnostic only. "
                "Do not resubmit on missing evidence."
            )
        return result
    if not request.out_id:
        raise ValueError("Missing receipt identity")
    items = []
    cursor = None
    for page in range(1, 21):
        if request.operation == "list_jobs":
            jobs = client.evaluations.list_jobs(
                out_id=request.out_id, page_number=page, page_size=100
            )
            for job in jobs["items"]:
                if job.get("out_id") != request.out_id:
                    raise ValueError("Unexpected job correlation")
                items.append(
                    {k: job.get(k) for k in ("id", "job_id", "status", "run_count")}
                )
            if len(items) >= jobs["total"]:
                return _receipt_result(items)
        else:
            tasks = client.studio.list_tasks_by_out_id(request.out_id, cursor=cursor)
            for row in tasks.items:
                if row.out_id != request.out_id:
                    raise ValueError("Unexpected receipt correlation")
                items.append({"task_id": row.task_id, "status": row.status})
            cursor = tasks.next_cursor
            if not cursor:
                return _receipt_result(items)
    raise ValueError("Incomplete receipt lookup")


def bounded_output(data: dict[str, Any], secret: str) -> str:
    def filter_fields(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                k: filter_fields(v)
                for k, v in value.items()
                if not re.search(
                    r"secret|token|credential|password|api.?key|authorization|cookie|headers",
                    k,
                    re.I,
                )
            }
        if isinstance(value, list):
            return [filter_fields(v) for v in value]
        if isinstance(value, str) and secret and secret in value:
            return value.replace(secret, "[redacted]")
        return value

    text = json.dumps(filter_fields(data), ensure_ascii=False)
    if len(text) > 60000:
        raise ValueError("Result too large. Narrow the query.")
    return text
