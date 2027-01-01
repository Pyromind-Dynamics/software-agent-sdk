"""Read-only SDK entry points. Never accept a callable, file path or URL."""

from __future__ import annotations

import ast
import difflib
import hashlib
import json
import math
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
from pyromind_common.platform.inspection import (
    WorkflowNodeSelectionError,
    inspect_workflow_task,
)
from pyromind_common.platform.training_data import VERIFIER


NAME_PATTERN = r"^[A-Za-z_][A-Za-z0-9_.]{0,149}$"
Name = Annotated[str, Field(pattern=NAME_PATTERN)]
Search = Annotated[str, Field(max_length=128, pattern=r"\S")]
_ORIGINAL_CLIENTS = (
    "pyromind_sdk.client.studio.",
    "pyromind_sdk.client.evaluation.",
    "pyromind_sdk.client.models.",
)


def enabled(feature: str, conversation: str) -> bool:
    setting = os.getenv(f"PYROMIND_SDK_{feature}", "1").strip()
    return setting == "1" or conversation in setting.split(",")


class Describe(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)
    symbols: list[Name] = Field(default_factory=list, max_length=12)
    query: Search | None = Field(
        default=None, description="Search names, fields or error text. Use * to browse."
    )
    source: bool = Field(
        default=False,
        description=(
            "Source for symbols or one exact query match. Keyword searches "
            "return candidates first. Do not combine source with wildcard '*'."
        ),
    )
    offset: int = Field(
        default=0, ge=0, le=100000, description="Resume with the returned next_offset."
    )

    @model_validator(mode="after")
    def inputs(self) -> Self:
        if not (self.symbols or self.query):
            raise ValueError("Provide a query or at least one symbol")
        if self.source and self.query and (self.symbols or self.query.strip() == "*"):
            raise ValueError("Source requires symbols alone or a single exact query")
        return self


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
    names: list[Name] = Field(
        default_factory=list,
        max_length=16,
        description="get_node_info only. Studio DSL node types. Optional with query. "
        "For plan task IDs, stage names or blockers use operation=context alone.",
    )
    query: Search | None = Field(
        default=None,
        description="get_node_info only. Search by node name, category, input "
        "field or keyword. Add names for schemas. Use * to browse, context for tasks.",
    )
    offset: int = Field(
        default=0, ge=0, le=100000, description="Next offset for a node search only."
    )
    task_id: str | None = Field(
        default=None,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,255}$",
        description="Bound Studio ID from context.executions[].platform_task_ids. "
        "inspect_workflow_task also accepts the current signed workflow callback "
        "ID. Only get_task also accepts baseline_task_id. Never use plan task_id, "
        "Eval run_id, attempt_id or out_id.",
    )
    training_node_id: str | None = Field(
        default=None,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,255}$",
        description="inspect_workflow_task only. Optional bound training node ID "
        "or code. Copy training_nodes[].training_node_id from the completed "
        "artifacts response for this task. Never guess from a method or stage "
        "name. Returns numeric timing only.",
    )
    out_id: str | None = Field(default=None, min_length=1, max_length=4096)

    @model_validator(mode="after")
    def inputs(self) -> Self:
        if (
            self.training_node_id is not None
            and self.operation != "inspect_workflow_task"
        ):
            raise ValueError("training_node_id requires inspect_workflow_task")
        if (self.operation in {"get_task", "inspect_workflow_task"}) != bool(
            self.task_id
        ):
            raise ValueError("Supply a bound Studio task_id only for task lookups")
        if (self.operation in {"list_tasks_by_out_id", "list_jobs"}) != bool(
            self.out_id
        ):
            raise ValueError("Receipt lookups require the original signed out_id")
        if self.operation == "get_node_info":
            if not self.names and not self.query:
                raise ValueError("Provide names, a search query, or both")
        elif self.names or self.query:
            raise ValueError("Specify names or query for get_node_info only")
        if self.offset and not self.query:
            raise ValueError("Specify offset for a node search only")
        self.names = sorted(set(self.names))
        return self


TOOLS = {
    "sdk_describe": (
        Describe,
        "Offline search of the installed platform SDK and bundled helpers. "
        "Use query (e.g. 'prediction init') to find definitions. Use symbols "
        "(e.g. ['StudioClient.get_task']) for signatures, fields and optional "
        "source=true. Without source, query and symbols can be combined. "
        "In a combined request offset pages only the search results. "
        "The static index does not cover every dynamic API.",
    ),
    "sdk_query": (
        Query,
        "Read context for current bindings, training splits and iteration blockers. "
        "For Init duration use context.baseline_timing when present, not task lists. "
        "Before Project activation, get_task "
        "accepts only the verified baseline_task_id from context. In an active "
        "Project, get_task also accepts bound execution task IDs. "
        "inspect_workflow_task requires a bound execution ID or the current "
        "signed workflow callback ID. It includes grpo_reader metrics when available. "
        "For timing, wait for artifacts before passing training_node_id. "
        "Use iteration_baseline "
        "only for RL iterations of an active Project (exact task_prompt "
        "before review or approved Reward and prediction "
        "metadata). checkpoint_status reads recorded state, including independent "
        "test status in test_attempts and available verified "
        "checkpoint timings in ms. Use attempts[].id "
        "as attempt_id for run_checkpoint_eval inspect. get_node_info accepts "
        "query for discovery, names for schemas, or both. For uncertain submissions "
        "only, list_tasks_by_out_id/list_jobs "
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
            if name in {"pyromind_sdk/__init__.py", "pyromind_sdk/client/__init__.py"}
            or re.fullmatch(r"pyromind_sdk/client/[a-zA-Z]\w*\.py", name)
        }


def _validation_errors(node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    """Only literal errors from direct argument guards, without executing the SDK."""
    messages: list[str] = []
    for stmt in node.body:
        if not isinstance(stmt, ast.If) or len(stmt.body) != 1:
            continue
        guard = stmt.body[0]
        if not isinstance(guard, ast.Raise) or not isinstance(guard.exc, ast.Call):
            continue
        call = guard.exc
        if (
            isinstance(call.func, ast.Name)
            and call.func.id == "ValueError"
            and call.args
            and isinstance(call.args[0], ast.Constant)
            and isinstance(call.args[0].value, str)
        ):
            messages.append(call.args[0].value[:240])
    return messages[:3]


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
            if doc := ast.get_docstring(node):
                row["summary"] = doc.splitlines()[0][:160]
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
                if errors := _validation_errors(node):
                    row["validation_errors"] = errors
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


def _search_page(
    query: str, offset: int, entries: list[tuple[str, str, dict[str, Any]]]
) -> dict[str, Any]:
    terms = [] if query.strip() == "*" else query.casefold().split()
    ranked: list[tuple[int, str, dict[str, Any]]] = []
    for name, context, entry in entries:
        text = (name + " " + context).casefold()
        if all(term in text for term in terms):
            leaf = name.rsplit(".", 1)[-1].casefold()
            rank = sum(term not in leaf for term in terms)
            ranked.append((rank, name, entry))
    ranked.sort(key=lambda hit: (hit[0], hit[1]))
    # Leave room for metadata in Pi's 6 KiB inline result.
    budget = 5000
    matches: list[dict[str, Any]] = []
    for _, _, entry in ranked[offset : offset + 12]:
        budget -= len(json.dumps(entry, ensure_ascii=False).encode()) + 2
        if budget < 0 and matches:
            break
        matches.append(entry)
    end = offset + len(matches)
    return {
        "matches": matches,
        "total": len(ranked),
        "next_offset": end if end < len(ranked) else None,
    }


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
    metadata = {
        "sdk_version": PLATFORM_SDK_VERSION,
        "index_hit": _definitions.cache_info().hits > hits,
        "source_sha256": digest.hexdigest(),
    }
    if request.query:
        entries = []
        for key, row in index.items():
            if key != row["definition"] or "._" in key:
                continue
            hit = {"definition": key}
            if summary := row.get("summary"):
                hit["summary"] = summary
            entries.append((key, row["source"], hit))
        page = _search_page(request.query, request.offset, entries)
        query = request.query.strip()
        if query in {"training_method", "rule_rl", "rubric_rl", "set_iteration_plan"}:
            page["plan_hint"] = (
                "training_method is a top-level plan tool argument, not a Studio "
                "node. For a follow-up round use set_iteration_plan with plan, "
                "entry_task_id and training_method. rule_rl is for a confirmed "
                "deterministic rule. rubric_rl requires an approved Reward."
            )
        elif query in {"preparation_plan", "set_preparation_plan"}:
            page["plan_hint"] = (
                "Use the set_preparation_plan tool schema after verified Init: "
                "plan, entry_task_id, training_method and observed route_evidence. "
                "Include task kind and list approved training settings in "
                "plan.constraints. Save the draft before requesting UI approval."
            )
        elif query in {"hyperparameters", "training_hyperparameters"}:
            page["plan_hint"] = (
                "For plan review, record approved values in plan.constraints. "
                "For workflow DSL use TrainingConfigBuilderNode for batch_size, "
                "grad_accum, num_epochs and save_steps, DatasetExtraConfigBuilderNode "
                "for train_max_samples, and GRPOTrainingExtraConfigBuilderNode "
                "for max_steps and num_generations. Check full GRPO epochs with "
                "pyromind_common.platform.training_data.check_grpo_epoch. "
                "Do not round partial batches up to max_steps. "
                "For unpacked SFT use "
                "pyromind_common.platform.training_data.estimate_sft_schedule. "
                "See the workflow-contracts.md tables in generate-workflow-dsl."
            )
        if request.source:
            exact = [
                hit
                for hit in page["matches"]
                if hit["definition"] == query or hit["definition"].endswith("." + query)
            ]
            if (
                len(exact) == 1
                and not request.offset
                and (exact[0]["definition"] == query or page["next_offset"] is None)
            ):
                hit = exact[0]
                code = index[hit["definition"]]["source"]
                # Preserve the search page and keep the preview inline in Pi.
                limit = 5300 - len(json.dumps(page, ensure_ascii=False).encode())
                end = min(len(code), max(0, limit))
                while (
                    end
                    and len(json.dumps(code[:end], ensure_ascii=False).encode()) > limit
                ):
                    end //= 2
                if end:
                    hit["source"] = code[:end]
                if len(code) > end:
                    hit["source_next_offset"] = end
            page["source_hint"] = (
                "Source is included only for a unique exact match. Use symbols "
                "with one returned definition, source=true and source_next_offset "
                "as offset to continue. Query offset pages search results only."
            )
        metadata.update(page)
        if not request.symbols:
            return metadata
    result: dict[str, Any] = {}
    for symbol in request.symbols:
        matches = {
            row["definition"]: row
            for key, row in index.items()
            if key == symbol or key.endswith("." + symbol)
        }
        if len(matches) > 1:
            # Bare names like get_task predate the async clients in this index.
            original = {
                key: value
                for key, value in matches.items()
                if not key.startswith("pyromind_sdk.client.")
                or key.startswith(_ORIGINAL_CLIENTS)
            }
            if len(original) == 1:
                matches = original
        if len(matches) > 1:
            result[symbol] = {"status": "ambiguous", "candidates": sorted(matches)[:6]}
            continue
        if not matches:
            members = sorted(
                key
                for key in index
                if key.startswith(symbol + ".")
                and "." not in key[len(symbol) + 1 :]
                and "._" not in key
            )
            result[symbol] = {
                "status": "module" if members else "not_indexed",
                "candidates": members[:6]
                or difflib.get_close_matches(
                    symbol.split(".")[-1],
                    sorted({key.split(".")[-1] for key in index}),
                    n=5,
                ),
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
    return {**metadata, "symbols": result}


def read_failure(
    phase: str, operation: str, exc: Exception, *, managed_eval: bool = False
) -> tuple[str, str]:
    """Return safe diagnostics without exposing arguments or credentials."""
    if phase == "arguments":
        return "invalid_arguments", (
            "Check the operation. Use task_id for task reads and the original "
            "signed out_id for receipt reads. Omit empty or unrelated fields."
        )
    if phase == "task":
        return "unbound_task", "task_id is not bound to this execution context."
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
            "The current identity, cluster or attempt does not allow this read.",
        )
    if phase == "ledger":
        return (
            "ledger_unavailable",
            "The local receipt store could not be read.",
        )
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return (
            "transport",
            "Connection failed or timed out.",
        )
    if (
        isinstance(exc, WorkflowNodeSelectionError)
        and operation == "inspect_workflow_task"
    ):
        return "invalid_node", (
            "Node selector did not uniquely match this Studio task. Copy "
            "training_nodes[].training_node_id from "
            "training_analysis(operation=artifacts) "
            "for the same task, or omit training_node_id to list nodes."
        )
    return phase, "Platform read failed."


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


def _search_nodes(nodes: dict[str, Any], query: str, offset: int) -> dict[str, Any]:
    entries = []
    for name, info in nodes.items():
        if not isinstance(info, dict) or not re.fullmatch(NAME_PATTERN, name):
            continue
        hit = {"name": name}
        for field in ("display_name", "category"):
            if isinstance(value := info.get(field), str):
                hit[field] = value[:120]
        description = info.get("description")
        context = " ".join(hit.values())
        inputs = info.get("input")
        if isinstance(inputs, dict):
            for section in ("required", "optional"):
                fields = inputs.get(section)
                if isinstance(fields, dict):
                    context += " " + " ".join(fields)
        if isinstance(description, str):
            context += " " + description
        entries.append((name, context, hit))
    return _search_page(query, offset, entries)


_TRAINER_STAT = re.compile(
    r"""["'](train_runtime|train_steps_per_second|train_samples_per_second|train_loss)"""
    r"""\s*["']\s*:\s*["']?(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)["']?\s*(?=,|$)"""
)


def _trainer_stats(log: str) -> dict[str, float]:
    """Extract the last complete Trainer summary without returning log content."""
    summary = {}
    for block in re.finditer(r"\{([^{}]{1,4096})\}", log):
        metrics = {}
        for key, raw in _TRAINER_STAT.findall(block[1]):
            value = float(raw)
            if math.isfinite(value) and (value >= 0 or key == "train_loss"):
                metrics[key] = value
        if "train_runtime" in metrics and len(metrics) > 1:
            summary = metrics
    return summary


def read_platform(client: PyroMindAPIClient, request: Query) -> dict[str, Any]:
    if request.operation == "get_node_info":
        if request.query:
            # One user-scoped catalog read supports both a bounded search page
            # and exact schemas. Never include schemas for other matches.
            nodes = client.studio.get_node_info()
            lookup = _search_nodes(nodes, request.query, request.offset)
            if not request.names:
                return lookup
        else:
            nodes = client.studio.get_node_info(",".join(request.names))
            lookup = {}
        lookup["nodes"] = {k: nodes[k] for k in request.names if k in nodes}
        if missing := [k for k in request.names if k not in nodes]:
            lookup["missing_names"] = missing
            lookup["next_action"] = (
                "Check matches or search get_node_info with query. "
                "Use the returned name, not display_name, for the schema."
            )
        return lookup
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
        info = inspect_workflow_task(
            client,
            request.task_id,
            node_id=request.training_node_id,
            include_log=request.training_node_id is not None,
            tail_lines=1000,
            max_log_chars=100000,
        )
        if info.task_id != request.task_id:
            raise ValueError("Unexpected inspection identity")
        result = {
            "task_id": info.task_id,
            "state": info.task_state,
            "nodes": [n.model_dump(mode="json", exclude={"error"}) for n in info.nodes],
        }
        if request.training_node_id is not None:
            result["trainer_summary"] = _trainer_stats(info.log or "")
            if not result["trainer_summary"]:
                result["timing_note"] = (
                    "No trainer summary in the available log tail. Report it as "
                    "unavailable. Do not infer runtime from the platform interval."
                )
        elif info.nodes and info.task_state == "succeeded":
            result["timing_hint"] = (
                "For trainer timing, repeat inspect_workflow_task with "
                "training_node_id set to the training node ID or code. "
                "Use trainer_summary, not a separate terminal or W&B probe."
            )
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
