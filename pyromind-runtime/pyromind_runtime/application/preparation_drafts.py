"""Versioned authoring inputs. Only a validated plan can cross the review gate."""

from __future__ import annotations

from typing import Any
from uuid import uuid4

from pydantic import ValidationError

from pyromind_runtime.application.experiment_compiler import compile_experiment
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.experiment_plans import PlanConflictError, PlanOwner
from pyromind_runtime.domain.preparation import (
    PreparationBaseline,
    PreparationDraft,
    PreparationPlanInput,
    PreparationPolicy,
    PreparationState,
)
from pyromind_runtime.ports.preparation import PreparationStore


def _merge(original: Any, patch: Any, *, graph: bool, key: str = "") -> Any:
    """Merge objects, addressing graph lists by stable ID instead of position."""
    if not isinstance(patch, dict):
        return patch
    if graph and key in {
        "resources",
        "stages",
        "tasks",
        "inputs",
        "outputs",
    }:
        if original is None:
            original = []
        if not isinstance(original, list):
            raise ValueError(f"Replace invalid {key} with a list")
        field = "name" if key in {"inputs", "outputs"} else "id"
        rows = {
            item[field]: item
            for item in original
            if isinstance(item, dict) and isinstance(item.get(field), str)
        }
        if len(rows) != len(original):
            raise ValueError(f"Ambiguous {key}.{field}; replace the list")
        for identity, change in patch.items():
            if change is None:
                if identity not in rows:
                    raise ValueError(f"Cannot delete unknown {key}.{identity}")
                del rows[identity]
            elif (
                not isinstance(change, dict) or change.get(field, identity) != identity
            ):
                raise ValueError(f"Use a stable {field} for {key}.{identity}")
            else:
                rows[identity] = _merge(
                    rows.get(identity, {field: identity}), change, graph=graph
                )
        return list(rows.values())
    merged = dict(original) if isinstance(original, dict) else {}
    for name, change in patch.items():
        if change is None:
            merged.pop(name, None)
        else:
            merged[name] = _merge(merged.get(name), change, graph=graph, key=name)
    return merged


def draft_info(draft: PreparationDraft) -> JsonObject:
    return {
        "draft_id": draft.draft_id,
        "source": draft.source,
        "entry_task_id": draft.entry_task_id,
    }


def edit_draft(
    store: PreparationStore,
    owner: PlanOwner,
    current: PreparationState,
    cluster: str | None,
    request: PreparationPlanInput,
    *,
    preview: bool = False,
) -> PreparationDraft | None:
    if current.project_id:
        raise ValueError("preparation is already activated")
    if current.baseline and current.baseline.cluster != cluster:
        raise PermissionError("Baseline belongs to another cluster")
    previous = store.get_draft(owner)
    baseline_id = current.baseline.run_id if current.baseline else None
    if previous and previous.cluster != cluster:
        raise PermissionError("Working draft belongs to another cluster")
    if request.draft_id is not None and (
        not previous
        or request.draft_id != previous.draft_id
        or previous.baseline_id != baseline_id
    ):
        raise PlanConflictError("Draft expired or changed; read the latest draft_id")
    if request.action == "read":
        if any(
            item is not None
            for item in (request.patch, request.plan, request.experiment)
        ):
            raise ValueError("read does not accept edits")
        return previous
    if (
        sum(x is not None for x in (request.plan, request.experiment, request.draft_id))
        != 1
    ):
        raise ValueError("Provide one of experiment, plan, or draft_id")
    if request.draft_id:
        assert previous
        source = previous.source
        document = _merge(
            previous.document, request.patch or {}, graph=source == "plan"
        )
        entry = (
            request.entry_task_id
            if "entry_task_id" in request.model_fields_set
            else previous.entry_task_id
        )
    else:
        if request.patch is not None:
            raise ValueError("patch requires draft_id")
        source = "experiment" if request.experiment is not None else "plan"
        document = (
            request.experiment if request.experiment is not None else request.plan
        )
        entry = request.entry_task_id
    assert document is not None
    draft = PreparationDraft(
        draft_id=uuid4().hex,
        cluster=cluster,
        baseline_id=baseline_id,
        source=source,
        document=document,
        entry_task_id=entry,
    )
    if not preview:
        store.stage_draft(
            owner, draft, current.revision, previous.draft_id if previous else None
        )
    return draft


def materialize_draft(
    request: PreparationPlanInput,
    draft: PreparationDraft,
    policy: PreparationPolicy,
    baseline: PreparationBaseline | None,
) -> JsonObject:
    """Only the graph is durable. Evidence and approvals come from this submission."""
    arguments = request.model_dump(
        mode="json",
        exclude_none=True,
        exclude={"plan", "experiment", "patch", "draft_id", "action"},
    )
    plan = draft.document
    entry = draft.entry_task_id
    if draft.source == "experiment":
        plan, entry = compile_experiment(plan, policy, baseline, entry)
    if entry is not None:
        arguments["entry_task_id"] = entry
    return {**arguments, "plan": plan}


def compile_issues(exc: ValueError) -> list[dict[str, str]]:
    if isinstance(exc, ValidationError):
        return [
            {
                "field": ".".join(["experiment", *map(str, item["loc"])]),
                "code": item["type"],
                "correction": item["msg"],
            }
            for item in exc.errors(include_input=False, include_context=False)
        ]
    return [{"field": "experiment", "code": "compile", "correction": str(exc)}]
