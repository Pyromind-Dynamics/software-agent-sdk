"""Expand an optional, ID-addressed experiment description into the normal plan."""

from __future__ import annotations

from typing import Any

from pydantic import Field

from pyromind_runtime.domain.base import ContractModel
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.experiment_plans import (
    ExperimentContext,
    ExperimentStage,
    ExperimentTask,
    PlanEdge,
    PlanInput,
    PlanOutput,
    PlanResource,
    ResearchHypothesis,
    WorkflowPlan,
)
from pyromind_runtime.domain.preparation import PreparationBaseline, PreparationPolicy
from pyromind_runtime.domain.storage_paths import from_storage_api_path


class Training(ContractModel):
    """Shorthand for existing reader files. General workflows use tasks."""

    dataset: str | dict[str, str]
    fields: dict[str, str]
    model: str = "@baseline"
    validation: str | None = None
    description: str = ""
    selection: str | None = Field(default=None, min_length=1)


class Comparison(ContractModel):
    models: dict[str, str] = Field(min_length=1)
    datasets: dict[str, str] = Field(min_length=1)
    inputs: dict[str, str] = Field(default_factory=dict)
    description: str = ""
    report: str | None = Field(default=None, min_length=1)


class Experiment(ContractModel):
    goal: str = Field(min_length=1)
    constraints: tuple[str, ...] = ()
    hypotheses: tuple[ResearchHypothesis, ...] = ()
    open_questions: tuple[str, ...] = ()
    next_steps: tuple[str, ...] = ()
    resources: dict[str, str | JsonObject] = Field(default_factory=dict)
    stages: dict[str, str] = Field(default_factory=dict)
    tasks: dict[str, JsonObject] = Field(default_factory=dict)
    training: Training | None = None
    evaluations: dict[str, Comparison] = Field(default_factory=dict)


def _expand(spec: Experiment) -> dict[str, dict[str, Any]]:
    tasks: dict[str, dict[str, Any]] = dict(spec.tasks)

    def add(key: str, **task: Any) -> None:
        if key in tasks:
            raise ValueError(f"Duplicate task ID {key}. Rename one of the tasks.")
        tasks[key] = task

    if train := spec.training:
        splits = (
            {"train": train.dataset}
            if isinstance(train.dataset, str)
            else train.dataset
        )
        validation = train.validation or splits.get("val", "@validation")
        add(
            "train",
            kind="train_run",
            stage="train",
            description=train.description,
            inputs={"base_model": train.model, "training_validation": validation},
            outputs={"final_model": "model"},
            training_data={
                "splits": splits,
                "train_fields": train.fields,
            },
        )
        if train.selection:
            add(
                "select",
                kind="model_eval",
                stage="eval",
                description=train.selection,
                inputs={
                    "checkpoint_source": "train.final_model",
                    "eval_dataset": validation,
                },
                outputs={"selected_model": "model", "selection_report": "report"},
            )
    for name, comparison in spec.evaluations.items():
        if {"model", "eval_dataset"} & comparison.inputs.keys():
            raise ValueError(
                f"evaluations.{name}.inputs conflicts with the matrix axes"
            )
        results = {}
        for model, model_ref in comparison.models.items():
            for data, data_ref in comparison.datasets.items():
                key = f"{name}_{model}_{data}"
                add(
                    key,
                    kind="model_eval",
                    stage="eval",
                    description=comparison.description,
                    inputs={
                        "model": model_ref,
                        "eval_dataset": data_ref,
                        **comparison.inputs,
                    },
                    outputs={"evaluation": "evaluation"},
                )
                results[key] = f"{key}.evaluation"
        if comparison.report:
            add(
                name,
                kind="analysis",
                stage="eval",
                description=comparison.report,
                inputs=results,
                outputs={"report": "report"},
            )
    return tasks


def compile_experiment(
    document: JsonObject,
    policy: PreparationPolicy,
    baseline: PreparationBaseline | None,
    entry: str | None = None,
) -> tuple[JsonObject, str]:
    """Resolve references, infer unambiguous stages and derive cross-stage edges."""
    spec = Experiment.model_validate(document)
    catalog = {node.id: node for node in policy.workflow_nodes}
    resources: dict[str, PlanResource] = {}
    stages: dict[str, ExperimentStage] = {}
    tasks: dict[str, ExperimentTask] = {}

    def resource(key: str, raw: str | JsonObject) -> None:
        if isinstance(raw, dict) and raw.get("id", key) != key:
            raise ValueError(f"resources.{key}: conflicting resource ID")
        if isinstance(raw, str):
            field = "storage_path" if raw.startswith("/") else "model_registry_id"
            raw = {field: raw}
        resources[key] = PlanResource.model_validate({"name": key, **raw, "id": key})

    for key, raw in spec.resources.items():
        if key.startswith("@") or "." in key:
            raise ValueError(f"Use a simple resource ID instead of {key!r}")
        resource(key, raw)

    def reference(name: str, ref: Any) -> PlanInput:
        if isinstance(ref, dict):
            return PlanInput.model_validate({**ref, "name": name})
        if not isinstance(ref, str):
            raise ValueError(f"Invalid input reference for {name}")
        if ref in {"@validation", "@baseline"}:
            if baseline is None or baseline.status != "completed":
                raise ValueError(f"{ref} requires a completed preparation baseline")
            source = (
                from_storage_api_path(baseline.request.dataset_path)
                if ref == "@validation"
                else baseline.request.model_path
            )
            if ref not in resources:
                resource(ref, source)
        if ref in resources:
            return PlanInput(name=name, resource_id=ref)
        task, sep, output = ref.partition(".")
        if not sep:
            raise ValueError(f"Unknown resource {ref!r} for {name}")
        return PlanInput(name=name, task_id=task, output_name=output)

    def stage(key: str, kind: str) -> None:
        if kind not in catalog:
            raise ValueError(f"Unknown stage {kind!r}. Available: {', '.join(catalog)}")
        stages[key] = ExperimentStage(id=key, kind=kind, name=catalog[kind].name)

    for key, kind in spec.stages.items():
        stage(key, kind)
    for key, raw in _expand(spec).items():
        if "." in key:
            raise ValueError(f"Use a simple task ID instead of {key!r}")
        fields = raw.copy()
        kind = fields.get("kind")
        if fields.get("id", key) != key:
            raise ValueError(f"tasks.{key}: conflicting task ID")
        target = fields.pop("stage", fields.get("stage_id"))
        if fields.get("stage_id", target) != target:
            raise ValueError(f"tasks.{key}: conflicting stage ID")
        if target is None:
            choices = [
                node.id
                for node in catalog.values()
                if any(t.id == kind for t in node.tasks)
            ]
            if len(choices) != 1:
                raise ValueError(
                    f"tasks.{key}: specify stage for {kind!r}. Candidates: {choices}"
                )
            matches = [s.id for s in stages.values() if s.kind == choices[0]]
            if len(matches) > 1:
                raise ValueError(f"tasks.{key}: specify stage from {matches}")
            target = matches[0] if matches else choices[0]
        if not isinstance(target, str):
            raise ValueError(f"tasks.{key}.stage must be a stage ID")
        if target not in stages:
            stage(target, target)
        stage_kind = stages[target].kind
        if not stage_kind or not any(t.id == kind for t in catalog[stage_kind].tasks):
            raise ValueError(f"tasks.{key}.kind {kind!r} is not enabled for {target}")
        inputs = fields.pop("inputs", {})
        outputs = fields.pop("outputs", {})
        if not isinstance(inputs, dict) or not isinstance(outputs, dict):
            raise ValueError(f"tasks.{key}: inputs and outputs must be named mappings")
        bound = {name: reference(name, ref) for name, ref in inputs.items()}
        if kind == "model_eval":
            for name, role in (
                ("model", "model"),
                ("checkpoint_source", "model"),
                ("eval_dataset", "dataset"),
            ):
                if name in bound:
                    bound[name] = bound[name].model_copy(
                        update={"evaluation_role": role}
                    )
        reader = fields.get("training_data")
        if isinstance(reader, dict) and isinstance(reader.get("splits"), dict):
            paths = {}
            for split, value in reader["splits"].items():
                name = "training_validation" if split == "val" else split
                link = reference(name, value)
                if (
                    not link.resource_id
                    or link.resource_id not in resources
                    or not (path := resources[link.resource_id].storage_path)
                ):
                    raise ValueError(
                        f"tasks.{key}.training_data.splits.{split} needs a file"
                    )
                if name in bound and bound[name].resource_id != link.resource_id:
                    raise ValueError(f"tasks.{key}: conflicting {name} binding")
                bound[name] = link.model_copy(update={"training_split": split})
                paths[split] = path
            fields["training_data"] = {**reader, "splits": paths}
        declared = [
            PlanOutput.model_validate(
                {**(ref if isinstance(ref, dict) else {"kind": ref}), "name": name}
            )
            for name, ref in outputs.items()
        ]
        tasks[key] = ExperimentTask.model_validate(
            {
                "name": key,
                **fields,
                "id": key,
                "stage_id": target,
                "inputs": list(bound.values()),
                "outputs": declared,
            }
        )

    links: dict[tuple[str, str], None] = {}
    for task in tasks.values():
        for item in task.inputs:
            if item.task_id:
                upstream = tasks.get(item.task_id)
                if not upstream or not any(
                    o.name == item.output_name for o in upstream.outputs
                ):
                    raise ValueError(
                        f"tasks.{task.id}.inputs.{item.name}: unknown output "
                        f"{item.task_id}.{item.output_name}"
                    )
                if upstream.stage_id != task.stage_id:
                    links[upstream.stage_id, task.stage_id] = None
    graph = WorkflowPlan(
        name="Preparation",
        goal=spec.goal,
        resources=tuple(resources.values()),
        stages=tuple(stages.values()),
        tasks=tuple(tasks.values()),
        edges=tuple(PlanEdge(source=a, target=b) for a, b in links),
    )
    concrete = {key for key, resource in resources.items() if resource.reference}
    incoming = {edge.target for edge in graph.edges}
    candidates = [
        task.id
        for task in graph.tasks
        if task.inputs
        and all(i.resource_id in concrete for i in task.inputs)
        and task.stage_id not in incoming
    ]
    if entry is None:
        if len(candidates) != 1:
            raise ValueError(f"Specify entry_task_id. Eligible tasks: {candidates}")
        entry = candidates[0]
    if entry not in candidates:
        raise ValueError(f"Invalid entry_task_id. Eligible tasks: {candidates}")
    plan = ExperimentContext(
        goal=graph.goal,
        constraints=spec.constraints,
        next_steps=spec.next_steps,
        hypotheses=spec.hypotheses,
        open_questions=spec.open_questions,
        resources=graph.resources,
        stages=graph.stages,
        tasks=graph.tasks,
        edges=graph.edges,
    )
    return plan.model_dump(mode="json", exclude_defaults=True), entry
