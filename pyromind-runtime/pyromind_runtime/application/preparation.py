from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from graphlib import CycleError, TopologicalSorter
from pathlib import PurePosixPath

from pyromind_common.platform.paths import to_storage_api_path
from pyromind_common.platform.training_data import VERIFIER, TrainingDataSpec
from pyromind_runtime.application.model_evaluation_plan import (
    validate_checkpoint_plan,
    validate_evaluation_task_bindings,
    validate_frozen_validation,
    with_checkpoint_selection,
)
from pyromind_runtime.application.plan_execution import dataset_oversampling_policy
from pyromind_runtime.application.preparation_baseline import (
    require_frozen_baseline_score,
)
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.experiment_execution import (
    DelegatedTask,
    DelegateExperimentTask,
)
from pyromind_runtime.domain.experiment_plans import (
    ExperimentContext,
    PlanConflictError,
    PlanEdge,
    PlanOwner,
    WorkflowPlan,
)
from pyromind_runtime.domain.preparation import (
    BaselineScore,
    PreparationBaseline,
    PreparationPolicy,
    PreparationState,
    ProjectPlanRevision,
    SetIterationPlan,
    SetPreparationPlan,
    deferred_training,
)
from pyromind_runtime.domain.reward_bundle import TrainingMethod
from pyromind_runtime.ports.preparation import PreparationStore
from pyromind_runtime.ports.storage import EvaluationStorageUnavailableError


def group_eval_tasks(plan: ExperimentContext) -> ExperimentContext:
    evaluations = [
        stage for stage in plan.stages if stage.kind == "eval" and stage.enabled
    ]
    if len(evaluations) < 2:
        return plan

    ids = {stage.id for stage in evaluations}
    existing_ids = {stage.id for stage in plan.stages}
    eval_id = evaluations[0].id if "eval" in existing_ids - ids else "eval"
    grouped = evaluations[0].model_copy(
        update={
            "id": eval_id,
            "name": "Eval",
            "description": "\n".join(
                dict.fromkeys(
                    stage.description for stage in evaluations if stage.description
                )
            ),
        }
    )
    stage_ids = {
        stage.id: eval_id if stage.id in ids else stage.id for stage in plan.stages
    }
    stages = tuple(
        grouped if stage.id == evaluations[0].id else stage
        for stage in plan.stages
        if stage.id not in ids or stage.id == evaluations[0].id
    )
    tasks = tuple(
        task.model_copy(update={"stage_id": eval_id}) if task.stage_id in ids else task
        for task in plan.tasks
    )
    edges = dict.fromkeys(
        (stage_ids[edge.source], stage_ids[edge.target])
        for edge in plan.edges
        if edge.source not in ids or edge.target not in ids
    )
    stage_executions: dict[str, tuple[str, ...]] = {}
    for stage_id, runs in plan.stage_executions.items():
        target = stage_ids[stage_id]
        stage_executions[target] = tuple(
            dict.fromkeys((*stage_executions.get(target, ()), *runs))
        )

    grouped_plan = plan.model_copy(
        update={
            "stages": stages,
            "tasks": tasks,
            "edges": tuple(
                PlanEdge(source=source, target=target) for source, target in edges
            ),
            "stage_executions": stage_executions,
        }
    )
    try:
        WorkflowPlan(
            name="Preparation",
            goal=plan.goal,
            resources=plan.resources,
            stages=stages,
            tasks=tasks,
            edges=grouped_plan.edges,
        )
    except ValueError as exc:
        raise ValueError(
            "Use one Eval stage and express checkpoint and comparison dependencies "
            "through task inputs without introducing a stage cycle"
        ) from exc
    return grouped_plan


def validate_workflow_catalog(
    policy: PreparationPolicy, plan: ExperimentContext
) -> None:
    nodes = {node.id: node for node in policy.workflow_nodes}
    stages = {stage.id: stage for stage in plan.stages}
    for index, stage in enumerate(plan.stages):
        node = nodes.get(stage.kind or "")
        if node is None:
            raise ValueError(
                f"plan.stages[{index}].kind: choose one of {', '.join(nodes)}"
            )
        if stage.enabled and not (node.roles if policy.allowed_roles else node.tasks):
            raise ValueError("unimplemented catalog nodes must remain disabled")
    for index, task in enumerate(plan.tasks):
        stage = stages[task.stage_id]
        node = nodes[stage.kind or ""]
        allowed = tuple(item.id for item in node.tasks)
        if task.kind not in allowed:
            capabilities = "; ".join(
                f"{item.id}: {item.description}"
                for item in node.tasks
                if item.description
            )
            raise ValueError(
                f"plan.tasks[{index}].kind for stage {task.stage_id!r}: "
                f"allowed task kinds: {', '.join(allowed) or '(none)'}. "
                f"Received {task.kind!r}. "
                + (f"Task capabilities: {capabilities}. " if capabilities else "")
                + "Use the catalog task id for task.kind, separately from "
                "stage.kind; correct the task kind and resubmit the plan."
            )


class PreparationBaselineRequired(ValueError):
    """A training plan does not have this conversation's completed baseline."""


def validate_baseline_route(
    policy: PreparationPolicy,
    current: PreparationState,
    plan: ExperimentContext,
    method: TrainingMethod | None,
    baseline_run_id: str | None,
    *,
    managed_eval: bool = False,
) -> None:
    enabled = {s.kind for s in plan.stages if s.enabled and not s.placeholder}
    baseline = current.baseline
    if enabled.intersection(policy.baseline_required_for) or baseline_run_id:
        if (
            not baseline
            or baseline.status != "completed"
            or (baseline_run_id is not None and baseline_run_id != baseline.run_id)
        ):
            raise PreparationBaselineRequired(
                "Training requires this conversation's completed preparation baseline"
            )
        if not method:
            raise ValueError("Select a training method for the plan")
    if (
        managed_eval
        and "train" in enabled
        and method == "rubric_rl"
        and current.approved_reward
        and baseline
        and baseline.status == "completed"
        and baseline.task_id
        and baseline.predictions_sha256
        and baseline.total_samples
    ):
        require_frozen_baseline_score(baseline, current.approved_reward)


def iteration_dependencies(
    before: ExperimentContext, after: ExperimentContext
) -> JsonObject:
    """Explain equivalent declared inputs. Never authorize output reuse from a plan."""

    def signatures(plan: ExperimentContext) -> dict[str, str]:
        resources = {
            r.id: r.model_dump(mode="json", exclude={"id"}) for r in plan.resources
        }
        stages = {s.id: s.model_dump(mode="json", exclude={"id"}) for s in plan.stages}
        nodes = {task.id: task for task in plan.tasks}
        dependencies = {
            task.id: {item.task_id for item in task.inputs if item.task_id}
            for task in plan.tasks
        }
        for edge in plan.edges:
            parents = {t.id for t in plan.tasks if t.stage_id == edge.source}
            for node in plan.tasks:
                if node.stage_id == edge.target:
                    dependencies[node.id].update(parents)
        accepted: dict[str, str] = {}
        try:
            order = tuple(TopologicalSorter(dependencies).static_order())
        except CycleError:
            return {}
        for key in order:
            node = nodes.get(key)
            if (
                node is None
                or node.stage_id not in stages
                or dependencies[key] - accepted.keys()
            ):
                continue
            if any(
                i.resource_id and i.resource_id not in resources for i in node.inputs
            ):
                continue
            value = [
                plan.goal,
                plan.constraints,
                stages[node.stage_id],
                node.model_dump(mode="json", exclude={"id", "stage_id", "inputs"}),
                [
                    (
                        i.name,
                        i.output_name,
                        i.evaluation_role,
                        resources.get(i.resource_id)
                        if i.resource_id
                        else accepted.get(i.task_id or ""),
                    )
                    for i in node.inputs
                ],
                sorted(accepted[parent] for parent in dependencies[key]),
            ]
            accepted[key] = hashlib.sha256(
                json.dumps(value, sort_keys=True).encode()
            ).hexdigest()
        return accepted

    previous = signatures(before)
    current = signatures(after)
    by_digest: dict[str, list[str]] = {}
    for key, digest in previous.items():
        by_digest.setdefault(digest, []).append(key)
    result: JsonObject = {}
    for task in after.tasks:
        sources = by_digest.get(current.get(task.id, ""), [])
        result[task.id] = (
            {"same_declaration_as": sources[0]}
            if len(sources) == 1
            else {"changed_or_unknown": True}
        )
    return result


def reuse_training_check(
    previous: JsonObject | None,
    spec: TrainingDataSpec,
    digest: Callable[[str], str] | None,
    version: str,
) -> JsonObject | None:
    # Split hashes alone cannot prove that referenced media have not changed.
    if (
        not previous
        or not digest
        or previous.get("verifier_sha256") != version
        or previous.get("unique_images") != 0
        or previous.get("media_sha256") != hashlib.sha256(b"[]").hexdigest()
    ):
        return None
    rows = previous.get("splits")
    if not isinstance(rows, dict) or set(rows) != set(spec.splits):
        return None
    for name, path in spec.splits.items():
        row = rows[name]
        if not isinstance(row, dict) or not row.get("sha256"):
            return None
        try:
            if digest(to_storage_api_path(path)) != row["sha256"]:
                return None
        except (OSError, ValueError, LookupError, EvaluationStorageUnavailableError):
            return None
    return previous.copy()


class Preparations:
    def __init__(self, store: PreparationStore):
        self.store = store

    def refresh_draft(
        self, owner: PlanOwner, *, approving: bool = False
    ) -> PreparationState:
        current = self.store.get(owner)
        if current.project_id or current.plan is None:
            return current
        try:
            plan = group_eval_tasks(current.plan)
        except ValueError:
            if approving:
                raise
            return current
        if plan is current.plan:
            return current
        entry = current.entry_task
        if entry is not None:
            task = next(
                (task for task in plan.tasks if task.id == entry.request_id), None
            )
            if task is not None:
                entry = entry.model_copy(update={"stage_id": task.stage_id})
        try:
            return self.store.save(
                owner,
                current.model_copy(update={"plan": plan, "entry_task": entry}),
                current.revision,
            )
        except PlanConflictError:
            if approving:
                raise
            return self.store.get(owner)

    def set_plan(
        self,
        owner: PlanOwner,
        request: SetPreparationPlan,
        policy: PreparationPolicy,
        expected_revision: int,
        *,
        training_verifier: Callable[[TrainingDataSpec], JsonObject] | None = None,
        require_checkpoint_eval: bool = False,
    ) -> PreparationState:
        current = self.store.get(owner)
        if current.project_id:
            raise ValueError("preparation is already activated")
        if current.revision != expected_revision:
            raise PlanConflictError(
                "Review context changed; consider the latest conversation "
                "before submitting a new plan."
            )
        updated = self._build_plan(
            current,
            request,
            policy,
            training_verifier=training_verifier,
            require_checkpoint_eval=require_checkpoint_eval,
        )
        return self.store.save(owner, updated, expected_revision)

    def set_iteration_plan(
        self,
        owner: PlanOwner,
        request: SetIterationPlan,
        policy: PreparationPolicy,
        expected_revision: int,
        *,
        replaced_waiting_run_id: str | None = None,
        verified_score: BaselineScore | None = None,
        verified_init: PreparationBaseline | None = None,
        training_verifier: Callable[[TrainingDataSpec], JsonObject] | None = None,
        training_digest: Callable[[str], str] | None = None,
        require_checkpoint_eval: bool = False,
    ) -> PreparationState:
        current = self.store.get(owner)
        if not current.project_id or current.plan is None or current.entry_task is None:
            raise ValueError("an iteration requires an activated Project")
        if current.revision != expected_revision:
            raise PlanConflictError("Project plan changed; refresh before continuing")
        if request.new_init:
            if (
                not verified_init
                or verified_score
                or not verified_init.scoring
                or verified_init.status != "completed"
                or verified_init.run_id != request.new_init.run_id
                or verified_init.task_id != request.new_init.task_id
                or verified_init.output_dir
                != to_storage_api_path(request.new_init.output_dir)
                or not current.baseline
                or verified_init.cluster != current.baseline.cluster
                or verified_init.run_id == current.baseline.run_id
            ):
                raise ValueError("Missing verified iteration Init")
        elif verified_init:
            raise ValueError("Unexpected iteration Init")
        if current.phase == "ready" and current.plan_history:
            history = current.plan_history
        else:
            previous = ProjectPlanRevision(
                plan_sequence=current.active_sequence,
                training_data_checks=current.training_data_checks,
                plan=current.plan,
                entry_task=current.entry_task,
                training_method=current.training_method,
                reward_approval_id=current.reward_approval_id,
                baseline_score=current.baseline.scoring if current.baseline else None,
                reward_bundle=current.reward_for_plan(),
                baseline=current.baseline,
                route_evidence=current.route_evidence,
                plan_extension_version=current.plan_extension_version,
                plan_extensions=current.plan_extensions,
            )
            history = (*current.plan_history, previous)
        # Edits of a pending proposal replace the same draft, not its parent.
        history = (
            *history[:-1],
            history[-1].model_copy(
                update={
                    "replaced_in_round": request.revise_current_round,
                    "replaced_waiting_run_id": replaced_waiting_run_id,
                }
            ),
        )
        bundle = current.iteration_bundle(request)
        if bundle:
            if not current.baseline or not current.iteration_draft:
                raise ValueError("Review requires the original Project baseline")
            baseline = verified_init or current.baseline.model_copy(
                update={"scoring": verified_score}
            )
            require_frozen_baseline_score(baseline, bundle)
            current = current.model_copy(
                update={
                    "baseline": baseline,
                    "approved_reward": bundle,
                    "training_method": "rubric_rl",
                }
            )
        elif request.baseline_score or verified_score or verified_init:
            raise ValueError("Unexpected baseline_score without a new iteration Reward")
        if deferred_training(history[-1].plan, request.plan):
            for task in request.plan.tasks:
                if task.kind == "clean_label" and {o.kind for o in task.outputs} == {
                    "config",
                    "report",
                }:
                    raise ValueError(
                        f"{task.id}: keep configuration checks inside Train before "
                        "submission. Reuse verified Dataset exports as resources. "
                        "Only plan clean_label for actual data production."
                    )
        used = {task.id for revision in history for task in revision.plan.tasks}
        if used.intersection(task.id for task in request.plan.tasks):
            raise ValueError("use new task IDs for a new iteration")
        pending = current.iteration_reward_review
        if (
            request.training_method == "rubric_rl"
            and pending is not None
            and not bundle
        ):
            current = current.model_copy(
                update={
                    "approved_reward": pending.approved_reward,
                    "reward_approval_id": (
                        pending.approved_reward.approval_id
                        if pending.approved_reward
                        else None
                    ),
                }
            )
        updated = self._build_plan(
            current,
            request,
            policy,
            training_verifier=training_verifier,
            training_digest=training_digest,
            require_checkpoint_eval=require_checkpoint_eval,
        ).model_copy(
            update={
                "phase": "ready",
                "plan_history": history,
                "iteration_reward_review": None,
                "active_plan_sequence": None,
                "case_review": None,
                "reward_review": None,
                "next_reward_approval_id": None,
            }
        )
        return self.store.save_iteration(owner, updated, expected_revision)

    @staticmethod
    def _build_plan(
        current: PreparationState,
        request: SetPreparationPlan,
        policy: PreparationPolicy,
        *,
        training_verifier: Callable[[TrainingDataSpec], JsonObject] | None = None,
        training_digest: Callable[[str], str] | None = None,
        require_checkpoint_eval: bool = False,
    ) -> PreparationState:
        if not request.plan.goal.strip() or not request.plan.stages:
            raise ValueError("a review plan requires a goal and stages")
        training_method = request.training_method or current.training_method
        plan = request.plan
        validate_workflow_catalog(policy, plan)
        stage_kinds = {stage.id: stage.kind for stage in plan.stages}
        studio_tasks = {
            (node.id, task.id)
            for node in policy.workflow_nodes
            for task in node.tasks
            if task.requires_dataset_studio
        }
        tasks = tuple(
            task.model_copy(
                update={
                    "requires_dataset_studio": (stage_kinds[task.stage_id], task.kind)
                    in studio_tasks
                }
            )
            for task in plan.tasks
        )
        plan = plan.model_copy(update={"tasks": tasks})
        plan = group_eval_tasks(plan)
        validate_evaluation_task_bindings(plan.tasks)
        managed_eval = require_checkpoint_eval and not policy.allowed_roles
        frozen_reward = training_method == "rubric_rl"
        if managed_eval:
            plan = with_checkpoint_selection(plan, frozen_reward=frozen_reward)
        task = next(
            (task for task in plan.tasks if task.id == request.entry_task_id),
            None,
        )
        if task is None:
            raise ValueError("entry_task_id must reference plan.tasks")
        stage = next(stage for stage in plan.stages if stage.id == task.stage_id)
        if not stage.enabled or stage.placeholder:
            raise ValueError("entry task requires an enabled plan stage")
        node = next(node for node in policy.workflow_nodes if node.id == stage.kind)
        if policy.allowed_roles and len(node.roles) != 1:
            raise ValueError("entry stage must select exactly one execution role")
        resources = {resource.id: resource for resource in request.plan.resources}
        missing_inputs = (
            f"Entry task {task.id!r} requires concrete inputs: "
            "set inputs[].resource_id to a plan.resources[].id "
            "with a nonempty storage_path or model_registry_id."
        )
        if not task.inputs:
            raise ValueError(missing_inputs)
        inputs = {}
        for item in task.inputs:
            resource = resources.get(item.resource_id or "")
            if resource is None or not resource.reference:
                raise ValueError(missing_inputs)
            inputs[item.name] = resource.reference
        entry = DelegateExperimentTask(
            role_id=node.roles[0] if node.roles else "main",
            request_id=task.id,
            stage_id=task.stage_id,
            task=DelegatedTask(
                name=task.name,
                instruction=task.description or request.plan.goal,
                inputs=inputs,
                constraints=plan.constraints,
                expected_outputs=tuple(output.name for output in task.outputs),
            ),
        )
        validate_baseline_route(
            policy,
            current,
            plan,
            training_method,
            request.baseline_run_id,
            managed_eval=managed_eval,
        )
        for planned in plan.tasks:
            if (
                planned.grpo_zero_signal_steps is not None
                or planned.validated_workflow_sha256
            ) and (
                stage_kinds.get(planned.stage_id) != "train"
                or training_method != "rubric_rl"
                or planned.training_data is None
            ):
                raise ValueError(
                    "GRPO safeguards require frozen Train with training_data"
                )
            if stage_kinds.get(planned.stage_id) == "dataset":
                dataset_oversampling_policy(plan, planned.id)
        training_checks: dict[str, JsonObject] = {}
        checked: dict[str, JsonObject] = {}
        # Iterations must assign fresh task IDs. Match the exact validated
        # training spec within this project, never a task name or modality.
        previous = {
            task.training_data.model_dump_json(): current.training_data_checks[task.id]
            for task in (current.plan.tasks if current.plan else ())
            if task.training_data and task.id in current.training_data_checks
        }
        if (
            training_method == "sft"
            or any(t.training_data for t in plan.tasks)
            or (
                training_method == "rubric_rl"
                and isinstance(request, SetIterationPlan)
                and request.revise_current_round
            )
        ):
            for planned in plan.tasks:
                stage = next(
                    stage for stage in plan.stages if stage.id == planned.stage_id
                )
                if stage.kind != "train" or not stage.enabled or stage.placeholder:
                    continue
                spec = planned.training_data
                if spec is None:
                    raise ValueError(
                        f"{'SFT' if training_method == 'sft' else 'Train'} task "
                        f"{planned.id} requires training_data: "
                        "files and reader fields"
                    )
                if training_method == "rubric_rl":
                    validate_frozen_validation(plan, planned)
                if any(
                    item.task_id
                    and stage_kinds[
                        next(t.stage_id for t in plan.tasks if t.id == item.task_id)
                    ]
                    == "dataset"
                    for item in planned.inputs
                ):
                    continue
                roots = [
                    PurePosixPath(to_storage_api_path(resource.storage_path))
                    for item in planned.inputs
                    if (resource := resources.get(item.resource_id or ""))
                    and resource.storage_path
                ]
                if not all(
                    any(
                        PurePosixPath(to_storage_api_path(path)).is_relative_to(root)
                        for root in roots
                    )
                    for path in spec.splits.values()
                ):
                    raise ValueError(
                        f"Training files for {planned.id} must belong "
                        "to its input resources"
                    )
                if training_verifier is None:
                    raise ValueError(
                        "Training data reader unavailable in this workspace. "
                        "The files have not been checked. Keep the plan pending."
                    )
                try:
                    key = spec.model_dump_json()
                    if key not in checked:
                        version = hashlib.sha256(VERIFIER.read_bytes()).hexdigest()
                        cached = None
                        if (
                            isinstance(request, SetIterationPlan)
                            and not request.new_init
                            and key in previous
                        ):
                            cached = reuse_training_check(
                                previous[key],
                                spec,
                                training_digest,
                                version,
                            )
                        result = (
                            cached if cached is not None else training_verifier(spec)
                        )
                        checked[key] = (
                            {**result, "verifier_sha256": version}
                            if "media_sha256" in result
                            else result
                        )
                    training_checks[planned.id] = checked[key]
                except EvaluationStorageUnavailableError as exc:
                    raise ValueError(str(exc)) from exc
        if managed_eval:
            validate_checkpoint_plan(
                plan,
                policy,
                baseline_dataset=current.baseline.request.dataset_path
                if current.baseline
                else None,
            )
        if request.reward_approval_id is not None and training_method != "rubric_rl":
            raise ValueError("reward_approval_id requires training_method rubric_rl")
        approval_id = request.reward_approval_id
        if (
            training_method == "rubric_rl"
            and approval_id is None
            and current.approved_reward
        ):
            approval_id = current.approved_reward.approval_id
        updated = current.model_copy(
            update={
                "plan": plan,
                "restored_sequence": None,
                "entry_task": entry,
                "phase": "ready",
                "review_pending": False,
                "training_method": training_method,
                "route_evidence": request.route_evidence,
                "training_data_checks": training_checks,
                "reward_approval_id": approval_id,
            }
        )
        updated.reward_for_plan()
        return updated
