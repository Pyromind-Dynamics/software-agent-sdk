from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from graphlib import CycleError, TopologicalSorter

from pydantic import ValidationError

from pyromind_common.platform.paths import to_storage_api_path
from pyromind_common.platform.training_data import VERIFIER, TrainingDataSpec
from pyromind_runtime.application.model_evaluation_plan import (
    evaluation_role,
    training_dataset_inputs,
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


_REWARD_REQUIRED = (
    "rubric_rl requires a user-approved Reward bundle. For SFT followed by RL, "
    "set training_method=sft for this round and defer RL to plan.next_steps. "
    "For RL now, complete Reward review before submitting."
)


_METHOD_REQUIRED = (
    "Set top-level training_method alongside plan and entry_task_id. "
    'For an SFT round use "training_method": "sft".'
)


def _requires_training_method(
    policy: PreparationPolicy, plan: ExperimentContext, baseline_run_id: str | None
) -> bool:
    return bool(baseline_run_id) or any(
        stage.enabled
        and not stage.placeholder
        and stage.kind in policy.baseline_required_for
        for stage in plan.stages
    )


def _requires_training_data(method: object, *, revising: bool) -> bool:
    # A voluntary split binding belongs only to the task declaring it.
    return method == "sft" or (method == "rubric_rl" and revising)


_NEXT_METHOD_REQUIRED = (
    "Set top-level training_method for the next Train after SFT. Use rule_rl "
    "for a confirmed deterministic rule, rubric_rl for an approved Reward, "
    "or sft only for another SFT round."
)


def _after_sft(current: PreparationState, plan: ExperimentContext) -> bool:
    # Replacing a pending draft must consult its activated parent too.
    parent = (
        current.plan_history[-1]
        if current.phase == "ready" and current.plan_history
        else current
    )
    return bool(
        parent.training_method == "sft"
        and parent.plan
        and any(
            stage.id == "rl_after_sft"
            and stage.kind == "train"
            and stage.placeholder
            and not stage.enabled
            for stage in parent.plan.stages
        )
        and any(
            stage.kind == "train" and stage.enabled and not stage.placeholder
            for stage in plan.stages
        )
    )


def plan_issues(
    arguments: JsonObject,
    policy: PreparationPolicy,
    current: PreparationState,
    model: type[SetPreparationPlan],
) -> list[dict[str, str]]:
    """Static diagnostics only. No dataset reads, receipt imports or persistence."""
    issues: list[dict[str, str]] = []

    def issue(field: str, code: str, hint: str) -> None:
        issues.append({"field": field, "code": code, "correction": hint})

    try:
        request = model.model_validate(arguments)
    except ValidationError as exc:
        for error in exc.errors(include_input=False, include_context=False):
            field = "".join(
                f"[{key}]" if isinstance(key, int) else "." + key
                for key in error["loc"]
            ).lstrip(".")
            issue(
                field or "plan",
                error["type"],
                "Use an enabled task ID from plan.tasks."
                if field == "entry_task_id"
                else "Check the field type, required values and plan references.",
            )
        # An invalid outer field must not hide independent catalog errors.
        try:
            plan = ExperimentContext.model_validate(arguments.get("plan"))
        except ValidationError:
            return issues
        entry = arguments.get("entry_task_id")
        method = arguments.get("training_method") or current.training_method
        baseline_id = arguments.get("baseline_run_id")
        baseline_run_id = baseline_id if isinstance(baseline_id, str) else None
    else:
        plan = request.plan
        entry = request.entry_task_id
        method = request.training_method or current.training_method
        baseline_run_id = request.baseline_run_id

    if (
        model is SetIterationPlan
        and not arguments.get("training_method")
        and _after_sft(current, plan)
    ):
        issue("training_method", "missing", _NEXT_METHOD_REQUIRED)
    elif not method and _requires_training_method(policy, plan, baseline_run_id):
        issue("training_method", "missing", _METHOD_REQUIRED)

    if (
        model is SetPreparationPlan
        and method == "rubric_rl"
        and not current.approved_reward
    ):
        issue("training_method", "reward_required", _REWARD_REQUIRED)
    if not plan.goal.strip():
        issue("plan.goal", "missing", "Describe the plan goal.")
    if not plan.stages:
        issue("plan.stages", "missing", "Supply the workflow stages.")
    if not plan.tasks:
        issue("plan.tasks", "missing", "Supply the tasks for enabled stages.")
    try:
        group_eval_tasks(plan)
    except ValueError as exc:
        issue("plan.edges", "eval_cycle", str(exc))
    nodes = {n.id: n for n in policy.workflow_nodes}
    stages = {s.id: s for s in plan.stages}
    for i, stage in enumerate(plan.stages):
        node = nodes.get(stage.kind or "")
        if not node:
            issue(
                f"plan.stages[{i}].kind",
                "unknown_stage",
                "Choose a workflow stage from the catalog.",
            )
        elif stage.enabled and not (node.roles if policy.allowed_roles else node.tasks):
            issue(
                f"plan.stages[{i}].enabled",
                "unavailable",
                "Disable this unsupported stage.",
            )
    if entry and not any(task.id == entry for task in plan.tasks):
        issue(
            "entry_task_id", "unknown_entry", "Use an existing task ID from this plan."
        )
    resources = {resource.id for resource in plan.resources if resource.reference}
    if not entry:
        candidates = [
            task.id
            for task in plan.tasks
            if stages[task.stage_id].enabled
            and not stages[task.stage_id].placeholder
            and task.inputs
            and all(item.resource_id in resources for item in task.inputs)
        ]
        if candidates:
            for problem in issues:
                if problem["field"] == "entry_task_id":
                    problem["correction"] = (
                        "Set top-level entry_task_id. Tasks with bound inputs: "
                        + ", ".join(candidates[:5])
                    )
    require_data = _requires_training_data(
        method,
        revising=model is SetIterationPlan
        and arguments.get("revise_current_round") is True,
    )
    for i, task in enumerate(plan.tasks):
        prefix = f"plan.tasks[{i}]"
        stage = stages[task.stage_id]
        node = nodes.get(stage.kind or "")
        if node and task.kind not in {kind.id for kind in node.tasks}:
            allowed = ", ".join(kind.id for kind in node.tasks)
            hint = f"Allowed for {stage.kind}: {allowed}."
            if stage.kind == "train":
                hint += (
                    " Put checkpoint selection in the single Eval stage. "
                    "If RL requires the SFT winner and reward review, "
                    "keep RL in next_steps until ready."
                )
            issue(prefix + ".kind", "unknown_task", hint)
        if task.id == entry:
            if not stage.enabled or stage.placeholder:
                issue(
                    "entry_task_id",
                    "disabled_entry",
                    "Select an enabled, concrete stage.",
                )
            if not task.inputs or any(
                item.resource_id not in resources for item in task.inputs
            ):
                issue(
                    prefix + ".inputs",
                    "unbound_resource",
                    "Bind entry inputs to concrete plan.resources with storage_path "
                    "or model_registry_id.",
                )
        if (
            stage.kind == "train"
            and node
            and any(kind.id == task.kind for kind in node.tasks)
            and stage.enabled
            and not stage.placeholder
            and (require_data or task.training_data is not None)
        ):
            if not task.training_data:
                issue(
                    prefix + ".training_data",
                    "missing",
                    "Provide files, splits and reader fields.",
                )
                continue
            try:
                training_dataset_inputs(plan, task, reviewing=True)
            except ValueError as exc:
                issue(
                    prefix + ".inputs",
                    "training_input_binding",
                    f"{exc} Bind each split once. Example for a train resource: "
                    '{"name":"source_batch","resource_id":"<resource_id>","training_split":"train"}.',
                )
            if method == "rubric_rl":
                try:
                    validate_frozen_validation(plan, task)
                except ValueError:
                    issue(
                        prefix + ".training_data.splits.val",
                        "validation_mismatch",
                        "Bind Train and checkpoint selection to the same reviewed "
                        "validation source.",
                    )
    return issues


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


def require_review_revision(current: PreparationState, expected_revision: int) -> None:
    if current.revision != expected_revision:
        raise PlanConflictError(
            "Review context changed; consider the latest conversation "
            "before submitting a new plan."
        )


def training_init_requirement(
    policy: PreparationPolicy | None, state: PreparationState, cluster: str | None
) -> JsonObject | None:
    """A read-only prerequisite for the first Train plan, never a submission grant."""
    if (
        state.project_id
        or not policy
        or policy.allowed_roles
        or "train" not in policy.baseline_required_for
    ):
        return None
    baseline = state.baseline
    if not baseline:
        # A Studio task may already exist before its receipt is imported.
        status = "unverified"
        action = (
            "No verified Init for training yet. If submitted or uncertain, "
            "reconcile the existing receipt and wait for verification. Never submit "
            "twice. For fresh authorized training with a dataset directory, start "
            "with sdk_local python -m pyromind_common.platform.dataset_scan ROOT "
            "--preview (use that directory as ROOT) while reading "
            "model-evaluation-preparation. For eligible paired pixel-box "
            "predictions use its --stage-box-init audit and staging command. "
            "After model and input selection, complete "
            "Studio Init before drafting Train. For a new prediction-only Init "
            "use stage_prediction_init with a nonempty task_prompt (also with "
            'system_prompt_field) and max_model_len="auto" unless specified.'
        )
    elif baseline.cluster != cluster:
        status = "unavailable"
        action = "Check the current cluster and existing Init before proceeding."
    elif baseline.status == "completed":
        return None
    elif baseline.status == "failed":
        status = "failed"
        action = "Diagnose the failed Init before retrying. Do not submit a duplicate."
    else:
        status = baseline.status
        action = "Resume the existing Init and wait for verification. Do not resubmit."
    return {
        "status": status,
        "next_action": action + " Do not call set_preparation_plan for Train yet. "
        "Omitting baseline_run_id binds a completed Init only.",
    }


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
    baseline = current.baseline
    if _requires_training_method(policy, plan, baseline_run_id):
        if (
            not baseline
            or baseline.status != "completed"
            or (baseline_run_id is not None and baseline_run_id != baseline.run_id)
        ):
            if not baseline:
                next_step = (
                    "No verified Init yet. Use the existing receipt if submitted. "
                    "Otherwise complete the authorized Studio Init first."
                )
            elif baseline.status == "completed":
                next_step = (
                    "Omit baseline_run_id or use its exact verified ID. "
                    "Do not rerun Init."
                )
            elif baseline.status == "failed":
                next_step = "Diagnose the failed Init before retrying."
            else:
                next_step = "Wait for the existing Init. Do not resubmit."
            raise PreparationBaselineRequired(
                "Training requires this conversation's completed preparation baseline. "
                "Check sdk_query(context). " + next_step
            )
        if not method:
            raise ValueError(_METHOD_REQUIRED)
    if (
        managed_eval
        and any(
            s.kind == "train" and s.enabled and not s.placeholder for s in plan.stages
        )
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
        require_review_revision(current, expected_revision)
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
        if not request.training_method and _after_sft(current, request.plan):
            raise ValueError(_NEXT_METHOD_REQUIRED)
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
        history = current.archive_active_plan()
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
        current = current.model_copy(update={"plan_history": history})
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
        if request.reward_approval_id is not None and training_method != "rubric_rl":
            if training_method != "sft" or current.project_id or not managed_eval:
                raise ValueError(
                    "reward_approval_id requires rubric_rl or initial SFT with "
                    "managed checkpoint Eval"
                )
        frozen_reward = training_method == "rubric_rl" or (
            training_method == "sft"
            and current.sft_eval_reward(request.reward_approval_id) is not None
        )
        if managed_eval:
            plan = with_checkpoint_selection(plan, frozen_reward=frozen_reward)
        used = {t.id for revision in current.plan_history for t in revision.plan.tasks}
        if conflicts := sorted(used.intersection(task.id for task in plan.tasks)):
            raise ValueError(
                "use new task IDs for a new iteration. Already used: "
                + ", ".join(conflicts[:16])
                + ". Rename conflicting tasks including Eval and update their "
                "task_id references and entry_task_id. Keep resource bindings."
            )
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
        if (
            isinstance(request, SetIterationPlan)
            and training_method == "sft"
            and stage.kind == "init"
            and task.kind == "bench"
            and not plan.stage_executions.get(stage.id)
        ):
            if frozen_reward:
                raise ValueError("A frozen Reward requires its approved Init")
            if not current.baseline or any(
                to_storage_api_path(inputs[item.name])
                != current.baseline.request.dataset_path
                for item in task.inputs
                if evaluation_role(item) == "dataset"
            ):
                raise ValueError("SFT Init requires the fixed validation dataset")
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
        # A missing approval cannot be fixed by reading any training data.
        if training_method == "rubric_rl" and current.approved_reward is None:
            raise ValueError(_REWARD_REQUIRED)
        training_checks: dict[str, JsonObject] = {}
        checked: dict[str, JsonObject] = {}
        # Iterations must assign fresh task IDs. Match the exact validated
        # training spec within this project, never a task name or modality.
        previous = {
            task.training_data.model_dump_json(): current.training_data_checks[task.id]
            for task in (current.plan.tasks if current.plan else ())
            if task.training_data and task.id in current.training_data_checks
        }
        require_data = _requires_training_data(
            training_method,
            revising=isinstance(request, SetIterationPlan)
            and request.revise_current_round,
        )
        train_stages = {
            s.id
            for s in plan.stages
            if s.kind == "train" and s.enabled and not s.placeholder
        }
        for planned in plan.tasks:
            spec = planned.training_data
            if planned.stage_id not in train_stages or (
                spec is None and not require_data
            ):
                continue
            if spec is None:
                raise ValueError(
                    f"{'SFT' if training_method == 'sft' else 'Train'} task "
                    f"{planned.id} requires training_data: "
                    "files and reader fields"
                )
            if training_method == "rubric_rl":
                validate_frozen_validation(plan, planned)
            if training_dataset_inputs(plan, planned, reviewing=True):
                continue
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
                    result = cached if cached is not None else training_verifier(spec)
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
