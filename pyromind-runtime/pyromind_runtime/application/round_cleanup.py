"""Round ownership and dependency checks, shared by preview and execution."""

from __future__ import annotations

from pathlib import PurePosixPath
from uuid import UUID

from pyromind_runtime.application.conversation_storage_cleanup import (
    _is_shared_root,
    _path_overlaps,
    _verified_platform_outputs,
)
from pyromind_runtime.application.conversation_storage_inventory import _input_paths
from pyromind_runtime.application.development_lineage import _dev_root
from pyromind_runtime.domain.cleanup import CleanupScope
from pyromind_runtime.domain.preparation import (
    PreparationState,
    ProjectPlanRevision,
    deferred_training,
)
from pyromind_runtime.domain.snapshot import ConversationSnapshot
from pyromind_runtime.domain.storage_paths import (
    StoragePathError,
    is_adopted_model_path,
    to_storage_api_path,
)
from pyromind_runtime.domain.versions import fingerprint
from pyromind_runtime.ports.versions import VersionStore


def _rounds(state: PreparationState) -> list[list[ProjectPlanRevision]]:
    if state.phase != "active" or not state.plan or not state.entry_task:
        raise ValueError("请先处理待确认计划，再删除研发轮次。")
    revisions = (
        *state.plan_history,
        ProjectPlanRevision(
            plan_sequence=state.active_sequence,
            plan=state.plan,
            entry_task=state.entry_task,
            plan_extensions=state.plan_extensions,
        ),
    )
    groups: list[list[ProjectPlanRevision]] = []
    for revision in revisions:
        prior = groups[-1][-1] if groups else None
        if not prior or not (
            prior.replaced_in_round or deferred_training(prior.plan, revision.plan)
        ):
            groups.append([])
        groups[-1].append(revision)
    return groups


def remove_plan(
    state: PreparationState, sequence: int
) -> tuple[PreparationState, set[int]]:
    groups = _rounds(state)
    group = next((g for g in groups if g[-1].plan_sequence == sequence), None)
    if not group:
        raise ValueError("轮次不存在或已发生变化。")
    number = 0
    for revisions in groups:
        number += 1
        while number in state.deleted_rounds:
            number += 1
        if revisions is group:
            break
        number += sum(
            any(
                s.kind == "train" and s.id in ext.added_stage_ids
                for s in revisions[-1].plan.stages
            )
            for ext in revisions[-1].plan_extensions
        )
    if any(
        s.kind == "train" and s.id in ext.added_stage_ids
        for r in group
        for ext in r.plan_extensions
        for s in r.plan.stages
    ):
        raise ValueError("旧计划包含多个共用版本的训练轮次，无法安全拆分。")
    sequences = {r.plan_sequence for r in group}
    history = [r for r in state.plan_history if r.plan_sequence not in sequences]
    deleted = tuple(sorted((*state.deleted_rounds, number)))
    if sequence == state.active_sequence:
        if not history:
            return PreparationState(
                revision=state.revision + 1, deleted_rounds=deleted
            ), sequences
        prior = history.pop()
        state = state.model_copy(
            update={
                "plan": prior.plan,
                "entry_task": prior.entry_task,
                "training_method": prior.training_method,
                "baseline": prior.baseline,
                "route_evidence": prior.route_evidence,
                "approved_reward": prior.reward_bundle,
                "reward_approval_id": prior.reward_bundle.approval_id
                if prior.reward_bundle
                else None,
                "reward_review": None,
                "iteration_reward_review": None,
                "iteration_reward": None,
                "next_reward_approval_id": None,
                "active_plan_sequence": None,
                "case_review": None,
                "training_data_checks": prior.training_data_checks,
                "plan_extensions": prior.plan_extensions,
                "plan_extension_version": prior.plan_extension_version,
                "restored_sequence": prior.plan_sequence,
            }
        )
    return state.model_copy(
        update={
            "revision": state.revision + 1,
            "restored_sequence": state.active_sequence,
            "plan_history": tuple(history),
            "deleted_rounds": deleted,
        }
    ), sequences


def _path(raw: str) -> str | None:
    try:
        return to_storage_api_path(raw)
    except StoragePathError:
        return None


def round_scope(
    scope: CleanupScope,
    snapshot: ConversationSnapshot,
    state: PreparationState,
    sequences: set[int],
    versions: VersionStore | None,
    owner: str,
) -> tuple[CleanupScope, set[str], set[str]]:
    owned = set(scope.owned)
    unknown = set(scope.unknown)
    protected = set(scope.protected)
    if state.plan and state.active_sequence in sequences:
        protected.update(_input_paths(state.plan))
    for revision in state.plan_history:
        if revision.plan_sequence in sequences:
            protected.update(_input_paths(revision.plan))
    blocked = scope.blocked
    verified = _verified_platform_outputs(snapshot)
    root = PurePosixPath("/.pyromind-agent", snapshot.conversation_id)
    tasks: set[str] = set()
    others: set[str] = set()
    selected = set()
    for run in snapshot.experiment_executions or ():
        belongs = run.plan_sequence in sequences and run.project_id == state.project_id
        ids = set(run.platform_task_ids)
        if run.platform_task_id:
            ids.add(run.platform_task_id)
        if belongs:
            selected.add((run.plan_sequence, run.run_id))
            tasks.update(ids)
            if run.stage_id:
                for pid in scope.projects:
                    if run.project_id in (pid, UUID(pid).hex):
                        archive = _dev_root(run.stage_id, run.plan_sequence, run.run_id)
                        owned.add(f"/.pyromind-agent/projects/{UUID(pid)}/{archive}")
            if run.state in (
                "running",
                "queued",
                "pending",
                "waiting",
                "waiting_external",
                "submitted",
            ) or run.report_state in ("running", "queued"):
                blocked = "该轮还有正在执行或排队的任务。"
        else:
            others.update(ids)
        for raw in (
            *run.execution_outputs.values(),
            *run.delivery_outputs.values(),
            run.report_uri,
        ):
            if not raw or not (path := _path(raw)):
                continue
            if not belongs:
                protected.add(path)
            elif (path in verified and not path.startswith("/.pyromind-agent/")) or (
                root in PurePosixPath(path).parents
                and len(PurePosixPath(path).parts) > len(root.parts) + 1
                and path != str(root / "public_data/workflowPLAN.json")
            ):
                owned.add(path)
            else:
                unknown.add(path)
    if tasks & others:
        blocked = "存在跨轮次共享的执行任务，请保留该轮。"
    jobs = {
        j.job_id
        for j in snapshot.stage_analyses
        if j.plan_sequence in sequences and j.project_id == state.project_id
    }
    version_ids = set()
    if versions and (project := versions.project(snapshot.conversation_id, owner)):
        artifacts = versions.list_versions(project.id)
        producers = {r.id: r.source.task_id for r in versions.list_runs(project.id)}
        for v in artifacts:
            binding = v.manifest.summary.get("plan_execution")
            if (
                (v.producer_run_id and producers.get(v.producer_run_id) in tasks)
                or (
                    isinstance(binding, list)
                    and len(binding) == 2
                    and isinstance(binding[0], int)
                    and isinstance(binding[1], str)
                    and tuple(binding) in selected
                )
                or v.registration_key in {f"stage-analysis:{j}" for j in jobs}
            ):
                version_ids.add(v.id)
        # Retain the complete parent chain of anything still referenced.
        keep = {v.id for v in artifacts} - version_ids
        while True:
            count = len(keep)
            keep.update(
                p.version_id
                for v in artifacts
                if v.id in keep
                for p in v.manifest.parents
            )
            if len(keep) == count:
                break
        for v in artifacts:
            for value in (v.manifest.storage_ref, v.manifest.manifest_ref):
                if value and (p := _path(value)):
                    if v.id not in version_ids:
                        protected.add(p)
                    elif (
                        root in PurePosixPath(p).parents
                        and len(PurePosixPath(p).parts) > len(root.parts) + 1
                    ):
                        owned.add(p)
        version_ids.difference_update(keep)
    # Never split a registered parent, even when one of its children is retained.
    roots = {
        path
        for path in owned
        if not any(str(parent) in owned for parent in PurePosixPath(path).parents)
    }
    scope = scope.model_copy(
        update={
            "owned": tuple(sorted(roots)),
            "unknown": tuple(sorted(unknown)),
            "protected": tuple(sorted(protected)),
            "blocked": blocked,
            "revision": fingerprint(
                [
                    state.revision,
                    snapshot.through_seq,
                    sorted(version_ids),
                    sorted(tasks),
                ]
            ),
        }
    )
    return filtered(scope), version_ids, tasks


def filtered(scope: CleanupScope) -> CleanupScope:
    protected = set(scope.protected)
    owned = set(scope.owned)
    retained = {p for p in owned if _is_shared_root(p) or _path_overlaps(p, protected)}
    delete = owned - retained
    return scope.model_copy(
        update={
            "owned": tuple(sorted(delete)),
            "protected": tuple(
                sorted(retained | {p for p in protected if is_adopted_model_path(p)})
            ),
            "unknown": tuple(sorted(set(scope.unknown) - delete)),
        }
    )
