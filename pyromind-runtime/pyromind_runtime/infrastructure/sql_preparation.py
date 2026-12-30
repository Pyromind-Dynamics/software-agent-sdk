from __future__ import annotations

import json
from uuid import uuid4

import sqlalchemy as sa
from sqlalchemy.engine import Engine

from pyromind_runtime.domain.experiment_plans import (
    PLAN_DOCUMENT_MAX_BYTES,
    PLAN_DOCUMENT_MAX_MIB,
    ExperimentContext,
    PlanConflictError,
    PlanOwner,
)
from pyromind_runtime.domain.persisted_payload import validate_persisted_payload
from pyromind_runtime.domain.preparation import (
    IterationReward,
    IterationRewardReview,
    PreparationBaseline,
    PreparationState,
    ProjectIdentity,
    ProjectView,
)
from pyromind_runtime.domain.reward_bundle import RewardBundle
from pyromind_runtime.infrastructure.sql_database import (
    configure_engine,
    insert_if_absent,
    write_transaction,
)
from pyromind_runtime.infrastructure.sql_project_store import (
    metadata,
    owner_key,
    projects,
)


preparations = sa.Table(
    "experiment_preparations",
    metadata,
    sa.Column("owner_key", sa.String(64), primary_key=True),
    sa.Column("revision", sa.Integer, nullable=False),
    sa.Column("document", sa.JSON, nullable=False),
    sa.Column("project_id", sa.String(64)),
    sa.Column("last_message_id", sa.String(128)),
)


def _checked_document(view: PreparationState) -> dict:
    payload = view.model_dump(mode="json")
    validate_persisted_payload(payload, path="")
    if len(json.dumps(payload, ensure_ascii=True)) > PLAN_DOCUMENT_MAX_BYTES:
        raise ValueError(f"preparation exceeds {PLAN_DOCUMENT_MAX_MIB} MiB")
    return payload


class SQLPreparationStore:
    def __init__(self, engine: Engine):
        self.engine = configure_engine(engine)

    def missing_conversation_ids(self, owners: list[PlanOwner]) -> set[str]:
        by_key = {owner_key(owner): owner.conversation_id for owner in owners}
        with self.engine.connect() as conn:
            keys = preparations.c.owner_key
            present = conn.scalars(sa.select(keys).where(keys.in_(list(by_key))))
            return {by_key[key] for key in by_key.keys() - set(present)}

    def initialize(self, owner: PlanOwner) -> None:
        view = PreparationState()
        with write_transaction(self.engine) as conn:
            insert_if_absent(
                conn,
                preparations,
                {
                    "owner_key": owner_key(owner),
                    "revision": 0,
                    "document": view.model_dump(mode="json"),
                },
                "owner_key",
            )

    def _ensure_identity(self, conn, owner: PlanOwner, cluster: str | None):
        key = owner_key(owner)
        query = sa.select(projects).where(projects.c.owner_key == key).with_for_update()
        row = conn.execute(query).mappings().first()
        if row is None:
            conn.execute(
                projects.insert().values(
                    project_id=uuid4().hex,
                    owner_key=key,
                    user_id=owner.user_id,
                    conversation_id=owner.conversation_id,
                    profile_id=owner.profile_id,
                    cluster=cluster,
                )
            )
        elif row["cluster"] or not cluster:
            return row
        else:
            conn.execute(
                projects.update()
                .where(projects.c.owner_key == key)
                .values(cluster=cluster)
            )
        return conn.execute(query).mappings().one()

    def ensure_identity(self, owner: PlanOwner, cluster: str | None) -> ProjectIdentity:
        with write_transaction(self.engine) as conn:
            self._row(conn, owner)
            row = self._ensure_identity(conn, owner, cluster)
            return ProjectIdentity(
                project_id=row["project_id"], name=row["name"], cluster=row["cluster"]
            )

    def identity(self, owner: PlanOwner) -> ProjectIdentity | None:
        with self.engine.connect() as conn:
            row = (
                conn.execute(
                    sa.select(
                        projects.c.project_id, projects.c.name, projects.c.cluster
                    ).where(projects.c.owner_key == owner_key(owner))
                )
                .mappings()
                .first()
            )
            return ProjectIdentity.model_validate(dict(row)) if row else None

    def set_name(
        self, owner: PlanOwner, name: str, *, expected: str | None = None
    ) -> bool:
        validate_persisted_payload(name)
        with write_transaction(self.engine) as conn:
            result = conn.execute(
                projects.update()
                .where(
                    projects.c.owner_key == owner_key(owner),
                    projects.c.name == expected,
                    projects.c.creation_command_id.is_(None),
                )
                .values(name=name)
            )
            return result.rowcount == 1

    @staticmethod
    def _preparation_query(owner: PlanOwner):
        return (
            sa.select(preparations)
            .where(preparations.c.owner_key == owner_key(owner))
            .with_for_update()
        )

    def _row(self, conn, owner):
        row = conn.execute(self._preparation_query(owner)).mappings().first()
        if row is None:
            raise PermissionError("preparation not found")
        return row

    def read_preparation_snapshot(
        self, owner: PlanOwner
    ) -> tuple[PreparationState, ProjectView | None, ProjectIdentity | None]:
        # Keep the locking read on preparation only. A reserved project identity
        # remains visible even before activation or after restarting a plan.
        prep = self._preparation_query(owner).subquery()
        query = sa.select(
            projects,
            prep.c.document,
            (prep.c.project_id == projects.c.project_id).label("bound"),
        ).select_from(
            prep.outerjoin(projects, prep.c.owner_key == projects.c.owner_key)
        )
        with self.engine.connect() as conn:
            row = conn.execute(query).mappings().first()
        if row is None:
            raise PermissionError("preparation not found")
        state = PreparationState.model_validate(row["document"])
        if row["project_id"] is None:
            return state, None, None
        identity = ProjectIdentity(
            project_id=row["project_id"], name=row["name"], cluster=row["cluster"]
        )
        project = (
            self._project(row, state)
            if row["bound"] and row["creation_command_id"]
            else None
        )
        return state, project, identity

    def get(self, owner: PlanOwner) -> PreparationState:
        with self.engine.connect() as conn:
            return PreparationState.model_validate(self._row(conn, owner)["document"])

    def save(
        self, owner: PlanOwner, view: PreparationState, expected_revision: int
    ) -> PreparationState:
        return self._save(owner, view, expected_revision, iteration=False)

    def save_reward_review(
        self, owner: PlanOwner, view: PreparationState, expected_revision: int
    ) -> PreparationState:
        if not view.project_id:
            return self.save(owner, view, expected_revision)
        with write_transaction(self.engine) as conn:
            row = self._row(conn, owner)
            current = PreparationState.model_validate(row["document"])
            if (
                row["revision"] != expected_revision
                or row["project_id"] != view.project_id
                or current.phase != "active"
            ):
                raise PlanConflictError(
                    "Reward review requires the current active Project"
                )
            review = IterationRewardReview(
                baseline=view.baseline,
                case_review=view.case_review,
                reward_review=view.reward_review,
                approved_reward=view.approved_reward,
            )
            updated = current.model_copy(update={"iteration_reward_review": review})
            payload = _checked_document(updated)
            conn.execute(
                preparations.update()
                .where(preparations.c.owner_key == owner_key(owner))
                .values(document=payload)
            )
        return updated

    def save_iteration(
        self, owner: PlanOwner, view: PreparationState, expected_revision: int
    ) -> PreparationState:
        return self._save(owner, view, expected_revision, iteration=True)

    def save_sft_init(
        self, owner: PlanOwner, project: ProjectView, baseline: PreparationBaseline
    ) -> None:
        with write_transaction(self.engine) as conn:
            row = self._row(conn, owner)
            current = PreparationState.model_validate(row["document"])
            if (
                current.phase != "active"
                or row["project_id"] != project.project_id
                or current.plan_sequence != project.plan_sequence
                or project.conversation_id != owner.conversation_id
                or current.plan_extension_version != project.plan_extension_version
            ):
                raise PlanConflictError("Project changed while verifying SFT Init")
            if current.baseline == baseline and project.baseline != baseline:
                return
            if (
                not project.sft_init_task_id
                or current.sft_init_task_id != project.sft_init_task_id
                or not current.baseline
                or current.baseline != project.baseline
                or current.iteration_draft
                or current.iteration_reward_review
            ):
                raise PlanConflictError("SFT Init or Reward review changed")
            if (
                baseline.status != "completed"
                or not baseline.task_id
                or not baseline.predictions_sha256
                or baseline.failed_samples
                or baseline.cluster != current.baseline.cluster
                or baseline.cluster != project.cluster
                or any(
                    old.baseline
                    and (
                        old.baseline.run_id == baseline.run_id
                        or old.baseline.task_id == baseline.task_id
                        or old.baseline.output_dir == baseline.output_dir
                    )
                    for old in current.plan_history
                )
            ):
                raise ValueError("Expected a fresh, verified SFT Init")
            # The active plan's revision identifies all signed task attempts.
            updated = current.model_copy(update={"baseline": baseline})
            conn.execute(
                preparations.update()
                .where(preparations.c.owner_key == owner_key(owner))
                .values(document=_checked_document(updated))
            )

    def restart_preparation(
        self,
        owner: PlanOwner,
        expected_revision: int,
        *,
        cluster: str | None,
        reuse_baseline: bool = False,
    ) -> PreparationState:
        key = owner_key(owner)
        with write_transaction(self.engine) as conn:
            row = self._row(conn, owner)
            if row["revision"] != expected_revision or not row["project_id"]:
                raise PlanConflictError("Project changed; refresh before restarting")
            project_cluster = conn.execute(
                sa.select(projects.c.cluster)
                .where(
                    projects.c.owner_key == key,
                    projects.c.project_id == row["project_id"],
                )
                .with_for_update()
            ).scalar_one()
            if project_cluster != cluster:
                raise PermissionError("Project belongs to another cluster")
            current = PreparationState.model_validate(row["document"])
            if current.phase != "active":
                raise PlanConflictError("Project changed; refresh before restarting")
            baseline = None
            if reuse_baseline:
                if not current.baseline or current.baseline.status != "completed":
                    raise ValueError("A completed baseline is required for reuse")
                if current.baseline.cluster != cluster:
                    raise PermissionError("Baseline belongs to another cluster")
                baseline = current.baseline.model_copy(update={"scoring": None})
            draft = PreparationState(
                revision=expected_revision + 1,
                plan_history=current.archive_active_plan(),
                baseline=baseline,
            )
            conn.execute(
                preparations.update()
                .where(preparations.c.owner_key == key)
                .values(
                    revision=draft.revision,
                    document=_checked_document(draft),
                    project_id=None,
                    last_message_id=None,
                )
            )
            return draft

    def _save(
        self,
        owner: PlanOwner,
        view: PreparationState,
        expected_revision: int,
        *,
        iteration: bool,
    ) -> PreparationState:
        with write_transaction(self.engine) as conn:
            row = self._row(conn, owner)
            if row["revision"] != expected_revision:
                raise PlanConflictError("preparation changed; reread and merge")
            if iteration:
                saved = PreparationState.model_validate(row["document"])
                if (
                    saved.phase == "active"
                    and view.plan_history
                    and saved.baseline != view.plan_history[-1].baseline
                ):
                    raise PlanConflictError("Project baseline changed")
                if saved.iteration_reward != view.iteration_reward:
                    raise PlanConflictError("Project Reward review changed")
                view = view.model_copy(update={"iteration_reward": None})
                if (
                    not row["project_id"]
                    or row["project_id"] != view.project_id
                    or view.phase not in {"active", "ready"}
                ):
                    raise PlanConflictError("iteration must retain its active Project")
            elif row["project_id"]:
                raise PlanConflictError("preparation is already activated")
            payload = _checked_document(
                view.model_copy(update={"revision": expected_revision + 1})
            )
            conn.execute(
                preparations.update()
                .where(preparations.c.owner_key == owner_key(owner))
                .values(revision=expected_revision + 1, document=payload)
            )
        return PreparationState.model_validate(payload)

    def save_iteration_review(
        self, owner: PlanOwner, current: PreparationState, review: IterationReward
    ) -> None:
        # The revision identifies the executing plan. Compare the draft separately
        # so that a review cannot renumber runs or overwrite a concurrent verdict.
        with write_transaction(self.engine) as conn:
            row = self._row(conn, owner)
            saved = PreparationState.model_validate(row["document"])
            if (
                not row["project_id"]
                or row["project_id"] != current.project_id
                or saved.phase != "active"
                or saved.revision != current.revision
                or saved.baseline != current.baseline
                or saved.iteration_reward != current.iteration_reward
            ):
                raise PlanConflictError("Project or Reward review changed")
            updated = saved.model_copy(
                update={"iteration_reward": review, "iteration_reward_review": None}
            )
            payload = _checked_document(updated)
            conn.execute(
                preparations.update()
                .where(preparations.c.owner_key == owner_key(owner))
                .values(document=payload)
            )

    def approve_reward(
        self, owner: PlanOwner, request_id: str, bundle: RewardBundle
    ) -> bool:
        with write_transaction(self.engine) as conn:
            row = self._row(conn, owner)
            view = PreparationState.model_validate(row["document"])
            pending = view.iteration_reward_review
            review = (
                pending.reward_review
                if row["project_id"] and pending
                else view.reward_review
            )
            if (
                review is None
                or review.request_id != request_id
                or review.bundle != bundle
            ):
                return False
            if row["project_id"] and pending is not None:
                if view.phase != "active":
                    return False
                updated = view.model_copy(
                    update={
                        "iteration_reward_review": pending.model_copy(
                            update={"approved_reward": bundle}
                        )
                    }
                )
                conn.execute(
                    preparations.update()
                    .where(preparations.c.owner_key == owner_key(owner))
                    .values(document=updated.model_dump(mode="json"))
                )
                return True
            if row["project_id"]:
                if view.active_plan_sequence is None:
                    return False
                approved = view.next_reward
                changes = {"next_reward_approval_id": bundle.approval_id}
            else:
                approved = view.approved_reward
                changes = {
                    "approved_reward": bundle,
                    "reward_approval_id": bundle.approval_id,
                }
            if approved != bundle:
                updated = view.model_copy(
                    update={**changes, "revision": view.revision + 1}
                )
                conn.execute(
                    preparations.update()
                    .where(preparations.c.owner_key == owner_key(owner))
                    .values(
                        revision=updated.revision,
                        document=updated.model_dump(mode="json"),
                    )
                )
            return True

    def invalidate(self, owner: PlanOwner, command_id: str) -> int | None:
        with write_transaction(self.engine) as conn:
            row = self._row(conn, owner)
            if row["project_id"]:
                return None
            if row["last_message_id"] == command_id:
                return row["revision"]
            view = PreparationState.model_validate(row["document"])
            view = view.model_copy(
                update={
                    "revision": row["revision"] + 1,
                    "review_pending": True,
                    "phase": "planning" if view.plan else "collecting",
                }
            )
            conn.execute(
                preparations.update()
                .where(preparations.c.owner_key == owner_key(owner))
                .values(
                    revision=view.revision,
                    document=view.model_dump(mode="json"),
                    last_message_id=command_id,
                )
            )
            return view.revision

    def _project(self, row, state: PreparationState) -> ProjectView:
        if state.plan is None:
            raise ValueError("accepted project plan is missing")
        previous = (
            state.plan_history[-1]
            if state.phase == "ready" and state.plan_history
            else None
        )
        active_extensions = (
            previous.plan_extensions if previous is not None else state.plan_extensions
        )
        active_extension_version = (
            previous.plan_extension_version
            if previous is not None
            else state.plan_extension_version
        )
        active_reward = (
            previous.reward_bundle if previous is not None else state.reward_for_plan()
        )
        active_baseline = previous.baseline if previous else state.baseline
        active_route_evidence = (
            previous.route_evidence if previous else state.route_evidence
        )
        history = (
            state.plan_history[:-1] if previous is not None else state.plan_history
        )
        return ProjectView(
            training_method=(previous or state).training_method,
            sft_init_task_id=state.sft_init_task_id,
            plan_extension_version=active_extension_version,
            plan_extensions=active_extensions,
            plan_history=history,
            training_data_checks=(previous or state).training_data_checks,
            superseded_task_ids=tuple(
                dict.fromkeys(
                    task_id
                    for record in active_extensions
                    if record.approved
                    for task_id in record.supersedes_task_ids
                )
            ),
            project_id=row["project_id"],
            name=row["name"],
            conversation_id=row["conversation_id"],
            cluster=row["cluster"],
            plan_sequence=previous.plan_sequence if previous else state.active_sequence,
            deleted_rounds=state.deleted_rounds,
            plan=previous.plan if previous else state.plan,
            creation_command_id=row["creation_command_id"],
            baseline=active_baseline,
            route_evidence=active_route_evidence,
            reward_bundle=active_reward,
        )

    def project(self, owner: PlanOwner) -> ProjectView | None:
        with self.engine.connect() as conn:
            row = (
                conn.execute(
                    sa.select(projects, preparations.c.document)
                    .join(
                        preparations, projects.c.owner_key == preparations.c.owner_key
                    )
                    .where(
                        projects.c.owner_key == owner_key(owner),
                        preparations.c.project_id == projects.c.project_id,
                    )
                )
                .mappings()
                .first()
            )
            return (
                self._project(row, PreparationState.model_validate(row["document"]))
                if row and row["creation_command_id"]
                else None
            )

    def storage_reference_plans(
        self, owner: PlanOwner
    ) -> tuple[ExperimentContext | None, tuple[ExperimentContext, ...]]:
        with self.engine.connect() as conn:
            rows = conn.execute(
                sa.select(projects.c.owner_key, preparations.c.document)
                .join(projects, projects.c.owner_key == preparations.c.owner_key)
                .where(projects.c.user_id == owner.user_id)
            )
            key = owner_key(owner)
            current = None
            others = []
            for recorded_key, document in rows:
                state = PreparationState.model_validate(document)
                plan = state.plan
                if recorded_key != key:
                    others.extend(r.plan for r in state.plan_history)
                if recorded_key == key:
                    current = plan
                elif plan is not None:
                    others.append(plan)
            return current, tuple(others)

    def cleanup_plan(
        self,
        owner: PlanOwner,
        *,
        expected_revision: int | None = None,
        remaining: PreparationState | None = None,
    ) -> None:
        with write_transaction(self.engine) as conn:
            key = owner_key(owner)
            if remaining is None:
                conn.execute(
                    preparations.delete().where(preparations.c.owner_key == key)
                )
                conn.execute(projects.delete().where(projects.c.owner_key == key))
                return
            row = self._row(conn, owner)
            if row["revision"] != expected_revision:
                raise PlanConflictError("计划已更新，请重新预览。")
            payload = remaining.model_dump(mode="json")
            validate_persisted_payload(payload)
            conn.execute(
                preparations.update()
                .where(preparations.c.owner_key == key)
                .values(
                    revision=remaining.revision,
                    document=payload,
                    project_id=remaining.project_id,
                )
            )
            if remaining.plan is None:
                conn.execute(
                    projects.update()
                    .where(projects.c.owner_key == key)
                    .values(creation_command_id=None, workflow_plan_path=None)
                )

    def approve_project_extension(
        self, owner: PlanOwner, expected_version: int
    ) -> PreparationState:
        with write_transaction(self.engine) as conn:
            row = self._row(conn, owner)
            current = PreparationState.model_validate(row["document"])
            if (
                not row["project_id"]
                or current.plan_extension_version != expected_version
            ):
                raise PlanConflictError(
                    "project plan changed; refresh before confirming"
                )
            updated = current.model_copy(
                update={
                    "plan_extensions": tuple(
                        record.model_copy(update={"approved": True})
                        for record in current.plan_extensions
                    )
                }
            )
            conn.execute(
                preparations.update()
                .where(preparations.c.owner_key == owner_key(owner))
                .values(document=updated.model_dump(mode="json"))
            )
            return updated

    def activate(
        self,
        owner: PlanOwner,
        expected_revision: int,
        command_id: str,
        *,
        cluster: str | None = None,
    ) -> ProjectView:
        with write_transaction(self.engine) as conn:
            row = self._row(conn, owner)
            view = PreparationState.model_validate(row["document"])
            if row["project_id"]:
                if view.phase == "ready" and view.plan_history:
                    if row["revision"] != expected_revision:
                        raise PlanConflictError(
                            "iteration changed; refresh before confirming"
                        )
                    if view.review_pending or view.entry_task is None:
                        raise ValueError("iteration is not ready")
                    identity = (
                        conn.execute(
                            sa.select(projects).where(
                                projects.c.project_id == row["project_id"]
                            )
                        )
                        .mappings()
                        .one()
                    )
                    if identity["cluster"] != cluster:
                        raise PermissionError("Project belongs to another cluster")
                    view = view.model_copy(
                        update={
                            "phase": "active",
                            "plan_extensions": (),
                            "plan_extension_version": 0,
                        }
                    )
                    conn.execute(
                        preparations.update()
                        .where(preparations.c.owner_key == owner_key(owner))
                        .values(document=view.model_dump(mode="json"))
                    )
                return self._project(
                    conn.execute(
                        sa.select(projects).where(
                            projects.c.project_id == row["project_id"]
                        )
                    )
                    .mappings()
                    .one(),
                    view,
                )
            if row["revision"] != expected_revision:
                raise PlanConflictError("preparation changed; refresh the current plan")
            if (
                view.phase != "ready"
                or view.review_pending
                or view.plan is None
                or view.entry_task is None
            ):
                raise ValueError("preparation is not ready")
            if view.baseline and view.baseline.cluster != cluster:
                raise PermissionError("Baseline belongs to another cluster")
            reward_bundle = view.reward_for_plan()
            if reward_bundle and reward_bundle.cluster != cluster:
                raise PermissionError("Reward bundle was approved in another cluster")
            identity_row = self._ensure_identity(conn, owner, cluster)
            if identity_row["cluster"] != cluster:
                raise PermissionError("Project belongs to another cluster")
            identity = identity_row["project_id"]
            creation_command_id = identity_row["creation_command_id"] or command_id
            conn.execute(
                projects.update()
                .where(projects.c.project_id == identity)
                .values(
                    creation_command_id=creation_command_id,
                    workflow_plan_path="public_data/workflowPLAN.json",
                )
            )
            activated = view.model_copy(
                update={"phase": "active", "project_id": identity}
            )
            conn.execute(
                preparations.update()
                .where(preparations.c.owner_key == owner_key(owner))
                .values(project_id=identity, document=activated.model_dump(mode="json"))
            )
            return ProjectView(
                training_method=activated.training_method,
                sft_init_task_id=activated.sft_init_task_id,
                plan_history=view.plan_history,
                training_data_checks=view.training_data_checks,
                plan_extension_version=view.plan_extension_version,
                plan_extensions=view.plan_extensions,
                superseded_task_ids=tuple(
                    dict.fromkeys(
                        task_id
                        for record in view.plan_extensions
                        if record.approved
                        for task_id in record.supersedes_task_ids
                    )
                ),
                project_id=identity,
                name=identity_row["name"],
                conversation_id=owner.conversation_id,
                cluster=cluster,
                plan_sequence=expected_revision,
                deleted_rounds=view.deleted_rounds,
                plan=view.plan,
                creation_command_id=creation_command_id,
                baseline=view.baseline,
                route_evidence=view.route_evidence,
                reward_bundle=reward_bundle,
            )
