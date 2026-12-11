from __future__ import annotations

from uuid import UUID, uuid4

from pyromind_runtime.domain.base import utc_now
from pyromind_runtime.domain.echomind_deployments import (
    TERMINAL_DEPLOYMENT_STATUSES,
    DeploymentCleanupDiscovery,
    DeploymentConflictError,
    DeploymentRecord,
    DeploymentRequest,
    DeploymentStatus,
    DeploymentTarget,
)
from pyromind_runtime.ports.echomind_deployments import (
    DeploymentProvider,
    DeploymentStore,
)


_STARTUP_TIMEOUT_SECONDS = 1800


class ManualDeploymentService:
    def __init__(self, store: DeploymentStore, provider: DeploymentProvider) -> None:
        self.store = store
        self.provider = provider

    def list(self, project_id: str) -> list[DeploymentRecord]:
        self.provider.authorize(project_id)
        return self.store.list(project_id)

    def start(self, project_id: str, request: DeploymentRequest) -> DeploymentRecord:
        self.provider.authorize(project_id)
        project_id = str(UUID(project_id))
        with self.store.lease(project_id):
            records = self.store.list(project_id)
            for existing in records:
                if existing.request.request_id == request.request_id:
                    if existing.request != request:
                        raise DeploymentConflictError(
                            "Request ID already belongs to another deployment"
                        )
                    return existing
            if any(r.status not in TERMINAL_DEPLOYMENT_STATUSES for r in records):
                raise DeploymentConflictError("Another deployment is still in progress")
            self.provider.require_paired_cutover()
            previous = self.provider.current()
            if previous.tracer_resource_id is None:
                raise DeploymentConflictError(
                    "No current Tracer to preserve until cutover"
                )
            candidate_id = request.candidate_id
            if request.rollback_deployment_id:
                selected = next(
                    (
                        r
                        for r in records
                        if r.deployment_id == request.rollback_deployment_id
                    ),
                    None,
                )
                if selected is None or selected.status != "succeeded":
                    raise ValueError("Only a successful deployment can be rolled back")
                if selected.target is None or not self._same_stack(
                    selected.target, previous
                ):
                    raise DeploymentConflictError(
                        "Rollback must refer to the current deployment"
                    )
                model_uri = selected.previous.model_uri
                candidate_id = next(
                    (
                        item.candidate_id
                        for item in reversed(records)
                        if item.status == "succeeded"
                        and item.target is not None
                        and self._same_stack(item.target, selected.previous)
                        and item.candidate_id is not None
                    ),
                    None,
                )
            else:
                assert request.candidate_id is not None
                candidate = self.provider.candidate(request.candidate_id)
                model_uri = candidate.model_uri
            if model_uri == previous.model_uri:
                raise DeploymentConflictError("The selected model is already serving")
            record = DeploymentRecord(
                deployment_id=uuid4().hex,
                project_id=project_id,
                request=request,
                candidate_id=candidate_id,
                model_uri=model_uri,
                previous=previous,
                status="submitting",
                mode="paired",
            )
            self.store.save(record)
            return self._advance_checked(record)

    def advance(self, project_id: str, deployment_id: str) -> DeploymentRecord:
        self.provider.authorize(project_id)
        record = self._load(project_id, deployment_id)
        if record.status in TERMINAL_DEPLOYMENT_STATUSES:
            if record.cleanup_status != "pending":
                return record
            with self.store.cleanup_lease(project_id):
                return self._cleanup(self._load(project_id, deployment_id))
        with self.store.lease(project_id):
            record = self._load(project_id, deployment_id)
            if record.status in TERMINAL_DEPLOYMENT_STATUSES:
                return record
            return self._advance_checked(record)

    def _load(self, project_id: str, deployment_id: str) -> DeploymentRecord:
        record = next(
            (
                r
                for r in self.store.list(project_id)
                if r.deployment_id == deployment_id
            ),
            None,
        )
        if record is None:
            raise FileNotFoundError("Deployment not found")
        return record

    def _advance_checked(self, record: DeploymentRecord) -> DeploymentRecord:
        try:
            if record.mode == "paired":
                return self._advance_paired(record)
            return self._advance_legacy(record)
        except Exception:
            if record.status in {"switching", "verifying"}:
                return self._save(
                    record,
                    "rolling_back",
                    error="Switch failed; restoring previous serving model.",
                )
            if record.status in {"rolling_back", "rollback_verifying"}:
                return self._save(
                    record,
                    record.status,
                    error="Previous routing unverified; recovery will retry.",
                )
            current = self._load(record.project_id, record.deployment_id)
            if current.status in TERMINAL_DEPLOYMENT_STATUSES:
                return current
            current = self._expire_unknown_submission(current)
            if current.status == "failed":
                return current
            return self._save(
                current,
                current.status,
                error="Platform unavailable; retrying without duplicate jobs.",
            )

    def _advance_paired(self, record: DeploymentRecord) -> DeploymentRecord:
        record = self._expire_unknown_submission(record)
        if record.status == "failed":
            return record
        if record.status in {"submitting", "submission_unknown"}:
            return self._submit_inference(record)
        assert record.target is not None
        if record.status == "waiting_inference":
            if self._expired(record, _STARTUP_TIMEOUT_SECONDS):
                return self._save(
                    record, "failed", error="Candidate Inference timed out."
                )
            try:
                target = self.provider.ready(record.target)
            except ValueError:
                return self._save(record, "failed", error="Candidate Inference failed.")
            if target is None:
                return record
            return self._save(record, "tracer_submitting", target=target)
        if record.status in {"tracer_submitting", "tracer_submission_unknown"}:
            return self._submit_tracer(record, record.target)

        assert record.status == "waiting_tracer"
        active = self.provider.active_target()
        # The slot can be visible before the matching release has been activated.
        if self._same_stack(record.target, active):
            self.provider.commit(record.target)
            return self._save(record, "succeeded")
        if not self._same_stack(record.previous, active):
            return self._save(
                record, "failed", error="Serving stack changed before cutover."
            )
        if self._expired(record, 300):
            return self._save(record, "failed", error="Candidate Tracer timed out.")
        try:
            ready = self.provider.route_ready(record.target)
        except ValueError:
            return self._save(
                record, "failed", error="Candidate Tracer failed verification."
            )
        if not ready:
            return record
        try:
            self.provider.commit(record.target)
        except DeploymentConflictError:
            if self._same_stack(record.target, self.provider.active_target()):
                self.provider.commit(record.target)
            else:
                return self._save(
                    record,
                    "failed",
                    error="Candidate cutover requirements were not met.",
                )
        return self._save(record, "succeeded")

    def _submit_inference(self, record: DeploymentRecord) -> DeploymentRecord:
        name = self._name(record)
        try:
            target = self.provider.find(name, record.model_uri)
            if target is None and record.status == "submitting":
                # A restarted worker may reconcile an uncertain create by name.
                record = self._save(
                    record,
                    "submission_unknown",
                    error="Reconciling candidate Inference.",
                )
                target = self.provider.create(name, record.model_uri)
        except ValueError:
            return self._save(
                record, "failed", error="Platform rejected candidate Inference."
            )
        if target is None:
            return self._expire_unknown_submission(record)
        if target.resource_id == record.previous.resource_id:
            return self._save(
                record, "failed", error="Expected a separate candidate Inference."
            )
        return self._save(record, "waiting_inference", target=target)

    def _submit_tracer(
        self, record: DeploymentRecord, target: DeploymentTarget
    ) -> DeploymentRecord:
        name = self._tracer_name(record)
        try:
            tracer_id = self.provider.find_tracer(name, target)
            if tracer_id is None and record.status == "tracer_submitting":
                record = self._save(
                    record,
                    "tracer_submission_unknown",
                    error="Reconciling candidate Tracer.",
                )
                tracer_id = self.provider.create_tracer(name, target)
        except ValueError:
            return self._save(
                record, "failed", error="Platform rejected candidate Tracer."
            )
        if tracer_id is None:
            return self._expire_unknown_submission(record)
        if tracer_id == record.previous.tracer_resource_id:
            return self._save(
                record, "failed", error="Expected a separate candidate Tracer."
            )
        return self._save(
            record,
            "waiting_tracer",
            target=target.model_copy(update={"tracer_resource_id": tracer_id}),
        )

    def _expire_unknown_submission(self, record: DeploymentRecord) -> DeploymentRecord:
        if (
            record.mode != "paired"
            or record.status not in {"submission_unknown", "tracer_submission_unknown"}
            or not self._expired(record, _STARTUP_TIMEOUT_SECONDS)
        ):
            return record
        discovery: DeploymentCleanupDiscovery = (
            "inference" if record.status == "submission_unknown" else "tracer"
        )
        return self._save(
            record,
            "failed",
            error="Candidate submission was unconfirmed at startup timeout.",
            cleanup_discovery=discovery,
        )

    def _advance_legacy(self, record: DeploymentRecord) -> DeploymentRecord:
        if record.status in {"submitting", "submission_unknown"}:
            target = self.provider.find(self._name(record), record.model_uri)
            if target is None:
                return self._save(
                    record,
                    "submission_unknown",
                    error="No matching job yet; duplicate submission is disabled.",
                )
            return self._save(record, "waiting_inference", target=target)
        assert record.target is not None
        if record.status == "waiting_inference":
            if self._expired(record, 1800):
                return self._save(
                    record,
                    "failed",
                    error="Candidate timed out; previous model retained.",
                )
            target = self.provider.ready(record.target)
            if target is None:
                return record
            if not self.provider.routes_to(record.previous):
                return self._save(
                    record,
                    "failed",
                    error="Serving route changed externally; switch aborted.",
                )
            return self._save(record, "switching", target=target)
        if record.status == "switching":
            if not self.provider.routes_to(record.target):
                if not self.provider.routes_to(record.previous):
                    return self._save(
                        record, "failed", error="Serving route changed; switch aborted."
                    )
                self.provider.switch(record.target)
            return self._save(record, "verifying")
        if record.status == "verifying":
            if self.provider.route_ready(record.target):
                self.provider.commit(record.target)
                return self._save(record, "succeeded")
            if self._expired(record, 300):
                return self._save(
                    record,
                    "rolling_back",
                    error="New route did not become healthy; restoring previous model.",
                )
            return record
        if record.status == "rolling_back":
            if not self.provider.routes_to(record.previous):
                self.provider.switch(record.previous)
            return self._save(record, "rollback_verifying", error=record.error)
        if self.provider.route_ready(record.previous):
            self.provider.commit(record.previous)
            return self._save(
                record,
                "failed",
                error="Failed; previous serving model restored and verified.",
            )
        if self._expired(record, 300):
            return self._save(
                record,
                "rolling_back",
                error="Previous route is still unhealthy; continuing recovery.",
            )
        return record

    def _cleanup(self, record: DeploymentRecord) -> DeploymentRecord:
        if record.cleanup_discovery is not None:
            record = self._discover_cleanup_target(record)
            if record.cleanup_discovery is not None:
                return record
        target = record.cleanup_target if record.mode == "paired" else record.target
        if record.cleanup_status != "pending" or target is None:
            return record
        released = False
        try:
            if record.mode == "paired":
                released = self._release_paired(record, target)
            else:
                released = self.provider.release_candidate(
                    target, name=self._name(record), previous=record.previous
                )
        except Exception:
            pass
        updated = record.model_copy(
            update={
                "cleanup_status": "released" if released else "pending",
                "cleanup_error": None
                if released
                else "Resource retirement is unverified; cleanup will retry.",
                "updated_at": utc_now(),
            }
        )
        self.store.save(updated)
        return updated

    def _discover_cleanup_target(self, record: DeploymentRecord) -> DeploymentRecord:
        target = record.cleanup_target
        discovered = False
        try:
            if record.cleanup_discovery == "inference":
                target = self.provider.find(self._name(record), record.model_uri)
                discovered = target is not None
            elif target is not None and (
                tracer_id := self.provider.find_tracer(
                    self._tracer_name(record), target
                )
            ):
                target = target.model_copy(update={"tracer_resource_id": tracer_id})
                discovered = True
        except Exception:
            return record
        if not discovered and not self._expired(record, _STARTUP_TIMEOUT_SECONDS):
            return record
        updated = record.model_copy(
            update={
                "target": target,
                "cleanup_target": target,
                "cleanup_status": "pending" if target is not None else "not_required",
                "cleanup_discovery": None,
                "updated_at": utc_now(),
            }
        )
        self.store.save(updated)
        return updated

    def _release_paired(
        self, record: DeploymentRecord, target: DeploymentTarget
    ) -> bool:
        active = self.provider.active_target()
        if target.resource_id == active.resource_id or (
            target.tracer_resource_id is not None
            and target.tracer_resource_id == active.tracer_resource_id
        ):
            return False
        failed_candidate = record.status == "failed"
        return self.provider.release_stack(
            target,
            protected=active,
            inference_name=self._name(record) if failed_candidate else None,
            tracer_name=self._tracer_name(record) if failed_candidate else None,
        )

    def _save(
        self,
        record: DeploymentRecord,
        status: DeploymentStatus,
        *,
        target: DeploymentTarget | None = None,
        error: str | None = None,
        cleanup_discovery: DeploymentCleanupDiscovery | None = None,
    ) -> DeploymentRecord:
        now = utc_now()
        target = target or record.target
        cleanup_target = record.cleanup_target
        if record.mode == "paired":
            if status == "succeeded":
                cleanup_target = record.previous
            elif status == "failed":
                cleanup_target = target
        needs_cleanup = (
            cleanup_discovery is not None
            or cleanup_target is not None
            or (
                record.mode is None
                and status == "failed"
                and record.request.candidate_id is not None
                and target is not None
            )
        )
        updated = record.model_copy(
            update={
                "status": status,
                "target": target,
                "error": error,
                "updated_at": now,
                "phase_started_at": now
                if status != record.status
                else record.phase_started_at,
                "cleanup_target": cleanup_target,
                "cleanup_discovery": cleanup_discovery,
                "cleanup_status": "pending" if needs_cleanup else record.cleanup_status,
            }
        )
        self.store.save(updated)
        return updated

    @staticmethod
    def _name(record: DeploymentRecord) -> str:
        return f"em-model-{record.deployment_id}"

    @staticmethod
    def _tracer_name(record: DeploymentRecord) -> str:
        return f"em-tracer-{record.deployment_id}"

    @staticmethod
    def _same_stack(expected: DeploymentTarget, observed: DeploymentTarget) -> bool:
        return (
            expected.resource_id == observed.resource_id
            and expected.model_uri == observed.model_uri
            and (
                expected.tracer_resource_id is None
                or expected.tracer_resource_id == observed.tracer_resource_id
            )
        )

    @staticmethod
    def _expired(record: DeploymentRecord, seconds: int) -> bool:
        return (utc_now() - record.phase_started_at).total_seconds() > seconds
