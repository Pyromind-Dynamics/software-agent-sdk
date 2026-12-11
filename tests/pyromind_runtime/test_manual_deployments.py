from __future__ import annotations

from datetime import timedelta
from unittest.mock import Mock

import pytest

from pyromind_runtime.application.echomind_deployments import ManualDeploymentService
from pyromind_runtime.domain.base import utc_now
from pyromind_runtime.domain.echomind_deployments import (
    DeploymentCandidate,
    DeploymentConflictError,
    DeploymentRecord,
    DeploymentRequest,
    DeploymentTarget,
)
from pyromind_runtime.infrastructure.file_deployment_store import FileDeploymentStore
from pyromind_runtime.ports.echomind_deployments import DeploymentProvider


PROJECT = "6742edad-2fd1-419e-9e6c-979847463fe2"
OLD = DeploymentTarget(
    resource_id="inf-old",
    model_uri="/workspace/models/old",
    endpoint="https://old.test",
    tracer_resource_id="tracer-old",
)
NEW = DeploymentTarget(
    resource_id="inf-new",
    model_uri="/workspace/models/new",
    endpoint="https://new.test",
)
NEW_PAIR = NEW.model_copy(update={"tracer_resource_id": "tracer-new"})


@pytest.fixture
def deployment_service(tmp_path):
    provider = Mock(spec=DeploymentProvider)
    provider.active_target.return_value = OLD
    provider.current.side_effect = provider.active_target
    provider.candidate.return_value = DeploymentCandidate(
        candidate_id="candidate", model_uri=NEW.model_uri
    )
    provider.find.return_value = None
    provider.create.return_value = NEW
    provider.ready.side_effect = lambda target: target
    provider.find_tracer.return_value = None
    provider.create_tracer.return_value = NEW_PAIR.tracer_resource_id
    provider.routes_to.side_effect = lambda target: target == OLD
    provider.route_ready.return_value = True
    provider.release_candidate.return_value = True
    provider.release_stack.return_value = True

    def commit(target):
        provider.active_target.return_value = target

    provider.commit.side_effect = commit
    store = FileDeploymentStore(tmp_path)
    return ManualDeploymentService(store, provider), provider, store


def _legacy_record(store):
    record = DeploymentRecord(
        deployment_id="legacy-deployment",
        project_id=PROJECT,
        request=DeploymentRequest(request_id="legacy", candidate_id="candidate"),
        candidate_id="candidate",
        model_uri=NEW.model_uri,
        previous=OLD.model_copy(update={"tracer_resource_id": None}),
        target=NEW,
        status="waiting_inference",
    )
    with store.lease(PROJECT):
        store.save(record)
    return record


def test_manual_deployment_waits_for_verified_route_before_committing(
    deployment_service,
):
    service, provider, store = deployment_service
    request = DeploymentRequest(request_id="one", candidate_id="candidate")
    record = service.start(PROJECT, request)
    assert record.status == "waiting_inference"
    assert record.mode == "paired"
    assert record.previous == OLD
    provider.switch.assert_not_called()
    provider.commit.assert_not_called()
    assert service.start(PROJECT, request) == record
    provider.create.assert_called_once()
    record = service.advance(PROJECT, record.deployment_id)
    assert record.status == "tracer_submitting"
    record = service.advance(PROJECT, record.deployment_id)
    assert record.status == "waiting_tracer"
    assert record.target == NEW_PAIR
    provider.create_tracer.assert_called_once_with(
        f"em-tracer-{record.deployment_id}", NEW
    )
    provider.route_ready.return_value = False
    assert service.advance(PROJECT, record.deployment_id).status == "waiting_tracer"
    assert provider.active_target() == OLD
    provider.commit.assert_not_called()
    provider.route_ready.return_value = True
    result = service.advance(PROJECT, record.deployment_id)
    assert result.status == "succeeded"
    assert result.cleanup_target == OLD
    assert result.cleanup_status == "pending"
    provider.route_ready.assert_called_with(NEW_PAIR)
    provider.commit.assert_called_once_with(NEW_PAIR)
    provider.switch.assert_not_called()
    provider.release_stack.assert_not_called()
    assert store.list(PROJECT)[0].previous == OLD
    result = service.advance(PROJECT, record.deployment_id)
    assert result.cleanup_status == "released"
    provider.release_stack.assert_called_once_with(
        OLD, protected=NEW_PAIR, inference_name=None, tracer_name=None
    )
    assert service.advance(PROJECT, record.deployment_id) == result
    provider.commit.assert_called_once()


def test_lost_submission_is_reconciled_without_second_create(deployment_service):
    service, provider, store = deployment_service
    provider.create.side_effect = TimeoutError("secret must not enter record")
    record = service.start(
        PROJECT, DeploymentRequest(request_id="one", candidate_id="candidate")
    )
    assert record.status == "submission_unknown"
    assert "secret" not in record.model_dump_json()
    restored = ManualDeploymentService(store, provider)
    assert (
        restored.advance(PROJECT, record.deployment_id).status == "submission_unknown"
    )
    provider.find.return_value = NEW
    assert restored.advance(PROJECT, record.deployment_id).status == "waiting_inference"
    provider.create.assert_called_once()


def test_reused_inference_is_never_accepted_or_retired(deployment_service):
    service, provider, _ = deployment_service
    provider.create.return_value = NEW.model_copy(
        update={"resource_id": OLD.resource_id}
    )
    result = service.start(
        PROJECT, DeploymentRequest(request_id="one", candidate_id="candidate")
    )
    assert result.status == "failed"
    assert result.cleanup_status == "not_required"
    assert service.advance(PROJECT, result.deployment_id) == result
    provider.create_tracer.assert_not_called()
    provider.release_stack.assert_not_called()


def test_lost_tracer_submission_is_reconciled_without_second_create(deployment_service):
    service, provider, store = deployment_service
    record = service.start(
        PROJECT, DeploymentRequest(request_id="one", candidate_id="candidate")
    )
    provider.create_tracer.side_effect = TimeoutError("private detail")
    record = service.advance(PROJECT, record.deployment_id)
    assert record.status == "tracer_submitting"
    record = service.advance(PROJECT, record.deployment_id)
    assert record.status == "tracer_submission_unknown"
    assert "private detail" not in record.model_dump_json()
    assert provider.active_target() == OLD
    restored = ManualDeploymentService(store, provider)
    assert (
        restored.advance(PROJECT, record.deployment_id).status
        == "tracer_submission_unknown"
    )
    provider.find_tracer.return_value = NEW_PAIR.tracer_resource_id
    result = restored.advance(PROJECT, record.deployment_id)
    assert result.status == "waiting_tracer"
    assert result.target == NEW_PAIR
    provider.create_tracer.assert_called_once()
    provider.commit.assert_not_called()


@pytest.mark.parametrize("resource", ["inference", "tracer"])
@pytest.mark.parametrize("appears_late", [False, True])
def test_unknown_submission_expires_and_retires_discovered_resources(
    deployment_service, resource, appears_late
):
    service, provider, store = deployment_service
    if resource == "inference":
        provider.create.side_effect = TimeoutError
    else:
        provider.create_tracer.side_effect = TimeoutError
    record = service.start(
        PROJECT, DeploymentRequest(request_id="one", candidate_id="candidate")
    )
    if resource == "tracer":
        for _ in range(2):
            record = service.advance(PROJECT, record.deployment_id)
    expected_status = (
        "submission_unknown" if resource == "inference" else "tracer_submission_unknown"
    )
    assert record.status == expected_status

    expired = {"phase_started_at": utc_now() - timedelta(hours=1)}
    store.save(record.model_copy(update=expired))
    failed = service.advance(PROJECT, record.deployment_id)
    assert failed.status == "failed"
    assert failed.cleanup_status == "pending"
    assert failed.cleanup_discovery == resource
    assert provider.active_target() == OLD
    assert service.advance(PROJECT, record.deployment_id) == failed
    provider.release_stack.assert_not_called()

    if appears_late:
        provider.find.return_value = NEW
        provider.find_tracer.return_value = NEW_PAIR.tracer_resource_id
    else:
        store.save(failed.model_copy(update=expired))
    result = service.advance(PROJECT, record.deployment_id)
    assert result.status == "failed"
    assert result.cleanup_discovery is None
    cleanup_target = NEW_PAIR if resource == "tracer" and appears_late else NEW
    if resource == "inference" and not appears_late:
        assert result.cleanup_status == "not_required"
        provider.release_stack.assert_not_called()
    else:
        assert result.cleanup_status == "released"
        assert result.cleanup_target == cleanup_target
        provider.release_stack.assert_called_once_with(
            cleanup_target,
            protected=OLD,
            inference_name=f"em-model-{record.deployment_id}",
            tracer_name=f"em-tracer-{record.deployment_id}",
        )
    provider.create.assert_called_once()
    assert provider.create_tracer.call_count == (resource == "tracer")
    provider.commit.assert_not_called()
    provider.switch.assert_not_called()


@pytest.mark.parametrize(
    ("initial_error", "initial_calls"),
    [(TimeoutError, 1), (DeploymentConflictError, 2)],
)
def test_record_waits_for_release_activation_after_slot_cutover(
    deployment_service, initial_error, initial_calls
):
    service, provider, store = deployment_service
    record = service.start(
        PROJECT, DeploymentRequest(request_id="one", candidate_id="candidate")
    )
    for _ in range(2):
        record = service.advance(PROJECT, record.deployment_id)
    assert record.status == "waiting_tracer"

    activation_ready = False
    publication_completed = False

    def commit(target):
        nonlocal publication_completed
        if provider.active_target.return_value == OLD:
            provider.active_target.return_value = target
            raise initial_error("interrupted after writing the active slot")
        if not activation_ready:
            raise DeploymentConflictError("release activation is still incomplete")
        publication_completed = True

    provider.commit.side_effect = commit
    result = service.advance(PROJECT, record.deployment_id)
    assert result.status == "waiting_tracer"
    assert provider.active_target() == NEW_PAIR
    assert provider.commit.call_count == initial_calls
    assert not publication_completed
    provider.release_stack.assert_not_called()
    store.save(
        result.model_copy(update={"phase_started_at": utc_now() - timedelta(hours=1)})
    )

    restored = ManualDeploymentService(store, provider)
    result = restored.advance(PROJECT, record.deployment_id)
    assert result.status == "waiting_tracer"
    assert result.cleanup_target is None
    assert not publication_completed
    provider.release_stack.assert_not_called()

    activation_ready = True
    result = restored.advance(PROJECT, record.deployment_id)
    assert result.status == "succeeded"
    assert publication_completed
    assert result.cleanup_target == OLD
    assert result.cleanup_status == "pending"
    assert provider.commit.call_count == initial_calls + 2
    provider.commit.assert_called_with(NEW_PAIR)
    provider.route_ready.assert_called_once_with(NEW_PAIR)
    provider.switch.assert_not_called()


def test_partial_switch_failure_restores_and_verifies_previous_route(
    deployment_service,
):
    service, provider, store = deployment_service
    record = _legacy_record(store)
    provider.routes_to.side_effect = lambda target: target == record.previous
    service.advance(PROJECT, record.deployment_id)
    provider.switch.side_effect = TimeoutError("lost response")
    assert service.advance(PROJECT, record.deployment_id).status == "rolling_back"
    provider.switch.side_effect = None
    provider.routes_to.side_effect = lambda target: target == NEW
    assert service.advance(PROJECT, record.deployment_id).status == "rollback_verifying"
    provider.switch.assert_called_with(record.previous)
    provider.route_ready.return_value = False
    assert service.advance(PROJECT, record.deployment_id).status == "rollback_verifying"
    provider.commit.assert_not_called()
    provider.route_ready.return_value = True
    result = service.advance(PROJECT, record.deployment_id)
    assert result.status == "failed"
    provider.commit.assert_called_once_with(record.previous)


@pytest.mark.parametrize("endpoint", [NEW.endpoint, "https://moved.test"])
def test_user_rollback_rebuilds_previous_pair(deployment_service, endpoint):
    service, provider, _ = deployment_service
    record = service.start(
        PROJECT, DeploymentRequest(request_id="one", candidate_id="candidate")
    )
    for _ in range(3):
        record = service.advance(PROJECT, record.deployment_id)
    assert record.status == "succeeded"
    assert service.advance(PROJECT, record.deployment_id).cleanup_status == "released"
    current = NEW_PAIR.model_copy(update={"endpoint": endpoint})
    provider.active_target.return_value = current
    rebuilt = OLD.model_copy(
        update={"resource_id": "inf-rebuilt", "tracer_resource_id": None}
    )
    provider.create.return_value = rebuilt
    provider.create_tracer.return_value = "tracer-rebuilt"
    rollback = service.start(
        PROJECT,
        DeploymentRequest(
            request_id="rollback",
            rollback_deployment_id=record.deployment_id,
        ),
    )
    assert rollback.target == rebuilt
    assert rollback.previous == current
    assert rollback.candidate_id is None
    provider.create.assert_called_with(
        f"em-model-{rollback.deployment_id}", OLD.model_uri
    )
    for _ in range(3):
        rollback = service.advance(PROJECT, rollback.deployment_id)
    assert rollback.status == "succeeded"
    rebuilt_pair = rebuilt.model_copy(update={"tracer_resource_id": "tracer-rebuilt"})
    provider.commit.assert_called_with(rebuilt_pair)
    assert rollback.cleanup_target == current
    provider.create.return_value = NEW.model_copy(
        update={"resource_id": "inf-restored"}
    )
    restore_candidate = service.start(
        PROJECT,
        DeploymentRequest(
            request_id="restore-candidate",
            rollback_deployment_id=rollback.deployment_id,
        ),
    )
    assert restore_candidate.target is not None
    assert restore_candidate.target.model_uri == current.model_uri
    assert restore_candidate.target.resource_id != current.resource_id
    assert restore_candidate.candidate_id == "candidate"
    assert service.advance(PROJECT, rollback.deployment_id).cleanup_status == "released"
    provider.release_stack.assert_called_with(
        current, protected=rebuilt_pair, inference_name=None, tracer_name=None
    )


def test_deployment_rejects_conflicting_or_parallel_requests(deployment_service):
    service, provider, store = deployment_service
    provider.require_paired_cutover.side_effect = DeploymentConflictError("busy batch")
    with pytest.raises(DeploymentConflictError, match="busy batch"):
        service.start(
            PROJECT, DeploymentRequest(request_id="one", candidate_id="candidate")
        )
    assert not store.list(PROJECT)
    provider.create.assert_not_called()
    provider.require_paired_cutover.side_effect = None
    service.start(
        PROJECT, DeploymentRequest(request_id="one", candidate_id="candidate")
    )
    with pytest.raises(DeploymentConflictError, match="Request ID"):
        service.start(
            PROJECT, DeploymentRequest(request_id="one", candidate_id="other")
        )
    with pytest.raises(DeploymentConflictError, match="in progress"):
        service.start(
            PROJECT, DeploymentRequest(request_id="two", candidate_id="candidate")
        )
    provider.create.assert_called_once()
    provider.authorize.side_effect = PermissionError("owner mismatch")
    with pytest.raises(PermissionError):
        service.list(PROJECT)


def test_restart_after_switch_does_not_switch_twice(deployment_service):
    service, provider, store = deployment_service
    record = _legacy_record(store)
    provider.routes_to.side_effect = lambda target: target == record.previous
    service.advance(PROJECT, record.deployment_id)
    provider.routes_to.side_effect = lambda target: target == NEW
    restored = ManualDeploymentService(store, provider)
    assert restored.advance(PROJECT, record.deployment_id).status == "verifying"
    provider.switch.assert_not_called()
    assert restored.advance(PROJECT, record.deployment_id).status == "succeeded"


def test_candidate_timeout_retires_partial_pair_outside_project_lease(
    deployment_service, monkeypatch
):
    service, provider, store = deployment_service
    record = service.start(
        PROJECT, DeploymentRequest(request_id="one", candidate_id="candidate")
    )
    store.save(
        record.model_copy(update={"phase_started_at": utc_now() - timedelta(hours=1)})
    )
    result = service.advance(PROJECT, record.deployment_id)
    assert result.status == "failed"
    assert result.cleanup_status == "pending"
    assert result.cleanup_target == NEW
    provider.switch.assert_not_called()
    provider.commit.assert_not_called()
    monkeypatch.setattr(store, "lease", Mock(side_effect=RuntimeError("busy")))
    provider.release_stack.side_effect = TimeoutError("private-key")
    result = service.advance(PROJECT, record.deployment_id)
    assert result.status == "failed"
    assert result.cleanup_status == "pending"
    assert "private-key" not in result.model_dump_json()
    provider.release_stack.side_effect = None
    restored = ManualDeploymentService(store, provider)
    result = restored.advance(PROJECT, record.deployment_id)
    assert result.cleanup_status == "released"
    provider.release_stack.assert_called_with(
        NEW,
        protected=OLD,
        inference_name=f"em-model-{record.deployment_id}",
        tracer_name=f"em-tracer-{record.deployment_id}",
    )
    provider.release_stack.reset_mock()
    restored.advance(PROJECT, record.deployment_id)
    provider.release_stack.assert_not_called()


@pytest.mark.parametrize("cutover_conflict", [False, True])
def test_failed_tracer_verification_retires_candidate_pair(
    deployment_service, cutover_conflict
):
    service, provider, _ = deployment_service
    record = service.start(
        PROJECT, DeploymentRequest(request_id="one", candidate_id="candidate")
    )
    for _ in range(2):
        record = service.advance(PROJECT, record.deployment_id)
    if cutover_conflict:
        provider.commit.side_effect = DeploymentConflictError("cutover gate closed")
    else:
        provider.route_ready.side_effect = ValueError("candidate has stopped")
    result = service.advance(PROJECT, record.deployment_id)
    assert result.status == "failed"
    assert result.cleanup_target == NEW_PAIR
    assert provider.active_target() == OLD
    assert provider.commit.call_count == cutover_conflict
    provider.switch.assert_not_called()

    provider.active_target.return_value = NEW_PAIR
    assert service.advance(PROJECT, record.deployment_id).cleanup_status == "pending"
    provider.release_stack.assert_not_called()
    provider.active_target.return_value = OLD
    orphan = service.advance(PROJECT, record.deployment_id)
    assert orphan.cleanup_status == "released"
    provider.release_stack.assert_called_once_with(
        NEW_PAIR,
        protected=OLD,
        inference_name=f"em-model-{record.deployment_id}",
        tracer_name=f"em-tracer-{record.deployment_id}",
    )


def test_deployment_lock_is_nonblocking_and_project_scoped(tmp_path):
    store = FileDeploymentStore(tmp_path)
    with store.lease(PROJECT):
        with pytest.raises(RuntimeError, match="busy"):
            with store.lease(PROJECT):
                pytest.fail("another writer acquired the Project")
