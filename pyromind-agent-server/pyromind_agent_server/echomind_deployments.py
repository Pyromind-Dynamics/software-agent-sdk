from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from uuid import UUID

import httpx
from pydantic import ValidationError
from pyromind_sdk.client.base import PyroMindAPIError
from pyromind_sdk.client.models import (
    EchoMindJobRequest,
    EchoMindJobResponse,
    InferenceJobResponse,
)

from pyromind_agent_server.echomind_acquisition_runtime import (
    AcquisitionRuntimeError,
    HttpTracerAcquisitionTransport,
    TracerCollectionStatus,
)
from pyromind_agent_server.echomind_cutover import (
    PairedCutoverConflict,
    finish_cutover_release,
    require_paired_cutover,
    stage_cutover_release,
)
from pyromind_agent_server.echomind_graph_runs import GraphRun, GraphRunStore
from pyromind_agent_server.echomind_platform_tracer import is_platform_tracer_script
from pyromind_agent_server.echomind_projects import ProjectStore
from pyromind_agent_server.echomind_publication import PublishedGraph
from pyromind_agent_server.echomind_runtime_access import (
    platform_request_token,
    refresh_runtime_access,
)
from pyromind_agent_server.echomind_runtime_credentials import RuntimeCredentialStore
from pyromind_agent_server.echomind_runtime_slots import (
    _RESOURCE_ID_PATTERN,
    EchoMindTracerProvider,
    RuntimeHealth,
    RuntimeSlot,
    RuntimeSlotEnsureError,
    RuntimeSlotStore,
    ServingInferenceRuntime,
    TracerBufferConfig,
    TracerRuntime,
    _private_sdk_request,
    _ServingInferencePending,
    _submission_was_rejected,
    _tracer_rejection,
)
from pyromind_agent_server.echomind_stage_runs import ProjectRunStore
from pyromind_agent_server.echomind_storage import ProjectLease
from pyromind_agent_server.echomind_tracer_admin import save_tracer_admin_key
from pyromind_common.sdk.utils.cipher import Cipher
from pyromind_common.tools.utils.platform_env import (
    platform_cluster_route,
    platform_cluster_target,
)
from pyromind_common.tools.utils.pyromind_api_client import (
    get_api_key,
    get_pyromind_api_client,
)
from pyromind_runtime.application.echomind_deployments import ManualDeploymentService
from pyromind_runtime.domain.base import utc_now
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.echomind_deployments import (
    DeploymentCandidate,
    DeploymentConflictError,
    DeploymentTarget,
)
from pyromind_runtime.infrastructure.file_batch_schedule_store import (
    FileBatchScheduleStore,
)
from pyromind_runtime.infrastructure.file_deployment_store import FileDeploymentStore
from pyromind_runtime.ports.storage import EvaluationStorageUnavailableError


CandidateResolver = Callable[[str, str], DeploymentCandidate]
_READY_STATES = frozenset({"ready", "running"})
_TERMINAL_STATES = frozenset(
    {"failed", "error", "terminated", "stopped", "deleted", "canceled"}
)


class ProjectDeploymentStore(FileDeploymentStore):
    @contextmanager
    def lease(self, project_id: str) -> Iterator[None]:
        with (
            FileBatchScheduleStore(self.root).lease(project_id),
            ProjectLease(self.root, project_id, timeout_seconds=0).acquire(),
            super().lease(project_id),
        ):
            yield


class PlatformDeploymentProvider:
    def __init__(
        self,
        *,
        projects_root: Path,
        project_id: str,
        context: RequestContext,
        platform: EchoMindTracerProvider,
        resolve_candidate: CandidateResolver,
        cipher: Cipher | None = None,
    ) -> None:
        self.projects = ProjectStore(projects_root)
        self.slots = RuntimeSlotStore(projects_root)
        self.project_id = str(UUID(project_id))
        self.context = context
        self.platform = platform
        self.resolve_candidate = resolve_candidate
        self.cipher = cipher

    def authorize(self, project_id: str) -> None:
        if UUID(project_id) != UUID(self.project_id):
            raise PermissionError("Deployment belongs to another Project")
        project = self.projects.load(project_id, owner_user_id=self.context.user_id)
        if self.context.x_cluster:
            self.projects.require_cluster(project, self.context.x_cluster)

    def candidate(self, candidate_id: str) -> DeploymentCandidate:
        candidate = self.resolve_candidate(self.project_id, candidate_id)
        if candidate.candidate_id != candidate_id:
            raise ValueError("Candidate ID does not match the selected report")
        return candidate

    @_private_sdk_request()
    def require_paired_cutover(self) -> None:
        self._paired_release(self.slots.load(self.project_id))

    def _paired_release(self, slot: RuntimeSlot) -> PublishedGraph:
        release = require_paired_cutover(
            self.slots.projects_root, self.project_id, slot
        )
        target = self._active_target(slot)
        assert target.tracer_resource_id is not None
        job = self.platform.client.echomind.get_job(target.tracer_resource_id)
        if job.job_id != target.tracer_resource_id:
            raise PairedCutoverConflict(
                "The platform did not return the Project's current Tracer."
            )
        if job.status.lower() == "stopped":
            return release
        collection = self._tracer_collection_status(job)
        if collection is None:
            raise PairedCutoverConflict(
                "The current Tracer's batch status is unavailable. "
                "Check its health before switching."
            )
        if self._has_pending_traces(collection):
            raise PairedCutoverConflict(
                "The current Tracer has pending collections or batches "
                f"(held: {collection.held}, "
                f"collected: {collection.collected_data_size}, "
                f"ready: {collection.ready_count}, "
                f"in-flight: {collection.inflight_count})."
            )
        return release

    def active_target(self) -> DeploymentTarget:
        return self._active_target(self.slots.load(self.project_id))

    @staticmethod
    def _active_target(slot: RuntimeSlot) -> DeploymentTarget:
        serving, tracer = slot.serving_inference, slot.tracer
        if (
            serving is None
            or not serving.resource_id
            or not serving.model_uri
            or tracer is None
            or not tracer.resource_id
            or tracer.target_inference_resource_id != serving.resource_id
        ):
            raise DeploymentConflictError("No aligned serving Inference and Tracer")
        return DeploymentTarget(
            resource_id=serving.resource_id,
            model_uri=serving.model_uri,
            endpoint=serving.endpoint,
            tracer_resource_id=tracer.resource_id,
        )

    def current(self) -> DeploymentTarget:
        slot = self.slots.load(self.project_id)
        runs = GraphRunStore(self.slots.projects_root)
        active = runs.active(self.project_id)
        paused_idle = active is not None and self._paused_round_is_idle(active, runs)
        if (
            slot.status != "ready"
            or (active is not None and not paused_idle)
            or (
                slot.active_graph_run_id is not None
                and (
                    not paused_idle
                    or active is None
                    or slot.active_graph_run_id != active.run_id
                )
            )
        ):
            raise DeploymentConflictError(
                "Project must be ready with no active training round"
            )
        target = self._active_target(slot)
        binding, _ = self.platform.serving_binding(target.resource_id)
        if binding.model_uri != target.model_uri or not self.routes_to(
            target.model_copy(update={"endpoint": binding.endpoint})
        ):
            raise DeploymentConflictError(
                "Tracer does not target the recorded serving Inference"
            )
        return target.model_copy(update={"endpoint": binding.endpoint})

    def _paused_round_is_idle(self, run: GraphRun, runs: GraphRunStore) -> bool:
        if run.status != "paused":
            return False
        stages = ProjectRunStore(self.slots.projects_root).list_for_graph_run(
            project_id=self.project_id, graph_run_id=run.run_id
        )
        latest = {
            stage.node_id: stage
            for stage in sorted(
                stages, key=lambda item: (item.attempt, item.created_at)
            )
        }
        training = [stage for stage in latest.values() if stage.node_type == "train"]
        if not training or any(
            stage.status not in {"succeeded", "failed", "canceled"}
            for stage in training
        ):
            return False
        return not any(
            task.status in {"submitting", "submitted", "running", "unknown"}
            or task.requires_request_credentials
            for task in runs.list_task_runs(
                project_id=self.project_id, graph_run_id=run.run_id
            )
        )

    def find(self, name: str, model_uri: str) -> DeploymentTarget | None:
        job = self.platform.find_serving_inference(name)
        if job is None:
            return None
        if job.model_path != model_uri:
            raise ValueError(
                "Matching deployment name points at different model weights"
            )
        return DeploymentTarget(resource_id=job.id, model_uri=job.model_path)

    def create(self, name: str, model_uri: str) -> DeploymentTarget:
        config = self.slots.load(self.project_id).serving_inference_create
        if config is None:
            raise ValueError("Project Inference resource configuration is missing")
        config = config.model_copy(update={"model_path": model_uri, "model_name": name})
        request = self.platform.prepare_serving_inference(name=name, config=config)
        try:
            resource_id = self.platform.create_serving_inference(request)
        except PyroMindAPIError as exc:
            if _submission_was_rejected(exc):
                raise ValueError("Platform rejected the candidate Inference") from None
            raise
        return DeploymentTarget(resource_id=resource_id, model_uri=model_uri)

    @_private_sdk_request()
    def ready(self, target: DeploymentTarget) -> DeploymentTarget | None:
        try:
            binding, key = self.platform.serving_binding(target.resource_id)
        except _ServingInferencePending:
            return None
        except RuntimeSlotEnsureError:
            job = self.platform.client.inference.get_job(target.resource_id)
            if job.status.lower() in _TERMINAL_STATES:
                raise ValueError(
                    "Candidate Inference entered a terminal state"
                ) from None
            raise
        if binding.model_uri != target.model_uri:
            raise ValueError("Inference weights do not match the selected candidate")
        health = self.platform.probe_inference(
            endpoint=binding.endpoint, access_key=key
        )
        if health.status != "healthy":
            return None
        return target.model_copy(update={"endpoint": binding.endpoint})

    @_private_sdk_request()
    def find_tracer(self, name: str, target: DeploymentTarget) -> str | None:
        matches = [
            job.job_id
            for job in self.platform.client.echomind.list()
            if job.name == name
        ]
        if len(matches) > 1:
            raise ValueError("Multiple Tracer jobs match the deployment name")
        if not matches:
            return None
        resource_id = matches[0]
        self._require_candidate_tracer_id(resource_id)
        job = self.platform.client.echomind.get_job(resource_id)
        inference = self._target_inference(target)
        if (
            job.job_id != resource_id
            or job.name != name
            or (
                job.api_url is not None
                and not _same_endpoint(job.api_url, target.endpoint)
            )
            or (
                job.origin_model is not None
                and job.origin_model != inference.model_name
            )
        ):
            raise ValueError(
                "Matching Tracer name belongs to a different serving stack"
            )
        return resource_id

    @_private_sdk_request()
    def create_tracer(self, name: str, target: DeploymentTarget) -> str:
        inference = self._target_inference(target)
        serving, access_key = self.platform.serving_binding(target.resource_id)
        if serving.model_uri != target.model_uri or not _same_endpoint(
            serving.endpoint, target.endpoint
        ):
            raise ValueError(
                "Candidate Inference binding changed before Tracer creation"
            )
        source_id = self._tracer_id()
        current = self.platform.client.echomind.get_job(source_id)
        if current.job_id != source_id:
            raise ValueError("Current Tracer job ID did not match")
        payload = current.model_dump(
            include=set(EchoMindJobRequest.model_fields) - {"access_key"}
        )
        payload.update(
            name=name,
            api_url=serving.endpoint,
            access_key=access_key,
            origin_model=inference.model_name,
        )
        try:
            request = EchoMindJobRequest.model_validate(payload)
        except ValidationError:
            raise ValueError("Current Tracer configuration cannot be copied") from None
        try:
            resource_id = self.platform.create(request)
        except PyroMindAPIError as exc:
            if reason := _tracer_rejection(exc):
                raise ValueError(reason) from None
            raise
        self._require_candidate_tracer_id(resource_id)
        return resource_id

    def _require_candidate_tracer_id(self, resource_id: str) -> None:
        if (
            not re.fullmatch(_RESOURCE_ID_PATTERN, resource_id)
            or resource_id == self._tracer_id()
        ):
            raise DeploymentConflictError(
                "Expected a separate candidate Tracer resource"
            )

    def _target_inference(self, target: DeploymentTarget) -> InferenceJobResponse:
        inference = self.platform.client.inference.get_job(target.resource_id)
        if (
            inference.id != target.resource_id
            or inference.model_path != target.model_uri
            or not inference.model_name
        ):
            raise ValueError("Inference does not match the selected model")
        return inference

    def _tracer_id(self) -> str:
        tracer = self.slots.load(self.project_id).tracer
        if tracer is None or tracer.resource_id is None:
            raise ValueError("Project Tracer is unavailable")
        return tracer.resource_id

    def routes_to(self, target: DeploymentTarget) -> bool:
        return bool(target.endpoint) and self.platform.tracer_targets(
            target.tracer_resource_id or self._tracer_id(), target.endpoint or ""
        )

    @_private_sdk_request()
    def switch(self, target: DeploymentTarget) -> None:
        binding, key = self.platform.serving_binding(target.resource_id)
        if binding.model_uri != target.model_uri:
            raise ValueError("Inference model changed before switching")
        inference = self.platform.client.inference.get_job(target.resource_id)
        old = self.platform.client.echomind.get_job(self._tracer_id())
        payload = old.model_dump(include=set(EchoMindJobRequest.model_fields))
        payload.update(
            api_url=binding.endpoint,
            access_key=key,
            origin_model=inference.model_name,
        )
        request = EchoMindJobRequest.model_validate(payload)
        self.platform.client.echomind.update(self._tracer_id(), request)

    @_private_sdk_request()
    def route_ready(self, target: DeploymentTarget) -> bool:
        tracer_id = target.tracer_resource_id or self._tracer_id()
        if target.tracer_resource_id is None and not self.routes_to(target):
            return False
        inference = self._target_inference(target)
        if target.tracer_resource_id is not None:
            tracer = self.platform.client.echomind.get_job(tracer_id)
            if tracer.job_id != tracer_id:
                raise ValueError("Candidate Tracer job ID did not match")
            if tracer.status.lower() in _TERMINAL_STATES:
                raise ValueError("Candidate Tracer entered a terminal state")
            if (
                tracer.status.lower() not in _READY_STATES
                or not _same_endpoint(tracer.api_url, target.endpoint)
                or tracer.origin_model != inference.model_name
            ):
                return False
            key = tracer.secret_key
        else:
            key = self.platform.secret_key(tracer_id)
        if not key:
            return False
        base = self.platform.endpoint(tracer_id).rstrip("/").removesuffix("/v1")
        headers = {"Authorization": f"Bearer {key}", "X-Task-Trace": "false"}
        if target.tracer_resource_id is not None:
            headers["X-Task-No-Trace"] = "true"
        try:
            response = httpx.post(
                f"{base}/v1/chat/completions",
                headers=headers,
                json={
                    "model": inference.model_name,
                    "messages": [{"role": "user", "content": "Reply OK."}],
                    "max_tokens": 1,
                    "stream": False,
                },
                timeout=20,
            )
            response.raise_for_status()
            body = response.json()
        except (httpx.HTTPError, ValueError):
            return False
        if not isinstance(body, dict) or body.get("model") != inference.model_name:
            return False
        choices = body.get("choices")
        return target.tracer_resource_id is None or (
            isinstance(choices, list) and bool(choices)
        )

    @_private_sdk_request()
    def commit(self, target: DeploymentTarget) -> None:
        slot = self.slots.load(self.project_id)
        assert slot.tracer is not None
        if target.tracer_resource_id is not None:
            current = self._active_target(slot)
            if (
                current.resource_id == target.resource_id
                and current.tracer_resource_id == target.tracer_resource_id
                and current.model_uri == target.model_uri
            ):
                finish_cutover_release(
                    self.projects, self.slots, slot, owner_user_id=self.context.user_id
                )
                return
            self._require_candidate_tracer_id(target.tracer_resource_id)
            if current.resource_id == target.resource_id:
                raise DeploymentConflictError("Expected a separate candidate Inference")
        binding, _ = self.platform.serving_binding(target.resource_id)
        inference = self._target_inference(target)
        if binding.model_uri != target.model_uri:
            raise ValueError("Inference weights changed before deployment commit")
        config = slot.serving_inference_create
        if config is not None:
            config = config.model_copy(
                update={
                    "model_path": target.model_uri,
                    "model_name": inference.model_name,
                }
            )
        health = RuntimeHealth(status="healthy", checked_at=utc_now())
        tracer = slot.tracer.model_copy(
            update={
                "target_inference_resource_id": target.resource_id,
                "health": health,
            }
        )
        batch_execution_available = slot.batch_execution_available
        release_id = slot.active_release_id
        previous_release_id = None
        if target.tracer_resource_id is not None:
            if not _same_endpoint(binding.endpoint, target.endpoint):
                raise ValueError("Inference endpoint changed before deployment commit")
            tracer = self._paired_tracer_runtime(target, inference.model_name, health)
            batch_execution_available = self._paired_batch_access(tracer)
            release = self._paired_release(slot)
            if release_id != release.release_id:
                assert release_id is not None
                stage_cutover_release(self.projects, release, release_id)
                previous_release_id, release_id = release_id, release.release_id
        committed = self.slots.save(
            slot.model_copy(
                update={
                    "status": "ready",
                    "error": None,
                    "updated_at": utc_now(),
                    "serving_inference": ServingInferenceRuntime(
                        **binding.model_dump(), health=health
                    ),
                    "serving_inference_create": config,
                    "tracer": tracer,
                    "batch_execution_available": batch_execution_available,
                    "baseline": None,
                    "active_release_id": release_id,
                    "deployment_previous_release_id": previous_release_id,
                }
            )
        )
        finish_cutover_release(
            self.projects, self.slots, committed, owner_user_id=self.context.user_id
        )

    def _paired_tracer_runtime(
        self, target: DeploymentTarget, model_name: str | None, health: RuntimeHealth
    ) -> TracerRuntime:
        resource_id = target.tracer_resource_id
        assert resource_id is not None
        job = self.platform.client.echomind.get_job(resource_id)
        if (
            job.job_id != resource_id
            or job.status.lower() not in _READY_STATES
            or not job.secret_key
            or not _same_endpoint(job.api_url, target.endpoint)
            or job.origin_model != model_name
            or job.time_per_round is None
        ):
            raise ValueError("Candidate Tracer no longer matches the verified stack")
        return TracerRuntime(
            project_owned=True,
            resource_id=resource_id,
            endpoint=self.platform.endpoint(resource_id),
            admin_secret_ref=f"secret://echomind/{resource_id}/admin",
            proxy_secret_ref=f"secret://echomind/{resource_id}/proxy",
            target_inference_resource_id=target.resource_id,
            custom_runtime_script_path=job.custom_runtime_script_path,
            buffer_config=TracerBufferConfig.model_validate(
                {
                    "batch_size": job.training_batch_size,
                    "trajectory_buffer_size": job.trajectory_buffer_size,
                    "time_per_round_seconds": max(1, int(float(job.time_per_round))),
                    "training_save_path": job.training_save_path,
                }
            ),
            health=health,
        )

    def _paired_batch_access(self, tracer: TracerRuntime) -> bool:
        resource_id = tracer.resource_id
        assert resource_id is not None
        schedule = FileBatchScheduleStore(self.slots.projects_root).load(
            self.project_id
        )
        if self.cipher is not None:
            key = self.platform.batch_admin_key(resource_id)
            if key and self.platform.verify_batch_admin(
                resource_id=resource_id, admin_key=key
            ):
                save_tracer_admin_key(
                    projects_root=self.slots.projects_root,
                    project_id=self.project_id,
                    resource_id=resource_id,
                    key=key,
                    cipher=self.cipher,
                    candidate=True,
                )
                return True
        if schedule is not None and schedule.config.enabled:
            raise PairedCutoverConflict(
                "Scheduled batches need verified candidate Tracer admin access"
            )
        return is_platform_tracer_script(
            self.project_id, tracer.custom_runtime_script_path
        )

    @_private_sdk_request()
    def release_stack(
        self,
        target: DeploymentTarget,
        *,
        protected: DeploymentTarget,
        inference_name: str | None,
        tracer_name: str | None,
    ) -> bool:
        inference_ids, tracer_ids = self._reserved_resource_ids(protected)
        if not re.fullmatch(_RESOURCE_ID_PATTERN, target.resource_id):
            return False
        tracer_id = target.tracer_resource_id
        if tracer_id is not None and (
            not re.fullmatch(_RESOURCE_ID_PATTERN, tracer_id) or tracer_id in tracer_ids
        ):
            return False
        inference_api = self.platform.client.inference
        inference = _read_resource(inference_api.get_job, target.resource_id)
        if inference is not None and (
            inference.id != target.resource_id
            or inference.model_path != target.model_uri
            or (inference_name is not None and inference.name != inference_name)
            or (
                target.endpoint is not None
                and not _same_endpoint(inference.endpoint_url, target.endpoint)
            )
        ):
            return False
        if tracer_id is not None and not self._retire_tracer(
            target, tracer_id, tracer_name
        ):
            return False
        if inference is None:
            return True
        former_tracer_id = tracer_id if tracer_name is None else None
        if target.resource_id in inference_ids or self._inference_has_tracer(
            inference, former_tracer_id
        ):
            return False
        return _remove_resource(
            inference_api.delete, inference_api.get_job, target.resource_id
        )

    @_private_sdk_request()
    def offline(self, slot: RuntimeSlot, *, switched: bool) -> None:
        """Release only proven, unshared resources. A missing job is a safe retry."""
        serving, tracer = slot.serving_inference, slot.tracer
        shared_inference, shared_tracer = set(), set()
        for path in self.slots.projects_root.glob("*/runtime_slot.json"):
            if path.parent.name == self.project_id:
                continue
            other = self.slots.load(path.parent.name)
            if other.serving_inference:
                shared_inference.add(other.serving_inference.resource_id)
            if other.tracer:
                shared_tracer.add(other.tracer.resource_id)
                shared_inference.add(other.tracer.target_inference_resource_id)
        if tracer and (tid := tracer.resource_id) and tid not in shared_tracer:
            api = self.platform.client.echomind
            job = _read_resource(api.get_job, tid)
            if job and (
                tracer.project_owned is True
                or (
                    tracer.project_owned is None
                    and (switched or job.name == f"echomind-project-{self.project_id}")
                )
            ):
                if job.job_id != tid or (
                    job.api_url
                    and serving
                    and not _same_endpoint(job.api_url, serving.endpoint)
                ):
                    raise DeploymentConflictError("Tracer binding changed")
                if not _remove_resource(api.delete, api.get_job, tid):
                    raise DeploymentConflictError("Tracer is still stopping")
        if (
            serving
            and (iid := serving.resource_id)
            and iid not in shared_inference
            and (slot.serving_inference_create or switched)
        ):
            inference = self.platform.client.inference
            live = _read_resource(inference.get_job, iid)
            if live:
                if live.id != iid or live.model_path != serving.model_uri:
                    raise DeploymentConflictError("Inference binding changed")
                if self._inference_has_tracer(live, None):
                    raise DeploymentConflictError(
                        "Inference is still referenced by a Tracer"
                    )
                if not _remove_resource(inference.delete, inference.get_job, iid):
                    raise DeploymentConflictError("Inference is still stopping")

    def _reserved_resource_ids(
        self, protected: DeploymentTarget
    ) -> tuple[set[str], set[str]]:
        inference_ids = {protected.resource_id}
        tracer_ids = (
            {protected.tracer_resource_id} if protected.tracer_resource_id else set()
        )
        for path in self.slots.projects_root.glob("*/runtime_slot.json"):
            slot = self.slots.load_optional(path.parent.name)
            if slot is None:
                continue
            if slot.serving_inference and slot.serving_inference.resource_id:
                inference_ids.add(slot.serving_inference.resource_id)
            if slot.tracer:
                if slot.tracer.resource_id:
                    tracer_ids.add(slot.tracer.resource_id)
                if slot.tracer.target_inference_resource_id:
                    inference_ids.add(slot.tracer.target_inference_resource_id)
        return inference_ids, tracer_ids

    def _retire_tracer(
        self, target: DeploymentTarget, resource_id: str, name: str | None
    ) -> bool:
        api = self.platform.client.echomind
        tracer = _read_resource(api.get_job, resource_id)
        if tracer is None:
            return True
        if tracer.job_id != resource_id or (name is not None and tracer.name != name):
            return False
        if name is None and tracer.status.lower() == "stopped":
            # Its buffer is inaccessible while stopped. Preserve the job and its data.
            return True
        if not (name is not None and tracer.api_url is None) and not _same_endpoint(
            tracer.api_url, target.endpoint
        ):
            return False
        if name is None:
            collection = self._tracer_collection_status(tracer)
            if collection is None or self._has_pending_traces(collection):
                return False
        return _remove_resource(api.delete, api.get_job, resource_id)

    def _tracer_collection_status(
        self, tracer: EchoMindJobResponse
    ) -> TracerCollectionStatus | None:
        if not tracer.secret_key:
            return None
        try:
            status = HttpTracerAcquisitionTransport(timeout_seconds=5).status(
                endpoint=self.platform.endpoint(tracer.job_id),
                access_key=tracer.secret_key,
            )
        except (AcquisitionRuntimeError, ValueError):
            return None
        fields = {"held", "collected_data_size", "ready_count", "inflight_count"}
        return status if fields <= status.model_fields_set else None

    @staticmethod
    def _has_pending_traces(status: TracerCollectionStatus) -> bool:
        return any(
            (
                status.held,
                status.collected_data_size,
                status.ready_count,
                status.inflight_count,
            )
        )

    def _inference_has_tracer(
        self, inference: InferenceJobResponse, former_tracer_id: str | None
    ) -> bool:
        return any(
            _same_endpoint(tracer.api_url, inference.endpoint_url)
            if tracer.api_url
            else bool(
                inference.model_name and tracer.origin_model == inference.model_name
            )
            for tracer in self.platform.client.echomind.list()
            if not (
                tracer.job_id == former_tracer_id and tracer.status.lower() == "stopped"
            )
        )

    @_private_sdk_request()
    def release_candidate(
        self, target: DeploymentTarget, *, name: str, previous: DeploymentTarget
    ) -> bool:
        slot = self.slots.load(self.project_id)
        protected = {previous.resource_id}
        if slot.serving_inference is not None and slot.serving_inference.resource_id:
            protected.add(slot.serving_inference.resource_id)
        if slot.tracer is not None and slot.tracer.target_inference_resource_id:
            protected.add(slot.tracer.target_inference_resource_id)
        if target.resource_id in protected:
            return False
        try:
            job = self.platform.client.inference.get_job(target.resource_id)
        except PyroMindAPIError as exc:
            if exc.status_code == 404:
                return True
            raise
        if (
            job.id != target.resource_id
            or job.name != name
            or job.model_path != target.model_uri
        ):
            return False
        tracer = self.platform.client.echomind.get_job(self._tracer_id())
        endpoint = (job.endpoint_url or target.endpoint or "").rstrip("/")
        if tracer.origin_model == job.model_name or (
            endpoint
            and (tracer.api_url or "").rstrip("/").removesuffix("/v1")
            == endpoint.removesuffix("/v1")
        ):
            return False
        self.platform.client.inference.delete(target.resource_id)
        try:
            self.platform.client.inference.get_job(target.resource_id)
        except PyroMindAPIError as exc:
            if exc.status_code == 404:
                return True
            raise
        return False


def _same_endpoint(left: str | None, right: str | None) -> bool:
    return bool(left and right) and (left or "").rstrip("/").removesuffix("/v1") == (
        right or ""
    ).rstrip("/").removesuffix("/v1")


def _read_resource[Resource](
    get: Callable[[str], Resource], resource_id: str
) -> Resource | None:
    try:
        return get(resource_id)
    except PyroMindAPIError as exc:
        if exc.status_code != 404:
            raise
        return None


def _remove_resource(
    delete: Callable[[str], None], get: Callable[[str], object], resource_id: str
) -> bool:
    try:
        delete(resource_id)
    except PyroMindAPIError as exc:
        if exc.status_code != 404:
            raise
    return _read_resource(get, resource_id) is None


@contextmanager
def build_manual_deployment_service(
    *,
    projects_root: Path | str,
    project_id: str,
    context: RequestContext,
    credential_store: RuntimeCredentialStore | None,
    resolve_candidate: CandidateResolver,
    cipher: Cipher | None = None,
) -> Iterator[ManualDeploymentService]:
    root = Path(projects_root)
    project = ProjectStore(root).load(project_id, owner_user_id=context.user_id)
    if context.x_cluster:
        ProjectStore(root).require_cluster(project, context.x_cluster)
    if not project.project.cluster:
        raise ValueError("Project cluster must be selected before deployment")
    route = platform_cluster_route(project.project.cluster)
    env, _ = platform_cluster_target(route)
    refresh_runtime_access(credential_store, project, context)
    key = credential_store.load(context.user_id, route) if credential_store else None
    if not key:
        token = platform_request_token(context)
        if not token:
            raise EvaluationStorageUnavailableError(
                "Current owner credentials are required for deployment"
            )
        headers = {
            name: value
            for name, value in (
                ("cookie", context.cookie),
                ("authorization", context.authorization),
                ("x-cluster", route),
            )
            if value
        }
        key = get_api_key(env, token, headers, timeout=5)
    platform = EchoMindTracerProvider(
        client=get_pyromind_api_client(
            env=env, cluster=route, api_key=key, max_retries=0
        ),
        cluster=route,
    )
    try:
        yield ManualDeploymentService(
            ProjectDeploymentStore(root),
            PlatformDeploymentProvider(
                projects_root=root,
                project_id=project_id,
                context=context,
                platform=platform,
                resolve_candidate=resolve_candidate,
                cipher=cipher,
            ),
        )
    finally:
        platform.client.close()
