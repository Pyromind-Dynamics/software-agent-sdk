import json
from collections.abc import Iterable
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from pyromind_agent_server.echomind_consolidation import _approved_path
from pyromind_agent_server.echomind_projects import ProjectInfo
from pyromind_agent_server.echomind_publication import PublishedGraph
from pyromind_agent_server.echomind_runtime_slots import (
    RuntimeSlotSetupRequest,
    RuntimeSlotStore,
    ServingInferenceCreateConfig,
    TracerCreateConfig,
)
from pyromind_agent_server.echomind_sample_batch import training_recipe
from pyromind_agent_server.echomind_storage import (
    canonical_sha256,
    canonical_uuid,
    project_directory,
    read_model,
    write_model,
)
from pyromind_runtime.application.sdk_workflow_archive import _validator_details
from pyromind_runtime.domain.echomind_resources import (
    DEFAULT_TRACER_BATCH_SIZE,
    RuntimeModelPreparationArguments,
    RuntimeModelPreparationPlan,
    RuntimeResourceProposalArguments,
    TracerBatchRecommendation,
    recommend_tracer_batch,
)
from pyromind_runtime.domain.persisted_payload import validate_persisted_payload
from pyromind_runtime.domain.snapshot import TimelineOperation
from pyromind_runtime.domain.storage_paths import normalize_workspace_path
from pyromind_runtime.domain.versions import fingerprint


class RuntimeResourceProposal(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    project_id: str
    release_id: str
    setup: RuntimeSlotSetupRequest
    digest: str


def runtime_resource_base_model(release: PublishedGraph) -> str:
    training = [node for node in release.nodes if node.type == "train"]
    if len(training) != 1:
        raise ValueError("Specify model_path: the approved plan needs one base model.")
    node = training[0]
    source = node.inputs.get("base_model")
    if source is not None and source.binding.kind == "literal":
        path = source.binding.value
        if not isinstance(path, str):
            raise ValueError("The approved base_model must be a Storage model path.")
        return normalize_workspace_path(path, field="base_model")
    path = _approved_path(node, names={"base_model"})
    assert path is not None
    return path


def freeze_model_preparation_plan(
    source: RuntimeModelPreparationArguments,
    text: str | None,
    operations: Iterable[object],
) -> RuntimeModelPreparationPlan:
    digest = Path(source.workflow_path).stem
    if not any(
        isinstance(operation, TimelineOperation)
        and operation.category == "tool"
        and operation.name == "validate_workflow_dsl"
        and operation.status == "completed"
        and not operation.error_code
        and (details := _validator_details(operation)) is not None
        and details.get("validated_workflow_path") == source.workflow_path
        and details.get("sha256") == digest
        for operation in operations
    ):
        raise ValueError(
            "Model preparation requires this conversation's successful "
            "validate_workflow_dsl receipt. Validate the workflow before proposing."
        )
    if text is None:
        raise ValueError("The validated model preparation graph is unavailable.")
    try:
        workflow = json.loads(text)
    except ValueError:
        raise ValueError(
            "The validated model preparation graph must be JSON."
        ) from None
    if (
        not isinstance(workflow, dict)
        or not isinstance(workflow.get("nodes"), list)
        or not isinstance(workflow.get("edges"), list)
        or fingerprint(workflow) != digest
    ):
        raise ValueError("Model preparation must match the validated graph digest.")
    validate_persisted_payload(workflow)
    return RuntimeModelPreparationPlan(
        **source.model_dump(), workflow_sha256=digest, workflow=workflow
    )


def _tracer_batch_recommendation(release: PublishedGraph) -> TracerBatchRecommendation:
    try:
        recipe = training_recipe(release.nodes)
    except ValueError:
        recipe = None
    return recommend_tracer_batch(
        recipe, filtered=any(node.type == "dataset" for node in release.nodes)
    )


def _tracer_buffer(
    root: Path, release: PublishedGraph, arguments: RuntimeResourceProposalArguments
) -> tuple[int, int]:
    slot = RuntimeSlotStore(root).load_optional(release.project_id)
    tracer = slot.tracer if slot else None
    if (
        tracer
        and tracer.resource_id
        and arguments.tracer_id in (None, tracer.resource_id)
    ):
        config = tracer.buffer_config
        return config.batch_size, config.trajectory_buffer_size
    size = arguments.batch_size
    if size is None:
        size = (
            DEFAULT_TRACER_BATCH_SIZE
            if arguments.tracer_id
            else _tracer_batch_recommendation(release).batch_size
        )
    return size, size * 3


def inspect_runtime_resources(
    root: Path, project: ProjectInfo, release: PublishedGraph
) -> dict:
    project_id = project.project.project_id
    proposal = read_runtime_resource_proposal(root, project_id, release.release_id)
    slot = RuntimeSlotStore(root).load_optional(project_id)
    try:
        base = runtime_resource_base_model(release)
    except ValueError:
        base = None
    return {
        "status": "inspected",
        "project_id": project_id,
        "release_id": release.release_id,
        "approved_base_model_path": base,
        "tracer_batch_recommendation": _tracer_batch_recommendation(
            release
        ).model_dump(),
        "proposal": proposal.model_dump(
            mode="json", exclude={"setup": {"model_preparation": {"workflow"}}}
        )
        if proposal is not None
        else None,
        "runtime_slot": slot.model_dump(
            mode="json", exclude={"model_preparation": {"workflow"}}
        )
        if slot is not None
        else None,
    }


def prepare_runtime_resources(
    root: Path,
    project: ProjectInfo,
    release: PublishedGraph,
    arguments: RuntimeResourceProposalArguments,
    *,
    workflow_plan: RuntimeModelPreparationPlan | None = None,
) -> RuntimeResourceProposal:
    if arguments.action != "propose":
        raise ValueError("Use inspect_runtime_resources to inspect the current setup.")
    assert arguments.model_name is not None
    if arguments.model_preparation is not None:
        if workflow_plan is None:
            raise ValueError(
                "Load and freeze the validated model preparation graph "
                "before proposing."
            )
        if (
            workflow_plan.workflow_path != arguments.model_preparation.workflow_path
            or workflow_plan.output_model_path
            != arguments.model_preparation.output_model_path
        ):
            raise ValueError("The frozen model preparation differs from the proposal.")
        workflow_plan = RuntimeModelPreparationPlan.model_validate(
            workflow_plan.model_dump()
        )
        validate_persisted_payload(workflow_plan.workflow)
    elif workflow_plan is not None:
        raise ValueError("The proposal must explicitly include model_preparation.")
    if release.publication_mode != "production":
        raise ValueError(
            "Review the execution plan before configuring runtime resources."
        )
    if arguments.inference_id is None:
        if not arguments.gpu_card:
            raise ValueError("Provide the GPU type for Inference.")
        if arguments.tracer_id:
            raise ValueError(
                "An existing Tracer requires its current Inference job ID."
            )
        inference = ServingInferenceCreateConfig(
            model_path=arguments.model_path or runtime_resource_base_model(release),
            model_name=arguments.model_name,
            gpu_card=arguments.gpu_card,
        )
    else:
        if arguments.model_path or arguments.gpu_card:
            raise ValueError(
                "Choose either an existing Inference or a model to deploy."
            )
        inference = None
    project_id = canonical_uuid(project.project.project_id, kind="project")
    batch_size, buffer_size = _tracer_buffer(root, release, arguments)
    setup = RuntimeSlotSetupRequest(
        serving_inference_id=arguments.inference_id,
        serving_inference_create=inference,
        model_preparation=workflow_plan,
        attach_existing_tracer_id=arguments.tracer_id,
        tracer=TracerCreateConfig(
            origin_model=arguments.model_name,
            training_model=arguments.model_name,
            training_batch_size=batch_size,
            trajectory_buffer_size=buffer_size,
            time_per_round_seconds=60,
            training_rounds=1,
            training_save_path=f"/workspace/.pyromind-agent/runtime/{project_id}/models",
        ),
    )
    data = {
        "project_id": project_id,
        "release_id": release.release_id,
        "setup": setup.model_dump(mode="json"),
    }
    proposal = RuntimeResourceProposal.model_validate(
        {**data, "digest": canonical_sha256(data)}
    )
    write_model(_proposal_path(root, project_id), proposal)
    return proposal


def read_runtime_resource_proposal(
    root: Path, project_id: str, release_id: str
) -> RuntimeResourceProposal | None:
    try:
        proposal = read_model(_proposal_path(root, project_id), RuntimeResourceProposal)
    except FileNotFoundError:
        return None
    if (
        proposal.project_id != canonical_uuid(project_id, kind="project")
        or proposal.release_id != release_id
        or proposal.digest
        != canonical_sha256(
            proposal.model_dump(mode="json", exclude={"digest"}, exclude_unset=True)
        )
    ):
        return None
    return proposal


def _proposal_path(root: Path, project_id: str) -> Path:
    return project_directory(root, project_id) / "runtime_resource_proposal.json"
