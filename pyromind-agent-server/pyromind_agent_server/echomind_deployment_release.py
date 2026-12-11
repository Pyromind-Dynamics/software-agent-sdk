from __future__ import annotations

from uuid import NAMESPACE_URL, uuid5

from pyromind_agent_server.echomind_consolidation import _with_serving_model_replay
from pyromind_agent_server.echomind_projects import (
    SERVING_MODEL_INPUT,
    ProjectNode,
    ProjectNodeInputBinding,
)
from pyromind_agent_server.echomind_publication import (
    PublicationValidationError,
    PublishedGraph,
    _serving_model_issues,
)
from pyromind_agent_server.echomind_storage import canonical_sha256, canonical_uuid
from pyromind_runtime.domain.echomind_deployments import DeploymentConflictError
from pyromind_runtime.domain.native_evaluation import FrozenNativeEvaluation
from pyromind_runtime.domain.storage_paths import normalize_workspace_path


def deployment_training_release(
    published: PublishedGraph, *, published_by: str
) -> PublishedGraph:
    """Prepare an immutable serving-model revision from a verified release."""
    if published.publication_mode != "production":
        raise DeploymentConflictError("Model deployment requires a production release.")
    if published.content_sha256 != published.compute_content_sha256():
        raise DeploymentConflictError(
            "The active release content digest does not match."
        )

    training = [node for node in published.nodes if node.type == "train"]
    evaluators = [node for node in published.nodes if node.type == "evaluator"]
    if len(training) != 1 or len(evaluators) != 1:
        raise DeploymentConflictError(
            "Model deployment requires one Train and one Eval stage."
        )
    (train,) = training
    (evaluator,) = evaluators

    slot = ProjectNodeInputBinding(kind="runtime_slot", name=SERVING_MODEL_INPUT)
    train_base = train.inputs.get("base_model")
    eval_base = evaluator.inputs.get("base_model")
    if train_base is None or eval_base is None:
        raise DeploymentConflictError("Train and Eval must declare a base_model input.")
    if all(
        base.binding.kind == "runtime_slot" and base.binding.name == SERVING_MODEL_INPUT
        for base in (train_base, eval_base)
    ):
        if issues := _serving_model_issues(
            published.nodes, published.publication_mode, check_workflow=True
        ):
            raise DeploymentConflictError(issues[0].message)
        return published

    _require_frozen_evaluation(published, evaluator)
    base_model = _fixed_base_model(train_base.binding)
    if _fixed_base_model(eval_base.binding) != base_model:
        raise DeploymentConflictError(
            "The published Train and Eval base models differ."
        )
    config = train.config.get("train_runtime")
    if not isinstance(config, dict):
        raise DeploymentConflictError(
            "The active release has no frozen Train workflow."
        )
    try:
        train_runtime = _with_serving_model_replay(config, base_model)
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise DeploymentConflictError(
            "The archived Train workflow has no verifiable serving-model binding."
        ) from exc

    promoted_nodes = {
        train.id: train.model_copy(
            update={
                "config": {**train.config, "train_runtime": train_runtime},
                "inputs": {
                    **train.inputs,
                    "base_model": train_base.model_copy(
                        update={"binding": slot, "required": True}
                    ),
                },
            }
        ),
        evaluator.id: evaluator.model_copy(
            update={
                "inputs": {
                    **evaluator.inputs,
                    "base_model": eval_base.model_copy(
                        update={"binding": slot, "required": True}
                    ),
                }
            }
        ),
    }
    nodes = [promoted_nodes.get(node.id, node) for node in published.nodes]
    signature = canonical_sha256(
        {
            "previous_release": published.content_sha256,
            "nodes": [node.model_dump(mode="json") for node in nodes],
            "published_by": published_by,
        }
    )
    release_id = str(uuid5(NAMESPACE_URL, f"echomind-deployment-training:{signature}"))
    try:
        return PublishedGraph.build(
            release_id=release_id,
            project_id=published.project_id,
            source_graph_id=published.source_graph_id,
            source_graph_digest=published.source_graph_digest,
            runtime_requirements=published.runtime_requirements,
            promotion_policy=published.promotion_policy,
            publication_mode=published.publication_mode,
            nodes=nodes,
            edges=published.edges,
            published_by=published_by,
            published_at=published.published_at,
            adopted_debug_run=published.adopted_debug_run,
        )
    except PublicationValidationError as exc:
        raise DeploymentConflictError(exc.issues[0].message) from exc


def _fixed_base_model(binding: ProjectNodeInputBinding) -> str:
    if binding.kind != "literal" or not isinstance(binding.value, str):
        raise DeploymentConflictError(
            "This release needs a fixed Storage base model or the serving-model slot."
        )
    try:
        return normalize_workspace_path(binding.value, field="base_model")
    except ValueError as exc:
        raise DeploymentConflictError(
            "The fixed base model is not a Storage path."
        ) from exc


def _require_frozen_evaluation(
    published: PublishedGraph, evaluator: ProjectNode
) -> None:
    config = evaluator.config.get("evaluator_runtime")
    if (
        not isinstance(config, dict)
        or config.get("provider") != "pyromind.platform.evaluation"
        or config.get("checkpoint_mode") != "all_saved"
    ):
        raise DeploymentConflictError(
            "Following the serving model requires a frozen native checkpoint Eval."
        )
    try:
        frozen = FrozenNativeEvaluation.model_validate(config.get("native_evaluation"))
        same_project = canonical_uuid(
            frozen.project_id, kind="project"
        ) == canonical_uuid(published.project_id, kind="project")
    except ValueError as exc:
        raise DeploymentConflictError("The frozen native Eval is invalid.") from exc
    if not same_project:
        raise DeploymentConflictError(
            "The frozen native Eval belongs to a different Project."
        )
