"""Bind owned SDK task facts to the existing version and Recipe records."""

from __future__ import annotations

import asyncio
import json
import re
import shlex
from collections.abc import Awaitable, Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import datetime
from http.cookies import SimpleCookie
from pathlib import PurePosixPath

from pydantic import BaseModel, ConfigDict, Field

from pyromind_common.platform.checkpoint_graph import (
    CHECKPOINT_TRAINER_TYPES,
    CheckpointProducer,
    checkpoint_producer,
    has_checkpoint_trainer,
)
from pyromind_common.platform.credentials import (
    is_dataset_key_parameter,
    matches_bound_profile_command,
)
from pyromind_common.platform.llm_config import (
    dataflow_command_node,
    dataflow_llm_config,
)
from pyromind_common.platform.recipe import (
    RecipeAsset,
    compose_recipe,
    matches_dataset_command,
    read_prepared_dataset_recipe,
)
from pyromind_common.platform.reward_worker import portable_reward_config
from pyromind_common.platform.workflow_replay import (
    ReplayBinding,
    detach_replay_declaration,
    prepare_replay_binding,
    strip_studio_out_id,
    validate_replay_binding,
)
from pyromind_common.tools.utils.training_source import node_id
from pyromind_runtime.application.model_evaluation_plan import (
    CHECKPOINT_COLLECTIONS,
    SDKInferenceNode,
    frozen_checkpoint_training,
    planned_lora_bases,
    requires_lora_merge,
    sdk_evaluation_node,
    sdk_inference_paths,
    validate_evaluation_inputs,
)
from pyromind_runtime.application.plan_execution import (
    DatasetRetrySource,
    delivery_rows,
    recover_plan_delivery_rows,
)
from pyromind_runtime.application.versions import Versions, unique_input_version
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.experiment_execution import ExperimentExecutionView
from pyromind_runtime.domain.persisted_payload import validate_persisted_payload
from pyromind_runtime.domain.preparation import ProjectView
from pyromind_runtime.domain.sft_reader import archived_sft_input, training_reader
from pyromind_runtime.domain.snapshot import (
    ConversationSnapshot,
    ExternalTaskState,
    TimelineOperation,
)
from pyromind_runtime.domain.storage_paths import (
    StoragePathError,
    from_storage_api_path,
    normalize_workspace_path,
    to_storage_api_path,
)
from pyromind_runtime.domain.task_correlation import (
    ProjectTaskReference,
    TaskCorrelation,
)
from pyromind_runtime.domain.versions import (
    ArtifactVersion,
    RunSource,
    canonical,
    fingerprint,
)
from pyromind_runtime.domain.workflow_execution import (
    TRAINING_NODE_TYPES,
    DatasetRecipeReceipt,
    EvaluationNodeRegistration,
    WorkflowExecutionRequest,
)
from pyromind_runtime.infrastructure.file_product_store import FileProductStore
from pyromind_runtime.ports.storage import (
    EvaluationStorageMissingError,
    EvaluationStorageUnavailableError,
    EvidenceRangeReader,
    WorkflowStorageReader,
)


type AcceptedNodeOutputReader = Callable[
    [str, str, str, RequestContext], Awaitable[str | None]
]


class _ExecutionMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    task_id: str = Field(min_length=1)
    workflow: JsonObject
    code: str | None = None
    output_dir: str | None = None
    dataset_recipe: DatasetRecipeReceipt | None = None
    replay_binding: ReplayBinding | None = None


_CREDENTIAL_ASSIGNMENT = re.compile(
    r"\b(?:WANDB_API_KEY|DF_API_KEY|PYROMIND_API_KEY|PYROMIND_AUTH_TOKEN|LLM_AUTH_TOKEN)"
    r"\s*=\s*(['\"]?)([^\s;'\"]+)"
)


class WorkerCredentialsInSdkMetadata(ValueError):
    pass


def _studio_node_id(value: object) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError("Invalid Studio node identity")
    node_id = str(value)
    if not node_id.strip():
        raise ValueError("Invalid Studio node identity")
    return node_id


def portable_sdk_workflow(workflow: JsonObject) -> JsonObject:
    """Remove Studio's task annotations and resolved values of connected inputs."""
    result, _ = detach_replay_declaration(workflow)
    result = strip_studio_out_id(result)
    nodes, edges = result.get("nodes"), result.get("edges")
    if not isinstance(nodes, list) or not nodes or not isinstance(edges, list):
        raise ValueError("Studio returned no executable graph")
    configs = {}
    for node in nodes:
        if not isinstance(node, dict) or not isinstance(data := node.get("data"), dict):
            raise ValueError("Invalid Studio node")
        node.pop("inputs_values", None)
        node.pop("outputs_values", None)
        node_id = _studio_node_id(node.get("id"))
        if node_id in configs:
            raise ValueError("Invalid Studio node identity")
        node["id"] = node_id
        if not isinstance(data.get("nodeType"), str):
            raise ValueError("Missing Studio node type")
        props = node.get("properties")
        if isinstance(props, dict):
            props.pop("dystatus", None)
            if not props:
                node.pop("properties")
        config = data.get("config", {})
        if not isinstance(config, dict):
            raise ValueError("Invalid Studio node configuration")
        configs[node_id] = config
        if data["nodeType"] in {
            "WandbConfigBuilderNode",
            "PyroMindWandbConfigBuilderNode",
        }:
            key = config.get("wandb_api_key")
            if key is not None and not isinstance(key, str):
                raise ValueError("Invalid W&B credential reference")
            if key and not (
                data["nodeType"] == "PyroMindWandbConfigBuilderNode"
                and key == "Auto-fill"
            ):
                config["wandb_api_key"] = "WANDB_API_KEY"
        if data["nodeType"] == "RewardItemBuilderCustomNode":
            portable_reward_config(config)
        if data["nodeType"] == "LLMConfigBuilderNode":
            key = config.get("api_key")
            if key is not None and not isinstance(key, str):
                raise ValueError("Invalid LLM credential reference")
            if config.get("source") == "TokenPlan" and key:
                config["api_key"] = "Auto-fill"
            elif config.get("source") == "Custom":
                config.pop("api_key", None)
    for edge in edges:
        if not isinstance(edge, dict):
            raise ValueError("Invalid Studio edge")
        source = _studio_node_id(edge.get("source"))
        target = _studio_node_id(edge.get("target"))
        if source not in configs or target not in configs:
            raise ValueError("Invalid Studio edge")
        edge.update(source=source, target=target)
        handle = edge.get("targetHandle")
        if isinstance(handle, str) and handle:
            configs[edge["target"]].pop(handle, None)
    extra = result.get("extra")
    if isinstance(extra, dict):
        extra.pop("customType", None)
        extra.pop("taskId", None)
        if not extra:
            result.pop("extra")
    return result


def _dataset_worker_config(workflow: JsonObject) -> JsonObject | None:
    try:
        _, config = dataflow_command_node(workflow)
    except ValueError:
        return None
    return config


def matches_legacy_dataset_workflow(
    validated: JsonObject, accepted: JsonObject
) -> bool:
    """Check the whole graph while allowing the legacy profile transport binding."""
    validated = portable_sdk_workflow(validated)
    accepted = portable_sdk_workflow(accepted)
    declared_config = _dataset_worker_config(validated)
    accepted_config = _dataset_worker_config(accepted)
    if declared_config is None or accepted_config is None:
        return False
    declared = declared_config.get("command")
    actual = accepted_config.get("command")
    if (
        not isinstance(declared, str)
        or not isinstance(actual, str)
        or not matches_bound_profile_command(declared, actual)
    ):
        return False
    accepted_config["command"] = declared
    return validated == accepted


def _validate_metadata(request: _ExecutionMetadata, context: RequestContext) -> None:
    workflow = request.workflow
    nodes = workflow.get("nodes")
    if not isinstance(nodes, list) or not isinstance(workflow.get("edges"), list):
        raise ValueError("Supply the actual validated SDK workflow")
    commands = [request.code] if request.code else []
    for node in nodes:
        if not isinstance(node, dict):
            raise ValueError("Invalid workflow node")
        data = node.get("data")
        if not isinstance(data, dict):
            raise ValueError("Invalid workflow node data")
        config = data.get("config", {})
        validate_persisted_payload({"nodeType": data.get("nodeType"), "config": config})
        if isinstance(config, dict):
            command = config.get("command")
            if isinstance(command, str):
                if request.dataset_recipe and read_prepared_dataset_recipe(command):
                    command = command.partition("\n")[2]
                commands.append(command)
    validate_persisted_payload(workflow.get("execution_argos", []))
    if request.dataset_recipe is not None:
        validate_persisted_payload(request.dataset_recipe.model_dump())
        commands.append(request.dataset_recipe.command_template)
    if request.replay_binding is not None:
        binding = request.replay_binding
        validate_persisted_payload(binding.model_dump(mode="json"))
        for path in binding.assets:
            if not path.startswith("/workspace/"):
                raise ValueError("replay_binding.assets requires /workspace/ paths")
            normalize_workspace_path(path, field="replay_binding.assets")
        commands.extend(binding.workflow_templates.values())
        if binding.command_template is not None:
            commands.append(binding.command_template)
    document = request.model_dump_json()
    for command in commands:
        for assignment in _CREDENTIAL_ASSIGNMENT.finditer(command):
            if not assignment[2].startswith("$"):
                raise WorkerCredentialsInSdkMetadata(
                    "Worker credentials cannot be saved in execution metadata"
                )
    secrets = [context.authorization or ""]
    if context.authorization and context.authorization.startswith("Bearer "):
        secrets.append(context.authorization.removeprefix("Bearer "))
    for pair in (context.cookie or "").split(";"):
        name, separator, value = pair.partition("=")
        if separator and name.strip() == "auth_token":
            token = value.strip()
            decoded, _ = SimpleCookie().value_decode(token)
            secrets.extend((token, decoded))
    if any(secret and secret in document for secret in secrets):
        raise ValueError("Request credentials cannot be saved in execution metadata")


def submitted_sdk_dataset_recipe(workflow: JsonObject) -> DatasetRecipeReceipt | None:
    config = _dataset_worker_config(workflow)
    if config is None or not isinstance(command := config.get("command"), str):
        return None
    prepared = read_prepared_dataset_recipe(command)
    if prepared is None:
        return None
    builder = dataflow_llm_config(workflow)
    if builder is not None:
        if not prepared.uses_labeling_gateway:
            raise ValueError("Unexpected Dataset LLM configuration binding")
    elif prepared.uses_labeling_gateway:
        if not isinstance(config.get("param"), str) or not config["param"]:
            raise ValueError("Missing Dataset labeling credential binding")
        config["param"] = "DF_API_KEY"
    elif config.get("param"):
        raise ValueError("Unexpected Dataset command parameter")
    return DatasetRecipeReceipt.model_validate(prepared.model_dump())


def matching_dataset_recipe(
    validated: JsonObject, accepted: JsonObject
) -> DatasetRecipeReceipt | None:
    """Match a Studio graph to its server validation without keeping credentials."""
    if not validated.get("id") or any(
        validated.get(field) != accepted.get(field) for field in ("id", "name")
    ):
        return None
    expected = portable_sdk_workflow(validated)
    actual = portable_sdk_workflow(accepted)
    recipe = submitted_sdk_dataset_recipe(expected)
    if recipe is None or recipe != submitted_sdk_dataset_recipe(actual):
        return None
    if any(expected[field] != actual[field] for field in ("nodes", "edges")):
        return None
    return recipe


class IndependentReplayNeedsStudio(ValueError):
    def __init__(self, task_id: str, cluster: str):
        self.task_id = task_id
        self.cluster = cluster
        super().__init__("独立换批小样需要项目所有者的登录态核对平台实际执行的工作流。")


def _verify_replay_command(workflow: JsonObject, recipe: DatasetRecipeReceipt) -> None:
    config = _dataset_worker_config(workflow)
    command = config.get("command") if isinstance(config, dict) else None
    invalid = ValueError(
        "平台任务未执行这份完整配方的导出、校验和小样条数检查。"
        "请用完整 Dataset 配方提交换批小样。"
    )
    if not isinstance(command, str):
        raise invalid
    before, begin, rest = recipe.command_template.partition("\n(\n")
    processing, end, verification = rest.rpartition("\n)\n")
    if not begin or not end:
        raise invalid
    env = {}
    try:
        for line in before.splitlines():
            if not line.startswith("export "):
                continue
            for item in shlex.split(line)[1:]:
                key, _, value = item.partition("=")
                if key in ("DF_API_URL", "DF_API_BASE_URL", "DF_MODEL_NAME"):
                    env[key] = value
        embedded = submitted_sdk_dataset_recipe(workflow)
        if embedded is not None and embedded != recipe:
            raise invalid
        builder = dataflow_llm_config(workflow)
        if recipe.uses_labeling_gateway and builder is None:
            env["DF_API_KEY"] = "$param"
        expected, expected_command = compose_recipe(
            input_path=recipe.source_path,
            output_dir=recipe.output_directory,
            assets=tuple(
                RecipeAsset.model_validate(asset.model_dump())
                for asset in recipe.assets
            ),
            dataflow_command=processing.format(),
            llm_env=env,
            fixed_validation_path=recipe.fixed_validation_path,
            replay_of_task_id=recipe.replay_of_task_id,
            batch_label_source=recipe.batch_label_source,
            prepared_gateway=recipe.uses_labeling_gateway
            if embedded is not None
            else None,
            development_environment='export DF_API_KEY="$param"',
            train_fields=recipe.train_fields,
            source_fields=recipe.source_fields,
            message_media=recipe.message_media,
            train_uses_validation=recipe.train_uses_validation,
            allow_train_oversampling=recipe.allow_train_oversampling,
            runtime_setup=recipe.runtime_setup,
            llm_config_binding=builder is not None,
            verify_prepared_manifest=' --prepared-manifest "$recipe_input"'
            in verification,
        )
    except (ValueError, KeyError, IndexError):
        raise invalid from None
    if DatasetRecipeReceipt.model_validate(
        expected.model_dump()
    ) != recipe or not matches_dataset_command(command, expected_command, expected):
        raise invalid


def _validate_recipe(
    recipe: DatasetRecipeReceipt,
    output_dir: str,
    store: FileProductStore,
    correlation: TaskCorrelation,
    task_id: str,
) -> None:
    if to_storage_api_path(recipe.output_directory) != to_storage_api_path(output_dir):
        raise ValueError("Recipe output does not match the SDK task output")
    root = PurePosixPath(to_storage_api_path(output_dir), "recipe-assets")
    roles = [asset.role for asset in recipe.assets]
    if len(roles) != len(set(roles)) or not {"pipeline", "export", "verifier"} <= set(
        roles
    ):
        raise ValueError(
            "Recipe needs unique frozen pipeline, export and verifier assets"
        )
    to_storage_api_path(recipe.source_path)
    for asset in recipe.assets:
        path = PurePosixPath(to_storage_api_path(asset.path))
        if not path.is_relative_to(root) or path.parent != root / asset.sha256:
            raise ValueError("Recipe assets must belong to this frozen SDK run")
    if recipe.replay_of_task_id is not None:
        parent = recipe.replay_of_task_id
        snapshot = store.load_snapshot()
        source = next(
            (item for item in snapshot.external_tasks if item.task_id == parent), None
        )
        parent_receipt = next(
            (
                item
                for item in store.load_workflow_execution_requests().values()
                if item.task_id == parent
                and item.status == "submitted"
                and source is not None
                and item.correlation == source.correlation
            ),
            None,
        )
        if (
            parent == task_id
            or source is None
            or source.kind != "data_preparation"
            or source.status != "succeeded"
            or source.graph_run_id is not None
            or any(run.task_id == parent for run in store.load_pipeline_runs().values())
            or parent_receipt is None
            or not parent_receipt.workflow.get("nodes")
            or (
                parent_receipt.dataset_recipe
                and parent_receipt.dataset_recipe.replay_of_task_id
            )
        ):
            raise ValueError(
                "Replay requires a successful Dataset task in this conversation"
            )
        if store.preparation_policy() is not None:
            original = parent_receipt.correlation
            ref = original.execution if original else None
            if not (
                original
                and original.type == "main"
                and ref
                and original.task_kind == "data_preparation"
                and store.verify_task_correlation(original)
                and original.cluster
                and correlation.cluster == original.cluster
                and (correlation.execution is None or correlation.execution == ref)
                and any(
                    run.role_id == "main"
                    and run.project_id == ref.project_id
                    and run.task_id == ref.task_id
                    and run.plan_sequence == ref.plan_sequence
                    and run.plan_attempt == ref.attempt
                    and parent in (run.platform_task_id, *run.platform_task_ids)
                    for run in snapshot.experiment_executions or ()
                )
            ):
                raise PermissionError(
                    "Replay requires its signed Project Dataset receipt"
                )


def bind_sdk_execution_metadata(
    store: FileProductStore,
    versions: Versions,
    arguments: JsonObject,
    context: RequestContext,
    *,
    platform_archive: bool = False,
    accepted_workflow: JsonObject | None = None,
) -> tuple[WorkflowExecutionRequest, str | None]:
    """Record metadata only; a trusted callback must already establish ownership."""
    store.authorize(context.user_id, context.profile_id)
    request = _ExecutionMetadata.model_validate(arguments)
    with store.lock_sdk_submission(request.task_id):
        return _bind_sdk_metadata(
            store, versions, request, context, platform_archive, accepted_workflow
        )


def get_evaluation_registration(
    store: FileProductStore,
    context: RequestContext,
    *,
    task_id: str,
    node_code: str,
) -> EvaluationNodeRegistration | None:
    store.authorize(context.user_id, context.profile_id)
    receipt = store.load_workflow_execution_requests().get("sdk:" + task_id)
    if (
        receipt is None
        or receipt.task_id != task_id
        or receipt.status != "submitted"
        or (correlation := receipt.correlation) is None
        or correlation.type != "main"
        or correlation.task_kind not in {"evaluation", "workflow_run"}
        or not store.verify_task_correlation(correlation)
    ):
        return None
    task = next(
        (
            task
            for task in store.load_snapshot().external_tasks
            if task.task_id == task_id and task.correlation == correlation
        ),
        None,
    )
    if task is None:
        return None
    cluster = task.x_cluster or correlation.cluster
    if context.x_cluster and context.x_cluster != cluster:
        return None
    registered_node, result_dir = (
        receipt.evaluation_node_code,
        receipt.evaluation_output_dir,
    )
    if registered_node is None:
        # Older receipts can still identify the scorer from the frozen graph.
        evaluation = sdk_evaluation_node(receipt.workflow)
        if evaluation is not None:
            registered_node, result_dir = evaluation.node_code, evaluation.output_dir
    if registered_node != node_code or not result_dir:
        return None
    if task.output_dir:
        try:
            if to_storage_api_path(task.output_dir) != to_storage_api_path(result_dir):
                return None
        except StoragePathError:
            return None
    return EvaluationNodeRegistration(
        task_id=task_id, node_code=node_code, result_dir=result_dir, cluster=cluster
    )


def _bind_sdk_metadata(
    store: FileProductStore,
    versions: Versions,
    request: _ExecutionMetadata,
    context: RequestContext,
    platform_archive: bool,
    accepted_workflow: JsonObject | None,
) -> tuple[WorkflowExecutionRequest, str | None]:
    request.workflow, declaration = detach_replay_declaration(request.workflow)
    embedded = submitted_sdk_dataset_recipe(request.workflow)
    if embedded is not None:
        if request.dataset_recipe is not None and request.dataset_recipe != embedded:
            raise ValueError("Dataset recipe differs from the submitted command")
        request.dataset_recipe = embedded
        builder = dataflow_llm_config(request.workflow)
        if (
            builder is not None
            and builder.get("source") == "Custom"
            and isinstance(key := builder.get("api_key"), str)
            and is_dataset_key_parameter(key)
        ):
            builder.pop("api_key")
    if platform_archive:
        request.workflow = portable_sdk_workflow(request.workflow)
        validate_persisted_payload(request.workflow)
    if declaration is not None:
        generated = prepare_replay_binding(request.workflow, **declaration)
        if request.replay_binding is not None and request.replay_binding != generated:
            raise ValueError("Replay binding differs from the submitted declaration")
        request.replay_binding = generated
    _validate_metadata(request, context)
    snapshot = store.load_snapshot()
    task = next(
        (task for task in snapshot.external_tasks if task.task_id == request.task_id),
        None,
    )
    correlation = task.correlation if task is not None else None
    if (
        task is None
        or correlation is None
        or correlation.signature is None
        or correlation.type != "main"
        or not store.verify_task_correlation(correlation)
        or (context.task_origin is not None and context.task_origin.type != "main")
    ):
        raise PermissionError(
            "Wait for a trusted SDK callback confirming this conversation's task; "
            "retry metadata binding without resubmitting"
        )
    reference = correlation.execution
    if (
        reference is None
        and store.preparation_policy() is not None
        and not (request.dataset_recipe and request.dataset_recipe.replay_of_task_id)
    ):
        raise PermissionError(
            "Project metadata needs its signed Project task association"
        )
    if reference is not None and not any(
        run.project_id == reference.project_id
        and run.task_id == reference.task_id
        and run.plan_sequence == reference.plan_sequence
        and run.plan_attempt == reference.attempt
        and task.task_id in (run.platform_task_ids or (run.platform_task_id,))
        for run in snapshot.experiment_executions or ()
    ):
        raise PermissionError("SDK task does not match its Project/task/attempt")
    output_dir = request.output_dir
    evaluation = (
        sdk_evaluation_node(request.workflow)
        if correlation.task_kind in {"evaluation", "workflow_run"}
        else None
    )
    evaluation_dir = None
    if evaluation is not None and evaluation.output_dir:
        evaluation_dir = evaluation.output_dir
        if (
            output_dir is not None
            and from_storage_api_path(output_dir) != evaluation_dir
        ):
            raise ValueError(
                "evaluation output directory does not match the scoring node"
            )
        output_dir = evaluation_dir
    if request.dataset_recipe is not None:
        if correlation.task_kind != "data_preparation" or task.graph_run_id is not None:
            raise ValueError(
                "Dataset Recipe requires a development data-preparation task"
            )
        output_dir = output_dir or request.dataset_recipe.output_directory
        _validate_recipe(
            request.dataset_recipe, output_dir, store, correlation, task.task_id
        )
    if output_dir is not None:
        output_dir = from_storage_api_path(output_dir)
        if task.output_dir is not None and to_storage_api_path(
            task.output_dir
        ) != to_storage_api_path(output_dir):
            raise ValueError("SDK task output directory cannot change")
    identity = "sdk:" + task.task_id
    previous = store.load_workflow_execution_requests().get(identity)
    independently_verified = False
    if reference is None and store.preparation_policy() is not None:
        assert (
            request.dataset_recipe is not None
            and request.dataset_recipe.replay_of_task_id
        )
        verified = request.workflow if platform_archive else accepted_workflow
        if (
            verified is None
            and previous
            and previous.summary.get("metadata_source") == "studio_task"
        ):
            verified = previous.workflow
        if verified is None:
            if not correlation.cluster:
                raise ValueError("独立换批小样没有已验签的集群归属。")
            raise IndependentReplayNeedsStudio(task.task_id, correlation.cluster)
        verified = deepcopy(verified)
        _verify_replay_command(verified, request.dataset_recipe)
        if portable_sdk_workflow(verified) != portable_sdk_workflow(request.workflow):
            raise ValueError("提交的配方工作流与平台实际执行的工作流不一致。")
        independently_verified = True
    if previous is not None and previous.correlation != correlation:
        raise ValueError("SDK task association cannot change")
    archive_upgrade = (
        platform_archive
        and previous is not None
        and previous.summary.get("metadata_source") != "studio_task"
    )
    if archive_upgrade:
        assert previous is not None
        if portable_sdk_workflow(previous.workflow) != request.workflow:
            raise ValueError("Accepted Studio workflow differs from execution metadata")
    if request.replay_binding is not None:
        if task.status != "succeeded" and not (
            platform_archive and declaration is not None
        ):
            raise ValueError("Replay binding requires a successful SDK task")
        if not platform_archive and (
            previous is None or previous.summary.get("metadata_source") != "studio_task"
        ):
            raise ValueError(
                "Archive the accepted Studio workflow before binding replay"
            )
        source = (
            previous.workflow
            if previous is not None and not archive_upgrade
            else request.workflow
        )
        if portable_sdk_workflow(request.workflow) != portable_sdk_workflow(source):
            raise ValueError("Replay binding cannot change the accepted workflow")
        validate_replay_binding(source, request.replay_binding)
        if previous is not None and not archive_upgrade:
            if request.code is not None or (
                request.dataset_recipe is not None
                and request.dataset_recipe != previous.dataset_recipe
            ):
                raise ValueError("Replay annotation cannot change execution metadata")
            if previous.replay_binding == request.replay_binding:
                return previous, output_dir
            annotated = previous.model_copy(
                update={
                    "replay_binding": request.replay_binding,
                    "revision": previous.revision + 1,
                }
            )
            saved, _ = store.save_workflow_execution_request(
                annotated, expected_revision=previous.revision, reuse_duplicate=True
            )
            return saved, output_dir
    digest = fingerprint(request.model_dump(mode="json", exclude={"replay_binding"}))
    if archive_upgrade:
        assert previous is not None
        archived = previous.model_copy(
            update={
                "workflow": request.workflow,
                "replay_binding": request.replay_binding or previous.replay_binding,
                "dataset_recipe": request.dataset_recipe or previous.dataset_recipe,
                "summary": {**previous.summary, "metadata_source": "studio_task"},
                "fingerprint": digest,
                "revision": previous.revision + 1,
            }
        )
        saved, _ = store.save_workflow_execution_request(
            archived, expected_revision=previous.revision, reuse_duplicate=True
        )
        return saved, output_dir
    if previous is not None:
        if platform_archive or previous.fingerprint == digest:
            return previous, output_dir
        if (
            (
                previous.dataset_recipe is not None
                and request.dataset_recipe is not None
                and previous.dataset_recipe != request.dataset_recipe
            )
            or previous.summary.get("metadata_source") != "studio_task"
            or portable_sdk_workflow(request.workflow)
            != portable_sdk_workflow(previous.workflow)
        ):
            message = "SDK execution metadata is already frozen with different facts"
            if previous.summary.get("metadata_source") == "studio_task":
                message += (
                    ". The accepted Studio workflow is archived. Do not rebind "
                    "the draft or resubmit. Continue tracking the existing task."
                )
            raise ValueError(message)
        if not (request.code or output_dir or request.dataset_recipe):
            return previous, output_dir
        request.workflow = previous.workflow
        request.dataset_recipe = request.dataset_recipe or previous.dataset_recipe
    project = versions.project(snapshot.conversation_id, context)
    assert project is not None
    inputs = observed_input_versions(
        request, evaluation, versions.store.list_versions(project.id)
    )
    if previous is not None:
        inputs.update(previous.input_versions)
    if platform_archive:
        version = versions.save_run_config(
            project, identity, "workflow", request.workflow, context
        )
        workflow_path = "version://" + version.id
    else:
        run = versions.prepare_run(
            snapshot.conversation_id,
            context,
            identity,
            RunSource(kind="workflow", source_id=identity, task_id=task.task_id),
            request.workflow,
            code=request.code,
            resolved_inputs={},
            fixed_inputs=inputs,
        )
        workflow_path = "version://" + run.id
        inputs = {
            role: version
            for role, version in run.spec.inputs.items()
            if role not in {"config", "code"}
        }
    train_input = archived_sft_input(request.workflow)
    receipt = WorkflowExecutionRequest(
        request_id=identity,
        conversation_id=snapshot.conversation_id,
        workflow_path=workflow_path,
        fingerprint=digest,
        workflow=request.workflow,
        dataset_recipe=request.dataset_recipe,
        replay_binding=request.replay_binding
        or (previous.replay_binding if previous is not None else None),
        evaluation_node_code=evaluation.node_code
        if evaluation_dir and evaluation
        else None,
        evaluation_output_dir=evaluation_dir,
        input_versions=inputs,
        summary={
            "name": str(request.workflow.get("name", "workflow")),
            **({"train_input": train_input} if train_input else {}),
            **(
                {"metadata_source": "studio_task"}
                if platform_archive
                or independently_verified
                or (
                    previous is not None
                    and previous.summary.get("metadata_source") == "studio_task"
                )
                else {}
            ),
        },
        correlation=correlation,
        task_id=task.task_id,
        status="submitted",
        revision=previous.revision + 1 if previous else 1,
    )
    saved, _ = store.save_workflow_execution_request(
        receipt,
        expected_revision=previous.revision if previous else None,
        reuse_duplicate=True,
    )
    return saved, output_dir


@dataclass(frozen=True)
class _RetryEvidence:
    input_identity: str
    output_dirs: tuple[str, ...]
    merged_model_path: str | None = None


@dataclass(frozen=True)
class _TrainGraphOutputs:
    trainer: str
    trainer_type: str
    base: str
    output_root: str
    lora: bool
    merge: str | None = None
    merged_path: str | None = None


def _train_receipts(store: FileProductStore) -> dict[str, WorkflowExecutionRequest]:
    try:
        return store.load_workflow_execution_requests()
    except ValueError:
        raise ValueError("训练工作流归档无法解析，暂时无法核验模型。") from None


def has_sdk_train_graph(store: FileProductStore, run: ExperimentExecutionView) -> bool:
    """A known trainer needs Studio evidence even if its graph is ambiguous."""
    requests = _train_receipts(store)
    for task_id in (*run.platform_task_ids, run.platform_task_id):
        receipt = requests.get(f"sdk:{task_id}") if task_id else None
        if receipt and has_checkpoint_trainer(portable_sdk_workflow(receipt.workflow)):
            return True
    return False


def _train_graph_outputs(workflow: JsonObject) -> _TrainGraphOutputs | None:
    nodes, edges = workflow.get("nodes"), workflow.get("edges")
    if not isinstance(nodes, list) or not isinstance(edges, list):
        return None
    graph = {
        key: data
        for node in nodes
        if isinstance(node, dict)
        and isinstance(key := node.get("id"), str)
        and isinstance(data := node.get("data"), dict)
    }
    if len(graph) != len(nodes):
        return None

    def sources(key: str, port: str) -> list[tuple[object, object]]:
        return [
            (edge.get("source"), edge.get("sourceHandle"))
            for edge in edges
            if isinstance(edge, dict)
            and edge.get("target") == key
            and edge.get("targetHandle") == port
        ]

    def fixed_path(key: str, port: str) -> str:
        config = graph[key].get("config")
        value = config.get(port) if isinstance(config, dict) else None
        if (
            sources(key, port)
            or not isinstance(value, str)
            or any(c in value for c in ("{", "}", "$", "[redacted]"))
        ):
            raise ValueError("No fixed Storage path")
        return normalize_workspace_path(value)

    trainers = [
        (key, kind)
        for key, data in graph.items()
        if isinstance(kind := data.get("nodeType"), str) and kind in TRAINING_NODE_TYPES
    ]
    if len(trainers) != 1 or trainers[0][1] not in CHECKPOINT_TRAINER_TYPES:
        return None
    trainer, trainer_type = trainers[0]
    models = sources(trainer, "model_config")
    if len(models) != 1:
        return None
    model, port = models[0]
    if (
        not isinstance(model, str)
        or port != "model_config"
        or graph.get(model, {}).get("nodeType") != "ModelConfigBuilderNode"
    ):
        return None
    merges = [
        key
        for key, data in graph.items()
        if data.get("nodeType") == "ModelMergeLoraNode"
    ]
    if len(merges) > 1:
        return None
    config = graph[trainer].get("config")
    if not isinstance(config, dict):
        return None
    merge = merges[0] if merges else None
    merged_path = None
    try:
        base = fixed_path(model, "model_path")
        output_root = fixed_path(trainer, "output_path")
        if merge is not None:
            if sources(merge, "lora_path") != [(trainer, "model_output_path")]:
                return None
            if fixed_path(merge, "model_path") != base:
                return None
            merged_path = fixed_path(merge, "output_path")
    except ValueError:
        return None
    return _TrainGraphOutputs(
        trainer=trainer,
        trainer_type=trainer_type,
        base=base,
        output_root=output_root,
        lora=bool(
            merge or sources(trainer, "lora_config") or config.get("lora_config")
        ),
        merge=merge,
        merged_path=merged_path,
    )


def _train_retry_evidence(workflow: JsonObject) -> _RetryEvidence | None:
    outputs = _train_graph_outputs(workflow)
    if outputs is None:
        return None
    reader = training_reader(workflow, outputs.trainer_type)
    if reader is None or "train_data_path" not in reader.paths:
        return None
    if outputs.trainer_type == "ModelTrainSFTNode" and not reader.field_mapping():
        return None
    if reader.node_type not in {
        "DatasetConfigBuilderMessageNode",
        "DatasetConfigBuilderVisionNode",
        "DatasetConfigBuilderTextNode",
    }:
        return None
    paths = (outputs.output_root,)
    if outputs.merged_path:
        paths += (outputs.merged_path,)
    return _RetryEvidence(
        fingerprint(
            [
                outputs.trainer_type,
                outputs.base,
                outputs.lora,
                bool(outputs.merge),
                reader.node_type,
                reader.version,
                reader.config,
                reader.paths,
            ]
        ),
        paths,
        outputs.merged_path,
    )


def _verified_sdk_receipt(
    task: ExternalTaskState,
    receipt: WorkflowExecutionRequest | None,
    store: FileProductStore,
    project: ProjectView,
    attempt: ProjectTaskReference,
    stage_kind: str,
) -> WorkflowExecutionRequest | None:
    corr = task.correlation
    kind = "data_preparation" if stage_kind == "dataset" else "workflow_run"
    if (
        not receipt
        or receipt.request_id != "sdk:" + task.task_id
        or receipt.task_id != task.task_id
        or receipt.status != "submitted"
        or receipt.summary.get("metadata_source") != "studio_task"
        or receipt.conversation_id != project.conversation_id
        or task.kind != kind
        or task.graph_run_id
        or not corr
        or receipt.correlation != corr
        or corr.execution != attempt
        or corr.type != "main"
        or corr.conversation_id != project.conversation_id
        or corr.task_kind != kind
        or (project.cluster and corr.cluster != project.cluster)
        or not store.verify_task_correlation(corr)
    ):
        return None
    return receipt


def _retry_evidence(
    task: ExternalTaskState,
    receipt: WorkflowExecutionRequest | None,
    store: FileProductStore,
    project: ProjectView,
    attempt: ProjectTaskReference,
    stage_kind: str,
) -> _RetryEvidence | None:
    receipt = _verified_sdk_receipt(task, receipt, store, project, attempt, stage_kind)
    if receipt is None:
        return None
    if stage_kind == "train":
        return _train_retry_evidence(receipt.workflow)
    recipe = receipt.dataset_recipe
    if not recipe or recipe.replay_of_task_id:
        return None
    return _RetryEvidence(recipe.source_path, (recipe.output_directory,))


def _follows_failed_callbacks(
    ids: tuple[str, ...], tasks: Mapping[str, ExternalTaskState]
) -> bool:
    for previous, current in zip(ids, ids[1:], strict=False):
        corr = tasks[current].correlation
        if not corr or not (corr.origin_run_id or "").startswith(
            f"callback:{previous}:{tasks[previous].status}:"
        ):
            return False
    return True


def verified_plan_retries(
    store: FileProductStore,
    snapshot: ConversationSnapshot,
    project: ProjectView,
    *,
    stage_kinds: tuple[str, ...] = ("dataset", "train"),
) -> dict[str, DatasetRetrySource]:
    """Recognize a single replacement, retaining all failed tasks as history."""
    tasks = {item.task_id: item for item in snapshot.external_tasks}
    requests = None
    selected = {}
    for run in snapshot.experiment_executions or ():
        ids = run.platform_task_ids
        stage_kind = (run.stage_snapshot or {}).get("kind")
        if (
            run.role_id != "main"
            or run.project_id != project.project_id
            or run.plan_sequence != project.plan_sequence
            or not run.plan_attempt
            or not isinstance(stage_kind, str)
            or stage_kind not in stage_kinds
            or len(ids) < 2
            or run.platform_task_id not in ids
            or project.conversation_id != snapshot.conversation_id
            or any(i not in tasks for i in ids)
        ):
            continue
        winners = [i for i in ids if tasks[i].status == "succeeded"]
        failed = [
            i for i in ids if tasks[i].status in {"failed", "stopped", "terminated"}
        ]
        if len(winners) != 1 or len(failed) != len(ids) - 1:
            continue
        winner = winners[0]
        try:
            start = datetime.fromisoformat(tasks[winner].submitted_at)
            if any(datetime.fromisoformat(tasks[i].updated_at) > start for i in failed):
                continue
        except (TypeError, ValueError):
            continue
        attempt = ProjectTaskReference(
            project_id=run.project_id,
            task_id=run.task_id,
            plan_sequence=project.plan_sequence,
            attempt=run.plan_attempt,
        )
        if requests is None:
            requests = store.load_workflow_execution_requests()
        if stage_kind == "train" and (
            winner != ids[-1] or not _follows_failed_callbacks(ids, tasks)
        ):
            continue
        evidence = {
            i: facts
            for i in ids
            if (
                facts := _retry_evidence(
                    tasks[i],
                    requests.get("sdk:" + i),
                    store,
                    project,
                    attempt,
                    stage_kind,
                )
            )
            is not None
        }
        if (
            len(evidence) != len(ids)
            or len({facts.input_identity for facts in evidence.values()}) != 1
        ):
            continue
        try:
            dirs = tuple(
                to_storage_api_path(path)
                for i in failed
                for path in evidence[i].output_dirs
            )
            success_dirs = tuple(
                PurePosixPath(to_storage_api_path(path))
                for path in evidence[winner].output_dirs
            )
        except ValueError:
            continue
        if any(
            success.is_relative_to(old) or PurePosixPath(old).is_relative_to(success)
            for success in success_dirs
            for old in dirs
        ):
            continue
        selected[run.run_id] = DatasetRetrySource(
            ids,
            winner,
            dirs,
            merged_model_path=evidence[winner].merged_model_path,
            adapter_model_path=evidence[winner].output_dirs[0]
            if evidence[winner].merged_model_path
            else None,
        )
    return selected


def verified_dataset_retries(
    store: FileProductStore, snapshot: ConversationSnapshot, project: ProjectView
) -> dict[str, DatasetRetrySource]:
    return verified_plan_retries(store, snapshot, project, stage_kinds=("dataset",))


def _train_storage_range(
    storage: EvidenceRangeReader, path: str, offset: int, size: int
) -> bytes:
    try:
        return storage.read_evidence_range(path, offset, size)
    except (EvaluationStorageMissingError, EvaluationStorageUnavailableError, OSError):
        raise
    except Exception:
        raise EvaluationStorageUnavailableError("暂时无法读取训练模型产物。") from None


def _read_train_manifest(storage: WorkflowStorageReader, path: str) -> object:
    if not isinstance(storage, EvidenceRangeReader):
        return json.loads(storage.read(path))
    payload = bytearray()
    chunk_size = 64 * 1024
    for offset in range(0, 4 * chunk_size, chunk_size):
        chunk = _train_storage_range(storage, path, offset, chunk_size)
        payload.extend(chunk)
        if len(chunk) < chunk_size:
            return json.loads(payload)
    if _train_storage_range(storage, path, len(payload), 1):
        raise ValueError("训练模型配置或权重索引超过检查大小。")
    return json.loads(payload)


def _verify_train_model(
    storage: WorkflowStorageReader, path: str, *, base: str, merged: bool, lora: bool
) -> None:
    directory = to_storage_api_path(path)
    try:
        names = storage.list(directory)
        adapter = not merged and "adapter_config.json" in names
        if (merged and "adapter_config.json" in names) or (lora and not adapter):
            raise ValueError("训练模型类型与计划声明不一致。")
        config_name = "adapter_config.json" if adapter else "config.json"
        if config_name not in names:
            raise ValueError("训练模型缺少配置文件。")
        config = _read_train_manifest(storage, f"{directory}/{config_name}")
        if not isinstance(config, dict) or not config:
            raise ValueError("训练模型配置为空或格式无效。")
        if adapter:
            declared_base = config.get("base_model_name_or_path")
            if isinstance(declared_base, str) and declared_base.startswith("/"):
                declared_base = from_storage_api_path(
                    declared_base.removeprefix("/target-workspace")
                    if declared_base.startswith("/target-workspace/")
                    else declared_base
                )
                if declared_base != base:
                    raise ValueError("LoRA 适配器与本轮训练的基座模型不一致。")
        weight_names = (
            ("adapter_model.safetensors", "adapter_model.bin")
            if adapter
            else ("model.safetensors", "pytorch_model.bin")
        )
        weight = next((name for name in weight_names if name in names), None)
        if not adapter and weight is None:
            index = next(
                (
                    name + ".index.json"
                    for name in weight_names
                    if name + ".index.json" in names
                ),
                None,
            )
            if index is not None:
                manifest = _read_train_manifest(storage, f"{directory}/{index}")
                shards = (
                    manifest.get("weight_map") if isinstance(manifest, dict) else None
                )
                if (
                    not isinstance(shards, dict)
                    or not shards
                    or any(
                        not isinstance(name, str)
                        or PurePosixPath(name).name != name
                        or not name.endswith((".safetensors", ".bin"))
                        or name not in names
                        for name in shards.values()
                    )
                ):
                    raise ValueError("训练模型权重索引不完整。")
                weight = next(iter(shards.values()))
        if weight is None:
            raise ValueError("训练模型缺少权重文件。")
        if isinstance(storage, EvidenceRangeReader) and not _train_storage_range(
            storage, f"{directory}/{weight}", 0, 1
        ):
            raise ValueError("训练模型权重为空。")
    except EvaluationStorageMissingError:
        raise ValueError("训练模型产物尚未写入 Storage。") from None
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise ValueError("训练模型配置或权重索引不是有效的 JSON。") from None


def _verify_checkpoint_collection(
    storage: WorkflowStorageReader, graph: _TrainGraphOutputs
) -> None:
    # A trainer often returns final_model while the step directories are its
    # siblings. The archived producer, never a parent guessed from final_model,
    # defines the collection root.
    entries = storage.list(to_storage_api_path(graph.output_root))
    steps = sorted(name for name in entries if re.fullmatch(r"checkpoint-[0-9]+", name))
    if not steps:
        raise ValueError("本轮训练输出目录尚无可核验的 checkpoint。")
    for name in steps:
        _verify_train_model(
            storage,
            f"{graph.output_root}/{name}",
            base=graph.base,
            merged=False,
            lora=graph.lora,
        )


def _training_target(workflow: JsonObject, trainer: str) -> int | None:
    """Only a fixed step target belonging to this trainer proves completion."""
    node_rows, edges = workflow.get("nodes"), workflow.get("edges")
    if not isinstance(node_rows, list) or not isinstance(edges, list):
        return None
    nodes = {
        node_id: data
        for n in node_rows
        if isinstance(n, dict)
        and isinstance(node_id := n.get("id"), str)
        and isinstance(data := n.get("data"), dict)
    }
    if len(nodes) != len(node_rows):
        return None
    targets = set()
    for edge in edges:
        if not isinstance(edge, dict) or not isinstance(
            source := edge.get("source"), str
        ):
            return None
        if source == trainer:
            # A downstream merge/export can still have failed.
            return None
        if edge.get("target") != trainer or edge.get("targetHandle") not in (
            "training_config",
            "grpo_extra_config",
        ):
            continue
        config = nodes.get(source, {}).get("config")
        if not isinstance(config, dict) or config.get("resume_from_checkpoint"):
            return None
        step = config.get("max_steps")
        if type(step) is int and step > 0:
            targets.add(step)
    return next(iter(targets)) if len(targets) == 1 else None


def verified_finished_training(
    store: FileProductStore,
    project: ProjectView,
    snapshot: ConversationSnapshot,
    run: ExperimentExecutionView,
    terminal: ExternalTaskState,
    storage: WorkflowStorageReader,
    row: dict,
) -> ExperimentExecutionView | None:
    """Recover a post-save exit, never infer completion from a directory alone."""
    if (
        run.role_id != "main"
        or run.project_id != project.project_id
        or run.plan_sequence != project.plan_sequence
        or (run.stage_snapshot or {}).get("kind") != "train"
        or run.platform_task_id != terminal.task_id
        or run.platform_task_ids not in ((), (terminal.task_id,))
        or terminal.status not in {"failed", "terminated", "stopped"}
        or not terminal.resume_auto_run
        or not run.plan_attempt
    ):
        return None
    task = next((t for t in project.plan.tasks if t.id == run.task_id), None)
    if not task or task.stage_id != run.stage_id:
        return None
    reference = ProjectTaskReference(
        project_id=project.project_id,
        task_id=run.task_id,
        plan_sequence=project.plan_sequence,
        attempt=run.plan_attempt,
    )
    receipts = store.load_workflow_execution_requests()
    receipt = _verified_sdk_receipt(
        terminal,
        receipts.get("sdk:" + terminal.task_id),
        store,
        project,
        reference,
        "train",
    )
    if receipt is None or (graph := _train_graph_outputs(receipt.workflow)) is None:
        return None
    root = graph.output_root
    step = _training_target(receipt.workflow, graph.trainer)
    if (
        not step
        or graph.merge
        or any(
            other.task_id != terminal.task_id
            and (prior := _train_graph_outputs(other.workflow)) is not None
            and prior.output_root == root
            for other in receipts.values()
        )
    ):
        return None
    checkpoint = f"{root}/checkpoint-{step}"
    final = f"{root}/final_model"
    # Task-scoped artifact inspection is independent of the agent-written ledger.
    inspection = next(
        (
            result
            for item in reversed(snapshot.timeline)
            if isinstance(item, TimelineOperation)
            and item.name == "training_analysis"
            and item.status == "completed"
            and isinstance(item.details, dict)
            and item.details.get("operation") == "artifacts"
            and isinstance(result := item.details.get("result"), dict)
            and result.get("task_id") == terminal.task_id
        ),
        None,
    )
    if not inspection:
        return None
    nodes = inspection.get("training_nodes")
    if not isinstance(nodes, list) or len(nodes) != 1:
        return None
    node = nodes[0]
    if (
        not isinstance(node, dict)
        or node.get("training_node_id") != graph.trainer
        or node.get("output_path") != root
        or node.get("issues")
        or not isinstance(checkpoints := node.get("checkpoints"), list)
    ):
        return None
    last = next(
        (
            c
            for c in checkpoints
            if isinstance(c, dict)
            and c.get("step") == step
            and c.get("path") == checkpoint
        ),
        None,
    )
    if not last or last.get("complete") is not True or last.get("issues"):
        return None
    if last.get("kind") not in ("lora", "full"):
        return None
    lora = last["kind"] == "lora"
    signal = last.get("adapter_signal")
    if lora and (
        not isinstance(signal, dict)
        or signal.get("finite") is not True
        or last.get("base_model", graph.base) != graph.base
    ):
        return None
    state_path = f"{checkpoint}/trainer_state.json"
    state = _read_train_manifest(storage, to_storage_api_path(state_path))
    if (
        not isinstance(state, dict)
        or state.get("global_step") != step
        or state.get("max_steps", step) != step
    ):
        return None
    for path in (checkpoint, final):
        _verify_train_model(storage, path, base=graph.base, merged=False, lora=lora)
    declared = row.get("verified_outputs", {})
    if not isinstance(declared, dict):
        return None
    outputs = {}
    for output in task.outputs:
        if output.kind != "model":
            continue
        name = output.name
        if name in CHECKPOINT_COLLECTIONS:
            path = declared.get(name, root)
            if path not in (root, checkpoint):
                return None
        elif name == "final_model" or (name == "lora_adapter" and lora):
            path = final
            if declared.get(name, path) != path:
                return None
        else:
            return None
        outputs[name] = path
    if not outputs:
        return None
    return run.model_copy(
        update={
            "state": "succeeded",
            "waiting_reason": None,
            "recovered_training_task_id": terminal.task_id,
            "execution_outputs": outputs,
            "report_input_paths": tuple(
                dict.fromkeys((*run.report_input_paths, state_path))
            ),
            "summary": (
                f"平台任务 {terminal.task_id} 状态为 {terminal.status}。"
                f"已核验训练达到 {step} 步并保存最终模型。"
            ),
        }
    )


def _verified_train_config(
    receipt: WorkflowExecutionRequest,
    artifacts: tuple[ArtifactVersion, ...],
    storage: WorkflowStorageReader,
) -> str | None:
    # workflow_path can point to a VersionRun after SDK metadata enrichment.
    version = next(
        (
            item
            for item in artifacts
            if item.registration_key == f"{receipt.request_id}:config"
        ),
        None,
    )
    if (
        version is None
        or version.kind != "config"
        or version.logical_key != "workflow-config"
        or version.state != "ready"
        or not version.manifest.storage_ref
        or version.manifest.digest
        != fingerprint({"config.json": fingerprint(receipt.workflow)})
    ):
        return None
    path = to_storage_api_path(version.manifest.storage_ref)
    try:
        if storage.read(path) != canonical(receipt.workflow).encode():
            return None
    except (EvaluationStorageMissingError, FileNotFoundError):
        return None
    return from_storage_api_path(path)


def _verified_trainer_log(
    storage: WorkflowStorageReader, graph: _TrainGraphOutputs, target: int | None
) -> str | None:
    """Bind only a complete final state under the accepted trainer output root."""
    try:
        names = storage.list(to_storage_api_path(graph.output_root))
        step = max(
            (
                int(name[11:])
                for name in names
                if re.fullmatch(r"checkpoint-[1-9][0-9]{0,18}", name)
            ),
            default=0,
        )
        if not step or (target and target != step):
            return None
        path = f"{graph.output_root}/checkpoint-{step}/trainer_state.json"
        state = _read_train_manifest(storage, to_storage_api_path(path))
    except (EvaluationStorageMissingError, FileNotFoundError, ValueError):
        return None
    if (
        not isinstance(state, dict)
        or any(
            type(state.get(k)) is not int or state[k] != step
            for k in ("global_step", "max_steps")
        )
        or not isinstance(history := state.get("log_history"), list)
        or not history
        or not all(
            isinstance(row, dict)
            and type(row.get("step")) is int
            and 0 <= row["step"] <= step
            for row in history
        )
    ):
        return None
    return path


async def verified_sdk_train_outputs(
    store: FileProductStore,
    project: ProjectView,
    run: ExperimentExecutionView,
    context: RequestContext,
    storage_factory: Callable[[RequestContext], WorkflowStorageReader],
    read_node_output: AcceptedNodeOutputReader,
    *,
    config_versions: tuple[ArtifactVersion, ...] = (),
) -> dict[str, str] | None:
    """Resolve model outputs and the accepted workflow of the same Train attempt."""
    if (
        run.role_id != "main"
        or run.project_id != project.project_id
        or run.plan_sequence != project.plan_sequence
        or not run.platform_task_id
        or not run.plan_attempt
    ):
        return None
    stage = next(
        (stage for stage in project.plan.stages if stage.id == run.stage_id), None
    )
    task = next((task for task in project.plan.tasks if task.id == run.task_id), None)
    if (
        stage is None
        or stage.kind != "train"
        or task is None
        or task.stage_id != stage.id
    ):
        return None
    names = {output.name for output in task.outputs if output.kind == "model"}
    final_with_steps = (
        "final_model" in names and len(names & CHECKPOINT_COLLECTIONS) == 1
    )
    if not names or (
        len(names) > 1
        and names != {"lora_adapter", "merged_model"}
        and not (final_with_steps and len(names) == 2)
    ):
        return None

    def selected() -> (
        tuple[
            ExternalTaskState,
            _TrainGraphOutputs,
            WorkflowExecutionRequest,
            ExperimentExecutionView,
            bool,
        ]
        | None
    ):
        store.authorize(context.user_id, context.profile_id)
        snapshot = store.load_snapshot()
        if snapshot.conversation_id != project.conversation_id:
            return None
        latest = max(
            (
                item
                for item in snapshot.experiment_executions or ()
                if item.project_id == project.project_id
                and item.plan_sequence == project.plan_sequence
                and item.task_id == run.task_id
                and item.role_id == "main"
            ),
            key=lambda item: item.plan_attempt or 1,
            default=None,
        )
        if latest is None or latest.run_id != run.run_id:
            return None
        platform_ids = latest.platform_task_ids or (latest.platform_task_id,)
        if len(platform_ids) != 1:
            replacement = verified_plan_retries(
                store, snapshot, project, stage_kinds=("train",)
            ).get(run.run_id)
            platform_ids = (replacement.selected,) if replacement is not None else ()
        if platform_ids != (run.platform_task_id,):
            return None
        terminal = next(
            (
                item
                for item in snapshot.external_tasks
                if item.task_id == run.platform_task_id and item.status == "succeeded"
            ),
            None,
        )
        if terminal is None:
            return None
        reference = ProjectTaskReference(
            project_id=project.project_id,
            task_id=run.task_id,
            plan_sequence=project.plan_sequence,
            attempt=run.plan_attempt or 1,
        )
        receipts = _train_receipts(store)
        request = receipts.get(f"sdk:{terminal.task_id}")
        if request is None:
            raise ValueError("本轮训练工作流尚未归档，模型产物登记等待归档完成")
        receipt = _verified_sdk_receipt(
            terminal,
            request,
            store,
            project,
            reference,
            "train",
        )
        if receipt is None or (graph := _train_graph_outputs(receipt.workflow)) is None:
            return None
        log_unambiguous = any(
            o.name == "trainer_log" and o.kind == "config" for o in task.outputs
        ) and not any(
            other.task_id != terminal.task_id
            and (prior := _train_graph_outputs(other.workflow)) is not None
            and prior.output_root == graph.output_root
            for other in receipts.values()
        )
        return terminal, graph, receipt, latest, log_unambiguous

    verified = await asyncio.to_thread(selected)
    if verified is None:
        return None
    terminal, graph, receipt, latest, log_unambiguous = verified
    if "merged_model" in names and not graph.merge:
        return None
    if final_with_steps and graph.merge:
        # A merged output needs an explicit role. Never infer which model won.
        return None
    assert terminal.correlation is not None
    context = replace(
        context, x_cluster=terminal.correlation.cluster or context.x_cluster
    )
    storage = storage_factory(context)
    outputs: dict[str, str] = {}
    if log_unambiguous:
        log = await asyncio.to_thread(
            _verified_trainer_log,
            storage,
            graph,
            _training_target(receipt.workflow, graph.trainer),
        )
        if log:
            outputs["trainer_log"] = log
    if config_versions:
        config = await asyncio.to_thread(
            _verified_train_config, receipt, config_versions, storage
        )
        if config:
            outputs["training_config"] = config
    if config_versions or log_unambiguous:
        if (
            latest.platform_task_id == terminal.task_id
            and names <= latest.execution_outputs.keys()
        ):
            return {
                **outputs,
                **{name: latest.execution_outputs[name] for name in names},
            }
    port_values = {}
    for name in sorted(names):
        collection = name in CHECKPOINT_COLLECTIONS
        merged = graph.merge is not None and name != "lora_adapter" and not collection
        node, port = (
            (graph.merge, "merged_model_path")
            if merged
            else (graph.trainer, "model_output_path")
        )
        assert node is not None
        if (node, port) not in port_values:
            port_values[node, port] = await read_node_output(
                terminal.task_id, node, port, context
            )
        value = port_values[node, port]
        if not value:
            raise ValueError("Studio 尚未返回本轮训练模型的输出路径。")
        mount_prefix = "/target-workspace/"
        if value.startswith(mount_prefix):
            value = value.removeprefix("/target-workspace")
        try:
            path = from_storage_api_path(value)
        except ValueError:
            raise ValueError("Studio 返回了无效的训练模型输出路径。") from None
        if (merged and path != graph.merged_path) or (
            not merged and not PurePosixPath(path).is_relative_to(graph.output_root)
        ):
            raise ValueError("Studio 返回的模型不在本轮训练的输出目录内。")
        if collection:
            await asyncio.to_thread(_verify_checkpoint_collection, storage, graph)
            outputs[name] = graph.output_root
            continue
        await asyncio.to_thread(
            _verify_train_model,
            storage,
            path,
            base=graph.base,
            merged=merged,
            lora=not merged and (graph.lora or name == "lora_adapter"),
        )
        outputs[name] = path
    return outputs


def observed_input_versions(
    request: _ExecutionMetadata,
    evaluation: SDKInferenceNode | None,
    artifacts: list[ArtifactVersion],
) -> dict[str, str]:
    inputs = {}
    if evaluation:
        for role, path, kinds in (
            ("model", evaluation.model, {"model"}),
            ("evaluation_dataset", evaluation.dataset, {"dataset", "annotation"}),
        ):
            if version := unique_input_version(artifacts, path, kinds):
                inputs[role] = version
    if request.dataset_recipe:
        if version := unique_input_version(
            artifacts, request.dataset_recipe.source_path, {"dataset", "annotation"}
        ):
            inputs["source_batch"] = version
    for role, path in _training_data_paths(request.workflow).items():
        if version := unique_input_version(artifacts, path, {"dataset"}):
            inputs[role] = version
    return inputs


def _training_data_paths(workflow: JsonObject) -> dict[str, str]:
    nodes, edges = workflow.get("nodes"), workflow.get("edges")
    if not isinstance(nodes, list) or not isinstance(edges, list):
        return {}
    graph: dict[str, tuple[str, JsonObject]] = {}
    for node in nodes:
        if (
            isinstance(node, dict)
            and isinstance(identity := node.get("id"), str)
            and isinstance(data := node.get("data"), dict)
        ):
            graph[identity] = node_id(node), data
    connections: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for edge in edges:
        if not isinstance(edge, dict):
            continue
        source, target = edge.get("source"), edge.get("target")
        source_port, target_port = edge.get("sourceHandle"), edge.get("targetHandle")
        if (
            isinstance(source, str)
            and isinstance(target, str)
            and isinstance(source_port, str)
            and isinstance(target_port, str)
        ):
            connections.setdefault((target, target_port), []).append(
                (source, source_port)
            )

    def source_node(target: str, port: str, source_port: str, kind: str) -> str | None:
        links = connections.get((target, port), [])
        if len(links) != 1 or links[0][1] != source_port:
            return None
        source = links[0][0]
        match = graph.get(source)
        return source if match and match[1].get("nodeType") == kind else None

    paths = {}
    for target, (code, data) in graph.items():
        kind = data.get("nodeType")
        if not isinstance(kind, str) or kind not in TRAINING_NODE_TYPES:
            continue
        builder = source_node(
            target, "dataset_config", "dataset_config", "DatasetConfigBuilderNode"
        )
        if builder is None:
            continue
        config = graph[builder][1].get("config", {})
        if not isinstance(config, dict):
            config = {}
        for field in ("train_data_path", "val_data_path"):
            path = config.get(field)
            if (builder, field) in connections:
                path = None
                join = source_node(builder, field, "joined_path", "PathJoinNode")
                if join is not None and not (
                    (join, "base_path") in connections
                    or (join, "subpath") in connections
                ):
                    join_config = graph[join][1].get("config")
                    if isinstance(join_config, dict):
                        base = join_config.get("base_path")
                        subpath = join_config.get("subpath")
                        if (
                            isinstance(base, str)
                            and isinstance(subpath, str)
                            and base.startswith("/")
                            and not subpath.startswith("/")
                        ):
                            path = str(PurePosixPath(base, subpath))
            if isinstance(path, str):
                paths[f"{code}.{field}"] = path
    return paths


def studio_checkpoint_producer(
    store: FileProductStore,
    project: ProjectView,
    snapshot: ConversationSnapshot,
    training_id: str,
    requests: Mapping[str, WorkflowExecutionRequest],
) -> CheckpointProducer | None:
    """Use only the latest successful attempt's signed Studio training graph."""
    train = max(
        (
            run
            for run in snapshot.experiment_executions or ()
            if run.project_id == project.project_id
            and run.plan_sequence == project.plan_sequence
            and run.role_id == "main"
            and run.task_id == training_id
        ),
        key=lambda run: run.plan_attempt or 1,
        default=None,
    )
    if train is None or train.state != "succeeded" or not train.platform_task_id:
        return None
    task = next(
        (t for t in snapshot.external_tasks if t.task_id == train.platform_task_id),
        None,
    )
    if task is None or task.status != "succeeded":
        return None
    receipt = _verified_sdk_receipt(
        task,
        requests.get("sdk:" + task.task_id),
        store,
        project,
        ProjectTaskReference(
            project_id=project.project_id,
            task_id=training_id,
            plan_sequence=project.plan_sequence,
            attempt=train.plan_attempt or 1,
        ),
        "train",
    )
    if receipt is None:
        return None
    try:
        return checkpoint_producer(receipt.workflow)
    except (ValueError, TypeError, KeyError):
        return None


def verified_sdk_inference_paths(
    store: FileProductStore,
    project: ProjectView | None = None,
    model_evals: set[str] | None = None,
    *,
    plan_rows: list | None = None,
) -> dict[str, tuple[str, str]]:
    return {
        task_id: paths
        for task_id, paths in sdk_inference_receipts(
            store, project, model_evals, plan_rows=plan_rows
        ).items()
        if paths is not None
    }


def _replay_inference_paths(
    receipt: WorkflowExecutionRequest,
) -> tuple[str, str] | None:
    binding = receipt.replay_binding
    roles = {"candidate_model", "validation_dataset"}
    if binding is None or not roles <= binding.input_names():
        return None
    try:
        validate_replay_binding(receipt.workflow, binding)
        model = binding.original_inputs.get("candidate_model")
        dataset = binding.original_inputs.get("validation_dataset")
        if not isinstance(model, str) or not isinstance(dataset, str):
            return None
        return normalize_workspace_path(model), normalize_workspace_path(dataset)
    except ValueError:
        return None


def sdk_inference_receipts(
    store: FileProductStore,
    project: ProjectView | None = None,
    model_evals: set[str] | None = None,
    *,
    plan_rows: list | None = None,
) -> dict[str, tuple[str, str] | None]:
    """Read owned archives, retaining incompatible graphs as explicit rejections."""
    snapshot = store.load_snapshot()
    tasks = {task.task_id: task for task in snapshot.external_tasks}
    paths = {}
    approved = (
        {
            item.id: item
            for item in project.plan.tasks
            if model_evals and item.id in model_evals
        }
        if project
        else {}
    )
    rows = None
    requests = store.load_workflow_execution_requests()
    for receipt in requests.values():
        correlation = receipt.correlation
        if correlation is None:
            continue
        reference = correlation.execution
        task = tasks.get(receipt.task_id) if receipt.task_id else None
        if (
            receipt.status != "submitted"
            or receipt.conversation_id != snapshot.conversation_id
            or correlation.conversation_id != snapshot.conversation_id
            or correlation.type != "main"
            or correlation.task_kind not in {"evaluation", "workflow_run"}
            or reference is None
            or task is None
            or task.correlation != correlation
            or not store.verify_task_correlation(correlation)
        ):
            continue
        owners = [
            run
            for run in snapshot.experiment_executions or ()
            if task.task_id in (run.platform_task_ids or (run.platform_task_id,))
        ]
        if len(owners) != 1:
            continue
        owner = owners[0]
        if (
            owner.role_id != "main"
            or owner.project_id != reference.project_id
            or owner.task_id != reference.task_id
            or owner.plan_sequence != reference.plan_sequence
            or owner.plan_attempt != reference.attempt
        ):
            continue
        planned = (
            approved.get(reference.task_id)
            if project is not None
            and reference.project_id == project.project_id
            and reference.plan_sequence == project.plan_sequence
            else None
        )
        if correlation.task_kind == "workflow_run":
            if (
                project is None
                or planned is None
                or receipt.request_id != "sdk:" + task.task_id
                or task.status != "succeeded"
            ):
                continue
        train = (
            frozen_checkpoint_training(project, planned)
            if project is not None and planned is not None
            else None
        )
        producer = None
        if train is not None and project is not None:
            producer = studio_checkpoint_producer(
                store, project, snapshot, train.id, requests
            )
            if (
                producer is None
                or receipt.request_id != "sdk:" + task.task_id
                or receipt.summary.get("metadata_source") != "studio_task"
                or (project.cluster and correlation.cluster != project.cluster)
            ):
                paths[task.task_id] = None
                continue
        inference = sdk_inference_paths(
            receipt.workflow,
            require_lora_merge=producer.kind == "lora"
            if producer
            else planned is not None and requires_lora_merge(planned),
            expected_lora_bases=frozenset({to_storage_api_path(producer.base_model)})
            if producer and producer.base_model
            else planned_lora_bases(project, planned)
            if project is not None and planned is not None
            else frozenset(),
        )
        bound_inference = False
        if (
            inference is None
            and producer is None
            and project is not None
            and planned is not None
            and receipt.request_id == "sdk:" + task.task_id
            and task.status == "succeeded"
        ):
            inference = _replay_inference_paths(receipt)
            bound_inference = inference is not None
        if (
            producer is not None
            or correlation.task_kind == "workflow_run"
            or bound_inference
        ) and inference is not None:
            assert project is not None and planned is not None
            if rows is None:
                rows = delivery_rows(
                    project,
                    plan_rows
                    if plan_rows is not None
                    else recover_plan_delivery_rows(snapshot, project),
                    snapshot.experiment_executions or (),
                )
            try:
                validate_evaluation_inputs(
                    project,
                    planned,
                    rows,
                    *inference,
                    require_bindings=True,
                    checkpoint_directory=producer.directory if producer else None,
                )
            except ValueError:
                inference = None
        paths[task.task_id] = inference
    return paths
