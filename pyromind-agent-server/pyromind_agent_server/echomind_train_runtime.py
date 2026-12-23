from __future__ import annotations

import hashlib
from collections.abc import Mapping
from copy import deepcopy
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, model_validator

from pyromind_agent_server.echomind_graph_runs import TaskRun
from pyromind_agent_server.echomind_projects import ProjectStore
from pyromind_agent_server.echomind_runtime_contracts import (
    ExternalTaskIntent,
    RuntimeArtifact,
    RuntimeCredentialUnavailableError,
    RuntimeStageContext,
    RuntimeSubmissionNotAttemptedError,
    RuntimeUpstreamTask,
    StageCancellationResult,
    StagePollResult,
    StagePreparationResult,
    StageSubmissionResult,
)
from pyromind_agent_server.echomind_stage_executors import StageArtifactPayload
from pyromind_common.platform.checkpoint_graph import (
    CheckpointProducer,
    checkpoint_producer,
    retain_checkpoints_for_evaluation,
)
from pyromind_common.platform.training_data import TrainingDataSpec
from pyromind_common.platform.workflow_replay import (
    ReplayBinding,
    json_path_tokens,
    render_workflow_template as render_bound_template,
    set_json_path,
)
from pyromind_common.tools.utils.training_source import (
    WANDB_BUILDER_NODE_TYPE,
    WANDB_BUILDER_NODE_TYPES,
)
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.storage_paths import normalize_workspace_path
from pyromind_runtime.domain.training_strategy import TrainingPlan, TrainingRecipe


TrainTaskStatus = Literal[
    "pending",
    "running",
    "succeeded",
    "failed",
    "canceled",
]


class TrainRuntimeError(RuntimeError):
    pass


class TrainTaskState(BaseModel):
    observed_output_files: tuple[str, ...] = Field(
        default=(), exclude_if=lambda v: not v
    )
    observed_model_files: tuple[str, ...] = Field(
        default=(), exclude_if=lambda v: not v
    )
    model_config = ConfigDict(extra="forbid", frozen=True)

    status: TrainTaskStatus
    message: str = Field(min_length=1, max_length=4000)
    output_uri: str | None = Field(default=None, max_length=4000)
    failure_category: Literal[
        "external", "validation", "infrastructure", "canceled"
    ] = "external"


class TrainWorkflowSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    task_name: str = Field(min_length=1, max_length=256)
    conversation_id: str = Field(min_length=1, max_length=256)
    cluster: str = Field(min_length=1, max_length=256)
    owner_user_id: str | None = None
    workflow: dict[str, Any] | None = None
    workflow_path: str | None = Field(default=None, max_length=4000)
    workflow_prepared: bool = Field(default=False, exclude_if=lambda value: not value)
    checkpoint_evaluation: bool = Field(
        default=False, exclude_if=lambda value: not value
    )
    wandb_credential_task_id: str | None = Field(
        default=None, pattern=r"^[0-9]+$", max_length=64
    )
    reward_credential_task_id: str | None = Field(
        default=None, pattern=r"^[0-9]+$", max_length=64
    )
    bindings: dict[str, str] = Field(default_factory=dict)
    workflow_templates: dict[str, str] = Field(default_factory=dict)
    inputs: dict[str, Any] = Field(default_factory=dict)
    output_uri: str | None = Field(default=None, max_length=4000)
    artifact_uri: str | None = Field(default=None, max_length=4000)
    artifact_selection: (
        Literal[
            "latest_lora_checkpoint",
            "lora_adapter",
            "merged_model",
            "evaluation_report",
        ]
        | None
    ) = None
    output_node_id: str | None = Field(default=None, max_length=128)
    output_parameter: str = Field(default="output_path", min_length=1, max_length=128)
    command_template: str | None = Field(default=None, max_length=20000)
    command_binding_path: str | None = Field(default=None, max_length=4000)
    template_values: dict[str, str] = Field(default_factory=dict)
    asset_sha256: dict[str, str] = Field(
        default_factory=dict, exclude_if=lambda value: not value
    )
    direct_training_data: TrainingDataSpec | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    training_plan: TrainingPlan | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def validate_workflow_source(self) -> TrainWorkflowSpec:
        if self.checkpoint_evaluation and (
            self.workflow is None or self.output_uri is None
        ):
            raise ValueError(
                "Checkpoint evaluation needs a frozen inline Train graph and output_uri"
            )
        if self.artifact_selection is not None and self.output_uri is None:
            raise ValueError("Artifact selection requires a configured output URI")
        if self.artifact_selection == "lora_adapter" and self.output_node_id is None:
            raise ValueError("LoRA adapter selection requires the Train node ID")
        if (self.workflow is None) == (self.workflow_path is None):
            raise ValueError("Workflow runtime requires exactly one source")
        if self.workflow_prepared and self.workflow is None:
            raise ValueError("Prepared workflow requires an inline graph")
        if (self.command_template is None) != (self.command_binding_path is None):
            raise ValueError(
                "command_template and command_binding_path must be configured together"
            )
        return self


class TrainWorkflowBackend(Protocol):
    def find_task_by_name(
        self,
        *,
        name: str,
        spec: TrainWorkflowSpec,
        request_context: RequestContext | None,
    ) -> str | None: ...

    def submit_workflow(
        self,
        *,
        spec: TrainWorkflowSpec,
        request_context: RequestContext | None,
    ) -> str: ...

    def query_task(
        self,
        *,
        task_id: str,
        spec: TrainWorkflowSpec,
        request_context: RequestContext | None,
    ) -> TrainTaskState: ...

    def cancel_task(
        self,
        *,
        task_id: str,
        spec: TrainWorkflowSpec,
        request_context: RequestContext | None,
    ) -> None: ...


@runtime_checkable
class TrainingSampleCounter(Protocol):
    def training_sample_count(
        self, spec: TrainWorkflowSpec, path: str, context: RequestContext | None
    ) -> int: ...


class TrainRuntimeExecutor:
    poll_is_read_only = True

    def __init__(
        self,
        *,
        projects_root: str,
        backend: TrainWorkflowBackend,
        request_context: RequestContext | None = None,
        provider: str = "pyromind.studio.training",
        output_port: str = "trained_model",
        config_key: str = "train_runtime",
        task_name_prefix: str = "echomind-train",
        pending_task_name: str = "echomind-train-pending",
        runtime_name: str = "Train",
        output_input_name: str = "trained_model_uri",
    ) -> None:
        self.projects_root = projects_root
        self.backend = backend
        self.request_context = request_context
        self.provider = provider
        self.output_port = output_port
        self.config_key = config_key
        self.task_name_prefix = task_name_prefix
        self.pending_task_name = pending_task_name
        self.runtime_name = runtime_name
        self.output_input_name = output_input_name

    def prepare(self, context: RuntimeStageContext) -> StagePreparationResult:
        try:
            spec = self._workflow_spec(context=context, task_run=None)
            plan = None
            if context.training_strategy == "quick" and context.node.type == "train":
                plan = self._quick_plan(context, spec)
        except Exception as exc:
            return StagePreparationResult(
                status="failed",
                message=f"{self.runtime_name} workflow configuration is invalid.",
                failure_category="validation",
                error=f"{type(exc).__name__}: {exc}"[:4000],
            )
        if self.output_port not in context.node.outputs:
            return StagePreparationResult(
                status="failed",
                message=(
                    f"{self.runtime_name} node does not expose {self.output_port}."
                ),
                failure_category="validation",
                error=(f"Missing {self.runtime_name} output port: {self.output_port}"),
            )
        return StagePreparationResult(
            status="waiting_external",
            training_plan=plan,
            message=(f"{self.runtime_name} workflow is ready for platform submission."),
            external_task=ExternalTaskIntent(
                provider=self.provider,
                metadata={
                    "task_name": spec.task_name,
                    "workflow_path": spec.workflow_path,
                    "output_uri": spec.output_uri,
                    "artifact_uri": spec.artifact_uri,
                    "output_node_id": spec.output_node_id,
                    "output_parameter": spec.output_parameter,
                },
            ),
        )

    def _quick_plan(
        self, context: RuntimeStageContext, spec: TrainWorkflowSpec
    ) -> TrainingPlan:
        if spec.workflow is None or not isinstance(self.backend, TrainingSampleCounter):
            raise TrainRuntimeError("无法核对快速验收的训练数据，请选择完整复现。")
        path = _workflow_input_value(context.inputs.get("train_dataset"))
        if not isinstance(path, str):
            raise TrainRuntimeError("快速验收需要可读取的 Train 输入文件。")
        workflow = prepare_workflow_for_submission(spec.workflow, spec=spec)
        recipe = TrainingRecipe.from_workflow(workflow)
        count = self.backend.training_sample_count(
            spec, normalize_workspace_path(path), self.request_context
        )
        plan = recipe.plan(count, "quick", filtered=spec.direct_training_data is None)
        if context.training_plan is not None and context.training_plan != plan:
            raise TrainRuntimeError("本轮有效训练条数已变化，请重新发起验收。")
        return plan

    def submit(
        self,
        context: RuntimeStageContext,
        task_run: TaskRun,
    ) -> StageSubmissionResult:
        try:
            spec = self._workflow_spec(context=context, task_run=task_run)
            existing = self.backend.find_task_by_name(
                name=spec.task_name,
                spec=spec,
                request_context=self.request_context,
            )
        except RuntimeCredentialUnavailableError:
            raise
        except Exception as exc:
            raise RuntimeSubmissionNotAttemptedError(str(exc)) from exc
        if existing is not None:
            return StageSubmissionResult(
                status="submitted",
                message=(f"Recovered existing {self.runtime_name} task {existing}."),
                provider_run_id=existing,
            )
        if task_run.status == "unknown":
            raise TrainRuntimeError(
                f"Could not reconcile {self.runtime_name} task {spec.task_name}."
            )
        task_id = self.backend.submit_workflow(
            spec=spec,
            request_context=self.request_context,
        )
        return StageSubmissionResult(
            status="submitted",
            message=f"{self.runtime_name} task submitted: {task_id}.",
            provider_run_id=task_id,
        )

    def poll(
        self,
        context: RuntimeStageContext,
        task_run: TaskRun,
    ) -> StagePollResult:
        if task_run.provider_run_id is None:
            raise TrainRuntimeError(
                f"{self.runtime_name} TaskRun has no provider task ID"
            )
        spec = self._workflow_spec(context=context, task_run=task_run)
        state = self.backend.query_task(
            task_id=task_run.provider_run_id,
            spec=spec,
            request_context=self.request_context,
        )
        if state.status in {"pending", "running"}:
            return StagePollResult(status="running", message=state.message)
        if state.status in {"failed", "canceled"}:
            return StagePollResult(
                status="failed",
                message=state.message,
                failure_category=(
                    "canceled" if state.status == "canceled" else state.failure_category
                ),
            )
        output_uri = state.output_uri or spec.output_uri
        artifact_uri = (
            state.output_uri
            if spec.artifact_selection is not None
            else spec.artifact_uri or output_uri
        )
        if not artifact_uri:
            return StagePollResult(
                status="failed",
                message=(f"{self.runtime_name} succeeded without an output URI."),
                failure_category="validation",
            )
        output = context.node.outputs[self.output_port]
        return StagePollResult(
            status="completed",
            message=state.message,
            artifacts=[
                RuntimeArtifact(
                    port=self.output_port,
                    payload=StageArtifactPayload(
                        kind=output.artifact_type,
                        content={
                            "schema_version": 1,
                            "uri": artifact_uri,
                            "task_id": task_run.provider_run_id,
                            "task_name": spec.task_name,
                            "workflow_path": spec.workflow_path,
                        },
                    ),
                    metadata={
                        "source_uri": artifact_uri,
                        "provider_task_id": task_run.provider_run_id,
                        **(
                            {"observed_model_files": list(state.observed_model_files)}
                            if state.observed_model_files
                            else {}
                        ),
                    },
                )
            ],
        )

    def cancel(
        self,
        context: RuntimeStageContext,
        task_run: TaskRun,
    ) -> StageCancellationResult:
        task_id = task_run.provider_run_id
        if task_id is None and task_run.status != "unknown":
            return StageCancellationResult(
                status="canceled",
                message=(
                    f"{self.runtime_name} TaskRun has no submitted provider task."
                ),
            )
        spec = self._workflow_spec(context=context, task_run=task_run)
        if task_id is None:
            task_id = self.backend.find_task_by_name(
                name=spec.task_name,
                spec=spec,
                request_context=self.request_context,
            )
            if task_id is None:
                return StageCancellationResult(
                    status="failed",
                    message=f"Could not reconcile {self.runtime_name} task "
                    f"{spec.task_name} for cancellation.",
                )
        self.backend.cancel_task(
            task_id=task_id,
            spec=spec,
            request_context=self.request_context,
        )
        return StageCancellationResult(
            status="canceled",
            message=f"{self.runtime_name} task stopped: {task_id}.",
        )

    def _workflow_spec(
        self,
        *,
        context: RuntimeStageContext,
        task_run: TaskRun | None,
    ) -> TrainWorkflowSpec:
        return build_train_workflow_spec(
            projects_root=self.projects_root,
            context=context,
            task_run=task_run,
            config_key=self.config_key,
            task_name_prefix=self.task_name_prefix,
            pending_task_name=self.pending_task_name,
            runtime_name=self.runtime_name,
            output_input_name=self.output_input_name,
        )


def build_train_workflow_spec(
    *,
    projects_root: str,
    context: RuntimeStageContext,
    task_run: TaskRun | None,
    config_key: str = "train_runtime",
    task_name_prefix: str = "echomind-train",
    pending_task_name: str = "echomind-train-pending",
    runtime_name: str = "Train",
    output_input_name: str = "trained_model_uri",
) -> TrainWorkflowSpec:
    if (
        context.node.type == "train"
        and context.training_strategy == "quick"
        and task_run is not None
        and context.training_plan is None
    ):
        raise TrainRuntimeError("快速验收缺少本轮训练参数快照，无法提交。")
    project = ProjectStore(projects_root).load(
        context.project_id,
        owner_user_id=None,
    )
    config = _runtime_config(context.node.config, config_key)
    task_name = (
        _task_name(task_run.idempotency_key, prefix=task_name_prefix)
        if task_run is not None
        else str(config.get("task_name") or pending_task_name)
    )
    spec = configured_train_workflow_spec(
        config,
        context=context,
        task_name=task_name,
        conversation_id=project.project.conversation_id,
        cluster=project.project.cluster,
        owner_user_id=project.project.owner_user_id,
        runtime_name=runtime_name,
        output_input_name=output_input_name,
    )
    if spec.workflow is not None:
        prepare_workflow_for_submission(spec.workflow, spec=spec)
    return spec


def _direct_training_data(context: RuntimeStageContext) -> TrainingDataSpec | None:
    node = context.node
    if node.type != "train" or "direct_train_fields" not in node.config:
        return None
    train = context.inputs.get("train_dataset")
    holdout = node.config.get("direct_validation_dataset")
    if not isinstance(train, str) or not isinstance(holdout, str):
        raise TrainRuntimeError("Direct Train needs a batch file and fixed Eval file")
    train = normalize_workspace_path(train)
    holdout = normalize_workspace_path(holdout)
    validation = context.inputs.get("validation_dataset")
    if train == holdout or (
        isinstance(validation, str) and train == normalize_workspace_path(validation)
    ):
        raise TrainRuntimeError("A fixed validation file cannot be used for training")
    return TrainingDataSpec(
        splits={"train": train, "val": holdout},
        train_fields=node.config["direct_train_fields"],
    )


def configured_train_workflow_spec(
    config: Mapping[str, Any],
    *,
    context: RuntimeStageContext,
    task_name: str,
    conversation_id: str,
    cluster: str,
    owner_user_id: str | None = None,
    runtime_name: str = "Train",
    output_input_name: str = "trained_model_uri",
) -> TrainWorkflowSpec:
    if config.get("checkpoint_evaluation"):
        config = checkpoint_train_config(config)
    bindings = _bindings(config.get("workflow_bindings"))
    for port in bindings.values():
        if port not in context.inputs:
            raise TrainRuntimeError(
                f"{runtime_name} workflow binding references missing input: {port}"
            )
    output_uri = _render_output_uri(
        _optional_string(config.get("output_uri"))
        or _optional_string(config.get("output_path"))
        or _optional_string(context.inputs.get(output_input_name)),
        context=context,
    )
    artifact_uri = _render_output_uri(
        _optional_string(config.get("artifact_uri")),
        context=context,
        output_uri=output_uri,
    )
    artifact_selection = config.get("artifact_selection")
    if artifact_selection not in (
        None,
        "latest_lora_checkpoint",
        "lora_adapter",
        "merged_model",
        "evaluation_report",
    ):
        raise TrainRuntimeError(f"Unknown artifact selection: {artifact_selection}")
    replay = (
        ReplayBinding.model_validate(config["replay_binding"])
        if config.get("replay_binding") is not None
        else None
    )
    return TrainWorkflowSpec(
        task_name=task_name,
        conversation_id=conversation_id,
        cluster=cluster,
        owner_user_id=owner_user_id,
        workflow=_workflow_definition(config.get("workflow")),
        workflow_path=(_optional_string(config.get("workflow_path"))),
        wandb_credential_task_id=config.get("wandb_credential_task_id"),
        reward_credential_task_id=config.get("reward_credential_task_id"),
        checkpoint_evaluation=config.get("checkpoint_evaluation", False),
        bindings=bindings,
        workflow_templates=_workflow_templates(config.get("workflow_templates")),
        inputs=dict(context.inputs),
        output_uri=output_uri,
        artifact_uri=artifact_uri,
        artifact_selection=artifact_selection,
        output_node_id=_optional_string(config.get("output_node_id")),
        output_parameter=(
            _optional_string(config.get("output_parameter")) or "output_path"
        ),
        command_template=_optional_string(config.get("command_template")),
        command_binding_path=_optional_string(config.get("command_binding_path")),
        template_values=_template_values(context=context, output_uri=output_uri),
        asset_sha256=dict(replay.assets) if replay is not None else {},
        direct_training_data=_direct_training_data(context),
        training_plan=context.training_plan,
    )


def checkpoint_train_config(config: Mapping[str, Any]) -> dict[str, Any]:
    effective = deepcopy(dict(config))
    template = effective.get("output_uri")
    if not isinstance(template, str) or not template.startswith("/workspace/"):
        raise ValueError("Checkpoint Train needs an output_uri under /workspace")
    if "{stage_run_id}" not in template:
        scoped = template.rstrip("/") + "/train-{stage_run_id}"
        effective["output_uri"] = scoped
        for key in ("artifact_uri", "command_template"):
            value = effective.get(key)
            if isinstance(value, str):
                effective[key] = value.replace(template, scoped)
        effective["workflow_templates"] = {
            path: value.replace(template, scoped)
            for path, value in _workflow_templates(
                effective.get("workflow_templates")
            ).items()
        }
    effective["checkpoint_evaluation"] = True
    return effective


def checkpoint_training_spec(
    *,
    projects_root: str,
    context: RuntimeStageContext,
    upstream: RuntimeUpstreamTask,
) -> tuple[TrainWorkflowSpec, CheckpointProducer, str]:
    if upstream.node.type != "train":
        raise ValueError("Checkpoint evaluation must bind a Train node")
    training = RuntimeStageContext(
        training_strategy=context.training_strategy,
        training_plan=upstream.training_plan,
        project_id=context.project_id,
        release_id=context.release_id,
        graph_run_id=context.graph_run_id,
        stage_run_id=upstream.stage_run_id,
        node=upstream.node,
        inputs=upstream.inputs,
    )
    spec = build_train_workflow_spec(
        projects_root=projects_root, context=training, task_run=upstream.task_run
    )
    if not spec.checkpoint_evaluation or spec.workflow is None:
        raise ValueError("Train must declare an inline checkpoint-producing graph")
    workflow = prepare_workflow_for_submission(spec.workflow, spec=spec)
    producer = checkpoint_producer(workflow)
    if spec.output_uri is None or producer.directory != spec.output_uri:
        raise ValueError("Checkpoint directory differs from the bound Train output")
    identity = f"graph:{context.graph_run_id}:{upstream.task_run.task_run_id}"
    return spec, producer, identity


def bind_workflow_inputs(
    workflow: Mapping[str, Any],
    *,
    bindings: Mapping[str, str],
    inputs: Mapping[str, Any],
) -> dict[str, Any]:
    effective = deepcopy(dict(workflow))
    for workflow_path, port in bindings.items():
        if port not in inputs:
            raise TrainRuntimeError(f"Workflow binding input is missing: {port}")
        _set_json_path(
            effective,
            workflow_path,
            _workflow_input_value(inputs[port]),
        )
    return effective


def bind_workflow_output(
    workflow: Mapping[str, Any],
    *,
    node_id: str,
    parameter: str,
    value: str,
) -> dict[str, Any]:
    effective = deepcopy(dict(workflow))
    nodes = effective.get("nodes")
    if not isinstance(nodes, list):
        raise TrainRuntimeError("Workflow definition has no nodes")
    matches = [
        node
        for node in nodes
        if isinstance(node, dict) and str(node.get("id")) == node_id
    ]
    if len(matches) != 1:
        raise TrainRuntimeError(
            f"Workflow output node must identify exactly one node: {node_id}"
        )
    node = matches[0]
    data = node.get("data")
    config = data.get("config") if isinstance(data, Mapping) else None
    if not isinstance(config, dict) or parameter not in config:
        raise TrainRuntimeError(
            f"Workflow output parameter does not exist: {node_id}.{parameter}"
        )
    config[parameter] = value
    return effective


def render_workflow_template(
    template: str,
    *,
    values: Mapping[str, str],
) -> str:
    try:
        return render_bound_template(template, values=values)
    except (IndexError, KeyError, ValueError) as exc:
        raise TrainRuntimeError(f"Workflow template is invalid: {exc}") from exc


def normalize_wandb_builder_nodes(workflow: dict[str, Any]) -> None:
    nodes = workflow.get("nodes")
    if not isinstance(nodes, list):
        return
    for node in nodes:
        data = node.get("data") if isinstance(node, dict) else None
        if isinstance(data, dict) and data.get("nodeType") in WANDB_BUILDER_NODE_TYPES:
            data["nodeType"] = WANDB_BUILDER_NODE_TYPE


def prepare_workflow_for_submission(
    workflow: Mapping[str, Any],
    *,
    spec: TrainWorkflowSpec,
) -> dict[str, Any]:
    effective = bind_workflow_inputs(
        workflow,
        bindings=spec.bindings,
        inputs=spec.inputs,
    )
    template_values = {
        name: rendered
        for name, value in spec.inputs.items()
        if (rendered := _template_input_value(value)) is not None
    }
    template_values.update(spec.template_values)
    for workflow_path, template in spec.workflow_templates.items():
        _set_json_path(
            effective,
            workflow_path,
            render_workflow_template(template, values=template_values),
        )
    if spec.command_template and spec.command_binding_path:
        command = render_workflow_template(
            spec.command_template,
            values=template_values,
        )
        _set_json_path(effective, spec.command_binding_path, command)
    explicit = set(spec.bindings) | set(spec.workflow_templates)
    if spec.command_binding_path:
        explicit.add(spec.command_binding_path)
    output_is_bound = any(
        isinstance(node, dict)
        and str(node.get("id")) == spec.output_node_id
        and any(
            json_path_tokens(path)
            == ("nodes", index, "data", "config", spec.output_parameter)
            for path in explicit
        )
        for index, node in enumerate(effective.get("nodes", []))
    )
    if spec.output_uri and spec.output_node_id and not output_is_bound:
        effective = bind_workflow_output(
            effective,
            node_id=spec.output_node_id,
            parameter=spec.output_parameter,
            value=spec.output_uri,
        )
    normalize_wandb_builder_nodes(effective)
    if spec.training_plan is not None:
        TrainingRecipe.from_workflow(effective).apply(spec.training_plan)
    if spec.checkpoint_evaluation:
        retain_checkpoints_for_evaluation(effective)
    return effective


def _runtime_config(
    config: Mapping[str, Any],
    config_key: str,
) -> Mapping[str, Any]:
    nested = config.get(config_key)
    if isinstance(nested, Mapping):
        return nested
    return config


def _bindings(value: Any) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError("workflow_bindings must be an object")
    result: dict[str, str] = {}
    for path, port in value.items():
        if not isinstance(path, str) or not isinstance(port, str):
            raise ValueError("workflow_bindings keys and values must be strings")
        result[path] = port
    return result


def _workflow_templates(value: Any) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError("workflow_templates must be an object")
    result: dict[str, str] = {}
    for path, template in value.items():
        if not isinstance(path, str) or not isinstance(template, str):
            raise ValueError("workflow_templates keys and values must be strings")
        result[path] = template
    return result


def _workflow_definition(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError("workflow must be an object")
    return deepcopy(dict(value))


def _task_name(idempotency_key: str, *, prefix: str) -> str:
    digest = hashlib.sha256(idempotency_key.encode("utf-8")).hexdigest()
    return f"{prefix}-{digest[:24]}"


def _render_output_uri(
    template: str | None,
    *,
    context: RuntimeStageContext,
    output_uri: str | None = None,
) -> str | None:
    if template is None:
        return None
    values = {
        "project_id": context.project_id,
        "release_id": context.release_id,
        "graph_run_id": context.graph_run_id,
        "stage_run_id": context.stage_run_id,
        "node_id": context.node.id,
    }
    if output_uri is not None:
        values["output_uri"] = output_uri
    try:
        return template.format_map(values)
    except KeyError as exc:
        raise TrainRuntimeError(
            f"Unknown output URI placeholder: {exc.args[0]}"
        ) from exc


def _template_values(
    *,
    context: RuntimeStageContext,
    output_uri: str | None,
) -> dict[str, str]:
    values = {
        name: rendered
        for name, value in context.inputs.items()
        if (rendered := _template_input_value(value)) is not None
    }
    values.update(
        {
            "project_id": context.project_id,
            "release_id": context.release_id,
            "graph_run_id": context.graph_run_id,
            "stage_run_id": context.stage_run_id,
            "node_id": context.node.id,
        }
    )
    if output_uri is not None:
        values["output_uri"] = output_uri
    return values


def _template_input_value(value: Any) -> str | None:
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, Mapping):
        resolved = _workflow_input_value(value)
        if isinstance(resolved, str):
            return resolved
    return None


def _workflow_input_value(value: Any) -> Any:
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        metadata = value.get("metadata")
        if isinstance(metadata, Mapping):
            source_uri = metadata.get("source_uri")
            if isinstance(source_uri, str):
                return source_uri
        uri = value.get("uri")
        if isinstance(uri, str):
            return uri
        content = value.get("content")
        if isinstance(content, Mapping):
            content_uri = content.get("uri")
            if isinstance(content_uri, str):
                return content_uri
    return value


def _set_json_path(target: Any, path: str, value: Any) -> None:
    try:
        set_json_path(target, path, value)
    except ValueError as exc:
        raise TrainRuntimeError(str(exc)) from exc


def _optional_string(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None
