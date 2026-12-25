from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from string import Formatter
from typing import Annotated, Literal

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    computed_field,
    model_validator,
)

from pyromind_agent_server.echomind_dataset_runtime import DatasetWorkflowConfig
from pyromind_agent_server.echomind_development_lineage import (
    archive_adoption,
    pin_adopted_nodes,
)
from pyromind_agent_server.echomind_graph_runs import GraphRunStore
from pyromind_agent_server.echomind_native_evaluation import (
    native_consolidation_evaluations,
    native_evaluation_runtime,
    native_validation_dataset,
)
from pyromind_agent_server.echomind_projects import (
    ProjectGraph,
    ProjectInfo,
    ProjectNode,
    ProjectNodeInput,
    ProjectNodeInputBinding,
    ProjectNodeOutput,
    ProjectStore,
)
from pyromind_agent_server.echomind_publication import (
    FOLLOW_SERVING_MODEL_CONFIG,
    PublicationIssue,
    PublicationValidationError,
    RuntimeContractUpgradeDraft,
    _source_graph_digest,
    build_runtime_contract_draft,
    compile_working_graph,
)
from pyromind_agent_server.echomind_storage import (
    ProjectLease,
    canonical_sha256,
    project_directory,
    read_model,
)
from pyromind_agent_server.echomind_train_backend import _WANDB_KEY_MARKER
from pyromind_agent_server.echomind_train_runtime import (
    TrainRuntimeError,
    TrainWorkflowSpec,
    prepare_workflow_for_submission,
)
from pyromind_common.platform.checkpoint_graph import training_base_model_binding
from pyromind_common.platform.recipe import read_prepared_dataset_recipe
from pyromind_common.platform.workflow_replay import (
    ReplayBinding,
    replay_runtime_config,
)
from pyromind_runtime.application.consolidation_evidence import (
    ConsolidationEvidence,
    select_consolidation_evidence,
)
from pyromind_runtime.application.model_evaluation_plan import (
    MODEL_EVALUATION_DATA_INPUTS,
)
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.native_evaluation import FrozenNativeEvaluation
from pyromind_runtime.domain.persisted_payload import (
    validate_persisted_payload,
    without_platform_key_references,
)
from pyromind_runtime.domain.preparation import ProjectView
from pyromind_runtime.domain.sft_reader import sft_reader
from pyromind_runtime.domain.storage_paths import (
    from_storage_api_path,
    normalize_workspace_path,
)
from pyromind_runtime.infrastructure.file_product_store import FileProductStore


class ConsolidationContext(BaseModel):
    approved_project: ProjectView | None = Field(default=None, exclude=True, repr=False)
    project_id: str
    evidence: ConsolidationEvidence
    source_graph_sha256: str
    evidence_sha256: str
    source_batch: str = Field(
        validation_alias=AliasChoices("source_batch", "image_directory")
    )
    base_model: str
    validation_dataset: str
    train_uses_validation: bool = Field(default=True, exclude_if=lambda value: value)
    training_validation: str | None = Field(
        default=None, exclude_if=lambda v: v is None
    )

    @computed_field
    @property
    def image_directory(self) -> str:
        return self.source_batch

    @property
    def proposal_path(self) -> str:
        return f"public_data/execution-plans/{self.evidence_sha256[7:]}.json"


class ConsolidationProposal(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    batch_label_source: Literal["dataset", "collection"] | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
    )
    batch_validation_source: Literal["fixed", "batch", "none"] | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
    )
    fixed_validation_path: str | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    follow_serving_model: bool | None = Field(
        default=None, strict=True, exclude_if=lambda value: value is None
    )
    evidence_sha256: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    dataset_runtime: JsonObject | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    train_runtime: JsonObject
    evaluator_runtime: JsonObject


type ConsolidationStageName = Literal["dataset", "train", "eval"]


class ConsolidationStageStatus(BaseModel):
    stage: ConsolidationStageName
    status: Literal["ready", "blocked"]
    verification: Literal["static", "replayed"] | None = None
    verification_task_ids: tuple[str, ...] = ()
    verification_local_run_ids: tuple[str, ...] = Field(
        default=(), exclude_if=lambda value: not value
    )


class TrainReaderProbe(BaseModel):
    method: Literal["datasets.Dataset.from_list"]
    datasets_version: str = Field(min_length=1, max_length=64)
    pyarrow_version: str = Field(min_length=1, max_length=64)


class ConsolidationDatasetReplay(BaseModel):
    train_reader_probes: tuple[TrainReaderProbe, TrainReaderProbe] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    batch_label_source: Literal["dataset", "collection"] | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
    )
    batch_validation_source: Literal["fixed", "batch", "none"] | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
    )
    fixed_validation_path: str | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    dataset_runtime_sha256: str
    task_ids: tuple[str, str] | tuple[()] = ()
    local_run_ids: tuple[str, str] | tuple[()] = Field(
        default=(), exclude_if=lambda value: not value
    )
    source_kinds: tuple[str, str]
    source_fingerprints: tuple[str, str]
    train_fingerprints: tuple[str, str]
    train_rows: tuple[int, int]
    val_rows: tuple[int, int]

    @model_validator(mode="after")
    def verify_proof_source(self) -> ConsolidationDatasetReplay:
        if bool(self.task_ids) == bool(self.local_run_ids):
            raise ValueError("Dataset proof must use one source of replay evidence.")
        if self.local_run_ids and self.local_run_ids[0] == self.local_run_ids[1]:
            raise ValueError("Dataset proof requires two different local runs.")
        return self


class _ReviewedReplay(BaseModel):
    evidence_sha256: str
    proposal: ConsolidationProposal | None = None
    dataset_replay: ConsolidationDatasetReplay | None = None
    assets: JsonObject = Field(default_factory=dict)


def compilation_path(store: ProjectStore, context: ConsolidationContext) -> Path:
    return (
        project_directory(store.root, context.project_id)
        / "execution-plan-previews"
        / f"{context.evidence_sha256[7:]}.json"
    )


class ConsolidationBlocker(BaseModel):
    stage: ConsolidationStageName
    code: str
    message: str


class ConsolidationRecipe(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    evidence_sha256: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    dataset_runtime: JsonObject | None = None
    dataset_local_runs: tuple[
        Annotated[str, Field(min_length=1, max_length=4000)], ...
    ] = Field(default=(), max_length=2)
    train_runtime: JsonObject | None = None
    evaluator_runtime: JsonObject | None = None


class ConsolidationReview(BaseModel):
    context: ConsolidationContext
    proposal_path: str
    follow_serving_model: bool | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    proposal_sha256: str | None = None
    draft: RuntimeContractUpgradeDraft | None = None
    issue: str | None = None
    stages: tuple[ConsolidationStageStatus, ...] = ()
    blockers: tuple[ConsolidationBlocker, ...] = ()
    assets: JsonObject = Field(default_factory=dict)


_NODE_STAGES = {"dataset": "dataset", "train": "train", "evaluator": "eval"}
_EXECUTORS = {
    "dataset": "dataset_runtime",
    "train": "train_runtime",
    "evaluator": "evaluator_runtime",
}
_MESSAGES = "echomind://schemas/messages-dataset/v1"
_MODEL = "echomind://schemas/model/v1"
_TRAIN_ROWS = ProjectNodeOutput(
    artifact_type="dataset.messages.train", schema_ref=_MESSAGES
)
_VAL_ROWS = ProjectNodeOutput(
    artifact_type="dataset.messages.validation", schema_ref=_MESSAGES
)
_TRAINED_MODEL = ProjectNodeOutput(artifact_type="model.checkpoint", schema_ref=_MODEL)
_REPORT = ProjectNodeOutput(
    artifact_type="evaluation.report",
    schema_ref="echomind://schemas/evaluation-report/v1",
)
_SECRET_FIELD = re.compile(
    r"(?:api|access|private|secret|session)key|authorization|cookie|password|"
    r"clientsecret|credential|token$"
)
_SECRET_ASSIGNMENT = re.compile(
    r"\b(?:[\w.-]*(?:api[_-]?key|access[_-]?key|secret[_-]?key|password|token)|"
    r"authorization|cookie)[\"']?\s*[:=]\s*(?!\s)[\"']?([^\s;,'\"]+)",
    re.IGNORECASE,
)
_SECRET_VALUE = re.compile(
    r"\b(?:Bearer\s+[\w.+/=-]{12,}|wandb_[\w-]{20,}|sk-[\w-]{16,}|"
    r"eyJ[\w-]+\.[\w-]+\.[\w-]+)\b",
    re.IGNORECASE,
)


def _validate_credentials(
    value: object, *, wandb_reference: bool, path: tuple[str | int, ...] = ()
) -> None:
    if isinstance(value, str):
        recipe = read_prepared_dataset_recipe(value)
        if recipe is not None:
            _validate_credentials(
                recipe.model_dump(mode="json"),
                wandb_reference=wandb_reference,
                path=path,
            )
            return
    if isinstance(value, dict):
        value = without_platform_key_references(value)
        for key, item in value.items():
            field = (*path, key)
            if _SECRET_FIELD.search(re.sub(r"[^a-z0-9]", "", key.casefold())):
                if item is False and field == (
                    "verification",
                    "output_uri_binding",
                    "credential_assignment_in_command",
                ):
                    continue
                if (
                    key in {"dataflow_credential_task_id", "reward_credential_task_id"}
                    and isinstance(item, str)
                    and re.fullmatch(r"[0-9]{1,64}", item)
                ):
                    continue
                if key == "wandb_credential_task_id" and wandb_reference:
                    continue
                if key == "wandb_api_key" and (
                    item in (None, "")
                    or (wandb_reference and item == _WANDB_KEY_MARKER)
                ):
                    continue
                raise ValueError("Persisted workflow contains a credential field.")
            _validate_credentials(item, wandb_reference=wandb_reference, path=field)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _validate_credentials(
                item, wandb_reference=wandb_reference, path=(*path, index)
            )
    elif isinstance(value, str) and (
        _SECRET_VALUE.search(value)
        or any(
            not match.group(1).startswith("$")
            for match in _SECRET_ASSIGNMENT.finditer(value)
        )
    ):
        raise ValueError("Persisted workflow contains a credential value.")


def consolidation_context(
    project: ProjectInfo,
    conversations_root: Path,
    *,
    task_ids: Mapping[str, str] | None = None,
    approved_project: ProjectView | None = None,
) -> ConsolidationContext:
    if approved_project and (
        approved_project.project_id.replace("-", "")
        != project.project.project_id.replace("-", "")
        or approved_project.conversation_id != project.project.conversation_id
        or (
            approved_project.cluster
            and approved_project.cluster != project.project.cluster
        )
    ):
        raise ValueError("The approved plan does not belong to this Project.")
    by_type = _stages(project)
    store = FileProductStore(conversations_root / project.project.conversation_id)
    evidence = select_consolidation_evidence(
        store,
        task_ids=task_ids,
        direct_train="dataset" not in by_type,
        approved_project=approved_project,
        native_evaluations=native_consolidation_evaluations(
            conversations_root, approved_project
        ),
    )
    receipts = store.load_workflow_execution_requests()
    direct = evidence.direct_training_data
    dataset_receipt = (
        receipts.get("sdk:" + evidence.dataset.task_id) if evidence.dataset else None
    )
    native = evidence.eval.native_evaluation
    eval_receipt = receipts.get("sdk:" + evidence.eval.task_id)
    eval_reference = (
        eval_receipt.correlation.execution
        if approved_project
        and evidence.eval.source == "workflow_execution_request"
        and eval_receipt
        and eval_receipt.correlation
        else None
    )
    if direct is not None:
        dataset_source = normalize_workspace_path(direct.splits["train"])
    elif dataset_receipt and dataset_receipt.dataset_recipe:
        dataset_source = normalize_workspace_path(
            dataset_receipt.dataset_recipe.source_path
        )
    elif approved_project and approved_project.baseline:
        dataset_source = from_storage_api_path(
            approved_project.baseline.request.source_path
        )
    else:
        raise ValueError("Dataset needs a confirmed source in its recipe or baseline.")
    if native is not None and native.config.frozen_reward is not None:
        validation_dataset = native_validation_dataset(native)
    else:
        validation_dataset = _approved_path(
            by_type["evaluator"],
            names=MODEL_EVALUATION_DATA_INPUTS,
            evaluation_role="dataset",
            plan_task_id=eval_reference.task_id if eval_reference else None,
            optional=native is not None,
        )
        if validation_dataset is None and native is not None:
            validation_dataset = native_validation_dataset(native)
    data = {
        "project_id": project.project.project_id,
        "evidence": evidence.model_dump(mode="json"),
        "source_graph_sha256": _source_graph_digest(project.graph),
        "source_batch": _approved_path(
            by_type["train" if direct else "dataset"], source_path=dataset_source
        ),
        "base_model": _approved_path(by_type["train"], names={"base_model"}),
        "validation_dataset": validation_dataset,
    }
    train_receipt = receipts.get("sdk:" + evidence.train.task_id)
    reader = sft_reader(train_receipt.workflow) if train_receipt else None
    validation_path = reader.paths.get("val_data_path") if reader else None
    declaration = train_receipt.replay_binding if train_receipt else None
    if declaration is not None:
        original_validation = declaration.original_inputs.get("validation_dataset")
        if isinstance(original_validation, str):
            validation_path = original_validation
    fixed_train = (
        _approved_path(by_type["train"], source_path=validation_path, optional=True)
        if validation_path
        else None
    )
    if direct is not None:
        if dataset_source == validation_dataset:
            raise ValueError("训练批次不能使用 Eval 固定验证集。")
        if direct.splits.get("val") != fixed_train:
            raise ValueError("Train 验证文件与已确认的训练计划不符。")
        data["train_uses_validation"] = fixed_train is not None
    if fixed_train:
        data["training_validation"] = fixed_train
    elif (
        declaration is not None
        and "validation_dataset" not in declaration.input_names()
    ):
        data["train_uses_validation"] = False
    elif approved_project and _confirmed_train_only(store, evidence, approved_project):
        data["train_uses_validation"] = False
    return ConsolidationContext.model_validate(
        {
            **data,
            "evidence_sha256": canonical_sha256(data),
            "approved_project": approved_project,
        }
    )


def _confirmed_train_only(
    store: FileProductStore, evidence: ConsolidationEvidence, project: ProjectView
) -> bool:
    receipt = store.load_workflow_execution_requests().get(
        "sdk:" + evidence.train.task_id
    )
    if not receipt or not receipt.correlation or not receipt.correlation.execution:
        return False
    task_id = receipt.correlation.execution.task_id
    task = next((t for t in project.plan.tasks if t.id == task_id), None)
    if not task:
        return False
    nodes, edges = receipt.workflow.get("nodes"), receipt.workflow.get("edges")
    if not isinstance(nodes, list) or not isinstance(edges, list):
        return False
    builders = [
        (node.get("id"), data.get("config"))
        for node in nodes
        if isinstance(node, dict)
        and isinstance(data := node.get("data"), dict)
        and data.get("nodeType") == "DatasetConfigBuilderNode"
    ]
    if len(builders) != 1:
        return False
    node_id, config = builders[0]
    if not isinstance(node_id, str) or not isinstance(config, dict):
        return False
    connected = [
        edge.get("targetHandle")
        for edge in edges
        if isinstance(edge, dict) and edge.get("target") == node_id
    ]
    return (
        bool(config.get("train_data_path") or "train_data_path" in connected)
        and not config.get("val_data_path")
        and "val_data_path" not in connected
    )


def _stages(project: ProjectInfo) -> dict[str, ProjectNode]:
    nodes = {node.type: node for node in project.graph.nodes}
    if project.project.lifecycle != "development":
        raise ValueError("Reopen the Project before preparing an execution plan.")
    if len(nodes) != len(project.graph.nodes) or nodes.keys() not in (
        _NODE_STAGES.keys(),
        {"train", "evaluator"},
    ):
        raise ValueError("执行方案需要各一个 Train 和 Eval，Dataset 可选。")
    return nodes


def _approved_path(
    node: ProjectNode,
    *,
    names: set[str] | None = None,
    optional: bool = False,
    evaluation_role: str | None = None,
    plan_task_id: str | None = None,
    source_path: str | None = None,
) -> str | None:
    resources = {
        resource["id"]: resource.get("uri")
        for resource in (node.config.get("resources") or ())
        if isinstance(resource, dict) and isinstance(resource.get("id"), str)
    }
    source_resources = {key for key, value in resources.items() if value == source_path}
    tasks = node.config.get("tasks") or ()
    if plan_task_id and len(tasks) > 1:
        tasks = [
            task
            for task in tasks
            if isinstance(task, dict) and task.get("id") == plan_task_id
        ]
    inputs = [
        item
        for task in tasks
        if isinstance(task, dict)
        for item in (task.get("inputs") or ())
        if isinstance(item, dict)
        and (
            item.get("resource_id") in source_resources
            if source_path is not None
            else (
                item.get("evaluation_role") == evaluation_role
                if evaluation_role and item.get("evaluation_role")
                else item.get("name") in (names or ())
            )
        )
        and not item.get("task_id")
        and not item.get("output_name")
    ]
    if not inputs and optional:
        return None
    paths = {resources.get(item.get("resource_id")) for item in inputs}
    if len(paths) != 1:
        if source_path is not None:
            raise ValueError(
                f"Stage {node.id} source is not bound to an approved input resource."
            )
        expected = " or ".join(sorted(names or ()))
        raise ValueError(f"Stage {node.id} needs one confirmed {expected} source.")
    path = paths.pop()
    if not isinstance(path, str):
        raise ValueError(f"Stage {node.id} has an unbound input resource.")
    return normalize_workspace_path(path)


def _input(contract: ProjectNodeOutput, **binding: str) -> ProjectNodeInput:
    return ProjectNodeInput(
        artifact_type=contract.artifact_type,
        schema_ref=contract.schema_ref,
        binding=ProjectNodeInputBinding.model_validate(binding),
    )


def train_requires_batch_validation(
    context: ConsolidationContext, runtime: JsonObject
) -> bool:
    declaration = runtime.get("replay_binding")
    roles = (
        ReplayBinding.model_validate(declaration).input_names() if declaration else None
    )
    return bool(
        context.train_uses_validation
        and not context.training_validation
        and (roles is None or "validation_dataset" in roles)
    )


def _stage_inputs_outputs(
    kind: str,
    context: ConsolidationContext,
    stage_nodes: dict[str, ProjectNode],
    config: JsonObject,
) -> tuple[dict[str, ProjectNodeInput], dict[str, ProjectNodeOutput]]:
    dataset, train = stage_nodes.get("dataset"), stage_nodes["train"]
    if kind == "dataset":
        return {
            "source_batch": ProjectNodeInput(
                artifact_type="dataset.source",
                schema_ref="echomind://schemas/dataset-source/v1",
                binding=ProjectNodeInputBinding(kind="run_input", name="source_batch"),
            ),
        }, {
            "train_messages": _TRAIN_ROWS,
            "val_messages": _VAL_ROWS.model_copy(
                update={
                    "required": context.train_uses_validation
                    and not context.training_validation
                }
            ),
        }
    if kind == "train":
        inputs = {
            "train_dataset": (
                _input(_TRAIN_ROWS, kind="run_input", name="source_batch")
                if dataset is None
                else _input(
                    _TRAIN_ROWS,
                    kind="node_output",
                    node_id=dataset.id,
                    port="train_messages",
                )
            ),
            "base_model": _input(
                _TRAINED_MODEL, kind="literal", value=context.base_model
            ),
        }
        declaration = config.get("replay_binding")
        roles = (
            ReplayBinding.model_validate(declaration).input_names()
            if declaration
            else None
        )
        if context.train_uses_validation and (
            roles is None or "validation_dataset" in roles
        ):
            if context.training_validation:
                inputs["validation_dataset"] = _input(
                    _VAL_ROWS, kind="literal", value=context.training_validation
                )
            elif dataset is not None:
                inputs["validation_dataset"] = _input(
                    _VAL_ROWS,
                    kind="node_output",
                    node_id=dataset.id,
                    port="val_messages",
                )
            else:
                raise ValueError("直连训练只能绑定固定验证集。")
        return inputs, {"trained_model": _TRAINED_MODEL}
    inputs = {
        "candidate_model": _input(
            _TRAINED_MODEL, kind="node_output", node_id=train.id, port="trained_model"
        ),
        "validation_dataset": _input(
            _VAL_ROWS, kind="literal", value=context.validation_dataset
        ),
    }
    bindings = config.get("workflow_bindings")
    if (
        config.get("provider") == "pyromind.platform.evaluation"
        or (isinstance(bindings, dict) and "base_model" in bindings.values())
        or (
            "replay_binding" in config
            and "base_model"
            in ReplayBinding.model_validate(config["replay_binding"]).input_names()
        )
    ):
        inputs["base_model"] = _input(
            _TRAINED_MODEL, kind="literal", value=context.base_model
        )
    return inputs, {"eval_report": _REPORT}


def compile_consolidation(
    project: ProjectInfo, context: ConsolidationContext, proposal: ConsolidationProposal
) -> RuntimeContractUpgradeDraft:
    if proposal.evidence_sha256 != context.evidence_sha256:
        raise ValueError(
            "The proposal is for different Project content or task evidence."
        )
    stage_nodes = _stages(project)
    direct = context.evidence.direct_training_data
    if ("dataset" in stage_nodes) != (proposal.dataset_runtime is not None) or (
        "dataset" in stage_nodes
    ) != (context.evidence.dataset is not None):
        raise ValueError("执行方案的 Dataset 与研发阶段不一致。")
    configs = {
        "dataset": (proposal.dataset_runtime, context.evidence.dataset),
        "train": (proposal.train_runtime, context.evidence.train),
        "evaluator": (proposal.evaluator_runtime, context.evidence.eval),
    }
    nodes: list[ProjectNode] = []
    for node in project.graph.nodes:
        executor = _EXECUTORS[node.type]
        config, provenance = configs[node.type]
        if config is None or provenance is None:
            raise ValueError(f"Missing execution evidence for {node.id}.")
        if provenance.native_evaluation is not None and config != (
            native_evaluation_runtime(provenance.native_evaluation)
        ):
            raise ValueError("Native Eval must retain its verified scoring recipe.")
        inputs, outputs = _stage_inputs_outputs(node.type, context, stage_nodes, config)
        if node.type == "dataset":
            outputs["val_messages"] = _VAL_ROWS.model_copy(
                update={
                    "required": train_requires_batch_validation(
                        context, proposal.train_runtime
                    )
                }
            )
        _validate_stage_config(
            node, config, inputs, provenance.task_id, provenance.definition_sha256
        )
        if node.type == "train" and proposal.follow_serving_model:
            try:
                config = _with_serving_model_replay(config, context.base_model)
            except (AttributeError, KeyError, TypeError, ValueError) as exc:
                raise PublicationValidationError(
                    [
                        PublicationIssue(
                            code="serving_model_train_invalid",
                            message=f"Train {node.id} could not bind the verified "
                            f"serving model input. {str(exc)[:1500]}",
                            node_id=node.id,
                        )
                    ]
                ) from exc
        node_config = {
            **node.config,
            executor: {**config, "checkpoint_evaluation": True}
            if node.type == "train"
            and context.evidence.eval.native_evaluation is not None
            else config,
            "development_evidence": provenance.model_dump(mode="json"),
        }
        if node.type in {"train", "evaluator"}:
            node_config.pop(FOLLOW_SERVING_MODEL_CONFIG, None)
            if proposal.follow_serving_model is not None:
                node_config[FOLLOW_SERVING_MODEL_CONFIG] = proposal.follow_serving_model
        if node.type == "train" and direct is not None:
            node_config.update(
                {
                    "batch_label_source": "collection",
                    "batch_validation_source": "fixed"
                    if context.training_validation
                    else "none",
                    "direct_train_fields": dict(direct.train_fields),
                    "direct_validation_dataset": context.validation_dataset,
                    "runtime_input_defaults": {"source_batch": context.source_batch},
                }
            )
            if context.training_validation:
                node_config["fixed_validation_path"] = context.training_validation
        if node.type == "dataset":
            for field in (
                "batch_label_source",
                "batch_validation_source",
                "fixed_validation_path",
            ):
                if field in proposal.model_fields_set:
                    policy = proposal.model_dump(include={field}, exclude_none=True)
                    previous = node_config.get(field)
                    if policy and previous is not None and previous != policy[field]:
                        raise ValueError(
                            f"Dataset policy {field} conflicts with the Project"
                        )
                    node_config.update(policy)
            node_config["runtime_input_defaults"] = {
                "source_batch": context.source_batch
            }
        nodes.append(
            node.model_copy(
                update={
                    "launch_mode": "executor",
                    "executor": executor,
                    "config": node_config,
                    "inputs": inputs,
                    "outputs": outputs,
                }
            )
        )
    graph = ProjectGraph.model_validate(
        {**project.graph.model_dump(mode="json"), "nodes": nodes}
    )
    candidate = ProjectInfo(project=project.project, graph=graph)
    draft = build_runtime_contract_draft(candidate)
    compile_working_graph(
        ProjectInfo(
            project=project.project,
            graph=graph.model_copy(update={"nodes": draft.nodes}),
        ),
        publication_mode="production",
    )
    return draft


def _with_serving_model_replay(config: JsonObject, base_model: str) -> JsonObject:
    declaration = config.get("replay_binding")
    if declaration is None:
        return config
    replay = ReplayBinding.model_validate(declaration)
    if "base_model" in replay.input_names():
        return config
    workflow = config.get("workflow")
    if not isinstance(workflow, dict):
        raise ValueError("The Train replay needs its archived source graph.")
    binding = training_base_model_binding(workflow)
    if binding is None or normalize_workspace_path(binding[1]) != base_model:
        raise ValueError(
            "The archived Studio model_path differs from the research base model."
        )
    path, archived_value = binding
    replay = replay.model_copy(
        update={
            "workflow_bindings": {**replay.workflow_bindings, path: "base_model"},
            "original_inputs": {**replay.original_inputs, "base_model": archived_value},
        }
    )
    return {**config, **replay_runtime_config(workflow, replay)}


def validate_consolidation_stage(
    project: ProjectInfo,
    context: ConsolidationContext,
    stage: ConsolidationStageName,
    config: JsonObject,
) -> JsonObject | None:
    nodes = _stages(project)
    receipts = {
        "dataset": context.evidence.dataset,
        "train": context.evidence.train,
        "eval": context.evidence.eval,
    }
    receipt = receipts[stage]
    if receipt is None:
        raise ValueError("直连训练没有 Dataset 阶段。")
    node = nodes["evaluator" if stage == "eval" else stage]
    native = receipt.native_evaluation
    if native is not None and config != (native_evaluation_runtime(native)):
        raise ValueError("Native Eval must retain its verified scoring recipe.")
    inputs, _ = _stage_inputs_outputs(node.type, context, nodes, config)
    return _validate_stage_config(
        node, config, inputs, receipt.task_id, receipt.definition_sha256
    )


def _validate_stage_config(
    node: ProjectNode,
    config: JsonObject,
    inputs: Mapping[str, ProjectNodeInput],
    task_id: str,
    definition_sha256: str,
) -> JsonObject | None:
    validate_persisted_payload(config)
    if config.get("dataflow_credential_task_id") not in (None, task_id):
        raise ValueError(
            "Dataset credential reference must use the selected research task."
        )
    reward_task = config.get("reward_credential_task_id")
    if reward_task is not None and (node.type != "train" or reward_task != task_id):
        raise ValueError("Reward credential reference must use this Train task.")
    _validate_credentials(
        config,
        wandb_reference=(
            node.type == "train" and config.get("wandb_credential_task_id") == task_id
        ),
    )
    if node.type == "evaluator" and config.get("provider") == (
        "pyromind.platform.evaluation"
    ):
        FrozenNativeEvaluation.model_validate(config.get("native_evaluation"))
        return None
    if "replay_binding" in config:
        declaration = ReplayBinding.model_validate(config["replay_binding"])
        if f"sha256:{declaration.workflow_sha256}" != definition_sha256:
            raise ValueError(
                "Workflow binding does not match the selected research task."
            )
        workflow = config.get("workflow")
        if not isinstance(workflow, dict):
            raise ValueError("Workflow binding requires the archived source graph.")
        canonical = replay_runtime_config(workflow, declaration)
        if any(config.get(key) != value for key, value in canonical.items()):
            raise ValueError("Workflow runtime differs from its verified binding.")
    if node.type == "dataset":
        if not isinstance(config.get("workflow"), dict):
            raise ValueError(f"Node {node.id} needs an inline frozen workflow.")
        DatasetWorkflowConfig.model_validate(config).validate_workflow_inputs(
            input_ports=inputs
        )
        return None
    return _validate_workflow_render(node, config=config, inputs=inputs)


def _validate_workflow_render(
    node: ProjectNode, *, config: JsonObject, inputs: Mapping[str, ProjectNodeInput]
) -> JsonObject:
    values = {
        "project_id": "probe",
        "release_id": "probe-release",
        "stage_run_id": "probe-stage",
        "node_id": node.id,
        "graph_run_id": "consolidation-probe-run",
    }
    errors: list[str] = []
    workflow = config.get("workflow")
    if not isinstance(workflow, dict) or not all(
        isinstance(workflow.get(key), list) for key in ("nodes", "edges")
    ):
        errors.append(
            f"Node {node.id} needs an inline frozen workflow with workflow.nodes "
            "and workflow.edges arrays."
        )
    selection = config.get("artifact_selection")
    if node.type == "evaluator" and selection != "evaluation_report":
        errors.append(
            f"Stage {node.id} must select evaluation_report in artifact_selection."
        )
    if node.type == "train" and selection == "evaluation_report":
        errors.append(f"Stage {node.id} must produce a model.")
    if "replay_binding" in config:
        binding = ReplayBinding.model_validate(config["replay_binding"])
        unknown = binding.input_names() - inputs.keys() - values.keys() - {"output_uri"}
        if unknown:
            errors.append(
                f"Stage {node.id} references unavailable inputs: {sorted(unknown)}. "
                f"Available inputs: {sorted(inputs)}."
            )

    template = config.get("output_uri")
    output_uri = None
    try:
        if not isinstance(template, str) or not any(
            field in {"graph_run_id", "stage_run_id"}
            for _, field, _, _ in Formatter().parse(template)
        ):
            errors.append(
                f"Stage {node.id} needs a run-specific output_uri "
                "with {graph_run_id} or {stage_run_id}."
            )
        if isinstance(template, str):
            output_uri = normalize_workspace_path(template.format_map(values))
    except (AttributeError, IndexError, KeyError, ValueError):
        errors.append(f"Stage {node.id} has an invalid output_uri template.")

    artifact = config.get("artifact_uri")
    artifact_uri = None
    if artifact is not None:
        try:
            if not isinstance(artifact, str):
                raise ValueError("Invalid artifact_uri.")
            artifact_uri = normalize_workspace_path(
                artifact.format_map({**values, "output_uri": output_uri})
            )
        except (AttributeError, IndexError, KeyError, ValueError):
            errors.append(f"Stage {node.id} has an invalid artifact_uri template.")

    if output_uri is not None:
        if node.type == "evaluator" and not output_uri.endswith(".json"):
            errors.append(
                f"Stage {node.id} output_uri must be the evaluation JSON report."
            )
        if (
            artifact_uri is not None
            and artifact_uri != output_uri
            and not artifact_uri.startswith(f"{output_uri}/")
        ):
            errors.append("Artifact must be inside the run-specific output.")
    if errors:
        raise ValueError(" ".join(errors))
    assert output_uri is not None
    probes = {
        port: contract.binding.value
        if contract.binding.kind == "literal"
        else f"/workspace/consolidation-probe/{port}"
        for port, contract in inputs.items()
    }
    spec = TrainWorkflowSpec.model_validate(
        {
            "task_name": "consolidation-probe",
            "cluster": "probe",
            "conversation_id": "probe",
            "workflow": workflow,
            "workflow_path": config.get("workflow_path"),
            "wandb_credential_task_id": config.get("wandb_credential_task_id"),
            "bindings": config.get("workflow_bindings", {}),
            "workflow_templates": config.get("workflow_templates", {}),
            "inputs": probes,
            "output_uri": output_uri,
            "artifact_uri": artifact_uri,
            "artifact_selection": selection,
            "output_node_id": config.get("output_node_id"),
            "output_parameter": config.get("output_parameter", "output_path"),
            "command_template": config.get("command_template"),
            "command_binding_path": config.get("command_binding_path"),
            "template_values": {**values, "output_uri": output_uri},
        }
    )
    assert spec.workflow is not None
    try:
        rendered = prepare_workflow_for_submission(spec.workflow, spec=spec)
    except TrainRuntimeError as exc:
        raise ValueError(
            f"Stage {node.id} could not render its workflow bindings."
        ) from exc
    if node.type == "train" and (reader := sft_reader(rendered)):
        expected = {"train_data_path": probes["train_dataset"]}
        if "validation_dataset" in probes:
            expected["val_data_path"] = probes["validation_dataset"]
        if any(
            key in reader.paths and reader.paths[key] != value
            for key, value in expected.items()
        ):
            raise ValueError(
                "Train 读取的训练或验证文件与 Dataset 已校验的输出端口不匹配。"
            )
    if "replay_binding" in config:
        declaration = ReplayBinding.model_validate(config["replay_binding"])
        missing = {
            port
            for port, contract in inputs.items()
            if contract.binding.kind != "literal"
            and port not in declaration.input_names()
        }
        if missing:
            raise ValueError(f"Stage {node.id} must bind inputs: {sorted(missing)}")
        return rendered
    rendered_nodes = json.dumps(rendered.get("nodes"))
    for port, uri in probes.items():
        if uri not in rendered_nodes:
            raise ValueError(f"Stage {node.id} workflow must bind {port}.")
    if output_uri not in rendered_nodes:
        raise ValueError(f"Stage {node.id} workflow must bind its run-specific output.")
    return rendered


def apply_consolidation(
    store: ProjectStore,
    project: ProjectInfo,
    *,
    conversations_root: Path,
    task_ids: Mapping[str, str],
    proposal: ConsolidationProposal,
    expected_proposal_sha256: str,
    approved_project: ProjectView | None = None,
    load_current_proposal: Callable[
        [ConsolidationContext], ConsolidationProposal | None
    ]
    | None = None,
) -> ProjectInfo:
    project_id = project.project.project_id
    with ProjectLease(store.root, project_id).acquire():
        current = store.load(project_id, owner_user_id=project.project.owner_user_id)
        context = consolidation_context(
            current,
            conversations_root,
            task_ids=task_ids,
            approved_project=approved_project,
        )
        if load_current_proposal is not None:
            latest = load_current_proposal(context)
            if latest is None:
                raise ValueError(
                    "The proposal changed. Review it again before applying."
                )
            proposal = latest
        if (
            canonical_sha256(proposal.model_dump(mode="json"))
            != expected_proposal_sha256
        ):
            raise ValueError("The proposal changed. Review it again before applying.")
        if GraphRunStore(store.root).active(project_id) is not None:
            raise ValueError(
                "Finish the active run before updating the execution plan."
            )
        draft = compile_consolidation(current, context, proposal)
        try:
            recorded = read_model(compilation_path(store, context), _ReviewedReplay)
        except FileNotFoundError:
            recorded = None
        if (
            recorded is None
            or recorded.evidence_sha256 != context.evidence_sha256
            or recorded.proposal != proposal
            or (
                recorded.dataset_replay is not None
                and recorded.dataset_replay.dataset_runtime_sha256
                != canonical_sha256(proposal.dataset_runtime)
            )
        ):
            raise ValueError("此方案与当前研发证据或配方不匹配，请重新生成后审阅。")
        replay = (
            recorded.dataset_replay.model_dump(mode="json")
            if recorded.dataset_replay is not None
            else None
        )
        nodes = pin_adopted_nodes(
            project_id,
            draft.nodes,
            context.evidence_sha256,
            expected_proposal_sha256,
            recorded.assets,
            replay,
        )
        adopted = store.save(
            ProjectInfo(
                project=current.project,
                graph=current.graph.model_copy(
                    update={"nodes": nodes, "edges": draft.edges}
                ),
            )
        )
        archive_adoption(
            store.root,
            adopted,
            context.evidence_sha256,
            expected_proposal_sha256,
            recorded.assets,
            replay,
            conversations_root,
        )
        return adopted
