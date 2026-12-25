"""Prepare the selected Storage range for an EchoMind GraphRun."""

from pathlib import Path, PurePosixPath
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from pyromind_agent_server.echomind_graph_runs import GraphRun
from pyromind_agent_server.echomind_projects import ProjectNode
from pyromind_agent_server.echomind_publication import PublishedGraph
from pyromind_agent_server.echomind_storage import project_directory, read_model
from pyromind_common.platform.sample_batch import SampleBatchStorage
from pyromind_runtime.domain.echomind_resources import (
    MAX_TRACER_BATCH_SIZE,
    recommended_tracer_size,
)
from pyromind_runtime.domain.storage_paths import normalize_workspace_path
from pyromind_runtime.domain.training_strategy import (
    TrainingPlan,
    TrainingRecipe,
    TrainingStrategy,
)


BATCH_SAMPLE_REQUEST_PREFIX = "batch-sample:"
MAX_BATCH_SAMPLE_COUNT = 1000


class BatchSampleProgress(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source_path: str = Field(min_length=1, max_length=4000)
    offset: int = Field(ge=0, le=2**53 - 1, strict=True)
    limit: int = Field(ge=1, le=MAX_TRACER_BATCH_SIZE, strict=True)

    @field_validator("source_path")
    @classmethod
    def workspace_source(cls, value: str) -> str:
        return normalize_workspace_path(value)


class BatchSampleSelection(BatchSampleProgress):
    request_id: UUID
    training_strategy: TrainingStrategy = "published"


class TrainingPlanPreview(TrainingPlan):
    recommended_sample_count: int | None = Field(default=None, gt=0)


def training_recipe(nodes: list[ProjectNode]) -> TrainingRecipe:
    trainers = [node for node in nodes if node.type == "train"]
    if len(trainers) != 1:
        raise ValueError("快速验收需要一个 Train 环节，请选择完整复现。")
    config = trainers[0].config
    runtime = config.get("train_runtime", config)
    workflow = runtime.get("workflow") if isinstance(runtime, dict) else None
    if not isinstance(workflow, dict):
        raise ValueError("快速验收需要标准训练工作流，请选择完整复现。")
    try:
        return TrainingRecipe.from_workflow(workflow)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("无法解析训练工作流，请选择完整复现。") from exc


def _one_step_samples(recipe: TrainingRecipe) -> int:
    return min(
        recipe.samples_per_step,
        recipe.sample_limit or MAX_BATCH_SAMPLE_COUNT,
        MAX_BATCH_SAMPLE_COUNT,
    )


def quick_sample_limit(nodes: list[ProjectNode]) -> int | None:
    try:
        return _one_step_samples(training_recipe(nodes))
    except ValueError:
        return None


def preview_training_plan(
    release: PublishedGraph, sample_count: int, training_strategy: TrainingStrategy
) -> TrainingPlanPreview:
    filtered = any(node.type == "dataset" for node in release.nodes)
    try:
        recipe = training_recipe(release.nodes)
        plan = recipe.plan(sample_count, training_strategy, filtered=filtered)
        recommended = (
            _one_step_samples(recipe)
            if training_strategy == "quick"
            else recommended_tracer_size(recipe)
        )
        return TrainingPlanPreview(
            **plan.model_dump(), recommended_sample_count=recommended
        )
    except (KeyError, TypeError, ValueError) as exc:
        if training_strategy == "quick":
            if isinstance(exc, ValueError):
                raise
            raise ValueError("无法解析训练工作流，请选择完整复现。") from exc
        return TrainingPlanPreview(
            training_strategy="published",
            sample_count=sample_count,
            algorithm="Train",
            filtered=filtered,
            steps=None,
            save_steps=None,
            checkpoints=None,
        )


def prepare_quick_debug_inputs(
    release: PublishedGraph,
    *,
    inputs: dict[str, object],
    request_id: str,
    limit: int | None,
    conversation_id: str,
    storage: object,
) -> dict[str, object]:
    if limit is None:
        limit = _one_step_samples(training_recipe(release.nodes))
    preview_training_plan(release, limit, "quick")
    train = next(node for node in release.nodes if node.type == "train")
    datasets = [node for node in release.nodes if node.type == "dataset"]
    if train.executor != "train_runtime" or len(datasets) > 1:
        raise ValueError("快速调试需要标准训练节点及唯一批次输入，请选择完整复现。")
    port = train.inputs.get("train_dataset")
    if datasets:
        dataset = datasets[0]
        if (
            not port
            or port.binding.kind != "node_output"
            or port.binding.node_id != dataset.id
        ):
            raise ValueError("快速调试需要 Train 读取本次 Dataset 的输出。")
        port = dataset.inputs.get("source_batch")
    if not port or port.binding.kind != "run_input" or not port.binding.name:
        raise ValueError("快速调试需要可替换的批次输入，请选择完整复现。")
    name = port.binding.name
    source = inputs.get(name)
    if not isinstance(source, str):
        raise ValueError("请提供快速调试的数据源路径。")
    selection = BatchSampleProgress(source_path=source, offset=0, limit=limit)
    path = PurePosixPath(selection.source_path)
    if not datasets and path.suffix.lower() != ".jsonl":
        raise ValueError("直连训练需要带标签的 JSONL 文件。")
    for node in release.nodes:
        validation = node.inputs.get("validation_dataset")
        holdout = validation.binding.value if validation else None
        if validation and validation.binding.kind == "run_input":
            holdout = inputs.get(validation.binding.name or "")
        fixed = (
            node.config.get("direct_validation_dataset"),
            node.config.get("fixed_validation_path"),
            holdout,
        )
        for item in fixed:
            if isinstance(item, str) and PurePosixPath(item).is_relative_to(path):
                raise ValueError("快速调试的训练批次不能包含固定验证集。")
    output_root = (
        f"/workspace/.pyromind-agent/{UUID(conversation_id).hex}/project-batches/"
        f"debug/{UUID(request_id)}"
    )
    prepared = materialize_sample_batch(
        storage=storage,
        source_path=selection.source_path,
        output_root=output_root,
        offset=selection.offset,
        limit=selection.limit,
        train_fields=None if datasets else train.config.get("direct_train_fields"),
    )
    prepared = normalize_workspace_path(prepared)
    if PurePosixPath(output_root) not in PurePosixPath(prepared).parents or (
        not datasets and not prepared.lower().endswith(".jsonl")
    ):
        raise ValueError("调试批次未写入本次请求的独立目录。")
    return {**inputs, name: prepared}


class BatchSampleRequest(BaseModel):
    selection: BatchSampleSelection
    release_id: str
    release_digest: str
    input_name: str
    prepared_path: str | None = None

    def matches_run(self, run: GraphRun) -> bool:
        return (
            run.request_id
            == f"{BATCH_SAMPLE_REQUEST_PREFIX}{self.selection.request_id}"
            and run.execution_mode == "published"
            and run.training_strategy == self.selection.training_strategy
            and run.trigger == "manual"
            and run.release_id == self.release_id
            and run.release_digest == self.release_digest
            and self.prepared_path is not None
            and run.inputs.get(self.input_name) == self.prepared_path
        )


def batch_sample_request_path(
    projects_root: Path, project_id: str, request_id: UUID
) -> Path:
    return (
        project_directory(projects_root, project_id)
        / "batch-sample-requests"
        / f"{request_id}.json"
    )


def read_run_sample_batch(
    projects_root: Path, run: GraphRun
) -> BatchSampleProgress | None:
    if not run.request_id.startswith(BATCH_SAMPLE_REQUEST_PREFIX):
        return None
    try:
        request_id = UUID(run.request_id.removeprefix(BATCH_SAMPLE_REQUEST_PREFIX))
        path = batch_sample_request_path(projects_root, run.project_id, request_id)
        record = read_model(path, BatchSampleRequest)
    except (OSError, ValueError):
        return None
    if not record.matches_run(run):
        return None
    return BatchSampleProgress(
        source_path=record.selection.source_path,
        offset=record.selection.offset,
        limit=record.selection.limit,
    )


def materialize_sample_batch(
    *,
    storage: object,
    source_path: str,
    output_root: str,
    offset: int,
    limit: int,
    train_fields: dict[str, str] | None = None,
) -> str:
    if not isinstance(storage, SampleBatchStorage):
        raise ValueError("当前 Project 的 Storage 工作区不可用，无法准备采集批次。")
    if train_fields:
        return storage.materialize_sample_batch(
            source_path=source_path,
            output_root=output_root,
            offset=offset,
            limit=limit,
            train_fields=train_fields,
        )
    return storage.materialize_sample_batch(
        source_path=source_path, output_root=output_root, offset=offset, limit=limit
    )
