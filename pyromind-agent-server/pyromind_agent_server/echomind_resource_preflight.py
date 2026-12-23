"""Read-only checks for an approved project's runtime resource proposal."""

import asyncio
import json
import re
from dataclasses import dataclass
from hashlib import sha256
from pathlib import PurePosixPath
from typing import Literal

from pyromind_sdk.client.base import PyroMindAPIError

from pyromind_agent_server.echomind_native_evaluation import native_validation_dataset
from pyromind_agent_server.echomind_projects import ProjectRecord
from pyromind_agent_server.echomind_publication import PublishedGraph
from pyromind_agent_server.echomind_runtime_slots import (
    EchoMindTracerProvider,
    RuntimeSlot,
    RuntimeSlotEnsureError,
    RuntimeSlotService,
    RuntimeSlotSetupRequest,
    _gpu_product_code,
    _inference_name,
    _private_sdk_request,
    _require_matching_inference,
    _tracer_name,
)
from pyromind_agent_server.echomind_sandbox_storage import _require_sandbox
from pyromind_agent_server.evaluation_storage import build_evaluation_storage
from pyromind_common.platform.evaluation_jobs import sample_envelope
from pyromind_common.platform.training_replay import _graph as _training_graph
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.native_evaluation import FrozenNativeEvaluation
from pyromind_runtime.domain.project_storage import ProjectStorageBinding
from pyromind_runtime.domain.storage_paths import (
    AGENT_STORAGE_ROOT,
    normalize_workspace_path,
    to_storage_api_path,
)
from pyromind_runtime.ports.project_storage import StorageBindingBlocked
from pyromind_runtime.ports.storage import (
    EvaluationStorageMissingError,
    EvaluationStorageUnavailableError,
    EvidenceRangeReader,
)


@dataclass(frozen=True)
class ResourceCheck:
    name: str
    status: Literal["ok", "warning", "blocked"]
    message: str


_TERMINAL = {"failed", "error", "terminated", "stopped", "deleted", "canceled"}
_RUNNING = {"running", "ready"}


def _inference(
    provider: EchoMindTracerProvider, setup: RuntimeSlotSetupRequest, slot: RuntimeSlot
) -> ResourceCheck:
    create = setup.serving_inference_create
    bound = slot.serving_inference
    identity = setup.resource_id() if create is None else bound and bound.resource_id
    if identity:
        job = provider.client.inference.get_job(identity)
        if job.id != identity:
            return ResourceCheck("Inference", "blocked", "平台返回了其他推理实例。")
    else:
        assert create is not None
        job = provider.find_serving_inference(_inference_name(slot.project_id))
        if job is None:
            if slot.serving_inference_submission_pending:
                return ResourceCheck("Inference", "warning", "上次提交结果仍待核实。")
            return _gpu(provider, create.gpu_card)
    if create is not None and not (setup.model_preparation or slot.model_preparation):
        try:
            _require_matching_inference(job, create)
        except RuntimeSlotEnsureError:
            return ResourceCheck(
                "Inference", "blocked", "项目原有实例与部署配置不一致。"
            )
    if job.status.lower() in _TERMINAL:
        return ResourceCheck(
            "Inference", "blocked", "待复用实例已停止，请先恢复或重新选择。"
        )
    if job.status.lower() not in _RUNNING or not job.endpoint_url:
        return ResourceCheck(
            "Inference", "warning", "已有实例尚未就绪，继续搭建时会再次探活。"
        )
    return ResourceCheck(
        "Inference", "ok", "已有实例运行中，将复用并探活，无需新申请 GPU。"
    )


def _gpu(provider: EchoMindTracerProvider, card: str) -> ResourceCheck:
    code = _gpu_product_code(card)
    matches = [
        item
        for item in provider.client.get_gpu_info()
        if code
        in {_gpu_product_code(item.name), _gpu_product_code(item.display_name or "")}
    ]
    if matches and all(item.disable for item in matches):
        return ResourceCheck(
            "GPU", "blocked", f"当前集群未启用 {code}，请调整资源方案。"
        )
    if any(item.available and not item.disable for item in matches):
        return ResourceCheck(
            "GPU", "ok", f"{code} 当前可申请，实际分配以调度结果为准。"
        )
    return ResourceCheck("GPU", "warning", f"{code} 暂无可用确认，提交后可能需要排队。")


def _tracer(
    provider: EchoMindTracerProvider, setup: RuntimeSlotSetupRequest, slot: RuntimeSlot
) -> ResourceCheck:
    jobs = provider.client.echomind.list()
    active = sum(job.status.lower() in _RUNNING for job in jobs)
    pending = sum(
        job.status.lower() in {"starting", "pending", "creating"} for job in jobs
    )
    usage = f"本账号运行中 {active} 个，启动中 {pending} 个。"
    identity = setup.attach_existing_tracer_id or (
        slot.tracer and slot.tracer.resource_id
    )
    existing = next(
        (
            job
            for job in jobs
            if (
                job.job_id == identity
                if identity
                else job.name == _tracer_name(slot.project_id)
            )
        ),
        None,
    )
    if existing is not None:
        if existing.status.lower() in _TERMINAL:
            return ResourceCheck(
                "Tracer", "blocked", usage + "待复用实例已停止，请先恢复。"
            )
        return ResourceCheck("Tracer", "ok", usage + "已有实例，搭建时将复核转发。")
    if identity:
        return ResourceCheck(
            "Tracer", "warning", usage + "列表中未找到指定实例，请核对绑定。"
        )
    # List pagination gives a row count, not the account's quota.
    previous = re.search(r"EchoMind 实例配额已满（(\d+/\d+)）", slot.error or "")
    note = f"上次平台返回配额已满（{previous[1]}）。" if previous else ""
    return ResourceCheck("Tracer", "warning", usage + note + "平台未提供实时配额上限。")


def _storage(
    provider: EchoMindTracerProvider, binding: ProjectStorageBinding | None
) -> ResourceCheck:
    if not binding:
        return ResourceCheck(
            "后台 Storage",
            "warning",
            "首次 Tracer JSONL 采集会创建并绑定项目 CPU 沙箱（4 核、8 GiB）。",
        )
    if binding.status == "ready":
        try:
            _require_sandbox(provider.client.sandboxes, binding.config)
        except StorageBindingBlocked:
            pass
        else:
            return ResourceCheck("后台 Storage", "ok", "绑定沙箱运行中，挂载配置有效。")
    return ResourceCheck("后台 Storage", "warning", "请重新检查绑定沙箱及挂载权限。")


def _train_limits(runtime: dict) -> dict:
    workflow = runtime.get("workflow")
    graph = _training_graph(workflow) if isinstance(workflow, dict) else None
    if not graph:
        return {}
    target = str(runtime.get("output_node_id"))
    trainer = graph.nodes.get(target)
    if not trainer or trainer.kind not in ("ModelTrainGRPONode", "ModelTrainSFTNode"):
        return {}
    dataset = graph.source(
        target, "dataset_config", "DatasetConfigBuilderNode", "dataset_config"
    )
    extra = dataset and graph.source(
        dataset.identity,
        "dataset_extra_config",
        "DatasetExtraConfigBuilderNode",
        "dataset_extra_config",
    )
    grpo = trainer.kind == "ModelTrainGRPONode" and graph.source(
        target,
        "grpo_extra_config",
        "GRPOTrainingExtraConfigBuilderNode",
        "grpo_extra_config",
    )
    return {
        "Train max_seq_length": extra and extra.config.get("max_seq_length"),
        "Train max_prompt_length": grpo and grpo.config.get("max_prompt_length"),
    }


def _media_sample(
    storage: EvidenceRangeReader, dataset: str, raw: bytes, mapping: dict
) -> ResourceCheck:
    unknown = ResourceCheck("验证集媒体", "warning", "未能确认首条样本的媒体可读。")
    try:
        first = json.loads(raw.partition(b"\n")[0])
        media = first.get(mapping["media_field"]) if isinstance(first, dict) else None
        if isinstance(media, list) and media:
            media = media[0]
        root = PurePosixPath(dataset).parent
        base = mapping.get("media_base_dir", str(root))
        if (
            not isinstance(media, str)
            or not isinstance(base, str)
            or not root.is_relative_to("/workspace")
            or root == PurePosixPath("/workspace")
            or "%" in media + base
        ):
            return unknown
        path = normalize_workspace_path(str(PurePosixPath(base) / media))
        image = PurePosixPath(path)
        if not image.is_relative_to(root) or image.suffix.lower() not in {
            ".jpg",
            ".jpeg",
            ".png",
            ".webp",
            ".gif",
            ".bmp",
        }:
            return unknown
        if storage.read_evidence_range(to_storage_api_path(path), 0, 32):
            return ResourceCheck("验证集媒体", "ok", "首条样本的一张图片文件头可读。")
    except (
        EvaluationStorageMissingError,
        EvaluationStorageUnavailableError,
        ValueError,
    ):
        pass
    return unknown


def _validation_checks(
    evidence: FrozenNativeEvaluation,
    dataset: str,
    envelope: dict,
    context: RequestContext,
    preview: bool,
) -> list[ResourceCheck]:
    path = to_storage_api_path(dataset)
    if "%" in path or (
        path.startswith(f"{AGENT_STORAGE_ROOT}/")
        and not path.startswith(f"{AGENT_STORAGE_ROOT}/{evidence.conversation_id}/")
    ):
        return [ResourceCheck("固定验证集", "warning", "未能确认文件路径归属。")]
    source = f"{PurePosixPath(path).name} · Eval #{evidence.run_id}"
    if not evidence.dataset_sha256:
        return [ResourceCheck("固定验证集", "warning", f"{source} 未记录文件摘要。")]
    storage = build_evaluation_storage(context, timeout=3, read_attempts=1)
    try:
        raw = storage.read_bounded(path, 4 * 1024 * 1024)
    except EvaluationStorageMissingError:
        return [ResourceCheck("固定验证集", "blocked", f"{source} 绑定的文件不存在。")]
    if sha256(raw).hexdigest() != evidence.dataset_sha256:
        return [
            ResourceCheck("固定验证集", "blocked", f"{source} 文件与评测回执不符。")
        ]
    checks = [ResourceCheck("固定验证集", "ok", f"{source} 文件摘要与评测回执一致。")]
    mapping = envelope.get("dataset_mapping")
    if (
        preview
        and isinstance(mapping, dict)
        and isinstance(mapping.get("media_field"), str)
    ):
        checks.append(_media_sample(storage, dataset, raw, mapping))
    return checks


async def _input_checks(
    setup: RuntimeSlotSetupRequest,
    project: ProjectRecord,
    release: PublishedGraph,
    context: RequestContext,
    preview: bool,
) -> list[ResourceCheck]:
    checks = []
    limits = {}
    if create := setup.serving_inference_create:
        limits["Inference 提案 max_model_len"] = create.max_model_len
    for node in release.nodes:
        runtime = node.config.get(node.executor)
        if not isinstance(runtime, dict):
            continue
        if node.executor == "train_runtime":
            limits.update(_train_limits(runtime))
        if node.executor != "evaluator_runtime" or not runtime.get("native_evaluation"):
            continue
        try:
            evidence = FrozenNativeEvaluation.model_validate(
                runtime["native_evaluation"]
            )
            dataset = native_validation_dataset(evidence)
            port = node.inputs.get("validation_dataset")
            if (
                evidence.project_id != project.project_id
                or evidence.conversation_id != project.conversation_id
                or evidence.owner_user_id != context.user_id
                or evidence.cluster != project.cluster
                or not port
                or port.binding.kind != "literal"
                or port.binding.value != dataset
            ):
                raise ValueError("Unverified validation binding")
            sample = sample_envelope(evidence.config.sample_data)
            envelope = sample if isinstance(sample, dict) else {}
            generation = envelope.get("generation")
            if isinstance(generation, dict):
                limits["Eval 生成 max_tokens"] = generation.get("max_tokens")
            checks.extend(
                await asyncio.wait_for(
                    asyncio.to_thread(
                        _validation_checks,
                        evidence,
                        dataset,
                        envelope,
                        context,
                        preview,
                    ),
                    timeout=7,
                )
            )
        except (ValueError, EvaluationStorageUnavailableError, TimeoutError):
            checks.append(
                ResourceCheck("固定验证集", "warning", "暂未核实固定验证集摘要。")
            )
    values = [f"{key}={v}" for key, v in limits.items() if type(v) is int and v > 0]
    if values and preview:
        checks.append(
            ResourceCheck(
                "输入长度",
                "warning",
                " · ".join(values) + "。各项含义不同，未用分词器实测图文长度。",
            )
        )
    return checks


async def resource_checks(
    service: RuntimeSlotService,
    setup: RuntimeSlotSetupRequest,
    project: ProjectRecord,
    release: PublishedGraph,
    context: RequestContext,
    *,
    include_storage: bool = False,
    binding: ProjectStorageBinding | None = None,
) -> list[ResourceCheck]:
    provider = service.provider
    if not isinstance(provider, EchoMindTracerProvider):
        return []
    project_id = project.project_id
    slot = service.store.load_optional(project_id) or RuntimeSlot(project_id=project_id)
    checks = []

    def inspect() -> list[ResourceCheck]:
        with _private_sdk_request():
            for name, check in (("Inference / GPU", _inference), ("Tracer", _tracer)):
                try:
                    checks.append(check(provider, setup, slot))
                except (PyroMindAPIError, RuntimeSlotEnsureError, ValueError, OSError):
                    checks.append(
                        ResourceCheck(
                            name, "warning", "暂时无法核实，搭建时将重新检查。"
                        )
                    )
            if include_storage:
                checks.append(_storage(provider, binding))
        return checks

    async def capacity() -> list[ResourceCheck]:
        try:
            return await asyncio.wait_for(asyncio.to_thread(inspect), timeout=10)
        except TimeoutError:
            return [
                *checks,
                ResourceCheck("平台", "warning", "部分资源查询超时，请刷新状态。"),
            ]

    platform, inputs = await asyncio.gather(
        capacity(), _input_checks(setup, project, release, context, include_storage)
    )
    return [*platform, *inputs]
