"""Check the complete set of Studio evaluations before delegating selection."""

from collections.abc import Mapping

from pyromind_runtime.application.checkpoint_ready import (
    checkpoint_steps,
    read_checkpoint_json,
)
from pyromind_runtime.application.sdk_execution_metadata import (
    studio_checkpoint_producer,
)
from pyromind_runtime.domain.experiment_execution import ExperimentExecutionView
from pyromind_runtime.domain.experiment_plans import ExperimentTask
from pyromind_runtime.domain.preparation import ProjectView
from pyromind_runtime.domain.snapshot import ConversationSnapshot
from pyromind_runtime.domain.storage_paths import (
    from_storage_api_path,
    to_storage_api_path,
)
from pyromind_runtime.infrastructure.file_product_store import FileProductStore
from pyromind_runtime.ports.storage import EvaluationStorage


def _validation_result(
    storage: EvaluationStorage,
    directory: str,
    model: str,
    dataset: str,
    reward_digest: str,
) -> tuple:
    root = to_storage_api_path(directory)
    manifest = read_checkpoint_json(storage, f"{root}/run_manifest.json", 2 << 20)
    metrics = read_checkpoint_json(storage, f"{root}/metrics.json", 2 << 20)
    report = read_checkpoint_json(storage, f"{root}/report.json", 2 << 20)
    total = metrics.get("total")
    if (
        manifest.get("run_id") != root.rsplit("/", 1)[-1]
        or manifest.get("dataset_role") != "validation"
        or manifest.get("reward_manifest_sha256") != reward_digest
        or not manifest.get("dataset_sha256")
        or not manifest.get("evaluation_config_sha256")
        or not isinstance(manifest.get("generation"), dict)
        or report.get("status") != "succeeded"
        or report.get("evaluation_status") != "validated"
        or report.get("metrics") != metrics
        or type(total) is not int
        or total <= 0
        or metrics.get("successful_predictions") != total
        or metrics.get("evaluated_cases") != total
        or metrics.get("reused_predictions")
    ):
        raise ValueError(f"{model} 的验证集评测未完成或与冻结 Reward 不一致。")
    for value, expected in (
        (manifest.get("model_reference"), model),
        (metrics.get("model_reference"), model),
        (metrics.get("dataset_path"), dataset),
    ):
        if not isinstance(value, str) or to_storage_api_path(
            value
        ) != to_storage_api_path(expected):
            raise ValueError(f"{model} 的评测产物与 Studio 回执不一致。")
    return (
        total,
        manifest["dataset_sha256"],
        manifest.get("media_sha256"),
        manifest.get("dataset_config"),
        manifest["evaluation_config_sha256"],
        manifest["generation"],
        manifest.get("runtime_sha256"),
    )


def verify_studio_selection(
    store: FileProductStore,
    project: ProjectView,
    snapshot: ConversationSnapshot,
    train: ExperimentTask,
    task: ExperimentTask,
    source: ExperimentExecutionView,
    receipts: Mapping[str, tuple[str, str]],
    row: dict,
    storage: EvaluationStorage,
) -> None:
    """Use only the registered attempt's signed graphs and their own output roots."""
    requests = store.load_workflow_execution_requests()
    producer = studio_checkpoint_producer(store, project, snapshot, train.id, requests)
    if producer is None or project.reward_bundle is None:
        raise ValueError("未找到本轮训练和冻结 Reward 的有效回执。")
    directory = to_storage_api_path(producer.directory)
    steps = checkpoint_steps(storage, producer.directory)
    expected = {f"{directory}/checkpoint-{step}" for step in steps}
    primary = source.platform_task_id
    if not primary or not expected:
        raise ValueError("请核对本轮训练保存的 checkpoint 和对应的评测任务。")
    candidates = {}
    for identifier in source.platform_task_ids or (primary,):
        paths = receipts.get(identifier)
        request = requests.get("sdk:" + identifier)
        if not paths or not request or not request.evaluation_output_dir:
            raise ValueError(f"缺少 Studio 任务 {identifier} 的有效评测回执。")
        model, dataset = paths
        candidates[identifier] = (
            request.evaluation_output_dir,
            to_storage_api_path(model),
            dataset,
        )
    evaluated = {model for _, model, _ in candidates.values()}
    if evaluated - expected:
        raise ValueError("评测模型与本轮训练保存的 checkpoint 不一致。")
    if missing := expected - evaluated:
        names = "、".join(sorted(path.rsplit("/", 1)[-1] for path in missing))
        raise ValueError(f"尚缺 {names} 的验证集评测。")
    name = next(output.name for output in task.outputs if output.kind == "model")
    outputs = row.get("verified_outputs")
    selected = outputs.get(name) if isinstance(outputs, dict) else None
    if (
        primary not in candidates
        or not isinstance(selected, str)
        or to_storage_api_path(selected) != candidates[primary][1]
    ):
        raise ValueError(f"请将 {name} 与选中 checkpoint 的平台评测任务对应。")
    comparison = None
    evidence = row.get("evidence_paths")
    paths = list(evidence) if isinstance(evidence, list) else []
    for root, model, dataset in candidates.values():
        result = _validation_result(
            storage, root, model, dataset, project.reward_bundle.manifest_digest
        )
        if comparison is not None and comparison != result:
            raise ValueError("各 checkpoint 的验证集、样本数或评测配置不一致。")
        comparison = result
        for filename in ("metrics.json", "predictions.jsonl", "report.json"):
            path = from_storage_api_path(root) + "/" + filename
            if path not in paths:
                paths.append(path)
    row["verified_outputs"] = {name: from_storage_api_path(selected)}
    row["evidence_paths"] = paths
