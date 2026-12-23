from __future__ import annotations

import json
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path

from pyromind_common.platform.evaluation_jobs import (
    CheckpointEvalRequest,
    checkpoint_evaluation_storage_root,
)
from pyromind_runtime.application.model_evaluation_plan import (
    checkpoint_comparison_task,
    checkpoint_eval_tasks,
    checkpoint_watch_task,
    evaluation_dataset_path,
)
from pyromind_runtime.application.native_evaluation_delivery import (
    verified_checkpoint_selection,
)
from pyromind_runtime.domain.native_evaluation import FrozenNativeEvaluation
from pyromind_runtime.domain.preparation import ProjectView
from pyromind_runtime.domain.storage_paths import (
    from_storage_api_path,
    normalize_workspace_path,
)
from pyromind_runtime.infrastructure.file_product_store import FileProductStore
from pyromind_runtime.infrastructure.sqlite_checkpoint_evaluations import (
    CheckpointEvaluations,
)
from pyromind_runtime.ports.storage import StorageFileDigestReader


def native_consolidation_evaluations(
    root: Path, approved: ProjectView | None
) -> tuple[FrozenNativeEvaluation, ...]:
    if approved is None or not (root / ".checkpoint-evaluations.sqlite3").is_file():
        return ()
    store = FileProductStore(root / approved.conversation_id)
    owner = store.owner_id()
    route = approved.cluster
    if not owner or not route:
        return ()
    reward = approved.reward_bundle
    if reward is not None and reward.cluster != route:
        return ()
    ledger = CheckpointEvaluations(root)
    attempts = ledger.attempts(
        owner, approved.conversation_id, approved.project_id, route
    )
    policy = store.preparation_policy()
    bindings = checkpoint_eval_tasks(approved, policy)
    result = []
    for watch in ledger.watches(owner, route, conversation=approved.conversation_id):
        if watch["project"] != approved.project_id or not watch["config"].get(
            "managed"
        ):
            continue
        task = checkpoint_watch_task(approved, policy, watch)
        if task is None:
            continue
        watch = {
            **watch,
            "config": {**watch["config"], "node_aliases": [task.id]},
        }
        summary = ledger.summary(watch)
        row = verified_checkpoint_selection(
            watch,
            attempts,
            ledger.remember_watch_steps(watch, set()),
            summary,
        )
        if row is None or not summary:
            continue
        delivery = (
            checkpoint_comparison_task(
                approved, bindings, task.stage_id, watch["training_node"]
            )
            or task
        )
        config = CheckpointEvalRequest.model_validate(row["config"])
        if config.inference_mode != "local":
            continue
        receipt = row["receipt"]
        checksum = receipt.get("script_sha256")
        if not isinstance(checksum, str):
            continue
        scope = json.dumps(
            [owner, approved.conversation_id, approved.project_id, route]
        )
        script_root = checkpoint_evaluation_storage_root(
            scope, config, approved.conversation_id
        )
        result.append(
            FrozenNativeEvaluation(
                owner_user_id=owner,
                conversation_id=approved.conversation_id,
                project_id=approved.project_id,
                cluster=route,
                plan_sequence=approved.plan_sequence,
                task_id=delivery.id,
                training_task_id=watch["training_node"],
                training_attempt=int(config.training_run.rsplit(":", 1)[-1]),
                config=config,
                script_uri=from_storage_api_path(
                    f"{script_root}/versions/{checksum}/score.py"
                ),
                script_sha256=checksum,
                job_id=receipt["job_id"],
                run_id=receipt["run_id"],
                report_uri=from_storage_api_path(receipt["report_path"]),
                metrics_uri=from_storage_api_path(receipt["metrics_path"]),
                model_uri=row["config"]["model_path"],
                dataset_sha256=receipt["dataset_sha256"] if reward else None,
                ranking_order=tuple(summary.get("ranking_order") or ()),
            )
        )
    return tuple(result)


def native_evaluation_runtime(evidence: FrozenNativeEvaluation) -> dict:
    return {
        "provider": "pyromind.platform.evaluation",
        "checkpoint_mode": "all_saved",
        "native_evaluation": evidence.model_dump(mode="json"),
    }


def native_validation_dataset(evidence: FrozenNativeEvaluation) -> str:
    path = evaluation_dataset_path(evidence.config.sample_data)
    if path is None:
        raise ValueError("Native Eval requires a fixed validation dataset")
    return normalize_workspace_path(path)


def verify_native_reward_inputs(
    evidence: FrozenNativeEvaluation, read_asset: Callable[[str], bytes]
) -> None:
    reward = evidence.config.frozen_reward
    if reward is None:
        return
    manifest = from_storage_api_path(reward["directory"]) + "/manifest.json"
    if sha256(read_asset(manifest)).hexdigest() != reward["manifest_sha256"]:
        raise ValueError("The frozen Reward manifest has changed.")
    dataset = native_validation_dataset(evidence)
    checksum = (
        read_asset.file_sha256(dataset)
        if isinstance(read_asset, StorageFileDigestReader)
        else sha256(read_asset(dataset)).hexdigest()
    )
    if checksum != evidence.dataset_sha256:
        raise ValueError("The frozen validation dataset has changed.")


def verify_native_evaluation_script(
    evidence: FrozenNativeEvaluation, content: bytes
) -> None:
    if sha256(content).hexdigest() != evidence.script_sha256:
        raise ValueError("The frozen Eval scoring script has changed.")
