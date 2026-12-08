from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

from pyromind_common.platform.evaluation_jobs import (
    CheckpointEvalRequest,
    checkpoint_evaluation_storage_root,
)
from pyromind_runtime.application.model_evaluation_plan import (
    checkpoint_eval_stage_id,
    checkpoint_eval_tasks,
    checkpoint_evaluation_task,
)
from pyromind_runtime.domain.native_evaluation import FrozenNativeEvaluation
from pyromind_runtime.domain.preparation import ProjectView
from pyromind_runtime.domain.storage_paths import from_storage_api_path
from pyromind_runtime.infrastructure.file_product_store import FileProductStore
from pyromind_runtime.infrastructure.sqlite_checkpoint_evaluations import (
    CheckpointEvaluations,
)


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
    ledger = CheckpointEvaluations(root)
    attempts = ledger.attempts(
        owner, approved.conversation_id, approved.project_id, route
    )
    bindings = checkpoint_eval_tasks(approved, store.preparation_policy())
    result = []
    for watch in ledger.watches(owner, route, conversation=approved.conversation_id):
        if watch["project"] != approved.project_id:
            continue
        stage = checkpoint_eval_stage_id(
            approved,
            store.preparation_policy(),
            watch["training_node"],
            watch["config"]["node_id"],
        )
        if stage is None:
            continue
        task = checkpoint_evaluation_task(
            approved,
            bindings,
            stage,
            watch["training_node"],
            node_id=watch["config"]["node_id"],
        )
        if task is None:
            continue
        summary = ledger.summary(watch)
        if summary is None:
            continue
        selected = [
            row
            for row in attempts
            if row["training_run"] == watch["training_run"]
            and row["node"] == watch["config"]["node_id"]
            and row["step"] == summary.get("selected_step")
            and row["id"] in summary.get("attempt_ids", [])
            and row["status"] == "completed"
        ]
        if len(selected) != 1:
            continue
        row = selected[0]
        config = CheckpointEvalRequest.model_validate(row["config"])
        receipt = row["receipt"]
        identity = receipt.get("verified_execution")
        if (
            config.inference_mode != "local"
            or config.model_path != summary.get("selected_model")
            or not isinstance(identity, dict)
            or any(
                identity.get(key) != value
                for key, value in {
                    "run_id": receipt.get("run_id"),
                    "training_run": config.training_run,
                    "stage": config.node_id,
                    "step": config.step,
                    "checkpoint": config.checkpoint,
                    "model_path": config.model_path,
                }.items()
            )
        ):
            continue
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
                task_id=task.id,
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
                model_uri=summary["selected_model"],
            )
        )
    return tuple(result)


def native_evaluation_runtime(evidence: FrozenNativeEvaluation) -> dict:
    return {
        "provider": "pyromind.platform.evaluation",
        "checkpoint_mode": "all_saved",
        "native_evaluation": evidence.model_dump(mode="json"),
    }


def verify_native_evaluation_script(
    evidence: FrozenNativeEvaluation, content: bytes
) -> None:
    if sha256(content).hexdigest() != evidence.script_sha256:
        raise ValueError("The frozen Eval scoring script has changed.")
