from pathlib import Path
from uuid import uuid4

import pytest

from pyromind_agent_server.echomind_acquisition import (
    AcquisitionBatch,
    AcquisitionSimulationStore,
    AcquisitionSource,
)
from pyromind_agent_server.echomind_cutover import (
    PairedCutoverConflict,
    require_drained_tracer,
)
from pyromind_agent_server.echomind_graph_runs import (
    GraphRun,
    GraphRunStore,
    RuntimeFailure,
    TaskRun,
)
from pyromind_agent_server.echomind_publication_batches import (
    WaitingForBatch,
    require_publishable_batches,
)
from pyromind_runtime.domain.base import utc_now
from pyromind_runtime.domain.batch_schedule import BatchReceipt, BatchScheduleState
from pyromind_runtime.infrastructure.file_batch_schedule_store import (
    FileBatchScheduleStore,
)


@pytest.fixture
def batch_run(tmp_path: Path) -> GraphRun:
    batch_id = "batch-00000000"
    return GraphRunStore(tmp_path).save(
        GraphRun(
            run_id=str(uuid4()),
            project_id=uuid4().hex,
            release_id=str(uuid4()),
            release_digest="sha256:" + "a" * 64,
            round_no=2,
            request_id="batch",
            trigger="tracer_batch",
            source_tracer_resource_id="tracer",
            source_batch_id=batch_id,
            inputs={
                "tracer_batch": {
                    "resource_id": "tracer",
                    "batch_id": batch_id,
                    "batch_index": 0,
                }
            },
            status="canceled",
            outcome="canceled",
            finished_at=utc_now(),
        )
    )


def test_stopped_collection_can_publish_without_releasing_tracer(
    tmp_path: Path, batch_run: GraphRun
) -> None:
    runs = GraphRunStore(tmp_path)
    collections = AcquisitionSimulationStore(tmp_path)
    pid = batch_run.project_id
    release = batch_run.release_id
    batch_id = batch_run.source_batch_id
    assert batch_id
    simulation = collections.create(
        project_id=pid,
        release_id=release,
        request_id="sample",
        source=AcquisitionSource(train_uri="train", val_uri="val", image_root="."),
        requested_rounds=1,
        requested_samples=1,
        splits=["train"],
        auto_start_graph_run=True,
    )

    def check() -> None:
        require_publishable_batches(tmp_path, pid, "tracer", release_id=release)

    with pytest.raises(WaitingForBatch, match="采集"):
        check()
    complete = collections.save(
        simulation.model_copy(
            update={
                "status": "succeeded",
                "finished_at": utc_now(),
                "completed_rounds": 1,
                "completed_samples": 1,
                "completed_sample_ids": ["sample"],
                "attempted_sample_ids": ["sample"],
                "tracer_resource_id": "tracer",
                "batch_ids": [batch_id],
                "batches": {
                    batch_id: AcquisitionBatch(
                        index=0, sample_ids=["sample"], claimed=True
                    )
                },
                "graph_run_ids": [batch_run.run_id],
            }
        )
    )
    with pytest.raises(WaitingForBatch, match="不一致"):
        check()
    source = dict(
        batch_run.inputs["tracer_batch"], simulation_id=simulation.simulation_id
    )
    run = runs.save(batch_run.model_copy(update={"inputs": {"tracer_batch": source}}))
    check()
    require_publishable_batches(tmp_path, pid, "tracer", release_id=str(uuid4()))
    assert collections.list(pid) == [complete]
    with pytest.raises(PairedCutoverConflict):
        require_drained_tracer(tmp_path, pid, "tracer", release_id=release)
    task = TaskRun(
        task_run_id=str(uuid4()),
        stage_run_id=str(uuid4()),
        provider="platform",
        idempotency_key="train",
        status="unknown",
        request_digest=run.release_digest,
    )
    runs.save_task_run(project_id=pid, graph_run_id=run.run_id, task_run=task)
    with pytest.raises(WaitingForBatch, match="第 2 轮"):
        check()
    runs.save_task_run(
        project_id=pid,
        graph_run_id=run.run_id,
        task_run=task.model_copy(
            update={"status": "canceled", "finished_at": utc_now()}
        ),
    )
    check()


def test_scheduled_batch_must_have_confirmed_claim_and_finished_run(
    tmp_path: Path, batch_run: GraphRun
) -> None:
    pid = batch_run.project_id
    schedule = FileBatchScheduleStore(tmp_path)
    runs = GraphRunStore(tmp_path)
    receipt = BatchReceipt(
        batch_id="batch-00000000",
        batch_index=0,
        tracer_resource_id="tracer",
        release_id=batch_run.release_id,
        run_id=batch_run.run_id,
        claimed=True,
        status="running",
        created_at=utc_now(),
    )

    def check(item: BatchReceipt) -> None:
        schedule.save(
            BatchScheduleState(project_id=pid, owner_user_id="42", receipts=(item,))
        )
        require_publishable_batches(
            tmp_path, pid, "tracer", release_id=batch_run.release_id
        )

    with pytest.raises(WaitingForBatch, match="领取"):
        check(receipt.model_copy(update={"status": "claim_uncertain"}))
    with pytest.raises(WaitingForBatch, match="不一致"):
        check(receipt.model_copy(update={"release_id": str(uuid4())}))
    with pytest.raises(WaitingForBatch, match="无法核对"):
        check(receipt.model_copy(update={"run_id": str(uuid4())}))
    failure = RuntimeFailure(category="external", message="training failed")
    failed = runs.save(
        batch_run.model_copy(
            update={"status": "failed", "outcome": "failed", "failure": failure}
        )
    )
    check(receipt)
    pending = failure.model_copy(update={"details": {"cancellation_pending": True}})
    runs.save(failed.model_copy(update={"failure": pending}))
    with pytest.raises(WaitingForBatch, match="未确认结束"):
        check(receipt)
    runs.save(
        batch_run.model_copy(
            update={"status": "succeeded", "outcome": "baseline_retained"}
        )
    )
    check(receipt)
