import asyncio
from hashlib import sha256
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import ValidationError

from harness_adapter.pi_adapter.adapter import (
    PiAdapter,
    _evaluation_arguments,
    _PiSession,
)
from harness_adapter.pi_adapter.persistence import PiSessionFiles
from harness_adapter.pi_adapter.protocol import SandboxEndpointError
from harness_adapter.pi_adapter.sandbox_workspace import RemoteSandboxWorkspace
from pyromind_common.platform.evaluation_html import (
    EvaluationHtml,
    InvalidEvaluationHtml,
)
from pyromind_common.platform.evaluation_jobs import CheckpointEvalWatch
from pyromind_common.platform.training_data import TrainingDataSpec
from pyromind_runtime.application.preparation import reuse_training_check
from pyromind_runtime.application.task_monitor import TaskMonitor
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.snapshot import ExternalTaskState
from pyromind_runtime.infrastructure.sqlite_task_monitor_store import (
    SQLiteTaskMonitorStore,
)
from pyromind_runtime.ports.task_monitor import TaskQueryUnavailable, TaskStatus


def monitored(tmp_path, query):
    store = SQLiteTaskMonitorStore(tmp_path / "checks.db")
    host = Mock()
    host.task_monitor_context.return_value = RequestContext("owner")
    host.task_monitor_state.side_effect = lambda conv, task: ExternalTaskState(
        task_id=task,
        kind="workflow_run",
        status="running",
        submitted_at="s",
        updated_at="u",
        x_cluster=conv,
    )
    host.deliver_external_task_status = AsyncMock()
    host.resume_monitored_task = AsyncMock()
    monitor = TaskMonitor(store, Mock(query=query), host, clock=lambda: 10)
    return store, host, monitor


async def test_slow_route_cannot_block_completion_on_another_cluster(tmp_path):
    ready = asyncio.Event()

    async def query(task, context):
        if task == "slow":
            await asyncio.wait_for(ready.wait(), 1)
        return TaskStatus("succeeded")

    store, host, monitor = monitored(tmp_path, query)
    host.deliver_external_task_status.side_effect = lambda *a, **kw: ready.set()
    store.register("west", "slow", 1)
    store.register("east", "fast", 2)
    assert await monitor.check_due() == 2
    assert (
        host.deliver_external_task_status.await_args_list[0].kwargs["task_id"] == "fast"
    )
    assert not store.claim(1000, 10)


async def test_route_backoff_and_lease_recovery(tmp_path):
    query = AsyncMock(side_effect=TaskQueryUnavailable(80))
    store, host, monitor = monitored(tmp_path, query)
    for tid in ["a", "b"]:
        store.register("east", tid, 1)
    await monitor.check_due(limit=1)
    await monitor.check_due(limit=1)
    query.assert_awaited_once()
    assert store.claim(89, 1) is None
    assert store.claim(90, 1)
    host.deliver_external_task_status.assert_not_called()


async def test_delayed_query_does_not_revert_terminal_callback(tmp_path):
    store, host, monitor = monitored(
        tmp_path, AsyncMock(return_value=TaskStatus("running"))
    )
    task = host.task_monitor_state("east", "train")
    host.task_monitor_state.side_effect = [
        task,
        task.model_copy(update={"status": "succeeded"}),
    ]
    store.register("east", "train", 1)
    await monitor.check_due()
    assert host.deliver_external_task_status.await_args.kwargs["status"] == "succeeded"


def test_watch_null_slots_only():
    args: JsonObject = dict(
        operation="watch",
        training_run="p:train:1",
        training_node="train",
        node_id="eval",
        directory="/workspace/new",
        rubric="score",
        recipe="rr",
        sample_data="/workspace/val.jsonl",
        gpu_product="gpu",
        model=None,
        model_path=None,
        step=None,
        scoring_script_path=None,
        openai_endpoint=None,
    )
    assert (
        CheckpointEvalWatch.model_validate(_evaluation_arguments(args)).training_node
        == "train"
    )
    for patch in [
        dict(model="other"),
        dict(unknown=None),
        dict(frozen_reward=None),
        dict(rubric=None),
    ]:
        with pytest.raises(ValidationError):
            CheckpointEvalWatch.model_validate(_evaluation_arguments(args | patch))


async def test_template_warmup_reuses_only_identical_empty_html_in_same_sandbox(
    tmp_path, monkeypatch
):
    from pyromind_common.platform.evaluation_html import render_evaluation

    adapter = PiAdapter(tmp_path / "conversations", terminal_backend="os-sandbox")
    session = _PiSession(
        session_id="s",
        workspace_root=tmp_path,
        files=PiSessionFiles(tmp_path),
        config={},
        context=RequestContext("owner"),
    )
    workspace = AsyncMock(return_value=Mock(spec=RemoteSandboxWorkspace))
    monkeypatch.setattr(adapter, "_workspace", workspace)
    html = render_evaluation("pcb", [], hosted=True, placeholder=True)
    proof = {
        "engine": "chromium",
        "sha256": {"hosted": sha256(html.encode()).hexdigest()},
        "sample_count": 0,
    }
    runner = AsyncMock(return_value=proof)
    monkeypatch.setattr(adapter, "_stage_runner", runner)
    watch = {"training_run": "t", "config": {"node_id": "eval", "layout": "pcb"}}
    await adapter._warm_report_template(session, watch, "preflight")
    warm = runner.await_args
    assert warm is not None
    assert warm.args[2]["report_type"] == "placeholder" and warm.args[2]["step"] is None
    assert warm.kwargs["observation_group"].training_run == "t"

    async def check(candidate):
        return await adapter._checkpoint_report_validation(
            session, "w", candidate, step=1
        )

    assert await check(EvaluationHtml(html)) == proof
    runner.assert_awaited_once()
    await check(EvaluationHtml(html, local=html))
    await check(EvaluationHtml(html + " "))
    assert runner.await_count == 3
    workspace.return_value = Mock(spec=RemoteSandboxWorkspace)
    await check(EvaluationHtml(html))
    assert runner.await_count == 4
    session.placeholder_proof = None
    runner.side_effect = InvalidEvaluationHtml("unavailable")
    await adapter._warm_report_template(session, watch, "preflight")
    assert not session.placeholder_proof
    with pytest.raises(InvalidEvaluationHtml):
        await check(EvaluationHtml(html))


async def test_agent_final_browsers_overlap_without_resetting_newer_cooldown(
    tmp_path, monkeypatch
):
    from harness_adapter.pi_adapter.agent_workspace import AgentWorkspace

    adapter = PiAdapter(tmp_path / "conversations", terminal_backend="os-sandbox")
    session = _PiSession(
        session_id="s",
        workspace_root=tmp_path,
        files=PiSessionFiles(tmp_path),
        config={},
        context=RequestContext("owner"),
    )
    workspace = Mock(spec=AgentWorkspace)
    monkeypatch.setattr(adapter, "_workspace", AsyncMock(return_value=workspace))
    first, failed = asyncio.Event(), asyncio.Event()
    opened = []

    async def run(_session, _role, evidence, *_args, **_kwargs):
        assert evidence["report_type"] == "final"
        assert evidence["workspace_ready_ms"] >= 0
        assert evidence["validation_queue_ms"] >= 0
        step = evidence["step"]
        opened.append(step)
        if step == 1:
            first.set()
            await asyncio.wait_for(failed.wait(), timeout=3)
        elif step == 2:
            failed.set()
            raise SandboxEndpointError("offline")
        return {"step": step}

    monkeypatch.setattr(adapter, "_stage_runner", run)

    async def check(step):
        return await adapter._checkpoint_report_validation(
            session, "worker", EvaluationHtml("hosted", local="local"), step=step
        )

    pending = asyncio.create_task(check(1))
    await asyncio.wait_for(first.wait(), timeout=3)
    with pytest.raises(SandboxEndpointError):
        await check(2)
    assert await pending == {"step": 1}
    assert session.validation_failures == 1
    with pytest.raises(InvalidEvaluationHtml):
        await check(3)
    assert opened == [1, 2]
    session.validation_retry_at = 0
    assert await check(3) == {"step": 3}
    assert session.validation_failures == 0
    assert not session.validation_lock.locked()


async def test_no_validation_job_for_unavailable_actor(tmp_path, monkeypatch):
    adapter = PiAdapter(tmp_path / "conversations", terminal_backend="os-sandbox")
    session = _PiSession(
        session_id="s",
        workspace_root=tmp_path,
        files=PiSessionFiles(tmp_path),
        config={},
        context=RequestContext("owner"),
    )
    workspace = AsyncMock(
        side_effect=[SandboxEndpointError("offline"), Mock(spec=RemoteSandboxWorkspace)]
    )
    runner = AsyncMock(return_value={"valid": True})
    monkeypatch.setattr(adapter, "_workspace", workspace)
    monkeypatch.setattr(adapter, "_stage_runner", runner)

    async def validate():
        return await adapter._checkpoint_report_validation(
            session, "worker", EvaluationHtml("test"), step=315
        )

    with pytest.raises(SandboxEndpointError):
        await validate()
    for _ in range(10):
        with pytest.raises(InvalidEvaluationHtml):
            await validate()
    workspace.assert_awaited_once()
    runner.assert_not_awaited()
    session.validation_retry_at = 0
    assert await validate() == {"valid": True}
    runner.assert_awaited_once()


def test_verified_input_requires_same_content_and_no_external_media():
    spec = TrainingDataSpec(
        splits={"train": "/workspace/data/train.jsonl"},
        train_fields={"messages_field": "messages"},
    )
    result = {
        "unique_images": 0,
        "verifier_sha256": "v1",
        "media_sha256": sha256(b"[]").hexdigest(),
        "splits": {"train": {"sha256": "same"}},
    }
    assert reuse_training_check(result, spec, lambda _: "same", "v1") == result
    assert reuse_training_check(result, spec, lambda _: "new", "v1") is None
    assert reuse_training_check(result, spec, lambda _: "same", "v2") is None
    assert (
        reuse_training_check(
            result | {"unique_images": 1}, spec, lambda _: "same", "v1"
        )
        is None
    )


async def test_replaced_lease_never_delivers(tmp_path):
    async def expired(task, context) -> TaskStatus:
        assert store.claim(101, 90)
        return TaskStatus("succeeded")

    store, host, monitor = monitored(tmp_path, expired)
    store.register("west", "slow", 1)
    assert await monitor.check_due(limit=1) == 1
    host.deliver_external_task_status.assert_not_called()
    assert store.claim(190, 1) is None


async def test_old_attempt_cannot_finish_new_attempt(tmp_path):
    store, host, monitor = monitored(
        tmp_path, AsyncMock(return_value=TaskStatus("succeeded"))
    )
    task = host.task_monitor_state("east", "train")
    host.task_monitor_state.side_effect = [task, task.model_copy(update={"attempt": 2})]
    store.register("east", "train", 1)
    assert await monitor.check_due() == 1
    host.deliver_external_task_status.assert_not_called()
    assert store.claim(70, 1)


async def test_concurrent_delivery_joins_only_equal_inflight_callbacks():
    from pyromind_agent_server.workflow_status_dispatcher import (
        WorkflowStatusDispatcher,
    )

    started, finish = asyncio.Event(), asyncio.Event()
    runtime = Mock()
    runtime.resolve_external_task_owner.return_value = "conversation"
    runtime.resolve_callback_correlation.return_value = None

    async def deliver(*args, **kwargs):
        started.set()
        await finish.wait()

    runtime.deliver_external_task_status = AsyncMock(side_effect=deliver)
    dispatcher = WorkflowStatusDispatcher(runtime)

    async def notify():
        return await dispatcher.dispatch(task_id="t", status="Succeeded")

    first = asyncio.create_task(notify())
    await asyncio.wait_for(started.wait(), 2)
    second = asyncio.create_task(notify())

    async def joined():
        while runtime.resolve_callback_correlation.call_count < 2:
            await asyncio.sleep(0.001)

    await asyncio.wait_for(joined(), 2)
    await asyncio.sleep(0.01)
    finish.set()
    assert await first == await second
    runtime.deliver_external_task_status.assert_awaited_once()
    await notify()
    assert runtime.deliver_external_task_status.await_count == 2


async def test_actor_recovery_probes_the_original_workspace_before_retry(
    tmp_path, monkeypatch
):
    from harness_adapter.pi_adapter.actor_workspace import ActorWorkspace

    adapter = PiAdapter(tmp_path / "conversations", terminal_backend="os-sandbox")
    session = _PiSession(
        session_id="s",
        config={},
        context=RequestContext("owner"),
        workspace_root=tmp_path,
        files=PiSessionFiles(tmp_path),
    )
    session.validation_failures = 1
    workspace = Mock(spec=ActorWorkspace)
    workspace.transport.ready.side_effect = [TimeoutError(), None]
    monkeypatch.setattr(adapter, "_workspace", AsyncMock(return_value=workspace))
    runner = AsyncMock(return_value={"valid": True})
    monkeypatch.setattr(adapter, "_stage_runner", runner)
    with pytest.raises(TimeoutError):
        await adapter._checkpoint_report_validation(
            session, "worker", EvaluationHtml("test"), step=315
        )
    runner.assert_not_called()
    assert session.validation_failures == 2
    session.validation_retry_at = 0
    await adapter._checkpoint_report_validation(
        session, "worker", EvaluationHtml("test"), step=315
    )
    workspace.transport.ready.assert_called_with(timeout=3)
    runner.assert_awaited_once()
    assert session.validation_failures == 0


@pytest.mark.asyncio
async def test_init_replay_needs_verified_peer_and_does_not_block_eval(
    tmp_path, monkeypatch
):
    from contextlib import contextmanager

    from harness_adapter.pi_adapter import adapter as module

    adapter = PiAdapter(tmp_path / "conversations", terminal_backend="os-sandbox")
    monkeypatch.setattr(adapter, "_terminal_backend", "sandbox")
    session = _PiSession(
        session_id="s",
        workspace_root=tmp_path,
        files=PiSessionFiles(tmp_path),
        config={},
        context=RequestContext("owner"),
        eval_monitor=asyncio.current_task(),
    )
    watch = {
        "training_run": "t",
        "directory": "/path",
        "config": {"node_id": "eval", "managed": True},
    }
    ref = {"predictions_sha256": "xyz"}
    target = {"training_run": "t", "checkpoint": "/path/checkpoint-1", "step": 1}
    row = {
        **target,
        "id": "ck",
        "node": "eval",
        "kind": "checkpoint",
        "attempt": 1,
        "status": "completed",
        "config": {**target, "node_id": "eval", "model_path": "m"},
        "receipt": {"phase": "report_ready", "run_id": 1, "script_sha256": "script"},
    }

    def prepare():
        adapter._prepare_init_replay(session, watch, ref, [row], {1, 2})

    started, resume = asyncio.Event(), asyncio.Event()
    seen = []

    async def score(root, registered, reference, reports, rows, workspace):
        assert registered == watch and reference == ref
        assert [r["attempt_id"] for r in reports] == ["ck"]
        started.set()
        await resume.wait()
        return {"metrics": []}

    @contextmanager
    def observe(cid, activity, detail):
        seen.append((activity.role, detail))
        yield

    monkeypatch.setattr(adapter, "_checkpoint_activity", observe)
    replay = AsyncMock(side_effect=score)
    monkeypatch.setattr(module, "score_init_predictions", replay)
    prepare()
    assert not session.init_replays
    row["receipt"]["verified_execution"] = {
        **target,
        "stage": "eval",
        "model_path": "m",
        "run_id": 1,
    }
    watch["config"]["frozen_reward"] = {"version": "v"}
    row["config"]["frozen_reward"] = watch["config"]["frozen_reward"]
    prepare()
    assert not session.init_replays
    del watch["config"]["frozen_reward"], row["config"]["frozen_reward"]
    prepare()
    await asyncio.wait_for(started.wait(), 1)
    prepare()
    task = session.init_replays[("t", "eval")]
    assert not task.done()
    resume.set()
    await task
    prepare()
    replay.assert_awaited_once()
    assert seen[0][0] == "checkpoint_init_replay"
    assert seen[0][1].inputs == {"verified_report_count": 1}
    assert seen[0][1].outputs == {"outcome": "available"}
    assert seen[0][1].group.training_run == "t"
