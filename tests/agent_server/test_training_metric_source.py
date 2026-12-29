import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from pyromind_agent_server import training_metric_source
from pyromind_agent_server.training_metric_source import (
    MAX_BYTES,
    PlatformTrainingMetricSource,
    ReadBudget,
    task_log_history,
)
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.observations import (
    MetricConfig,
    MetricPoint,
    RunBinding,
    SourcePage,
    TrainingProgress,
)
from pyromind_runtime.ports.observation_source import ObservationUnavailableError
from pyromind_runtime.ports.storage import EvaluationStorageUnavailableError


async def test_wandb_polling_revisits_last_step_for_late_metrics():
    metrics = (
        MetricConfig(key="loss", title="Loss", axis="log_step"),
        MetricConfig(key="eval_loss", title="Eval loss", axis="log_step"),
    )
    history_calls = 0

    def route(request: httpx.Request) -> httpx.Response:
        nonlocal history_calls
        history_calls += 1
        specs = [
            json.loads(item)
            for item in json.loads(request.content)["variables"]["specs"]
        ]
        histories = []
        for spec in specs:
            metric = spec["keys"][-1]
            if spec["minStep"] > 3 or metric == "_timestamp":
                histories.append([])
            elif metric == "loss":
                histories.append([{"_step": 3, "loss": 0.8}])
            else:
                histories.append(
                    [{"_step": 3, "eval_loss": 0.7}] if history_calls > 1 else []
                )
        return httpx.Response(
            200,
            json={
                "data": {
                    "project": {
                        "run": {
                            "historyKeys": {"lastStep": 3},
                            "sampledHistory": histories,
                        }
                    }
                }
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(route)) as client:
        source = PlatformTrainingMetricSource()
        first = await source._history(
            client, "entity", "project", "run", "fixture", metrics, 0, 10, ReadBudget()
        )
        second = await source._history(
            client,
            "entity",
            "project",
            "run",
            "fixture",
            metrics,
            first.next_step,
            10,
            ReadBudget(),
        )
    assert [p.key for p in first.points] == ["loss"]
    assert [p.key for p in second.points] == ["loss", "eval_loss"]
    assert second.points[0].source_point_id == first.points[0].source_point_id


def test_task_log_history_recovers_epoch_without_inventing_training_steps():
    binding = RunBinding(
        project_node_id="train",
        run_id="project:train:1",
        task_id="1274",
        business_status="succeeded",
    )
    metrics = tuple(
        MetricConfig(key=key, title=key, axis="training_step", axis_key="step")
        for key in ("loss", "eval_loss", "learning_rate")
    )
    logs = "\n".join(
        [
            "{'loss': '0.81', 'learning_rate': 0.0001, 'epoch': 0.5}",
            '{"eval_loss": 0.76, "epoch": 0.5}',
            "{'loss': 0.65, 'learning_rate': 0.00005, 'epoch': 1.0}",
        ]
    )
    first = task_log_history(logs, binding, "11", metrics, 0, 1)
    assert first is not None and first.has_more
    assert first.progress is None
    assert "progress" not in first.model_dump()
    assert [(p.key, p.value, p.epoch, p.training_step) for p in first.points] == [
        ("loss", 0.81, 0.5, None),
        ("eval_loss", 0.76, 0.5, None),
        ("learning_rate", 0.0001, 0.5, None),
    ]
    last = task_log_history(logs, binding, "11", metrics, first.next_step, 2)
    assert last is not None and not last.has_more
    assert last.source_run_id == first.source_run_id
    assert [(p.key, p.epoch) for p in last.points] == [
        ("loss", 1.0),
        ("learning_rate", 1.0),
    ]

    explicit = task_log_history(
        logs + "\n" + '{"step": 10, "loss": 0.65, "epoch": 1}',
        binding,
        "11",
        metrics,
        0,
        2,
    )
    assert explicit is not None
    assert explicit.source_run_id != first.source_run_id
    assert [(p.training_step, p.epoch) for p in explicit.points] == [(10, None)]
    assert explicit.progress == TrainingProgress(current_step=10, source="task_log")


@pytest.mark.parametrize(
    ("current", "total", "expected_current", "expected_total"),
    [(15, 30, 15, 30), (15, 0, 15, None), (True, 30, 10, None)],
)
def test_structured_log_progress_is_independent_of_metric_rows(
    current, total, expected_current, expected_total
):
    binding = RunBinding(
        project_node_id="train", run_id="run", task_id="1274", business_status="running"
    )
    page = task_log_history(
        '{"step":10,"loss":0.8}\n'
        + json.dumps({"current_steps": current, "total_steps": total})
        + "\nvalidation 999/1000",
        binding,
        "11",
        (MetricConfig(key="loss", title="Loss"),),
        0,
        1,
    )
    assert page is not None
    assert [point.log_step for point in page.points] == [10]
    assert page.progress == TrainingProgress(
        current_step=expected_current, total_steps=expected_total, source="task_log"
    )


@pytest.mark.parametrize(
    ("history_status", "builder_type"),
    [
        (401, None),
        (200, "PyroMindWandbConfigBuilderNode"),
        (401, "PyroMindWandbConfigBuilderNode"),
        (None, "PyroMindWandbConfigBuilderNode"),
        (302, "PyroMindWandbConfigBuilderNode"),
        (200, "WandbConfigBuilderNode"),
    ],
)
async def test_long_studio_logs_scroll_and_keep_points_when_wandb_is_empty_or_denied(
    monkeypatch, history_status, builder_type
):
    monkeypatch.delenv("PYROMIND_OBSERVATIONS_WANDB_URL", raising=False)
    context = RequestContext(
        user_id="fixture",
        cookie="other=value" if history_status is None else "auth_token=fixture-cookie",
    )
    binding = RunBinding(
        project_node_id="train",
        run_id="project:train:1",
        task_id="1274",
        business_status="running",
    )
    metrics = (
        MetricConfig(key="loss", title="Loss", axis="training_step", axis_key="step"),
    )
    client = httpx.AsyncClient
    calls: list[str] = []
    cursors: list[str] = []
    managed = builder_type == "PyroMindWandbConfigBuilderNode"

    def route(request):
        path = request.url.path
        calls.append(path)
        if path.endswith("/task_workflow_result"):
            nodes: list[dict[str, object]] = [{"id": "11", "type": "ModelTrainSFTNode"}]
            if builder_type:
                nodes.append({"id": "12", "data": {"nodeType": builder_type}})
            else:
                nodes[0]["data"] = {"config": {"wandb_api_key": "fixture"}}
            return httpx.Response(200, json={"nodes": nodes})
        if path.endswith("/internal/output/node/raw"):
            assert request.url.params["node_code"] == "12"
            return httpx.Response(200, json={"data": {"wandb_api_key": "fixture"}})
        if path.endswith("/internal/logs/scroll"):
            timestamp = request.url.params["timestamp"]
            cursors.append(timestamp)
            if request.url.params["expect_count"] == "2000":
                return httpx.Response(200, json={"entries": [{"m": "x" * MAX_BYTES}]})
            entries = [
                {
                    "t": "2026-11-23T10:00:08.125Z",
                    "m": "https://wandb.ai/owner/train/runs/test\n",
                },
                {"t": "", "m": '{"epoch": 0.5, "loss": 0.8}\n'},
            ]
            if timestamp:
                entries.append({"t": "", "m": '{"epoch": 1.0, "loss": 0.6}\n'})
            entries.append({"t": "2026-11-23T10:00:45Z", "m": ""})
            return httpx.Response(200, json={"entries": entries})
        if managed:
            assert (
                request.url.host
                == httpx.URL(training_metric_source.PYROMIND_WANDB_BASE_URL).host
            )
            assert request.headers["cookie"] == "auth_token=fixture-cookie"
            assert "authorization" not in request.headers
            if history_status == 401:
                return httpx.Response(401)
            if path == "/owner/train/runs/test":
                location = "/runs/00000000-0000-4000-a000-000000000001"
                if history_status == 302:
                    location = "https://other.example" + location
                return httpx.Response(302, headers={"Location": location})
            assert path.endswith("/history")
            return httpx.Response(200, content=b"")
        assert request.url.host == "api.wandb.ai"
        assert path == "/graphql"
        assert history_status is not None
        return httpx.Response(
            history_status,
            json={
                "data": {
                    "project": {
                        "run": {
                            "historyKeys": {"lastStep": 20},
                            "sampledHistory": [[], [], []],
                        }
                    }
                }
            },
        )

    monkeypatch.setattr(
        training_metric_source.httpx,
        "AsyncClient",
        lambda **kw: client(transport=httpx.MockTransport(route), **kw),
    )
    source = PlatformTrainingMetricSource()
    first = await source.read(binding, metrics, 0, 200, context)
    second = await source.read(
        binding,
        metrics,
        first.next_step,
        200,
        context,
        previous_source=first.source_run_id,
    )
    assert [point.value for point in first.points] == [0.8]
    assert [point.value for point in second.points] == [0.8, 0.6]
    assert second.points[0].source_point_id == first.points[0].source_point_id
    assert cursors == ["", "", "2026-11-23T10:00:07Z"]
    assert calls.count("/graphql") == int(not managed)
    assert calls.count("/owner/train/runs/test") == int(
        managed and history_status is not None
    )
    assert sum(path.endswith("/task_workflow_result") for path in calls) == 1


async def test_empty_initial_scroll_bootstraps_training_logs_from_raw(monkeypatch):
    binding = RunBinding(
        project_node_id="train",
        run_id="project:train:1",
        task_id="1964",
        business_status="succeeded",
    )
    metrics = (
        MetricConfig(key="loss", title="Loss", axis="training_step", axis_key="step"),
    )
    context = RequestContext(user_id="owner", cookie="fixture")
    client = httpx.AsyncClient
    raw_reads = []
    cursors = []

    def route(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/task_workflow_result"):
            return httpx.Response(
                200, json={"nodes": [{"id": "train", "type": "ModelTrainSFTNode"}]}
            )
        if path.endswith("/internal/logs/scroll"):
            cursors.append(request.url.params["timestamp"])
            return httpx.Response(200, json={"size": 0, "entries": []})
        assert path.endswith("/internal/logs/node/raw")
        assert dict(request.url.params) == {"nodeId": "train", "taskId": "1964"}
        raw_reads.append(request)
        return httpx.Response(
            200,
            json={
                "size": 1,
                "entries": [
                    {
                        "t": "2026-12-05T14:10:38.837Z",
                        "m": "{'epoch': '2', 'loss': '0.65'}",
                    }
                ],
            },
        )

    monkeypatch.setattr(
        training_metric_source.httpx,
        "AsyncClient",
        lambda **kwargs: client(transport=httpx.MockTransport(route), **kwargs),
    )
    source = PlatformTrainingMetricSource()
    first = await source.read(binding, metrics, 0, 100, context)
    follow_up = await source.read(
        binding,
        metrics,
        first.next_step,
        100,
        context,
        previous_source=first.source_run_id,
    )

    assert [(point.epoch, point.value) for point in first.points] == [(2.0, 0.65)]
    assert follow_up.points == first.points
    assert len(raw_reads) == 1
    assert cursors == ["", "2026-12-05T14:10:37Z"]


@pytest.fixture
def checkpoint_training_source(monkeypatch):
    binding = RunBinding(
        project_node_id="training",
        run_id="project:train:1",
        task_id="2113",
        business_status="running",
        platform_node_id="9",
    )
    metrics = (
        MetricConfig(key="loss", title="Loss", axis="training_step", axis_key="step"),
    )
    context = RequestContext(user_id="owner", cookie="fixture")
    native_client = httpx.AsyncClient
    requests = []
    storage_reads = []
    checkpoint = {
        "global_step": 1000,
        "max_steps": 2000,
        "log_history": [{"step": 10, "loss": 0.8}, {"step": 20, "loss": 0.6}],
    }
    logs = {"entries": [{"m": "Training started"}]}

    def route(request):
        requests.append(request.url.path)
        if request.url.path.endswith("/task_workflow_result"):
            return httpx.Response(
                200,
                json={
                    "workflow": {
                        "nodes": [
                            {
                                "id": "8",
                                "data": {
                                    "nodeType": "ModelTrainSFTNode",
                                    "config": {"output_path": "/workspace/other"},
                                },
                            },
                            {
                                "id": "9",
                                "data": {
                                    "nodeType": "ModelTrainSFTNode",
                                    "config": {
                                        "output_path": "/workspace/training/2113"
                                    },
                                },
                            },
                        ],
                        "edges": [],
                        "extra": {"taskId": 2113},
                    }
                },
            )
        return httpx.Response(200, json=logs)

    class CheckpointStorage:
        def list(self, path):
            assert path == "/training/2113"
            storage_reads.append(path)
            if checkpoint.get("unavailable"):
                raise EvaluationStorageUnavailableError("Fixture unavailable")
            return {"checkpoint-500", "checkpoint-1000"}

        def read_bounded(self, path, limit):
            assert path in {
                "/training/2113/checkpoint-1000/trainer_state.json",
                "/training/2113/checkpoint-500/trainer_state.json",
            }
            return json.dumps(checkpoint).encode()

    monkeypatch.setattr(
        training_metric_source.httpx,
        "AsyncClient",
        lambda **kwargs: native_client(transport=httpx.MockTransport(route), **kwargs),
    )
    monkeypatch.setattr(
        training_metric_source,
        "build_evaluation_storage",
        lambda *args, **kwargs: CheckpointStorage(),
    )
    source = PlatformTrainingMetricSource()
    return source, binding, metrics, context, checkpoint, logs, requests, storage_reads


@pytest.mark.parametrize("has_logs", [True, False])
async def test_terminal_checkpoint_starts_with_logs_and_keeps_live_metrics(
    checkpoint_training_source, monkeypatch, has_logs
):
    source, binding, metrics, context, _, _, _, reads = checkpoint_training_source
    binding = binding.model_copy(update={"business_status": "canceled"})
    started = asyncio.Event()
    to_thread = asyncio.to_thread

    async def checkpoint(*args):
        started.set()
        return await to_thread(*args)

    async def read_logs(*args):
        await asyncio.wait_for(started.wait(), 1)
        return {"entries": [{"m": '{"step":1100,"loss":0.2}'}]} if has_logs else {}

    monkeypatch.setattr(training_metric_source.asyncio, "to_thread", checkpoint)
    monkeypatch.setattr(source, "_log_page", read_logs)
    page = await source.read(binding, metrics, 0, 10, context)

    assert [p.value for p in page.points] == ([0.2] if has_logs else [0.8, 0.6])
    assert page.progress is not None and page.progress.source == "trainer_state"
    assert len(reads) == 1


@pytest.mark.parametrize("total", [2000, None, 0, True, "2000", 500])
async def test_checkpoint_history_recovers_curves_when_studio_has_no_metrics(
    checkpoint_training_source, total
):
    source, binding, metrics, context, checkpoint, _, requests, reads = (
        checkpoint_training_source
    )
    if total is None:
        checkpoint.pop("max_steps")
    else:
        checkpoint["max_steps"] = total
    first = await source.read(binding, metrics, 0, 1, context)
    second = await source.read(
        binding,
        metrics,
        first.next_step,
        1,
        context,
        previous_source=first.source_run_id,
    )
    assert (
        first.source_run_id
        == second.source_run_id
        == "trainer-checkpoint:project:train:1:2113:9"
    )
    assert [(p.training_step, p.value) for p in first.points] == [(10, 0.8)]
    assert [(p.training_step, p.value) for p in second.points] == [(20, 0.6)]
    assert first.has_more and not second.has_more
    assert (
        first.progress
        == second.progress
        == TrainingProgress(
            current_step=1000,
            total_steps=2000 if total == 2000 else None,
            source="trainer_state",
        )
    )
    assert len(requests) == 2
    assert reads == ["/training/2113"]


@pytest.fixture
def checkpoint_poll(checkpoint_training_source, monkeypatch):
    checkpoint = checkpoint_training_source[4]
    clock = SimpleNamespace(now=0)
    monkeypatch.setattr(
        training_metric_source, "time", SimpleNamespace(monotonic=lambda: clock.now)
    )
    storage = Mock(spec=["list", "read_bounded"])
    storage.list.return_value = {"checkpoint-1000"}
    storage.read_bounded.side_effect = lambda *_: json.dumps(checkpoint).encode()
    monkeypatch.setattr(
        training_metric_source, "build_evaluation_storage", lambda *a, **kw: storage
    )
    return clock, storage


async def test_checkpoint_tail_lists_new_steps_without_redownloading_current_history(
    checkpoint_training_source, checkpoint_poll
):
    source, binding, metrics, context, checkpoint, _, _, _ = checkpoint_training_source
    clock, storage = checkpoint_poll
    listing, download = storage.list, storage.read_bounded

    first = await source.read(binding, metrics, 0, 10, context)

    async def tail():
        return await source.read(
            binding, metrics, 20, 10, context, previous_source=first.source_run_id
        )

    for now in (15, 30, 45):
        clock.now = now
        assert (await tail()).points == first.points[-1:]
    assert listing.call_count == 4 and download.call_count == 1
    clock.now = 60
    checkpoint["log_history"][-1]["loss"] = 0.4
    assert (await tail()).points[-1].value == 0.4
    clock.now = 75
    listing.return_value.add("checkpoint-1200")
    checkpoint["global_step"] = 1200
    checkpoint["log_history"].append({"step": 30, "loss": 0.3})
    assert (await tail()).points[-1].value == 0.3
    assert download.call_count == 3
    assert "checkpoint-1200/" in download.call_args.args[0]

    clock.now = 90
    binding = binding.model_copy(update={"business_status": "succeeded"})
    await tail()
    assert download.call_count == 4


async def test_checkpoint_tail_does_not_pin_history_from_an_older_step(
    checkpoint_training_source, checkpoint_poll
):
    source, binding, metrics, context, checkpoint, _, _, _ = checkpoint_training_source
    clock, storage = checkpoint_poll
    storage.list.return_value.add("checkpoint-500")
    storage.read_bounded.side_effect = [
        json.dumps({**checkpoint, "log_history": []}),
        json.dumps({**checkpoint, "global_step": 500}),
        json.dumps(checkpoint),
    ]
    first = await source.read(binding, metrics, 0, 10, context)
    clock.now = 15
    await source.read(
        binding, metrics, 20, 10, context, previous_source=first.source_run_id
    )
    assert storage.read_bounded.call_count == 3


async def test_checkpoint_tail_is_scoped_to_credentials_and_stage(
    checkpoint_training_source, checkpoint_poll
):
    source, binding, metrics, context, _, _, _, _ = checkpoint_training_source
    clock, storage = checkpoint_poll
    first = await source.read(binding, metrics, 0, 10, context)
    clock.now = 15
    for run, actor in (
        (binding, replace(context, cookie="rotated")),
        (binding.model_copy(update={"project_node_id": "another-stage"}), context),
        (binding.model_copy(update={"run_id": "another:train:1"}), context),
    ):
        await source.read(
            run, metrics, 20, 10, actor, previous_source=first.source_run_id
        )
    assert storage.read_bounded.call_count == 4


@pytest.mark.parametrize("metric_source", ["logs", "worb"])
async def test_checkpoint_progress_also_enriches_primary_metric_source(
    checkpoint_training_source, monkeypatch, metric_source
):
    source, binding, metrics, context, _, logs, _, reads = checkpoint_training_source
    logs["entries"] = [{"m": '{"step":20,"loss":0.6,"eval_loss":0.7}'}]
    expected_source = "task-log:project:train:1:2113:9"
    if metric_source == "worb":
        logs["entries"].append({"m": "https://wandb.ai/entity/proj/runs/run"})
        expected_source = "entity/proj/run"
        monkeypatch.setattr(
            source,
            "_wandb_page",
            AsyncMock(
                return_value=SourcePage(
                    points=(
                        MetricPoint(
                            key="loss",
                            value=0.6,
                            unit="number",
                            source_point_id="worb:2:loss",
                            source_run_id=expected_source,
                            log_step=2,
                            training_step=20,
                        ),
                    ),
                    source_run_id=expected_source,
                    next_step=2,
                )
            ),
        )
    first = await source.read(binding, metrics, 0, 10, context)
    second = await source.read(
        binding,
        metrics,
        first.next_step,
        10,
        context,
        previous_source=first.source_run_id,
    )
    assert first.source_run_id == second.source_run_id == expected_source
    assert first.points == second.points
    assert [point.training_step for point in first.points] == [20]
    assert (
        first.progress
        == second.progress
        == TrainingProgress(current_step=1000, total_steps=2000, source="trainer_state")
    )
    if metric_source == "logs":
        other_metric = await source.read(
            binding, (MetricConfig(key="eval_loss", title="Eval loss"),), 0, 10, context
        )
        assert other_metric.progress == first.progress
    assert reads == ["/training/2113"]


@pytest.mark.parametrize("unavailable", [True, False])
async def test_missing_checkpoint_progress_preserves_metrics_and_binding_isolation(
    checkpoint_training_source, unavailable
):
    source, binding, metrics, context, checkpoint, logs, _, reads = (
        checkpoint_training_source
    )
    checkpoint["unavailable"] = unavailable
    logs["entries"] = [{"m": '{"step":20,"loss":0.6}'}]
    first = await source.read(binding, metrics, 0, 10, context)
    assert [point.value for point in first.points] == [0.6]
    assert first.progress is not None
    assert first.progress.current_step == (20 if unavailable else 1000)
    other = await source.read(
        binding.model_copy(update={"task_id": "2114"}), metrics, 0, 10, context
    )
    assert [point.value for point in other.points] == [0.6]
    assert other.progress == TrainingProgress(current_step=20, source="task_log")
    assert reads == ["/training/2113"]


@pytest.mark.parametrize("saved_step", [999, True])
async def test_checkpoint_progress_rejects_mismatched_global_step(
    checkpoint_training_source, saved_step
):
    source, binding, metrics, context, checkpoint, logs, _, _ = (
        checkpoint_training_source
    )
    checkpoint["global_step"] = saved_step
    logs["entries"] = [{"m": '{"step":20,"loss":0.6}'}]
    page = await source.read(binding, metrics, 0, 10, context)
    assert [point.value for point in page.points] == [0.6]
    assert page.progress == TrainingProgress(current_step=20, source="task_log")


@pytest.mark.parametrize("status", ["running", "succeeded"])
async def test_slow_progress_read_does_not_hide_primary_metrics(
    checkpoint_training_source, monkeypatch, status
):
    source, binding, metrics, context, _, logs, _, _ = checkpoint_training_source
    binding = binding.model_copy(update={"business_status": status})
    logs["entries"] = [{"m": '{"step":20,"loss":0.6}'}]
    monkeypatch.setattr(training_metric_source, "PROGRESS_READ_SECONDS", 0.001)

    async def slow_checkpoint(*args):
        await asyncio.sleep(1)

    monkeypatch.setattr(training_metric_source.asyncio, "to_thread", slow_checkpoint)
    page = await source.read(binding, metrics, 0, 10, context)
    assert [point.value for point in page.points] == [0.6]
    assert page.progress == TrainingProgress(current_step=20, source="task_log")


@pytest.mark.parametrize(
    ("full_url", "archived"), [(True, False), (False, False), (True, True)]
)
async def test_managed_wandb_reads_bound_run_with_portal_session(
    monkeypatch,
    full_url,
    archived,
):
    binding = RunBinding(
        project_node_id="train",
        run_id="project:train:1",
        task_id="1274",
        platform_node_id="11",
        business_status="completed" if archived else "running",
    )
    metrics = (
        MetricConfig(key="loss", title="loss", axis="training_step", axis_key="step"),
    )
    context = RequestContext(
        user_id="owner", cookie="other=unrelated; auth_token=private-platform-session"
    )
    native_client = httpx.AsyncClient
    base = training_metric_source.PYROMIND_WANDB_BASE_URL
    run = "/runs/00000000-0000-4000-a000-000000000001"
    lookup = []
    rows = [(0, 15, 3.0), (2, 23, 1.5)]
    viewer_calls = []
    output_calls = []
    available = True

    def route(request):
        if str(request.url).startswith(base + "/"):
            assert request.headers["cookie"] == "auth_token=private-platform-session"
            assert (
                "authorization" not in request.headers
                and "x-cluster" not in request.headers
            )
            if request.url.path == "/api/projects":
                viewer_calls.append(1)
                return httpx.Response(200, json=[{"Entity": "entity", "Name": "proj"}])
            if request.url.path == "/entity/proj/runs/run1":
                lookup.append(1)
                return httpx.Response(302, headers={"location": run})
            assert request.url.path == "/api" + run + "/history"
            if not available:
                return httpx.Response(503)
            params = request.url.params
            assert {"loss", "train/loss", "train/global_step"} <= set(
                params["keys"].split(",")
            )
            assert "maxPoints" not in params
            start, end = int(params["xMin"]), int(params.get("xMax", 100))
            return httpx.Response(
                200,
                content="\n".join(
                    json.dumps(
                        dict(k="train/loss" if full_url else "loss", i=i, s=s, v=v)
                    )
                    for i, s, v in rows
                    if start <= i <= end
                ),
            )
        assert request.url.host not in {"evil.example", "api.wandb.ai"}
        assert request.headers["cookie"] == context.cookie
        path = request.url.path
        if path.endswith("/task_workflow_result"):
            return httpx.Response(
                200,
                json={
                    "workflow": {
                        "nodes": [
                            {
                                "id": "old",
                                "data": {
                                    "nodeType": "WandbConfigBuilderNode",
                                    "config": {"wandb_api_key": "other-account"},
                                },
                            },
                            {
                                "id": "new",
                                "data": {
                                    "nodeType": "PyroMindWandbConfigBuilderNode",
                                    "config": {
                                        "wandb_api_key": "Auto-fill",
                                        "wandb_project": "proj",
                                        "wandb_base_url": "https://evil.example",
                                    },
                                },
                            },
                            {"id": "11", "type": "ModelTrainSFTNode"},
                        ],
                        "edges": [
                            {
                                "source": "new",
                                "target": "11",
                                "targetHandle": "wandb_config",
                            }
                        ],
                    }
                },
            )
        if path.endswith("/internal/output/node/raw"):
            assert request.url.params["node_code"] == "new"
            output_calls.append(1)
            return httpx.Response(
                200,
                json={"data": {"wandb_config": "WANDB_API_KEY: team\n"}},
            )
        if archived and path.endswith("/internal/logs/scroll"):
            return httpx.Response(200, json={"entries": [{"m": "Archived log"}]})
        assert path.endswith(
            "/internal/logs/node/raw" if archived else "/internal/logs/scroll"
        )
        reference = (
            f"{base}/entity/proj/runs/run1"
            if full_url
            else "wandb: setting up run run1"
        )
        return httpx.Response(200, json={"entries": [{"m": reference}]})

    monkeypatch.setenv(
        "PYROMIND_OBSERVATIONS_WANDB_URL", "https://evil.example/graphql"
    )
    monkeypatch.setattr(
        training_metric_source.httpx,
        "AsyncClient",
        lambda **kwargs: native_client(transport=httpx.MockTransport(route), **kwargs),
    )
    source = PlatformTrainingMetricSource()
    first = await source.read(binding, metrics, 0, 2, context)
    assert first.source_run_id == "entity/proj/run1"
    assert [(p.log_step, p.training_step, p.value) for p in first.points] == [
        (0, 15, 3.0)
    ]
    assert first.next_step == 2 and first.has_more
    second = await source.read(
        binding, metrics, 2, 2, context, previous_source=first.source_run_id
    )
    assert [(p.log_step, p.training_step, p.value) for p in second.points] == [
        (2, 23, 1.5)
    ]
    assert second.next_step == 2 and not second.has_more
    rows[-1] = (2, 23, 1.2)
    third = await source.read(
        binding, metrics, 2, 2, context, previous_source=second.source_run_id
    )
    assert [p.value for p in third.points] == [1.2]
    assert third.points[0].source_point_id == second.points[0].source_point_id
    assert lookup == [1]
    assert not output_calls
    assert len(viewer_calls) == int(not full_url)
    available = False
    with pytest.raises(ObservationUnavailableError):
        await source.read(
            binding, metrics, 2, 2, context, previous_source=second.source_run_id
        )
