import hashlib
import json
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest

from pyromind_common.platform.checkpoint_graph import CheckpointProducer
from pyromind_common.platform.evaluation_jobs import (
    CheckpointEvalRequest,
    CheckpointEvalWatch,
)
from pyromind_runtime.application.checkpoint_ready import register_ready
from pyromind_runtime.application.checkpoint_summary import (
    checkpoint_comparison_error,
    checkpoint_selection_ranking,
    comparison_evidence,
    latest_watch_attempts,
    load_checkpoint_baseline,
    retryable_watch_attempts,
)
from pyromind_runtime.application.native_evaluation_delivery import (
    verified_checkpoint_selection,
)
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.preparation import (
    BaselineInputs,
    BaselineReportReceipt,
    BaselineScore,
    PreparationBaseline,
)
from pyromind_runtime.domain.reward_bundle import RewardBundle
from pyromind_runtime.domain.versions import SnapshotResult
from pyromind_runtime.ports.storage import (
    EvaluationStorage,
    EvaluationStorageMissingError,
)

from .test_eval_result_registration import evaluation_project as evaluation_project
from .test_platform_sdk_environment import (
    eval_session as eval_session,
    sdk_session as sdk_session,
    watch_request as watch_request,
)
from .test_preparation import (
    preparation_setup as preparation_setup,
    ready_request as ready_request,
)
from .test_sdk_task_callbacks import sdk_project_runtime as sdk_project_runtime


REPORT_HTML = '<h2>评测对比</h2><div data-eval="comparison"></div>'


@pytest.fixture
async def managed_project(evaluation_project, eval_session, monkeypatch):
    runtime, context, project, store = evaluation_project
    adapter, session, ledger, _ = eval_session
    data, train, select, control = project.plan.tasks
    source, val = select.inputs
    source = source.model_copy(
        update={"name": "checkpoint_source", "evaluation_role": "model"}
    )
    select = select.model_copy(update={"kind": "analysis", "inputs": (source, val)})
    bundle = RewardBundle(
        approval_id="reviewed",
        manifest_digest="a" * 64,
        snapshot=SnapshotResult(storage_ref="/reward"),
        cluster=project.cluster,
    )
    project = project.model_copy(
        update={
            "plan": project.plan.model_copy(
                update={"tasks": (data, train, select, control)}
            ),
            "reward_bundle": bundle,
        }
    )
    runtime.checkpoint_evaluations = ledger
    monkeypatch.setattr(runtime, "get_project", AsyncMock(return_value=project))
    monkeypatch.setattr(
        runtime, "_verified_reward_version", AsyncMock(return_value="v1")
    )
    session.context = context
    monkeypatch.setattr(adapter, "_checkpoint_eval_enabled", lambda _: True)
    session.session_id = project.conversation_id
    session.config["resource_scope"] = project.project_id
    adapter._configure_checkpoint_watch = runtime.configure_checkpoint_watch
    adapter._watch_defaults = runtime.checkpoint_watch_defaults
    adapter._checkpoint_watch_from_init = runtime.checkpoint_watch_from_init
    adapter.set_evaluation_reward_reader(runtime.evaluation_reward)
    return runtime, context, project, store


@pytest.fixture
async def managed_reward(managed_project, eval_session, watch_request):
    runtime, context, project, store = managed_project
    adapter, session, ledger, _ = eval_session
    _, train, _, _ = project.plan.tasks
    bundle = project.reward_bundle
    train_run = runtime._plan_attempt(store.load_snapshot(), project, train.id)
    request = {
        **watch_request,
        "training_node": train.id,
        "training_run": train_run.run_id,
    }
    assert (await adapter._checkpoint_eval(session, request))["managed"] is True
    (watch,) = ledger.watches(context.user_id, project.cluster)
    assert watch["config"]["frozen_reward"] == bundle.approval_result()["frozen_reward"]
    assert "version_id" not in watch["config"]["frozen_reward"]
    environment = await runtime.platform_sdk_context(project.conversation_id, context)
    entries = json.loads(environment["PYROMIND_PROJECT_EXECUTIONS"])
    entry = next(item for item in entries if item["task_id"] == train.id)
    assert entry["requires_checkpoint_watch"]
    assert entry["checkpoint_directory"] == watch["directory"]
    return watch


@pytest.mark.parametrize("path_only", [False, True])
async def test_watch_inherits_init_and_rejects_changed_manifest(
    managed_project, eval_session, monkeypatch, path_only
):
    runtime, context, project, store = managed_project
    adapter, session, ledger, _ = eval_session
    validation = b'{"id":"example"}'
    mapping: JsonObject = {"media_field": "images", "user_prompt_field": "question"}
    baseline = PreparationBaseline(
        run_id="original",
        report_html=REPORT_HTML,
        output_dir="/init",
        cluster=project.cluster,
        status="completed",
        request=BaselineInputs(
            source_path="/workspace/val.jsonl",
            dataset_path="/workspace/val.jsonl",
            dataset_sha256=hashlib.sha256(validation).hexdigest(),
            model_path="/workspace/base",
            task_prompt="A or B",
            dataset_mapping=mapping,
            gpu_product="NVIDIA-H20",
        ),
        scoring=BaselineScore(
            run_id="score",
            output_dir="/score",
            status="completed",
            reward_directory="/reward",
            reward_manifest_sha256=project.reward_bundle.manifest_digest,
        ),
    )
    runtime.get_project.return_value = project.model_copy(update={"baseline": baseline})
    definition = {
        "run_id": baseline.run_id,
        "dataset_config": mapping,
        "evaluation_config": {
            "task_prompt": "A or B",
            "generation": {"temperature": 0, "max_tokens": 8, "workers": 2},
        },
    }
    manifest = {
        **definition,
        "dataset_sha256": baseline.request.dataset_sha256,
        "model_reference": "/base",
    }
    storage = Mock(spec=EvaluationStorage)
    storage.read.side_effect = lambda path: {
        "/val.jsonl": validation,
        "/init/evaluation-definition.json": json.dumps(definition).encode(),
        "/init/run_manifest.json": json.dumps(manifest).encode(),
    }[path]
    storage.list.return_value = set()
    monkeypatch.setattr(runtime, "_evaluation_storage_factory", lambda _: storage)
    short = {
        "operation": "watch",
        "training_node": "train",
        "directory": "/workspace/checkpoints",
        "report_html": REPORT_HTML,
    }
    padded = {
        **short,
        "expected_cluster": None,
        "gpu_product": None,
        "step": None,
        "model": None,
        "openai_endpoint": None,
        "model_path": None,
        "max_model_len": None,
    }
    for invalid in ({"step": 0}, {"unknown": None}, {"frozen_reward": None}):
        with pytest.raises(ValueError, match="Extra inputs are not permitted"):
            await adapter._checkpoint_eval(session, {**padded, **invalid})
    for html in (" ", REPORT_HTML + "<script>foo()</script>", "a" * 12289):
        with pytest.raises(ValueError, match="Invalid Eval request.*report_html"):
            await adapter._checkpoint_eval(session, {**short, "report_html": html})
    inherited = {key: value for key, value in short.items() if key != "report_html"}
    if path_only:
        store.record_baseline_report(
            project.cluster,
            baseline.run_id,
            BaselineReportReceipt(
                binding="initial", sha256="a" * 64, scored=True, revision=1
            ),
            0,
            REPORT_HTML,
        )
        with pytest.raises(ValueError, match="confirmed project layout"):
            await adapter._checkpoint_eval(
                session,
                {**short, "report_html": REPORT_HTML.replace("评测对比", "未确认")},
            )
        request = {
            **inherited,
            "training_run": f"{project.project_id}:train:1",
            "node_id": "eval",
            "recipe": "selection",
            "rubric": "frozen",
            "sample_data": "/workspace/val.jsonl",
            "gpu_product": baseline.request.gpu_product,
        }
        assert (await adapter._checkpoint_eval(session, request))["managed"]
        (pending,) = ledger.watches(context.user_id, project.cluster)
        await runtime.checkpoint_training_task(
            project.conversation_id, context, pending
        )
    else:
        for args in (inherited, short, padded):
            assert (await adapter._checkpoint_eval(session, args))["managed"]
    (watch,) = ledger.watches(context.user_id, project.cluster)
    assert watch["training_run"] == f"{project.project_id}:train:1"
    config = watch["config"]
    assert config["gpu_product"] == baseline.request.gpu_product
    assert config["layout"] == "multimodal"
    assert config["report_html"] == REPORT_HTML
    assert config["node_id"] == "eval"
    assert json.loads(config["sample_data"]) == {
        "dataset_path": "/workspace/val.jsonl",
        "dataset_mapping": mapping,
        "task_prompt": "A or B",
        "generation": {"limit": 0, "temperature": 0, "max_tokens": 8},
    }
    if not path_only:
        revised = REPORT_HTML.replace("评测对比", "新版")
        store.record_baseline_report(
            project.cluster,
            baseline.run_id,
            BaselineReportReceipt(
                binding="updated", sha256="b" * 64, scored=True, revision=1
            ),
            0,
            revised,
        )
        next_watch = await runtime.checkpoint_watch_from_init(
            project.conversation_id, context, "train"
        )
        assert next_watch["report_html"] == revised
        assert (await adapter._checkpoint_eval(session, inherited))["managed"]
        with pytest.raises(ValueError, match="differs from the frozen Watch"):
            await adapter._checkpoint_eval(session, {**short, "report_html": revised})
        (unchanged,) = ledger.watches(context.user_id, project.cluster)
        assert unchanged["config"]["report_html"] == REPORT_HTML
    manifest["dataset_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="Init evidence"):
        await adapter._checkpoint_eval(session, short)


def _receipt(row):
    step = row["step"]
    return {
        "phase": "report_ready",
        "run_id": step,
        "report_path": f"/reports/{step}.html",
        "script_sha256": "a" * 64,
        "reward_manifest_sha256": "a" * 64,
        "verified_sample_ids_sha256": "c" * 64,
        "dataset_sha256": "b" * 64,
        "verified_execution": {
            "run_id": step,
            "training_run": row["training_run"],
            "stage": row["node"],
            "step": step,
            "checkpoint": row["checkpoint"],
            "model_path": row["checkpoint"],
        },
        "aggregate_metrics": {
            "ranking_order": ["mean_overall_score", "pass_rate"],
            "mean_overall_score": 0.9 if step == 10 else 0.8,
            "pass_rate": 0.5,
        },
    }


async def test_watch_scans_saved_steps_and_delivers_one_verified_winner(
    managed_reward, eval_session, evaluation_project, monkeypatch
):
    watch = managed_reward
    adapter, session, ledger, _ = eval_session
    runtime, context, project, _ = evaluation_project
    scope = {key: watch[key] for key in ("owner", "conversation", "route", "project")}
    storage = Mock(spec=EvaluationStorage)

    def files(path):
        return (
            {"checkpoint-10", "checkpoint-20", "final_model"}
            if path == "/checkpoints"
            else {"config.json", "model.safetensors"}
        )

    def read(path):
        if path.endswith("trainer_state.json"):
            return json.dumps(
                {"global_step": int(path.split("-")[-1].split("/")[0])}
            ).encode()
        raise EvaluationStorageMissingError(path)

    storage.list.side_effect = files
    storage.read.side_effect = read
    adapter._checkpoint_training_task = AsyncMock(return_value=("train", "running"))
    adapter._checkpoint_training_graph = AsyncMock(
        return_value=CheckpointProducer(watch["directory"], "full")
    )
    runner = AsyncMock(
        return_value={
            "selected_step": 10,
            "ranking_order": [],
            "summary": "Step 10",
            "findings": [],
        }
    )
    monkeypatch.setattr(adapter, "_stage_runner", runner)

    async def scan():
        await adapter._refresh_checkpoint_watch(session, ledger, watch, storage, {})
        return ledger.attempts(**scope)

    first, second = await scan()
    assert [first["step"], second["step"]] == [10, 20]
    assert first["config"]["frozen_reward"] == watch["config"]["frozen_reward"]
    req = CheckpointEvalRequest.model_validate(first["config"])
    await runtime.validate_evaluation_submission(project.conversation_id, context, req)
    await runtime.validate_native_evaluation_submission(
        project.conversation_id, context, req
    )
    with pytest.raises(ValueError, match="Project Reward"):
        await runtime.validate_native_evaluation_submission(
            project.conversation_id,
            context,
            req.model_copy(update={"frozen_reward": None}),
        )
    ledger.record(first["id"], _receipt(first))
    adapter._checkpoint_training_task.return_value = ("train", "succeeded")
    assert len(await scan()) == 2
    runner.assert_not_awaited()
    for status in ["Pending", "Running"]:
        ledger.record(
            second["id"],
            {"phase": "submitted", "run_id": 20, "task_status": status},
        )
        storage.reset_mock()
        assert len(await scan()) == 2
        storage.list.assert_called_once_with("/checkpoints")
        storage.read.assert_not_called()
        runner.assert_not_awaited()
    ledger.record(second["id"], _receipt(second))
    rows = await scan()
    assert {
        args.args[0]
        for args in storage.read.call_args_list
        if args.args[0].endswith("/checkpoint-ready.json")
    } == {f"/checkpoints/checkpoint-{step}/checkpoint-ready.json" for step in (10, 20)}
    summary = ledger.summary(watch)
    assert summary["selected_step"] == 10
    assert summary["ranking_order"] == ["mean_overall_score", "pass_rate"]
    assert verified_checkpoint_selection(watch, rows, {10, 20}, summary) == rows[0]
    assert runtime._checkpoint_watch_delivered(ledger, watch, "eval")
    with monkeypatch.context() as patch:
        patch.setattr(
            ledger, "summary", Mock(return_value={**summary, "selected_step": 20})
        )
        assert not runtime._checkpoint_watch_delivered(ledger, watch, "eval")
    with monkeypatch.context() as patch:
        new = {**rows[0], "id": "retry", "attempt": 2, "status": "waiting"}
        patch.setattr(ledger, "attempts", Mock(return_value=rows + [new]))
        assert not runtime._checkpoint_watch_delivered(ledger, watch, "eval")
    with monkeypatch.context() as patch:
        patch.setattr(ledger, "remember_watch_steps", Mock(return_value={10, 20, 30}))
        assert not runtime._checkpoint_watch_delivered(ledger, watch, "eval")
    await scan()
    runner.assert_awaited_once()
    tied = comparison_evidence(watch, rows, {10, 20})
    assert tied is not None
    tied[1]["metrics"] = tied[0]["metrics"]
    ranking = checkpoint_selection_ranking(watch, tied)
    assert ranking is not None and ranking["eligible_steps"] == [10]
    for key in ("reward_manifest_sha256", "dataset_sha256"):
        reports = comparison_evidence(watch, rows, {10, 20})
        assert reports is not None
        reports[1][key] = "d" * 64
        assert checkpoint_comparison_error(watch, reports)


async def test_watch_refuses_replaced_validation_file_before_train(
    evaluation_project, watch_request, monkeypatch
):
    runtime, context, project, store = evaluation_project
    train = runtime._plan_attempt(store.load_snapshot(), project, "train")
    baseline = PreparationBaseline(
        run_id="init",
        output_dir="/init",
        cluster=project.cluster,
        status="completed",
        request=BaselineInputs(
            source_path="/workspace/original",
            dataset_path=watch_request["sample_data"],
            dataset_sha256="b" * 64,
            model_path="/workspace/base",
            task_prompt="Classify",
            dataset_mapping={},
        ),
    )
    project = project.model_copy(update={"baseline": baseline})
    monkeypatch.setattr(runtime, "get_project", AsyncMock(return_value=project))
    storage = Mock(spec=EvaluationStorage)
    storage.read.return_value = b'{"id":"different"}'
    monkeypatch.setattr(runtime, "_evaluation_storage_factory", lambda _: storage)
    request = CheckpointEvalWatch.model_validate(
        {**watch_request, "training_node": "train", "training_run": train.run_id}
    )
    with pytest.raises(ValueError, match="fixed baseline evaluation dataset changed"):
        await runtime.configure_checkpoint_watch(
            project.conversation_id, context, request
        )
    storage.read.assert_called_once_with("/val.jsonl")


async def test_frozen_submission_never_prompts_an_agent_for_a_script(
    managed_reward, eval_session, monkeypatch
):
    adapter, session, _, _ = eval_session
    config = {k: v for k, v in managed_reward["config"].items() if k != "managed"}
    adapter._cluster_sdk_client = AsyncMock(return_value=MagicMock())
    work = Mock()
    work.read.return_value = {}
    work.submit.return_value = {"phase": "submitted", "run_id": 100}
    monkeypatch.setattr(adapter, "_checkpoint_evaluation_work", Mock(return_value=work))
    monkeypatch.setattr(adapter, "_stage_runner", AsyncMock())
    path = "/workspace/checkpoints/checkpoint-10"
    result = await adapter._checkpoint_eval(
        session,
        {**config, "step": 10, "checkpoint": path, "model_path": path + "-merged"},
    )
    assert result["run_id"] == 100
    work.submit.assert_called_once()
    assert work.submit.call_args.args[1] is None
    adapter._stage_runner.assert_not_awaited()


def test_comparison_binds_init_rescore_to_the_frozen_dataset_and_reward():
    storage = Mock()
    reference = {
        "scoring_run_id": "score",
        "reward_manifest_sha256": "a" * 64,
        "predictions_sha256": "original",
        "dataset_sha256": "b" * 64,
        "metrics_path": "/score/batch_result.json",
        "sample_ids_sha256": "ids",
        "num_samples": 2,
    }
    report = {
        "status": "completed",
        "verified_sample_ids_sha256": "ids",
        "reward_manifest_sha256": "a" * 64,
        "dataset_sha256": "b" * 64,
    }
    storage.read.return_value = json.dumps(
        {
            "run_id": "score",
            "reward_manifest_sha256": "a" * 64,
            "steps": [
                {
                    "role": "baseline",
                    "metrics": {
                        "total": 2,
                        "source_sha256": "original",
                        "request_count": 0,
                        "mean_overall_score": 0.75,
                        "pass_rate": 0.5,
                    },
                }
            ],
        }
    )
    baseline = load_checkpoint_baseline(storage, reference, [report])
    assert baseline is not None
    assert {m["label"]: m["value"] for m in baseline["metrics"]}["pass_rate"] == 0.5
    assert (
        load_checkpoint_baseline(
            storage, reference, [{**report, "dataset_sha256": "x"}]
        )
        is None
    )


async def test_retry_failed_queues_only_latest_confirmed_failures(
    managed_reward, eval_session, evaluation_project, monkeypatch
):
    watch = managed_reward
    adapter, session, ledger, exchange = eval_session
    runtime, _, _, _ = evaluation_project
    adapter._validate_checkpoint_submission = (
        runtime.validate_native_evaluation_submission
    )
    scope = {k: watch[k] for k in ("owner", "conversation", "route", "project")}
    for step, receipt in enumerate(
        [
            {"phase": "failed", "run_id": 501},
            {"phase": "failed", "run_id": 502},
            {"phase": "submitted", "run_id": 503},
            {"phase": "failed", "run_id": 504, "canceled": True},
            {"phase": "failed"},
            {"phase": "report_ready", "run_id": 506},
            {"phase": "creating_run"},
            {"phase": "failed", "run_id": 508, "task_status": "Cancelled"},
            {"phase": "failed", "run_id": 509, "live": True},
        ],
        start=1,
    ):
        path = f"{watch['directory']}/checkpoint-{step}"
        identity, _ = register_ready(
            ledger,
            watch,
            {
                "training_node": watch["training_node"],
                "training_run": watch["training_run"],
                "checkpoint": path,
                "model_path": path,
                "step": step,
            },
            directory=path,
        )
        ledger.record(identity, receipt)
    ledger.remember_watch_steps(watch, set(range(1, 10)))
    original = ledger.attempts(**scope)
    # A newer task-scoped rescore must supersede the stage failure even
    # when its rubric differs and it is ineligible for a frozen retry.
    aliased = {**watch, "config": {**watch["config"], "node_aliases": ["rescore"]}}
    rescore = {
        **original[0],
        "node": "rescore",
        "status": "running",
        "config": {**original[0]["config"], "node_id": "rescore", "rubric": "other"},
        "receipt": {"phase": "submitted", "run_id": 510},
    }
    latest = latest_watch_attempts(aliased, [original[0], rescore])
    assert not retryable_watch_attempts(aliased, latest)
    retry = {"operation": "retry_failed", "training_run": watch["training_run"]}
    with pytest.raises(ValueError, match="Invalid Eval request"):
        await adapter._checkpoint_eval(session, {**retry, "sample_data": "/new.jsonl"})
    with pytest.raises(ValueError, match="managed frozen Watch"):
        await adapter._checkpoint_eval(session, {**retry, "training_run": "other"})
    with pytest.raises(ValueError, match="bound to"):
        await adapter._checkpoint_eval(session, {**retry, "expected_cluster": "other"})
    receipt = await adapter._checkpoint_eval(
        session, {"operation": "inspect", "attempt_id": original[0]["id"]}
    )
    assert (receipt["training_run"], receipt["step"], receipt["attempt"]) == (
        watch["training_run"],
        1,
        1,
    )
    session.eval_wakeup.clear()
    with monkeypatch.context() as patch:
        patch.setitem(session.config, "resource_scope", "other-project")
        with pytest.raises(ValueError, match="managed frozen Watch"):
            await adapter._checkpoint_eval(session, retry)
    with monkeypatch.context() as patch:
        patch.setattr(
            adapter._business_tools, "evaluation_reward", AsyncMock(return_value=None)
        )
        with pytest.raises(ValueError, match="approved Project Reward"):
            await adapter._checkpoint_eval(session, retry)
    assert not session.eval_wakeup.is_set()
    first = await adapter._checkpoint_eval(session, {**retry, "step": 1})
    assert first["status"] == "queued" and session.eval_wakeup.is_set()
    assert [item["step"] for item in first["attempts"]] == [1]
    ledger.record(
        first["attempts"][0]["attempt_id"], {"phase": "failed", "run_id": 507}
    )
    schedule = Mock()
    monkeypatch.setattr(adapter, "_schedule_evaluations", schedule)
    output = await adapter._runner_request(
        session,
        "tool.execute",
        {"tool_name": "run_checkpoint_eval", "arguments": retry},
    )
    schedule.assert_called_once_with(session)
    result = json.loads(output["content"][0]["text"])
    assert [(item["step"], item["attempt"]) for item in result["attempts"]] == [
        (1, 3),
        (2, 2),
    ]
    assert (await adapter._checkpoint_eval(session, retry))[
        "status"
    ] == "no_retryable_failures"
    rows = ledger.attempts(**scope)
    assert len(rows) == len(original) + 3
    for row, old in zip(rows[-2:], original[:2], strict=True):
        assert row["config"] == {**old["config"], "attempt": row["attempt"]}
    exchange.assert_not_awaited()


@pytest.mark.parametrize(
    "watch_request",
    [
        {
            "operation": "watch",
            "training_run": "train",
            "training_node": "sft",
            "directory": "/workspace/checkpoints",
            "node_id": "eval",
            "recipe": "pcb",
            "rubric": "JSON",
            "report_html": REPORT_HTML,
            "gpu_product": "NVIDIA-H20",
            "sample_data": json.dumps(
                {
                    "dataset_path": "/workspace/val.jsonl",
                    "prompt_field": "prompt",
                    "temperature": 0,
                    "max_tokens": 8,
                }
            ),
        }
    ],
)
async def test_frozen_retry_restores_descriptor_without_changing_protocol(
    managed_reward, eval_session, evaluation_project, watch_request, monkeypatch
):
    watch = managed_reward
    adapter, session, ledger, _ = eval_session
    runtime, _, _, _ = evaluation_project
    adapter._validate_checkpoint_submission = (
        runtime.validate_native_evaluation_submission
    )
    expanded = {
        "dataset_path": "/workspace/val.jsonl",
        "dataset": {"path": "/workspace/val.jsonl"},
        "prompt_field": "prompt",
        "dataset_mapping": {"user_prompt_field": "prompt"},
        "generation": {"temperature": 0, "max_tokens": 8},
    }
    path = watch["directory"] + "/checkpoint-50"
    identity, _ = register_ready(
        ledger,
        watch,
        {
            "training_node": watch["training_node"],
            "training_run": watch["training_run"],
            "checkpoint": path,
            "step": 50,
            "model_path": path + "-merged",
        },
        directory=path,
    )
    ledger.record(identity, {"phase": "failed", "run_id": 501})
    args = {
        **watch_request,
        "training_node": watch["training_node"],
        "training_run": watch["training_run"],
        "sample_data": json.dumps(expanded),
    }
    ledger.remember_watch_steps(watch, {50})
    progress = await adapter._checkpoint_eval(session, args)
    assert progress["retryable_steps"] == [50]
    assert progress["retry_request"]["operation"] == "retry_failed"
    scope = {k: watch[k] for k in ("owner", "conversation", "route", "project")}
    (original,) = ledger.attempts(**scope)
    submit = {**original["config"], "attempt": 2, "sample_data": args["sample_data"]}
    submit.pop("frozen_reward")
    assert submit.pop("report_html") == REPORT_HTML
    changed_html = '<div data-eval="prediction"></div>'
    for params in (args, submit):
        with pytest.raises(ValueError, match="report_html differs"):
            await adapter._checkpoint_eval(
                session, {**params, "report_html": changed_html}
            )
    for change in [
        {"generation": {"temperature": 0, "max_tokens": 1024}},
        {"dataset_mapping": {"user_prompt_field": "other"}},
        {"dataset": {"path": "/workspace/other.jsonl"}},
        {"limit": 128},
    ]:
        changed = json.dumps({**expanded, **change})
        with pytest.raises(ValueError, match="frozen|approved Train validation"):
            await adapter._checkpoint_eval(session, {**args, "sample_data": changed})
        with pytest.raises(ValueError, match="frozen|approved Train validation"):
            await adapter._checkpoint_eval(session, {**submit, "sample_data": changed})
    adapter._cluster_sdk_client = AsyncMock(return_value=MagicMock())
    work = Mock()
    work.read.return_value = {}
    work.submit.return_value = {"phase": "submitted", "run_id": 502}
    monkeypatch.setattr(adapter, "_checkpoint_evaluation_work", Mock(return_value=work))
    assert (await adapter._checkpoint_eval(session, submit))["run_id"] == 502
    assert ledger.attempts(**scope)[-1]["config"] == {
        **original["config"],
        "attempt": 2,
    }
    assert ledger.watches(watch["owner"], watch["route"]) == [watch]


async def test_watch_defaults_bound_to_current_training_attempt(
    managed_reward, evaluation_project, monkeypatch
):
    runtime, context, project, store = evaluation_project
    run = managed_reward["training_run"]
    defaults = runtime.checkpoint_watch_defaults
    result = await defaults(project.conversation_id, context, run)
    assert result["training_node"] == "train"
    assert result["node_id"] == "eval"
    assert result["sample_data"] == managed_reward["config"]["sample_data"]
    assert not await defaults(project.conversation_id, context, run + "0")
    monkeypatch.setattr(type(store), "permits_tool", lambda *_: False)
    assert not await defaults(project.conversation_id, context, run)


async def test_short_watch_explains_explicit_gt_without_registering(
    managed_project, eval_session, monkeypatch
):
    runtime, context, project, _ = managed_project
    adapter, session, ledger, _ = eval_session
    project = project.model_copy(
        update={
            "reward_bundle": None,
            "baseline": Mock(cluster=project.cluster, status="completed"),
        }
    )
    monkeypatch.setattr(runtime, "get_project", AsyncMock(return_value=project))
    monkeypatch.setattr(runtime, "_evaluation_storage_factory", Mock())
    with pytest.raises(ValueError, match="explicit watch.*training_run"):
        await adapter._checkpoint_eval(
            session,
            {
                "operation": "watch",
                "training_node": project.plan.tasks[1].id,
                "directory": "/workspace/fresh",
            },
        )
    assert not ledger.watches(context.user_id, project.cluster)
