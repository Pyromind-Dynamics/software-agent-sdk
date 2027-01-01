import asyncio
import hashlib
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from pyromind_agent_server.external_task_registry import WorkflowExternalTaskRegistry
from pyromind_agent_server.profiles import ECHOMIND_PRODUCT_PROFILE
from pyromind_common.platform.evaluation_jobs import CheckpointEvalWatch
from pyromind_runtime.application.baseline_reports import build_baseline_document
from pyromind_runtime.application.conversation_runtime import (
    ConversationRuntime,
    _init_label_source,
)
from pyromind_runtime.application.echomind_notices import baseline_timing
from pyromind_runtime.application.plan_execution import plan_executions
from pyromind_runtime.application.plan_task_update import (
    PlanTaskUpdate,
    update_plan_task,
)
from pyromind_runtime.application.preparation import training_init_requirement
from pyromind_runtime.application.preparation_baseline import (
    archived_init_receipt,
    baseline_watch_samples,
    current_init_receipt,
    import_sdk_baseline,
    matches_validated_init,
    read_init_receipt,
)
from pyromind_runtime.application.versions import Versions
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.events import ProductEvent
from pyromind_runtime.domain.preparation import (
    PREPARATION_TOOLS,
    BaselineScore,
    PreparationState,
)
from pyromind_runtime.domain.reward_bundle import RewardBundle
from pyromind_runtime.domain.snapshot import ExternalTaskState
from pyromind_runtime.domain.task_correlation import (
    TaskCorrelation,
)
from pyromind_runtime.domain.versions import SnapshotResult, SnapshotSource
from pyromind_runtime.infrastructure.file_artifact_snapshots import (
    FileArtifactSnapshots,
)
from pyromind_runtime.infrastructure.sqlite_checkpoint_evaluations import (
    CheckpointEvaluations,
)
from pyromind_runtime.infrastructure.sqlite_version_store import SQLiteVersionStore
from pyromind_runtime.ports.harness import DelegatedRole, SessionSpec
from pyromind_runtime.ports.storage import (
    EvaluationStorage,
    EvaluationStorageMissingError,
)
from pyromind_runtime.ports.workflow_submission import ExternalTaskQueryPort

from .fake_adapter import FakeAdapter
from .test_preparation import (
    preparation_setup as preparation_setup,
    ready_request as ready_request,
)
from .test_sdk_merge_evaluation_receipts import inference_graph as inference_graph
from .test_workflow_execution import FakeSubmission


def _restarted_plan(run_id: str) -> PreparationState:
    baseline = dict(
        run_id=run_id,
        task_id="91",
        cluster="test",
        output_dir="/old",
        status="completed",
        request=dict(
            source_path="/source",
            dataset_path="/val.jsonl",
            dataset_sha256="a" * 64,
            model_path="/models/merged",
            task_prompt="Inspect the sample",
            dataset_mapping={},
        ),
        scoring=dict(
            run_id=str(uuid4()),
            task_id="92",
            output_dir="/old/scores",
            status="completed",
            reward_directory="/old/reward",
            reward_manifest_sha256="b" * 64,
        ),
    )
    revision = dict(
        plan_sequence=1,
        plan={},
        entry_task=dict(
            role_id="eval",
            request_id="first",
            task=dict(name="Eval", instruction="Evaluate"),
        ),
        baseline=baseline,
    )
    return PreparationState.model_validate({"plan_history": [revision]})


async def test_training_init_is_reported_before_a_train_draft_without_side_effects(
    preparation_setup, tmp_path
):
    store, owner, other_policy = preparation_setup
    policy = ECHOMIND_PRODUCT_PROFILE.preparation_policy
    assert policy is not None
    ctx = RequestContext(
        user_id=owner.user_id, profile_id=owner.profile_id, x_cluster="test"
    )
    root = tmp_path / "conversations"
    runtime = ConversationRuntime(root, FakeAdapter(), preparation_store=store)
    scope = owner.conversation_id
    try:
        await runtime.create_conversation(
            SessionSpec(
                conversation_id=scope,
                user_id=owner.user_id,
                profile_id=owner.profile_id,
                workspace_root=str(root / scope),
                preparation_policy=policy,
                tool_allowlist=("set_preparation_plan", "sdk_query", "terminal"),
            ),
            ctx,
        )
        snapshot = runtime._store(scope).load_snapshot()

        async def read(operation="context"):
            return await runtime.platform_sdk_read_scope(
                scope, ctx, "sdk_query", operation, None
            )

        before = store.get(owner)
        current = await runtime.preparation_model_context(scope, ctx)
        assert current["revision"] == await runtime.preparation_revision(scope, ctx)
        init = current["training_init"]
        assert isinstance(init, dict) and isinstance(init["next_action"], str)
        assert init == (await read())["training_init"]
        assert init["status"] == "unverified"
        assert "dataset_scan ROOT --preview" in init["next_action"]
        assert "stage_prediction_init" in init["next_action"]
        assert "nonempty task_prompt" in init["next_action"]
        assert 'max_model_len="auto"' in init["next_action"]
        assert "Never submit twice" in init["next_action"]
        assert "training_init" not in await read("get_task")
        assert runtime._store(scope).load_snapshot() == snapshot
        assert store.get(owner) == before
        with pytest.raises(PermissionError):
            await runtime.preparation_model_context(
                scope, replace(ctx, user_id="other")
            )
        assert training_init_requirement(other_policy, before, "test") is None
        active = before.model_copy(update={"project_id": "project"})
        assert training_init_requirement(policy, active, "test") is None

        baseline = _restarted_plan(str(uuid4())).plan_history[-1].baseline
        assert baseline is not None
        for status in ("preparing", "submitted", "failed", "completed"):
            changed = baseline.model_copy(update={"status": status})
            update = before.model_copy(update={"baseline": changed})
            requirement = training_init_requirement(policy, update, "test")
            if status == "completed":
                assert requirement is None
            else:
                assert requirement and requirement["status"] == status
                assert isinstance(requirement["next_action"], str)
                assert "stage_prediction_init" not in requirement["next_action"]
                assert "dataset_scan" not in requirement["next_action"]
        store.save(owner, update, expected_revision=before.revision)
        assert "training_init" not in await runtime.preparation_model_context(
            scope, ctx
        )
        assert "training_init" not in await read()
        other = await runtime.preparation_model_context(
            scope, replace(ctx, x_cluster="other")
        )
        assert isinstance(other["training_init"], dict)
        assert other["training_init"]["status"] == "unavailable"
        assert baseline.run_id not in str(other)
    finally:
        await runtime.close()


@pytest.mark.parametrize(
    "mode", ["first", "sft", "report", "rl", "restart", "restricted", "no_read"]
)
async def test_verified_init_returns_evidence_before_planning(tmp_path, mode):
    profile = ECHOMIND_PRODUCT_PROFILE
    context = RequestContext(
        user_id="42", profile_id=profile.profile_id, x_cluster="test"
    )
    runtime = ConversationRuntime(tmp_path, FakeAdapter())
    try:
        await runtime.create_conversation(
            SessionSpec(
                conversation_id="draft",
                workspace_root=str(tmp_path / "draft"),
                user_id=context.user_id,
                profile_id=profile.profile_id,
                skill_allowlist=() if mode == "restricted" else profile.skill_allowlist,
                tool_allowlist=() if mode == "no_read" else profile.tool_allowlist,
            ),
            context,
        )
        product = runtime._store("draft")
        history = _restarted_plan(str(uuid4())).plan_history
        baseline = history[0].baseline
        assert baseline
        report = mode == "report"
        state = PreparationState(
            baseline=baseline.model_copy(
                update={
                    "purpose": "evaluation_only" if report else "training_plan",
                    "scoring": None,
                }
            ),
            training_method="sft"
            if mode == "sft"
            else "rule_rl"
            if mode == "rl"
            else None,
            plan_history=history if mode == "restart" else (),
        )
        for _ in range(2):
            runtime._queue_verified_preparation(product, state, report_only=report)
        (queued,) = [e for e in product.replay() if e.type == "task.queued"]
        text, body = str(queued.payload["instruction"]).rsplit("\n", 1)
        assert json.loads(body)["task_id"] == baseline.task_id
        assert "save" not in text.lower()
        assert "set_preparation_plan" not in text
        assert ".agents/skills" not in text
        assert "system_reminder" not in text
        if report:
            assert "evaluation only" in text and "handoff_to_main" not in text
        else:
            assert "handoff_to_main" in text and "artifact paths" in text
            assert "before any training decision" in text
    finally:
        await runtime.close()


@pytest.mark.parametrize("result", ["verified", "missing", "unrelated"])
async def test_init_fallback_does_not_race_the_same_turn_receipt(
    preparation_setup, tmp_path, monkeypatch, result
):
    store, owner, _ = preparation_setup
    ctx = RequestContext(
        user_id=owner.user_id, profile_id=owner.profile_id, x_cluster="test"
    )
    root = tmp_path / "conversations"
    adapter = FakeAdapter()
    runtime = ConversationRuntime(root, adapter, preparation_store=store)
    cid = owner.conversation_id
    finish = asyncio.Event()

    async def import_receipt():
        await finish.wait()
        if result == "verified":
            baseline = _restarted_plan(str(uuid4())).plan_history[-1].baseline
            before = store.get(owner)
            store.save(
                owner,
                before.model_copy(update={"baseline": baseline}),
                expected_revision=before.revision,
            )

    try:
        await runtime.create_conversation(
            SessionSpec(
                conversation_id=cid,
                user_id=owner.user_id,
                profile_id=owner.profile_id,
                workspace_root=str(root / cid),
                preparation_policy=ECHOMIND_PRODUCT_PROFILE.preparation_policy,
                tool_allowlist=("set_preparation_plan", "sdk_query", "terminal"),
            ),
            ctx,
        )
        active = runtime._active[cid]
        product = runtime._store(cid)
        for kind in ("message.started", "message.completed"):
            product.append(
                ProductEvent(
                    conversation_id=cid,
                    run_id="request",
                    type=kind,
                    payload={
                        "message_id": "user",
                        "role": "user",
                        "content": [{"type": "text", "text": "Train"}],
                    },
                )
            )
        runtime._queue_preparation_init(product)
        runtime.register_external_task(
            cid,
            {
                "task_id": "73",
                "kind": "workflow_run",
                "status": "running",
                "run_id": "other" if result == "unrelated" else "request",
            },
        )
        recovery = asyncio.create_task(import_receipt())
        monkeypatch.setitem(runtime._read_recoveries, cid, recovery)
        await runtime.deliver_external_task_status(
            cid,
            task_id="73",
            status="succeeded",
            trusted_platform=True,
            auto_run=False,
        )
        await runtime._dispatch_queued_tasks(active, product)

        def fallbacks():
            return [
                note
                for _, note, _ in adapter.external_task_notifications
                if note.kind == "preparation_init"
            ]

        assert len(fallbacks()) == (1 if result == "unrelated" else 0)
        finish.set()
        await recovery
        await runtime._dispatch_queued_tasks(active, product)
        assert len(fallbacks()) == (0 if result == "verified" else 1)
        assert not product.load_snapshot().experiment_queue
    finally:
        finish.set()
        await runtime.close()


def test_only_a_fresh_restart_can_replace_the_last_archived_scored_receipt():
    restarted = _restarted_plan(str(uuid4()))
    revision = restarted.plan_history[-1]
    baseline = revision.baseline
    assert baseline and baseline.scoring
    assert archived_init_receipt(restarted, "test") == {
        "run_id": baseline.run_id,
        "task_id": "91",
        "score": {"run_id": baseline.scoring.run_id, "task_id": "92"},
    }
    assert archived_init_receipt(PreparationState(), "test") is None
    assert archived_init_receipt(restarted, "other") is None
    assert archived_init_receipt(restarted, None) is None
    reused = restarted.model_copy(update={"baseline": baseline})
    assert archived_init_receipt(reused, "test") is None
    active = restarted.model_copy(update={"project_id": "active"})
    assert archived_init_receipt(active, "test") is None
    missing_task = baseline.scoring.model_copy(update={"task_id": None})
    for latest in (
        None,
        baseline.model_copy(update={"scoring": None}),
        baseline.model_copy(update={"task_id": None}),
        baseline.model_copy(update={"scoring": missing_task}),
    ):
        last = revision.model_copy(update={"baseline": latest, "plan_sequence": 2})
        state = restarted.model_copy(update={"plan_history": (revision, last)})
        assert archived_init_receipt(state, "test") is None


def test_restart_reuses_only_the_selected_predictions_and_never_their_score():
    run = uuid4()
    restarted = _restarted_plan(str(run))
    baseline = restarted.plan_history[0].baseline
    assert baseline and baseline.scoring
    init = dict(run_id=run.hex, task_id=91)
    old_score = dict(run_id=baseline.scoring.run_id, task_id=92)
    receipt = dict(**init, score=old_score)
    assert current_init_receipt(PreparationState(), receipt) == receipt
    assert current_init_receipt(restarted, receipt) is None
    reused = restarted.model_copy(
        update={"baseline": baseline.model_copy(update={"scoring": None})}
    )
    assert current_init_receipt(reused, receipt) == init
    assert receipt["score"] == old_score
    assert current_init_receipt(reused, dict(receipt, task_id=101)) is None
    assert current_init_receipt(reused, dict(receipt, run_id=str(uuid4()))) is None
    new_score = dict(run_id=str(uuid4()), task_id=102)
    rescored = dict(**init, score=new_score)
    assert current_init_receipt(reused, rescored) == rescored
    fresh = dict(run_id=str(uuid4()), task_id=101, score=new_score)
    assert current_init_receipt(restarted, fresh) == fresh


@pytest.mark.parametrize("custom_name", [None, "HellaSwag baseline Init"])
def test_prepare_training_continuation_recovers_workspace_receipt(custom_name):
    run_id = str(uuid4())
    root = "/.pyromind-agent/conversation/public_data/init"
    output = f"{root}/runs/{run_id}"
    receipt = {
        "run_id": run_id,
        "task_id": "1914",
        "name": custom_name or f"agent-evaluation-{run_id[:8]}",
        "output_dir": "/workspace" + output,
    }
    files = {
        root + "/receipt.json": json.dumps(receipt).encode(),
        output + "/evaluation-definition.json": json.dumps(
            {
                "run_id": run_id,
                "input_path": "/samples/validation.jsonl",
                "evaluation_config": {"task_prompt": "Inspect the sample"},
            }
        ).encode(),
    }

    def read(path: str) -> bytes:
        if path not in files:
            raise EvaluationStorageMissingError(path)
        return files[path]

    storage = Mock(spec=EvaluationStorage)
    storage.read.side_effect = read
    assert read_init_receipt("conversation", storage) is None
    expected = {
        "run_id": run_id,
        "task_id": "1914",
        "purpose": "training_plan",
        "source_path": "/workspace/samples/validation.jsonl",
        "task_prompt": "Inspect the sample",
        "output_dir": "/workspace" + output,
    }
    assert read_init_receipt("conversation", storage, allow_workspace_receipt=True) == (
        expected
    )
    primary = "/agent-runs/conversation/prepare-init.json"
    previous = str(uuid4())
    files[primary] = json.dumps({"run_id": previous, "task_id": "91"}).encode()
    restarted = _restarted_plan(previous)
    assert read_init_receipt("conversation", storage, state=restarted) is None
    assert (
        read_init_receipt(
            "conversation", storage, state=restarted, allow_workspace_receipt=True
        )
        == expected
    )
    del files[primary]
    assert (
        read_init_receipt(
            "conversation",
            storage,
            state=_restarted_plan(run_id),
            allow_workspace_receipt=True,
        )
        is None
    )
    receipt["output_dir"] = receipt["output_dir"].replace("/conversation/", "/other/")
    files[root + "/receipt.json"] = json.dumps(receipt).encode()
    assert (
        read_init_receipt("conversation", storage, allow_workspace_receipt=True) is None
    )


def test_sdk_baseline_import_uses_bound_data_and_preserves_raw_reply():
    output = "/evaluations/output/runs/99"
    files = {
        "/data/frozen.jsonl": b'{"id":"A","prompt":"Check colour","gt":"gold"}\n',
        f"{output}/.runner/result.json": b'{"predictions_path":"predictions.jsonl"}',
        f"{output}/predictions.jsonl": (
            b'{"id":"A","prediction":{"result":"pass"},"raw_output":"original reply"}\n'
        ),
    }

    class Storage:
        def read(self, path):
            return files[path]

        def write(self, path, payload):
            files[path] = payload

        def list(self, prefix):
            return {p.removeprefix(prefix) for p in files if p.startswith(prefix)}

    baseline = import_sdk_baseline(
        {
            "kind": "baseline",
            "status": "completed",
            "receipt": {
                "phase": "report_ready",
                "report_path": "/evaluations/reports/run-99/report.html",
                "run_id": 99,
                "task_id": 1740,
                "task_status": "Succeeded",
            },
            "config": {
                "model_path": "/workspace/base",
                "rubric": "Inspect PCB",
                "report_html": '<h2>Visual</h2><div data-eval="prediction"></div>',
                "sample_data": json.dumps(
                    {
                        "dataset": {"path": "/workspace/data/frozen.jsonl"},
                        "examples": [{"id": "excluded-example"}],
                    }
                ),
            },
        },
        "test",
        Storage(),
    )

    assert baseline is not None and baseline.sample_ids == ("A",)
    imported = json.loads(files["/evaluations/reports/run-99/predictions.jsonl"])
    assert imported["prediction"] == "original reply"
    assert baseline.report_html
    report = build_baseline_document("test", baseline, Storage(), baseline.report_html)
    assert "Check colour" in report.html and '"A": "gold"' in report.html
    files["/data/frozen.jsonl"] = b'{"id":"A","gt":"other"}'
    report = build_baseline_document("test", baseline, Storage(), baseline.report_html)
    assert '"A": "other"' not in report.html


def _single_main_policy(policy):
    return policy.model_copy(
        update={
            "allowed_roles": (),
            "workflow_nodes": tuple(
                node.model_copy(update={"roles": ()}) for node in policy.workflow_nodes
            ),
        }
    )


@pytest.mark.parametrize("same_turn", [False, True])
@pytest.mark.parametrize("custom_name", [False, True])
@pytest.mark.parametrize(
    ("method", "init_outcome", "suspended"),
    [
        ("sft", "Succeeded", False),
        ("evaluation_only", "Succeeded", False),
        ("rule_rl", "Succeeded", False),
        ("rubric_rl", "Succeeded", False),
        ("sft", "Failed", False),
        ("sft", "Terminated", False),
        ("sft", "Failed", True),
    ],
)
async def test_project_inherits_verified_sdk_init_without_resubmitting(
    preparation_setup,
    ready_request,
    monkeypatch,
    method,
    init_outcome,
    suspended,
    custom_name,
    same_turn,
    tmp_path,
):
    report_only = method == "evaluation_only"
    if report_only:
        method = "sft"
    store, owner, policy = preparation_setup
    policy = _single_main_policy(policy).model_copy(
        update={
            "baseline_required_for": ("measure",),
            "training_constraints": {
                "sft": ("Verify the supervision before training.",)
            },
        }
    )
    ctx = RequestContext(
        user_id=owner.user_id,
        profile_id=owner.profile_id,
        x_cluster="test",
        preparation_revision=0,
    )
    args = dict(
        source_path="/workspace/source",
        dataset_path="/workspace/samples.jsonl",
        dataset_sha256="a" * 64,
        model_path="/workspace/model",
        task_prompt="Locate dimensions",
        dataset_mapping={"messages_field": "messages"},
    )

    run_id, score_id = str(uuid4()), str(uuid4())

    def evaluation_name(run):
        return (
            f"Business evaluation {run[:8]}"
            if custom_name
            else f"agent-evaluation-{run[:8]}"
        )

    validated: JsonObject = {
        "id": str(uuid4()),
        "name": evaluation_name(run_id),
        "nodes": [{"id": "1", "data": {"nodeType": "VLLMInference", "config": {}}}],
        "edges": [],
    }
    accepted = {**validated, "id": str(uuid4())}

    async def read_archive(task_id, context):
        assert task_id in {"task-123", "failed-score"}
        return accepted if context.x_cluster == "test" else {}

    platform_status = "Succeeded"

    class Platform(FakeSubmission):
        async def unique_training_receipt(
            self, out_ids: tuple[str, ...], context: RequestContext
        ) -> tuple[str, str] | None:
            raise AssertionError("Baseline lookup must not recover training receipts")

        async def has_tasks_for_out_ids(
            self, out_ids: tuple[str, ...], context: RequestContext
        ) -> bool:
            return any(c and c.to_out_id() in out_ids for c in self.correlations)

        async def query(self, task_id: str, context: RequestContext) -> JsonObject:
            name = run_id if task_id == "task-123" else score_id
            return {"status": platform_status, "name": evaluation_name(name)}

    studio = Platform(training=False)
    storage = {}

    class Storage:
        def write(self, path: str, payload: bytes) -> None:
            storage[path] = payload

        def list(self, prefix: str) -> set[str]:
            return {
                p.removeprefix(prefix + "/")
                for p in storage
                if p.startswith(prefix + "/") and "/" not in p[len(prefix) + 1 :]
            }

        def read(self, path):
            if path not in storage:
                raise EvaluationStorageMissingError(path)
            return storage[path]

    root = tmp_path / "conversations"
    root.mkdir()

    def restart():
        runtime = ConversationRuntime(
            root,
            FakeAdapter(),
            preparation_store=store,
            workflow_submission=studio,
            external_task_query=studio,
            accepted_workflow_reader=read_archive,
            versions=Versions(
                SQLiteVersionStore(tmp_path / "versions.db"),
                FileArtifactSnapshots(tmp_path / "storage"),
            ),
            evaluation_storage_factory=lambda _ctx: Storage(),
        )
        runtime.checkpoint_evaluations = CheckpointEvaluations(root)
        return runtime

    runtime = restart()
    scope = owner.conversation_id
    try:
        await runtime.create_conversation(
            SessionSpec(
                conversation_id=scope,
                user_id=owner.user_id,
                profile_id=owner.profile_id,
                workspace_root=str(root / scope),
                preparation_policy=policy,
                tool_allowlist=(
                    *PREPARATION_TOOLS,
                    "run_checkpoint_eval",
                    "terminal",
                    "sdk_query",
                ),
            ),
            ctx,
        )

        async def call(name: str, args: JsonObject, context=ctx) -> JsonObject:
            return await runtime.preparation_call(scope, name, args, context)

        async def query(operation, context=ctx):
            return await runtime.platform_sdk_read_scope(
                scope, context, "sdk_query", operation, None
            )

        product = runtime._store(scope)
        product.append(
            ProductEvent(
                conversation_id=scope,
                type="message.started",
                payload={"message_id": "training-request", "role": "user"},
            )
        )
        product.append(
            ProductEvent(
                conversation_id=scope,
                type="message.completed",
                payload={
                    "message_id": "training-request",
                    "role": "user",
                    "content": [{"type": "text", "text": "Train the approved model"}],
                },
            )
        )
        for _ in range(2):
            with pytest.raises(ValueError, match="completed preparation baseline"):
                await call(
                    "set_preparation_plan", ready_request.model_dump(mode="json")
                )
        (continuation,) = [
            event
            for event in product.replay()
            if event.type == "task.queued"
            and event.payload.get("kind") == "preparation_init"
        ]
        assert continuation.payload["origin_turn_id"] == "training-request"
        instruction = continuation.payload["instruction"]
        assert isinstance(instruction, str)
        assert "Main Agent" in instruction
        assert "Studio" in instruction

        sdk_context = await runtime.platform_sdk_context(scope, ctx)
        assert sdk_context["PYROMIND_PREPARATION_CONVERSATION_ID"] == scope
        assert "PYROMIND_EVAL_SUBAGENT_ONLY" not in sdk_context
        assert runtime._uses_checkpoint_eval(product)
        out_id = json.loads(sdk_context["PYROMIND_TASK_CONTEXTS"])["evaluation"]
        correlation = product.resolve_task_correlation(out_id)
        assert correlation and correlation.task_kind == "evaluation"
        assert correlation.cluster == ctx.x_cluster

        def callback(task_id):
            runtime.register_external_task(
                scope,
                {
                    "task_id": task_id,
                    "kind": "workflow_run",
                    "status": "succeeded",
                    "correlation": correlation.model_dump(mode="json"),
                },
            )

        receipt = dict(
            task_id="task-123", run_id=run_id, source_path=args["source_path"]
        )
        receipt["purpose"] = (
            "evaluation_only" if report_only or method == "rule_rl" else "training_plan"
        )
        receipt_path = f"/agent-runs/{scope}/prepare-init.json"
        out = f"/agent-runs/{scope}/baseline/{run_id}"
        model_reference = "vendor/base" if method == "sft" else "/model"
        evaluation = {"task_prompt": args["task_prompt"]}
        if method == "sft":
            out = f"/.pyromind-agent/{scope}/public_data/init/{run_id}"
            receipt.update(
                output_dir="/workspace" + out,
                source_path=args["dataset_path"],
                task_prompt=args["task_prompt"],
            )
            evaluation = {"mode": "agent_rubric"}
        storage[receipt_path] = json.dumps(receipt).encode()
        storage[out + "/evaluation-definition.json"] = json.dumps(
            {
                "run_id": run_id,
                "inference": {"model_path": model_reference},
                "input_path": args["dataset_path"],
                "evaluation_config": evaluation,
                "dataset_config": args["dataset_mapping"],
            }
        ).encode()
        raw = b'{"id":"A","prediction":"real output in fixture","error":null}\n'
        if method == "sft":
            raw = b'{"id":"A","prediction":{"labels":[]}}\n'
        digest = hashlib.sha256(raw).hexdigest()
        storage[out + "/predictions.jsonl"] = raw
        storage[out + "/report.json"] = json.dumps(
            {
                "status": "succeeded",
                **(
                    {"run_id": run_id, "predictions_sha256": digest}
                    if method != "sft"
                    else {"report_status": "ready"}
                ),
                "metrics": {
                    "total": 1,
                    "request_count": 0 if method == "sft" else 1,
                    "successful_predictions": 1,
                },
            }
        ).encode()
        storage[out + "/run_manifest.json"] = json.dumps(
            {
                "run_id": run_id,
                "dataset_sha256": args["dataset_sha256"],
                "model_reference": model_reference,
                "dataset_config": args["dataset_mapping"],
                "evaluation_config": evaluation,
            }
        ).encode()
        assert (await runtime.get_preparation(scope, ctx)).baseline is None
        if method == "sft":
            payload: JsonObject = {
                "operation_id": "validate",
                "name": "validate_workflow_dsl",
            }
            product.append(
                ProductEvent(
                    conversation_id=scope,
                    type="status.changed",
                    run_id="init-turn",
                    payload={"status": "running"},
                )
            )
            for kind in ("operation.started", "operation.completed"):
                if kind == "operation.completed":
                    payload["details"] = {
                        "valid": True,
                        "workflow_id": validated["id"],
                        "raw_response": {"data": {"workflow": validated}},
                    }
                runtime._store(scope).append(
                    ProductEvent(
                        conversation_id=scope,
                        type=kind,
                        run_id="init-turn" if same_turn else "other-turn",
                        payload=payload,
                    )
                )
            assert (await runtime.get_preparation(scope, ctx)).baseline is None
            accepted.update(id=validated["id"], edges=[{"source": "other"}])
            assert (await runtime.get_preparation(scope, ctx)).baseline is None
            accepted.update(validated)
            platform_status = "Running"
            pending_report = storage.pop(out + "/report.json")
            load_preparation = runtime.get_preparation
            pending_wait = None
            for kind in ("operation.started", "operation.completed"):
                if kind == "operation.completed" and same_turn and custom_name:
                    persisted = runtime._active[scope].terminal_persisted
                    waiting = asyncio.Event()

                    async def wait_for_terminal():
                        waiting.set()
                        return await original()

                    original = persisted.wait
                    monkeypatch.setattr(persisted, "wait", wait_for_terminal)
                    # Advance the loop clock past the former 8s timeout while
                    # the verified receipt is still being read.

                    async def slow_receipt(*args, **kwargs):
                        loop = asyncio.get_running_loop()
                        clock = loop.time
                        with monkeypatch.context() as patch:
                            patch.setattr(loop, "time", lambda: clock() + 9)
                            await asyncio.sleep(0.001)
                        return await load_preparation(*args, **kwargs)

                    monkeypatch.setattr(runtime, "get_preparation", slow_receipt)
                    pending_wait = asyncio.create_task(
                        runtime.pending_external_tasks(scope, "init-turn", ctx)
                    )
                    await asyncio.wait_for(waiting.wait(), timeout=2)
                completed, _ = product.append(
                    ProductEvent(
                        conversation_id=scope,
                        run_id="init-turn",
                        type=kind,
                        payload={
                            "operation_id": "submit",
                            "name": "terminal",
                            "arguments": {
                                "command": "python submit.py",
                                "mode": "platform",
                            },
                            "output": [
                                {
                                    "type": "text",
                                    "text": (
                                        "Workflow submission: "
                                        "platform_create completed in 2.1s"
                                    ),
                                }
                            ],
                            "details": {"execution_mode": "platform"},
                        },
                    )
                )
            if pending_wait:
                runtime._publish(completed)
                assert await pending_wait == ("task-123",)
                monkeypatch.setattr(runtime, "get_preparation", load_preparation)
            assert await runtime.pending_external_tasks(scope, "init-turn", ctx) == (
                ("task-123",) if same_turn else ()
            )
            assert (await runtime.get_preparation(scope, ctx)).baseline is None
            assert await runtime.pending_external_tasks(scope, "init-turn", ctx) == (
                ("task-123",) if same_turn else ()
            )
            assert await runtime.pending_external_tasks(scope, "later-user", ctx) == ()
            product.append(
                ProductEvent(
                    conversation_id=scope,
                    type="status.changed",
                    run_id="init-turn",
                    payload={"status": "idle"},
                )
            )
            tracked = runtime._store(scope).load_snapshot().external_tasks
            assert [(job.task_id, job.status) for job in tracked] == [
                ("task-123", "running")
            ]
            # Only the verified evidence should start the planning turn.
            assert tracked[0].resume_auto_run is False
            assert "baseline_task_id" not in await query("get_task")
            active = runtime._active[scope]
            active.context = replace(ctx, authorization="fixture")
            if init_outcome != "Succeeded":
                if suspended:
                    product.append(
                        ProductEvent(
                            conversation_id=scope,
                            type="execution.policy.updated",
                            payload={"automatic_turns_suspended": True},
                        )
                    )
                platform_status = init_outcome
                await runtime.deliver_external_task_status(
                    scope,
                    task_id="task-123",
                    status=init_outcome.lower(),
                    trusted_platform=True,
                )
                recovery = runtime._read_recoveries.get(scope)
                if recovery:
                    await recovery
                for _ in range(2):
                    assert (await runtime.get_preparation(scope, ctx)).baseline is None
                continuations = [
                    event
                    for event in product.replay()
                    if event.type == "task.queued"
                    and event.payload.get("kind") == "preparation_eval_failure"
                ]
                assert len(continuations) == (0 if suspended else 1)
                if continuations:
                    (continuation,) = continuations
                    assert continuation.payload["task_id"] == (
                        "preparation-init-failed:task-123"
                    )
                    instruction = continuation.payload["instruction"]
                    assert isinstance(instruction, str)
                    assert "authorized scope" in instruction
                return
            storage[out + "/report.json"] = pending_report
            platform_status = "Succeeded"
            await runtime.deliver_external_task_status(
                scope, task_id="task-123", status="succeeded", trusted_platform=True
            )
            recovery = runtime._read_recoveries.get(scope)
            if recovery:
                await recovery
            assert store.get(owner).baseline.task_id == "task-123"
            if report_only:
                for _ in range(2):
                    await runtime.get_preparation(scope, ctx)
                    await runtime._resume_notifications(active, product)
                assert isinstance(active.adapter, FakeAdapter)
                notices = [
                    n
                    for _, n, _ in active.adapter.external_task_notifications
                    if n.kind == "preparation_evidence"
                ]
                assert len(notices) == 1
                notice = notices[0]
                assert notice.task_id == f"preparation-evidence:{run_id}"
                assert notice.trigger_turn and "evaluation only" in notice.hidden_text
                assert "set_preparation_plan" not in notice.hidden_text
                assert "stage_task_kinds" not in notice.hidden_text
                assert f"/workspace{out}/report.json" in notice.hidden_text
                assert store.get(owner).planning_evidence() is None
                return
        else:
            callback("task-123")
        await runtime.close()
        runtime = restart()
        with pytest.raises(PermissionError):
            await runtime.get_preparation(scope, replace(ctx, profile_id="different"))
        other = await runtime.get_preparation(scope, replace(ctx, x_cluster="other"))
        assert (other.baseline is not None) == (method == "sft")
        view = await runtime.get_preparation(scope, ctx)
        assert view.baseline is not None
        assert (
            view.baseline.task_id == "task-123"
            and view.baseline.predictions_sha256 == digest
        )
        assert view.baseline.purpose == receipt["purpose"]
        preview = await runtime.baseline_report(scope, ctx, run_id)
        assert not preview.scored and not preview.layout_revision
        assert out + "/evaluation_report.html" not in storage
        with pytest.raises(FileNotFoundError):
            await runtime.baseline_report(scope, ctx, "another-run")
        before = product.load_snapshot().through_seq
        assert (await query("context"))["project_id"] is None
        scope_info = await query("context")
        assert scope_info["baseline_task_id"] == "task-123"
        assert scope_info["baseline_status"] == "completed"
        assert scope_info["baseline_run_id"]
        assert "baseline_run_id" not in await query("get_task")
        assert scope_info["baseline_dataset_path"] == args["dataset_path"]
        if model_reference.startswith("/"):
            assert scope_info["baseline_model_path"] == "/workspace/model"
        else:
            assert "baseline_model_path" not in scope_info
        assert "baseline_model_path" not in await query("get_task")
        assert "baseline_model_path" not in await query(
            "context", replace(ctx, x_cluster="other")
        )
        assert (
            scope_info["baseline_manifest_path"] == f"/workspace{out}/run_manifest.json"
        )
        assert "baseline_manifest_path" not in await query("get_task")
        assert "baseline_manifest_path" not in await query(
            "context", replace(ctx, x_cluster="other")
        )
        assert "baseline_dataset_path" not in await query(
            "context", replace(ctx, x_cluster="other")
        )
        assert (await query("get_task"))["baseline_task_id"] == "task-123"
        other_cluster = replace(ctx, x_cluster="other")
        assert "baseline_task_id" not in await query("get_task", other_cluster)
        with pytest.raises(PermissionError, match="Iteration baseline unavailable"):
            await query("iteration_baseline")
        assert product.load_snapshot().through_seq == before

        async def verify_continuation(expected: list[str]) -> None:
            # A cold attach plus repeated preparation reads must resume the same
            # verified job at most once, without an additional user command.
            local = await runtime._ensure_active(scope, ctx)
            active = runtime._active[scope]
            for _ in range(2):
                await runtime.get_preparation(scope, ctx)
                await runtime._resume_notifications(active, local)
            assert isinstance(active.adapter, FakeAdapter)
            notifications = [
                n
                for _, n, _ in active.adapter.external_task_notifications
                if n.kind == "preparation_evidence"
            ]
            assert [n.task_id for n in notifications] == [
                f"preparation-evidence:{job}" for job in expected
            ]
            for notification in notifications:
                assert digest in notification.hidden_text
                evidence = json.loads(notification.hidden_text.rsplit("\n", 1)[1])
                assert evidence["init_files"] == {
                    "report": f"/workspace{out}/report.json",
                    "manifest": f"/workspace{out}/run_manifest.json",
                    "predictions": f"/workspace{out}/predictions.jsonl",
                }
                assert view.baseline is not None
                assert evidence["sample_count"] == view.baseline.total_samples
                assert "sample_ids" not in evidence
                assert "report_reference_field" not in evidence
                assert evidence["max_tokens"] == view.baseline.request.max_tokens
                assert (
                    evidence["task_prompt_sha256"]
                    == hashlib.sha256(
                        view.baseline.request.task_prompt.encode()
                    ).hexdigest()
                )
                assert "task_prompt" not in evidence
                assert evidence["input_columns"] == {
                    key: value
                    for key, value in view.baseline.request.dataset_mapping.items()
                    if key
                    in {
                        "id_field",
                        "system_prompt_field",
                        "user_prompt_field",
                        "media_field",
                        "messages_field",
                        "reference_field",
                    }
                }
                assert "handoff_to_main" in notification.hidden_text
                assert "UI confirmation" not in notification.hidden_text
            assert not active.adapter.sent

        await verify_continuation([] if method == "rule_rl" else [run_id])
        result = {"revision": view.revision}
        plan = ready_request.model_dump(mode="json")
        plan.update(
            training_method=method,
            baseline_run_id=run_id,
            route_evidence="A lacked the target geometry",
        )
        if method == "sft":
            with monkeypatch.context() as patch:
                mounted = Mock(spec=["file_sha256"])
                mounted.file_sha256 = Mock(return_value="0" * 64)
                patch.setattr(
                    runtime, "recorded_workflow_storage", Mock(return_value=mounted)
                )
                patch.setattr(
                    runtime, "dataset_replay_reader", AsyncMock(return_value=object())
                )
                implicit = {k: v for k, v in plan.items() if k != "baseline_run_id"}
                for request in (plan, implicit):
                    mounted.file_sha256.reset_mock()
                    with pytest.raises(ValueError, match="Fixed Init dataset changed"):
                        await call(
                            "set_preparation_plan",
                            request,
                            replace(ctx, preparation_revision=view.revision),
                        )
                    mounted.file_sha256.assert_called_once_with(
                        view.baseline.request.dataset_path
                    )
                assert store.get(owner).revision == view.revision
                assert store.get(owner).project_id is None
            inputs = plan["plan"]["tasks"][0]["inputs"]
            model = {
                "id": "base_model",
                "name": "Base",
                "model_registry_id": "other/base",
            }
            plan["plan"]["resources"].append(model)
            inputs.append({"name": "model", "resource_id": "base_model"})
            del model["model_registry_id"]
            with pytest.raises(ValueError, match="requires concrete inputs"):
                await call(
                    "set_preparation_plan",
                    plan,
                    replace(ctx, preparation_revision=view.revision),
                )
            model["model_registry_id"] = "other/base"
            plan["plan"]["resources"][0].update(
                id="eval_data", storage_path=args["dataset_path"]
            )
            inputs[0]["resource_id"] = "eval_data"
            plan["plan"]["resources"].append(
                {
                    "id": "source_batch",
                    "name": "Training images",
                    "storage_path": "/workspace/training/images",
                }
            )
            inputs.append({"name": "training_source", "resource_id": "source_batch"})
        if method == "rubric_rl":
            current = store.get(owner)
            assert runtime.versions is not None
            assert ctx.x_cluster is not None
            frozen = runtime.versions.snapshots.save(
                SnapshotSource(text="frozen", filename="reward.py"),
                "/rewards/frozen",
                ctx,
            )
            manifest = json.dumps(
                {
                    "calibration": [
                        {"case_id": "A", "predictions_sha256": digest, "score": 0.75}
                    ]
                }
            ).encode()
            storage[frozen.storage_ref + "/manifest.json"] = manifest
            reward = RewardBundle(
                approval_id="approved",
                manifest_digest=hashlib.sha256(manifest).hexdigest(),
                snapshot=frozen,
                cluster=ctx.x_cluster,
            )
            current = store.save(
                owner,
                current.model_copy(update={"approved_reward": reward}),
                current.revision,
            )
            plan["reward_approval_id"] = reward.approval_id
            with pytest.raises(ValueError, match="user-approved Reward bundle"):
                await call(
                    "set_preparation_plan",
                    {**plan, "reward_approval_id": "stale-approval"},
                    replace(ctx, preparation_revision=current.revision),
                )
            # A short-lived score can fail before the first monitor observation.
            validated.update(name=evaluation_name(score_id))
            accepted.update(validated)
            for kind in ("operation.started", "operation.completed"):
                runtime._store(scope).append(
                    ProductEvent(
                        conversation_id=scope,
                        type=kind,
                        payload={
                            "operation_id": "validate-score",
                            "name": "validate_workflow_dsl",
                            "details": {
                                "valid": True,
                                "workflow_id": validated["id"],
                                "raw_response": {"data": {"workflow": validated}},
                            },
                        },
                    )
                )
            receipt["score"] = {"task_id": "failed-score", "run_id": score_id}
            storage[receipt_path] = json.dumps(receipt).encode()
            platform_status = "Failed"
            failed = await runtime.get_preparation(scope, ctx)
            assert failed.baseline and failed.baseline.scoring
            assert failed.baseline.scoring.status == "failed"
            assert failed.baseline.scoring.task_id == "failed-score"
            assert any(
                t.task_id == "failed-score" and t.status == "failed"
                for t in runtime._store(scope).load_snapshot().external_tasks
            )
            platform_status = "Succeeded"
            receipt["score"] = {"task_id": "task-124", "run_id": score_id}
            storage[receipt_path] = json.dumps(receipt).encode()
            callback("task-124")
            folder = out + "/scores/" + score_id
            storage[folder + "/batch_result.json"] = json.dumps(
                {
                    "run_id": score_id,
                    "reward_manifest_sha256": reward.manifest_digest,
                    "steps": [
                        {
                            "step": 0,
                            "role": "baseline",
                            "metrics": {
                                "completed_scores": 1,
                                "request_count": 0,
                                "source_sha256": digest,
                            },
                        }
                    ],
                }
            ).encode()
            storage[folder + "/steps/0/predictions.jsonl"] = json.dumps(
                {
                    "id": "A",
                    "prediction": "real output in fixture",
                    "overall_score": 0.75,
                }
            ).encode()
            prediction_file = folder + "/steps/0/predictions.jsonl"
            approved = storage[prediction_file]
            storage[prediction_file] = approved.replace(b"0.75", b"0.5")
            rescored = await runtime.get_preparation(scope, ctx)
            assert rescored.baseline and rescored.baseline.scoring
            assert rescored.baseline.scoring.status == "completed"
            assert rescored.baseline.scoring.mean_overall_score == 0.5
            (diff,) = rescored.baseline.scoring.differences
            assert (diff.case_id, diff.reviewed, diff.observed) == ("A", 0.75, 0.5)
            storage[prediction_file] = approved
            await runtime.close()
            runtime = restart()
            view = await runtime.get_preparation(scope, ctx)
            assert view.baseline is not None and view.baseline.scoring is not None
            assert view.baseline.scoring.status == "completed"
            saved = store.get(owner)
            assert saved.planning_evidence() == view.baseline.scoring
            assert (
                saved.model_copy(
                    update={
                        "baseline": view.baseline.model_copy(
                            update={"purpose": "evaluation_only"}
                        )
                    }
                ).planning_evidence()
                is None
            )
            assert (
                saved.model_copy(
                    update={
                        "approved_reward": reward.model_copy(
                            update={"manifest_digest": "0" * 64}
                        )
                    }
                ).planning_evidence()
                is None
            )
            await verify_continuation([score_id])
            result = {"revision": view.revision}
        result = await call(
            "set_preparation_plan",
            plan,
            replace(ctx, preparation_revision=result["revision"]),
        )
        saved = store.get(owner)
        assert saved.plan.constraints == ready_request.plan.constraints
        assert saved.entry_task.task.constraints == saved.plan.constraints
        project = store.activate(
            owner, result["revision"], "create", cluster=ctx.x_cluster
        )
        assert (
            project.baseline.task_id == "task-123"
            and project.baseline.predictions_sha256 == digest
        )
        assert store.project(owner) == project
        report = await runtime.baseline_report(scope, ctx, run_id)
        assert report.scored == bool(project.baseline.scoring)
        assert await runtime.can_settle_turn(scope, "old-init", ctx, "task-123")
        assert await runtime.can_settle_turn(
            scope,
            "old-evidence",
            ctx,
            f"preparation-evidence:{project.baseline.run_id}",
        )
        assert not await runtime.can_settle_turn(scope, "other", ctx, "another-init")
        assert product.load_snapshot().project is None
        assert runtime._uses_checkpoint_eval(product) == (method != "rubric_rl")
        sdk_context = await runtime.platform_sdk_context(scope, ctx)
        assert "PYROMIND_PREPARATION_CONVERSATION_ID" not in sdk_context
        if method == "rubric_rl":
            assert "PYROMIND_EVAL_SUBAGENT_ONLY" not in sdk_context
            assert "evaluation" in json.loads(sdk_context["PYROMIND_TASK_CONTEXTS"])
            with pytest.raises(PermissionError, match="frozen-reward-evaluation"):
                await runtime.configure_checkpoint_watch(
                    scope,
                    ctx,
                    CheckpointEvalWatch(
                        operation="watch",
                        training_run=f"{project.project_id}:train:1",
                        training_node="train",
                        directory="/workspace/train/checkpoints",
                        node_id="evaluation",
                        recipe="reviewed",
                        rubric="reviewed criteria",
                        sample_data="/workspace/samples.jsonl",
                        gpu_product="Test GPU",
                    ),
                )
        else:
            assert sdk_context["PYROMIND_EVAL_SUBAGENT_ONLY"] == "1"
            assert "evaluation" not in json.loads(sdk_context["PYROMIND_TASK_CONTEXTS"])
        assert studio.submissions == []
    finally:
        await runtime.close()


def _init_graph(inference_graph, output, run):
    path = "/workspace" + output
    graph = inference_graph
    graph["id"] = str(uuid4())
    graph["nodes"][1]["data"]["config"]["command"] = (
        f'python3 {path}/evaluate_inference.py --endpoint "$param" '
        f"--run-id {run} --model-reference /models/merged "
        f"--dataset-path /workspace/val.jsonl --output-dir {path} "
        f"--dataset-config {path}/dataset_config.json "
        f"--evaluation-config {path}/evaluation_config.json"
    )
    return graph


def _review_init_files(
    output: str,
    run: str,
    mode: str,
    *,
    data: bytes = b"",
    reasoning: str = "trace",
    drift: bool = False,
    response_parser: dict[str, str] | None = None,
):
    checksum = hashlib.sha256(data).hexdigest() if data else "a" * 64
    generation = (
        {"chat_template_kwargs": {"enable_thinking": True}, "require_reasoning": True}
        if data
        else {}
    )
    if response_parser:
        generation["response_parser"] = response_parser
    run_config = dict(
        run_id=run,
        dataset_config={"messages_field": "messages"},
        evaluation_config={
            "mode": mode,
            "task_prompt": "Inspect the sample",
            "baseline_dataset_sha256": checksum,
            "generation": generation,
        },
    )
    predictions = b'{"id":"A","prediction":"ok"}\n'
    if data:
        predictions = json.dumps(
            dict(id="A", prediction="ok", reasoning=reasoning)
        ).encode()
    digest = hashlib.sha256(predictions).hexdigest()
    files = {
        "evaluation_config.json": json.dumps(run_config["evaluation_config"]).encode(),
        "evaluation-definition.json": json.dumps(
            dict(
                **run_config,
                input_path="/val.jsonl",
                inference={"model_path": "/workspace/models/merged"},
            )
        ).encode(),
        "run_manifest.json": json.dumps(
            dict(
                **run_config,
                generation={} if drift else generation,
                dataset_sha256=checksum,
                model_reference="/models/merged",
            )
        ).encode(),
        "report.json": json.dumps(dict(status="succeeded", run_id=run)).encode(),
        "predictions.jsonl": predictions,
    }

    def read(path: str) -> bytes:
        if data and path == "/val.jsonl":
            return data
        if not path.startswith(output + "/"):
            raise EvaluationStorageMissingError(path)
        return files[path.removeprefix(output + "/")]

    storage = Mock(spec=EvaluationStorage)
    storage.read.side_effect = read
    return storage, digest


def _review_batch(root: Path, run: str, digest: str) -> JsonObject:
    prefix = "public_data/rubric_work"
    folder = root / prefix
    folder.mkdir(parents=True)
    html = b"<p>Sample A</p>"
    (folder / "a.html").write_bytes(html)
    case = {
        "case_id": "A",
        "overall_score": 1,
        "html_artifact": {
            "path": f"{prefix}/a.html",
            "sha256": hashlib.sha256(html).hexdigest(),
        },
        "criteria": [
            dict(
                id="value",
                label="Value",
                levels=["0", "1"],
                machine_level="1",
                reason="Match",
            )
        ],
    }
    raw = json.dumps(dict(baseline_run_id=run, predictions_sha256=digest, cases=[case]))
    (folder / "batch.json").write_text(raw)
    return {
        "batch_path": f"{prefix}/batch.json",
        "batch_sha256": hashlib.sha256(raw.encode()).hexdigest(),
    }


@pytest.mark.parametrize(
    "change",
    [
        None,
        "other_turn",
        "unsigned",
        "wrong_cluster",
        "duplicate",
        "wrong_graph",
        "pending",
        "other_mode",
        "wrong_predictions",
        "restarted",
        "archived_run",
    ],
)
async def test_review_recovers_only_verified_init_without_receipt(
    preparation_setup, inference_graph, change, tmp_path
):
    store, owner, policy = preparation_setup
    restarted_plan = change in {"restarted", "archived_run"}
    if restarted_plan:
        policy = _single_main_policy(policy)
    scope = owner.conversation_id
    context = RequestContext(
        user_id=owner.user_id, profile_id=owner.profile_id, x_cluster="test"
    )
    run = str(uuid4())
    output = f"/.pyromind-agent/{scope}/public_data/init/runs/{run}"
    graph = _init_graph(inference_graph, output, run)
    query = Mock(spec=ExternalTaskQueryPort)
    query.query.return_value = {
        "status": "Running" if change == "pending" else "Succeeded",
        "name": graph["name"],
    }
    archive = deepcopy(graph)
    archive["nodes"][1]["data"]["config"]["param"] = "resolved-studio-endpoint"
    if change == "wrong_graph":
        archive["edges"] = []
    accepted = AsyncMock(return_value=archive)
    mode = "agent_rubric" if change == "other_mode" else "baseline_predictions"
    storage, digest = _review_init_files(output, run, mode)
    root = tmp_path / "conversations"
    runtime = ConversationRuntime(
        root,
        FakeAdapter(),
        preparation_store=store,
        external_task_query=query,
        accepted_workflow_reader=accepted,
        evaluation_storage_factory=lambda _ctx: storage,
        versions=Versions(
            SQLiteVersionStore(tmp_path / "versions.db"),
            FileArtifactSnapshots(tmp_path / "artifacts"),
        ),
    )
    try:
        await runtime.create_conversation(
            SessionSpec(
                conversation_id=scope,
                user_id=owner.user_id,
                profile_id=owner.profile_id,
                workspace_root=str(root / scope),
                preparation_policy=policy.model_copy(
                    update={"baseline_required_for": ("measure",)}
                ),
                delegated_roles=() if restarted_plan else (DelegatedRole(name="eval"),),
                tool_allowlist=("review_reward_cases",),
            ),
            context,
        )
        product = runtime._store(scope)
        payload: JsonObject = {
            "operation_id": "validate",
            "name": "validate_workflow_dsl",
        }
        for kind in ("operation.started", "operation.completed"):
            if kind == "operation.completed":
                payload["details"] = {
                    "valid": True,
                    "workflow_id": graph["id"],
                    "raw_response": {"data": {"workflow": graph}},
                }
            product.append(
                ProductEvent(
                    conversation_id=scope,
                    run_id="other" if change == "other_turn" else "origin",
                    type=kind,
                    payload=payload,
                )
            )
        correlation = TaskCorrelation(
            conversation_id=scope,
            task_kind="evaluation",
            cluster="test",
            origin_run_id="origin",
        )
        if change != "unsigned":
            correlation = product.issue_task_correlation(correlation)
        task_ids = ["101", "102"] if change == "duplicate" else ["101"]
        if restarted_plan:
            archived_run = run if change == "archived_run" else str(uuid4())
            restarted = store.save(owner, _restarted_plan(archived_run), 0)
            environment = await runtime.platform_sdk_context(scope, context)
            assert json.loads(environment["PYROMIND_ARCHIVED_INIT"]) == (
                archived_init_receipt(restarted, "test")
            )
            task_ids = ["91", "92", "101"]
        for task_id in task_ids:
            runtime.register_external_task(
                scope,
                {
                    "task_id": task_id,
                    "run_id": "origin",
                    "status": "succeeded",
                    "x_cluster": "other" if change == "wrong_cluster" else "test",
                    "kind": "data_preparation",
                    "correlation": correlation.model_dump(mode="json"),
                },
            )
        assert (await runtime.get_preparation(scope, context)).baseline is None
        accepted.assert_not_awaited()
        ref = "0" * 64 if change == "wrong_predictions" else digest
        review = runtime.preparation_review(
            scope,
            "review_reward_cases",
            _review_batch(root / scope, run, ref),
            "review",
            context,
        )
        if change and change != "restarted":
            expected = (
                "reference this baseline"
                if change == "wrong_predictions"
                else "completed baseline"
            )
            with pytest.raises(ValueError, match=expected):
                await review
            assert store.get(owner).baseline is None
            return
        assert (await review).request
        state = store.get(owner)
        assert state.baseline and state.baseline.task_id == "101"
        assert state.baseline.predictions_sha256 == digest
        assert state.case_review and state.case_review.baseline_run_id == run
        storage.write.assert_not_called()
    finally:
        await runtime.close()


@pytest.mark.parametrize("change", [None, "name", "id", "nodes", "edges"])
def test_init_graph_matching_allows_custom_names_but_rejects_mismatch(change):
    original = {
        "id": "verified-id",
        "name": "Business baseline",
        "nodes": [{"id": "1", "data": {"nodeType": "VLLMInference", "config": {}}}],
        "edges": [],
    }
    accepted = deepcopy(original)
    if change == "name":
        accepted["name"] = "Renamed after validation"
    elif change == "id":
        accepted["id"] = "foreign-id"
    elif change == "nodes":
        accepted["nodes"][0]["data"]["config"] = {"model_path": "/foreign-model"}
    elif change == "edges":
        accepted["edges"] = [{"id": "edge", "source": "1", "target": "1"}]
    assert matches_validated_init(accepted, {original["id"]: original}) is (
        change is None
    )


@pytest.mark.parametrize(
    "change",
    [
        None,
        "partial",
        "empty_reasoning",
        "wrong_graph",
        "generation_drift",
        "old_attempt",
        "legacy_binding",
    ],
)
async def test_sft_iteration_init_requires_new_verified_studio_result(
    preparation_setup, inference_graph, change, tmp_path
):
    store, owner, _ = preparation_setup
    policy = ECHOMIND_PRODUCT_PROFILE.preparation_policy
    assert policy
    scope = owner.conversation_id
    context = RequestContext(
        user_id=owner.user_id, profile_id=owner.profile_id, x_cluster="test"
    )
    run = str(uuid4())
    output = f"/.pyromind-agent/{scope}/public_data/init/runs/{run}"
    graph = _init_graph(inference_graph, output, run)
    data = b'{"id":"A"}' + (b'\n{"id":"B"}' if change == "partial" else b"")
    storage, _ = _review_init_files(
        output,
        run,
        "baseline_predictions",
        data=data,
        reasoning=" " if change == "empty_reasoning" else "trace",
        drift=change == "generation_drift",
        response_parser={"tag": "analysis"} if change is None else None,
    )
    revision = _restarted_plan(str(uuid4())).plan_history[0]
    previous = revision.baseline
    assert previous
    previous = previous.model_copy(
        update={
            "scoring": None,
            "purpose": "training_plan",
            "predictions_sha256": "a" * 64,
            "request": previous.request.model_copy(
                update={"dataset_sha256": hashlib.sha256(data).hexdigest()}
            ),
        }
    )
    state = PreparationState.model_validate(
        dict(
            phase="ready",
            training_method="sft",
            baseline=previous,
            plan_history=[revision.model_copy(update={"baseline": previous})],
            entry_task=dict(
                role_id="main",
                request_id="rerun",
                stage_id="init",
                intent="execute",
                task=dict(name="Init", instruction="Rerun"),
            ),
            plan=dict(
                stages=[
                    dict(id="init", kind="init", name="Init"),
                    dict(id="train", kind="train", name="Train"),
                ],
                tasks=[
                    dict(
                        id="rerun",
                        kind="bench",
                        stage_id="init",
                        name="New baseline",
                        outputs=[dict(name="baseline_predictions", kind="evaluation")],
                    ),
                    dict(id="fit", kind="train_run", stage_id="train", name="Train"),
                ],
            ),
        )
    )
    runtime = ConversationRuntime(
        tmp_path,
        FakeAdapter(),
        preparation_store=store,
        accepted_workflow_reader=AsyncMock(
            return_value={**graph, "edges": []} if change == "wrong_graph" else graph
        ),
        evaluation_storage_factory=lambda _: storage,
    )
    try:
        await runtime.create_conversation(
            SessionSpec(
                conversation_id=scope,
                user_id=owner.user_id,
                profile_id=owner.profile_id,
                workspace_root=str(tmp_path / scope),
                preparation_policy=policy,
                tool_allowlist=("run_checkpoint_eval", "terminal", "sdk_query"),
                command_allowlist=("enqueue_task",),
            ),
            context,
        )
        saved = store.save(owner, state, 0)
        project = store.activate(owner, saved.revision, "start", cluster="test")
        product = runtime._store(scope)
        ledger = [
            {
                "id": "rerun",
                "stage_id": "init",
                "business_status": "blocked",
                "attempt": 1,
            }
        ]
        entry = next(plan_executions(project, ledger))
        if change == "legacy_binding":
            entry = entry.model_copy(
                update={
                    "state": "succeeded",
                    "preparation_run_id": previous.run_id,
                    "platform_task_id": previous.task_id,
                }
            )
            runtime._record_execution(product, entry)
            restored = await runtime.get_project(scope, context)
            assert restored and restored.sft_init_task_id is None
            assert restored.baseline == previous
            return
        runtime._record_execution(product, entry)
        for kind in ("operation.started", "operation.completed"):
            product.append(
                ProductEvent(
                    conversation_id=scope,
                    run_id="origin",
                    type=kind,
                    payload={
                        "operation_id": "validate",
                        "name": "validate_workflow_dsl",
                        "details": {
                            "valid": True,
                            "workflow_id": graph["id"],
                            "raw_response": {"data": {"workflow": graph}},
                        },
                    },
                )
            )
        env = await runtime.platform_sdk_context(scope, context)
        init, train = json.loads(env["PYROMIND_PROJECT_EXECUTIONS"])
        assert init["sft_init"]["validated_graphs"]
        if change is None:
            info = await runtime.platform_sdk_read_scope(
                scope, context, "sdk_query", "context", None
            )
            rows = info["executions"]
            assert isinstance(rows, list) and isinstance(rows[0], dict)
            assert rows[0]["requires_fresh_init"]
            assert rows[0]["project_task_out_id_args"] == dict(
                project_id=project.project_id,
                task_id="rerun",
                attempt=1,
                task_kind="evaluation",
            )
            with pytest.raises(ValueError, match="Runtime verifies SFT Init"):
                update_plan_task(
                    None,
                    project,
                    product.load_snapshot(),
                    PlanTaskUpdate(
                        task_id="rerun",
                        plan_sequence=project.plan_sequence,
                        business_status="completed",
                    ),
                )
        assert "evaluation" not in json.loads(env["PYROMIND_TASK_CONTEXTS"])
        assert (
            "evaluation" not in train["out_ids"]
            and "workflow_run" not in train["out_ids"]
        )
        correlation = product.resolve_task_correlation(init["out_ids"]["evaluation"])
        assert (
            correlation
            and correlation.execution
            and correlation.execution.task_id == "rerun"
        )
        if change == "old_attempt":
            ledger[0]["attempt"] = 2
            runtime._record_execution(product, next(plan_executions(project, ledger)))
        runtime.register_external_task(
            scope,
            dict(
                task_id="101",
                kind=correlation.external_task_kind,
                status="running",
                correlation=correlation.model_dump(mode="json"),
            ),
        )
        active = runtime._active[scope]
        active.handle = active.handle.model_copy(update={"has_dialogue_session": True})
        await runtime.deliver_external_task_status(
            scope, task_id="101", status="Succeeded", trusted_platform=True
        )
        if change is None:
            assert isinstance(active.adapter, FakeAdapter)
            (notice,) = [
                n
                for _, n, _ in active.adapter.external_task_notifications
                if n.task_id == "101" and n.trigger_turn
            ]
            assert notice.stage_kind == "init"
            instruction = json.loads(notice.hidden_text)["reporting_instruction"]
            assert "Verify the Init receipt" in instruction
            assert "handoff_to_main" in instruction
            assert "set_iteration_plan" not in instruction
        env = await runtime.platform_sdk_context(scope, context)
        init, train = json.loads(env["PYROMIND_PROJECT_EXECUTIONS"])
        if change == "old_attempt":
            assert init["attempt"] == 2 and "evaluation" in init["out_ids"]
        else:
            assert "evaluation" not in init["out_ids"]
        current = store.project(owner)
        assert (
            current
            and current.baseline
            and current.plan_sequence == project.plan_sequence
        )
        if change:
            assert current.baseline == previous
            assert "workflow_run" not in train["out_ids"]
            if change == "empty_reasoning":
                update_plan_task(
                    None,
                    current,
                    product.load_snapshot(),
                    PlanTaskUpdate(
                        task_id="rerun",
                        plan_sequence=project.plan_sequence,
                        attempt=2,
                        business_status="in_progress",
                    ),
                )
            return
        assert (
            current.baseline.task_id == "101"
            and current.baseline.evaluation_config_sha256
        )
        watch = json.loads(baseline_watch_samples(current.baseline, storage))
        assert watch["generation"]["response_parser"] == {"tag": "analysis"}
        unsigned = current.baseline.model_copy(
            update={"evaluation_config_sha256": None}
        )
        with pytest.raises(ValueError, match="verified Init"):
            baseline_watch_samples(unsigned, storage)
        assert "workflow_run" in train["out_ids"]
        attempt = runtime._plan_attempt(product.load_snapshot(), current, "rerun")
        assert (
            attempt
            and attempt.state == "succeeded"
            and attempt.preparation_run_id == run
            and attempt.execution_outputs.get("baseline_predictions")
            == f"/workspace{output}/predictions.jsonl"
        )
    finally:
        await runtime.close()


@pytest.fixture
async def signed_init_callback(preparation_setup, tmp_path, request):
    database, owner, policy = preparation_setup
    if getattr(request, "param", None):
        owner = owner.model_copy(update={"profile_id": request.param})
        database.initialize(owner)
    scope = owner.conversation_id
    context = RequestContext(
        user_id=owner.user_id, profile_id=owner.profile_id, x_cluster="test"
    )
    run = str(uuid4())
    output = f"/agent-runs/{scope}/baseline/{run}"
    storage, digest = _review_init_files(output, run, "baseline_predictions")
    read = storage.read.side_effect
    receipt = dict(
        task_id="4390",
        run_id=run,
        source_path="/workspace/val.jsonl",
        purpose="training_plan",
    )

    def read_with_receipt(path):
        if path == f"/agent-runs/{scope}/prepare-init.json":
            return json.dumps(receipt).encode()
        if path == f"{output}/evaluation-definition.json":
            definition = json.loads(read(path))
            return json.dumps(
                {**definition, "report_reference_field": "answer"}
            ).encode()
        return read(path)

    storage.read.side_effect = read_with_receipt
    studio = AsyncMock(spec=ExternalTaskQueryPort)
    studio.query.return_value = {"status": "Succeeded"}
    adapter = FakeAdapter()
    runtime = ConversationRuntime(
        tmp_path / "conversations",
        adapter,
        preparation_store=database,
        external_task_query=studio,
        evaluation_storage_factory=lambda _: storage,
    )
    try:
        await runtime.create_conversation(
            SessionSpec(
                conversation_id=scope,
                user_id=owner.user_id,
                profile_id=owner.profile_id,
                workspace_root=str(tmp_path / "conversations" / scope),
                preparation_policy=_single_main_policy(policy).model_copy(
                    update={"baseline_required_for": ("measure",)}
                ),
                development_tool_allowlist=("set_iteration_plan",),
                command_allowlist=("enqueue_task",),
            ),
            context,
        )
        product = runtime._store(scope)

        async def deliver(status="Succeeded", kind="evaluation", *, task_id="4390"):
            address = product.issue_task_correlation(
                TaskCorrelation(
                    conversation_id=scope,
                    cluster="test",
                    task_kind=kind,
                    origin_run_id="init-turn",
                )
            )
            await runtime.deliver_external_task_status(
                scope,
                task_id=task_id,
                status=status,
                correlation=address,
                trusted_platform=True,
            )

        yield runtime, owner, adapter, deliver, receipt, digest
    finally:
        await runtime.close()


@pytest.mark.parametrize("signed_init_callback", ["echomind"], indirect=True)
@pytest.mark.parametrize(
    "mode",
    [
        "live",
        "failed_first",
        "callback_first",
        "suspended",
        "changed_during_notify",
        "blocked_notify",
        "failed_registry",
        "registry_changed",
        "changed",
        "owner",
        "cluster",
        "name",
        "graph",
        "other_run",
        "signed",
        "auto",
        "not_saved",
        "untracked",
    ],
)
async def test_recovered_init_finishes_only_the_verified_wait(
    signed_init_callback, inference_graph, monkeypatch, tmp_path, mode
):
    runtime, owner, adapter, deliver, receipt, _ = signed_init_callback
    scope = owner.conversation_id
    active = runtime._active[scope]
    context = active.context
    product = runtime._store(scope)
    product.save_x_cluster("test")
    registry = WorkflowExternalTaskRegistry(tmp_path / "registry")
    monkeypatch.setattr(runtime, "_external_tasks", registry)
    task_id = receipt["task_id"]
    run = str(uuid4()) if mode == "other_run" else receipt["run_id"]
    output = f"/agent-runs/{scope}/baseline/{run}"
    graph = _init_graph(inference_graph, output, run)
    reader = AsyncMock(return_value=graph)
    monkeypatch.setattr(runtime, "_accepted_workflow_reader", reader)
    query = runtime._external_task_query.query
    query.return_value = {"name": graph["name"], "status": "Running"}

    def record(kind, **payload):
        product.append(
            ProductEvent(
                conversation_id=scope, run_id="init-turn", type=kind, payload=payload
            )
        )

    record("status.changed", status="running")
    validation = dict(operation_id="validation", name="validate_workflow_dsl")
    record("operation.started", **validation)
    record(
        "operation.completed",
        **validation,
        details={
            "valid": True,
            "workflow_id": graph["id"],
            "raw_response": {"data": {"workflow": graph}},
        },
    )
    if mode != "untracked":
        storage = runtime._evaluation_storage_factory(context)
        read = storage.read.side_effect

        def missing_report(path):
            if path.endswith("/report.json"):
                raise EvaluationStorageMissingError(path)
            return read(path)

        with monkeypatch.context() as patch:
            patch.setattr(storage.read, "side_effect", missing_report)
            assert (await runtime.get_preparation(scope, context)).baseline is None
        (initial,) = product.load_snapshot().external_tasks
        assert initial.status == "running" and not initial.resume_auto_run
        assert initial.run_id == "init-turn"
    record("status.changed", status="idle")
    if mode == "name":
        record("external_task.updated", task_id=task_id, workflow_name="different")
    if mode == "auto":
        record("external_task.updated", task_id=task_id, resume_auto_run=True)
    if mode == "signed":
        address = product.issue_task_correlation(
            TaskCorrelation(
                conversation_id=scope,
                cluster="test",
                task_kind="evaluation",
                origin_run_id="init-turn",
            )
        )
        record(
            "external_task.updated",
            task_id=task_id,
            correlation=address.model_dump(mode="json"),
        )
    if mode == "graph":
        reader.return_value = {**graph, "edges": []}
    if mode == "not_saved":
        monkeypatch.setattr(
            runtime._preparations.store, "save", Mock(side_effect=ValueError)
        )
    if mode == "suspended":
        record("execution.policy.updated", automatic_turns_suspended=True)
    if mode == "failed_registry":
        monkeypatch.setattr(registry, "update_status", Mock(side_effect=OSError))
    if mode in {"changed_during_notify", "blocked_notify"}:
        notify = adapter.notify_external_task

        async def notify_and_rebind(*args):
            if mode == "blocked_notify":
                if not args[1].trigger_turn:
                    await asyncio.Event().wait()
                return await notify(*args)
            result = await notify(*args)
            record(
                "external_task.updated", task_id=task_id, status="succeeded", attempt=2
            )
            return result

        monkeypatch.setattr(adapter, "notify_external_task", notify_and_rebind)

    async def finish_query(*args):
        if mode == "changed":
            record("external_task.updated", task_id=task_id, attempt=2)
        if mode == "owner":
            monkeypatch.setattr(registry, "owner", lambda _: "someone-else")
        if mode == "cluster":
            product.save_x_cluster("other")
        if mode == "failed_first":
            record("external_task.completed", task_id=task_id, status="failed")
        if mode == "registry_changed":
            registry.update_status(scope, task_id, "failed")
        if mode == "callback_first":
            query.side_effect = None
            query.return_value = {"name": graph["name"], "status": "Succeeded"}
            await runtime.deliver_external_task_status(
                scope, task_id=task_id, status="succeeded", trusted_platform=True
            )
        return {"name": graph["name"], "status": "Succeeded"}

    query.side_effect = finish_query
    reconcile = AsyncMock(wraps=runtime.reconcile_versions)
    monkeypatch.setattr(runtime, "reconcile_versions", reconcile)
    async with asyncio.timeout(5), active.notification_resume_lock:
        view = await runtime.get_preparation(scope, context)
        if mode in {"graph", "not_saved"}:
            assert view.baseline is None
        else:
            assert view.baseline and view.baseline.status == "completed"
        tasks = product.load_snapshot().external_tasks
        if mode == "untracked":
            assert not tasks
            return
        (task,) = tasks
        if mode not in {
            "live",
            "callback_first",
            "suspended",
            "changed_during_notify",
            "blocked_notify",
            "failed_registry",
        }:
            assert task.status == ("failed" if mode == "failed_first" else "running")
            assert not adapter.external_task_notifications
            assert not any(
                e.event_id == f"external-task:{task_id}:terminal"
                for e in product.replay()
            )
            return
        assert task.status == "succeeded"
        assert not task.resume_pending and not task.resume_auto_run
        resolved = registry.resolve(scope, task_id)
        if mode != "failed_registry":
            assert resolved and resolved["status"] == "succeeded"
        if mode == "suspended":
            await runtime._resume_notifications(active, product)
            assert not adapter.external_task_notifications
            return
        if mode == "changed_during_notify":
            assert task.attempt == 2
        if mode != "callback_first":
            assert query.await_count == 2
            reconcile.assert_not_awaited()
        await runtime._resume_notifications(active, product)
        await runtime.deliver_external_task_status(
            scope, task_id=task_id, status="succeeded", trusted_platform=True
        )
        if mode == "live":
            await deliver(kind="workflow_run")
        await runtime.get_preparation(scope, context)
        await runtime._resume_notifications(active, product)
    assert [
        (n.task_id, n.trigger_turn) for _, n, _ in adapter.external_task_notifications
    ] == ([] if mode == "blocked_notify" else [(task_id, False)]) + [
        (f"preparation-evidence:{run}", True)
    ]
    assert (
        len([e for e in product.replay() if e.type == "external_task.completed"]) == 1
    )
    assert not any(":continuation:" in e.event_id for e in product.replay())


@pytest.mark.parametrize(
    "mode", ["live", "suspended", "during_read", "declined", "changed"]
)
async def test_signed_init_dispatches_only_verified_evidence(
    signed_init_callback, mode, monkeypatch
):
    runtime, owner, adapter, deliver, receipt, digest = signed_init_callback
    scope = owner.conversation_id
    product = runtime._store(scope)
    active = runtime._active[scope]

    def suspend(value):
        product.append(
            ProductEvent(
                conversation_id=scope,
                type="execution.policy.updated",
                payload={"automatic_turns_suspended": value},
            )
        )

    async with active.notification_resume_lock:
        if mode == "suspended":
            suspend(True)
        await deliver()
        await deliver()
        if mode == "suspended":
            await runtime._resume_notifications(active, product)
            assert product.load_snapshot().external_tasks[0].resume_pending
            assert not adapter.external_task_notifications
            suspend(False)
        if mode == "during_read":
            refresh = runtime.get_preparation

            async def pause_on_read(*args):
                suspend(True)
                return await refresh(*args)

            with monkeypatch.context() as patch:
                patch.setattr(runtime, "get_preparation", pause_on_read)
                await runtime._resume_notifications(active, product)
            assert product.load_snapshot().external_tasks[0].resume_pending
            assert not adapter.external_task_notifications
            suspend(False)
        if mode == "declined":
            with monkeypatch.context() as patch:
                patch.setattr(
                    adapter,
                    "notify_external_task",
                    AsyncMock(return_value={"accepted": False}),
                )
                await runtime._resume_notifications(active, product)
                assert product.load_snapshot().external_tasks[0].resume_pending
        if mode == "changed":
            product.append(
                ProductEvent(
                    conversation_id=scope,
                    type="status.changed",
                    run_id="later-user-turn",
                    payload={"status": "running"},
                )
            )
        await runtime._resume_notifications(active, product)
        if mode == "changed":
            assert not any(
                n.trigger_turn for _, n, _ in adapter.external_task_notifications
            )
            product.append(
                ProductEvent(
                    conversation_id=scope,
                    type="status.changed",
                    run_id="later-user-turn",
                    payload={"status": "idle"},
                )
            )
        await runtime._resume_notifications(active, product)
        await runtime.get_preparation(scope, active.context)
        await runtime._resume_notifications(active, product)
    notifications = [n for _, n, _ in adapter.external_task_notifications]
    assert [(n.task_id, n.trigger_turn) for n in notifications] == [
        ("4390", False),
        (f"preparation-evidence:{receipt['run_id']}", True),
    ]
    assert digest in notifications[-1].hidden_text
    assert "Respect the latest user constraints" in notifications[-1].hidden_text
    assert "handoff_to_main" in notifications[-1].hidden_text
    instruction, data = notifications[-1].hidden_text.rsplit("\n", 1)
    evidence = json.loads(data)
    policy = product.preparation_policy()
    assert policy is not None
    assert "stage_task_kinds is a read-only catalog" in instruction
    assert evidence["stage_task_kinds"] == {
        node.id: [task.id for task in node.tasks] for node in policy.workflow_nodes
    }
    assert evidence["report_reference_field"] == "answer"
    assert "answer" not in evidence["input_columns"].values()
    assert "reference is null" in instruction
    assert "absolute init_files paths" in instruction
    assert evidence["init_files"]["predictions"] == (
        f"/workspace/agent-runs/{scope}/baseline/{receipt['run_id']}/predictions.jsonl"
    )
    assert "save it" not in notifications[-1].hidden_text
    assert not product.load_snapshot().external_tasks[0].resume_pending
    assert not product.load_snapshot().experiment_queue
    assert not any(":continuation:" in e.event_id for e in product.replay())


async def test_signed_score_resumes_without_a_runtime_chat_notice(
    signed_init_callback, preparation_setup
):
    runtime, owner, adapter, deliver, _, _ = signed_init_callback
    database, _, _ = preparation_setup
    scope = owner.conversation_id
    product = runtime._store(scope)
    active = runtime._active[scope]
    async with active.notification_resume_lock:
        await deliver()
        await runtime._resume_notifications(active, product)
        state = database.get(owner)
        baseline = state.baseline
        assert baseline and baseline.task_id == "4390"
        # A preparation refresh can persist a verified score before its callback.
        reward = RewardBundle(
            approval_id="approved",
            manifest_digest="b" * 64,
            snapshot=SnapshotResult(storage_ref="/rewards/frozen"),
            cluster=baseline.cluster,
        )
        score = BaselineScore(
            task_id="4391",
            run_id=str(uuid4()),
            status="completed",
            output_dir=baseline.output_dir + "/scores",
            reward_directory=reward.snapshot.storage_ref,
            reward_manifest_sha256=reward.manifest_digest,
        )
        database.save(
            owner,
            state.model_copy(
                update={
                    "approved_reward": reward,
                    "baseline": baseline.model_copy(update={"scoring": score}),
                }
            ),
            state.revision,
        )
        await deliver(task_id="4391")
        await runtime._resume_notifications(active, product)
    notifications = [n for _, n, _ in adapter.external_task_notifications]
    assert [(n.task_id, n.trigger_turn) for n in notifications[-2:]] == [
        ("4391", False),
        (f"preparation-evidence:{score.run_id}", True),
    ]
    assert not any(":continuation:" in e.event_id for e in product.replay())


@pytest.mark.parametrize("mode", ["baseline", "legacy", "dataset", "failed"])
async def test_iteration_baseline_handoff_before_plan_submission(
    signed_init_callback, mode
):
    runtime, owner, adapter, deliver, receipt, _ = signed_init_callback
    product = runtime._store(owner.conversation_id)
    product.activate_development_policy()
    active = runtime._active[owner.conversation_id]
    active.handle = active.handle.model_copy(
        update={"has_dialogue_session": mode != "legacy"}
    )
    # A new iteration baseline has no plan task or Prepare receipt.
    receipt.clear()
    async with active.notification_resume_lock:
        await deliver(
            status="failed" if mode == "failed" else "succeeded",
            kind="data_preparation" if mode == "dataset" else "evaluation",
        )
        await runtime._resume_notifications(active, product)
    ((_, notice, _),) = adapter.external_task_notifications
    assert notice.trigger_turn and notice.stage_kind is None
    instruction = json.loads(notice.hidden_text)["reporting_instruction"]
    assert ("handoff_to_main" in instruction) == (mode == "baseline")
    assert ("[[echomind:reply]]" in instruction) == (mode != "baseline")
    assert "set_iteration_plan" not in instruction


@pytest.mark.parametrize(
    "mode", ["dataset", "missing", "report", "failed", "stopped", "timeout"]
)
async def test_signed_init_keeps_unrelated_or_unverified_callback(
    signed_init_callback, mode, monkeypatch
):
    runtime, owner, adapter, deliver, receipt, _ = signed_init_callback
    scope = owner.conversation_id
    product = runtime._store(scope)
    active = runtime._active[scope]
    if mode == "timeout":
        monkeypatch.setattr(
            runtime, "get_preparation", AsyncMock(side_effect=TimeoutError)
        )
    if mode == "missing":
        receipt.clear()
    if mode == "report":
        receipt["purpose"] = "evaluation_only"
    async with active.notification_resume_lock:
        await deliver(
            status=mode if mode in {"failed", "stopped"} else "Succeeded",
            kind="data_preparation" if mode == "dataset" else "evaluation",
        )
        await runtime._resume_notifications(active, product)
    assert [
        (n.task_id, n.trigger_turn) for _, n, _ in adapter.external_task_notifications
    ] == [("4390", True)]
    assert not product.load_snapshot().experiment_queue


@pytest.mark.parametrize("released", [False, True])
async def test_signed_init_callback_wakes_once_without_an_overview_read(
    signed_init_callback, released
):
    runtime, owner, adapter, deliver, receipt, _ = signed_init_callback
    scope = owner.conversation_id
    context = runtime._active[scope].context
    if released:
        assert await runtime._release(scope, reason="test")
    await deliver()
    await deliver()
    if released:
        assert not adapter.external_task_notifications
        await runtime._ensure_active(scope, context)
    async with asyncio.timeout(5):
        while len(adapter.external_task_notifications) < 2:
            await asyncio.sleep(0.01)
    active = runtime._active[scope]
    async with active.notification_resume_lock:
        await runtime._resume_notifications(active, runtime._store(scope))
    assert [
        n.task_id for _, n, _ in adapter.external_task_notifications if n.trigger_turn
    ] == [f"preparation-evidence:{receipt['run_id']}"]


def test_parallel_evidence_is_opt_in_ordered_and_propagates_failures():
    from threading import Barrier

    from pyromind_runtime.application.preparation_baseline import _read_evidence

    gate = Barrier(3, timeout=4)
    calls = []

    class Reader:
        parallel_evaluation_io = False

        def read(self, path: str) -> bytes:
            calls.append(path)
            if self.parallel_evaluation_io:
                gate.wait()
            if path == "missing":
                raise FileNotFoundError(path)
            return path.encode()

    reader = Reader()
    assert _read_evidence(reader, "b", "a") == [b"b", b"a"]
    assert calls == ["b", "a"]
    reader.parallel_evaluation_io = True
    assert _read_evidence(reader, "c", "b", "a") == [b"c", b"b", b"a"]
    with pytest.raises(FileNotFoundError, match="missing"):
        _read_evidence(reader, "c", "missing", "a")


def test_baseline_timing_is_scoped_and_includes_platform_wait():
    task = ExternalTaskState(
        task_id="4887",
        x_cluster="same",
        kind="workflow_run",
        status="succeeded",
        submitted_at="2027-01-01T01:26:55.669892+08:00",
        updated_at="2026-12-31T17:30:04.840647Z",
    )
    result = baseline_timing((task,), "4887", "same")
    timing = result["baseline_timing"]
    assert isinstance(timing, dict) and timing["submission_to_observation_ms"] == 189171
    assert not baseline_timing((task, task), "4887", "same")
    for changes in (
        {"task_id": "other"},
        {"status": "running"},
        {"x_cluster": "other"},
        {"kind": "workflow_debug"},
        {"submitted_at": "missing"},
        {"updated_at": "2026-12-31T17:30:04"},
        {"updated_at": "2026-12-31T16:00:00Z"},
    ):
        assert not baseline_timing((task.model_copy(update=changes),), "4887", "same")


def test_prediction_only_label_source_is_explicit_without_exposing_labels():
    assert not _init_label_source(None)
    source = _init_label_source("answer")
    assert source["report_reference_field"] == "answer"
    note = source["init_label_source"]
    assert isinstance(note, str)
    assert "reference=null" in note and "row['sample']" in note
    assert "by ID" in note and "absolute /workspace/" in note
