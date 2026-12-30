import asyncio
import json
from dataclasses import replace
from datetime import UTC, datetime

import httpx
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from harness_adapter.pi_adapter import PiAdapter
from pyromind_agent_server.api.echomind_chat import router
from pyromind_runtime.application.conversation_runtime import ConversationRuntime
from pyromind_runtime.application.preparation import Preparations
from pyromind_runtime.application.versions import Versions
from pyromind_runtime.domain.commands import (
    CreateProjectCommand,
    EnqueueTaskCommand,
    ReviewPreparationCommand,
    UserMessageCommand,
)
from pyromind_runtime.domain.content import TextContent
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.echomind_chat import (
    CHAT_PREFIX,
    CHAT_PROFILE,
    CHAT_TOOLS,
    ENQUEUE,
    GET_STATUS,
    MANAGER_PROFILE,
    READ_REPORT,
)
from pyromind_runtime.domain.errors import ProductRuntimeError
from pyromind_runtime.domain.events import ProductEvent
from pyromind_runtime.domain.experiment_execution import ExperimentExecutionView
from pyromind_runtime.domain.snapshot import TimelineMessage
from pyromind_runtime.domain.stage_analysis import StageAnalysisJob
from pyromind_runtime.domain.versions import (
    SaveVersion,
    SnapshotSource,
    VersionParent,
    VersionToolRequest,
)
from pyromind_runtime.infrastructure.file_artifact_snapshots import (
    FileArtifactSnapshots,
)
from pyromind_runtime.infrastructure.sqlite_version_store import SQLiteVersionStore
from pyromind_runtime.ports.harness import DelegatedRole, SessionSpec

from .fake_adapter import FakeAdapter
from .test_native_preparation import stream
from .test_preparation import (
    preparation_setup as preparation_setup,
    ready_request as ready_request,
)
from .test_product_api import _app


@pytest.fixture
async def summary_manager(tmp_path):
    runtime = ConversationRuntime(tmp_path, FakeAdapter())
    context = RequestContext(user_id="42", profile_id=MANAGER_PROFILE, x_cluster="east")
    try:
        for cid in ("one", "two"):
            await runtime.create_conversation(
                SessionSpec(
                    conversation_id=cid,
                    user_id=context.user_id,
                    workspace_root=str(tmp_path / cid),
                    profile_id=MANAGER_PROFILE,
                ),
                context,
            )
        yield runtime, context
    finally:
        await runtime.close()


async def test_manager_summary_reads_share_only_matching_inflight_requests(
    summary_manager, monkeypatch
):
    runtime, context = summary_manager
    entered, joined, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    scans = []

    class ObservedReads(dict):
        def get(self, key, default=None):
            if key in self:
                joined.set()
            return super().get(key, default)

    async def listing(ctx, stores, owners):
        scans.append((ctx.x_cluster, tuple(s.conversation_dir.name for s in stores)))
        if len(scans) == 1:
            entered.set()
            await release.wait()
        return ()

    monkeypatch.setattr(runtime, "_summary_reads", ObservedReads())
    monkeypatch.setattr(runtime, "_load_listed_snapshots", listing)
    read = runtime.list_summaries
    async with asyncio.timeout(5):
        first = asyncio.create_task(read(context))
        await entered.wait()
        shared = asyncio.create_task(read(context))
        await joined.wait()
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert not shared.done()
        assert await read(replace(context, user_id="other")) == ()
        assert await read(context, conversation_ids=()) == ()
        await read(replace(context, x_cluster="west"))
        await read(context, conversation_ids=("one",))
        release.set()
        assert await shared == ()
        assert not runtime._summary_reads
        await read(context)
        assert len(scans) == 4
        assert scans[0] == scans[-1]
        assert scans[1][0] == "west"
        assert scans[2] == ("east", ("one",))


async def test_manager_summary_reauthorizes_after_archive_during_scan(
    summary_manager, monkeypatch
):
    runtime, context = summary_manager
    entered, release = asyncio.Event(), asyncio.Event()
    load = runtime._load_listed_snapshots

    async def listing(ctx, stores, owners):
        result = await load(ctx, stores, owners)
        if len(result) == 2:
            entered.set()
            await release.wait()
        return result

    monkeypatch.setattr(runtime, "_load_listed_snapshots", listing)

    async def read():
        return await runtime.list_summaries(context, conversation_ids=("one", "two"))

    async with asyncio.timeout(5):
        first = asyncio.create_task(read())
        await entered.wait()
        try:
            await runtime.delete_echomind_conversation("one", context)
            assert [row.conversation_id for row in await read()] == ["two"]
            monkeypatch.setattr(
                runtime._storage_cleanup_store,
                "unfinished_for",
                lambda *_: [("one", "east", "pending")],
            )
            rows = {row.conversation_id: row for row in await read()}
            assert rows["one"].cleanup_pending
            assert not rows["two"].cleanup_pending
        finally:
            release.set()
            await first


async def test_manager_summary_failure_is_not_reused(summary_manager, monkeypatch):
    runtime, context = summary_manager
    attempts = 0

    async def listing(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise OSError("unavailable")
        return ()

    monkeypatch.setattr(runtime, "_load_listed_snapshots", listing)
    with pytest.raises(OSError, match="unavailable"):
        await runtime.list_summaries(context)
    assert await runtime.list_summaries(context) == ()
    assert attempts == 2
    assert not runtime._summary_reads


async def test_shutdown_cancels_pending_summary_read(summary_manager, monkeypatch):
    runtime, context = summary_manager
    entered = asyncio.Event()

    async def listing(*args, **kwargs):
        entered.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(runtime, "_load_listed_snapshots", listing)
    task = asyncio.create_task(runtime.list_summaries(context))
    await entered.wait()
    await runtime.close()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not runtime._summary_reads


async def test_manager_summaries_rank_newer_saved_chat_activity(tmp_path):
    runtime = ConversationRuntime(tmp_path, FakeAdapter())
    context = RequestContext(user_id="42", profile_id=MANAGER_PROFILE)
    try:
        for manager_id in ("chat-first", "main-first"):
            await runtime.create_conversation(
                SessionSpec(
                    conversation_id=manager_id,
                    user_id=context.user_id,
                    workspace_root=str(tmp_path / manager_id),
                    profile_id=MANAGER_PROFILE,
                ),
                context,
            )
        chat_id = f"{CHAT_PREFIX}chat-first"
        await runtime.create_conversation(
            SessionSpec(
                conversation_id=chat_id,
                user_id=context.user_id,
                workspace_root=str(tmp_path / chat_id),
                profile_id=CHAT_PROFILE,
            ),
            replace(context, profile_id=CHAT_PROFILE),
        )
        main_time = datetime(2090, 1, 1, tzinfo=UTC)
        chat_time = datetime(2090, 1, 2, tzinfo=UTC)
        recovery_time = datetime(2090, 1, 3, tzinfo=UTC)
        for conversation_id, at in (
            ("main-first", main_time),
            (chat_id, chat_time),
        ):
            runtime._store(conversation_id).append(
                ProductEvent(
                    conversation_id=conversation_id,
                    occurred_at=at,
                    type="message.completed",
                    payload={
                        "message_id": "last-message",
                        "role": "user",
                        "content": [{"type": "text", "text": "Latest chat message"}],
                    },
                )
            )
        main_store = runtime._store("main-first")
        main_store.append(
            ProductEvent(
                conversation_id="main-first",
                occurred_at=recovery_time,
                type="status.changed",
                payload={"status": "idle"},
            )
        )
        main_store.append(
            ProductEvent(
                conversation_id="main-first",
                occurred_at=recovery_time,
                type="message.completed",
                payload={"message_id": "empty-tool-turn", "role": "assistant"},
            )
        )
        assert (
            await runtime.get_snapshot("main-first", context)
        ).last_message_at == main_time
        saved_chat = await runtime.get_snapshot(
            chat_id, replace(context, profile_id=CHAT_PROFILE)
        )
        assert saved_chat.last_message_at == chat_time

        summaries = await runtime.list_summaries(context)
        assert [(item.conversation_id, item.last_message_at) for item in summaries] == [
            ("chat-first", chat_time),
            ("main-first", main_time),
        ]
        assert summaries[1].updated_at == recovery_time
        assert await runtime.echomind_chat.saved_activity("chat-first", "other") == (
            None,
            None,
        )
    finally:
        await runtime.close()


@pytest.mark.parametrize("open_first", [True, False])
async def test_bound_report_delivery_stays_in_main_agent(
    tmp_path, open_first, preparation_setup, monkeypatch, completion_review_response
):
    preparation, owner, policy = preparation_setup
    snapshots = FileArtifactSnapshots(tmp_path / "storage")
    versions = Versions(SQLiteVersionStore(tmp_path / "versions.db"), snapshots)
    requests = []
    reply = (
        "**训练结果**\n\n本轮训练已完成。\n\n**交付物**\n\n"
        "- [训练报告 JSON](#echomind-report=v2)"
    )

    async def main_model(request):
        payload = await request.json()
        if (review := completion_review_response(payload)) is not None:
            return review
        requests.append(payload)
        chunks = [
            dict(
                choices=[
                    dict(
                        index=0,
                        delta={"content": "[[echomind:reply]]" + reply},
                        finish_reason=None,
                    )
                ]
            ),
            dict(choices=[dict(index=0, delta={}, finish_reason="stop")]),
        ]
        return web.Response(
            text="".join(f"data: {json.dumps(c)}\n\n" for c in chunks)
            + "data: [DONE]\n\n",
            content_type="text/event-stream",
        )

    gateway = web.Application()
    gateway.router.add_post("/main/chat/completions", main_model)
    server = TestServer(gateway)
    await server.start_server()
    monkeypatch.setenv("OPENAI_API_KEY", "local-test-key")
    runtime = ConversationRuntime(
        tmp_path / "sessions",
        PiAdapter(tmp_path / "sessions", terminal_backend="os-sandbox"),
        versions=versions,
        preparation_store=preparation,
    )
    ctx = RequestContext(user_id=owner.user_id, profile_id=MANAGER_PROFILE)
    cid = owner.conversation_id
    try:
        await runtime.create_conversation(
            SessionSpec(
                conversation_id=cid,
                user_id=ctx.user_id,
                profile_id=MANAGER_PROFILE,
                command_allowlist=("enqueue_task", "user_message"),
                tool_allowlist=(),
                model_configuration={
                    "model": "test",
                    "base_url": str(server.make_url("/main")),
                },
                preparation_policy=policy,
                delegated_roles=(DelegatedRole(name="eval"),),
                workspace_root=str(tmp_path / "sessions" / cid),
            ),
            ctx,
        )
        manager = runtime._store(cid)
        if open_first:
            await runtime.echomind_chat.open(cid, {}, ctx)
        project = versions.project(cid, ctx)
        assert project is not None
        run = ExperimentExecutionView(
            run_id="p:train:1",
            project_id="p",
            plan_sequence=1,
            task_id="train",
            task_name="模型训练",
            stage_id="train",
            role_id="main",
            state="succeeded",
            report_state="registering",
            report_required=True,
        )
        path = snapshots.path("/runs/eval.html", ctx)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("<h1>Evaluation</h1>")
        html = versions.save(
            project,
            "html",
            SaveVersion(
                kind="dataset",
                logical_key="preview",
                source=SnapshotSource(
                    storage_ref="/runs/eval.html", reference_only=True
                ),
            ),
            ctx,
        )
        artifact = versions.save(
            project,
            "delivery",
            SaveVersion(
                kind="report",
                logical_key="train/report",
                parents=[VersionParent(version_id=html.id, relation="eval_html")],
                summary={"plan_execution": [1, run.run_id]},
                source=SnapshotSource(text='{"summary":"训练已完成。"}'),
            ),
            ctx,
        )
        runtime._record_execution(manager, run)
        await runtime._queue_report_handoffs(manager, (artifact, html))
        assert not any(
            isinstance(i, TimelineMessage) for i in manager.load_snapshot().timeline
        )
        ready = run.model_copy(
            update={
                "report_state": "ready",
                "artifacts": ({"artifact_id": artifact.id},),
            }
        )
        runtime._record_execution(
            manager,
            ready.model_copy(
                update={
                    "state": "waiting_analysis",
                    "blockers": ("checkpoint_selection_pending",),
                }
            ),
        )
        await runtime._queue_report_handoffs(manager, (artifact, html))
        assert not manager.load_snapshot().experiment_queue
        runtime._record_execution(manager, ready)
        analysis = versions.save(
            project,
            "analysis",
            SaveVersion(
                kind="report",
                logical_key="stage-analysis/train",
                parents=[
                    VersionParent(version_id=artifact.id, relation="derived_from")
                ],
                source=SnapshotSource(text='{"summary":"分析已完成。"}'),
            ),
            ctx,
        )
        runtime._record_stage_analysis(
            manager,
            StageAnalysisJob(
                job_id="analysis",
                project_id=run.project_id,
                plan_sequence=1,
                stage_id="train",
                role="train_analysis",
                run_ids=(run.run_id,),
                artifact_ids=(artifact.id,),
                report_ids=(artifact.id,),
                status="ready",
                report_version_id=analysis.id,
            ),
        )
        for _ in range(2):
            await runtime._queue_report_handoffs(manager, (artifact, html, analysis))
        assert not requests
        assert [q["kind"] for q in manager.load_snapshot().experiment_queue or ()] == [
            "report_handoff"
        ]
        async with asyncio.timeout(15):
            while not any(
                isinstance(m, TimelineMessage) and m.execution_notice
                for m in manager.load_snapshot().timeline
            ):
                await asyncio.sleep(0.05)
        main_reply = next(
            m
            for m in manager.load_snapshot().timeline
            if isinstance(m, TimelineMessage) and m.execution_notice
        )
        assert (
            main_reply.task_id == f"report-handoff:{artifact.id}" and main_reply.run_id
        )
        assert main_reply.project_reply == reply
        assert len(requests) == 1
        prompt = json.dumps(requests[0]["messages"], ensure_ascii=False)
        assert (
            "训练已完成。" in prompt
            and "without resolving or signing" in prompt
            and f"#echomind-report={artifact.id}&file={html.id}" in prompt
        )
        await runtime._queue_report_handoffs(manager, (artifact, html, analysis))
        assert not manager.load_snapshot().experiment_queue
        if not open_first:
            assert await runtime.echomind_chat.snapshot(cid, ctx) is None
            await runtime.echomind_chat.open(cid, {}, ctx)
        for snap in (
            await runtime.echomind_chat.snapshot(cid, ctx),
            await runtime.echomind_chat.open(cid, {}, ctx),
        ):
            assert snap is not None
            assert not any(isinstance(item, TimelineMessage) for item in snap.timeline)
            assert not snap.experiment_queue and not snap.active_run_id
        filepath, _ = await runtime.echomind_chat.report_attachment(
            cid, artifact.id, html.id, ctx
        )
        assert filepath == "/runs/eval.html"
        rendered = versions.save(
            project,
            "rendered",
            SaveVersion(
                kind="report",
                logical_key="train/report-html",
                parents=[
                    VersionParent(version_id=artifact.id, relation="renders"),
                    VersionParent(version_id=analysis.id, relation="derived_from"),
                ],
                source=SnapshotSource(
                    storage_ref="/runs/eval.html", filename="eval.html"
                ),
            ),
            ctx,
        )
        path.write_text("<h1>Replaced source</h1>")
        preview, _ = await runtime.echomind_chat.report_attachment(
            cid, artifact.id, rendered.id, ctx
        )
        assert preview == rendered.manifest.storage_ref
        assert snapshots.path(preview, ctx).read_text() == "<h1>Evaluation</h1>"
        with pytest.raises(ValueError):
            await runtime.echomind_chat.report_attachment(
                cid, analysis.id, rendered.id, ctx
            )
        with pytest.raises(PermissionError):
            await runtime.echomind_chat.report_attachment(
                cid, artifact.id, rendered.id, replace(ctx, user_id="foreign")
            )
        with pytest.raises(ValueError):
            await runtime.echomind_chat.report_attachment(
                cid, artifact.id, artifact.id, ctx
            )
        with pytest.raises(PermissionError):
            await runtime.echomind_chat.report_attachment(
                cid, artifact.id, html.id, replace(ctx, user_id="foreign")
            )
        assert not any(
            event.type.startswith("message.")
            for event in runtime._store(CHAT_PREFIX + cid).replay()
        )
    finally:
        await runtime.close()
        await server.close()


async def test_immediate_project_message_bypasses_queue_and_retry_is_idempotent(
    preparation_setup, ready_request, tmp_path
):
    preparation, owner, policy = preparation_setup
    owner = owner.model_copy(update={"profile_id": MANAGER_PROFILE})
    cid = owner.conversation_id
    ctx = RequestContext(user_id=owner.user_id, profile_id=MANAGER_PROFILE)
    adapter = FakeAdapter()
    runtime = ConversationRuntime(tmp_path, adapter, preparation_store=preparation)
    command = UserMessageCommand(
        command_id="correction",
        immediate=True,
        content=(TextContent(text="Use the corrected configuration"),),
    )
    try:
        await runtime.create_conversation(
            SessionSpec(
                conversation_id=cid,
                user_id=ctx.user_id,
                profile_id=MANAGER_PROFILE,
                workspace_root=str(tmp_path / cid),
                preparation_policy=policy,
                command_allowlist=("user_message", "enqueue_task"),
                delegated_roles=(DelegatedRole(name="eval"),),
            ),
            ctx,
        )
        with pytest.raises(ProductRuntimeError, match="active EchoMind project"):
            await runtime.submit_command(cid, command, ctx)
        plan = Preparations(preparation).set_plan(owner, ready_request, policy, 0)
        preparation.activate(owner, plan.revision, "activate", cluster="test")
        with pytest.raises(ValueError, match="non-blank"):
            await runtime.submit_command(
                cid,
                command.model_copy(update={"content": (TextContent(text=" \n "),)}),
                ctx,
            )
        store = runtime._store(cid)
        store.append(
            ProductEvent(
                conversation_id=cid,
                type="status.changed",
                run_id="running",
                payload={"status": "running"},
            )
        )
        ordinary = command.model_copy(
            update={"immediate": False, "command_id": "later"}
        )
        assert "immediate" not in ordinary.model_dump()
        queued = await runtime.submit_command(cid, ordinary, ctx)
        assert queued.response["task_id"] == "requirement:later"

        async def steer(handle, command, context):
            adapter.sent.append((handle.session_id, command, context))
            return {"accepted": True, "steered": True, "run_id": "running"}

        adapter.send = steer
        receipt = await runtime.submit_command(cid, command, ctx)
        pending = next(
            item
            for item in store.load_snapshot().timeline
            if item.item_id == "immediate:correction"
        )
        assert isinstance(pending, TimelineMessage)
        assert pending.status == "streaming" and pending.run_id == "running"
        assert receipt.response["accepted"] is True
        assert await runtime.submit_command(cid, command, ctx) == receipt
        assert [sent for _, sent, _ in adapter.sent] == [command]
    finally:
        await runtime.close()


async def test_saved_report_remains_readable_without_chat_delivery(
    preparation_setup, tmp_path
):
    preparation, owner, policy = preparation_setup
    manager_id = owner.conversation_id
    context = RequestContext(user_id=owner.user_id, profile_id="echomind")
    versions = Versions(
        SQLiteVersionStore(tmp_path / "versions.db"),
        FileArtifactSnapshots(tmp_path / "storage"),
    )
    root = tmp_path / "conversations"
    runtime = ConversationRuntime(
        root, FakeAdapter(), preparation_store=preparation, versions=versions
    )
    api = _app(tmp_path, runtime)
    api.include_router(router)
    try:
        await runtime.create_conversation(
            SessionSpec(
                conversation_id=manager_id,
                user_id=context.user_id,
                workspace_root=str(root / manager_id),
                profile_id="echomind",
                preparation_policy=policy,
                delegated_roles=(DelegatedRole(name="eval"),),
                command_allowlist=("enqueue_task",),
            ),
            context,
        )
        chat = await runtime.echomind_chat.open(manager_id, {}, context)
        manager = runtime._store(manager_id)
        runtime._queue_task(
            manager,
            manager_id,
            "summary-task",
            "requirement",
            "Create a report",
            origin_turn_id="request-turn",
        )
        started, _ = manager.append(
            ProductEvent(
                conversation_id=manager_id,
                type="status.changed",
                run_id="summary-run",
                task_id="summary-task",
                payload={"status": "running"},
            )
        )
        runtime._publish(started)
        request = VersionToolRequest(
            action="save",
            arguments={
                "kind": "report",
                "logical_key": "summary",
                "source": {
                    "text": "# Dataset summary\n\nFrozen report",
                    "filename": "summary.md",
                },
            },
        )
        saved = await runtime.version_call(manager_id, request, "save-report", context)
        artifact_id = saved["id"]
        chat_store = runtime._store(chat.conversation_id)
        runtime._record_execution(
            manager,
            ExperimentExecutionView(
                run_id="business-run",
                project_id="project",
                task_id="summary",
                task_name="Summary",
                role_id="main",
                state="reported",
                report_state="ready",
                artifacts=({"artifact_id": artifact_id},),
            ),
        )
        await runtime.version_call(
            manager_id,
            VersionToolRequest(
                action="save",
                arguments={
                    **request.arguments,
                    "source": {"text": "Updated summary", "filename": "summary.md"},
                },
            ),
            "save-report-revision",
            context,
        )
        assert not any(
            isinstance(item, TimelineMessage)
            for item in chat_store.load_snapshot().timeline
        )

        url = f"/api/v2/echomind/conversations/{manager_id}/chat/reports/{artifact_id}"
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api),
            base_url="http://test",
            headers={"x-pyromind-debug-user-id": context.user_id},
        ) as client:
            response = await client.get(url)
            assert response.status_code == 200
            assert response.json()["text"] == "# Dataset summary\n\nFrozen report"
            assert response.headers["cache-control"] == "no-store"
            denied = await client.get(url, headers={"x-pyromind-debug-user-id": "99"})
            assert denied.status_code == 404
    finally:
        await runtime.close()


@pytest.mark.parametrize("state", ["queued", "streaming", "completed"])
def test_chat_requirement_uses_exact_origin_during_dispatch(state):
    from pyromind_runtime.application.echomind_chat import _origin_text
    from pyromind_runtime.domain.capabilities import HarnessCapabilities
    from pyromind_runtime.domain.snapshot import ConversationSnapshot

    cmd = UserMessageCommand(
        command_id="origin",
        content=(TextContent(text="Check labels"), TextContent(text="SFT only")),
    )
    other = TimelineMessage(
        item_id="newer",
        started_seq=2,
        role="user",
        command_id="other",
        status="completed",
        content=(TextContent(text="Another request"),),
    )
    timeline = (other,)
    queue = ()
    if state == "queued":
        queue = ({"kind": "chat_message", "command": cmd.model_dump(mode="json")},)
    else:
        timeline = (
            TimelineMessage(
                item_id="first",
                started_seq=1,
                role="user",
                command_id=cmd.command_id,
                status=state,
                content=cmd.content,
            ),
            other,
        )
    snapshot = ConversationSnapshot(
        conversation_id="chat",
        capabilities=HarnessCapabilities(cancel=True),
        timeline=timeline,
        experiment_queue=queue,
    )
    assert _origin_text(snapshot, "origin") == "Check labels\nSFT only"
    assert _origin_text(snapshot, "other") == "Another request"
    assert _origin_text(snapshot, "unknown") == ""


async def test_chat_handles_new_requirements_before_busy_main_turn_finishes(
    preparation_setup, tmp_path, monkeypatch, completion_review_response
):
    preparation, owner, policy = preparation_setup
    root = tmp_path / "conversations"
    manager_id = owner.conversation_id
    context = RequestContext(
        user_id=owner.user_id, profile_id="echomind", x_cluster="test"
    )
    monkeypatch.setenv("APP_ENV", "dev")
    monkeypatch.setenv("OPENAI_API_KEY", "local-test-key")
    adapter = PiAdapter(root, terminal_backend="os-sandbox")
    versions = Versions(
        SQLiteVersionStore(tmp_path / "versions.db"),
        FileArtifactSnapshots(tmp_path / "storage"),
    )
    runtime = ConversationRuntime(
        root, adapter, preparation_store=preparation, versions=versions
    )
    adapter.set_echo_chat_handler(runtime.echomind_chat.call)
    first_main_model = asyncio.Event()
    release_main = asyncio.Event()
    main_requests = []
    tool_receipts = []

    async def main_model(request):
        payload = await request.json()
        if (review := completion_review_response(payload)) is not None:
            return review
        if any(t["function"]["name"] == ENQUEUE for t in payload.get("tools", [])):
            return await chat_model(request)
        main_requests.append(payload)
        if not first_main_model.is_set():
            first_main_model.set()
            await release_main.wait()
        return stream()

    async def chat_model(request):
        body = await request.json()
        assert {t["function"]["name"] for t in body["tools"]} == set(CHAT_TOOLS)
        last = body["messages"][-1]
        if last["role"] == "tool":
            tool_receipts.append(json.loads(last["content"]))
            return stream()
        content = last["content"]
        if not isinstance(content, str):
            content = content[0]["text"]
        if content == "Where are we?":
            return stream(GET_STATUS, {}, call="reused-tool-id")
        return stream(
            ENQUEUE,
            {"instruction": content + " and rerun training inference"},
            call="reused-tool-id",
        )

    models = web.Application()
    models.router.add_post("/main/chat/completions", main_model)
    api = _app(tmp_path, runtime)
    api.include_router(router)

    async def wait_for(predicate):
        async with asyncio.timeout(12):
            while not predicate():
                await asyncio.sleep(0.02)

    try:
        async with TestServer(models) as server:
            await runtime.create_conversation(
                SessionSpec(
                    conversation_id=manager_id,
                    user_id=context.user_id,
                    workspace_root=str(root / manager_id),
                    profile_id=context.profile_id,
                    preparation_policy=policy,
                    delegated_roles=(DelegatedRole(name="eval"),),
                    command_allowlist=("user_message", "enqueue_task"),
                    tool_allowlist=(),
                    model_configuration={
                        "model": "test",
                        "base_url": str(server.make_url("/main")),
                    },
                ),
                context,
            )
            await runtime.submit_command(
                manager_id,
                UserMessageCommand(
                    command_id="old-turn",
                    content=(TextContent(text="Existing preparation"),),
                ),
                context,
            )
            await asyncio.wait_for(first_main_model.wait(), 5)
            url = f"/api/v2/echomind/conversations/{manager_id}/chat"
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=api),
                base_url="http://test",
                headers={"x-pyromind-debug-user-id": "42"},
            ) as client:
                assert (await client.get(f"{url}/snapshot")).json() is None
                model = {"model": "test", "base_url": str(server.make_url("/chat"))}
                opened = await asyncio.gather(
                    client.post(url, json=model), client.post(url, json=model)
                )
                assert [response.status_code for response in opened] == [200, 200]
                chat_id = opened[0].json()["conversation_id"]
                assert (
                    chat_id != manager_id
                    and opened[1].json()["conversation_id"] == chat_id
                )
                assert (
                    await client.get(
                        f"{url}/snapshot", headers={"x-pyromind-debug-user-id": "99"}
                    )
                ).status_code == 404
                denied = await client.post(
                    f"{url}/commands",
                    headers={"x-pyromind-debug-user-id": "99"},
                    json={
                        "type": "user_message",
                        "command_id": "cross-user",
                        "content": [{"type": "text", "text": "unauthorized"}],
                    },
                )
                assert denied.status_code == 404
                store = runtime._store(manager_id)
                chat = runtime._store(chat_id)

                for index, text in enumerate(
                    (
                        "Where are we?",
                        "Inspect sample coverage",
                        "Check evaluation labels",
                    ),
                    1,
                ):
                    response = await client.post(
                        f"{url}/commands",
                        json={
                            "type": "user_message",
                            "command_id": f"chat-message-{index}",
                            "content": [{"type": "text", "text": text}],
                        },
                    )
                    assert response.status_code == 202, response.text
                    await wait_for(
                        lambda: (
                            len(tool_receipts) == index
                            and chat.load_snapshot().status == "idle"
                        )
                    )

                assert tool_receipts[0]["status"] == "running"
                assert tool_receipts[0]["project_id"] is None
                queued = [
                    item["task_id"]
                    for item in (store.load_snapshot().experiment_queue or ())
                ]
                assert queued == [item["task_id"] for item in tool_receipts[1:]]
                assert [
                    item["instruction"]
                    for item in store.load_snapshot().experiment_queue or ()
                ] == ["Inspect sample coverage", "Check evaluation labels"]
                assert len(set(queued)) == 2
                bindings = dict(
                    zip(queued, ("chat-message-2", "chat-message-3"), strict=True)
                )
                assert store.load_snapshot().task_origins == bindings
                calls = [
                    item
                    for item in chat.load_snapshot().timeline
                    if item.kind == "operation"
                ]
                assert [item.turn_id for item in calls] == [
                    f"chat-message-{i}" for i in (1, 2, 3)
                ]
                assert len({item.item_id for item in calls}) == 3
                with pytest.raises(ValueError, match="No ready report"):
                    await runtime.echomind_chat.call(
                        chat_id,
                        READ_REPORT,
                        {"artifact_id": "missing"},
                        "early-report",
                        context,
                        None,
                    )
                retry = await runtime.echomind_chat.call(
                    chat_id,
                    ENQUEUE,
                    {"instruction": "Inspect sample coverage"},
                    "reused-tool-id",
                    replace(context, profile_id=CHAT_PROFILE),
                    "chat-message-2",
                )
                assert retry == tool_receipts[1]
                assert len(store.load_snapshot().experiment_queue or ()) == 2
                report = VersionToolRequest(
                    action="save",
                    arguments={
                        "kind": "report",
                        "logical_key": "report",
                        "source": {
                            "text": "Frozen report text",
                            "filename": "report.md",
                        },
                    },
                )
                versions.call(manager_id, report, "report-1", context)
                versions.call("another-project", report, "report-1", context)
                (local,) = runtime._artifact_versions(manager_id, context)
                (foreign,) = runtime._artifact_versions("another-project", context)
                result = await runtime.echomind_chat.call(
                    chat_id,
                    READ_REPORT,
                    {"artifact_id": local.id},
                    "report",
                    context,
                    None,
                )
                assert result["text"] == "Frozen report text"
                with pytest.raises(ValueError, match="current project"):
                    await runtime.echomind_chat.call(
                        chat_id,
                        READ_REPORT,
                        {"artifact_id": foreign.id},
                        "report",
                        context,
                        None,
                    )
                assert len(main_requests) == 1
                release_main.set()
                await wait_for(
                    lambda: (
                        not store.load_snapshot().experiment_queue
                        and len(main_requests) >= 3
                    )
                )
                assert "Inspect sample coverage" in json.dumps(main_requests[1])
                assert "Check evaluation labels" in json.dumps(main_requests[2])
                for request in main_requests[1:3]:
                    assert "call set_preparation_plan before ending" not in json.dumps(
                        request["messages"]
                    )
                await wait_for(
                    lambda: {
                        item.task_id
                        for item in store.load_snapshot().timeline
                        if item.kind == "message" and item.status == "completed"
                    }.issuperset(queued)
                )
                await wait_for(
                    lambda: {
                        run.task_id
                        for run in (store.load_snapshot().task_runs or {}).values()
                        if run.status == "idle"
                    }.issuperset(queued)
                )
                assert store.load_snapshot().task_origins == bindings
    finally:
        release_main.set()
        await runtime.close()


async def test_preparation_requirement_survives_restart_and_guards_creation(
    preparation_setup, ready_request, tmp_path
):
    preparation, owner, policy = preparation_setup
    owner = owner.model_copy(update={"profile_id": "echomind"})
    manager_id = owner.conversation_id
    context = RequestContext(
        user_id=owner.user_id, profile_id=owner.profile_id, x_cluster="test"
    )
    root = tmp_path / "conversations"
    adapter = FakeAdapter()
    runtime = ConversationRuntime(root, adapter, preparation_store=preparation)
    try:
        await runtime.create_conversation(
            SessionSpec(
                conversation_id=manager_id,
                user_id=context.user_id,
                workspace_root=str(root / manager_id),
                profile_id=context.profile_id,
                preparation_policy=policy,
                tool_allowlist=("set_preparation_plan",),
                delegated_roles=(DelegatedRole(name="eval"),),
                command_allowlist=(
                    "user_message",
                    "create_project",
                    "enqueue_task",
                    "review_preparation",
                ),
            ),
            context,
        )
        plan = Preparations(preparation).set_plan(owner, ready_request, policy, 0)
        chat = await runtime.echomind_chat.open(manager_id, {}, context)
        receipt = await runtime.echomind_chat.call(
            chat.conversation_id,
            ENQUEUE,
            {"instruction": "Update the review dataset"},
            "tool-1",
            context,
            "user-1",
        )
        assert receipt["status"] == "queued"
        assert preparation.get(owner) == plan
        with pytest.raises(ValueError, match="wait for queued requirements"):
            await runtime.submit_command(
                manager_id,
                CreateProjectCommand(
                    command_id="create", expected_preparation_revision=plan.revision
                ),
                context,
            )
    finally:
        await runtime.close()

    restored_adapter = FakeAdapter()
    restored = ConversationRuntime(
        root, restored_adapter, preparation_store=preparation
    )
    try:
        await restored.get_snapshot(manager_id, context)
        async with asyncio.timeout(8):
            while not restored_adapter.external_task_notifications:
                await asyncio.sleep(0.02)
        assert (
            restored_adapter.external_task_notifications[0][1].task_id
            == receipt["task_id"]
        )
        assert restored._store(manager_id).load_snapshot().task_origins == {
            str(receipt["task_id"]): "user-1"
        }
        invalidated = preparation.get(owner)
        assert invalidated.review_pending and invalidated.revision == plan.revision + 1
        queued = restored_adapter.external_task_notifications[0][1]
        assert queued.origin == "user"
        assert queued.visible_text == "Update the review dataset"
        assert "call set_preparation_plan before ending" not in queued.hidden_text
        assert "including when the saved plan is unchanged" in (
            restored_adapter.external_task_notifications[0][1].hidden_text
        )
        with pytest.raises(ValueError, match="preparation is not ready"):
            await restored.submit_command(
                manager_id,
                CreateProjectCommand(
                    command_id="stale-draft",
                    expected_preparation_revision=invalidated.revision,
                ),
                context,
            )
        review = ReviewPreparationCommand(
            command_id="review", expected_preparation_revision=invalidated.revision
        )
        with pytest.raises(ProductRuntimeError, match="plan review changed"):
            await restored.submit_command(
                manager_id,
                review.model_copy(
                    update={
                        "command_id": "obsolete-review",
                        "expected_preparation_revision": plan.revision,
                    }
                ),
                context,
            )
        accepted = await restored.submit_command(manager_id, review, context)
        assert await restored.submit_command(manager_id, review, context) == accepted
        with pytest.raises(ProductRuntimeError, match="plan review changed"):
            await restored.submit_command(
                manager_id,
                review.model_copy(update={"command_id": "duplicate"}),
                context,
            )
        async with asyncio.timeout(8):
            while len(restored_adapter.external_task_notifications) < 2:
                await asyncio.sleep(0.02)
        _, notification, _ = restored_adapter.external_task_notifications[1]
        assert notification.task_id == accepted.response["task_id"]
        assert "Saved draft for review:" in notification.hidden_text
        review_context = replace(context, preparation_revision=invalidated.revision)
        result = await restored.preparation_call(
            manager_id,
            "set_preparation_plan",
            ready_request.model_dump(mode="json"),
            review_context,
        )
        assert result["phase"] == "ready"
        assert not preparation.get(owner).review_pending
        assert preparation.project(owner) is None
    finally:
        await restored.close()


async def test_slow_requirement_dispatch_does_not_block_another_main_agent(
    preparation_setup, tmp_path
):
    preparation, owner, policy = preparation_setup
    started_first = asyncio.Event()
    dispatched_second = asyncio.Event()
    release_first = asyncio.Event()

    class Adapter(FakeAdapter):
        async def notify_external_task(self, handle, notification, context):
            if handle.session_id == "first":
                started_first.set()
                await release_first.wait()
            else:
                dispatched_second.set()
            return await super().notify_external_task(handle, notification, context)

    context = RequestContext(user_id=owner.user_id, profile_id="echomind")
    runtime = ConversationRuntime(
        tmp_path / "conversations", Adapter(), preparation_store=preparation
    )
    try:
        for name in ("first", "second"):
            await runtime.create_conversation(
                SessionSpec(
                    conversation_id=name,
                    user_id=context.user_id,
                    profile_id=context.profile_id,
                    workspace_root=str(runtime.conversation_root / name),
                    preparation_policy=policy,
                    delegated_roles=(DelegatedRole(name="eval"),),
                    command_allowlist=("enqueue_task",),
                ),
                context,
            )
        await runtime.enqueue_chat_requirement(
            "first",
            EnqueueTaskCommand(command_id="chat:first", instruction="Review samples"),
            context,
        )
        await asyncio.wait_for(started_first.wait(), timeout=6)
        await runtime.enqueue_chat_requirement(
            "second",
            EnqueueTaskCommand(command_id="chat:second", instruction="Review samples"),
            context,
        )
        await asyncio.wait_for(dispatched_second.wait(), timeout=6)
        assert runtime._store("first").load_snapshot().experiment_queue
        assert not runtime._store("second").load_snapshot().experiment_queue
    finally:
        release_first.set()
        await runtime.close()
