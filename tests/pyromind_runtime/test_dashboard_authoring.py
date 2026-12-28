import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from pyromind_agent_server.observability import LangfuseExecutionObserver
from pyromind_runtime.application.dashboard_authoring import DashboardAuthoringService
from pyromind_runtime.application.dashboards import (
    dashboard_catalog,
    validated_template,
)
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.dashboard_authoring import DashboardPresentationOrigin
from pyromind_runtime.domain.dashboards import (
    DashboardContext,
    DashboardQuery,
    DashboardRegistration,
    DashboardRegistrationResult,
    DashboardReport,
    DashboardValidation,
    DashboardView,
)
from pyromind_runtime.infrastructure.file_dashboard_authoring_store import (
    FileDashboardAuthoringStore,
)
from pyromind_runtime.ports.harness import ProjectPresentationError


HTML = (
    '<html><head></head><body><section data-rsi-section="data"></section>'
    '<section data-rsi-section="report"></section><script>'
    "pyromind.getContext(); if (false) { pyromind.getMetrics(); } "
    "</script></body></html>"
)
BAD_HTML = (
    "<html><head></head><body><script>pyromind.getContext()</script></body></html>"
)


@pytest.fixture
def authoring(tmp_path):
    scope = DashboardContext(
        project_id="p",
        conversation_id="c",
        project_node_id="train",
        stage_type="train",
        config_version="config-1",
        execution_status="waiting",
        plan_sequence=1,
        capabilities=("getContext", "getReport"),
    )
    state = SimpleNamespace(
        view=DashboardView(context=scope, catalog=dashboard_catalog(scope)),
        report=DashboardReport(kind="observation", data={"score": 0.5}),
        calls=[],
    )

    async def inspect(conversation_id, query, context):
        assert conversation_id == "c"
        return state.view

    async def read_report(conversation_id, query, context):
        return state.report

    async def register(conversation_id, request, context):
        template = validated_template(state.view.context, request)
        state.view = state.view.model_copy(update={"template": template})
        return DashboardRegistrationResult(
            template=template, validation=DashboardValidation()
        )

    async def execute(conversation_id, evidence, context, tool):
        state.calls.append((evidence, context))
        await tool("register_dashboard", {"html": HTML})

    state.inspect = AsyncMock(side_effect=inspect)
    state.read_report = AsyncMock(side_effect=read_report)
    state.register = AsyncMock(side_effect=register)
    state.execute = AsyncMock(side_effect=execute)
    state.store = FileDashboardAuthoringStore(tmp_path)
    state.context = RequestContext(
        user_id="owner", cookie="session-secret", authorization="auth-secret"
    )
    state.query = DashboardQuery(project_node_id="train")
    state.service = DashboardAuthoringService(
        state.store,
        inspect_dashboard=state.inspect,
        get_report=state.read_report,
        register_dashboard=state.register,
        execute=state.execute,
    )
    return state


async def _settled(authoring, job):
    async def wait():
        while True:
            current = authoring.store.get("c", job.job_id)
            if current.status not in {"queued", "running"}:
                task = authoring.service._tasks.get(("c", job.job_id))
                if task is not None:
                    await task
                return current
            await asyncio.sleep(0.001)

    return await asyncio.wait_for(wait(), timeout=3)


def _existing_template(authoring):
    template = validated_template(
        authoring.view.context,
        DashboardRegistration(project_node_id="train", html=HTML),
    )
    authoring.view = authoring.view.model_copy(update={"template": template})
    return template


async def test_request_is_independent_idempotent_and_persists_no_source_or_credentials(
    authoring, tmp_path
):
    authoring.view = authoring.view.model_copy(
        update={
            "context": authoring.view.context.model_copy(update={"report_ready": True})
        }
    )
    authoring.report = DashboardReport(
        kind="observation", data={"score": 0.5, "private_source": "report-canary"}
    )
    job = await authoring.service.request(
        "c",
        authoring.query,
        context=authoring.context,
        direction="Show the final score",
        request_id="one",
    )
    assert job is not None
    result = await _settled(authoring, job)
    assert result.status == "succeeded"
    assert result.template_id == authoring.view.template.id
    assert result.attempts == 1
    assert authoring.calls[0][0]["direction"] == "Show the final score"
    assert authoring.calls[0][0]["report"]["data"]["private_source"] == "report-canary"
    assert authoring.calls[0][1] is authoring.context
    again = await authoring.service.request(
        "c",
        authoring.query,
        context=authoring.context,
        direction="Show the final score",
        request_id="one",
    )
    assert again.job_id == job.job_id
    assert authoring.execute.await_count == 1
    with pytest.raises(ValueError, match="another request"):
        await authoring.service.request(
            "c",
            authoring.query,
            context=authoring.context,
            direction="Different instructions",
            request_id="one",
        )
    persisted = (tmp_path / "c/product/dashboards/jobs.json").read_text()
    for sensitive in (
        "session-secret",
        "auth-secret",
        "report-canary",
        "private_source",
    ):
        assert sensitive not in persisted
    await authoring.service.stop()


async def test_presentation_feedback_repairs_before_publishing(authoring):
    old = _existing_template(authoring)
    seen = []

    async def execute(conversation_id, evidence, context, tool):
        assert authoring.view.template == old
        inspected = await tool("inspect_dashboard", {})
        assert inspected["report_unavailable"] == "source_unavailable"
        html = BAD_HTML if not seen else HTML
        seen.append(await tool("register_dashboard", {"html": html}))

    authoring.execute.side_effect = execute
    job = await authoring.service.request(
        "c", authoring.query, context=authoring.context
    )
    result = await _settled(authoring, job)
    assert result.status == "succeeded"
    assert result.attempts == 2
    assert not result.presentation_issues
    assert seen[0]["error_code"] == "presentation_revision_required"
    assert seen[0]["error"] == "presentation_revision_required"
    assert len(seen[0]["presentation_issues"]) == 3
    assert seen[1]["accepted"] is True
    assert "html" not in seen[1]["template"]
    assert authoring.register.await_count == 1
    await authoring.service.stop()


@pytest.mark.parametrize(
    ("arguments", "reason", "hint"),
    [
        (
            {"html": "<body>private-content</body>"},
            "missing document elements (html, head, script)",
            "inline script",
        ),
        (
            {"html": HTML.replace("pyromind.", "privateAlias.")},
            "No direct pyromind SDK reference",
            "pyromind.getContext()",
        ),
        (
            {"html": HTML.replace("<head>", "<head>\n<link href='private.css'>")},
            "forbidden link element on line 2",
            "inline style",
        ),
        (
            {"html": HTML.replace("<body>", "<body><form id='private'></form>")},
            "forbidden form element",
            "read-only controls",
        ),
        (
            {"html": HTML.replace("<body>", "<body>\n<private-tag src='private.js'>")},
            "non-local src from the element starting on line 2",
            "Inline the resource",
        ),
        (
            {
                "html": HTML.replace(
                    "<body>", "<body><a href='https://private.example'>"
                )
            },
            "non-local href",
            "same-document fragment",
        ),
        (
            {"html": HTML, "metrics": [{"key": "private", "title": "private"}] * 2},
            "Duplicate Train metric keys",
            "remove repeated entries",
        ),
    ],
)
async def test_invalid_html_reports_only_the_repair_on_each_attempt(
    authoring, arguments, reason, hint
):
    old = _existing_template(authoring)
    rejected = []

    async def execute(conversation_id, evidence, context, tool):
        assert evidence["registration_attempts_remaining"] == 3 - len(rejected)
        if rejected:
            assert evidence["registration_feedback"] == rejected[-1]
        rejected.append(await tool("register_dashboard", arguments))

    authoring.execute.side_effect = execute
    job = await authoring.service.request(
        "c", authoring.query, context=authoring.context
    )
    result = await _settled(authoring, job)
    assert result.status == "failed"
    assert result.error_code == "registration_attempts_exhausted"
    assert result.attempts == len(rejected) == 3
    (issue,) = result.presentation_issues
    assert issue.startswith("invalid_html:") and reason in issue and hint in issue
    for response in rejected:
        assert response["error_code"] == "invalid_presentation"
        assert response["presentation_issues"] == [issue]
        assert not response["accepted"]
    for sensitive in ("private", "https://", "<body>", "<script>"):
        assert sensitive not in json.dumps(rejected) + result.model_dump_json()
    assert authoring.view.template == old
    authoring.register.assert_not_awaited()
    await authoring.service.stop()


@pytest.mark.parametrize("unknown_error", [True, False])
async def test_html_error_stays_private_and_repair_can_publish(
    authoring, monkeypatch, unknown_error
):
    old = _existing_template(authoring)
    feedback = []

    def validate(scope, request):
        if unknown_error and not feedback:
            raise ValueError("private validation failure https://private.example")
        return validated_template(scope, request)

    monkeypatch.setattr(
        "pyromind_runtime.application.dashboard_authoring.validated_template", validate
    )

    async def execute(conversation_id, evidence, context, tool):
        assert authoring.view.template == old
        page = HTML if feedback else HTML.replace("pyromind.", "privateAlias.")
        feedback.append(await tool("register_dashboard", {"html": page}))

    authoring.execute.side_effect = execute
    job = await authoring.service.request(
        "c", authoring.query, context=authoring.context
    )
    result = await _settled(authoring, job)
    assert result.status == "succeeded" and result.attempts == 2
    assert feedback[0]["presentation_issues"][0].startswith("invalid_html:")
    if not unknown_error:
        assert "pyromind.getContext()" in feedback[0]["presentation_issues"][0]
    assert "private" not in json.dumps(feedback[0])
    assert not result.presentation_issues
    authoring.register.assert_awaited_once()
    await authoring.service.stop()


@pytest.mark.parametrize(
    "arguments", [{"html": BAD_HTML}, {"html": HTML, "run_id": "x"}]
)
async def test_invalid_presentation_keeps_old_template_with_three_attempts(
    authoring, arguments
):
    old = _existing_template(authoring)

    async def execute(conversation_id, evidence, context, tool):
        await tool("register_dashboard", arguments)

    authoring.execute.side_effect = execute
    job = await authoring.service.request(
        "c", authoring.query, context=authoring.context
    )
    result = await _settled(authoring, job)
    assert result.status == "failed"
    assert result.attempts == 3
    assert result.error_code == "registration_attempts_exhausted"
    assert result.presentation_issues
    assert authoring.view.template == old
    authoring.register.assert_not_awaited()
    await authoring.service.stop()


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (ProjectPresentationError("model_error"), "model_error"),
        (ProjectPresentationError("model_output_limit"), "model_output_limit"),
        (TimeoutError("private"), "runner_deadline"),
        (ProjectPresentationError("private"), "generation_failed"),
        (RuntimeError("private"), "generation_failed"),
    ],
)
async def test_authoring_only_persists_known_failure_codes(authoring, error, code):
    authoring.execute.side_effect = error
    job = await authoring.service.request(
        "c", authoring.query, context=authoring.context
    )
    result = await _settled(authoring, job)
    assert result.status == "failed"
    assert result.error_code == code
    assert "private" not in result.model_dump_json()


async def test_eval_timeout_keeps_only_latest_safe_registration_feedback(authoring):
    scope = authoring.view.context.model_copy(
        update={"project_node_id": "eval", "stage_type": "eval"}
    )
    authoring.view = DashboardView(context=scope, catalog=dashboard_catalog(scope))
    rejected = []

    async def execute(conversation_id, evidence, context, tool):
        await tool("register_dashboard", {"html": BAD_HTML})
        rejected.append(
            await tool(
                "register_dashboard",
                {"html": HTML, "metrics": [{"key": "private", "title": "score"}]},
            )
        )
        raise ProjectPresentationError("presentation_deadline")

    authoring.execute.side_effect = execute
    job = await authoring.service.request(
        "c", DashboardQuery(project_node_id="eval"), context=authoring.context
    )
    result = await _settled(authoring, job)
    assert result.error_code == "presentation_deadline"
    assert result.attempts == 2
    (issue,) = result.presentation_issues
    assert issue.startswith("metrics_train_only:") and "getReport()" in issue
    assert rejected[0]["presentation_issues"] == [issue]
    assert "private" not in result.model_dump_json()
    authoring.register.assert_not_awaited()


@pytest.mark.parametrize("change", ["config_version", "run_id", "phase", "template"])
async def test_changed_scope_is_superseded_before_registration(authoring, change):
    started = asyncio.Event()
    proceed = asyncio.Event()

    async def execute(conversation_id, evidence, context, tool):
        started.set()
        await proceed.wait()
        rejected = await tool("register_dashboard", {"html": HTML})
        assert rejected["error"] == "presentation_superseded"

    authoring.execute.side_effect = execute
    job = await authoring.service.request(
        "c", authoring.query, context=authoring.context
    )
    await asyncio.wait_for(started.wait(), 3)
    if change == "template":
        _existing_template(authoring)
    else:
        value = "flywheel" if change == "phase" else "new"
        authoring.view = authoring.view.model_copy(
            update={
                "context": authoring.view.context.model_copy(update={change: value})
            }
        )
    proceed.set()
    result = await _settled(authoring, job)
    assert result.status == "superseded"
    assert result.error_code == "scope_changed"
    authoring.register.assert_not_awaited()
    await authoring.service.stop()


async def test_automatic_waiting_template_reuses_until_report_structure_changes(
    authoring,
):
    job = await authoring.service.request(
        "c", authoring.query, context=authoring.context, automatic=True
    )
    assert (await _settled(authoring, job)).status == "succeeded"
    authoring.view = authoring.view.model_copy(
        update={
            "context": authoring.view.context.model_copy(
                update={"execution_status": "running", "task_id": "task-1"}
            )
        }
    )
    assert (
        await authoring.service.request(
            "c", authoring.query, context=authoring.context, automatic=True
        )
        is None
    )
    authoring.view = authoring.view.model_copy(
        update={
            "context": authoring.view.context.model_copy(update={"report_ready": True})
        }
    )
    report_job = await authoring.service.request(
        "c", authoring.query, context=authoring.context, automatic=True
    )
    assert (await _settled(authoring, report_job)).status == "succeeded"
    authoring.report = DashboardReport(kind="observation", data={"score": 1})
    assert (
        await authoring.service.request(
            "c", authoring.query, context=authoring.context, automatic=True
        )
        is None
    )
    authoring.report = DashboardReport(
        kind="observation", data={"score": 0.9, "new_metric": 0.2}
    )
    changed = await authoring.service.request(
        "c", authoring.query, context=authoring.context, automatic=True
    )
    assert changed.job_id != report_job.job_id
    assert (await _settled(authoring, changed)).status == "succeeded"
    await authoring.service.stop()


async def test_unavailable_report_does_not_block_waiting_template(authoring):
    authoring.view = authoring.view.model_copy(
        update={
            "context": authoring.view.context.model_copy(update={"report_ready": True})
        }
    )
    authoring.read_report.side_effect = OSError("secret report error")
    job = await authoring.service.request(
        "c", authoring.query, context=authoring.context
    )
    assert (await _settled(authoring, job)).status == "succeeded"
    assert authoring.calls[0][0]["report_unavailable"] == "source_unavailable"
    await authoring.service.stop()


async def test_stop_resumes_queued_work_with_fresh_credentials_and_process_claim(
    authoring,
):
    started = asyncio.Event()

    async def blocked(conversation_id, evidence, context, tool):
        await tool("register_dashboard", {"html": BAD_HTML})
        started.set()
        await asyncio.Event().wait()

    authoring.execute.side_effect = blocked
    job = await authoring.service.request(
        "c", authoring.query, context=authoring.context
    )
    await asyncio.wait_for(started.wait(), 3)
    await authoring.service.stop()
    queued = authoring.store.get("c", job.job_id)
    assert queued.status == "queued"
    assert queued.error_code == "interrupted"
    assert queued.presentation_issues
    fresh = RequestContext(user_id="owner", authorization="fresh-credentials")

    async def resumed(conversation_id, evidence, context, tool):
        assert context is fresh
        assert evidence["registration_attempts_remaining"] == 2
        assert evidence["registration_feedback"]["presentation_issues"] == list(
            queued.presentation_issues
        )
        await tool("register_dashboard", {"html": HTML})

    authoring.execute.side_effect = resumed
    replacement = DashboardAuthoringService(
        FileDashboardAuthoringStore(authoring.store.root),
        inspect_dashboard=authoring.inspect,
        get_report=authoring.read_report,
        register_dashboard=authoring.register,
        execute=authoring.execute,
    )
    with authoring.store.claim("c", job.job_id) as owned:
        assert owned
        with replacement.store.claim("c", job.job_id) as duplicate:
            assert not duplicate
        await replacement.resume("c", fresh)
        for task in tuple(replacement._tasks.values()):
            await task
        assert authoring.store.get("c", job.job_id).status == "queued"
    await replacement.resume("c", fresh)
    assert (await _settled(authoring, job)).status == "succeeded"
    await replacement.stop()


async def test_superseded_automatic_display_releases_slot_before_manual_revision(
    authoring,
):
    started = asyncio.Event()
    released = asyncio.Event()
    authoring.service._semaphore = asyncio.Semaphore(1)

    async def execute(conversation_id, evidence, context, tool):
        if not evidence["direction"]:
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                released.set()
        assert released.is_set()
        await tool("register_dashboard", {"html": HTML})

    authoring.execute.side_effect = execute
    first = await authoring.service.request(
        "c", authoring.query, context=authoring.context, automatic=True
    )
    try:
        await asyncio.wait_for(started.wait(), 3)
        duplicate = await authoring.service.request(
            "c", authoring.query, context=authoring.context, automatic=True
        )
        assert duplicate.job_id == first.job_id and not released.is_set()
        second = await authoring.service.request(
            "c", authoring.query, context=authoring.context, direction="Custom view"
        )
        assert (await _settled(authoring, second)).status == "succeeded"
        assert (await _settled(authoring, first)).status == "superseded"
        assert authoring.register.await_count == 1
    finally:
        await authoring.service.stop()


async def test_dashboard_attempts_are_grouped_without_sending_html_or_report(authoring):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    observer = LangfuseExecutionObserver(provider)
    authoring.service._observer = observer

    async def execute(conversation_id, evidence, context, tool):
        await tool("inspect_dashboard", {})
        rejected = await tool("register_dashboard", {"html": BAD_HTML})
        assert not rejected["accepted"]
        await tool("register_dashboard", {"html": HTML})

    authoring.execute.side_effect = execute
    try:
        job = await authoring.service.request(
            "c", authoring.query, context=authoring.context, automatic=True
        )
        assert (await _settled(authoring, job)).status == "succeeded"
    finally:
        await authoring.service.stop()
        observer.close()
    spans = {span.name: span for span in exporter.get_finished_spans()}
    root = spans.pop("Train · Training Workflow")
    author = spans.pop("Train · Dashboard Generation")
    assert author.parent and root.context and author.context
    assert author.parent.span_id == root.context.span_id
    assert set(spans) == {
        "Train · Inspect Dashboard",
        "Train · Register Dashboard · Attempt 1",
        "Train · Register Dashboard · Attempt 2",
    }
    for child in spans.values():
        assert child.parent and child.parent.span_id == author.context.span_id
    results = {}
    for span in (*spans.values(), author):
        assert span.attributes
        assert json.loads(str(span.attributes["langfuse.observation.input"]))
        results[span.name] = json.loads(
            str(span.attributes["langfuse.observation.output"])
        )
        assert not any(
            word in str(span.attributes)
            for word in ("<html>", "session-secret", "auth-secret", "score")
        )
    assert results[author.name]["attempts"] == 2
    for i, ok in [(1, False), (2, True)]:
        assert results[f"Train · Register Dashboard · Attempt {i}"]["accepted"] is ok


async def test_newer_request_supersedes_older_worker(authoring):
    started = asyncio.Event()
    proceed = asyncio.Event()

    async def execute(conversation_id, evidence, context, tool):
        if evidence["direction"] == "older":
            started.set()
            await proceed.wait()
        await tool("register_dashboard", {"html": HTML})

    authoring.execute.side_effect = execute
    first = await authoring.service.request(
        "c", authoring.query, context=authoring.context, direction="older"
    )
    await asyncio.wait_for(started.wait(), 3)
    automatic = await authoring.service.request(
        "c", authoring.query, context=authoring.context, automatic=True
    )
    assert automatic.job_id == first.job_id
    second = await authoring.service.request(
        "c", authoring.query, context=authoring.context, direction="newer"
    )
    assert (await _settled(authoring, second)).status == "succeeded"
    proceed.set()
    assert (await _settled(authoring, first)).status == "superseded"
    await authoring.service.stop()
    assert authoring.register.await_count == 1


async def test_successful_registration_survives_later_executor_error(authoring):
    async def execute(conversation_id, evidence, context, tool):
        await tool("register_dashboard", {"html": HTML})
        raise RuntimeError("adapter failed after successful tool result")

    authoring.execute.side_effect = execute
    job = await authoring.service.request(
        "c", authoring.query, context=authoring.context
    )
    assert (await _settled(authoring, job)).status == "succeeded"
    await authoring.service.stop()


async def test_concurrent_automatic_requests_share_one_worker(authoring):
    started = asyncio.Event()
    proceed = asyncio.Event()

    async def execute(conversation_id, evidence, context, tool):
        assert evidence["context"]["project_node_id"] == "train"
        started.set()
        await proceed.wait()
        await tool("register_dashboard", {"html": HTML})

    authoring.execute.side_effect = execute
    first, second = await asyncio.gather(
        *(
            authoring.service.request(
                "c", authoring.query, context=authoring.context, automatic=True
            )
            for _ in range(2)
        )
    )
    assert first.job_id == second.job_id
    await asyncio.wait_for(started.wait(), 3)
    assert len(await authoring.service.list_jobs("c")) == 1
    proceed.set()
    assert (await _settled(authoring, first)).status == "succeeded"
    await authoring.service.stop()
    assert authoring.execute.await_count == 1


async def test_joint_report_candidate_is_adopted_once_without_model_call(authoring):
    old = _existing_template(authoring)
    draft = {"html": HTML.replace("<body>", "<body><h1>Joint report view</h1>")}
    job = await authoring.service.request(
        "c",
        authoring.query,
        context=authoring.context,
        automatic=True,
        candidate=draft,
        direction="Keep the requested layout",
        candidate_origin=DashboardPresentationOrigin(
            config_version="config-1", template_id=old.id
        ),
    )
    result = await _settled(authoring, job)
    assert result.status == "succeeded"
    assert result.template_id != old.id
    assert result.attempts == 1
    assert result.candidate["html"] == draft["html"]
    assert result.direction == "Keep the requested layout"
    authoring.execute.assert_not_awaited()
    repeated = await authoring.service.request(
        "c",
        authoring.query,
        context=authoring.context,
        automatic=True,
        candidate=draft,
        direction="Keep the requested layout",
    )
    assert repeated.job_id == result.job_id
    assert authoring.register.await_count == 1
    await authoring.service.stop()


async def test_joint_candidate_feedback_repairs_within_original_budget(authoring):
    old = _existing_template(authoring)

    async def repair(conversation_id, evidence, context, tool):
        assert authoring.view.template == old
        assert evidence["candidate"]["html"] == BAD_HTML
        assert evidence["registration_feedback"]["error"] == (
            "presentation_revision_required"
        )
        assert evidence["registration_attempts_remaining"] == 2
        assert evidence["direction"] == "Show useful charts"
        response = await tool("register_dashboard", {"html": HTML})
        assert response["accepted"] is True

    authoring.execute.side_effect = repair
    job = await authoring.service.request(
        "c",
        authoring.query,
        context=authoring.context,
        automatic=True,
        candidate={"html": BAD_HTML},
        direction="Show useful charts",
    )
    result = await _settled(authoring, job)
    assert result.status == "succeeded"
    assert result.attempts == 2
    assert authoring.execute.await_count == 1
    assert authoring.register.await_count == 1
    await authoring.service.stop()


@pytest.mark.parametrize(
    "draft",
    [
        {"html": HTML, "project_node_id": "other"},
        {"html": HTML, "authorization": "secret"},
        {"html": "界" * 90000},
    ],
)
async def test_joint_candidate_rejects_unbound_fields_and_oversized_payload(
    authoring, draft
):
    with pytest.raises(ValueError):
        await authoring.service.request(
            "c",
            authoring.query,
            context=authoring.context,
            automatic=True,
            candidate=draft,
        )
    assert not await authoring.service.list_jobs("c")
    authoring.register.assert_not_awaited()


@pytest.mark.parametrize(
    ("first_kind", "second_kind", "keep_first"),
    [
        ("user", "candidate", True),
        ("user", "plain", True),
        ("candidate", "plain", True),
        ("plain", "candidate", False),
    ],
)
async def test_execution_priority_ignores_report_and_analysis_selection(
    authoring, first_kind, second_kind, keep_first
):
    started = asyncio.Event()
    proceed = asyncio.Event()

    async def inspect(conversation_id, query, context):
        scope = authoring.view.context.model_copy(
            update={
                "run_id": query.run_id or "r",
                "report_version_id": query.report_version_id,
                "analysis_job_id": query.analysis_job_id,
            }
        )
        return authoring.view.model_copy(update={"context": scope})

    async def execute(conversation_id, evidence, context, tool):
        started.set()
        await proceed.wait()
        await tool("register_dashboard", {"html": HTML})

    authoring.inspect.side_effect = inspect
    authoring.execute.side_effect = execute
    first = await authoring.service.request(
        "c",
        DashboardQuery(project_node_id="train", run_id="r"),
        context=authoring.context,
        automatic=first_kind != "user",
        direction="Keep my changes" if first_kind == "user" else "",
        candidate={"html": BAD_HTML} if first_kind == "candidate" else None,
    )
    await asyncio.wait_for(started.wait(), 3)
    second = await authoring.service.request(
        "c",
        DashboardQuery(
            project_node_id="train",
            report_version_id="new-report",
            analysis_job_id="new-analysis",
        ),
        context=authoring.context,
        automatic=True,
        candidate={"html": HTML} if second_kind == "candidate" else None,
    )
    assert (second.job_id == first.job_id) is keep_first
    if not keep_first:
        assert (await _settled(authoring, second)).status == "succeeded"
    proceed.set()
    result = await _settled(authoring, first)
    assert result.status == ("succeeded" if keep_first else "superseded")
    assert authoring.register.await_count == 1
    await authoring.service.stop()


async def test_stale_joint_candidate_uses_current_presentation_generation(authoring):
    draft = {"html": HTML.replace("<body>", "<body><h1>Stale configuration</h1>")}
    job = await authoring.service.request(
        "c",
        authoring.query,
        context=authoring.context,
        automatic=True,
        candidate=draft,
        candidate_origin=DashboardPresentationOrigin(
            config_version="old-config", template_id=None
        ),
    )
    result = await _settled(authoring, job)
    assert result.status == "succeeded"
    assert result.candidate is None
    assert authoring.execute.await_count == 1
    assert authoring.register.await_args.args[1].html == HTML
    assert "Stale configuration" not in authoring.view.template.html
    assert (
        await authoring.service.request(
            "c", authoring.query, context=authoring.context, automatic=True
        )
        is None
    )
    await authoring.service.stop()


async def test_automatic_config_change_refreshes_a_previously_authored_template(
    authoring,
):
    first = await authoring.service.request(
        "c", authoring.query, context=authoring.context, automatic=True
    )
    assert (await _settled(authoring, first)).status == "succeeded"
    authoring.view = authoring.view.model_copy(
        update={
            "context": authoring.view.context.model_copy(
                update={"config_version": "updated-metrics"}
            )
        }
    )
    changed = await authoring.service.request(
        "c", authoring.query, context=authoring.context, automatic=True
    )
    assert changed.job_id != first.job_id
    assert (await _settled(authoring, changed)).status == "succeeded"
    await authoring.service.stop()


async def test_joint_candidate_does_not_overwrite_a_newer_user_template(authoring):
    original = _existing_template(authoring)
    revised = validated_template(
        authoring.view.context,
        DashboardRegistration(
            project_node_id="train",
            html=HTML.replace("<body>", "<body><h1>User chosen layout</h1>"),
        ),
    )
    authoring.view = authoring.view.model_copy(update={"template": revised})
    result = await authoring.service.request(
        "c",
        authoring.query,
        context=authoring.context,
        automatic=True,
        candidate={"html": HTML.replace("<body>", "<body><h1>Older joint draft</h1>")},
        candidate_origin=DashboardPresentationOrigin(
            config_version=authoring.view.context.config_version,
            template_id=original.id,
        ),
    )
    assert result is None
    assert authoring.view.template == revised
    authoring.register.assert_not_awaited()
    authoring.execute.assert_not_awaited()
    await authoring.service.stop()


async def test_user_revision_waits_for_in_progress_registration(authoring):
    _existing_template(authoring)
    auto_html = HTML.replace("<body>", "<body><h1>Automatic report view</h1>")
    user_html = HTML.replace("<body>", "<body><h1>User chosen layout</h1>")
    registration_started = asyncio.Event()
    finish_registration = asyncio.Event()
    user_started = asyncio.Event()

    async def register(conversation_id, request, context):
        if request.html == auto_html:
            registration_started.set()
            await finish_registration.wait()
        template = validated_template(authoring.view.context, request)
        authoring.view = authoring.view.model_copy(update={"template": template})
        return DashboardRegistrationResult(
            template=template, validation=DashboardValidation()
        )

    async def execute(conversation_id, evidence, context, tool):
        assert evidence["direction"] == "Keep my chosen layout"
        await tool("register_dashboard", {"html": user_html})

    async def request_user_revision():
        user_started.set()
        return await authoring.service.request(
            "c",
            authoring.query,
            context=authoring.context,
            direction="Keep my chosen layout",
            request_id="user-after-auto",
        )

    authoring.register.side_effect = register
    authoring.execute.side_effect = execute
    automatic = await authoring.service.request(
        "c",
        authoring.query,
        context=authoring.context,
        automatic=True,
        candidate={"html": auto_html},
    )
    await asyncio.wait_for(registration_started.wait(), 3)
    pending_user = asyncio.create_task(request_user_revision())
    await asyncio.wait_for(user_started.wait(), 3)
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(asyncio.shield(pending_user), 0.05)
    finish_registration.set()
    user = await asyncio.wait_for(pending_user, 3)
    automatic_result = await _settled(authoring, automatic)
    user_result = await _settled(authoring, user)
    assert automatic_result.status == "succeeded"
    assert user.expected_template_id == automatic_result.template_id
    assert user_result.status == "succeeded"
    assert authoring.view.template.html == user_html
    assert authoring.register.await_count == 2
    await authoring.service.stop()
