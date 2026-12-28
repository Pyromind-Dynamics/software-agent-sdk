"""Independent, resumable presentation work with context-bound registration."""

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import AbstractContextManager
from typing import Protocol
from uuid import uuid4

from pydantic import JsonValue, ValidationError

from pyromind_runtime.application.dashboards import (
    DashboardHtmlError,
    dashboard_presentation_issues,
    validated_template,
)
from pyromind_runtime.application.echomind_observability import dashboard_activity
from pyromind_runtime.domain.base import utc_now
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.dashboard_authoring import (
    DashboardAuthoringJob,
    DashboardPresentationDraft,
    DashboardPresentationOrigin,
    dashboard_authoring_scope,
)
from pyromind_runtime.domain.dashboards import (
    DashboardContext,
    DashboardQuery,
    DashboardRegistration,
    DashboardRegistrationResult,
    DashboardReport,
    DashboardView,
)
from pyromind_runtime.domain.versions import fingerprint
from pyromind_runtime.ports.harness import ProjectPresentationError
from pyromind_runtime.ports.observability import ExecutionObserver


type DashboardAuthoringTool = Callable[[str, JsonObject], Awaitable[JsonObject]]
type DashboardAuthoringExecutor = Callable[
    [str, JsonObject, RequestContext, DashboardAuthoringTool], Awaitable[None]
]
type DashboardInspector = Callable[
    [str, DashboardQuery, RequestContext], Awaitable[DashboardView]
]
type DashboardReportReader = Callable[
    [str, DashboardQuery, RequestContext], Awaitable[DashboardReport]
]
type DashboardRegistrar = Callable[
    [str, DashboardRegistration, RequestContext], Awaitable[DashboardRegistrationResult]
]


class DashboardAuthoringStore(Protocol):
    def list_jobs(self, conversation_id: str) -> tuple[DashboardAuthoringJob, ...]: ...

    def get(self, conversation_id: str, job_id: str) -> DashboardAuthoringJob: ...

    def ensure(self, job: DashboardAuthoringJob) -> DashboardAuthoringJob: ...

    def save(self, job: DashboardAuthoringJob) -> DashboardAuthoringJob: ...

    def claim(
        self, conversation_id: str, job_id: str
    ) -> AbstractContextManager[bool]: ...


class _Superseded(Exception):
    pass


def _schema(value: JsonValue, depth: int = 0) -> JsonValue:
    if depth >= 6:
        return type(value).__name__
    if isinstance(value, dict):
        return {key: _schema(item, depth + 1) for key, item in sorted(value.items())}
    if isinstance(value, list):
        return [_schema(value[0], depth + 1)] if value else []
    if isinstance(value, int | float) and not isinstance(value, bool):
        return "number"
    return type(value).__name__


def _report_schema(report: DashboardReport | None) -> str | None:
    return fingerprint(_schema(report.data)) if report is not None else None


def _contract(view: DashboardView) -> str:
    return fingerprint(
        [
            view.context.stage_type,
            view.catalog.get("sdk_version"),
            view.catalog.get("contracts"),
            [metric.model_dump(mode="json") for metric in view.context.metrics],
        ]
    )


def _failure(code: str) -> JsonObject:
    return {"accepted": False, "error_code": code, "error": code}


def _failure_code(error: Exception) -> str:
    if isinstance(error, TimeoutError):
        return "runner_deadline"
    if isinstance(error, ProjectPresentationError) and error.code in {
        "presentation_deadline",
        "runner_deadline",
        "model_error",
        "model_aborted",
        "model_output_limit",
        "presentation_incomplete",
        "presentation_stage_unsupported",
        "presentation_reference_unavailable",
        "invalid_presentation",
        "presentation_revision_required",
        "invalid_html",
        "registration_attempts_exhausted",
        "presentation_not_inspected",
        "presentation_rejected",
        "invalid_arguments",
    }:
        return error.code
    return "generation_failed"


def _check_registration(
    scope: DashboardContext, query: DashboardQuery, arguments: JsonObject
) -> tuple[DashboardRegistration | None, tuple[str, ...]]:
    if scope.stage_type != "train" and arguments.get("metrics"):
        return None, (
            "metrics_train_only: Omit metrics and read the stage data from "
            "pyromind.getReport().",
        )
    try:
        payload = DashboardPresentationDraft.model_validate(arguments)
        request = DashboardRegistration(**query.model_dump(), **payload.model_dump())
        validated_template(scope, request)
        return request, dashboard_presentation_issues(scope, payload.html)
    except ValidationError:
        return None, (
            "invalid_presentation: Submit only html (up to 256 KiB), optional "
            "sdk_version (rsi-html-v1) and optional Train metric descriptors.",
        )
    except DashboardHtmlError as error:
        return None, (f"invalid_html: {error.repair}",)
    except ValueError:
        return None, (
            "invalid_html: Provide self-contained html, head, body and script "
            "using the injected pyromind SDK. Remove external links, forms and "
            "embeds. Use unique metric keys.",
        )


def _accepted(result: DashboardRegistrationResult) -> JsonObject:
    return {
        "accepted": True,
        **result.model_dump(mode="json", exclude={"template": {"html"}}),
    }


class DashboardAuthoringService:
    def __init__(
        self,
        store: DashboardAuthoringStore,
        *,
        inspect_dashboard: DashboardInspector,
        get_report: DashboardReportReader,
        register_dashboard: DashboardRegistrar,
        execute: DashboardAuthoringExecutor,
        observer: ExecutionObserver | None = None,
    ):
        self.store = store
        self._observer = observer
        self._inspect = inspect_dashboard
        self._get_report = get_report
        self._register = register_dashboard
        self._execute = execute
        self._semaphore = asyncio.Semaphore(2)
        self._tasks: dict[tuple[str, str], asyncio.Task[None]] = {}
        self._node_locks: dict[tuple[str, str], asyncio.Lock] = {}

    def _node_lock(self, conversation_id: str, node_id: str) -> asyncio.Lock:
        return self._node_locks.setdefault((conversation_id, node_id), asyncio.Lock())

    async def list_jobs(
        self, conversation_id: str
    ) -> tuple[DashboardAuthoringJob, ...]:
        return await asyncio.to_thread(self.store.list_jobs, conversation_id)

    async def request(
        self,
        conversation_id: str,
        query: DashboardQuery,
        *,
        context: RequestContext,
        direction: str = "",
        request_id: str | None = None,
        automatic: bool = False,
        candidate: JsonObject | None = None,
        candidate_origin: DashboardPresentationOrigin | None = None,
    ) -> DashboardAuthoringJob | None:
        async with self._node_lock(conversation_id, query.project_node_id):
            return await self._request(
                conversation_id,
                query,
                context=context,
                direction=direction,
                request_id=request_id,
                automatic=automatic,
                candidate=candidate,
                candidate_origin=candidate_origin,
            )

    async def _request(
        self,
        conversation_id: str,
        query: DashboardQuery,
        *,
        context: RequestContext,
        direction: str = "",
        request_id: str | None = None,
        automatic: bool = False,
        candidate: JsonObject | None = None,
        candidate_origin: DashboardPresentationOrigin | None = None,
    ) -> DashboardAuthoringJob | None:
        if len(direction) > 4000 or (request_id is not None and len(request_id) > 128):
            raise ValueError("Dashboard direction or request_id exceeds its limit")
        view: DashboardView | None = None
        if candidate is not None and candidate_origin is not None:
            view = await self._inspect(conversation_id, query, context)
            if (
                candidate_origin.config_version != view.context.config_version
                or candidate_origin.template_id
                != (view.template.id if view.template else None)
            ):
                candidate = None
        candidate = (
            DashboardPresentationDraft.model_validate(candidate).model_dump(mode="json")
            if candidate is not None
            else None
        )
        request_identity: list[object] = [query.model_dump(), direction, automatic]
        if candidate is not None:
            request_identity.append(fingerprint(candidate))
        request_fingerprint = fingerprint(request_identity)
        previous = await self.list_jobs(conversation_id)
        if request_id is not None and not automatic:
            existing = next(
                (
                    job
                    for job in previous
                    if job.trigger == "user" and job.request_id == request_id
                ),
                None,
            )
            if existing is not None:
                if existing.request_fingerprint != request_fingerprint:
                    raise ValueError(
                        "Dashboard request_id was used for another request"
                    )
                self._schedule(existing, context)
                return existing
        if view is None:
            view = await self._inspect(conversation_id, query, context)
        if view.context.phase != "research":
            raise ValueError("Published dashboard bindings are read-only")
        if view.context.conversation_id != conversation_id:
            raise ValueError("Dashboard conversation scope mismatch")
        report = await self._read_report(conversation_id, query, context, view)
        contract = _contract(view)
        report_schema = _report_schema(report)
        template_id = view.template.id if view.template else None
        if automatic and candidate is None and view.template is not None:
            issues = dashboard_presentation_issues(view.context, view.template.html)
            authored = next(
                (
                    job
                    for job in reversed(previous)
                    if job.status == "succeeded"
                    and job.project_id == view.context.project_id
                    and job.query.project_node_id == query.project_node_id
                    and job.template_id == template_id
                ),
                None,
            )
            changed = authored is not None and (
                authored.expected_config_version != view.context.config_version
                or authored.data_contract_fingerprint != contract
                or (
                    report_schema is not None
                    and authored.report_schema_fingerprint != report_schema
                )
            )
            first_report = authored is None and report_schema is not None
            if not issues and not changed and not first_report:
                return None
        automatic_identity = (
            [
                "automatic_candidate",
                dashboard_authoring_scope(view.context),
                view.context.config_version,
                fingerprint(candidate),
            ]
            if candidate is not None
            else [
                "automatic",
                dashboard_authoring_scope(view.context),
                view.context.config_version,
                template_id,
                contract,
                report_schema,
            ]
        )
        identity = fingerprint(
            automatic_identity
            if automatic
            else ["user", conversation_id, request_id or str(uuid4())]
        )
        job = await asyncio.to_thread(
            self.store.ensure,
            DashboardAuthoringJob(
                job_id=str(uuid4()),
                conversation_id=conversation_id,
                project_id=view.context.project_id,
                query=query,
                direction=direction,
                trigger="automatic" if automatic else "user",
                request_id=request_id,
                identity=identity,
                request_fingerprint=request_fingerprint,
                expected_scope=view.context,
                expected_config_version=view.context.config_version,
                expected_template_id=template_id,
                data_contract_fingerprint=contract,
                report_schema_fingerprint=report_schema,
                candidate=candidate,
            ),
        )
        # The durable store decides priority. Release a local model worker
        # only after the old job has actually been superseded.
        for old in previous:
            if (
                old.trigger == "automatic"
                and old.job_id != job.job_id
                and old.query.project_node_id == query.project_node_id
                and old.status in {"queued", "running"}
                and (task := self._tasks.get((conversation_id, old.job_id)))
            ):
                current = await asyncio.to_thread(
                    self.store.get, conversation_id, old.job_id
                )
                if current.status == "superseded":
                    task.cancel()
        self._schedule(job, context)
        return job

    async def resume(
        self, conversation_id: str, context: RequestContext
    ) -> tuple[DashboardAuthoringJob, ...]:
        jobs = await self.list_jobs(conversation_id)
        for job in jobs:
            self._schedule(job, context)
        return jobs

    async def stop(self) -> None:
        tasks = tuple(self._tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def _schedule(self, job: DashboardAuthoringJob, context: RequestContext) -> None:
        key = (job.conversation_id, job.job_id)
        if job.status not in {"queued", "running"} or key in self._tasks:
            return
        task = asyncio.create_task(self._run(job, context))
        self._tasks[key] = task
        task.add_done_callback(lambda _: self._tasks.pop(key, None))

    async def _save(
        self, job: DashboardAuthoringJob, **updates: object
    ) -> DashboardAuthoringJob:
        return await asyncio.to_thread(
            self.store.save,
            job.model_copy(update={**updates, "updated_at": utc_now()}),
        )

    async def _read_report(
        self,
        conversation_id: str,
        query: DashboardQuery,
        context: RequestContext,
        view: DashboardView,
    ) -> DashboardReport | None:
        if not view.context.report_ready:
            return None
        try:
            return await self._get_report(conversation_id, query, context)
        except Exception:
            return None

    async def _guard(
        self, job: DashboardAuthoringJob, context: RequestContext
    ) -> DashboardView:
        stored = await asyncio.to_thread(
            self.store.get, job.conversation_id, job.job_id
        )
        if stored.status == "superseded":
            raise _Superseded("newer_request")
        try:
            view = await self._inspect(job.conversation_id, job.query, context)
        except (ValueError, PermissionError, FileNotFoundError) as error:
            raise _Superseded("scope_unavailable") from error
        if (
            view.context.phase != "research"
            or dashboard_authoring_scope(view.context)
            != dashboard_authoring_scope(job.expected_scope)
            or view.context.config_version != job.expected_config_version
            or (view.template.id if view.template else None) != job.expected_template_id
        ):
            raise _Superseded("scope_changed")
        return view

    async def _run(self, job: DashboardAuthoringJob, context: RequestContext) -> None:
        with self.store.claim(job.conversation_id, job.job_id) as claimed:
            if not claimed:
                return
            try:
                async with self._semaphore:
                    job = await asyncio.to_thread(
                        self.store.get, job.conversation_id, job.job_id
                    )
                    if job.status not in {"queued", "running"}:
                        return
                    view = await self._guard(job, context)
                    job = await self._save(job, status="running", error_code=None)
                    if job.status != "running":
                        return
                    with dashboard_activity(
                        self._observer,
                        view.context,
                        "Dashboard Revision"
                        if job.trigger == "user"
                        else "Dashboard Generation",
                        {
                            "trigger": job.trigger,
                            "report_ready": view.context.report_ready,
                            "has_template": view.template is not None,
                            "has_draft": job.candidate is not None,
                            "prior_attempts": job.attempts,
                        },
                    ) as (parent, result):
                        await self._author(job, view, context, parent, result)
            except asyncio.CancelledError:
                latest = await asyncio.to_thread(
                    self.store.get, job.conversation_id, job.job_id
                )
                if latest.status in {"queued", "running"}:
                    await self._save(latest, status="queued", error_code="interrupted")
                raise
            except _Superseded as error:
                latest = await asyncio.to_thread(
                    self.store.get, job.conversation_id, job.job_id
                )
                await self._save(latest, status="superseded", error_code=str(error))
            except Exception as error:
                latest = await asyncio.to_thread(
                    self.store.get, job.conversation_id, job.job_id
                )
                if latest.status in {"queued", "running"}:
                    await self._save(
                        latest, status="failed", error_code=_failure_code(error)
                    )

    async def _author(
        self,
        job: DashboardAuthoringJob,
        view: DashboardView,
        context: RequestContext,
        parent: str | None,
        result: JsonObject,
    ) -> None:
        report = await self._read_report(job.conversation_id, job.query, context, view)
        evidence: JsonObject = {
            "job_id": job.job_id,
            "direction": job.direction,
            "context": view.context.model_dump(mode="json"),
            "catalog": view.catalog,
            "current_template": view.template.model_dump(mode="json")
            if view.template is not None
            else None,
            "report": report.model_dump(mode="json") if report is not None else None,
            "report_unavailable": None if report is not None else "source_unavailable",
            "registration_attempts_remaining": 3 - job.attempts,
            "candidate": job.candidate,
        }
        if job.presentation_issues:
            evidence["registration_feedback"] = {
                "accepted": False,
                "presentation_issues": list(job.presentation_issues),
            }
        registered: DashboardRegistrationResult | None = None

        async def dispatch(action: str, arguments: JsonObject) -> JsonObject:
            nonlocal job, registered
            if action == "inspect_dashboard":
                return evidence if not arguments else _failure("invalid_arguments")
            if action != "register_dashboard":
                return _failure("unsupported_presentation_action")
            async with self._node_lock(job.conversation_id, job.query.project_node_id):
                if registered is not None:
                    return _accepted(registered)
                if job.status == "superseded":
                    return _failure("presentation_superseded")
                if job.attempts >= 3:
                    return _failure("registration_attempts_exhausted")
                current = await self._guard(job, context)
                request, issues = _check_registration(
                    current.context, job.query, arguments
                )
                job = await self._save(
                    job,
                    attempts=job.attempts + 1,
                    presentation_issues=issues or job.presentation_issues,
                )
                if request is None or issues:
                    feedback = _failure(
                        "invalid_presentation"
                        if request is None
                        else "presentation_revision_required"
                    )
                    feedback["presentation_issues"] = list(issues)
                    evidence["registration_feedback"] = feedback
                    evidence["registration_attempts_remaining"] = 3 - job.attempts
                    return feedback
                await self._guard(job, context)
                registered = await self._register(job.conversation_id, request, context)
                final_scope = (
                    current.context.model_copy(
                        update={"metrics": registered.template.metrics}
                    )
                    if registered.template.metrics
                    else current.context
                )
                final_view = current.model_copy(update={"context": final_scope})
                job = await self._save(
                    job,
                    status="succeeded",
                    template_id=registered.template.id,
                    error_code=None,
                    presentation_issues=(),
                    data_contract_fingerprint=_contract(final_view),
                    report_schema_fingerprint=_report_schema(report),
                )
                return _accepted(registered)

        async def tool(action: str, arguments: JsonObject) -> JsonObject:
            nonlocal job
            registering = action == "register_dashboard"
            title = (
                f"Register Dashboard · Attempt {job.attempts + 1}"
                if registering
                else "Inspect Dashboard"
            )
            with dashboard_activity(
                self._observer if parent else None,
                view.context,
                title,
                {"report_ready": report is not None, "attempt": job.attempts + 1},
                parent=parent,
            ) as (_, outputs):
                try:
                    response = await dispatch(action, arguments)
                except _Superseded as error:
                    job = await self._save(
                        job, status="superseded", error_code=str(error)
                    )
                    response = _failure("presentation_superseded")
                result.update(attempts=job.attempts, state=job.status)
                if registering:
                    outputs["accepted"] = response.get("accepted") is True
                    outputs["issue_count"] = len(job.presentation_issues)
                else:
                    outputs["has_template"] = view.template is not None
                if "error_code" in response:
                    outputs["error_category"] = response["error_code"]
                return response

        if job.candidate is not None and job.attempts == 0:
            await tool("register_dashboard", job.candidate)
            if registered is not None or job.status == "superseded":
                return

        for _ in range(3):
            before = job.attempts
            await self._execute(job.conversation_id, evidence, context, tool)
            if registered is not None or job.status == "superseded":
                return
            if job.attempts == before or job.attempts >= 3:
                break
        result.update(state="failed", attempts=job.attempts)
        await self._save(
            job,
            status="failed",
            error_code="registration_attempts_exhausted"
            if job.attempts >= 3
            else "presentation_not_registered",
        )
