from __future__ import annotations

import base64
import json
import logging
import os
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from threading import RLock
from time import monotonic, time_ns

from opentelemetry.context import Context
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExportResult
from opentelemetry.trace import (
    Span,
    format_span_id,
    format_trace_id,
    set_span_in_context,
)

from pyromind_runtime.domain.context import ExecutionTrace
from pyromind_runtime.ports.observability import (
    CheckpointObservation,
    ExecutionObservation,
    ObservationGroup,
)


logger = logging.getLogger(__name__)


class _LocalFailureExporter(OTLPSpanExporter):
    def __init__(self, base_url: str, public: str, secret: str, log_path: Path):
        auth = base64.b64encode(f"{public}:{secret}".encode()).decode()
        super().__init__(
            endpoint=f"{base_url.rstrip('/')}/api/public/otel/v1/traces",
            headers={
                "Authorization": f"Basic {auth}",
                "x-langfuse-ingestion-version": "4",
            },
            timeout=2,
        )
        self._log_path = log_path

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        try:
            result = super().export(spans)
        except Exception:
            result = SpanExportResult.FAILURE
        if result is SpanExportResult.FAILURE:
            try:
                self._log_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                descriptor = os.open(
                    self._log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600
                )
                with os.fdopen(descriptor, "a") as stream:
                    stream.write(json.dumps({"reason": "python_export_failed"}) + "\n")
            except OSError:
                logger.error("Unable to save Python observation export failure")
        return result


_WORKFLOW_NAMES = {
    "init": "Init · Baseline Evaluation",
    "dataset": "Dataset · Data Preparation",
    "plan": "Plan · Training Plan",
    "preparation": "Preparation · Task Setup",
    "reward": "Reward · Reward Design",
    "train": "Train · Training Workflow",
    "eval": "Eval · Evaluation Workflow",
    "project": "Project · Project Workflow",
}
_MAX_GROUPS = 2048


@dataclass(slots=True)
class _Branch:
    span: Span
    trace_name: str
    started_ns: int
    root: bool
    # An open submission/publication can own multiple browser checks (retries).
    phases: dict[str, Span] = field(default_factory=dict)

    def finish(self, status: str, ended_ns: int, result: dict | None = None) -> None:
        for phase in self.phases.values():
            phase.set_attribute(
                "langfuse.observation.output", json.dumps({"status": "interrupted"})
            )
            phase.end(end_time=ended_ns)
        self.phases.clear()
        if not self.span.is_recording():
            return
        ended_ns = max(ended_ns, self.started_ns)
        output = {
            "status": status,
            "elapsed_ms": round((ended_ns - self.started_ns) / 1_000_000),
        }
        for key in ("selected_step", "has_selected_model", "report_ready", "run_id"):
            if result is not None and type(result.get(key)) in (bool, int):
                output[key] = result[key]
        payload = json.dumps(output)
        self.span.set_attribute("langfuse.observation.output", payload)
        if self.root:
            self.span.set_attribute("langfuse.trace.output", payload)
        if status in ("error", "failed"):
            self.span.set_attribute("langfuse.observation.level", "ERROR")
        self.span.end(end_time=ended_ns)


@dataclass(slots=True)
class _Activity:
    span: Span
    detail: ExecutionObservation | None
    trace_name: str
    branch: _Branch | None = None
    is_child: bool = False
    keep_open: bool = False


class LangfuseExecutionObserver:
    def __init__(self, provider: TracerProvider):
        self._provider = provider
        self._tracer = provider.get_tracer("pyromind-product-runtime")
        self._spans: dict[tuple[str, str], _Activity] = {}
        # Retain ended parents for late report exports. Scope keys never leave
        # this process. No credentials or runner payloads are kept here.
        self._lock = RLock()
        self._groups: OrderedDict[tuple[str, ObservationGroup], _Branch] = OrderedDict()
        self._stages: OrderedDict[tuple[str, str, str], ObservationGroup] = (
            OrderedDict()
        )

    def bind_checkpoint_stage(
        self, conversation_id: str, training_run: str, stage: ObservationGroup
    ) -> None:
        with self._lock:
            key = conversation_id, training_run, stage.stage_id
            # A recovered worker may report before the project watch is read
            # back. Adopt its existing root and checkpoint branches atomically
            # so a live submission keeps its browser children and its end time.
            pending = ObservationGroup.checkpoint(training_run, stage.stage_id)
            if (
                key not in self._stages
                and (conversation_id, pending) in self._groups
                and (conversation_id, stage) not in self._groups
            ):
                root = self._groups.pop((conversation_id, pending))
                self._groups[conversation_id, stage] = root
                for owner, group in tuple(self._groups):
                    if (
                        owner == conversation_id
                        and group.training_run == training_run
                        and group.stage_id == stage.stage_id
                        and group.step is not None
                        and not group.scope
                    ):
                        bound = replace(
                            group, scope=stage.scope, plan_sequence=stage.plan_sequence
                        )
                        self._groups[owner, bound] = self._groups.pop((owner, group))
            self._stages[key] = stage
            self._stages.move_to_end(key)
            if len(self._stages) > _MAX_GROUPS:
                self._stages.popitem(last=False)

    @staticmethod
    def _attributes(
        span: Span, conversation: str, trace_name: str, stage: str, *, root: bool
    ) -> None:
        span.set_attributes(
            {
                "langfuse.trace.name": trace_name,
                "session.id": conversation,
                "langfuse.session.id": conversation,
                "langfuse.observation.metadata.conversation_id": conversation,
            }
        )
        if stage:
            span.set_attribute("langfuse.observation.metadata.stage_kind", stage)
            if root:
                span.set_attribute("langfuse.trace.metadata.stage_kind", stage)
        user_name = os.getenv("PYROMIND_OBSERVABILITY_USER_NAME", "").strip()
        if user_name:
            span.set_attribute("langfuse.observation.metadata.user_name", user_name)
        environment = os.getenv("LANGFUSE_TRACING_ENVIRONMENT")
        if environment:
            span.set_attribute("langfuse.environment", environment)
        if os.getenv("PYROMIND_OBSERVABILITY_RUN_KIND") == "scripted_test":
            span.set_attribute("langfuse.trace.tags", ["scripted-test"])
            span.set_attribute(
                "langfuse.observation.metadata.run_kind", "scripted_test"
            )

    def _group(self, conversation: str, group: ObservationGroup, start: int) -> _Branch:
        # All lookups are explicit. Concurrent attempts and different conversations
        # must never inherit whichever OTel context happens to be current.
        root = replace(group, step=None, attempt=None)
        if group.training_run:
            root = self._stages.get(
                (conversation, group.training_run, group.stage_id), root
            )
        checkpoint = group.step is not None
        key = (
            conversation,
            (
                replace(group, scope=root.scope, plan_sequence=root.plan_sequence)
                if checkpoint
                else root
            ),
        )
        if branch := self._groups.get(key):
            self._groups.move_to_end(key)
            return branch
        parent = self._group(conversation, root, start) if checkpoint else None
        trace_name = _WORKFLOW_NAMES[root.stage_kind]
        name = trace_name
        inputs: dict[str, str | int] = {"stage": root.stage_kind}
        if root.plan_sequence is not None:
            inputs["plan_sequence"] = root.plan_sequence
        if group.step is not None:
            attempt = group.attempt or 1
            inputs.update(step=group.step, attempt=attempt)
            name = f"Eval · Checkpoint {group.step}"
            if attempt > 1:
                name += f" · Attempt {attempt}"
        span = self._tracer.start_span(
            name,
            start_time=start,
            context=set_span_in_context(parent.span, Context())
            if parent
            else Context(),
        )
        self._attributes(
            span, conversation, trace_name, root.stage_kind, root=not parent
        )
        payload = json.dumps(inputs)
        span.set_attributes(
            {
                "langfuse.observation.type": "chain",
                "langfuse.observation.input": payload,
                "langfuse.observation.metadata.activity_role": "checkpoint"
                if parent
                else "workflow",
            }
        )
        if parent:
            span.set_attribute(
                "langfuse.observation.metadata.checkpoint_step", int(inputs["step"])
            )
            span.set_attribute(
                "langfuse.observation.metadata.attempt", int(inputs["attempt"])
            )
        else:
            span.set_attribute("langfuse.trace.input", payload)
        branch = _Branch(span, trace_name, start, parent is None)
        self._groups[key] = branch
        if len(self._groups) > _MAX_GROUPS:
            self._groups.popitem(last=False)[1].finish(
                "observation_window_closed", time_ns()
            )
        return branch

    def group_trace(
        self,
        conversation_id: str,
        group: ObservationGroup,
        started_at_ns: int | None = None,
    ) -> ExecutionTrace:
        with self._lock:
            branch = self._group(conversation_id, group, started_at_ns or time_ns())
            return _trace(branch.span, group.stage_kind, branch.trace_name)

    def start(self, conversation_id: str, run_id: str) -> ExecutionTrace:
        return self.start_named(
            conversation_id, run_id, name="Business user turn", stage_kind=""
        )

    def start_named(
        self,
        conversation_id: str,
        run_id: str,
        *,
        name: str,
        stage_kind: str,
        activity_role: str = "user_turn",
        checkpoint: CheckpointObservation | None = None,
        activity: ExecutionObservation | None = None,
    ) -> ExecutionTrace:
        key = (conversation_id, run_id)
        with self._lock:
            if active := self._spans.get(key):
                return _trace(active.span, stage_kind, active.trace_name)
            detail = activity or checkpoint
            start = detail.started_at_ns if detail else None
            branch = None
            parent = None
            if detail and detail.group:
                branch = self._group(conversation_id, detail.group, start or time_ns())
                parent = branch
            elif detail and detail.parent_run_id:
                parent = self._spans.get((conversation_id, detail.parent_run_id))
            trace_name = parent.trace_name if parent else name
            parent_span = parent.span if parent else None
            keep_open = False
            span = None
            if branch and checkpoint:
                if activity_role == "checkpoint_report_validation":
                    owner = (
                        "checkpoint_submission"
                        if checkpoint.inputs.get("report_type") == "placeholder"
                        else "checkpoint_publish"
                    )
                    parent_span = branch.phases.get(owner, parent_span)
                elif activity_role in ("checkpoint_submission", "checkpoint_publish"):
                    # Reuse the live phase rather than exporting an Update leaf.
                    span = branch.phases.pop(activity_role, None)
                    keep_open = checkpoint.outputs.get("state") in (
                        "waiting",
                        "running",
                    )
            if span is None:
                span = self._tracer.start_span(
                    name,
                    start_time=start,
                    context=set_span_in_context(parent_span, Context())
                    if parent_span
                    else Context(),
                )
            if branch and keep_open:
                branch.phases[activity_role] = span
            self._attributes(
                span, conversation_id, trace_name, stage_kind, root=not parent
            )
            observation_type = "span" if parent else "agent"
            if activity_role == "workflow_tool" and detail:
                observation_type = "tool"
                span.set_attribute("langfuse.observation.metadata.tool_name", name)
                span.set_attribute(
                    "langfuse.observation.metadata.action", str(detail.inputs["action"])
                )
            span.set_attributes(
                {
                    "langfuse.observation.type": observation_type,
                    "langfuse.observation.metadata.run_id": run_id,
                    "langfuse.observation.metadata.scope": (
                        "product dispatch through harness completion"
                        if activity_role == "user_turn"
                        else "local checkpoint worker"
                        if checkpoint
                        else "workflow lifecycle"
                    ),
                    "langfuse.observation.metadata.activity_role": activity_role,
                }
            )
            if detail is not None:
                payload = json.dumps(detail.inputs)
                step = detail.inputs.get("step")
                # Children must not overwrite a root's inputs or final outcome.
                scopes = (
                    ("observation",)
                    if parent or activity_role == "user_turn"
                    else ("observation", "trace")
                )
                for scope in scopes:
                    span.set_attribute(f"langfuse.{scope}.input", payload)
                    if type(step) is int:
                        span.set_attribute(
                            f"langfuse.{scope}.metadata.checkpoint_step", step
                        )
            self._spans[key] = _Activity(
                span, detail, trace_name, branch, bool(parent), keep_open
            )
            return _trace(span, stage_kind, trace_name)

    def finish(self, conversation_id: str, run_id: str, status: str) -> None:
        with self._lock:
            active = self._spans.pop((conversation_id, run_id), None)
            if active is not None:
                self._finish(active, status)

    @staticmethod
    def _finish(active: _Activity, status: str) -> None:
        if active.keep_open:
            return
        span, detail = active.span, active.detail
        if detail is not None:
            output = {
                "status": status,
                "elapsed_ms": round((monotonic() - detail.started) * 1000),
                **detail.outputs,
            }
            user_turn = detail.inputs.get("activity") == "user_turn"
            if user_turn:
                output["execution_status"] = (
                    "completed" if status in {"idle", "completed"} else status
                )
                output["business_result"] = "not_evaluated_by_observer"
            payload = json.dumps(output)
            span.set_attribute("langfuse.observation.output", payload)
            if not user_turn and not active.is_child:
                span.set_attribute("langfuse.trace.output", payload)
            if (
                output.get("state") == "failed"
                or status in {"error", "failed"}
                or output.get("phase")
                in (
                    "failed",
                    "script_validation_failed",
                )
            ):
                span.set_attribute("langfuse.observation.level", "ERROR")
                span.set_attribute(
                    "langfuse.observation.status_message",
                    str(output.get("error_category") or output.get("phase") or status),
                )
        else:
            span.set_attribute(
                "langfuse.observation.output",
                json.dumps(
                    {
                        "status": status,
                        "execution_status": (
                            "completed" if status in {"idle", "completed"} else status
                        ),
                        "business_result": "not_evaluated_by_observer",
                    }
                ),
            )
        end = (detail.ended_at_ns if detail else None) or time_ns()
        span.end(end_time=end)
        if active.branch and detail and detail.closes_group:
            if detail.outputs.get("state") == "failed":
                status = "failed"
            active.branch.finish(status, end, detail.outputs)

    def close(self) -> None:
        with self._lock:
            for conversation_id, run_id in tuple(self._spans):
                self.finish(conversation_id, run_id, "server_closed_before_completion")
            for branch in reversed(self._groups.values()):
                branch.finish("server_closed_before_completion", time_ns())
            self._groups.clear()
            self._stages.clear()
        self._provider.force_flush(timeout_millis=2500)
        self._provider.shutdown()


def _trace(span: Span, stage: str, name: str) -> ExecutionTrace:
    context = span.get_span_context()
    return ExecutionTrace(
        trace_id=format_trace_id(context.trace_id),
        parent_span_id=format_span_id(context.span_id),
        stage_kind=stage or None,
        trace_name=name,
    )


def build_execution_observer(root: Path) -> LangfuseExecutionObserver | None:
    if os.getenv("LANGFUSE_TRACING_ENABLED", "").lower() == "false":
        return None
    base = os.getenv("LANGFUSE_BASE_URL") or os.getenv("LANGFUSE_HOST")
    public = os.getenv("LANGFUSE_PUBLIC_KEY")
    secret = os.getenv("LANGFUSE_SECRET_KEY")
    if not (base and public and secret):
        return None
    provider = TracerProvider(resource=Resource.create({"service.name": "pyromind"}))
    provider.add_span_processor(
        BatchSpanProcessor(
            _LocalFailureExporter(
                base, public, secret, root / "observability-failures.jsonl"
            ),
            max_queue_size=64,
            max_export_batch_size=16,
            schedule_delay_millis=500,
            export_timeout_millis=2500,
        )
    )
    return LangfuseExecutionObserver(provider)
