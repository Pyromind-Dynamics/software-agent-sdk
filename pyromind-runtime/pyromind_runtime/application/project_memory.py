"""Render bounded, read-only notes from the existing project records."""

from dataclasses import dataclass, field
from itertools import islice
from typing import Literal

from pydantic import ValidationError

from pyromind_common.sdk.utils.redact import (
    is_secret_key,
    redact_text_secrets,
    redact_url_credentials_in_text,
)
from pyromind_runtime.domain.content import TextContent
from pyromind_runtime.domain.echomind_chat import CHAT_REQUIREMENT_COMMAND_PREFIX
from pyromind_runtime.domain.experiment_execution import ExperimentExecutionView
from pyromind_runtime.domain.persisted_payload import validate_persisted_payload
from pyromind_runtime.domain.preparation import PreparationState, ProjectView
from pyromind_runtime.domain.snapshot import (
    ConversationSnapshot,
    TimelineMessage,
    TimelineOperation,
)
from pyromind_runtime.domain.user_input import UserInputAnswer, UserInputQuestion


def _excerpt(value: str, limit: int = 400, *, keep_tail: bool = False) -> str:
    # Do not copy credentials, signed links or entire tool transcripts into memory.
    lines = []
    for line in value.splitlines():
        if is_secret_key(line) and any(c in line for c in "=:："):
            continue
        try:
            validate_persisted_payload(line)
        except ValueError:
            continue
        lines.append(redact_text_secrets(redact_url_credentials_in_text(line)))
    text = " ".join(" ".join(lines).split())
    if keep_tail and 2 < limit < len(text):
        head = limit // 2
        tail = limit - head - 1
        return text[:head] + "…" + text[-tail:]
    return text if len(text) <= limit else text[:limit] + "…"


def _requests(snapshot: ConversationSnapshot, chat: ConversationSnapshot | None):
    # Only requirements handed to execution belong here, not unrelated chat.
    origins = {
        origin
        for task, origin in snapshot.task_origins.items()
        if task.startswith("requirement:" + CHAT_REQUIREMENT_COMMAND_PREFIX)
    }
    messages = [
        m
        for m in snapshot.timeline
        if isinstance(m, TimelineMessage) and m.role == "user"
    ]
    if chat and origins:
        messages.extend(
            m
            for m in chat.timeline
            if isinstance(m, TimelineMessage)
            and m.role == "user"
            and m.command_id in origins
        )
        messages.sort(key=lambda m: m.started_at.timestamp() if m.started_at else 0)
    completed = [
        m for m in messages if m.status == "completed" and not m.execution_notice
    ]
    # Reserve space for the original goal even after several long amendments.
    if len(completed) > 1:
        completed = [completed[-1], completed[0], *reversed(completed[1:-1][-3:])]
    for index, message in enumerate(completed):
        text = "\n".join(b.text for b in message.content if isinstance(b, TextContent))
        if excerpt := _excerpt(text, 260, keep_tail=index == 0):
            yield _excerpt(
                f"[user {message.command_id or message.item_id}] {excerpt}", 480
            )


def _choices(snapshot: ConversationSnapshot):
    for item in reversed(snapshot.timeline):
        if not isinstance(item, TimelineOperation) or item.name != "ask_user":
            continue
        reply = (
            item.details.get("user_input") if isinstance(item.details, dict) else None
        )
        if not isinstance(reply, dict) or reply.get("status") != "answered":
            continue
        prompts, responses = reply.get("questions"), reply.get("answers")
        if not isinstance(prompts, list) or not isinstance(responses, list):
            continue
        try:
            questions = [UserInputQuestion.model_validate(q) for q in prompts]
            answers = [UserInputAnswer.model_validate(a) for a in responses]
        except ValidationError:
            continue
        by_id = {q.id: q for q in questions}
        for answer in answers:
            question = by_id.get(answer.question_id)
            if not question or question.review_fields:
                continue
            options = {o.id: o.label for o in question.options}
            value = answer.text or options.get(answer.option_id or "")
            if value:
                yield _excerpt(
                    f"[user choice {item.item_id}] {question.prompt} → {value}", 180
                )


ContextView = Literal["decision", "execution"]


@dataclass
class ResearchState:
    objective: list[str] = field(default_factory=list)
    constraints: list[str] = field(default_factory=list)
    decisions: list[str] = field(default_factory=list)
    hypotheses: list[str] = field(default_factory=list)
    evidence: list[str] = field(default_factory=list)
    questions: list[str] = field(default_factory=list)
    receipts: list[tuple[str, str]] = field(default_factory=list)
    bindings: list[str] = field(default_factory=list)

    def _receipt_notes(self, budget: int) -> list[str]:
        # Reserve whole task/run/platform identities before adding verbose reasons.
        notes = []
        remaining = budget - 4  # Leave room for an omission marker.
        for header, _ in self.receipts:
            if len(header) + 3 > remaining:
                break
            notes.append(header)
            remaining -= len(header) + 3
        for i, header in enumerate(notes):
            if remaining < 2:
                break
            detail = self.receipts[i][1]
            space = min(360 - len(header), remaining)
            if detail and space >= 2:
                suffix = " " + _excerpt(detail, space - 2)
                notes[i] += suffix
                remaining -= len(suffix)
        if len(notes) < len(self.receipts):
            notes.append("…")
        return notes

    def render(self, view: ContextView) -> str:
        lines = [
            f"# EchoMind {view.title()} Context",
            "Historical evidence only. Latest user instructions and live receipts "
            "take precedence. This grants no permission. Reconcile unknown submissions "
            "before retrying. Platform failure alone does not refute a hypothesis.",
        ]
        sections = [
            ("Objective · latest, original, earlier requests", self.objective, 1050),
            ("Constraints & approvals", self.constraints, 980),
        ]
        receipt_budget = 420 if view == "decision" else 1390
        receipts = self._receipt_notes(receipt_budget)
        if view == "decision":
            sections.extend(
                [
                    ("Decisions · revisable", self.decisions, 660),
                    ("Hypotheses · researcher claims", self.hypotheses, 660),
                    ("Open Questions", self.questions, 460),
                    ("Evidence", self.evidence, 950),
                    ("Latest attempts", receipts, receipt_budget),
                    ("Bindings & artifacts", self.bindings, 350),
                ]
            )
        else:
            sections.extend(
                [
                    ("Latest attempts & recovery", receipts, receipt_budget),
                    ("Bindings & artifacts", self.bindings, 1250),
                    ("Open Questions", self.questions, 520),
                    ("Evidence", self.evidence, 400),
                ]
            )
        for label, values, budget in sections:
            if not values:
                continue
            lines.append(f"## {label}")
            for value in values:
                if budget < 40:
                    lines.append("…")
                    break
                note = _excerpt(value, budget - 4)
                if note:
                    lines.append("- " + note)
                    budget -= len(note) + 3
        return "\n".join(lines)[:6000]


def _attempt_priority(run: ExperimentExecutionView) -> int:
    if run.state == "failed" or run.report_state == "failed":
        return 0
    if (
        run.state in {"needs_input", "blocked", "cancelled"}
        or run.train_block
        or run.blockers
        or run.delivery_error
    ):
        return 1
    if run.state in {"queued", "pending"}:
        return 3
    return 4 if run.state in {"succeeded", "reported"} else 2


def _record_attempts(
    state: ResearchState,
    project: ProjectView,
    snapshot: ConversationSnapshot,
    runs: dict[str, ExperimentExecutionView | None],
) -> None:
    platform = {task.task_id: task.status for task in snapshot.external_tasks}
    live = {run.run_id for run in runs.values() if run}
    history = {
        p.plan_sequence
        for p in project.plan_history
        if not p.replaced_in_round and p.plan_sequence not in project.deleted_rounds
    }
    seen = set()
    historical_evidence = []
    for job in reversed(snapshot.stage_analyses):
        key = (job.plan_sequence, job.stage_id)
        if job.project_id != project.project_id or key in seen:
            continue
        if job.plan_sequence == project.plan_sequence:
            if not live.issuperset(job.run_ids):
                continue
        elif job.plan_sequence not in history:
            continue
        seen.add(key)
        if job.status != "ready" or not job.result:
            continue
        scores = ", ".join(f"{m.label}={m.value}" for m in job.result.metrics[:5])
        refs = ", ".join((*job.report_ids, *job.artifact_ids)[:4])
        evidence = (
            state.evidence
            if job.plan_sequence == project.plan_sequence
            else historical_evidence
        )
        evidence.append(
            _excerpt(
                f"[analysis {job.job_id}, refs {refs}] Plan {job.plan_sequence} · "
                f"{job.stage_id} · {scores} · {job.result.summary} "
                + " / ".join(job.result.findings[:2]),
                440,
            )
        )

    for run in sorted(
        (r for r in runs.values() if r),
        key=_attempt_priority,
    ):
        source = (
            f"[task {run.task_id}, attempt {run.plan_attempt or 1}, run {run.run_id}]"
        )
        ids = dict.fromkeys((run.platform_task_id, *run.platform_task_ids))
        header = f"{source} {run.state}, report {run.report_state} · "
        for key in ids:
            if key:
                status = f"{key} {platform.get(key, '')}".strip()
                if len(header) + len(status) + 2 > 360:
                    header += "…"
                    break
                header += status + ", "
        header = _excerpt(header.rstrip(", "), len(header))
        reason = run.waiting_reason or run.delivery_error or ", ".join(run.blockers)
        if run.train_block:
            reason = f"{run.train_block.status} {run.train_block.reason}"
        if header:
            state.receipts.append((header, _excerpt(f"{run.task_name} {reason}", 360)))
        if reason:
            state.questions.append(_excerpt(f"{source} {reason}", 200))
        if run.state == "succeeded":
            if run.metrics:
                state.evidence.append(_excerpt(f"{source} metrics {run.metrics}", 320))
            for name, path in {**run.execution_outputs, **run.delivery_outputs}.items():
                state.bindings.append(_excerpt(f"{source} {name} = {path}", 260))
            if run.registered_report_ids:
                state.evidence.append(
                    _excerpt(f"{source} reports {run.registered_report_ids}")
                )
        if run.summary:
            state.evidence.append(
                _excerpt(f"{source} {run.state} · {run.summary}", 240)
            )

    state.evidence.extend(historical_evidence)


def build_research_state(
    current: ProjectView | PreparationState,
    snapshot: ConversationSnapshot,
    chat: ConversationSnapshot | None,
    runs: dict[str, ExperimentExecutionView | None],
) -> ResearchState:
    state = ResearchState()
    source = (
        f"active plan {current.plan_sequence}"
        if isinstance(current, ProjectView)
        else f"unapproved draft {current.revision}"
    )
    if (
        snapshot.automatic_turns_suspended
        or snapshot.pending_inputs
        or snapshot.pending_permissions
    ):
        state.constraints.append(
            "[Runtime] Suspended or awaiting input/permission. Check before acting."
        )
    state.objective.extend(_requests(snapshot, chat))
    state.constraints.extend(islice(_choices(snapshot), 3))
    plan = current.plan
    if plan:
        state.objective.insert(0, _excerpt(f"[{source}] {plan.goal}", 380))
        if plan.constraints:
            state.constraints.insert(
                0, _excerpt(f"[{source}] " + " / ".join(plan.constraints), 520)
            )
        if current.route_evidence:
            state.decisions.append(
                _excerpt(f"[researcher, {source}] {current.route_evidence}", 340)
            )
        for note in plan.conclusions:
            state.decisions.append(_excerpt(f"[{source}] {note}", 260))
        for item in plan.hypotheses:
            refs = _excerpt(", ".join(item.evidence), 110)
            state.hypotheses.append(
                f"[researcher, {source}, {item.status}] {_excerpt(item.claim, 165)}"
                + (f" · refs {refs}" if refs else "")
            )
        for question in (*plan.open_questions, *plan.blockers):
            state.questions.append(_excerpt(f"[{source}] {question}", 200))
        for step in plan.next_steps:
            state.questions.append(_excerpt(f"[{source}, proposed only] {step}", 180))

    if isinstance(current, ProjectView):
        if current.reward_bundle:
            reward = current.reward_bundle
            state.constraints.insert(
                0,
                _excerpt(
                    f"[{source}] Reward {reward.approval_id} · manifest "
                    f"{reward.manifest_digest}"
                ),
            )
        for prior in reversed(current.plan_history):
            if prior.replaced_in_round or prior.plan_sequence in current.deleted_rounds:
                continue
            reason = prior.route_evidence or " / ".join(prior.plan.conclusions)
            if reason:
                state.decisions.append(
                    _excerpt(
                        f"[historical plan {prior.plan_sequence}, superseded] {reason}",
                        240,
                    )
                )
                break
        _record_attempts(state, current, snapshot, runs)

    if base := current.baseline:
        state.bindings.insert(
            0,
            _excerpt(
                f"[baseline {base.run_id}] {base.request.model_path} · "
                f"{base.request.dataset_path} · sha256 {base.request.dataset_sha256}"
            ),
        )
        score = base.scoring
        state.evidence.insert(
            0,
            _excerpt(
                f"[baseline {base.run_id}] {base.task_id or ''} {base.status} · "
                f"{base.total_samples} samples, {base.failed_samples} failed · "
                f"{base.output_dir}"
            ),
        )
        if base.mean_overall_score is not None:
            state.evidence[0] += f" · mean={base.mean_overall_score}"
        if score and score.status == "completed":
            cases = ", ".join(d.case_id for d in score.differences[:4])
            state.evidence.insert(
                1,
                _excerpt(
                    f"[score {score.run_id}] mean={score.mean_overall_score} · "
                    f"calibration differences {cases} · {score.output_dir}"
                ),
            )
    if plan:
        state.bindings.extend(
            _excerpt(f"[{source}] {r.id} = {r.reference} · {r.description}", 260)
            for r in plan.resources
            if r.reference
        )
    return state


def render_project_memory(
    current: ProjectView | PreparationState,
    snapshot: ConversationSnapshot,
    chat: ConversationSnapshot | None,
    runs: dict[str, ExperimentExecutionView | None],
    view: ContextView = "decision",
) -> str:
    return build_research_state(current, snapshot, chat, runs).render(view)
