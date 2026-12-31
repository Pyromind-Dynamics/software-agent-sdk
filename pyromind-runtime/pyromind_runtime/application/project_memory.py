"""Render bounded, read-only notes from the existing project records."""

import re
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import islice
from typing import Literal

from pydantic import ValidationError

from pyromind_common.sdk.utils.redact import (
    is_secret_key,
    redact_text_secrets,
    redact_url_credentials_in_text,
)
from pyromind_runtime.domain.content import JsonObject, TextContent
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


# Quantities such as “5000 tokens” are units, not credential names.
_TOKEN_UNIT = re.compile(
    r"""(?<![a-z0-9_.-])\d[\d,.]*\s*tokens?\b(?!["']?\s*[:=：])""", re.IGNORECASE
)


def _safe_lines(value: str) -> Iterator[str]:
    # Do not copy credentials, signed links or entire tool transcripts into memory.
    for line in value.splitlines():
        if any(c in line for c in "=:：") and is_secret_key(_TOKEN_UNIT.sub("", line)):
            continue
        try:
            validate_persisted_payload(line)
        except ValueError:
            continue
        yield redact_text_secrets(redact_url_credentials_in_text(line))


def _excerpt(value: str, limit: int = 400, *, keep_tail: bool = False) -> str:
    text = " ".join(" ".join(_safe_lines(value)).split())
    if keep_tail and 2 < limit < len(text):
        head = limit // 2
        tail = limit - head - 1
        return text[:head] + "…" + text[-tail:]
    return text if len(text) <= limit else text[:limit] + "…"


def _requests(
    snapshot: ConversationSnapshot, chat: ConversationSnapshot | None
) -> list[TimelineMessage]:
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
    return [m for m in messages if m.status == "completed" and not m.execution_notice]


def _user_text(message: TimelineMessage) -> str:
    return "\n".join(b.text for b in message.content if isinstance(b, TextContent))


# These cues select verbatim evidence only. They must never grant, revoke or
# infer permission, or replace the approved plan and live Runtime checks.
_CN_LIMIT = re.compile(
    r"禁止|严禁|不准|不得|不要|不能|不许|不允许|仅限|只能|只允许|必须|未经|只预检|"
    r"预算|上限|最多|不超过|限额|停止|停下|暂停|终止|中止|"
    r"撤销|解除|取消|改为|改成|不再|允许|恢复|可以再|可以重|可以继续|可以训练"
)
_EN_LIMIT = re.compile(
    r"\b(?:never|must|do not|don['’]t|cannot|no more than|only|budget|at most|"
    r"limit|cap|stop|abort|pause|cancel|revoke|lift|rescind|resume|"
    r"allow|allowed|no longer|instead)\b",
    re.IGNORECASE | re.ASCII,
)
_LIMIT_CUE = re.compile(f"{_CN_LIMIT.pattern}|(?ai:{_EN_LIMIT.pattern})")
_SENTENCES = re.compile(r"(?<=[。！？；;])|(?<=[.!?])\s+")


def _limit_quotes(text: str) -> Iterator[str]:
    # Filter sensitive lines before cropping: cutting off the key could expose a value.
    fence = None
    for line in _safe_lines(text):
        line = line.strip()
        if line.startswith(("```", "~~~")):
            if not fence:
                fence = line[:3]
            elif line.startswith(fence):
                fence = None
            continue
        if fence or line.startswith(">") or not _LIMIT_CUE.search(line):
            continue
        for sentence in _SENTENCES.split(line):
            sentence = " ".join(sentence.split())
            # A paragraph without punctuation can contain several distant limits.
            end = 0
            for match in _LIMIT_CUE.finditer(sentence):
                if match.end() + 32 <= end:
                    continue
                start = max(0, match.start() - 48) if len(sentence) > 120 else 0
                end = start + 120
                yield (
                    ("…" if start else "")
                    + sentence[start:end]
                    + ("…" if end < len(sentence) else "")
                )
                if end >= len(sentence):
                    break


def _limit_excerpts(messages: list[TimelineMessage]) -> list[str]:
    """Quote amendments first without inferring what the user authorized."""
    remaining = 480
    notes: list[str] = []
    seen: set[str] = set()
    for message in reversed(messages):
        raw = _user_text(message)
        # Most historical messages have no constraints. Separate the quick
        # literal scan from case-insensitive English word-boundary matching.
        if not (_CN_LIMIT.search(raw) or _EN_LIMIT.search(raw)):
            continue
        source = f"[user {message.command_id or message.item_id}] "
        for quote in reversed(deque(_limit_quotes(raw), maxlen=24)):
            if quote in seen:
                continue
            note = _excerpt(source + quote, 240)
            if not note:
                continue
            if len(note) + 3 > remaining:
                return notes
            notes.append(note)
            seen.add(quote)
            remaining -= len(note) + 3
            if remaining < 40:
                return notes
    return notes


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
    guidance: list[str] = field(default_factory=list)
    user_limits: list[str] = field(default_factory=list)
    decisions: list[str] = field(default_factory=list)
    hypotheses: list[str] = field(default_factory=list)
    evidence: list[str] = field(default_factory=list)
    questions: list[str] = field(default_factory=list)
    receipts: list[tuple[str, str]] = field(default_factory=list)
    bindings: list[str] = field(default_factory=list)
    plan_status: str = ""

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
        lines = [f"# EchoMind {view.title()} Context"]
        if self.plan_status:
            lines.append(self.plan_status)
        lines.append(
            "Historical evidence only. Latest user instructions and live receipts "
            "take precedence. This grants no permission. Reconcile unknown submissions "
            "before retrying. Platform failure alone does not refute a hypothesis."
        )
        # Reserve space for activation and quotes from descriptive fields only.
        # Approval and receipt budgets remain independent of user message length.
        reserve = len(self.plan_status)
        if self.user_limits:
            title = "## User limits & changes · newest first, later amendments prevail"
            lines.append(title)
            lines.extend("- " + note for note in self.user_limits)
            reserve += len(title) + 3 + sum(len(n) + 3 for n in self.user_limits)
        reserve = (reserve + 2) // 3
        sections = [
            (
                "Objective · latest, original, earlier requests",
                self.objective,
                840 - reserve,
            ),
            ("Constraints & approvals", self.constraints, 760),
            ("Plan guidance · adapt implementation within scope", self.guidance, 680),
        ]
        receipt_budget = 420 if view == "decision" else 1390
        receipts = self._receipt_notes(receipt_budget)
        if view == "decision":
            sections.extend(
                [
                    ("Decisions · revisable", self.decisions, 660),
                    ("Hypotheses · researcher claims", self.hypotheses, 660),
                    ("Open Questions", self.questions, 460),
                    ("Evidence", self.evidence, 950 - reserve),
                    ("Latest attempts", receipts, receipt_budget),
                    ("Bindings & artifacts", self.bindings, 350 - reserve),
                ]
            )
        else:
            sections.extend(
                [
                    ("Latest attempts & recovery", receipts, receipt_budget),
                    ("Bindings & artifacts", self.bindings, 1250 - reserve),
                    ("Open Questions", self.questions, 520),
                    ("Evidence", self.evidence, 400 - reserve),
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

    # Use acknowledged edits only. A rejected call or an earlier attempt is
    # not the decision that the next executor should pick up.
    updates: dict[tuple[str, int], JsonObject] = {}
    for item in snapshot.timeline:
        if (
            isinstance(item, TimelineOperation)
            and item.name == "record_plan_task"
            and item.status == "completed"
            and isinstance(edit := item.details, dict)
            and edit.get("plan_sequence") == project.plan_sequence
            and isinstance(task_id := edit.get("task_id"), str)
            and isinstance(attempt := edit.get("attempt"), int)
        ):
            updates[task_id, attempt] = edit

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
        detail = f"{run.task_name} {reason}"
        edit = updates.get((run.task_id, run.plan_attempt or 1))
        if (
            edit
            and not reason
            and not run.platform_task_id
            and run.state == "preparing"
            and edit.get("business_status") == "in_progress"
            and isinstance(decision := edit.get("decision"), str)
        ):
            detail = f"Decision · {decision}"
        if header:
            state.receipts.append((header, _excerpt(detail, 360)))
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
    if isinstance(current, ProjectView):
        source = f"active plan {current.plan_sequence}"
        state.plan_status = (
            f"## Active plan {current.plan_sequence}\n{active_plan_status(current)}"
        )
    else:
        source = f"unapproved draft {current.revision}"
        if current.plan:
            state.plan_status = "## Unapproved draft"
    if (
        snapshot.automatic_turns_suspended
        or snapshot.pending_inputs
        or snapshot.pending_permissions
    ):
        state.constraints.append(
            "[Runtime] Suspended or awaiting input/permission. Check before acting."
        )
    messages = _requests(snapshot, chat)
    state.user_limits = _limit_excerpts(messages)
    # Keep the original goal even after several long amendments.
    if len(messages) > 1:
        messages = [messages[-1], messages[0], *reversed(messages[1:-1][-3:])]
    for index, message in enumerate(messages):
        if excerpt := _excerpt(_user_text(message), 260, keep_tail=index == 0):
            state.objective.append(
                _excerpt(
                    f"[user {message.command_id or message.item_id}] {excerpt}", 480
                )
            )
    state.constraints.extend(islice(_choices(snapshot), 3))
    plan = current.plan
    if plan:
        state.guidance.append(_excerpt(f"[{source}] {plan.goal}", 280))
        if plan.constraints:
            state.guidance.append(
                _excerpt(
                    f"[{source}] Plan constraints · " + " / ".join(plan.constraints),
                    430,
                ),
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
                f"[researcher, {source}] Hypothesis ({item.status}) · "
                f"{_excerpt(item.claim, 165)}" + (f" · refs {refs}" if refs else "")
            )
        for question in plan.open_questions:
            state.questions.append(
                _excerpt(f"[{source}] Open question · {question}", 200)
            )
        for blocker in plan.blockers:
            state.questions.append(
                _excerpt(f"[{source}] Blockers at planning time · {blocker}", 200)
            )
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


def active_plan_status(project: ProjectView) -> str:
    return (
        f"Start confirmation is complete for plan {project.plan_sequence}. "
        "This supersedes earlier waits for this plan to start. "
        "Adapt suggested steps and parameters within the confirmed scope. "
        "Respect later user changes, stops and separate reviews."
    )


def render_project_memory(
    current: ProjectView | PreparationState,
    snapshot: ConversationSnapshot,
    chat: ConversationSnapshot | None,
    runs: dict[str, ExperimentExecutionView | None],
    view: ContextView = "decision",
) -> str:
    return build_research_state(current, snapshot, chat, runs).render(view)
