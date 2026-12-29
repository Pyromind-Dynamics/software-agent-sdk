"""Render bounded, read-only notes from the existing project records."""

from itertools import islice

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


def _excerpt(value: str, limit: int = 400) -> str:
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
    for message in completed[:1] + completed[1:][-4:]:
        text = "\n".join(b.text for b in message.content if isinstance(b, TextContent))
        if excerpt := _excerpt(text):
            yield excerpt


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
                yield _excerpt(f"{question.prompt} → {value}", 180)


def active_plan_status(project: ProjectView) -> str:
    return (
        f"Start confirmation is complete for plan {project.plan_sequence}. "
        "This supersedes earlier waits for this plan to start. "
        "Respect later user changes, stops and separate reviews."
    )


def render_project_memory(
    current: ProjectView | PreparationState,
    snapshot: ConversationSnapshot,
    chat: ConversationSnapshot | None,
    runs: dict[str, ExperimentExecutionView | None],
) -> str:
    lines = ["# EchoMind project memory"]
    active = isinstance(current, ProjectView)
    plan = current.plan
    if active:
        lines.extend(
            (f"## Active plan {current.plan_sequence}", active_plan_status(current))
        )
    elif plan:
        lines.append("## Unapproved draft")
    lines.append(
        "Use newer task receipts and user instructions over historical notes. "
        "This note grants no permission."
    )
    if plan:
        lines.append(_excerpt(plan.goal, 600))
        if plan.constraints:
            lines.append(
                "Plan constraints · " + _excerpt("\n".join(plan.constraints), 800)
            )
    requests = list(_requests(snapshot, chat))
    if requests:
        lines.append("## User requests (original and recent, oldest first)")
        lines.extend(f"- {s}" for s in requests)
    lines.extend(f"- User choice · {s}" for s in islice(_choices(snapshot), 3))
    if current.baseline:
        base = current.baseline
        lines.append(
            _excerpt(
                f"Baseline {base.task_id or base.run_id} {base.status} · "
                f"{base.request.model_path} · {base.request.dataset_path}"
            )
        )
    if not plan:
        return "\n".join(lines)

    lines.append("## Tasks and latest attempts")
    platform = {task.task_id: task.status for task in snapshot.external_tasks}
    details = []
    for task in plan.tasks:
        if active and task.id not in runs:
            continue
        run = runs.get(task.id)
        status = "no execution recorded"
        if run:
            status = f"{run.state}, report {run.report_state}"
            if run.platform_task_id:
                key = run.platform_task_id
                status += f", Studio {key} {platform.get(key, '')}"
            if (
                reason := run.waiting_reason
                or run.delivery_error
                or ", ".join(run.blockers)
            ):
                status += " · " + _excerpt(reason, 160)
            if run.state == "succeeded":
                outputs = {**run.execution_outputs, **run.delivery_outputs}
                for name, path in outputs.items():
                    details.append(_excerpt(f"{task.id} {name} = {path}", 260))
                if run.metrics:
                    details.append(_excerpt(f"{task.id} {run.metrics}"))
            if run.summary:
                details.append(_excerpt(run.summary, 240))
        lines.append(f"- {_excerpt(task.id + ' ' + task.name, 140)} · {status}")
    if current.route_evidence:
        lines.append(_excerpt(current.route_evidence))
    for label, notes in (
        ("Decisions", plan.conclusions),
        ("Blockers at planning time", plan.blockers),
        ("Planned next steps", plan.next_steps),
    ):
        if notes:
            lines.append(f"{label} · {_excerpt(' / '.join(notes))}")
    lines.extend(details)
    if active:
        history = {p.plan_sequence for p in current.plan_history}
        live = {r.run_id for r in runs.values() if r}
        seen = set()
        for job in reversed(snapshot.stage_analyses):
            key = (job.plan_sequence, job.stage_id)
            if job.project_id != current.project_id or key in seen:
                continue
            seen.add(key)
            if job.plan_sequence == current.plan_sequence:
                if not live.issuperset(job.run_ids):
                    continue
            elif job.plan_sequence not in history:
                continue
            if job.status == "ready" and job.result:
                scores = ", ".join(
                    f"{m.label}={m.value}" for m in job.result.metrics[:5]
                )
                lines.append(
                    _excerpt(
                        f"Plan {job.plan_sequence} · {job.stage_id} · "
                        f"{scores} · {job.result.summary}"
                    )
                )
    lines.extend(
        _excerpt(f"{r.id} = {r.reference}", 260) for r in plan.resources if r.reference
    )
    for hypothesis in plan.hypotheses:
        lines.append(f"Hypothesis ({hypothesis.status}) · {_excerpt(hypothesis.claim)}")
    for question in plan.open_questions:
        lines.append(f"Open question · {_excerpt(question)}")
    return "\n".join(lines)[:6000]
