from dataclasses import replace
from functools import partial
from typing import Literal

import pytest

from pyromind_runtime.application.conversation_runtime import ConversationRuntime
from pyromind_runtime.application.preparation import Preparations
from pyromind_runtime.application.project_memory import render_project_memory
from pyromind_runtime.domain.capabilities import HarnessCapabilities
from pyromind_runtime.domain.content import TextContent
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.events import ProductEvent
from pyromind_runtime.domain.experiment_execution import ExperimentExecutionView
from pyromind_runtime.domain.experiment_plans import (
    ExperimentContext,
    ResearchHypothesis,
)
from pyromind_runtime.domain.preparation import ProjectView, SetPreparationPlan
from pyromind_runtime.domain.snapshot import (
    ConversationSnapshot,
    TimelineMessage,
    TimelineOperation,
)
from pyromind_runtime.domain.stage_analysis import (
    StageAnalysisJob,
    StageAnalysisMetric,
    StageAnalysisResult,
)
from pyromind_runtime.ports.harness import DelegatedRole, SessionSpec

from .fake_adapter import FakeAdapter
from .test_iteration_plan import next_request
from .test_preparation import (
    preparation_setup as preparation_setup,
    ready_request as ready_request,
)


async def test_memory_follows_confirmed_plan_user_changes_and_latest_attempt(
    preparation_setup, ready_request, tmp_path, pi_stop_session
):
    db, owner, policy = preparation_setup
    owner = owner.model_copy(update={"profile_id": "echomind"})
    cid = owner.conversation_id
    context = RequestContext(user_id=owner.user_id, profile_id=owner.profile_id)
    root = tmp_path / "conversations"
    runtime = ConversationRuntime(root, FakeAdapter(), preparation_store=db)

    def user(conversation, command, text):
        runtime._store(conversation).append(
            ProductEvent(
                conversation_id=conversation,
                type="message.completed",
                payload={
                    "message_id": command,
                    "command_id": command,
                    "role": "user",
                    "content": [{"type": "text", "text": text}],
                },
            )
        )

    try:
        await runtime.create_conversation(
            SessionSpec(
                conversation_id=cid,
                user_id=context.user_id,
                workspace_root=str(root / cid),
                profile_id=context.profile_id,
                preparation_policy=policy,
                delegated_roles=(DelegatedRole(name="eval"),),
                tool_allowlist=("set_preparation_plan", "set_iteration_plan"),
            ),
            context,
        )
        product = runtime._store(cid)
        user(cid, "original", "目标是提高准确率\nWANDB_API_KEY=not-a-real-secret")
        adapter, session = pi_stop_session
        adapter.set_preparation_handler(
            runtime.preparation_call,
            runtime.preparation_revision,
            project_memory=runtime.project_memory,
            execution_memory=partial(runtime.project_memory, view="execution"),
        )
        session.session_id = cid
        session.context = context
        for view in ("decision", "execution"):
            with pytest.raises(PermissionError):
                await adapter._runner_request(session, "project.memory", {"view": view})
        session.config.update(
            profile_id="echomind", tool_allowlist=["set_preparation_plan"]
        )
        initial = await adapter._runner_request(session, "project.memory", {})
        assert "目标是提高准确率" in initial and "not-a-real-secret" not in initial
        for view in ("decision", "execution"):
            session.context = replace(context, user_id="other")
            with pytest.raises(PermissionError):
                await adapter._runner_request(session, "project.memory", {"view": view})
            session.context = context

        service = Preparations(db)
        proposal = ready_request.model_dump(mode="json")
        proposal["plan"].update(
            hypotheses=[
                {"claim": "Longer context may improve recall."},
                {
                    "claim": "HUD explains errors",
                    "status": "refuted",
                    "evidence": ["sample-32"],
                },
            ],
            open_questions=[
                "How does latency change?",
                "How often do labels conflict?",
            ],
            conclusions=["Try balanced labels"],
        )
        first = service.set_plan(
            owner, SetPreparationPlan.model_validate(proposal), policy, 0
        )
        for view in ("decision", "execution"):
            awaiting = await adapter._runner_request(
                session, "project.memory", {"view": view}
            )
            assert "Unapproved draft" in awaiting
            assert "confirmation is complete" not in awaiting
        project = db.activate(owner, first.revision, "approve")
        run = ExperimentExecutionView(
            project_id=project.project_id,
            plan_sequence=project.plan_sequence,
            task_id="first",
            task_name="Evaluate",
            stage_id="evaluation",
            role_id="main",
            run_id="try1",
            plan_attempt=1,
            state="failed",
            platform_task_id="701",
            report_state="not_started",
        )
        runtime._record_execution(product, run)
        previous = await runtime.project_memory(cid, context)
        activation = f"Start confirmation is complete for plan {project.plan_sequence}."
        assert activation in previous and "Unapproved draft" not in previous
        assert "Hypothesis (untested) · Longer context may improve recall." in previous
        assert "Open question · How does latency change?" in previous
        assert "701" in previous and "failed" in previous
        assert "Decision Context" in previous and "refuted" in previous
        assert "sample-32" in previous and "HUD explains errors" in previous
        assert "How often do labels conflict?" in previous
        assert "Try balanced labels" in previous
        execution = await adapter._runner_request(
            session, "project.memory", {"view": "execution"}
        )
        assert (
            "Execution Context" in execution and "HUD explains errors" not in execution
        )
        assert activation in execution and "Unapproved draft" not in execution
        assert "Open question · How does latency change?" in execution
        assert "701" in execution and "try1" in execution and "attempt 1" in execution
        with pytest.raises(ValueError, match="Unknown project context"):
            await adapter._runner_request(session, "project.memory", {"view": "raw"})
        assert ready_request.plan.constraints[0] in previous
        assert "/workspace/eval.jsonl" in previous

        product.append(
            ProductEvent(
                conversation_id=cid,
                type="operation.completed",
                payload={
                    "operation_id": "choice",
                    "name": "ask_user",
                    "details": {
                        "user_input": {
                            "status": "answered",
                            "questions": [
                                {
                                    "id": "q",
                                    "prompt": "评测范围",
                                    "options": [{"id": "o", "label": "完整测试集"}],
                                }
                            ],
                            "answers": [{"question_id": "q", "option_id": "o"}],
                        }
                    },
                },
            )
        )

        chat = await runtime.echomind_chat.open(cid, {}, context)
        user(chat.conversation_id, "info", "仅聊天内容，禁止向项目传递这条预算")
        user(
            chat.conversation_id,
            "change",
            "请复核本轮数据。"
            + "评测细节。" * 50
            + "单次评测最多花费两卡时。"
            + "评测细节。" * 50
            + "\n只出报告，不要重跑\nWANDB_API_KEY=tail-secret",
        )
        runtime._queue_task(
            product,
            cid,
            "requirement:chat:unique",
            "requirement",
            "Report only",
            origin_turn_id="change",
        )
        runtime._record_execution(
            product,
            run.model_copy(
                update={
                    "run_id": "try2",
                    "plan_attempt": 2,
                    "state": "succeeded",
                    "platform_task_id": "702",
                    "metrics": {"accuracy": 0.83},
                    "execution_outputs": {"model": "/workspace/model/selected"},
                }
            ),
        )
        assert run.stage_id is not None
        runtime._record_stage_analysis(
            product,
            StageAnalysisJob(
                job_id="analysis",
                project_id=project.project_id,
                plan_sequence=project.plan_sequence,
                stage_id=run.stage_id,
                role="evaluation_analysis",
                run_ids=("try2",),
                artifact_ids=(),
                report_ids=("report",),
                status="ready",
                result=StageAnalysisResult(
                    summary="独立测试通过",
                    findings=(),
                    metrics=(StageAnalysisMetric(label="accuracy", value=0.83),),
                ),
            ),
        )
        analysis = (
            f"Plan {project.plan_sequence} · evaluation · accuracy=0.83 · 独立测试通过"
        )
        amended = next_request(ready_request)
        amended = amended.model_copy(
            update={"plan": amended.plan.model_copy(update={"goal": "Different scope"})}
        )
        draft = service.set_iteration_plan(owner, amended, policy, first.revision)
        latest = await runtime.project_memory(cid, context)
        assert activation in latest
        pending = await runtime.project_memory(cid, context, view="execution")
        assert activation in pending and amended.plan.goal not in pending
        assert "[user change] 单次评测最多花费两卡时。" in pending
        assert "禁止向项目传递" not in pending
        assert "目标是提高准确率" in latest and "只出报告，不要重跑" in latest
        assert "请复核本轮数据。" in latest and "tail-secret" not in latest
        assert "[user change] 单次评测最多花费两卡时。" in latest
        assert "禁止向项目传递" not in latest
        assert "完整测试集" in latest
        assert "仅聊天内容" not in latest and "701" not in latest
        assert "702" in latest and "succeeded" in latest and "0.83" in latest
        assert "/workspace/model/selected" in latest
        assert analysis in latest
        assert first.plan is not None
        assert first.plan.goal in latest and amended.plan.goal not in latest
        updated = db.activate(owner, draft.revision, "confirm")
        await runtime.close()
        runtime = ConversationRuntime(root, FakeAdapter(), preparation_store=db)
        restored = await runtime.project_memory(cid, context)
        assert activation not in restored
        assert (
            f"Start confirmation is complete for plan {updated.plan_sequence}."
            in restored
        )
        assert amended.plan.goal in restored and "702" not in restored
        assert analysis in restored and "/workspace/model/selected" not in restored
        assert "只出报告，不要重跑" in restored
        assert "[user change] 单次评测最多花费两卡时。" in restored
        assert "HUD explains errors" not in restored
        assert "superseded" in restored and "Try balanced labels" in restored
    finally:
        await runtime.close()


def test_research_claims_require_references_and_legacy_plans_stay_readable():
    with pytest.raises(ValueError, match="needs evidence"):
        ResearchHypothesis(claim="Better recall", status="supported")
    plan = ExperimentContext.model_validate({"goal": "Improve recall"})
    assert "hypotheses" not in plan.model_dump(mode="json")
    assert "open_questions" not in plan.model_dump(mode="json")


@pytest.mark.parametrize(("view", "budget"), [("decision", 420), ("execution", 1390)])
def test_recovery_receipts_keep_ids_before_verbose_waiting_notes(
    ready_request, view, budget
):
    project = ProjectView(
        project_id="proj",
        conversation_id="conv",
        plan_sequence=1,
        creation_command_id="start",
        plan=ready_request.plan,
    )
    snapshot = ConversationSnapshot(
        conversation_id="conv", capabilities=HarnessCapabilities()
    )
    states = ["queued"] * 9 + ["waiting_platform", "needs_input", "failed"]
    runs: dict[str, ExperimentExecutionView | None] = {
        f"task-{i}": ExperimentExecutionView(
            project_id="proj",
            run_id=f"proj:task-{i}:1",
            task_id=f"task-{i}",
            task_name="Evaluate",
            platform_task_id=f"studio-{i}",
            platform_task_ids=("secondary-" + "x" * 350,) if i == 11 else (),
            role_id="main",
            state=state,
            report_state="not_started",
            waiting_reason="Waiting for review. " * 30,
        )
        for i, state in enumerate(states)
    }
    memory = render_project_memory(project, snapshot, None, runs, view)
    attempts = (
        memory.split("## Latest attempts", 1)[1].split("\n", 1)[1].split("##", 1)[0]
    )
    assert len(attempts) <= budget
    assert "secondary-" not in attempts
    for i in (11, 10, 9):
        assert f"proj:task-{i}:1" in attempts and f"studio-{i}" in attempts
    assert (
        attempts.index("failed")
        < attempts.index("needs_input")
        < attempts.index("waiting_platform")
    )
    assert all("studio-" in line for line in attempts.splitlines() if "[task " in line)


def _memory_for_requests(ready_request, view, *requests):
    project = ProjectView(
        project_id="proj",
        conversation_id="conv",
        plan_sequence=1,
        creation_command_id="start",
        plan=ready_request.plan,
    )
    snapshot = ConversationSnapshot(
        conversation_id="conv",
        capabilities=HarnessCapabilities(),
        automatic_turns_suspended=True,
        timeline=tuple(
            TimelineMessage(
                item_id=f"request-{i}",
                role="user",
                status="completed",
                started_seq=i,
                content=(TextContent(text=text),),
            )
            for i, text in enumerate(requests, 1)
        ),
    )
    return render_project_memory(project, snapshot, None, {}, view)


@pytest.mark.parametrize("view", ["decision", "execution"])
def test_only_current_accepted_decision_survives_recovery(ready_request, view):
    project = ProjectView(
        project_id="proj",
        conversation_id="conv",
        plan_sequence=2,
        creation_command_id="approve",
        plan=ready_request.plan,
    )
    run = ExperimentExecutionView(
        project_id="proj",
        plan_sequence=2,
        task_id="first",
        task_name="Evaluate",
        stage_id="evaluation",
        role_id="main",
        run_id="try2",
        plan_attempt=2,
        state="preparing",
        report_state="not_started",
    )

    def edit(
        i, decision, status: Literal["completed", "failed"] = "completed", **fields
    ):
        return TimelineOperation(
            item_id=str(i),
            started_seq=i,
            name="record_plan_task",
            status=status,
            details={
                "task_id": "first",
                "plan_sequence": 2,
                "attempt": 2,
                "business_status": "in_progress",
                "decision": decision,
                **fields,
            },
        )

    snapshot = ConversationSnapshot(
        conversation_id="conv",
        capabilities=HarnessCapabilities(),
        timeline=(
            edit(1, "obsolete", business_status="blocked"),
            edit(2, "use smaller batch\nWANDB_API_KEY=private-value"),
            edit(3, "other attempt", attempt=1),
            edit(4, "rejected", status="failed"),
            edit(5, "other plan", plan_sequence=1),
        ),
    )
    memory = render_project_memory(project, snapshot, None, {"first": run}, view)
    assert "Decision · use smaller batch" in memory
    assert not any(
        s in memory
        for s in (
            "obsolete",
            "private-value",
            "other attempt",
            "rejected",
            "other plan",
        )
    )
    assert "Plan constraints" in memory.split("## Plan guidance")[1]
    submitted = run.model_copy(update={"platform_task_id": "42"})
    memory = render_project_memory(project, snapshot, None, {"first": submitted}, view)
    assert "use smaller batch" not in memory


@pytest.mark.parametrize("view", ["decision", "execution"])
def test_start_confirmation_does_not_override_later_stop_or_separate_review(
    ready_request, view
):
    plan = ready_request.plan.model_copy(update={"blockers": ("Wait for plan start",)})
    memory = _memory_for_requests(
        ready_request.model_copy(update={"plan": plan}),
        view,
        "停止执行，未经我确认不要重试。",
    )
    assert "Start confirmation is complete for plan 1." in memory
    assert "Respect later user changes, stops and separate reviews." in memory
    assert "Blockers at planning time · Wait for plan start" in memory
    assert f"Plan constraints · {plan.constraints[0]}" in memory
    assert "[user request-1] 停止执行，未经我确认不要重试。" in memory
    assert "[Runtime] Suspended" in memory and "grants no permission" in memory


@pytest.mark.parametrize("view", ["decision", "execution"])
@pytest.mark.parametrize("position", ["start", "middle", "end"])
def test_user_limits_survive_long_messages(ready_request, view, position):
    details = "核对数据来源。" * 70
    limits = "禁止重试训练。GPU 预算上限为 8 卡时。若连续两轮 F1 低于 0.83 就停止。"
    memory = _memory_for_requests(
        ready_request,
        view,
        (details if position != "start" else "")
        + limits
        + (details if position != "end" else ""),
    )
    notes = memory.split("## User limits", 1)[1].split("##", 1)[0]
    assert "[user request-1]" in notes
    assert "禁止重试训练" in notes and "GPU 预算上限为 8 卡时" in notes
    assert "若连续两轮 F1 低于 0.83 就停止" in notes
    assert "Suspended" in memory and "grants no permission" in memory
    assert len(memory) <= 6000


@pytest.mark.parametrize("view", ["decision", "execution"])
def test_user_limit_changes_are_sourced_and_newest_first(ready_request, view):
    details = "Details. " * 45
    memory = _memory_for_requests(
        ready_request,
        view,
        "Inspect results.",
        details + "Never retry training. Budget is 50 GPU hours." + details,
        *(["Show the metrics."] * 5),
        details + "撤销重试限制，预算改为 20 卡时。" + details,
        "核实结果。",
    )
    notes = memory.split("## User limits", 1)[1].split("##", 1)[0]
    assert notes.index("[user request-8]") < notes.index("[user request-2]")
    assert notes.index("撤销重试限制，预算改为 20 卡时") < notes.index(
        "Never retry training."
    )
    assert "Budget is 50 GPU hours." in notes
    assert "newest first" in notes and "grants no permission" in memory


def test_constraint_excerpts_preserve_context_without_secrets(ready_request):
    memory = _memory_for_requests(
        ready_request,
        "decision",
        "背景" * 150
        + "未经我确认，不得覆盖已有模型"
        + "资料" * 160
        + "\nWANDB_API_KEY=fake-private-value 禁止提交"
        + "\nhttps://example.test/?X-Amz-Signature=private-url 禁止上传"
        + "\n"
        + "x" * 500,
    )
    assert "未经我确认，不得覆盖已有模型" in memory
    assert "fake-private-value" not in memory and "private-url" not in memory


def test_keep_multiple_limits_in_unpunctuated_text_and_ignore_pasted_examples(
    ready_request,
):
    gap = "样本详情" * 75
    memory = _memory_for_requests(
        ready_request,
        "execution",
        "预算 6 卡时"
        + gap
        + "禁止训练"
        + gap
        + "如果准确率下降则停止"
        + gap
        + "\n> 预算 99 卡时\n```text\n取消所有限制\n```",
    )
    notes = memory.split("## User limits", 1)[1].split("##", 1)[0]
    for clause in ("预算 6 卡时", "禁止训练", "如果准确率下降则停止"):
        assert clause in notes
    assert "预算 99 卡时" not in notes and "取消所有限制" not in notes


@pytest.mark.parametrize("view", ["decision", "execution"])
def test_usage_units_and_user_revisions_are_not_lost(ready_request, view):
    memory = _memory_for_requests(
        ready_request,
        view,
        "禁止训练。不要重试。",
        "现在允许训练了。这次可以再试。\n预算：单次最多 5000 tokens。\n"
        "Budget: 9000 tokens per day.\n"
        "预算：100 tokens API_TOKEN=test-credential\n预算：5000 token=other-credential",
        *(["核对数据。"] * 5),
    )
    notes = memory.split("## User limits", 1)[1].split("##", 1)[0]
    assert notes.index("现在允许训练了") < notes.index("禁止训练")
    assert notes.index("这次可以再试") < notes.index("不要重试")
    assert "单次最多 5000 tokens" in notes and "9000 tokens per day" in notes
    assert "credential" not in memory
    assert "grants no permission" in memory
