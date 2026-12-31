import asyncio
import json
from pathlib import Path

import pytest

from harness_adapter.pi_adapter import PiAdapter
from harness_adapter.pi_adapter.adapter import (
    _PiSession,
    _plan_tool_result,
)
from harness_adapter.pi_adapter.persistence import PiSessionFiles
from harness_adapter.pi_adapter.protocol import encode_frame
from pyromind_runtime.application.plan_execution import (
    PLAN_PATH,
    merge_plan_task_update,
    plan_executions,
    read_plan_tasks,
    validate_plan_write,
)
from pyromind_runtime.application.plan_task_update import (
    PlanTaskUpdate,
    evaluation_plan_rows,
    initial_plan_text,
    update_plan_task,
)
from pyromind_runtime.domain.capabilities import HarnessCapabilities
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.experiment_execution import ExperimentExecutionView
from pyromind_runtime.domain.preparation import ProjectView
from pyromind_runtime.domain.snapshot import ConversationSnapshot, ExternalTaskState
from pyromind_runtime.domain.task_correlation import TaskCorrelation


@pytest.fixture
def project():
    return ProjectView.model_validate(
        {
            "project_id": "p",
            "conversation_id": "c",
            "plan_sequence": 2,
            "creation_command_id": "start",
            "plan": {
                "stages": [
                    {"id": "ds", "name": "Data", "kind": "dataset"},
                    {"id": "tr", "name": "Train", "kind": "train"},
                ],
                "tasks": [
                    {
                        "stage_id": "ds",
                        "id": "data",
                        "name": "Dataset",
                        "requires_dataset_studio": True,
                        "outputs": [{"name": "inputs", "kind": "dataset"}],
                    },
                    {
                        "stage_id": "tr",
                        "id": "train",
                        "name": "Train",
                        "inputs": [
                            {"name": "data", "task_id": "data", "output_name": "inputs"}
                        ],
                        "outputs": [{"name": "final_model", "kind": "model"}],
                    },
                ],
            },
        }
    )


def test_eval_preflight_projects_a_previous_ledger_without_reusing_old_results(project):
    old = json.loads(initial_plan_text(project))
    old["runtime"].update(
        plan_sequence=1, tasks={"old": {"business_status": "completed"}}
    )
    old["plan"]["tasks"] = [{"id": "old", "stage_id": "tr", "name": "Earlier"}]
    text = json.dumps(old)
    with pytest.raises(ValueError, match="not in the approved"):
        read_plan_tasks(text, project)
    rows = evaluation_plan_rows(text, project)
    assert rows == read_plan_tasks(initial_plan_text(project), project)
    assert evaluation_plan_rows(initial_plan_text(project), project) == rows
    for patch in (
        {"project_id": "other"},
        {"conversation_id": "other"},
        {"plan_sequence": 3},
        {"plan_sequence": True},
        {"tasks": {"train": {"business_status": "completed"}}},
    ):
        with pytest.raises(ValueError):
            evaluation_plan_rows(
                json.dumps({**old, "runtime": {**old["runtime"], **patch}}), project
            )
    del old["runtime"]["conversation_id"]
    with pytest.raises(ValueError, match="Cannot identify"):
        evaluation_plan_rows(json.dumps(old), project)


@pytest.fixture
def snapshot():
    return ConversationSnapshot(
        conversation_id="c",
        capabilities=HarnessCapabilities(),
        experiment_executions=(
            ExperimentExecutionView(
                project_id="p",
                plan_sequence=2,
                run_id="p:data:1",
                plan_attempt=1,
                task_id="data",
                task_name="Dataset",
                role_id="main",
                stage_id="ds",
                platform_task_id="77",
                state="waiting_analysis",
                report_state="not_started",
            ),
        ),
        external_tasks=(
            ExternalTaskState(
                task_id="77",
                kind="data_preparation",
                status="succeeded",
                submitted_at="now",
                updated_at="now",
                output_dir="/workspace/run77",
            ),
        ),
    )


def test_reject_shadowed_fields_on_write_but_read_legacy_history(project):
    text = (
        '{"runtime":{"tasks":{"train":{"verified_outputs":'
        '{"final_model":"/workspace/final_model"},"verified_outputs":{}}}}}'
    )
    with pytest.raises(
        ValueError, match=r"duplicate key at \$.runtime.tasks.train.verified_outputs"
    ):
        validate_plan_write(text, project)
    assert read_plan_tasks(text, project)[0]["verified_outputs"] == {}
    with pytest.raises(ValueError, match=r"\$.tasks\[0\].id"):
        validate_plan_write('{"tasks":[{"id":"data","id":"train"}]}')


@pytest.mark.parametrize("encoded", [True, False])
def test_unsubmitted_train_block_carries_validated_evidence(project, snapshot, encoded):
    action = {
        "status": "check_failed",
        "reason": "Review reader",
        "evidence": "missing answer",
    }
    task = project.plan.tasks[1].model_copy(update={"kind": "train_run"})
    project = project.model_copy(
        update={"plan": project.plan.model_copy(update={"tasks": (task,)})}
    )

    def record(value):
        update = PlanTaskUpdate.model_validate(
            dict(
                task_id="train",
                plan_sequence=2,
                business_status="blocked",
                next_action=json.dumps(value) if encoded else value,
            )
        )
        return update_plan_task(None, project, snapshot, update)

    requirement = "Verify completion mapping before submitting GRPO."
    project = project.model_copy(
        update={"plan": project.plan.model_copy(update={"constraints": (requirement,)})}
    )
    required = {**action, "status": "required_check", "evidence": requirement}
    assert record(required)[1]["next_action"] == required
    contextual = {**required, "evidence": f'Plan: "{requirement}" Preview missing.'}
    assert record(contextual)[1]["next_action"] == contextual

    text, receipt = record(action)
    assert receipt["next_action"] == action
    rows = read_plan_tasks(text, project)
    assert rows[0]["next_action"] == action
    [run] = plan_executions(project, rows)
    assert run.waiting_reason == action["reason"]
    restored = ExperimentExecutionView.model_validate_json(run.model_dump_json())
    assert restored.train_block and restored.train_block.model_dump() == action
    for bad in ({"status": "unknown"}, {"evidence": " "}, {"reason": ""}):
        with pytest.raises(ValueError):
            record({**action, **bad})


@pytest.mark.parametrize("legacy", [False, True])
def test_repair_reuses_attempt_and_clears_old_train_action(project, snapshot, legacy):
    block = {
        "status": "required_check",
        "reason": "Check the reader",
        "evidence": "unsupported optional field",
    }
    ledger = json.loads(initial_plan_text(project))
    evidence = ["/workspace/.pyromind-agent/c/public_data/preflight.json"]
    ledger["runtime"]["tasks"]["train"] = {
        "business_status": "blocked",
        "next_action": block,
        "evidence_paths": evidence,
    }
    [waiting] = plan_executions(project, read_plan_tasks(json.dumps(ledger), project))
    snapshot = snapshot.model_copy(update={"experiment_executions": (waiting,)})
    if legacy:
        ledger["runtime"]["tasks"]["train"].update(
            business_status="in_progress", next_action=json.dumps(block)
        )
    text = json.dumps(ledger)

    repaired = PlanTaskUpdate(
        task_id="train",
        plan_sequence=2,
        business_status="in_progress",
        decision="Removed the unsupported field",
    )
    with pytest.raises(ValueError, match="Cannot start attempt 2"):
        update_plan_task(
            text, project, snapshot, repaired.model_copy(update={"attempt": 2})
        )
    compact = merge_plan_task_update(
        text,
        {
            "project_id": project.project_id,
            "plan_sequence": project.plan_sequence,
            "task_id": repaired.task_id,
            "attempt": 1,
            "changes": {"business_status": "in_progress"},
        },
        project,
        current_attempt=1,
    )
    assert "next_action" not in json.loads(compact)["runtime"]["tasks"]["train"]
    text, result = update_plan_task(text, project, snapshot, repaired)
    row = json.loads(text)["runtime"]["tasks"]["train"]
    assert "next_action" not in row
    assert row["evidence_paths"] == evidence
    assert result["decision"] == repaired.decision
    [resumed] = plan_executions(
        project, read_plan_tasks(text, project), registered=(waiting,)
    )
    assert resumed.run_id == waiting.run_id
    assert resumed.train_block is None and resumed.waiting_reason is None
    follow_up = repaired.model_copy(update={"next_action": "Validate the new graph"})
    text, _ = update_plan_task(text, project, snapshot, follow_up)
    text, _ = update_plan_task(text, project, snapshot, repaired)
    assert (
        json.loads(text)["runtime"]["tasks"]["train"]["next_action"]
        == follow_up.next_action
    )


def test_workflow_evidence_resolves_only_public_files_in_this_conversation(
    project, snapshot
):
    workflow = "public_data/workflow_canvas/workflow.py"
    receipt = "public_data/workflow-validation/receipt.json"
    prefix = "/workspace/.pyromind-agent/c/"
    update = PlanTaskUpdate(
        task_id="train",
        plan_sequence=2,
        business_status="in_progress",
        evidence_paths=(
            workflow,
            "./" + receipt,
            prefix + workflow,
            "/workspace/data/x",
        ),
    )
    text, patch = update_plan_task(None, project, snapshot, update)
    expected = [prefix + workflow, prefix + receipt, "/workspace/data/x"]
    assert patch["evidence_paths"] == expected
    _, replay = update_plan_task(text, project, snapshot, update)
    assert replay["evidence_paths"] == expected
    for invalid in (
        "public_data/",
        "public_data/../secret",
        "public_data/a/../../other/file",
        "public_data/a?x=1",
        "public_data/a\\b",
        "private_data/a",
        "storage/public_data/a",
        "workflow_canvas/workflow.py",
        "/target-workspace/file",
    ):
        with pytest.raises(ValueError):
            update_plan_task(
                text,
                project,
                snapshot,
                update.model_copy(update={"evidence_paths": (invalid,)}),
            )


def test_updates_are_bound_to_the_current_attempt_and_receipt(project, snapshot):
    dataset = PlanTaskUpdate(
        task_id="data",
        plan_sequence=2,
        business_status="completed",
        verified_outputs={"inputs": "/workspace/run77/train.jsonl"},
    )
    saved, result = update_plan_task(None, project, snapshot, dataset)
    assert result["platform_task_id"] == "77"
    for changes in [
        {"plan_sequence": 1},
        {"task_id": "other"},
        {"attempt": 3},
        {"verified_outputs": {"inputs": "/workspace/other/data"}},
        {"task_id": "train", "verified_outputs": {}},
        {
            "task_id": "train",
            "business_status": "in_progress",
            "verified_outputs": {"final_model": "/workspace/fake"},
        },
    ]:
        with pytest.raises(ValueError):
            update_plan_task(
                saved, project, snapshot, dataset.model_copy(update=changes)
            )
    with pytest.raises(ValueError, match="platform_task_id"):
        PlanTaskUpdate.model_validate(
            {**dataset.model_dump(), "platform_task_id": "99"}
        )


def test_pending_workflow_only_adds_evidence_to_open_attempt(project, snapshot):
    update = PlanTaskUpdate(
        task_id="train", plan_sequence=2, business_status="in_progress"
    )
    original, _ = update_plan_task(None, project, snapshot, update)
    (train,) = plan_executions(project, read_plan_tasks(original, project))
    probe = ExternalTaskState(
        task_id="4764",
        kind="workflow_run",
        run_id="turn",
        correlation=TaskCorrelation(
            conversation_id="c", task_kind="workflow_run", origin_run_id="turn"
        ),
        status="running",
        submitted_at="now",
        updated_at="now",
    )
    pending = snapshot.model_copy(
        update={
            "active_run_id": "turn",
            "experiment_executions": (train,),
            "external_tasks": (probe,),
        }
    )
    progress = update.model_copy(
        update={
            "decision": "Independent check submitted, awaiting results.",
            "evidence_paths": ("public_data/probe.json",),
        }
    )
    text, receipt = update_plan_task(original, project, pending, progress)
    assert update_plan_task(text, project, pending, progress) == (text, receipt)
    assert receipt["evidence_paths"] == [
        "/workspace/.pyromind-agent/c/public_data/probe.json"
    ]
    assert "platform_task_id" not in receipt
    assert "await_training_callback" not in receipt
    (restored,) = plan_executions(project, read_plan_tasks(text, project))
    assert restored.state == "preparing"
    assert not restored.platform_task_id and not restored.platform_task_ids
    with pytest.raises(ValueError, match="open attempt"):
        update_plan_task(None, project, pending, progress)
    other = train.model_copy(update={"task_id": "data", "run_id": "p:data:1"})
    ambiguous = pending.model_copy(update={"experiment_executions": (train, other)})
    with pytest.raises(ValueError, match="open attempt"):
        update_plan_task(text, project, ambiguous, progress)
    for changes in (
        {"task_id": "data"},
        {"business_status": "failed"},
        {"next_action": "start another attempt"},
        {"verified_outputs": {"final_model": "/workspace/unverified"}},
    ):
        with pytest.raises(ValueError, match="open attempt"):
            update_plan_task(
                text, project, pending, progress.model_copy(update=changes)
            )


def test_retry_does_not_copy_platform_binding_or_results(project, snapshot):
    failed = snapshot.model_copy(
        update={
            "external_tasks": (
                snapshot.external_tasks[0].model_copy(update={"status": "failed"}),
            )
        }
    )
    data = PlanTaskUpdate(task_id="data", plan_sequence=2, business_status="failed")
    text, _ = update_plan_task(None, project, failed, data)
    retry = data.model_copy(update={"attempt": 2, "business_status": "in_progress"})
    text, result = update_plan_task(text, project, failed, retry)
    assert "platform_task_id" not in result
    assert "platform_task_id" not in read_plan_tasks(text, project)[0]
    with pytest.raises(ValueError, match="Stale task"):
        update_plan_task(text, project, failed, data)


def test_dataset_repair_requires_a_rejected_unused_receipt(project, snapshot):
    failed = PlanTaskUpdate(
        task_id="data",
        plan_sequence=2,
        business_status="failed",
        decision="Expected all records but found only the sample",
        evidence_paths=("/workspace/run77/verification.json",),
    )
    text, _ = update_plan_task(None, project, snapshot, failed)
    retry = PlanTaskUpdate(
        task_id="data", plan_sequence=2, attempt=2, business_status="in_progress"
    )
    (run,) = snapshot.experiment_executions
    rejected = run.model_copy(update={"state": "failed"})
    ready = snapshot.model_copy(update={"experiment_executions": (rejected,)})
    _, result = update_plan_task(text, project, ready, retry)
    assert result["attempt"] == 2 and "platform_task_id" not in result
    with pytest.raises(ValueError, match="Cannot start attempt 3"):
        update_plan_task(text, project, ready, retry.model_copy(update={"attempt": 3}))
    with pytest.raises(ValueError, match="Cannot start"):
        update_plan_task(None, project, ready, retry)
    for changes in (
        {"state": "succeeded"},
        {"execution_outputs": {"inputs": "/workspace/run77/train.jsonl"}},
        {"platform_task_ids": ("77", "78")},
    ):
        previous = rejected.model_copy(update=changes)
        blocked = snapshot.model_copy(update={"experiment_executions": (previous,)})
        with pytest.raises(ValueError, match="Cannot start"):
            update_plan_task(text, project, blocked, retry)

    train = run.model_copy(
        update={
            "task_id": "train",
            "run_id": "p:train:1",
            "stage_id": "tr",
            "state": "waiting_platform",
            "platform_task_id": "78",
        }
    )
    consumed = snapshot.model_copy(update={"experiment_executions": (rejected, train)})
    with pytest.raises(ValueError, match="already used downstream"):
        update_plan_task(text, project, consumed, retry)


def test_large_project_receipt_preserves_execution_handoff():
    receipt = {"phase": "executing", "project_id": "p", "revision": 4}
    result = _plan_tool_result({**receipt, "plan_history": [{"goal": "x" * 1024**2}]})
    assert result["details"] == {**receipt, "truncated": True}
    encode_frame({"type": "response", "requestId": "start", "result": result})


def test_initial_plan_fits_by_omitting_indentation(project):
    overhead = len(initial_plan_text(project).encode())
    plan = project.plan.model_copy(update={"goal": "x" * (10 * 1024**2 - overhead + 1)})
    project = project.model_copy(update={"plan": plan})
    text = initial_plan_text(project)
    assert len(text.encode()) <= 10 * 1024**2
    assert json.loads(text)["plan"] == plan.model_dump(mode="json")


def test_plan_task_update_rejects_oversized_utf8_ledger(project, snapshot):
    update = PlanTaskUpdate(
        task_id="train",
        plan_sequence=2,
        business_status="in_progress",
        decision="训" * (4 * 1024 * 1024),
    )
    with pytest.raises(ValueError, match="10 MiB"):
        update_plan_task(None, project, snapshot, update)


async def test_main_tool_serializes_independent_task_updates(
    tmp_path, project, snapshot
):
    plan = project.plan.model_copy(update={"goal": "x" * (1024 * 1024)})
    project = project.model_copy(update={"plan": plan})
    adapter = PiAdapter(tmp_path, terminal_backend="os-sandbox")
    root = tmp_path / "c"
    root.mkdir()
    session = _PiSession(
        session_id="c",
        workspace_root=root,
        files=PiSessionFiles(root),
        config={"tool_allowlist": ["record_plan_task"]},
        context=RequestContext(user_id="user"),
    )

    async def prepare(_session_id, content, update, _context):
        return update_plan_task(content, project, snapshot, update)

    async def validate(*_args):
        pass

    adapter.set_plan_validation_handler(validate, task_update=prepare)
    assert [tool["name"] for tool in adapter._tool_specs(session)] == [
        "record_plan_task"
    ]

    async def patch(task, **extra):
        return await adapter._runner_request(
            session,
            "tool.execute",
            {
                "tool_name": "record_plan_task",
                "arguments": {
                    "task_id": task,
                    "plan_sequence": 2,
                    "business_status": "in_progress",
                },
                **extra,
            },
        )

    await asyncio.gather(patch("data"), patch("train"))
    document = json.loads((root / PLAN_PATH).read_text())
    assert set(document["runtime"]["tasks"]) == {"data", "train"}
    assert document["plan"] == project.plan.model_dump(mode="json")
    with pytest.raises(PermissionError):
        await patch("data", origin={"type": "subagent"})
    session.config["tool_allowlist"] = ["read"]
    with pytest.raises(PermissionError):
        await patch("data")


def test_training_wait_hint_only_for_dependent_work(project, snapshot):
    (run,) = snapshot.experiment_executions
    (job,) = snapshot.external_tasks
    snapshot = snapshot.model_copy(
        update={
            "experiment_executions": (
                run.model_copy(
                    update={"stage_id": "tr", "task_id": "train", "state": "running"}
                ),
            ),
            "external_tasks": (
                job.model_copy(update={"kind": "workflow_run", "status": "running"}),
            ),
        }
    )
    update = PlanTaskUpdate(
        task_id="train", plan_sequence=2, business_status="in_progress"
    )
    assert (
        "await_training_callback"
        not in update_plan_task(None, project, snapshot, update)[1]
    )
    train = project.plan.tasks[1]
    only = project.model_copy(
        update={"plan": project.plan.model_copy(update={"tasks": (train,)})}
    )
    content, receipt = update_plan_task(None, only, snapshot, update)
    assert receipt["await_training_callback"] is True
    assert "await_training_callback" not in content
    finished = snapshot.model_copy(
        update={"external_tasks": (job.model_copy(update={"kind": "workflow_run"}),)}
    )
    assert (
        "await_training_callback"
        not in update_plan_task(None, only, finished, update)[1]
    )


@pytest.mark.parametrize("conflict", [False, True])
async def test_verify_delayed_task_ledger_without_resubmitting(
    tmp_path, project, snapshot, monkeypatch, conflict
):
    from unittest.mock import AsyncMock, Mock

    from harness_adapter.pi_adapter import adapter as pi

    adapter = PiAdapter(tmp_path, terminal_backend="os-sandbox")
    root = tmp_path / "c"
    root.mkdir()
    session = _PiSession(
        session_id="c",
        workspace_root=root,
        files=PiSessionFiles(root),
        config={"tool_allowlist": ["record_plan_task"]},
        context=RequestContext(user_id="user"),
    )
    update = PlanTaskUpdate(
        task_id="data", plan_sequence=2, business_status="in_progress"
    )
    old = initial_plan_text(project)
    text, expected = update_plan_task(old, project, snapshot, update)

    async def prepare(_session_id, content, update, _context):
        return update_plan_task(content, project, snapshot, update)

    async def validate(*_args):
        pass

    adapter.set_plan_validation_handler(validate, task_update=prepare)
    # Two checks before the write. The fallback reader still sees the old
    # object for three polls, or sees a conflicting edit after the write.
    reader = AsyncMock(
        side_effect=[
            old,
            old,
            old,
            old,
            old,
            "another revision" if conflict else text,
            text,
        ]
    )
    monkeypatch.setattr(adapter, "_read_session_workspace_text", reader)
    write = Mock()
    monkeypatch.setattr(pi, "_write_workspace_text", write)
    monkeypatch.setattr(pi.asyncio, "sleep", AsyncMock())
    if conflict:
        with pytest.raises(ValueError, match="changed"):
            await adapter._update_plan_task(session, update)
    else:
        assert await adapter._update_plan_task(session, update) == expected
    assert reader.await_count == 6
    write.assert_called_once()


@pytest.mark.parametrize(
    "case",
    [
        "connected",
        "before_upload",
        "after_upload",
        "changed_before",
        "changed_after",
        "different_sandbox",
        "different_path",
        "replaced_record",
        "unavailable_before",
        "second_disconnect",
        "timeout",
    ],
)
async def test_task_update_verifies_only_the_original_agent_mount(
    tmp_path, project, snapshot, monkeypatch, case
):
    from unittest.mock import AsyncMock, Mock

    from harness_adapter.pi_adapter import adapter as pi

    adapter = PiAdapter(tmp_path, terminal_backend="sandbox")
    session = _PiSession(
        session_id="c",
        workspace_root=tmp_path,
        files=PiSessionFiles(tmp_path),
        config={"tool_allowlist": ["record_plan_task"]},
        context=RequestContext(user_id="user", cookie="auth_token=example"),
    )
    update = PlanTaskUpdate(
        task_id="train", plan_sequence=2, business_status="in_progress"
    )
    old = initial_plan_text(project)
    text, expected = update_plan_task(old, project, snapshot, update)
    prepare = AsyncMock(return_value=(text, expected))
    monkeypatch.setattr(adapter, "_plan_task_update", prepare)

    def writer():
        return Mock(
            spec=pi.AgentWorkspace,
            sandbox_id="sb-c",
            working_dir="/workspace/.pyromind-agent/c",
            connected=True,
        )

    first, rebound = writer(), writer()
    session.files.save_sandbox(
        {
            "sandbox_type": "agent",
            "sandbox_id": first.sandbox_id,
            "workspace_path": first.working_dir,
            "workspace_ready": True,
        }
    )
    if case == "different_sandbox":
        rebound.sandbox_id = "sb-other"
    if case == "different_path":
        rebound.working_dir += "-other"
    attach = AsyncMock(side_effect=[first, rebound])
    monkeypatch.setattr(adapter, "_workspace", attach)
    monkeypatch.setattr(
        adapter._agent_sandbox,
        "recorded_workspace",
        lambda *_: first if first.connected else rebound if rebound.connected else None,
    )
    stale = AsyncMock(return_value=old)
    monkeypatch.setattr(adapter, "_read_stored_workspace_text", stale)
    write = Mock()
    monkeypatch.setattr(pi, "_write_workspace_text", write)
    monkeypatch.setattr(pi.asyncio, "sleep", AsyncMock())
    reads = []
    before = case in {"before_upload", "changed_before", "unavailable_before"}
    disconnects = set() if case == "connected" else {2 if before else 3}
    if case == "second_disconnect":
        disconnects.add(4)

    def read(reader, path):
        reads.append(reader.workspace)
        assert reader.timeout == 8
        assert path == first.working_dir + "/" + PLAN_PATH
        if len(reads) in disconnects:
            # A timed-out command invalidates the binding. A fresh Storage
            # request can still return the previous revision after upload.
            reader.workspace.connected = False
            if case == "replaced_record":
                session.files.save_sandbox({"sandbox_id": "sb-other"})
            raise pi.EvaluationStorageUnavailableError("disconnected")
        if case == "unavailable_before" and reader.workspace is rebound:
            raise pi.EvaluationStorageUnavailableError("unavailable")
        if reader.workspace is rebound and case in {"changed_before", "changed_after"}:
            return b"another revision"
        if case == "timeout" and write.called:
            raise TimeoutError
        return (text if write.called else old).encode()

    monkeypatch.setattr(pi.RecordedActorReplayReader, "read_mounted_file", read)
    if case in {"connected", "before_upload", "after_upload"}:
        assert await adapter._update_plan_task(session, update) == expected
        assert reads[-1] is (first if case == "connected" else rebound)
    elif case in {"timeout", "second_disconnect"}:
        with pytest.raises(ValueError, match="new revision is not visible"):
            await adapter._update_plan_task(session, update)
    elif case == "unavailable_before":
        with pytest.raises(pi.EvaluationStorageUnavailableError):
            await adapter._update_plan_task(session, update)
    else:
        with pytest.raises(ValueError, match="changed"):
            await adapter._update_plan_task(session, update)
    if case in {"different_sandbox", "different_path"}:
        assert rebound not in reads
    assert attach.await_count == (1 if case in {"connected", "replaced_record"} else 2)
    prepare.assert_awaited_once_with("c", old, update, session.context)
    stale.assert_not_called()
    if case in {"changed_before", "unavailable_before"}:
        write.assert_not_called()
    else:
        write.assert_called_once_with(
            rebound if before else first, Path(PLAN_PATH), text
        )
