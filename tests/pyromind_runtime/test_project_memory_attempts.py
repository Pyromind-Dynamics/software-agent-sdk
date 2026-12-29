from pyromind_runtime.application.conversation_runtime import ConversationRuntime
from pyromind_runtime.domain.capabilities import HarnessCapabilities
from pyromind_runtime.domain.experiment_execution import ExperimentExecutionView
from pyromind_runtime.domain.experiment_plans import ExperimentContext
from pyromind_runtime.domain.preparation import ProjectView
from pyromind_runtime.domain.snapshot import ConversationSnapshot


def test_memory_scans_once_and_matches_plan_attempt_for_each_active_task():
    project = ProjectView(
        project_id="p",
        conversation_id="c",
        plan_sequence=3,
        creation_command_id="start",
        superseded_task_ids=("replaced",),
        plan=ExperimentContext.model_validate(
            {
                "stages": [{"id": "eval", "kind": "measure", "name": "Eval"}],
                "tasks": [
                    {"id": task, "name": task, "kind": "score", "stage_id": "eval"}
                    for task in ("retry", "replaced", "missing", "legacy")
                ],
            }
        ),
    )
    snapshot = ConversationSnapshot(
        conversation_id="c", capabilities=HarnessCapabilities()
    )
    select = ConversationRuntime._project_memory_attempts
    assert select(snapshot, project) == dict.fromkeys(("retry", "missing", "legacy"))

    def run(task, attempt, name, **updates):
        return ExperimentExecutionView(
            project_id=updates.get("project_id", "p"),
            plan_sequence=updates.get("plan_sequence", 3),
            role_id=updates.get("role_id", "main"),
            state=updates.get("state", "succeeded"),
            task_id=task,
            task_name=task,
            run_id=name,
            plan_attempt=attempt,
            report_state="not_started",
        )

    class History(tuple):
        scans = 0

        def __iter__(self):
            self.scans += 1
            return super().__iter__()

    history = History(
        (
            run("legacy", None, "original"),
            run("legacy", 1, "explicit-first"),
            run("retry", 3, "failure", state="failed"),
            run("retry", 3, "tie"),
            run("retry", 2, "earlier"),
            run("retry", 4, "wrong-project", project_id="other"),
            run("retry", 4, "older-plan", plan_sequence=2),
            run("retry", 4, "wrong-role", role_id="eval"),
            run("replaced", 1, "old"),
            run("unknown", 1, "extra"),
        )
    )
    snapshot = snapshot.model_copy(update={"experiment_executions": history})
    attempts = select(snapshot, project)
    assert history.scans == 1
    assert list(attempts) == ["retry", "missing", "legacy"]
    assert attempts == {"retry": history[2], "missing": None, "legacy": history[0]}
    for task_id, attempt in attempts.items():
        assert attempt is ConversationRuntime._plan_attempt(snapshot, project, task_id)

    recovered = run("retry", 4, "recovery")
    updated = snapshot.model_copy(
        update={"experiment_executions": (*history, recovered)}
    )
    assert select(updated, project)["retry"] is recovered
    assert select(snapshot, project)["retry"] is history[2]
