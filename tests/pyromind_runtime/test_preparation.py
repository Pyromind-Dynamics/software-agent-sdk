from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import httpx
import pytest
import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from sqlalchemy import event

from harness_adapter.pi_adapter import PiAdapter
from harness_adapter.pi_adapter.persistence import PiSessionFiles
from pyromind_agent_server.api.router import create_product_router
from pyromind_agent_server.profiles import ECHOMIND_PRODUCT_PROFILE
from pyromind_runtime.application.conversation_runtime import ConversationRuntime
from pyromind_runtime.application.model_evaluation_plan import (
    checkpoint_training_validation,
    training_dataset_inputs,
)
from pyromind_runtime.application.preparation import (
    Preparations,
    plan_issues,
    validate_workflow_catalog,
)
from pyromind_runtime.domain.capabilities import HarnessCapabilities
from pyromind_runtime.domain.commands import CreateProjectCommand, UserMessageCommand
from pyromind_runtime.domain.content import JsonObject, TextContent
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.events import ProductEvent
from pyromind_runtime.domain.experiment_plans import (
    ExperimentContext,
    PlanConflictError,
    PlanOwner,
)
from pyromind_runtime.domain.preparation import (
    PREPARATION_TOOLS,
    PreparationPolicy,
    PreparationState,
    PreparationView,
    SetIterationPlan,
    SetPreparationPlan,
)
from pyromind_runtime.domain.snapshot import ConversationSnapshot
from pyromind_runtime.infrastructure.file_product_store import FileProductStore
from pyromind_runtime.infrastructure.sql_preparation import (
    SQLPreparationStore,
    preparations,
)
from pyromind_runtime.infrastructure.sql_project_store import metadata, projects
from pyromind_runtime.ports.harness import DelegatedRole, SessionSpec

from .fake_adapter import FakeAdapter
from .test_product_api import _app


@pytest.mark.parametrize(
    ("stage", "kind"), [("init", "bench"), ("dataset", "clean_label")]
)
def test_primary_report_is_optional_and_unique(stage, kind):
    policy = ECHOMIND_PRODUCT_PROFILE.preparation_policy
    assert policy is not None
    body = {
        "stages": [{"id": "stage", "kind": stage, "name": "Report stage"}],
        "tasks": [
            {
                "id": "score",
                "kind": kind,
                "stage_id": "stage",
                "name": "Score predictions",
                "outputs": [{"name": "baseline_results"}],
            }
        ],
    }
    legacy = ExperimentContext.model_validate(body)
    assert "kind" not in legacy.tasks[0].model_dump(mode="json")["outputs"][0]
    validate_workflow_catalog(policy, legacy)
    body["tasks"][0]["outputs"][0]["kind"] = "report"
    declared = ExperimentContext.model_validate(body)
    validate_workflow_catalog(policy, declared)
    body["tasks"][0]["outputs"].append({"name": "duplicate", "kind": "report"})
    with pytest.raises(ValueError, match="only one primary report"):
        ExperimentContext.model_validate(body)


@pytest.fixture
def preparation_setup(tmp_path):
    engine = sa.create_engine(
        f"sqlite:///{tmp_path / 'preparation.sqlite'}",
        connect_args={"check_same_thread": False},
    )
    metadata.create_all(engine)
    store = SQLPreparationStore(engine)
    owner = PlanOwner(
        user_id="42", conversation_id="conversation", profile_id="prepared"
    )
    policy = PreparationPolicy.model_validate(
        {
            "allowed_roles": ["eval"],
            "workflow_nodes": [
                {
                    "id": "measure",
                    "name": "Measure",
                    "roles": ["eval"],
                    "max_instances": 1,
                    "tasks": [{"id": "score"}],
                },
                {"id": "future", "name": "Future"},
            ],
        }
    )
    store.initialize(owner)
    yield store, owner, policy
    engine.dispose()


@pytest.fixture
def ready_request():
    return SetPreparationPlan.model_validate(
        {
            "entry_task_id": "first",
            "plan": {
                "goal": "Evaluate model with the confirmed rubric",
                "constraints": ["Use the held-out samples, not training labels."],
                "resources": [
                    {
                        "id": "data",
                        "name": "Data",
                        "storage_path": "/workspace/eval.jsonl",
                    }
                ],
                "stages": [{"id": "evaluation", "kind": "measure", "name": "Eval"}],
                "tasks": [
                    {
                        "id": "first",
                        "kind": "score",
                        "name": "Evaluate",
                        "description": "Evaluate data and deliver a report.",
                        "stage_id": "evaluation",
                        "inputs": [{"name": "dataset", "resource_id": "data"}],
                    }
                ],
            },
        }
    )


def test_plan_submission_schema():
    assert set(PREPARATION_TOOLS) == {"set_preparation_plan", "set_iteration_plan"}
    schema = SetPreparationPlan.model_json_schema()
    assert set(schema["properties"]) == {
        "plan",
        "entry_task_id",
        "training_method",
        "reward_approval_id",
        "baseline_run_id",
        "route_evidence",
    }
    assert {"training_method", "reward_approval_id"}.isdisjoint(schema["required"])
    assert {"goal", "stages", "tasks"} <= set(
        schema["$defs"]["ExperimentContext"]["required"]
    )
    assert {"kind", "stage_id"} <= set(schema["$defs"]["ExperimentTask"]["required"])


@pytest.mark.parametrize("tool", [SetPreparationPlan, SetIterationPlan])
def test_new_plans_use_input_identity_without_agent_choice(tool, ready_request):
    schema = tool.model_json_schema()["$defs"]["TrainingDataSpec"]
    assert "split_unit" not in schema["properties"]
    body = ready_request.model_dump(mode="json")
    body["plan"]["stages"][0]["kind"] = "train"
    task = body["plan"]["tasks"][0]
    task["kind"] = "train_run"
    task["training_data"] = {
        "splits": {"train": "/workspace/train.jsonl"},
        "train_fields": {"messages_field": "messages"},
    }
    spec = tool.model_validate(body).plan.tasks[0].training_data
    assert spec.split_unit == "record"
    task["training_data"]["split_unit"] = "media"
    with pytest.raises(ValueError, match="split_unit"):
        tool.model_validate(body)
    # Previously confirmed plans keep their original constraints when reloaded.
    legacy = ExperimentContext.model_validate(body["plan"])
    assert legacy.tasks[0].training_data is not None
    assert legacy.tasks[0].training_data.split_unit == "media"


def test_submit_plan_exposes_review_state_without_checklist(
    preparation_setup, ready_request
):
    store, owner, policy = preparation_setup
    before = PreparationView.from_state(store.get(owner), policy)
    assert before.phase == "collecting"
    ready = Preparations(store).set_plan(owner, ready_request, policy, 0)
    assert ready.phase == "ready" and ready.entry_task is not None
    assert ready.entry_task.role_id == "eval"
    assert ready.entry_task.task.inputs == {"dataset": "/workspace/eval.jsonl"}
    view = PreparationView.from_state(ready, policy)
    assert view.phase == "ready" and not view.review_pending
    assert view.policy == policy
    assert not {"facts", "evidence", "missing"} & view.model_dump().keys()
    assert store.project(owner) is None
    with store.engine.connect() as conn:
        document = conn.scalar(sa.select(preparations.c.document))
        assert not {"facts", "evidence", "missing", "policy"} & document.keys()
        assert conn.scalar(sa.select(sa.func.count()).select_from(projects)) == 0


def test_preparation_size_limit_includes_plan_history(preparation_setup, ready_request):
    store, owner, policy = preparation_setup
    ready = Preparations(store).set_plan(owner, ready_request, policy, 0)
    store.activate(owner, ready.revision, "start")
    draft = store.restart_preparation(owner, ready.revision, cluster=None)
    assert draft.plan_history

    draft = draft.model_copy(update={"plan": ExperimentContext()})
    overhead = len(json.dumps(draft.model_dump(mode="json")).encode())
    goal = "x" * (10 * 1024 * 1024 - overhead)
    at_limit = draft.model_copy(update={"plan": ExperimentContext(goal=goal)})
    saved = store.save(owner, at_limit, draft.revision)
    oversized = saved.model_copy(update={"plan": ExperimentContext(goal=goal + "x")})
    with pytest.raises(ValueError, match="10 MiB"):
        store.save(owner, oversized, saved.revision)
    assert store.get(owner) == saved


@pytest.mark.parametrize("validation", [True, False])
def test_managed_train_plan_requires_validation_before_activation(
    preparation_setup, ready_request, validation
):
    store, owner, _ = preparation_setup
    policy = ECHOMIND_PRODUCT_PROFILE.preparation_policy
    assert policy is not None
    policy = policy.model_copy(update={"baseline_required_for": ()})
    body = ready_request.model_dump()
    body["plan"]["stages"][0]["kind"] = "train"
    task = body["plan"]["tasks"][0]
    task["kind"] = "train_run"
    task["outputs"] = [{"name": "checkpoints", "kind": "model"}]
    if validation:
        task["inputs"][0]["name"] = "training_validation"
    request = SetPreparationPlan.model_validate(body)
    preparations = Preparations(store)
    if not validation:
        with pytest.raises(ValueError, match="training_validation"):
            preparations.set_plan(
                owner, request, policy, 0, require_checkpoint_eval=True
            )
        assert store.get(owner).phase == "collecting"
        return
    saved = preparations.set_plan(
        owner, request, policy, 0, require_checkpoint_eval=True
    )
    assert saved.plan is not None
    assert [stage.kind for stage in saved.plan.stages] == ["train", "eval"]
    assert saved.plan.tasks[-1].kind == "analysis"


def test_checkpoint_evaluations_and_comparison_share_one_draft_stage(preparation_setup):
    store, owner, _ = preparation_setup
    policy = ECHOMIND_PRODUCT_PROFILE.preparation_policy
    assert policy is not None
    body = {
        "entry_task_id": "first",
        "plan": {
            "goal": "Compare saved checkpoints",
            "resources": [
                {
                    "id": "data",
                    "name": "Validation",
                    "storage_path": "/workspace/val.jsonl",
                }
            ],
            "stages": [
                {"id": "dataset", "kind": "dataset", "name": "Dataset"},
                *[
                    {"id": id_, "kind": "eval", "name": id_}
                    for id_ in ("step9", "step18", "compare")
                ],
            ],
            "tasks": [
                {
                    "id": "first",
                    "kind": "clean_label",
                    "stage_id": "dataset",
                    "name": "Dataset",
                    "inputs": [{"name": "dataset", "resource_id": "data"}],
                },
                *[
                    {
                        "id": id_,
                        "kind": "model_eval",
                        "stage_id": id_,
                        "name": id_,
                        "outputs": [{"name": "evaluation"}],
                    }
                    for id_ in ("step9", "step18")
                ],
                {
                    "id": "compare",
                    "kind": "analysis",
                    "stage_id": "compare",
                    "name": "Compare",
                    "inputs": [
                        {"name": id_, "task_id": id_, "output_name": "evaluation"}
                        for id_ in ("step9", "step18")
                    ],
                },
            ],
            "edges": [
                {"source": "dataset", "target": "step9"},
                {"source": "dataset", "target": "step18"},
                {"source": "step9", "target": "compare"},
                {"source": "step18", "target": "compare"},
            ],
        },
    }
    request = SetPreparationPlan.model_validate(body)
    preparation = Preparations(store)
    saved = preparation.set_plan(owner, request, policy, 0)
    assert saved.plan is not None
    assert [stage.id for stage in saved.plan.stages] == ["dataset", "eval"]
    assert [(edge.source, edge.target) for edge in saved.plan.edges] == [
        ("dataset", "eval")
    ]
    assert [(task.id, task.stage_id) for task in saved.plan.tasks] == [
        ("first", "dataset"),
        ("step9", "eval"),
        ("step18", "eval"),
        ("compare", "eval"),
    ]
    assert saved.plan.tasks[-1].inputs == request.plan.tasks[-1].inputs
    assert [task.id for task in saved.plan.tasks if task.requires_dataset_studio] == [
        "first"
    ]

    legacy = store.save(
        owner,
        saved.model_copy(
            update={
                "plan": request.plan.model_copy(
                    update={
                        "tasks": (
                            saved.plan.tasks[0],
                            *request.plan.tasks[1:],
                        )
                    }
                )
            }
        ),
        saved.revision,
    )
    refreshed = preparation.refresh_draft(owner)
    assert refreshed.plan == saved.plan and refreshed.revision == legacy.revision + 1
    assert preparation.refresh_draft(owner) == refreshed
    with pytest.raises(PlanConflictError):
        store.activate(owner, legacy.revision, "old-preview")
    assert store.activate(owner, refreshed.revision, "new-preview").plan == saved.plan


def test_new_message_withdraws_ready_and_rejects_stale_context_and_button(
    preparation_setup, ready_request
):
    store, owner, policy = preparation_setup
    ready = Preparations(store).set_plan(owner, ready_request, policy, 0)
    store.invalidate(owner, "user-edit")
    current = store.get(owner)
    assert current.review_pending and current.phase == "planning"
    assert PreparationView.from_state(current, policy).review_pending
    store.invalidate(owner, "user-edit")
    assert store.get(owner) == current
    with pytest.raises(PlanConflictError):
        store.activate(owner, ready.revision, "old-button")
    with pytest.raises(PlanConflictError):
        Preparations(store).set_plan(owner, ready_request, policy, ready.revision)
    refreshed = Preparations(store).set_plan(
        owner, ready_request, policy, current.revision
    )
    assert not refreshed.review_pending and refreshed.phase == "ready"


def test_project_creation_is_atomic_deduplicated_and_isolated(
    preparation_setup, ready_request
):
    store, owner, policy = preparation_setup
    ready = Preparations(store).set_plan(owner, ready_request, policy, 0)

    def create(index):
        return SQLPreparationStore(store.engine).activate(
            owner, ready.revision, f"button-{index}", cluster="us-west-1#pre"
        )

    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(create, range(3)))
    assert len({result.project_id for result in results}) == 1
    with store.engine.connect() as conn:
        assert conn.scalar(sa.select(sa.func.count()).select_from(projects)) == 1
        assert conn.scalar(sa.select(projects.c.cluster)) == "us-west-1#pre"
        assert (
            conn.scalar(sa.select(projects.c.workflow_plan_path))
            == "public_data/workflowPLAN.json"
        )
        assert not {"experiment_task_runs", "experiment_work"} & set(
            sa.inspect(conn).get_table_names()
        )
    for key in ("user_id", "profile_id", "conversation_id"):
        foreign = owner.model_copy(update={key: "foreign"})
        with pytest.raises(PermissionError):
            store.get(foreign)
        assert store.project(foreign) is None
    with pytest.raises(ValueError, match="activated"):
        Preparations(store).set_plan(owner, ready_request, policy, ready.revision)


def test_project_plan_path_migration_preserves_existing_data(tmp_path):
    url = f"sqlite:///{tmp_path / 'migration.sqlite'}"
    config = Config()
    config.set_main_option(
        "script_location",
        str(
            Path(__file__).resolve().parents[2]
            / "pyromind-agent-server/pyromind_agent_server/plan_migrations"
        ),
    )
    config.attributes["database_url"] = url
    command.upgrade(config, "0006_project_cluster")
    engine = sa.create_engine(url)
    try:
        legacy = sa.Table("experiment_projects", sa.MetaData(), autoload_with=engine)
        with engine.begin() as conn:
            conn.execute(
                legacy.insert().values(
                    project_id="existing",
                    owner_key="owner",
                    user_id="42",
                    conversation_id="conversation",
                    current_revision=0,
                )
            )
        command.upgrade(config, "0007_project_plan_path")
        command.upgrade(config, "0007_project_plan_path")
        migrated = sa.Table("experiment_projects", sa.MetaData(), autoload_with=engine)
        with engine.connect() as conn:
            row = conn.execute(sa.select(migrated)).mappings().one()
        assert row["project_id"] == "existing"
        assert row["workflow_plan_path"] is None
        assert row["current_revision"] == 0
    finally:
        engine.dispose()


def test_project_creation_failure_rolls_back_without_losing_review(
    preparation_setup, ready_request
):
    store, owner, policy = preparation_setup
    ready = Preparations(store).set_plan(owner, ready_request, policy, 0)

    def fail(_conn, _cursor, statement, _parameters, _context, _executemany):
        if statement.startswith("UPDATE experiment_preparations"):
            raise RuntimeError("preparation activation failed")

    event.listen(store.engine, "before_cursor_execute", fail)
    try:
        with pytest.raises(RuntimeError, match="activation failed"):
            store.activate(owner, ready.revision, "create")
    finally:
        event.remove(store.engine, "before_cursor_execute", fail)
    assert store.project(owner) is None
    assert store.get(owner) == ready


def test_project_plan_reuses_accepted_preparation(preparation_setup, ready_request):
    store, owner, policy = preparation_setup
    first = Preparations(store).set_plan(owner, ready_request, policy, 0)
    ready = Preparations(store).set_plan(owner, ready_request, policy, first.revision)
    project = store.activate(owner, ready.revision, "create", cluster="cluster")
    assert project.plan_sequence == ready.revision
    assert store.project(owner) == project
    assert store.activate(owner, 0, "another-command") == project
    assert not {
        "current_revision",
        "context",
        "context_sequence",
        "creation_metadata",
    } & set(projects.c.keys())
    with store.engine.connect() as conn:
        assert conn.scalar(sa.select(projects.c.creation_command_id)) == "create"


@pytest.mark.parametrize(
    "change,error",
    [
        ({"entry_task_id": "unknown"}, "entry_task_id"),
        ({"goal": ""}, "goal"),
        ({"stage_kind": "unknown"}, r"stages\[0\].kind"),
        ({"stage_kind": "future"}, "unimplemented"),
        ({"task_kind": "unknown"}, "allowed task kinds: score"),
        ({"stage_id": "unknown"}, "unknown stage"),
        ({"inputs": []}, "concrete inputs"),
        (
            {"inputs": [{"name": "data", "resource_id": "unknown"}]},
            "unknown resource",
        ),
        ({"storage_path": None}, "concrete inputs"),
        ({"disabled": True}, "enabled plan stage"),
        ({"credential": True}, "credentials cannot be persisted"),
    ],
)
def test_invalid_plan_does_not_save_or_create(
    preparation_setup, ready_request, change, error
):
    store, owner, policy = preparation_setup
    arguments = ready_request.model_dump(mode="json")
    plan = arguments["plan"]
    if "entry_task_id" in change:
        arguments["entry_task_id"] = change["entry_task_id"]
    for key in ("goal",):
        if key in change:
            plan[key] = change[key]
    if "stage_kind" in change:
        plan["stages"][0]["kind"] = change["stage_kind"]
    if change.get("disabled"):
        plan["stages"][0]["enabled"] = False
    for source, target in (
        ("task_kind", "kind"),
        ("stage_id", "stage_id"),
        ("inputs", "inputs"),
    ):
        if source in change:
            plan["tasks"][0][target] = change[source]
    if "storage_path" in change:
        plan["resources"][0]["storage_path"] = change["storage_path"]
    if change.get("credential"):
        plan["tasks"][0]["inputs"][0]["name"] = "authorization"
    with pytest.raises(ValueError, match=error):
        Preparations(store).set_plan(
            owner, SetPreparationPlan.model_validate(arguments), policy, 0
        )
    assert store.get(owner) == PreparationState()
    assert store.project(owner) is None


@pytest.mark.parametrize("field", ["facts", "missing", "evidence", "policy"])
def test_preparation_state_rejects_removed_checklist_fields(field):
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        PreparationState.model_validate({field: {}})


@pytest.mark.parametrize("field", ["checklist_id", "version", "fields"])
def test_preparation_policy_rejects_removed_checklist_fields(preparation_setup, field):
    _, _, policy = preparation_setup
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        PreparationPolicy.model_validate({**policy.model_dump(), field: {}})


@pytest.mark.parametrize("running", [False, True])
async def test_runtime_snapshot_restore_and_project_notification(
    preparation_setup, ready_request, tmp_path, monkeypatch, running
):
    store, owner, policy = preparation_setup
    adapter = FakeAdapter()
    context = RequestContext(
        user_id=owner.user_id, profile_id=owner.profile_id, x_cluster="us-west-1#pre"
    )
    root = tmp_path / "conversations"
    runtime = ConversationRuntime(root, adapter, preparation_store=store)
    try:
        initial = await runtime.create_conversation(
            SessionSpec(
                conversation_id=owner.conversation_id,
                user_id=owner.user_id,
                profile_id=owner.profile_id,
                workspace_root=str(root),
                preparation_policy=policy,
                tool_allowlist=("read", "set_preparation_plan"),
                development_tool_allowlist=("read", "write", "subagent", "ask_user"),
                command_allowlist=("user_message", "create_project"),
                delegated_roles=(DelegatedRole(name="eval"),),
            ),
            context,
        )
        assert initial.preparation is not None
        assert initial.preparation.phase == "collecting"
        for name in ("get_preparation", "update_preparation", "inspect_resource"):
            with pytest.raises(PermissionError):
                await runtime.preparation_call(owner.conversation_id, name, {}, context)
        with pytest.raises(ValueError, match="model context"):
            await runtime.preparation_call(
                owner.conversation_id,
                "set_preparation_plan",
                ready_request.model_dump(mode="json"),
                context,
            )
        revision = await runtime.preparation_revision(owner.conversation_id, context)
        store_handle = runtime._store(owner.conversation_id)
        if running:
            store_handle.append(
                ProductEvent(
                    conversation_id=owner.conversation_id,
                    type="status.changed",
                    payload={"status": "running"},
                    run_id="preparing",
                )
            )
            store_handle.append(
                ProductEvent(
                    conversation_id=owner.conversation_id,
                    event_id="queued:preparation-evidence:run-1",
                    type="task.queued",
                    payload={
                        "task_id": "preparation-evidence:run-1",
                        "kind": "preparation_evidence",
                        "instruction": "Verified preparation evidence is available.",
                    },
                )
            )
        result = await runtime.preparation_call(
            owner.conversation_id,
            "set_preparation_plan",
            ready_request.model_dump(mode="json"),
            replace(context, preparation_revision=revision),
        )
        assert result["phase"] == "ready" and result["revision"] == 1
        assert result["approval_required"] is True
        assert (
            isinstance(result["message"], str) and "confirmation" in result["message"]
        )
        assert not store_handle.load_snapshot().experiment_queue
        assert not store_handle.permits_tool("write")
        if running:
            with pytest.raises(ValueError, match="wait for queued requirements"):
                await runtime.submit_command(
                    owner.conversation_id,
                    CreateProjectCommand(
                        command_id="early", expected_preparation_revision=1
                    ),
                    context,
                )
            store_handle.append(
                ProductEvent(
                    conversation_id=owner.conversation_id,
                    type="status.changed",
                    payload={"status": "finished"},
                    run_id="preparing",
                )
            )
        snapshot = await runtime.get_snapshot(owner.conversation_id, context)
        assert snapshot.preparation is not None
        assert snapshot.preparation.phase == "ready"
        assert store.project(owner) is None and not adapter.external_task_notifications
        with pytest.raises(PlanConflictError, match="preparation changed"):
            await runtime.submit_command(
                owner.conversation_id,
                CreateProjectCommand(
                    command_id="stale", expected_preparation_revision=0
                ),
                context,
            )
        assert store.project(owner) is None and not adapter.external_task_notifications
        command = CreateProjectCommand(
            command_id="create", expected_preparation_revision=1
        )
        attach = runtime._ensure_active

        async def attach_after_commit(cid, ctx):
            (saved,) = runtime._store(cid).command_receipts(command.command_id)
            assert saved.status == "completed"
            return await attach(cid, ctx)

        with monkeypatch.context() as patch:
            patch.setattr(runtime, "_ensure_active", attach_after_commit)
            receipt = await runtime.submit_command(
                owner.conversation_id, command, context
            )
        assert receipt.status == "completed"
        assert (
            await runtime.submit_command(owner.conversation_id, command, context)
            == receipt
        )
        notification = adapter.external_task_notifications[-1][1]
        assert notification.kind == "project_start"
        assert "The user approved" not in notification.hidden_text
        assert "The Project is active." in notification.hidden_text
        assert "runtime.tasks" not in notification.hidden_text
        assert "entry_task" in notification.hidden_text
        assert '"plan":' not in notification.hidden_text
        assert "workflowPLAN.json" in notification.hidden_text
        assert (
            "held-out" in notification.hidden_text
            and '"facts"' not in notification.hidden_text
        )
        assert len(adapter.external_task_notifications) == 1
    finally:
        await runtime.close()
    restored = ConversationRuntime(root, FakeAdapter(), preparation_store=store)
    try:
        snapshot = await restored.get_snapshot(owner.conversation_id, context)
        assert snapshot.project is not None
        assert snapshot.preparation is not None
        assert snapshot.preparation.phase == "active"
        listed = await restored.list_snapshots(context)
        assert listed[0].preparation == snapshot.preparation
        with pytest.raises(PermissionError):
            await restored.get_snapshot(
                owner.conversation_id, replace(context, profile_id="foreign")
            )
    finally:
        await restored.close()


async def test_listing_after_database_switch_keeps_missing_owners_isolated(
    preparation_setup, tmp_path, caplog, monkeypatch
):
    store, owner, policy = preparation_setup
    root = tmp_path / "conversations"
    context = RequestContext(user_id=owner.user_id, profile_id=owner.profile_id)
    runtime = ConversationRuntime(root, FakeAdapter(), preparation_store=store)
    for cid in (owner.conversation_id, "old-a", "old-b"):
        directory = root / cid
        directory.mkdir(parents=True)
        FileProductStore(directory).create(
            ConversationSnapshot(
                conversation_id=cid, capabilities=HarnessCapabilities()
            ),
            user_id=owner.user_id,
            profile_id=owner.profile_id,
            preparation_policy=policy,
        )
    loaded = []
    load = runtime._load_saved_snapshot

    async def track_loaded(cid, *args, **kwargs):
        loaded.append(cid)
        return await load(cid, *args, **kwargs)

    monkeypatch.setattr(runtime, "_load_saved_snapshot", track_loaded)
    try:
        with caplog.at_level("INFO"):
            listed = await runtime.list_snapshots(context)
        assert loaded == [owner.conversation_id]
        assert [row.conversation_id for row in listed] == [owner.conversation_id]
        assert "Skipped 2 conversations without preparation records" in caplog.text
        assert "skipping unreadable conversation" not in caplog.text
        with pytest.raises(PermissionError):
            await runtime.get_snapshot("old-a", context)
        assert not await runtime.list_snapshots(replace(context, profile_id="foreign"))
        with store.engine.connect() as conn:
            assert (
                conn.scalar(sa.select(sa.func.count()).select_from(preparations)) == 1
            )
    finally:
        await runtime.close()


async def test_bound_project_cluster_wins_over_stale_request_routing(
    preparation_setup, ready_request, tmp_path
):
    preparation_store, owner, policy = preparation_setup
    adapter = FakeAdapter()
    conversations = tmp_path / "conversations"
    runtime = ConversationRuntime(
        conversations, adapter, preparation_store=preparation_store
    )
    context = RequestContext(
        user_id=owner.user_id,
        profile_id=owner.profile_id,
        x_cluster="us-west-1",
    )
    conversation_id = owner.conversation_id
    product_store = FileProductStore(conversations / conversation_id)
    await runtime.create_conversation(
        SessionSpec(
            conversation_id=conversation_id,
            user_id=owner.user_id,
            profile_id=owner.profile_id,
            workspace_root=str(conversations),
            preparation_policy=policy,
            delegated_roles=(DelegatedRole(name="eval"),),
        ),
        context,
    )
    try:
        snapshot = await runtime.get_snapshot(conversation_id, context)
        assert snapshot.project is None
        assert product_store.load_x_cluster() == "us-west-1"

        ready = Preparations(preparation_store).set_plan(
            owner, ready_request, policy, 0
        )
        project = preparation_store.activate(
            owner, ready.revision, "create", cluster="us-west-2"
        )
        assert project.cluster == "us-west-2"

        snapshot = await runtime.get_snapshot(conversation_id, context)
        assert snapshot.project == project
        assert product_store.load_x_cluster() == "us-west-2"

        product_store.save_x_cluster("us-west-1")
        stream = runtime.stream_events(conversation_id, 0, context)
        try:
            assert (await anext(stream)).conversation_id == conversation_id
            assert product_store.load_x_cluster() == "us-west-2"
        finally:
            await stream.aclose()

        product_store.save_x_cluster("us-west-1")
        receipt = await runtime.submit_command(
            conversation_id,
            UserMessageCommand(
                command_id="continue", content=(TextContent(text="Continue debugging"),)
            ),
            context,
        )
        assert receipt.status == "completed"
        assert adapter.sent[-1][2].x_cluster == "us-west-2"
        assert product_store.load_x_cluster() == "us-west-2"
    finally:
        await runtime.close()


async def test_http_prepare_create_and_cross_profile_denial(
    preparation_setup, tmp_path
):
    from pyromind_agent_server.api.echomind_lineage import router as lineage_router
    from pyromind_agent_server.experiment_plan_projects import (
        EchoMindExperimentPlanProjectBinder,
    )
    from pyromind_runtime.domain.events import ExecutionResource

    store, _, _ = preparation_setup
    adapter = FakeAdapter("pi")
    adapter.capabilities = adapter.capabilities.model_copy(
        update={"user_input_reply": True}
    )
    runtime = ConversationRuntime(
        tmp_path / "conversations",
        adapter,
        default_harness_id="pi",
        preparation_store=store,
        experiment_plan_project_binder=EchoMindExperimentPlanProjectBinder(
            tmp_path / "conversations"
        ),
    )
    profile = replace(ECHOMIND_PRODUCT_PROFILE, harness_id="pi")
    app = _app(tmp_path, runtime)
    app.include_router(create_product_router(profile))
    app.include_router(lineage_router)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
            headers={"x-pyromind-debug-user-id": "42"},
        ) as client:
            response = await client.post(
                profile.route_prefix, json={"llm": {"model": "test"}}
            )
            assert response.status_code == 201, response.text
            identity = response.json()["conversation_id"]
            pid = response.json()["project_identity"]["project_id"]
            assert adapter.created_specs[0].resource_scope == pid
            assert adapter.created_specs[0].session_relay == profile.session_relay
            assert "session_relay" not in response.json()
            ctx = RequestContext(
                user_id="42", profile_id=profile.profile_id, x_cluster="west"
            )
            await runtime.record_execution_resource(
                pid,
                identity,
                ctx,
                ExecutionResource(
                    kind="actor", resource_id="account/actor", cluster="west"
                ),
            )
            path = f"/api/echomind/projects/{pid}/lineage/resources"
            result = await client.get(path, headers={"x-cluster": "west"})
            assert result.status_code == 200, result.text
            assert [r["resource_id"] for r in result.json()["items"]] == [
                "account/actor"
            ]
            assert (
                await client.get(path, headers={"x-cluster": "east"})
            ).status_code == 409
            assert (
                await client.get(
                    path,
                    headers={"x-cluster": "west", "x-pyromind-debug-user-id": "other"},
                )
            ).status_code == 404
            view = response.json()["preparation"]
            assert view["phase"] == "collecting"
            assert not {"facts", "missing", "evidence"} & view.keys()
            foreign = await client.get(
                f"/api/v2/pyromind/conversations/{identity}/preparation"
            )
            assert foreign.status_code == 404
            assert (
                await client.get(f"{profile.route_prefix}/{identity}/project")
            ).json() is None
    finally:
        await runtime.close()


async def test_prompt_refresh_uses_the_saved_model_after_release(
    preparation_setup, tmp_path, monkeypatch, register_model_gateway
):
    store, _, _ = preparation_setup
    root = tmp_path / "conversations"
    profile = ECHOMIND_PRODUCT_PROFILE
    search_tools = {"find", "grep"}
    assert profile.session_relay is not None
    old = replace(
        profile,
        route_prefix="/v42",
        configuration_version=42,
        replace_default_prompt=False,
        model_prompts=None,
        session_relay=profile.session_relay.model_copy(
            update={"system_prompt": "Legacy instructions for handoff_to_platform."}
        ),
        skill_allowlist=tuple(
            skill
            for skill in profile.skill_allowlist or ()
            if skill != "training-resource-config"
        ),
        tool_allowlist=tuple(
            tool for tool in profile.tool_allowlist or () if tool not in search_tools
        ),
        development_tool_allowlist=tuple(
            tool
            for tool in profile.development_tool_allowlist or ()
            if tool not in search_tools
        ),
    )
    model = "openai/deepseek-v4-flash-0731"
    selected = profile.for_model(model)
    assert selected is not profile
    base_url = "http://localhost:8000/v1"
    register_model_gateway(base_url)
    monkeypatch.setenv("LLM_MODEL", "gpt-4o")
    runtime = ConversationRuntime(
        root,
        PiAdapter(root, terminal_backend="os-sandbox"),
        default_harness_id="pi",
        preparation_store=store,
    )
    app = _app(tmp_path, runtime)
    for version in (old, profile):
        app.include_router(create_product_router(version))
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
            headers={
                "x-pyromind-debug-user-id": "42",
                "authorization": "Bearer local-test",
            },
        ) as client:
            for version in (old, profile):
                response = await client.post(
                    version.route_prefix,
                    json={"llm": {"model": model, "base_url": base_url}},
                )
                assert response.status_code == 201, response.text
                conversation_id = response.json()["conversation_id"]
                files = PiSessionFiles(root / conversation_id)
                initial = version.for_model(model)
                session = files.load_session()
                assert (
                    session["replace_default_prompt"] == version.replace_default_prompt
                )
                assert session["product_instructions"] == initial.instructions
                assert initial.session_relay is not None
                assert session["session_relay"] == initial.session_relay.model_dump(
                    mode="json"
                )
                status = await client.get(
                    f"{version.route_prefix}/{conversation_id}/snapshot"
                )
                assert status.status_code == 200
                assert await runtime._release(conversation_id, reason="test-release")
                with pytest.raises(PermissionError):
                    await runtime.session_model_id(
                        conversation_id, RequestContext(user_id="42")
                    )
                refreshed = await client.get(
                    f"{profile.route_prefix}/{conversation_id}/snapshot"
                )
                assert refreshed.status_code == 200, refreshed.text
                assert files.load_session()["replace_default_prompt"] is True
                assert (
                    files.load_session()["product_instructions"]
                    == selected.instructions
                )
                assert selected.session_relay is not None
                assert files.load_session()["session_relay"] == (
                    selected.session_relay.model_dump(mode="json")
                )
                saved = FileProductStore(root / conversation_id)
                assert saved.configuration_version() == profile.configuration_version
                assert (
                    "training-resource-config"
                    in (files.load_session()["skill_allowlist"])
                )
                assert (
                    "training-resource-config"
                    in (saved.access_policy()["skill_allowlist"])
                )
                assert "training-resource-config" in (
                    saved.development_policy().skill_allowlist or ()
                )
                assert (
                    "generate-workflow-dsl"
                    not in (saved.access_policy()["skill_allowlist"])
                )
                assert search_tools <= set(files.load_session()["tool_allowlist"])
                assert search_tools <= set(
                    saved.development_policy().tool_allowlist or ()
                )
                assert (
                    saved.development_policy().product_instructions
                    == selected.development_product_instructions
                )
    finally:
        await runtime.close()


@pytest.mark.parametrize("initial", [False, True])
async def test_project_identity_name_and_resource_lineage_precede_plan(
    preparation_setup,
    ready_request,
    tmp_path,
    initial,
    monkeypatch,
):
    from pyromind_agent_server.echomind_projects import ProjectStore
    from pyromind_agent_server.experiment_plan_projects import (
        EchoMindExperimentPlanProjectBinder,
    )
    from pyromind_runtime.domain.events import ExecutionResource

    store, owner, policy = preparation_setup
    root = tmp_path / "conversations"
    context = RequestContext(
        user_id=owner.user_id, profile_id=owner.profile_id, x_cluster="cluster"
    )
    message = (TextContent(text="Compare these two models on the incoming images"),)
    resource = ExecutionResource(kind="sandbox", resource_id="first", cluster="cluster")
    calls = []

    async def title(text):
        calls.append(text)
        if not initial:
            raise TimeoutError
        return "Image model comparison"

    class PrewarmingAdapter(FakeAdapter):
        async def create_session(self, spec: SessionSpec, context: RequestContext):
            identity = store.identity(owner)
            assert identity and spec.resource_scope == identity.project_id
            await runtime.record_execution_resource(
                identity.project_id, spec.conversation_id, context, resource
            )
            return await super().create_session(spec, context)

    adapter = PrewarmingAdapter()
    runtime = ConversationRuntime(
        root,
        adapter,
        preparation_store=store,
        title_generator=title,
        experiment_plan_project_binder=EchoMindExperimentPlanProjectBinder(root),
    )
    monkeypatch.setenv("PYROMIND_PROJECT_LINEAGE_ENABLED", "1")
    monkeypatch.delenv("PYROMIND_PROJECT_LINEAGE_PROJECT_IDS", raising=False)
    try:
        snapshot = await runtime.create_conversation(
            SessionSpec(
                conversation_id=owner.conversation_id,
                user_id=owner.user_id,
                profile_id=owner.profile_id,
                workspace_root=str(root / owner.conversation_id),
                preparation_policy=policy,
                create_project_on_open=True,
                initial_message=message if initial else (),
                delegated_roles=(DelegatedRole(name="eval"),),
            ),
            context,
        )
        assert snapshot.project is None and snapshot.project_identity
        pid = snapshot.project_identity.project_id
        if not initial:
            assert not calls
            await runtime.submit_command(
                owner.conversation_id,
                UserMessageCommand(command_id="first", content=message),
                context,
            )
        name = "Image model comparison" if initial else message[0].text[:40]
        assert calls == [message[0].text]
        catalog = ProjectStore.for_conversations_dir(root)
        project = catalog.load(pid, owner_user_id=owner.user_id)
        assert project.project.preparing and project.project.name == name
        assert not project.graph.nodes and not adapter.external_task_notifications
        await runtime.record_execution_resource(
            pid, owner.conversation_id, context, resource
        )
        await runtime.record_execution_resource(
            pid,
            owner.conversation_id,
            context,
            resource.model_copy(update={"resource_id": "second"}),
        )
        rows = await runtime.project_resources(owner.conversation_id, pid, context)
        assert [r["resource_id"] for r in rows] == ["first", "second"]
        assert all(r["conversation_id"] == owner.conversation_id for r in rows)
        with pytest.raises(PermissionError):
            await runtime.project_resources(
                owner.conversation_id, pid, replace(context, profile_id="another")
            )
        with pytest.raises(PermissionError):
            await runtime.record_execution_resource(pid, "another", context, resource)
        revision = store.get(owner).revision
        ready = Preparations(store).set_plan(owner, ready_request, policy, revision)
        command = CreateProjectCommand(
            command_id="accept", expected_preparation_revision=ready.revision
        )
        receipt = await runtime.submit_command(owner.conversation_id, command, context)
        assert receipt.response["project_id"] == pid
        assert (
            await runtime.submit_command(owner.conversation_id, command, context)
            == receipt
        )
        bound = catalog.load(pid, owner_user_id=owner.user_id)
        assert not bound.project.preparing and bound.project.name == name
        assert bound.graph.graph_id == project.graph.graph_id
        assert (
            await runtime.project_resources(owner.conversation_id, pid, context) == rows
        )
    finally:
        await runtime.close()


def test_optional_split_review_is_local_to_one_training_task(
    preparation_setup, ready_request
):
    store, owner, policy = preparation_setup
    policy = policy.model_copy(
        update={
            "workflow_nodes": (
                policy.workflow_nodes[0].model_copy(update={"id": "train"}),
            )
        }
    )
    body = ready_request.model_dump(mode="json")
    body["training_method"] = "rule_rl"
    plan = body["plan"]
    plan["stages"][0]["kind"] = "train"
    plan["resources"][0]["storage_path"] = "/workspace/data"
    first = plan["tasks"][0]
    plan["tasks"].append({**first, "id": "later"})
    first["training_data"] = {
        "splits": {"train": "/workspace/data/train.jsonl"},
        "train_fields": {"messages_field": "messages"},
    }
    current = store.get(owner)
    assert not plan_issues(body, policy, current, SetPreparationPlan)
    issues = plan_issues(
        {**body, "training_method": "sft"}, policy, current, SetPreparationPlan
    )
    assert [issue["field"] for issue in issues] == ["plan.tasks[1].training_data"]
    request = SetPreparationPlan.model_validate(body)
    verified = []

    def verify(spec) -> JsonObject:
        verified.append(spec)
        return {"splits": {"train": {"sha256": "abc", "n_records": 1}}}

    saved = Preparations(store).set_plan(
        owner, request, policy, 0, training_verifier=verify
    )
    assert saved.phase == "ready"
    assert verified == [request.plan.tasks[0].training_data]
    assert set(saved.training_data_checks) == {"first"}


@pytest.mark.parametrize(
    "problem", [None, "no_spec", "no_verifier", "invalid_data", "outside_resource"]
)
def test_sft_plan_requires_verified_existing_training_inputs(
    preparation_setup, ready_request, problem
):
    from pyromind_common.platform.training_data import TrainingDataSpec

    store, owner, policy = preparation_setup
    body = ready_request.model_dump()
    body["training_method"] = "sft"
    body["plan"]["stages"][0]["kind"] = "train"
    body["plan"]["resources"][0]["storage_path"] = "/workspace/data"
    task = body["plan"]["tasks"][0]
    spec = TrainingDataSpec(
        splits={"train": "/workspace/data/train.jsonl"},
        train_fields={"messages_field": "messages"},
        split_unit="record",
    )
    if problem == "outside_resource":
        spec = spec.model_copy(
            update={"splits": {"train": "/workspace/other/train.jsonl"}}
        )
    if problem != "no_spec":
        task["training_data"] = spec.model_dump()
    policy = policy.model_copy(
        update={
            "workflow_nodes": (
                policy.workflow_nodes[0].model_copy(update={"id": "train"}),
            )
        }
    )
    request = SetPreparationPlan.model_validate(body)
    calls = []

    def verify(actual):
        calls.append(actual)
        if problem == "invalid_data":
            raise ValueError("Image cannot be decoded")
        return {
            "image_validation": "decoded",
            "splits": {"train": {"sha256": "abc", "n_records": 1}},
        }

    preparation = Preparations(store)
    if problem:
        error = {
            "no_spec": "requires training_data",
            "no_verifier": "unavailable",
            "invalid_data": "cannot be decoded",
            "outside_resource": "input resources",
        }[problem]
        with pytest.raises(ValueError, match=error):
            preparation.set_plan(
                owner,
                request,
                policy,
                0,
                training_verifier=None if problem == "no_verifier" else verify,
            )
        assert store.get(owner).phase == "collecting"
    else:
        saved = preparation.set_plan(
            owner, request, policy, 0, training_verifier=verify
        )
        assert saved.phase == "ready"
        assert calls == [spec]
        assert (
            store.get(owner).training_data_checks["first"]["image_validation"]
            == "decoded"
        )


@pytest.mark.parametrize("multiple_exports", [False, True])
def test_sft_with_dataset_upstream_defers_full_input_check_until_submission(
    preparation_setup, ready_request, multiple_exports
):
    store, owner, policy = preparation_setup
    body = ready_request.model_dump(mode="json")
    body["training_method"] = "sft"
    first = body["plan"]["tasks"][0]
    first["outputs"] = [{"name": "prepared"}]
    body["plan"]["stages"][0]["kind"] = "dataset"
    body["plan"]["stages"].append({"id": "training", "kind": "train", "name": "Train"})
    body["plan"]["edges"] = [{"source": "evaluation", "target": "training"}]
    body["plan"]["tasks"].append(
        {
            "id": "sft",
            "stage_id": "training",
            "kind": "score",
            "name": "SFT",
            "inputs": [
                {"name": "dataset", "task_id": "first", "output_name": "prepared"}
            ],
            "training_data": {
                "splits": {"train": "/workspace/future/train.jsonl"},
                "train_fields": {"messages_field": "messages"},
                "split_unit": "record",
            },
        }
    )
    node = policy.workflow_nodes[0]
    policy = policy.model_copy(
        update={
            "workflow_nodes": (
                node.model_copy(update={"id": "dataset"}),
                node.model_copy(update={"id": "train"}),
            )
        }
    )
    if multiple_exports:
        first["outputs"] = [
            {"name": "batch_a", "kind": "dataset"},
            {"name": "batch_b", "kind": "dataset"},
        ]
        train = body["plan"]["tasks"][-1]
        train["training_data"]["splits"]["val"] = "/workspace/future/val.jsonl"
        train["inputs"] = [
            {"name": "holdout", "task_id": "first", "output_name": "batch_a"},
            {"name": "examples", "task_id": "first", "output_name": "batch_b"},
        ]
        with pytest.raises(ValueError, match="training_split"):
            Preparations(store).set_plan(
                owner, SetPreparationPlan.model_validate(body), policy, 0
            )
        train["inputs"][0]["training_split"] = "val"
        train["inputs"][1]["training_split"] = "train"
    saved = Preparations(store).set_plan(
        owner, SetPreparationPlan.model_validate(body), policy, 0
    )
    assert saved.phase == "ready"
    assert saved.training_data_checks == {}
    if multiple_exports:
        assert saved.plan is not None
        task = saved.plan.tasks[-1]
        sources = training_dataset_inputs(saved.plan, task)
        assert sources["train"].output_name == "batch_b"
        assert sources["val"].output_name == "batch_a"
        assert checkpoint_training_validation(saved.plan, task) == sources["val"]


@pytest.mark.parametrize(
    ("stage_kind", "wrong_kind", "correct_kind"),
    [
        ("dataset", "dataset", "clean_label"),
        ("train", "train", "train_run"),
        ("eval", "report", "analysis"),
    ],
)
def test_catalog_error_explains_supported_tasks_and_allows_correction(
    ready_request, stage_kind, wrong_kind, correct_kind
):
    policy = ECHOMIND_PRODUCT_PROFILE.preparation_policy
    assert policy is not None
    node = next(node for node in policy.workflow_nodes if node.id == stage_kind)
    definition = next(task for task in node.tasks if task.id == correct_kind)
    plan = ready_request.plan.model_copy(
        update={
            "stages": (
                ready_request.plan.stages[0].model_copy(update={"kind": stage_kind}),
            ),
            "tasks": (
                ready_request.plan.tasks[0].model_copy(update={"kind": wrong_kind}),
            ),
        }
    )
    with pytest.raises(ValueError) as error:
        validate_workflow_catalog(policy, plan)
    message = str(error.value)
    assert f"Received {wrong_kind!r}" in message
    assert f"{correct_kind}: {definition.description}" in message
    assert "resubmit the plan" in message
    corrected = plan.model_copy(
        update={
            "tasks": (plan.tasks[0].model_copy(update={"kind": correct_kind}),),
        }
    )
    validate_workflow_catalog(policy, corrected)


@pytest.mark.parametrize("changed", [False, True])
def test_reuse_verification_for_fresh_iteration_task_id(
    preparation_setup, ready_request, changed
):
    from hashlib import sha256

    from pyromind_runtime.domain.preparation import SetIterationPlan

    store, owner, policy = preparation_setup
    body = ready_request.model_dump()
    body["training_method"] = "sft"
    body["plan"]["stages"][0]["kind"] = "train"
    body["plan"]["resources"][0]["storage_path"] = "/workspace/data"
    body["plan"]["tasks"][0]["training_data"] = {
        "splits": {"train": "/workspace/data/train.jsonl"},
        "train_fields": {"messages_field": "messages"},
        "split_unit": "record",
    }
    policy = policy.model_copy(
        update={
            "workflow_nodes": (
                policy.workflow_nodes[0].model_copy(update={"id": "train"}),
            )
        }
    )
    service = Preparations(store)
    calls = []

    def verify(spec):
        calls.append(spec)
        return {
            "splits": {"train": {"sha256": "abc", "n_records": 1}},
            "unique_images": 0,
            "media_sha256": sha256(b"[]").hexdigest(),
        }

    first = service.set_plan(
        owner,
        SetPreparationPlan.model_validate(body),
        policy,
        0,
        training_verifier=verify,
    )
    store.activate(owner, first.revision, "first")
    body["entry_task_id"] = "second"
    body["plan"]["tasks"][0]["id"] = "second"
    service.set_iteration_plan(
        owner,
        SetIterationPlan.model_validate(body),
        policy,
        first.revision,
        training_verifier=verify,
        training_digest=lambda _: "new" if changed else "abc",
    )
    assert len(calls) == (2 if changed else 1)


def test_experiment_context_preserves_optional_research_notes():
    from pydantic import ValidationError

    legacy = ExperimentContext().model_dump(mode="json")
    assert "hypotheses" not in legacy and "open_questions" not in legacy
    notes = {
        **legacy,
        "hypotheses": [
            {
                "claim": "Test the candidate",
                "status": "supported",
                "evidence": ["report-1"],
            }
        ],
        "open_questions": ["Which validation split?"],
    }
    assert ExperimentContext.model_validate(notes).model_dump(mode="json") == notes
    notes["hypotheses"][0]["evidence"] = []
    with pytest.raises(ValidationError, match="needs evidence"):
        ExperimentContext.model_validate(notes)


def test_preparation_snapshot_matches_individual_reads_and_owner_boundary(
    preparation_setup, ready_request
):
    store, owner, policy = preparation_setup

    def check():
        assert store.read_preparation_snapshot(owner) == (
            store.get(owner),
            store.project(owner),
            store.identity(owner),
        )

    check()
    store.ensure_identity(owner, "cluster")
    check()
    ready = Preparations(store).set_plan(owner, ready_request, policy, 0)
    store.activate(owner, ready.revision, "activate", cluster="cluster")
    check()
    for field in ("user_id", "profile_id", "conversation_id"):
        foreign = owner.model_copy(update={field: "other"})
        with pytest.raises(PermissionError, match="preparation not found"):
            store.read_preparation_snapshot(foreign)
    store.restart_preparation(owner, ready.revision, cluster="cluster")
    check()
    with store.engine.begin() as conn:
        conn.execute(preparations.update().values(document={"phase": "unknown"}))
    with pytest.raises(ValueError):
        store.read_preparation_snapshot(owner)


async def test_summary_loads_one_consistent_preparation_per_authorized_session(
    preparation_setup, ready_request, tmp_path
):
    store, owner, policy = preparation_setup
    runtime = ConversationRuntime(
        tmp_path / "sessions", FakeAdapter(), preparation_store=store
    )
    context = RequestContext(user_id=owner.user_id, profile_id=owner.profile_id)
    statements = []

    def trace(_conn, _cursor, statement, _parameters, _context, _executemany):
        if statement.startswith("SELECT"):
            statements.append(statement)

    try:
        await runtime.create_conversation(
            SessionSpec(
                conversation_id=owner.conversation_id,
                user_id=owner.user_id,
                profile_id=owner.profile_id,
                workspace_root=str(tmp_path / "sessions" / owner.conversation_id),
                preparation_policy=policy,
                delegated_roles=(DelegatedRole(name="eval"),),
            ),
            context,
        )
        ready = Preparations(store).set_plan(owner, ready_request, policy, 0)
        project = store.activate(owner, ready.revision, "create")
        event.listen(store.engine, "before_cursor_execute", trace)
        try:
            assert not await runtime.list_summaries(replace(context, user_id="other"))
            assert not statements
            (summary,) = await runtime.list_summaries(context)
            assert summary.project_id == project.project_id
            # One existence check and one read for state, identity and project.
            assert len(statements) == 2
        finally:
            event.remove(store.engine, "before_cursor_execute", trace)
    finally:
        await runtime.close()
