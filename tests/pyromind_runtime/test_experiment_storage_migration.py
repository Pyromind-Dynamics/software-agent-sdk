import importlib
import os
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.operations import Operations
from pymysql.constants import ER
from sqlalchemy.exc import OperationalError

from pyromind_agent_server.plan_database import (
    build_experiment_plan_store,
    resolve_database_url,
)
from pyromind_runtime.domain.experiment_plans import PlanOwner
from pyromind_runtime.domain.preparation import PreparationState
from pyromind_runtime.infrastructure.sql_database import create_database_engine
from pyromind_runtime.infrastructure.sql_preparation import SQLPreparationStore
from pyromind_runtime.infrastructure.sql_project_store import owner_key

from .test_preparation import ready_request as ready_request


RETIRED = importlib.import_module(
    "pyromind_agent_server.plan_migrations.versions.0008_retire_experiment_state"
)


@pytest.fixture(params=["sqlite", "mariadb"])
def migration_database(request, tmp_path):
    url = f"sqlite:///{tmp_path / 'experiments.sqlite3'}"
    if request.param == "mariadb":
        url = os.environ.get("DATABASE_MIGRATION_TEST_URL")
        if not url:
            pytest.skip("No independent MariaDB migration test database configured")
    engine = create_database_engine(url)
    try:
        tables = sa.inspect(engine).get_table_names()
    except OperationalError as exc:
        if (
            request.param != "mariadb"
            or not exc.orig
            or exc.orig.args[0] != ER.BAD_DB_ERROR
        ):
            raise
    else:
        assert tables == [], "Use an empty test database"
    config = Config()
    config.set_main_option(
        "script_location",
        str(
            Path(__file__).resolve().parents[2]
            / "pyromind-agent-server/pyromind_agent_server/plan_migrations"
        ),
    )
    config.attributes["database_url"] = url
    try:
        yield engine, config
    finally:
        metadata = sa.MetaData()
        metadata.reflect(bind=engine)
        metadata.drop_all(engine)
        engine.dispose()


def assert_compact_schema(engine):
    inspector = sa.inspect(engine)
    assert set(inspector.get_table_names()) == {
        "experiment_projects",
        "experiment_preparations",
        "experiment_version_index",
        "experiment_metric_index",
        "experiment_plan_schema_version",
    }
    assert not set(RETIRED.RETIRED_COLUMNS) & {
        column["name"] for column in inspector.get_columns("experiment_projects")
    }


def test_legacy_launcher_keeps_sqlite_path_until_database_config_is_set(tmp_path):
    path = tmp_path / "existing.sqlite3"
    env = {"EXPERIMENT_DB_BACKEND": "sqlite", "EXPERIMENT_SQLITE_PATH": str(path)}
    url = resolve_database_url(env)
    assert url is not None and url.database == str(path)
    env["DATABASE_URL"] = "mysql+pymysql://host/current"
    assert resolve_database_url(env) == sa.make_url(env["DATABASE_URL"])


def test_mariadb_config_requires_database_and_prefers_explicit_url(tmp_path):
    path = tmp_path / "experiment.env"
    path.write_text("DATABASE_URL='mysql+pymysql://host/from_file'")
    env = {"DATABASE_BACKEND": "mariadb", "DATABASE_ENV_FILE": str(path)}
    assert resolve_database_url(env) == sa.make_url("mysql+pymysql://host/from_file")
    env["DATABASE_URL"] = "mariadb+pymysql://host/override"
    assert resolve_database_url(env) == sa.make_url(env["DATABASE_URL"])
    env["DATABASE_URL"] = "mysql+pymysql://host/"
    with pytest.raises(ValueError, match="database name"):
        resolve_database_url(env)


def test_service_startup_migrates_and_reopens_store(migration_database, monkeypatch):
    engine, _ = migration_database
    monkeypatch.delenv("DATABASE_BACKEND", raising=False)
    monkeypatch.delenv("DATABASE_SQLITE_PATH", raising=False)
    monkeypatch.setenv("DATABASE_URL", engine.url.render_as_string(hide_password=False))
    owner = PlanOwner(user_id="42", profile_id="prepared", conversation_id="chat")
    store = build_experiment_plan_store()
    assert store is not None
    try:
        assert_compact_schema(store.engine)
        store.initialize(owner)
        project = store.ensure_identity(owner, "cluster")
    finally:
        store.engine.dispose()

    reopened = build_experiment_plan_store()
    assert reopened is not None
    try:
        assert reopened.identity(owner) == project
    finally:
        reopened.engine.dispose()


def test_fresh_database_has_only_current_storage(migration_database):
    engine, config = migration_database
    command.upgrade(config, "head")
    command.upgrade(config, "head")
    assert_compact_schema(engine)


def test_retired_working_copy_never_replaces_reviewed_plan(
    migration_database, ready_request
):
    engine, config = migration_database
    command.upgrade(config, "0010_project_name")
    owner = PlanOwner(user_id="42", profile_id="prepared", conversation_id="chat")
    state = PreparationState(revision=7, phase="ready", plan=ready_request.plan)
    old = sa.Table("experiment_preparations", sa.MetaData(), autoload_with=engine)
    assert "working_draft" not in old.c
    old.c.document.type = sa.JSON()
    with engine.begin() as conn:
        conn.execute(
            old.insert().values(
                owner_key=owner_key(owner),
                revision=7,
                document=state.model_dump(mode="json"),
            )
        )
    command.upgrade(config, "head")
    store = SQLPreparationStore(engine)
    assert store.get(owner) == state
    migrated = sa.Table("experiment_preparations", sa.MetaData(), autoload_with=engine)
    migrated.c.working_draft.type = sa.JSON()
    with engine.begin() as conn:
        assert conn.scalar(sa.select(migrated.c.working_draft)) is None
        conn.execute(
            migrated.update()
            .where(migrated.c.owner_key == owner_key(owner))
            .values(
                working_draft={"source": "experiment", "document": {"goal": "obsolete"}}
            )
        )
    assert store.get(owner) == state
    assert store.save(owner, state, state.revision).plan == ready_request.plan
    assert not hasattr(store, "get_draft") and not hasattr(store, "stage_draft")


def test_retirement_preserves_projects_preparation_and_supports_retry(
    migration_database, ready_request
):
    engine, config = migration_database
    command.upgrade(config, "0007_project_plan_path")
    metadata = sa.MetaData()
    metadata.reflect(bind=engine)
    for table, column in (
        ("experiment_projects", "context"),
        ("experiment_projects", "creation_metadata"),
        ("experiment_preparations", "document"),
        ("experiment_plan_documents", "attributes"),
        ("runtime_messages", "attributes"),
    ):
        metadata.tables[table].c[column].type = sa.JSON()
    owner = PlanOwner(user_id="42", profile_id="prepared", conversation_id="chat")
    state = PreparationState(
        revision=7, phase="active", plan=ready_request.plan, project_id="project"
    )
    document = state.model_dump(mode="json")
    with engine.begin() as conn:
        conn.execute(
            metadata.tables["experiment_projects"]
            .insert()
            .values(
                project_id="project",
                owner_key=owner_key(owner),
                user_id=owner.user_id,
                profile_id=owner.profile_id,
                conversation_id=owner.conversation_id,
                cluster="cluster",
                current_revision=1,
                context=ready_request.plan.model_dump(mode="json"),
                context_sequence=3,
                creation_metadata={"command_id": "accepted", "preparation": document},
            )
        )
        conn.execute(
            metadata.tables["experiment_preparations"]
            .insert()
            .values(
                owner_key=owner_key(owner),
                revision=7,
                document=document,
                project_id="project",
            )
        )
        conn.execute(
            metadata.tables["experiment_plan_documents"]
            .insert()
            .values(
                kind="revision",
                document_id="old",
                owner_key=owner_key(owner),
                project_id="project",
                revision=1,
                attributes={"plan": ready_request.plan.model_dump(mode="json")},
            )
        )
        conn.execute(
            metadata.tables["runtime_messages"]
            .insert()
            .values(
                direction="out",
                id="old",
                attributes={},
                state="pending",
            )
        )
    command.upgrade(config, "head")
    assert_compact_schema(engine)
    store = SQLPreparationStore(engine)
    project = store.project(owner)
    assert project is not None
    assert project.creation_command_id == "accepted"
    assert project.plan == ready_request.plan
    assert project.plan_sequence == 7
    assert store.get(owner).model_dump(mode="json") == document
    assert store.project(owner.model_copy(update={"profile_id": "foreign"})) is None
    with engine.begin() as conn:
        assert (
            conn.scalar(sa.text("SELECT workflow_plan_path FROM experiment_projects"))
            == "public_data/workflowPLAN.json"
        )
        # Rerunning the body also covers recovery after MariaDB committed DDL
        # but the Alembic version update was interrupted.
        context = MigrationContext.configure(conn)
        with Operations.context(context):
            RETIRED.upgrade()
    assert_compact_schema(engine)


def test_archive_index_keeps_zero_metrics_and_rejects_stale_replay(migration_database):
    from pyromind_runtime.domain.experiments import (
        ExperimentEvaluation,
        ExperimentExecution,
        ExperimentVersion,
    )
    from pyromind_runtime.domain.training_evaluation import StepEvaluation
    from pyromind_runtime.domain.versions import fingerprint
    from pyromind_runtime.infrastructure.sql_experiment_index import (
        SQLExperimentIndex,
        experiment_metric_rows,
        experiment_versions,
    )

    engine, config = migration_database
    command.upgrade(config, "head")
    index = SQLExperimentIndex(engine)
    owner = PlanOwner(user_id="42", profile_id="a", conversation_id="chat")
    experiment = ExperimentVersion(
        experiment_id="r1",
        version="v1",
        project_id="project",
        artifact_project_id="p1",
        conversation_id="chat",
        iteration_id="i1",
        created_at=1,
        directory_ref="/experiment/v1",
        execution=ExperimentExecution(run_id="r1", status="succeeded"),
        evaluations=(
            ExperimentEvaluation(
                run_id="eval",
                operation="score",
                task_id="10361",
                status="succeeded",
                steps=(
                    StepEvaluation(
                        step=12,
                        run_id="eval:12",
                        output_dir="/eval",
                        eligible=True,
                        comparison_group="protocol",
                        metrics={"accuracy": 0.0},
                    ),
                ),
            ),
        ),
    )
    for seq, observed, row in (
        (2, 20, experiment),
        (2, 21, experiment),
        (1, 30, experiment.model_copy(update={"evaluations": ()})),
        (2, 19, experiment.model_copy(update={"evaluations": ()})),
    ):
        index.save(
            owner,
            row,
            archive_ref="/archive/experiment.json",
            manifest_digest=fingerprint(row.model_dump(mode="json")),
            source_sequence=seq,
            observed_at=observed,
        )
    with engine.connect() as conn:
        version = conn.execute(sa.select(experiment_versions)).one()
        metric = conn.execute(sa.select(experiment_metric_rows)).one()
        assert version.owner_key == owner_key(owner)
        assert version.observed_at == 21
        assert version.document["evaluations"][0]["run_id"] == "eval"
        assert (metric.index_id, metric.task_id, metric.metric, metric.value) == (
            version.index_id,
            "10361",
            "accuracy",
            0.0,
        )
    command.downgrade(config, "0008_retire_experiment_state")
    assert "experiment_projects" in sa.inspect(engine).get_table_names()
    assert "experiment_version_index" not in sa.inspect(engine).get_table_names()
