from sqlalchemy import inspect

from pyromind_agent_server import plan_database
from pyromind_runtime.domain.experiment_plans import PlanOwner


def test_legacy_sqlite_settings_are_used_only_without_current_config(tmp_path):
    path = tmp_path / "experiments.sqlite3"
    legacy = {
        "EXPERIMENT_DB_BACKEND": "sqlite",
        "EXPERIMENT_SQLITE_PATH": str(path),
    }
    url = plan_database.resolve_database_url(legacy)
    assert url and url.database == str(path)

    new_path = tmp_path / "new.sqlite3"
    url = plan_database.resolve_database_url(
        {**legacy, "DATABASE_URL": f"sqlite:///{new_path}"}
    )
    assert url and url.database == str(new_path)


def test_pre2_initializes_plan_database_and_retains_project(tmp_path, monkeypatch):
    monkeypatch.setenv("APP_ENV", "pre2")
    monkeypatch.delenv("EXPERIMENT_DB_BACKEND", raising=False)
    monkeypatch.delenv("EXPERIMENT_PLAN_DATABASE_URL", raising=False)
    path = tmp_path / "experiments" / "experiments.sqlite3"
    monkeypatch.setattr(plan_database, "PRE2_SQLITE_PATH", str(path))
    owner = PlanOwner(user_id="42", conversation_id="chat", profile_id="echomind")

    store = plan_database.build_experiment_plan_store()
    assert store is not None
    try:
        store.initialize(owner)
        project = store.ensure_identity(owner, "cn-east-1#pre2")
    finally:
        store.engine.dispose()

    restored = plan_database.build_experiment_plan_store()
    assert restored is not None
    try:
        assert restored.identity(owner) == project
    finally:
        restored.engine.dispose()


def test_pre2_preserves_explicit_database_and_skips_migration(tmp_path, monkeypatch):
    monkeypatch.setenv("APP_ENV", "pre2")
    monkeypatch.delenv("EXPERIMENT_DB_BACKEND", raising=False)
    monkeypatch.delenv("EXPERIMENT_SQLITE_PATH", raising=False)
    path = tmp_path / "explicit.sqlite3"
    monkeypatch.setenv("EXPERIMENT_PLAN_DATABASE_URL", f"sqlite:///{path}")
    store = plan_database.build_experiment_plan_store()
    assert store is not None
    try:
        assert store.engine.url.database == str(path)
        assert inspect(store.engine).get_table_names() == []
    finally:
        store.engine.dispose()


def test_unconfigured_plan_database_stays_disabled_outside_pre2(monkeypatch):
    monkeypatch.setenv("APP_ENV", "prod")
    monkeypatch.delenv("EXPERIMENT_DB_BACKEND", raising=False)
    monkeypatch.delenv("EXPERIMENT_PLAN_DATABASE_URL", raising=False)
    assert plan_database.build_experiment_plan_store() is None
