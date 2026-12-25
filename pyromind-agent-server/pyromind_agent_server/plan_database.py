from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

from dotenv import dotenv_values
from sqlalchemy.engine import URL, make_url

from pyromind_agent_server.plan_migrations import upgrade_database
from pyromind_runtime.infrastructure.sql_database import create_database_engine
from pyromind_runtime.infrastructure.sql_preparation import SQLPreparationStore


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PRE2_SQLITE_PATH = "/workspace/experiments/experiments.sqlite3"


def _legacy_configuration(env: Mapping[str, str]) -> bool:
    if env.get("DATABASE_BACKEND") or env.get("DATABASE_URL"):
        return False
    return bool(
        env.get("EXPERIMENT_DB_BACKEND") or env.get("EXPERIMENT_PLAN_DATABASE_URL")
    )


def resolve_database_url(environment: Mapping[str, str] | None = None) -> URL | None:
    env = os.environ if environment is None else environment
    expected_name = env.get("DATABASE_EXPECTED_NAME")
    legacy = _legacy_configuration(env)
    if legacy:
        env = {
            "DATABASE_BACKEND": env.get("EXPERIMENT_DB_BACKEND", ""),
            "DATABASE_SQLITE_PATH": env.get("EXPERIMENT_SQLITE_PATH", ""),
            "DATABASE_URL": env.get("EXPERIMENT_PLAN_DATABASE_URL", ""),
        }
    backend = env.get("DATABASE_BACKEND", "").strip().lower()
    configured = env.get("DATABASE_URL", "").strip()
    if not backend:
        if not configured:
            return None  # Legacy callers may leave experiments disabled.
        url = make_url(configured)
        backend = "sqlite" if url.drivername == "sqlite" else "mariadb"
    if backend == "sqlite":
        configured_url = (
            make_url(configured) if configured.startswith("sqlite:") else None
        )
        path = (
            env.get("DATABASE_SQLITE_PATH")
            or (
                configured_url.database
                if configured_url and configured_url.drivername == "sqlite"
                else None
            )
            or "workspace/experiments/experiments.sqlite3"
        )
        if path == ":memory:":
            raise ValueError("experiment database requires a persistent SQLite file")
        target = Path(path).expanduser()
        if not target.is_absolute():
            target = PROJECT_ROOT / target
        return URL.create("sqlite", database=str(target.resolve()))
    if backend != "mariadb":
        raise ValueError("DATABASE_BACKEND must be sqlite or mariadb")
    if not configured and not legacy:
        env_file = env.get("DATABASE_ENV_FILE") or (
            PROJECT_ROOT / ".env.database.local"
        )
        values = dotenv_values(env_file, interpolate=False)
        configured = (values.get("DATABASE_URL") or "").strip()
    if not configured:
        raise ValueError("MariaDB requires DATABASE_URL")
    url = make_url(configured)
    if url.drivername not in {"mysql+pymysql", "mariadb+pymysql"}:
        raise ValueError("MariaDB requires a PyMySQL database URL")
    if not url.database or not url.database.strip():
        raise ValueError("MariaDB URL must include a database name")
    # Check before either the server or the migration CLI can open a connection.
    if expected_name is not None:
        if url.database != expected_name:
            raise ValueError("MariaDB URL does not match DATABASE_EXPECTED_NAME")
        # PyMySQL connection options can override the URL path or switch schemas.
        if {"database", "db", "init_command"}.intersection(url.query):
            raise ValueError(
                "DATABASE_EXPECTED_NAME forbids database overrides in URL options"
            )
    return url


def build_experiment_plan_store() -> SQLPreparationStore | None:
    url = resolve_database_url()
    if url is None and os.getenv("APP_ENV") == "pre2":
        url = URL.create("sqlite", database=PRE2_SQLITE_PATH)
    if url is None:
        return None
    # Legacy launchers run migrations explicitly before starting the server.
    if not _legacy_configuration(os.environ):
        upgrade_database(url)
    return SQLPreparationStore(create_database_engine(url))
