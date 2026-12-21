from alembic import context
from pymysql.constants import ER
from sqlalchemy import text
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.exc import OperationalError

from pyromind_runtime.infrastructure.sql_database import create_database_engine


def _connect(engine: Engine) -> Connection:
    try:
        return engine.connect()
    except OperationalError as exc:
        if (
            engine.dialect.name not in {"mysql", "mariadb"}
            or exc.orig is None
            or exc.orig.args[:1] != (ER.BAD_DB_ERROR,)
        ):
            raise

    name = engine.url.database
    if not name:
        raise ValueError("MariaDB URL must include a database name")
    server = create_database_engine(engine.url._replace(database=None))
    try:
        with server.connect() as connection:
            identifier = connection.dialect.identifier_preparer.quote_identifier(name)
            connection.exec_driver_sql(
                f"CREATE DATABASE IF NOT EXISTS {identifier} "
                "CHARACTER SET utf8mb4 COLLATE utf8mb4_bin",
                execution_options={"no_parameters": True},
            )
            config.print_stdout("MariaDB database created: %s", name)
    finally:
        server.dispose()
    return engine.connect()


config = context.config
engine = create_database_engine(config.attributes["database_url"])
try:
    with _connect(engine) as connection:
        if engine.dialect.name in {"mysql", "mariadb"}:
            # DDL commits implicitly. Hold a session lock until this dedicated
            # migration engine is disposed, including across Alembic revisions.
            acquired = connection.scalar(
                text(
                    "SELECT GET_LOCK(SHA2(CONCAT('experiment:', DATABASE()), 256), 20)"
                )
            )
            connection.commit()
            if acquired != 1:
                raise RuntimeError(
                    "Could not acquire experiment database migration lock"
                )
        context.configure(
            connection=connection,
            version_table="experiment_plan_schema_version",
            transaction_per_migration=True,
        )
        with context.begin_transaction():
            context.run_migrations()
finally:
    engine.dispose()
