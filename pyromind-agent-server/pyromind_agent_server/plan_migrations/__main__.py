from pyromind_agent_server.plan_database import resolve_database_url
from pyromind_agent_server.plan_migrations import upgrade_database


def main() -> None:
    url = resolve_database_url()
    if url is None:
        raise ValueError("Experiment database is not configured")
    upgrade_database(url)
    print(f"Experiment database ready: {url.database} (Alembic head)")


if __name__ == "__main__":
    main()
