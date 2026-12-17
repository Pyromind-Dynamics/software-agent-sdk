from __future__ import annotations

from pyromind_agent_server.plan_database import (
    resolve_database_url,
    upgrade_plan_database,
)


def main() -> None:
    url = resolve_database_url()
    if url is None:
        raise ValueError("Experiment database is not configured")
    upgrade_plan_database(url)


if __name__ == "__main__":
    main()
