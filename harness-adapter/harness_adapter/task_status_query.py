from __future__ import annotations

import asyncio
import os

import httpx

from pyromind_common.tools.utils.platform_env import platform_cluster_target
from pyromind_common.tools.utils.pyromind_api_client import get_pyromind_api_client
from pyromind_common.tools.workflow.inspect_workflow_task import (
    PRE_API_BASE,
    PROD_API_BASE,
    USER_AGENT,
    workflow_execution_state,
)
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.ports.task_monitor import TaskQueryUnavailable, TaskStatus


class PlatformTaskStatusQuery:
    async def query(self, task_id: str, context: RequestContext) -> TaskStatus:
        if key := context.platform_access_key:

            def read() -> str:
                env, cluster = platform_cluster_target(context.x_cluster)
                with get_pyromind_api_client(
                    env=env,
                    cluster=cluster,
                    api_key=key.get_secret_value(),
                    max_retries=0,
                    timeout=20,
                ) as api:
                    return str(api.studio.get_task(task_id).status)

            try:
                status = workflow_execution_state(await asyncio.to_thread(read))
            except Exception as exc:
                raise TaskQueryUnavailable() from exc
            if status in {"unknown", "skipped"}:
                raise TaskQueryUnavailable()
            return TaskStatus("stopped" if status == "cancelled" else status)
        route = (context.x_cluster or "").strip()
        _, separator, routed_env = route.partition("#")
        env = (
            routed_env.strip().lower()
            if separator
            else "prod"
            if route
            else (os.getenv("PYROMIND_ENV") or os.getenv("APP_ENV", "dev")).lower()
        )
        base = (
            PROD_API_BASE if env in {"prod", "production", "online"} else PRE_API_BASE
        )
        if env == "pre2":
            base = PRE_API_BASE.replace("pre-api-portal", "pre2-api-portal")
        base = os.getenv("PYROMIND_API_BASE", "").strip() or base
        headers = {"accept": "application/json", "user-agent": USER_AGENT}
        headers.update(
            {
                name: value
                for name, value in (
                    ("cookie", context.cookie),
                    ("authorization", context.authorization),
                    ("x-cluster", route),
                )
                if value
            }
        )
        try:
            async with httpx.AsyncClient(timeout=25) as client:
                response = await client.get(
                    f"{base.rstrip('/')}/api/task_workflow_result",
                    params={"task_id": task_id},
                    headers=headers,
                )
        except httpx.TransportError as exc:
            raise TaskQueryUnavailable() from exc
        if response.status_code == 429 or response.status_code >= 500:
            seconds = response.headers.get("Retry-After", "")
            raise TaskQueryUnavailable(
                int(seconds)
                if seconds.isascii() and seconds.isdigit() and len(seconds) <= 9
                else 0
            )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError("expected a workflow status object")
        raw_status = payload.get("task_status")
        if not isinstance(raw_status, str):
            raise ValueError("workflow response has no task_status")
        status = workflow_execution_state(raw_status)
        if status in {"unknown", "skipped"}:
            raise ValueError("workflow response has no supported task status")
        return TaskStatus("stopped" if status == "cancelled" else status)
