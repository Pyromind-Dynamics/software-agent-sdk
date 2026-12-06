"""Read the owner's submitted XYFlow definition from the Studio task archive."""

import asyncio
import re

import httpx
from pyromind_sdk import PyroMindAPIError

from pyromind_common.tools.utils.platform_env import (
    platform_cluster_target,
    platform_portal_url,
)
from pyromind_common.tools.workflow.task_submission import create_workflow_api_client
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.ports.storage import EvaluationStorageUnavailableError

from .echomind_runtime_access import platform_request_token
from .training_metric_source import ReadBudget, bounded_json


async def read_accepted_workflow(task_id: str, context: RequestContext) -> JsonObject:
    if not task_id.isdecimal() or not (context.cookie or context.authorization):
        raise ValueError("Studio task and owner credentials required")
    headers = {"x-cluster": context.x_cluster or ""}
    if context.cookie:
        headers["cookie"] = context.cookie
    if context.authorization:
        headers["authorization"] = context.authorization
    base = platform_portal_url(
        "https://api-portal.pyromind.ai/std2/studio_api/", headers
    )
    async with httpx.AsyncClient(timeout=15, follow_redirects=False) as client:
        result = await bounded_json(
            client,
            "GET",
            base + "api/task_workflow_result",
            headers=headers,
            params={"task_id": task_id},
            budget=ReadBudget(4 * 1024 * 1024),
        )
    graph = result.get("workflow")
    if not isinstance(graph, dict):
        raise ValueError("Studio returned no submitted workflow")
    extra = graph.get("extra")
    if isinstance(extra, dict) and str(extra.get("taskId", task_id)) != task_id:
        raise ValueError("Studio returned a different task")
    return graph


async def read_accepted_node_output(
    task_id: str, node_id: str, port: str, context: RequestContext
) -> str | None:
    """Read the named model output of a node from the owner's Studio task."""
    if (
        not task_id.isdecimal()
        or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", node_id)
        or port not in {"model_output_path", "merged_model_path"}
    ):
        raise ValueError("无效的 Studio 训练任务输出。")
    token = platform_request_token(context)
    if not token:
        raise PermissionError("读取 Studio 训练产物需要项目所有者登录。")
    headers = {"x-cluster": context.x_cluster or ""}
    if context.cookie:
        headers["cookie"] = context.cookie
    if context.authorization:
        headers["authorization"] = context.authorization
    env, cluster = platform_cluster_target(context.x_cluster)

    def read() -> str | None:
        try:
            with create_workflow_api_client(
                env=env,
                cluster=cluster,
                auth_token=token,
                headers=headers,
                timeout=5,
                cache_access_key=True,
            ) as client:
                output = client.studio.get_node_output(task_id, node_id)
        except PyroMindAPIError as exc:
            if exc.status_code in {401, 403}:
                raise PermissionError(
                    "读取 Studio 训练产物需要项目所有者登录。"
                ) from None
            if exc.status_code == 404:
                return None
            raise EvaluationStorageUnavailableError(
                "暂时无法读取 Studio 训练产物。"
            ) from None
        except Exception:
            raise EvaluationStorageUnavailableError(
                "暂时无法读取 Studio 训练产物。"
            ) from None
        if not isinstance(output, dict) or str(output.get("exit_code", 0)) != "0":
            return None
        parameters = output.get("parameters")
        if not isinstance(parameters, list):
            return None
        values = [
            item.get("value")
            for item in parameters
            if isinstance(item, dict) and item.get("name") == port
        ]
        if len(values) != 1 or not isinstance(values[0], str):
            return None
        value = values[0].strip()
        return value if 0 < len(value) <= 4096 else None

    return await asyncio.to_thread(read)
