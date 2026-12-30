"""Optional, read-only Studio timings for successful local Evaluation Runs."""

from concurrent.futures import Future
from copy import copy
from datetime import datetime
from functools import partial
from threading import BoundedSemaphore, Thread

from pyromind_sdk import PyroMindAPIClient
from pyromind_sdk.client.models import TrainingTaskResponse

from pyromind_common.platform.inspection import workflow_execution_state
from pyromind_common.platform.workflows import sdk_request_logging


# Token exchange can outlive the SDK's task GET timeout. Never queue optional
# observations behind slow exchanges, or join them on the report's critical path.
_TIMING_SLOTS = BoundedSemaphore(4)


def start_task_timings(
    client: PyroMindAPIClient, receipt: dict, run: dict
) -> Future[dict[str, int]] | None:
    """Offer one independent lookup. Only results ready at scoring are consumed."""
    studio = getattr(client, "studio", None)
    key = getattr(studio, "api_key", None)
    portal = getattr(studio, "exchange_base_url", None)
    cluster = getattr(studio, "cluster", None)
    # Never fall back to process-wide credentials or an implicit route.
    if not all(isinstance(v, str) and v.strip() for v in (key, portal, cluster)):
        return None
    # Do not retain the caller's SDK session, full receipt or report data.
    evidence = {
        k: receipt[k]
        for k in (
            "run_id",
            "task_id",
            "platform_user_id",
            "submitted_at",
            "execution_timings_ms",
        )
        if k in receipt
    }
    identity = {k: run[k] for k in ("id", "run_id", "task_id", "user_id") if k in run}
    result: Future[dict[str, int]] = Future()

    def probe() -> None:
        timings: dict[str, int] = {}
        try:
            if not result.set_running_or_notify_cancel():
                return
            # The caller may close its SDK client as soon as publication returns.
            with PyroMindAPIClient(
                api_key=key, base_url=portal, cluster=cluster, timeout=2, max_retries=0
            ) as isolated:
                timings = read_task_timings(isolated, evidence, identity)
        except Exception:
            timings = {}
        finally:
            _TIMING_SLOTS.release()
        result.set_result(timings)

    if not _TIMING_SLOTS.acquire(blocking=False):
        return None
    try:
        Thread(target=probe, name="eval-task-timings", daemon=True).start()
    except RuntimeError:
        _TIMING_SLOTS.release()
        return None
    return result


def _timestamp(value: datetime | str | None) -> int | None:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            return None
    if value is None or value.tzinfo is None:
        return None
    return round(value.timestamp() * 1000)


def _durations(task: TrainingTaskResponse, receipt: dict) -> dict[str, int]:
    start = _timestamp(task.started_at)
    end = _timestamp(task.finished_at or task.completed_at)
    if start is None or end is None or not 0 <= end - start <= 604_800_000:
        return {}
    result = {"task": end - start}
    task_created = _timestamp(task.created_at)
    if task_created is not None and 0 <= start - task_created <= 604_800_000:
        result["created_to_start"] = start - task_created
    # The host timestamps start after the Run creation response. The server
    # clock may already be ahead of that observation. Never clamp a negative
    # gap to zero or use it to infer time spent queuing.
    elapsed = receipt.get("execution_timings_ms", {}).get("completion_observed")
    created = receipt.get("submitted_at")
    if (
        type(elapsed) is int
        and isinstance(created, (int, float))
        and not isinstance(created, bool)
        and 0 < created < 10**11
    ):
        gap = round(created * 1000) + elapsed - end
        if 0 <= gap <= elapsed <= 604_800_000:
            result["finish_to_observed"] = gap

    # These are the two sequential nodes of builtin/custom_html. Keep their
    # codes, never arbitrary labels or the overlapping readiness checks.
    nodes: dict[str, list[tuple[int, int]]] = {"18": [], "10": []}
    for node in task.nodes or ():
        code = (node.node_code or node.node_name).removeprefix("#")
        if (
            code not in nodes
            or str(node.task_id) != task.task_id
            or workflow_execution_state(node.status) != "succeeded"
        ):
            continue
        a = _timestamp(node.started_at or node.start_at)
        b = _timestamp(node.finished_at or node.end_at)
        if a is not None and b is not None and start <= a <= b <= end:
            nodes[code].append((a, b))
    for code, spans in nodes.items():
        if len(spans) == 1:
            result[f"node_{code}"] = spans[0][1] - spans[0][0]
    if "node_18" in result:
        result["start_to_node_18"] = nodes["18"][0][0] - start
    if "node_10" in result:
        result["node_10_to_finish"] = end - nodes["10"][0][1]
    if "node_18" in result and "node_10" in result:
        gap = nodes["10"][0][0] - nodes["18"][0][1]
        if gap >= 0:
            result["node_18_to_10"] = gap
    return result


def read_task_timings(
    client: PyroMindAPIClient, receipt: dict, run: dict
) -> dict[str, int]:
    """Do one best-effort lookup under the same principal as the Run read."""
    task_id = str(run.get("task_id") or "")
    if (
        not task_id.isascii()
        or not task_id.isdecimal()
        or len(task_id) > 20
        or int(task_id) <= 0
        or type(receipt.get("run_id")) is not int
        or any(
            str(run[key]) != str(receipt["run_id"])
            for key in ("run_id", "id")
            if key in run
        )
        or str(receipt.get("task_id") or task_id) != task_id
    ):
        return {}
    owner = str(receipt.get("platform_user_id") or run.get("user_id") or "")
    if not owner or str(run.get("user_id") or owner) != owner:
        return {}
    try:
        # Reuse this inspection's authenticated Studio transport without
        # changing timeouts for any other operation on the caller's client.
        studio = copy(client.studio)
        studio.timeout = 2
        # get_task has no retry option. Pass it to the SDK's GET on this
        # private copy so a failed timing probe cannot run the normal backoff.
        studio.get = partial(studio.get, retry=False)
        with sdk_request_logging():
            task = studio.get_task(task_id)
        if (
            task.task_id != task_id
            or (task.user_id and task.user_id != owner)
            or workflow_execution_state(task.status) != "succeeded"
        ):
            return {}
        return _durations(task, receipt)
    except Exception:
        # A missing permission, incompatible SDK, or transient read failure
        # cannot change a successful scoring result or block publication.
        return {}
