"""Archive platform-accepted SDK graphs without resubmitting an external task."""

import asyncio
import json
import logging
import re
import time
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, replace
from hashlib import sha256
from typing import Protocol

from pyromind_runtime.application.sdk_execution_metadata import (
    WorkerCredentialsInSdkMetadata,
    bind_sdk_execution_metadata,
    matches_legacy_dataset_workflow,
    submitted_sdk_dataset_recipe,
)
from pyromind_runtime.application.versions import Versions
from pyromind_runtime.domain.content import JsonObject, TextContent
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.snapshot import ExternalTaskState, TimelineOperation
from pyromind_runtime.domain.versions import fingerprint
from pyromind_runtime.domain.workflow_execution import WorkflowExecutionRequest
from pyromind_runtime.infrastructure.file_product_store import FileProductStore


type AcceptedWorkflowReader = Callable[[str, RequestContext], Awaitable[JsonObject]]
type TaskKey = tuple[str, str]

logger = logging.getLogger(__name__)

_VALIDATION_DIGEST = re.compile(r"[a-f0-9]{64}")
_MAX_VALIDATION_CANDIDATES = 8
_MAX_VALIDATION_BYTES = 1024 * 1024


class ValidatedWorkflowReader(Protocol):
    def __call__(
        self,
        conversation_id: str,
        path: str,
        context: RequestContext,
        *,
        max_bytes: int,
    ) -> Awaitable[str | None]: ...


@dataclass(frozen=True)
class _ValidationArtifact:
    digest: str
    path: str
    graph: JsonObject | None


def _validator_details(item: TimelineOperation) -> JsonObject | None:
    details = item.details
    if not isinstance(details, dict):
        return None
    if details.get("valid") is True:
        return details
    if details.get("truncated") is not True:
        return None
    # The validator appends this structured reference only after publishing the graph.
    refs = []
    for block in item.output:
        if not isinstance(block, TextContent) or len(block.text) > 256:
            continue
        try:
            payload = json.loads(block.text)
        except ValueError:
            continue
        if isinstance(payload, dict) and set(payload) == {
            "sha256",
            "validated_workflow_path",
        }:
            refs.append(payload)
    return refs[0] if len(refs) == 1 else None


def _validated_workflow_artifacts(
    store: FileProductStore, task: ExternalTaskState
) -> tuple[_ValidationArtifact, ...]:
    if (
        task.status != "succeeded"
        or task.kind != "data_preparation"
        or task.run_id is None
        or task.correlation is None
        or task.correlation.task_kind != "data_preparation"
        or task.correlation.execution is None
    ):
        return ()
    artifacts = {}
    for item in store.load_snapshot().timeline:
        if (
            not isinstance(item, TimelineOperation)
            or item.category != "tool"
            or item.name != "validate_workflow_dsl"
            or item.run_id != task.run_id
            or item.status != "completed"
            or item.error_code
        ):
            continue
        details = _validator_details(item)
        if details is None:
            continue
        digest = details.get("sha256")
        if not isinstance(digest, str) or not _VALIDATION_DIGEST.fullmatch(digest):
            continue
        path = f"public_data/workflow-validation/{digest}.json"
        if details.get("validated_workflow_path") != path:
            continue
        raw = details.get("raw_response")
        data = raw.get("data") if isinstance(raw, dict) else None
        graph = data.get("workflow") if isinstance(data, dict) else None
        if isinstance(graph, dict) and fingerprint(graph) == digest:
            artifacts[digest] = _ValidationArtifact(digest, path, graph)
        else:
            artifacts.setdefault(digest, _ValidationArtifact(digest, path, None))
        if len(artifacts) > _MAX_VALIDATION_CANDIDATES:
            return ()
    return tuple(artifacts.values())


class SdkWorkflowArchive:
    def __init__(
        self,
        reader: AcceptedWorkflowReader,
        versions: Versions,
        register_task: Callable[[str, JsonObject], object],
        *,
        on_archived: Callable[
            [FileProductStore, RequestContext, ExternalTaskState], Awaitable[None]
        ]
        | None = None,
        read_validated_workflow: ValidatedWorkflowReader | None = None,
    ):
        self.register_task = register_task
        self.reader = reader
        self.versions = versions
        self._on_archived = on_archived
        self._read_validated_workflow = read_validated_workflow
        self._workers: dict[TaskKey, asyncio.Task[None]] = {}
        self._complete: set[TaskKey] = set()
        self._retry: dict[TaskKey, tuple[float, int]] = {}
        self._capacity = asyncio.Semaphore(4)

    def schedule(
        self,
        store: FileProductStore,
        context: RequestContext,
        tasks: Iterable[ExternalTaskState],
    ) -> None:
        if not (context.cookie or context.authorization):
            return
        credentials = hash((context.cookie, context.authorization))
        for task in tasks:
            correlation = task.correlation
            if (
                correlation is None
                or correlation.type != "main"
                or not correlation.signature
                or (
                    not correlation.execution
                    and correlation.task_kind != "data_preparation"
                )
                or not correlation.cluster
                or correlation.task_kind
                not in {"workflow_run", "evaluation", "data_preparation"}
                or task.graph_run_id is not None
            ):
                continue
            key = correlation.conversation_id, task.task_id
            if key in self._complete or key in self._workers:
                continue
            next_try, previous_credentials = self._retry.get(key, (0.0, 0))
            if credentials == previous_credentials and time.monotonic() < next_try:
                continue
            self._workers[key] = asyncio.create_task(
                self._recover(
                    key,
                    store,
                    replace(context, x_cluster=correlation.cluster),
                    task,
                    credentials,
                )
            )

    async def recover_selected(
        self,
        store: FileProductStore,
        context: RequestContext,
        task: ExternalTaskState,
    ) -> bool:
        correlation = task.correlation
        if correlation is None or correlation.execution is None:
            return False
        if await asyncio.to_thread(self._existing, store, task, context) is not None:
            return True
        self.schedule(store, context, (task,))
        worker = self._workers.get((correlation.conversation_id, task.task_id))
        if worker is not None:
            try:
                async with asyncio.timeout(5):
                    await asyncio.shield(worker)
            except TimeoutError:
                return False
        return await asyncio.to_thread(self._existing, store, task, context) is not None

    async def _recover(
        self,
        key: TaskKey,
        store: FileProductStore,
        context: RequestContext,
        task: ExternalTaskState,
        credentials: int,
    ) -> None:
        try:
            async with self._capacity:
                receipt = await asyncio.to_thread(self._existing, store, task, context)
                if receipt is None:
                    workflow = await self.reader(task.task_id, context)
                    if task.correlation and not task.correlation.execution:
                        recipe = submitted_sdk_dataset_recipe(workflow)
                        if recipe is None or not recipe.replay_of_task_id:
                            self._complete.add(key)
                            self._retry.pop(key, None)
                            return
                    receipt = await self._archive_workflow(
                        store, context, task, workflow
                    )
                output_dir = (
                    receipt.dataset_recipe.output_directory
                    if receipt.dataset_recipe is not None
                    else receipt.evaluation_output_dir
                )
                if output_dir is not None and task.output_dir is None:
                    self.register_task(
                        key[0],
                        {
                            "task_id": task.task_id,
                            "output_dir": output_dir,
                        },
                    )
            # Notify after persistence so a failed continuation can retry from
            # the saved receipt instead of reading Studio again.
            if self._on_archived is not None:
                await self._on_archived(store, context, task)
            self._complete.add(key)
            self._retry.pop(key, None)
        except Exception as exc:
            self._retry[key] = time.monotonic() + 30, credentials
            logger.warning(
                "SDK workflow archive pending: conversation=%s task=%s error=%s",
                *key,
                type(exc).__name__,
            )
        finally:
            self._workers.pop(key, None)

    async def _archive_workflow(
        self,
        store: FileProductStore,
        context: RequestContext,
        task: ExternalTaskState,
        accepted: JsonObject,
    ) -> WorkflowExecutionRequest:
        def bind(workflow: JsonObject) -> WorkflowExecutionRequest:
            receipt, _ = bind_sdk_execution_metadata(
                store,
                self.versions,
                {"task_id": task.task_id, "workflow": workflow},
                context,
                platform_archive=True,
            )
            return receipt

        try:
            return await asyncio.to_thread(bind, accepted)
        except WorkerCredentialsInSdkMetadata:
            artifacts = await asyncio.to_thread(
                _validated_workflow_artifacts, store, task
            )
            matches = []
            for artifact in artifacts:
                graph = artifact.graph
                if graph is None and self._read_validated_workflow is not None:
                    text = await self._read_validated_workflow(
                        store.conversation_dir.name,
                        artifact.path,
                        context,
                        max_bytes=_MAX_VALIDATION_BYTES,
                    )
                    if text is not None:
                        content = text.encode("utf-8")
                        if (
                            len(content) <= _MAX_VALIDATION_BYTES
                            and sha256(content).hexdigest() == artifact.digest
                        ):
                            candidate = json.loads(text)
                            if isinstance(candidate, dict):
                                graph = candidate
                if graph is not None and matches_legacy_dataset_workflow(
                    graph, accepted
                ):
                    matches.append(graph)
            if len(matches) != 1:
                raise
            return await asyncio.to_thread(bind, matches[0])

    @staticmethod
    def _existing(
        store: FileProductStore, task: ExternalTaskState, context: RequestContext
    ) -> WorkflowExecutionRequest | None:
        store.authorize(context.user_id, context.profile_id)
        correlation = task.correlation
        if not correlation or not store.verify_task_correlation(correlation):
            raise PermissionError("Unverified SDK task")
        reference = correlation.execution
        snapshot = store.load_snapshot()
        if reference is not None and not any(
            run.role_id == "main"
            and run.project_id == reference.project_id
            and run.task_id == reference.task_id
            and run.plan_sequence == reference.plan_sequence
            and run.plan_attempt == reference.attempt
            and task.task_id in (run.platform_task_id, *run.platform_task_ids)
            for run in snapshot.experiment_executions or ()
        ):
            raise ValueError("SDK task has no matching approved execution")
        return next(
            (
                receipt
                for receipt in store.load_workflow_execution_requests().values()
                if receipt.task_id == task.task_id
                and receipt.correlation == correlation
                and receipt.status == "submitted"
                and receipt.summary.get("metadata_source") == "studio_task"
            ),
            None,
        )

    async def close(self) -> None:
        tasks = tuple(self._workers.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
