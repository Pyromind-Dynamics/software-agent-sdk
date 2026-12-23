from __future__ import annotations

import base64
import hashlib
import json
import logging
import math
import mimetypes
import re
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from io import BytesIO
from pathlib import PurePosixPath
from typing import Any, Protocol

import httpx
import pyarrow.parquet as parquet
from pydantic import BaseModel, ConfigDict, Field

from pyromind_agent_server.echomind_acquisition import (
    AcquisitionBatch,
    AcquisitionSimulation,
    AcquisitionSimulationStore,
    AcquisitionSource,
    AcquisitionSplit,
)
from pyromind_agent_server.echomind_cutover import model_deployment_in_progress
from pyromind_agent_server.echomind_graph_runs import GraphRunStore
from pyromind_agent_server.echomind_projects import ProjectInfo, ProjectNode
from pyromind_agent_server.echomind_publication import PublishedGraph
from pyromind_agent_server.echomind_runtime_scheduler import (
    ReadyBatch,
    RuntimeGraphScheduler,
)
from pyromind_agent_server.echomind_runtime_slots import RuntimeSlot, RuntimeSlotStore
from pyromind_agent_server.echomind_storage import ProjectLease, canonical_uuid
from pyromind_agent_server.echomind_tracer_batch_admin import (
    is_tracer_batch_admin_response,
)
from pyromind_common.platform.pcb_collection import PCB_REPORT_IMAGES
from pyromind_common.platform.workflow_replay import get_json_path
from pyromind_runtime.domain.batch_schedule import BatchReceipt
from pyromind_runtime.domain.storage_paths import (
    from_storage_api_path,
    to_storage_api_path,
)
from pyromind_runtime.ports.storage import (
    EvaluationStorage,
    EvaluationStorageMissingError,
)


logger = logging.getLogger(__name__)
_BUFFERED_COMPLETION_ERROR = (
    "AcquisitionRuntimeError: Tracer POST /v1/chat/completions failed: HTTP 500"
)


class AcquisitionRuntimeError(RuntimeError):
    pass


class AcquisitionPaused(AcquisitionRuntimeError):
    pass


class TracerAdminUnavailable(AcquisitionRuntimeError):
    pass


class AcquisitionStorageReader(Protocol):
    def read(self, path: str) -> bytes: ...


class AcquisitionSample(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    sample_id: str = Field(min_length=1, max_length=512)
    split: AcquisitionSplit
    system_prompt: str = Field(min_length=1)
    user_prompt: str = Field(min_length=1)
    images: list[str] = Field(default_factory=list)
    ground_truth: str | None = Field(min_length=1)
    image_sha256: list[str] = Field(default_factory=list, exclude_if=lambda v: not v)
    record: dict[str, Any] = Field(default_factory=dict, exclude_if=lambda v: not v)


class TracerCollectionStatus(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    capacity: int | None = Field(default=None, ge=0)
    held: int = Field(default=0, ge=0)
    buffer_size: int = Field(default=0, ge=0)
    collected_data_size: int = Field(default=0, ge=0)
    current_batch_index: int = Field(default=0, ge=0)
    ready_count: int = Field(default=0, ge=0)
    inflight_count: int = Field(default=0, ge=0)
    batch_mode: bool = False


class TracerBatchClaim(Protocol):
    def claim(self, receipt: BatchReceipt) -> None: ...


class TracerAcquisitionTransport(Protocol):
    def check_batch_admin(self, *, endpoint: str, admin_key: str) -> None: ...

    def status(
        self,
        *,
        endpoint: str,
        access_key: str,
    ) -> TracerCollectionStatus: ...

    def models(self, *, endpoint: str, access_key: str) -> list[str]: ...

    def chat_completion(
        self,
        *,
        endpoint: str,
        access_key: str,
        model: str,
        task_id: str,
        messages: Sequence[Mapping[str, Any]],
    ) -> Mapping[str, Any]: ...

    def end_task(
        self,
        *,
        endpoint: str,
        access_key: str,
        task_id: str,
        final_reward: float | None,
        ground_truth: str | None,
    ) -> Mapping[str, Any]: ...

    def seal_batch(
        self,
        *,
        endpoint: str,
        admin_key: str,
    ) -> int | None: ...

    def claim_batch(
        self, *, endpoint: str, admin_key: str, batch_index: int
    ) -> bool: ...


class HttpTracerAcquisitionTransport:
    def __init__(
        self,
        *,
        timeout_seconds: float = 300,
        client: httpx.Client | None = None,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self._client = client

    def status(
        self,
        *,
        endpoint: str,
        access_key: str,
    ) -> TracerCollectionStatus:
        return TracerCollectionStatus.model_validate(
            self._request_json(
                "GET",
                endpoint,
                "/status",
                access_key=access_key,
            )
        )

    def models(self, *, endpoint: str, access_key: str) -> list[str]:
        payload = self._request_json(
            "GET",
            endpoint,
            "/v1/models",
            access_key=access_key,
        )
        data = payload.get("data")
        if not isinstance(data, list):
            return []
        return [
            str(item["id"])
            for item in data
            if isinstance(item, dict) and item.get("id")
        ]

    def chat_completion(
        self,
        *,
        endpoint: str,
        access_key: str,
        model: str,
        task_id: str,
        messages: Sequence[Mapping[str, Any]],
    ) -> Mapping[str, Any]:
        return self._request_json(
            "POST",
            endpoint,
            "/v1/chat/completions",
            access_key=access_key,
            headers={"X-Task-ID": task_id, "X-Task-Trace": "true"},
            body={
                "model": model,
                "messages": list(messages),
                "temperature": 0.0,
            },
        )

    def end_task(
        self,
        *,
        endpoint: str,
        access_key: str,
        task_id: str,
        final_reward: float | None,
        ground_truth: str | None,
    ) -> Mapping[str, Any]:
        return self._request_json(
            "POST",
            endpoint,
            "/end_task",
            access_key=access_key,
            body={
                "task_id": task_id,
                **({"final_reward": final_reward} if final_reward is not None else {}),
                **({"gt": ground_truth} if ground_truth is not None else {}),
            },
        )

    def seal_batch(
        self,
        *,
        endpoint: str,
        admin_key: str,
    ) -> int | None:
        try:
            payload = self._request_json(
                "POST",
                endpoint,
                "/admin/flush",
                access_key=admin_key,
                body={"seal_batch": True, "trigger_workflow": False},
            )
        except TracerAdminUnavailable:
            raise
        except AcquisitionRuntimeError as exc:
            raise TracerAdminUnavailable(
                "Tracer batch sealing API is unavailable"
            ) from exc
        sealed = payload.get("sealed_batch_index")
        return int(sealed) if sealed is not None else None

    def claim_batch(self, *, endpoint: str, admin_key: str, batch_index: int) -> bool:
        payload = self._request_json(
            "POST",
            endpoint,
            f"/admin/batches/{batch_index}/claim",
            access_key=admin_key,
            body={},
        )
        return payload.get("ok") is True and payload.get("claimed") is True

    def check_batch_admin(self, *, endpoint: str, admin_key: str) -> None:
        try:
            payload = self._request_json(
                "GET", endpoint, "/admin/batches", access_key=admin_key
            )
        except AcquisitionRuntimeError as exc:
            raise TracerAdminUnavailable(
                "Tracer batch admin API is unavailable"
            ) from exc
        if not is_tracer_batch_admin_response(payload):
            raise TracerAdminUnavailable("Tracer batch admin API is unavailable")

    def _request_json(
        self,
        method: str,
        endpoint: str,
        path: str,
        *,
        access_key: str,
        headers: Mapping[str, str] | None = None,
        body: Mapping[str, Any] | None = None,
    ) -> Mapping[str, Any]:
        request_headers = {
            **({"Authorization": f"Bearer {access_key}"} if access_key else {}),
            **(headers or {}),
        }
        client = self._client or httpx.Client(
            timeout=self.timeout_seconds,
            follow_redirects=True,
        )
        try:
            response = client.request(
                method,
                f"{endpoint.rstrip('/')}{path}",
                headers=request_headers,
                json=body,
            )
            if response.status_code in {404, 503} and path == "/admin/flush":
                raise TracerAdminUnavailable(
                    f"Tracer batch sealing API returned HTTP {response.status_code}"
                )
            response.raise_for_status()
            payload = response.json()
        except TracerAdminUnavailable:
            raise
        except httpx.HTTPStatusError as exc:
            raise AcquisitionRuntimeError(
                f"Tracer {method} {path} failed: HTTP {exc.response.status_code}"
            ) from None
        except (httpx.HTTPError, ValueError) as exc:
            raise AcquisitionRuntimeError(
                f"Tracer {method} {path} failed: {type(exc).__name__}"
            ) from exc
        finally:
            if self._client is None:
                client.close()
        if not isinstance(payload, dict):
            raise AcquisitionRuntimeError(
                f"Tracer {method} {path} returned a non-object payload"
            )
        return payload


class JsonlAcquisitionSampleSource:
    def __init__(self, reader: AcquisitionStorageReader) -> None:
        self.reader = reader

    def load(
        self,
        *,
        source: AcquisitionSource,
        splits: Sequence[AcquisitionSplit],
        limit: int,
        balance_splits: bool = False,
        dataset_labels: bool = False,
    ) -> list[AcquisitionSample]:
        if limit <= 0:
            return []
        samples: list[AcquisitionSample] = []
        seen: set[str] = set()
        for split_index, split in enumerate(splits):
            split_limit = (
                math.ceil((limit - len(samples)) / (len(splits) - split_index))
                if balance_splits
                else limit - len(samples)
            )
            if split_limit <= 0:
                break
            loaded = 0
            uri = source.train_uri if split == "train" else source.val_uri
            try:
                raw = self.reader.read(_storage_path(uri))
            except Exception as exc:
                raise AcquisitionRuntimeError(
                    f"Could not read acquisition source: {uri}"
                ) from exc
            for line_number, line in enumerate(raw.decode("utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise AcquisitionRuntimeError(
                        f"Invalid JSONL at {uri}:{line_number}"
                    ) from exc
                if not isinstance(row, dict):
                    raise AcquisitionRuntimeError(
                        f"Acquisition row must be an object at {uri}:{line_number}"
                    )
                sample = _sample_from_row(
                    row=row,
                    split=split,
                    source=source,
                    location=f"{uri}:{line_number}",
                    dataset_labels=dataset_labels,
                )
                if sample.sample_id in seen:
                    continue
                seen.add(sample.sample_id)
                samples.append(sample)
                loaded += 1
                if loaded == split_limit:
                    break
            if balance_splits and loaded != split_limit:
                raise AcquisitionRuntimeError(
                    f"Acquisition split {split} needs {split_limit} unique rows"
                )
            if len(samples) == limit:
                return samples
        raise AcquisitionRuntimeError(
            f"Acquisition requested {limit} samples but source only has "
            f"{len(samples)} unique rows"
        )


class TracerBatchMaterializer:
    def __init__(self, storage: EvaluationStorage) -> None:
        self.storage = storage

    @staticmethod
    def _tracer_data_path(tracer_resource_id: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", tracer_resource_id):
            raise AcquisitionRuntimeError(
                "Tracer resource ID cannot name a Storage path"
            )
        return f"/EchoMind/{tracer_resource_id}/data"

    def verify_completion_statuses(
        self,
        *,
        tracer_resource_id: str,
        batch_index: int,
        expected: Mapping[str, str],
        allow_unflushed: bool = False,
    ) -> None:
        prefix = f"{self._tracer_data_path(tracer_resource_id)}/spans/{batch_index}"
        observed: dict[str, str] = {}
        try:
            shards = self.storage.list(prefix)
        except EvaluationStorageMissingError:
            shards = []
        for name in sorted(shards):
            if not re.fullmatch(r"spans_[A-Za-z0-9_-]+\.parquet", name):
                continue
            try:
                table = parquet.read_table(
                    BytesIO(self.storage.read(f"{prefix}/{name}")),
                    columns=["name", "rollout_id", "status"],
                )
            except (OSError, ValueError, EvaluationStorageMissingError) as exc:
                raise AcquisitionPaused(
                    "The Tracer completion evidence could not be read"
                ) from exc
            for trace in table.to_pylist():
                if trace["name"] != "llm.completion":
                    continue
                rollout_id = trace["rollout_id"]
                status = trace["status"]
                if rollout_id in observed or expected.get(rollout_id) != status:
                    raise AcquisitionPaused(
                        "Tracer completion evidence does not match the reserved samples"
                    )
                observed[rollout_id] = status
        if not allow_unflushed and observed != expected:
            raise AcquisitionPaused("Tracer has not persisted all expected completions")

    def latest_platform_batch_index(self, tracer_resource_id: str) -> int | None:
        prefix = self._tracer_data_path(tracer_resource_id)
        try:
            names = self.storage.list(f"{prefix}/spans")
        except EvaluationStorageMissingError:
            return None
        return max(
            (int(name) for name in names if re.fullmatch(r"0|[1-9][0-9]*", name)),
            default=None,
        )

    def platform_batch_ready(
        self, tracer_resource_id: str, batch_index: int, *, expected_samples: int
    ) -> bool:
        prefix = self._tracer_data_path(tracer_resource_id)
        try:
            marker = self.storage.read(f"{prefix}/project-batches/{batch_index}.json")
        except EvaluationStorageMissingError:
            # A full buffer can prevent opening the next slot before the hook runs.
            try:
                metadata = json.loads(
                    self.storage.read(f"{prefix}/spans/{batch_index}/batch.json")
                )
            except (EvaluationStorageMissingError, ValueError):
                return False
            return (
                isinstance(metadata, dict)
                and type(metadata.get("index")) is int
                and metadata["index"] == batch_index
                and metadata.get("state") in ("ready", "in_training")
                and type(metadata.get("collected")) is int
                and metadata["collected"] == expected_samples
            )
        try:
            payload = json.loads(marker)
        except ValueError as exc:
            raise AcquisitionPaused(
                f"Platform Tracer batch {batch_index} has an invalid trigger marker"
            ) from exc
        if (
            not isinstance(payload, dict)
            or type(payload.get("batch_index")) is not int
            or payload != {"batch_index": batch_index}
        ):
            raise AcquisitionPaused(
                f"Platform Tracer batch {batch_index} has an invalid trigger marker"
            )
        return True

    def rows(
        self,
        *,
        tracer_resource_id: str,
        simulation_id: str,
        batch: AcquisitionBatch,
        samples: Sequence[AcquisitionSample],
        completed_sample_ids: set[str] | None = None,
        fixed_validation: bool = False,
        provided_labels: bool = False,
    ) -> dict[AcquisitionSplit, list[dict[str, Any]]]:
        expected = {
            (
                _platform_task_id(simulation_id, sample)
                if completed_sample_ids is not None
                else _task_id(simulation_id, sample.sample_id)
            ): sample
            for sample in samples
            if sample.sample_id in batch.sample_ids
        }
        if len(expected) != len(batch.sample_ids):
            raise AcquisitionPaused(
                "The sealed batch no longer matches its source rows"
            )
        prefix = f"{self._tracer_data_path(tracer_resource_id)}/spans/{batch.index}"
        shards = sorted(
            name
            for name in self.storage.list(prefix)
            if re.fullmatch(r"spans_[A-Za-z0-9_-]+\.parquet", name)
        )
        compare = _supervision_value if provided_labels else _extract_json_result
        traces: dict[str, str | None] = {}
        if not shards:
            raise AcquisitionPaused(f"Tracer batch {batch.index} has no Parquet shards")
        for name in shards:
            try:
                table = parquet.read_table(
                    BytesIO(self.storage.read(f"{prefix}/{name}")),
                    columns=["name", "rollout_id", "attributes"],
                )
            except (OSError, ValueError) as exc:
                raise AcquisitionPaused(
                    f"Tracer batch {batch.index} contains an unreadable shard"
                ) from exc
            for record in table.to_pylist():
                if record["name"] != "llm.completion":
                    continue
                task_id = record["rollout_id"]
                if task_id not in expected:
                    mismatch = (
                        "another producer's data or a changed source row"
                        if completed_sample_ids is not None
                        else "another producer's data"
                    )
                    raise AcquisitionPaused(
                        f"Tracer batch {batch.index} contains {mismatch}"
                    )
                try:
                    attributes = json.loads(record["attributes"])
                except (TypeError, ValueError) as exc:
                    raise AcquisitionPaused(
                        "Tracer span attributes are malformed"
                    ) from exc
                if not isinstance(attributes, dict):
                    raise AcquisitionPaused("Tracer span attributes are not an object")
                sample = expected[task_id]
                if sample.ground_truth is None:
                    if (
                        completed_sample_ids is None
                        or sample.sample_id not in completed_sample_ids
                    ):
                        raise AcquisitionPaused("Missing finalized raw sample receipt")
                    traces[task_id] = None
                    continue
                ground_truths = [
                    attributes[key]
                    for key in ("gt", "task.gt")
                    if key in attributes and attributes[key] not in (None, "")
                ]
                if (
                    not ground_truths
                    and completed_sample_ids is not None
                    and sample.sample_id in completed_sample_ids
                ):
                    ground_truths = [sample.ground_truth]
                if not ground_truths or any(
                    not isinstance(gt, str) for gt in ground_truths
                ):
                    raise AcquisitionPaused("Tracer span has no finalized ground truth")
                ground_truth = ground_truths[0]
                if any(compare(gt) != compare(ground_truth) for gt in ground_truths):
                    raise AcquisitionPaused("Tracer spans disagree on ground truth")
                if task_id in traces and compare(traces[task_id] or "") != compare(
                    ground_truth
                ):
                    raise AcquisitionPaused("Tracer spans disagree on ground truth")
                traces[task_id] = ground_truth
        if traces.keys() != expected.keys():
            raise AcquisitionPaused(
                f"Tracer batch {batch.index} is missing completed simulation samples"
            )
        rows: dict[AcquisitionSplit, list[dict[str, Any]]] = {"train": [], "val": []}
        for task_id, sample in expected.items():
            image_paths = [from_storage_api_path(f"/{path}") for path in sample.images]
            if provided_labels:
                if sample.ground_truth is None or compare(
                    traces[task_id] or ""
                ) != compare(sample.ground_truth):
                    raise AcquisitionPaused("Collected GT differs from its snapshot")
                rows[sample.split].append(
                    {**sample.record, "id": sample.sample_id, "images": image_paths}
                )
                continue
            row = {
                "id": sample.sample_id,
                "images": image_paths,
                "system_prompt": sample.system_prompt,
                "user_prompt": sample.user_prompt,
            }
            if sample.ground_truth is None:
                if sample.image_sha256:
                    row["image_sha256"] = sample.image_sha256
                rows[sample.split].append(row)
                continue
            gt = _extract_json_result(traces[task_id] or "")
            if gt is None or gt != _extract_json_result(sample.ground_truth):
                raise AcquisitionPaused(
                    "Tracer ground truth differs from the source row"
                )
            result = gt.get("result")
            if result not in ("pass", "defect", "fail", "真点", "假点"):
                raise AcquisitionPaused(
                    "Tracer row does not have a supported SFT label"
                )
            boxes = gt.get("boxes")
            rows[sample.split].append(
                {
                    **row,
                    "label": result,
                    "category": _result_category(gt),
                    "boxes": boxes if isinstance(boxes, list) else [],
                    "gt": sample.ground_truth,
                    # Some published Dataset parsers require result as the first key.
                    "assistant_output": json.dumps(
                        {"result": result, **gt}, ensure_ascii=False
                    ),
                }
            )
        if fixed_validation:
            if not rows["train"] or rows["val"]:
                raise AcquisitionPaused("This batch must supply training images only")
        elif not all(rows.values()):
            raise AcquisitionPaused("A platform SFT batch requires both source splits")
        return rows

    def write(
        self,
        *,
        directory: str,
        rows: Mapping[AcquisitionSplit, Sequence[Mapping[str, Any]]],
    ) -> None:
        prefix = to_storage_api_path(directory)
        for split, records in rows.items():
            payload = "".join(
                json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
                for record in records
            ).encode("utf-8")
            # Sandbox uploads require at least one chunk, even for an empty split.
            payload = payload or b"\n"
            path = f"{prefix}/{split}.jsonl"
            try:
                existing = self.storage.read(path)
            except EvaluationStorageMissingError:
                self.storage.write(path, payload)
            else:
                if existing != payload and not (existing == b"" and not records):
                    raise AcquisitionPaused(
                        f"Batch input differs from its receipt: {path}"
                    )

    def write_pcb_report_batch(
        self,
        *,
        directory: str,
        image_root: str,
        rows: Mapping[AcquisitionSplit, Sequence[Mapping[str, Any]]],
    ) -> None:
        if rows["val"] or not rows["train"]:
            raise AcquisitionPaused("The PCB image batch requires training rows only")
        root = PurePosixPath(image_root)
        target = PurePosixPath(directory)
        records = []
        for row in rows["train"]:
            name = row["id"]
            if not name.startswith("report_") or PurePosixPath(name).name != name:
                raise AcquisitionPaused("Invalid PCB report directory name")
            sources = [str(root / name / role) for role in PCB_REPORT_IMAGES]
            digests = row.get("image_sha256", [])
            if row["images"] != sources or len(digests) != len(sources):
                raise AcquisitionPaused("PCB source triplet differs from the selection")
            images = []
            for role, source, digest in zip(
                PCB_REPORT_IMAGES, sources, digests, strict=True
            ):
                destination = str(target / name / role)
                self._copy_verified_image(source, destination, digest)
                images.append(destination)
            records.append({**row, "images": images})
        groups = {
            entry
            for entry in self.storage.list(to_storage_api_path(directory))
            if entry.startswith("report_")
        }
        if groups != {row["id"] for row in records}:
            raise AcquisitionPaused("PCB batch directory differs from sealed samples")
        self.write(directory=directory, rows={"train": records, "val": []})

    def _copy_verified_image(self, source: str, destination: str, digest: str) -> None:
        path = to_storage_api_path(destination)
        try:
            existing = self.storage.read(path)
        except EvaluationStorageMissingError:
            image = self.storage.read(to_storage_api_path(source))
            if hashlib.sha256(image).hexdigest() != digest:
                raise AcquisitionPaused(f"PCB source image changed: {source}")
            self.storage.write(path, image)
        else:
            if hashlib.sha256(existing).hexdigest() != digest:
                raise AcquisitionPaused(f"PCB batch image differs from receipt: {path}")


class AcquisitionSimulationRunner:
    def __init__(
        self,
        *,
        projects_root: str,
        project: ProjectInfo,
        published: PublishedGraph,
        slot: RuntimeSlot,
        tracer_secret: str,
        sample_source: JsonlAcquisitionSampleSource,
        transport: TracerAcquisitionTransport | None = None,
        scheduler: RuntimeGraphScheduler | None = None,
        batch_materializer: TracerBatchMaterializer | None = None,
        tracer_admin_secret: str | None = None,
        platform_batch_trigger: bool = False,
        batch_control: TracerBatchClaim | None = None,
        sleep: Callable[[float], None] = time.sleep,
        poll_seconds: float = 3,
        backpressure_timeout_seconds: float = 300,
        dispatch_timeout_seconds: float = 3600,
        max_inflight_batches: int = 2,
        recover_labeled_error_sample_id: str | None = None,
        continue_after_buffered_labeled_errors: bool = False,
        retry_unadmitted_labeled_error: bool = False,
    ) -> None:
        if slot.tracer is None or not slot.tracer.endpoint:
            raise AcquisitionRuntimeError("RuntimeSlot has no Tracer endpoint")
        if platform_batch_trigger and batch_materializer is None:
            raise AcquisitionRuntimeError("Platform Tracer requires Project Storage")
        self.projects_root = projects_root
        self.project = project
        self.published = published
        self.slot = slot
        self.tracer_secret = tracer_secret
        self.sample_source = sample_source
        self.transport = transport or HttpTracerAcquisitionTransport()
        self.scheduler = scheduler or RuntimeGraphScheduler(projects_root=projects_root)
        self.batch_materializer = batch_materializer
        self.tracer_admin_secret = tracer_admin_secret or tracer_secret
        self.batch_control = batch_control
        self.platform_batch_trigger = platform_batch_trigger
        self.sleep = sleep
        self.poll_seconds = poll_seconds
        self.backpressure_timeout_seconds = backpressure_timeout_seconds
        self.dispatch_timeout_seconds = dispatch_timeout_seconds
        self.max_inflight_batches = max_inflight_batches
        self.recover_labeled_error_sample_id = recover_labeled_error_sample_id
        self.continue_after_buffered_labeled_errors = (
            continue_after_buffered_labeled_errors
        )
        self.retry_unadmitted_labeled_error = retry_unadmitted_labeled_error
        self.store = AcquisitionSimulationStore(projects_root)
        self.graph_run_store = GraphRunStore(projects_root)

    def run(self, simulation: AcquisitionSimulation) -> AcquisitionSimulation:
        current = simulation
        try:
            current = self._activate(simulation)
            if current.status in {"succeeded", "failed", "canceled"}:
                return current
            return self._run_active(current)
        except AcquisitionPaused as exc:
            return self._pause_latest(current, str(exc))
        except Exception as exc:
            logger.exception(
                "EchoMind acquisition simulation failed: %s",
                current.simulation_id,
            )
            return self._pause_latest(
                current,
                f"{type(exc).__name__}: {exc}"[:4000],
            )

    def _activate(self, simulation: AcquisitionSimulation) -> AcquisitionSimulation:
        if simulation.status in {"succeeded", "failed", "canceled"}:
            return simulation
        tracer = self.slot.tracer
        assert tracer is not None
        assert tracer.resource_id
        status = self._collection_status(
            endpoint=tracer.endpoint or "",
            access_key=self.tracer_secret,
        )
        if not status.batch_mode or status.capacity is None:
            raise AcquisitionPaused("Tracer batch mode is not enabled")
        if self.platform_batch_trigger and (
            not status.buffer_size
            or simulation.requested_samples
            != simulation.requested_rounds * status.buffer_size
        ):
            raise AcquisitionPaused(
                f"Platform Tracer requires {status.buffer_size} samples per round"
            )
        if (
            simulation.tracer_resource_id is not None
            and simulation.tracer_resource_id != tracer.resource_id
        ):
            raise AcquisitionPaused("The simulation belongs to another Tracer resource")
        model = simulation.model
        if not model:
            models = self.transport.models(
                endpoint=tracer.endpoint or "",
                access_key=self.tracer_secret,
            )
            if not models:
                raise AcquisitionPaused("Tracer did not expose a model for acquisition")
            model = models[0]
        project_id = simulation.project_id
        with ProjectLease(self.store.projects_root, project_id).acquire():
            if model_deployment_in_progress(self.store.projects_root, project_id):
                raise AcquisitionPaused(
                    "Wait for candidate deployment to finish before collecting."
                )
            current = RuntimeSlotStore(self.store.projects_root).load_optional(
                project_id
            )
            if current is not None and (
                current.tracer is None
                or current.tracer.resource_id != tracer.resource_id
            ):
                raise AcquisitionPaused(
                    "The Project switched Tracers. "
                    "Start collection against the active Tracer."
                )
            return self.store.save(
                simulation.model_copy(
                    update={
                        "status": "feeding",
                        "tracer_resource_id": tracer.resource_id,
                        "model": model,
                        "error": (
                            simulation.error
                            if self.continue_after_buffered_labeled_errors
                            else None
                        ),
                        "updated_at": _utc_now(),
                    }
                )
            )

    def _run_active(self, simulation: AcquisitionSimulation) -> AcquisitionSimulation:
        tracer = self.slot.tracer
        assert tracer is not None
        assert tracer.resource_id
        endpoint = tracer.endpoint or ""
        current = simulation
        materialize = (
            current.auto_start_graph_run and self.batch_materializer is not None
        )
        provided_labels = current.source.input_format == "labeled_jsonl"
        fixed_validation = provided_labels or (
            self.platform_batch_trigger and fixed_batch_validation(self.published)
        )
        required_splits = {"train"} if fixed_validation else {"train", "val"}
        if materialize and (
            set(current.splits) != required_splits
            or current.requested_samples
            < len(required_splits) * current.requested_rounds
        ):
            if fixed_validation:
                raise AcquisitionPaused("This release requires train-only batch input")
            raise AcquisitionPaused(
                "Every platform SFT batch needs train and val samples"
            )
        if materialize:
            self._platform_inputs()
            direct = direct_train_node(
                self.published,
                source_path=current.source.origin_uri or current.source.train_uri,
            )
            if direct is not None and (
                not provided_labels or current.source.image_layout is not None
            ):
                raise AcquisitionPaused(
                    "Direct training requires a labeled training JSONL file"
                )
            if set(current.batch_ids) != current.batches.keys():
                raise AcquisitionPaused(
                    "Existing sealed batches have no ownership receipt"
                )
            if not self.platform_batch_trigger and (
                current.completed_rounds < current.requested_rounds
                or any(not batch.claimed for batch in current.batches.values())
            ):
                self.transport.check_batch_admin(
                    endpoint=endpoint, admin_key=self.tracer_admin_secret
                )
        samples = self.sample_source.load(
            source=current.source,
            splits=current.splits,
            limit=current.requested_samples,
            balance_splits=materialize,
            dataset_labels=self.platform_batch_trigger
            and dataset_labels_batch(self.published)
            and not provided_labels,
        )
        if self.retry_unadmitted_labeled_error:
            current = self._retry_unadmitted_error(current, samples, endpoint=endpoint)
        elif self.continue_after_buffered_labeled_errors:
            current = self._buffer_labeled_error(
                current,
                samples,
                self.recover_labeled_error_sample_id,
                endpoint=endpoint,
            )
        elif self.recover_labeled_error_sample_id:
            current = self._recover_labeled_error(current, samples, endpoint=endpoint)
        attempted = set(current.attempted_sample_ids)
        settled = set(current.completed_sample_ids) | set(
            current.buffered_labeled_error_sample_ids
        )
        for sample in samples:
            if sample.sample_id in attempted and sample.sample_id not in settled:
                current = self._mark_failed(
                    current,
                    sample.sample_id,
                    "previous attempt ended without a confirmed Tracer completion",
                )

        if materialize:
            for batch_id in current.batch_ids:
                current = self._materialize_batch(
                    current, batch_id=batch_id, samples=samples
                )

        while current.completed_rounds < current.requested_rounds:
            if current.failed_sample_ids:
                raise AcquisitionPaused(
                    "Acquisition stopped after a Tracer sample failed"
                )
            pending = current.collecting_batch
            remaining_rounds = current.requested_rounds - current.completed_rounds
            remaining_samples = current.requested_samples - current.completed_samples
            round_size = math.ceil(remaining_samples / remaining_rounds)
            unprocessed = [
                sample
                for sample in samples
                if sample.sample_id not in set(current.attempted_sample_ids)
            ]
            round_samples = unprocessed[:round_size]
            if pending is not None:
                round_samples = [
                    sample
                    for sample in samples
                    if sample.sample_id in pending.sample_ids
                ]
                if len(round_samples) != len(pending.sample_ids):
                    raise AcquisitionPaused(
                        "The collecting batch no longer matches its source"
                    )
            elif len(round_samples) < round_size:
                raise AcquisitionPaused(
                    "Acquisition source does not contain enough unprocessed samples"
                )
            elif materialize and not fixed_validation:
                train = [sample for sample in unprocessed if sample.split == "train"]
                val = [sample for sample in unprocessed if sample.split == "val"]
                train_count = min(
                    len(train) - remaining_rounds + 1,
                    max(1, round_size - math.ceil(len(val) / remaining_rounds)),
                )
                val_count = round_size - train_count
                if (
                    train_count < 1
                    or not 1 <= val_count <= len(val) - remaining_rounds + 1
                ):
                    raise AcquisitionPaused(
                        "Could not preserve both splits for every batch"
                    )
                round_samples = train[:train_count] + val[:val_count]
            if pending is None:
                before_status = self._wait_for_capacity(
                    endpoint=endpoint,
                    access_key=self.tracer_secret,
                    round_size=len(round_samples),
                )
            else:
                before_status = self._collection_status(
                    endpoint=endpoint,
                    access_key=self.tracer_secret,
                )
                if not before_status.batch_mode:
                    raise AcquisitionPaused("Tracer batch mode is not enabled")
            if pending is None or (
                pending.index == before_status.current_batch_index + 1
                and set(pending.sample_ids).isdisjoint(current.attempted_sample_ids)
            ):
                before_status = self._next_collection_status(
                    before_status, round_size=len(round_samples)
                )
            if (
                pending is not None
                and before_status.current_batch_index != pending.index
                and not set(pending.sample_ids).issubset(
                    set(current.completed_sample_ids)
                    | set(current.buffered_labeled_error_sample_ids)
                )
            ):
                raise AcquisitionPaused(
                    "Tracer collecting batch changed before its samples completed"
                )
            if (materialize or self.platform_batch_trigger) and pending is None:
                if before_status.collected_data_size:
                    raise AcquisitionPaused(
                        "The Tracer collecting batch already contains data"
                    )
                if self.platform_batch_trigger:
                    if len(round_samples) != before_status.buffer_size:
                        raise AcquisitionPaused(
                            f"Platform Tracer requires {before_status.buffer_size}"
                            " samples per round"
                        )
                elif len(round_samples) >= before_status.buffer_size:
                    raise AcquisitionPaused(
                        "Simulation round must be smaller than Tracer auto-seal size"
                    )
                pending = AcquisitionBatch(
                    index=before_status.current_batch_index,
                    sample_ids=[sample.sample_id for sample in round_samples],
                )
                current = self.store.save(
                    current.model_copy(update={"collecting_batch": pending})
                )
            for sample in round_samples:
                if sample.sample_id in current.attempted_sample_ids:
                    continue
                current = self._attempt_sample(
                    current,
                    sample,
                    endpoint=endpoint,
                )
                if current.failed_sample_ids:
                    if not self.continue_after_buffered_labeled_errors:
                        raise AcquisitionPaused(
                            current.error or "A Tracer sample did not complete"
                        )
                    current = self._buffer_labeled_error(
                        current, samples, sample.sample_id, endpoint=endpoint
                    )
            if self.platform_batch_trigger:
                assert pending is not None
                sealed_index = self._wait_for_platform_batch(
                    tracer.resource_id, pending
                )
                if current.buffered_labeled_error_sample_ids:
                    current = self._settle_buffered_labeled_errors(
                        current, pending, samples
                    )
            else:
                sealed_index = self._seal_batch(
                    endpoint=endpoint,
                    before=before_status,
                    expected_index=pending.index if pending else None,
                )
            batch_id = _batch_id(sealed_index)
            current = self.store.save(
                current.model_copy(
                    update={
                        "status": "waiting_batch",
                        "completed_rounds": current.completed_rounds + 1,
                        "batch_ids": [*current.batch_ids, batch_id],
                        "batches": (
                            {**current.batches, batch_id: pending}
                            if pending is not None
                            else current.batches
                        ),
                        "collecting_batch": None,
                        "error": None,
                        "updated_at": _utc_now(),
                    }
                )
            )
            if current.failed_sample_ids:
                return self._pause(
                    current,
                    "Acquisition batch contains failed samples and was not dispatched",
                )
            if current.auto_start_graph_run:
                if materialize:
                    current = self._materialize_batch(
                        current, batch_id=batch_id, samples=samples
                    )
                current = self._dispatch(
                    current,
                    ready_batches=[self._ready_batch(current, batch_id)],
                )

        if current.auto_start_graph_run:
            current = self._wait_for_dispatches(current)
            return self.store.save(
                current.model_copy(
                    update={
                        "status": "succeeded",
                        "finished_at": _utc_now(),
                        "error": None,
                        "updated_at": _utc_now(),
                    }
                )
            )
        return self.store.save(
            current.model_copy(
                update={
                    "status": "waiting_batch",
                    "error": None,
                    "updated_at": _utc_now(),
                }
            )
        )

    def _attempt_sample(
        self,
        simulation: AcquisitionSimulation,
        sample: AcquisitionSample,
        *,
        endpoint: str,
        retry_existing: bool = False,
    ) -> AcquisitionSimulation:
        current = self.store.save(
            simulation.model_copy(
                update={
                    "attempted_sample_ids": (
                        simulation.attempted_sample_ids
                        if retry_existing
                        else [*simulation.attempted_sample_ids, sample.sample_id]
                    ),
                    "updated_at": _utc_now(),
                }
            )
        )
        task_id = (
            _platform_task_id(current.simulation_id, sample)
            if self.platform_batch_trigger
            else _task_id(current.simulation_id, sample.sample_id)
        )
        try:
            messages = _messages(sample=sample, reader=self.sample_source.reader)
            response = self.transport.chat_completion(
                endpoint=endpoint,
                access_key=self.tracer_secret,
                model=current.model or "",
                task_id=task_id,
                messages=messages,
            )
            assistant_text = _assistant_text(response)
            reward = None
            if sample.ground_truth is not None and not sample.record:
                expected = _extract_json_result(sample.ground_truth)
                reward = _score_prediction(
                    expected, _extract_json_result(assistant_text)
                )
            elif not assistant_text.strip():
                raise AcquisitionRuntimeError(
                    "Tracer returned no prediction for the image"
                )
            receipt = self.transport.end_task(
                endpoint=endpoint,
                access_key=self.tracer_secret,
                task_id=task_id,
                final_reward=reward,
                ground_truth=sample.ground_truth,
            )
            if self.platform_batch_trigger and receipt.get("task_id") != task_id:
                raise AcquisitionRuntimeError(
                    "Tracer completion receipt does not match the submitted task"
                )
        except Exception as exc:
            return self._mark_failed(
                current,
                sample.sample_id,
                f"{type(exc).__name__}: {exc}",
            )
        return self.store.save(
            current.model_copy(
                update={
                    "completed_samples": current.completed_samples + 1,
                    "completed_sample_ids": [
                        *current.completed_sample_ids,
                        sample.sample_id,
                    ],
                    "updated_at": _utc_now(),
                }
            )
        )

    def _mark_failed(
        self,
        simulation: AcquisitionSimulation,
        sample_id: str,
        error: str,
    ) -> AcquisitionSimulation:
        if sample_id in simulation.failed_sample_ids:
            return simulation
        return self.store.save(
            simulation.model_copy(
                update={
                    "failed_samples": simulation.failed_samples + 1,
                    "failed_sample_ids": [
                        *simulation.failed_sample_ids,
                        sample_id,
                    ],
                    "status": "paused",
                    "error": error[:4000],
                    "updated_at": _utc_now(),
                }
            )
        )

    def _labeled_failure_batch(
        self,
        simulation: AcquisitionSimulation,
        sample_id: str | None,
    ) -> tuple[AcquisitionBatch, TracerBatchMaterializer, str]:
        batch = simulation.collecting_batch
        materializer = self.batch_materializer
        tracer_id = simulation.tracer_resource_id
        if (
            not self.platform_batch_trigger
            or simulation.source.input_format != "labeled_jsonl"
            or not simulation.source.origin_uri
            or simulation.release_id != self.published.release_id
            or not simulation.model
            or materializer is None
            or not tracer_id
            or batch is None
            or batch.claimed
            or sample_id is None
            or simulation.failed_sample_ids != [sample_id]
            or sample_id not in batch.sample_ids
        ):
            raise AcquisitionPaused(
                "No matching labeled Tracer failure can be recovered"
            )
        return batch, materializer, tracer_id

    def _labeled_batch_status(
        self, batch: AcquisitionBatch, *, endpoint: str
    ) -> TracerCollectionStatus:
        status = self.transport.status(endpoint=endpoint, access_key=self.tracer_secret)
        required_fields = {
            "batch_mode",
            "current_batch_index",
            "collected_data_size",
            "inflight_count",
            "buffer_size",
        }
        if (
            not required_fields.issubset(status.model_fields_set)
            or not status.batch_mode
            or status.buffer_size != len(batch.sample_ids)
        ):
            raise AcquisitionPaused(
                "Tracer did not verify its current collection batch"
            )
        return status

    def _retry_unadmitted_error(
        self,
        simulation: AcquisitionSimulation,
        samples: Sequence[AcquisitionSample],
        *,
        endpoint: str,
    ) -> AcquisitionSimulation:
        sample_id = self.recover_labeled_error_sample_id
        batch, materializer, tracer_id = self._labeled_failure_batch(
            simulation, sample_id
        )
        sample = next((item for item in samples if item.sample_id == sample_id), None)
        if (
            not self.continue_after_buffered_labeled_errors
            or sample is None
            or not sample.ground_truth
            or sample.record.get("confirmed") is not True
            or simulation.attempted_sample_ids[-1:] != [sample_id]
        ):
            raise AcquisitionPaused(
                "Only the latest confirmed, unadmitted sample can be retried"
            )
        preceding = set(batch.sample_ids).intersection(simulation.attempted_sample_ids)
        preceding.remove(sample.sample_id)
        accounted = set(simulation.completed_sample_ids) | set(
            simulation.buffered_labeled_error_sample_ids
        )
        status = self._labeled_batch_status(batch, endpoint=endpoint)
        if (
            preceding != accounted.intersection(batch.sample_ids)
            or status.current_batch_index != batch.index
            or status.collected_data_size != len(preceding)
            or status.inflight_count
        ):
            raise AcquisitionPaused(
                "Tracer has not ruled out admission of the failed sample"
            )
        # This failure is recorded while preparing the request, before Tracer sees it.
        failed_before_send = simulation.error in {
            f"AcquisitionRuntimeError: Could not read acquisition image: {path}"
            for path in sample.images
        }
        materializer.verify_completion_statuses(
            tracer_resource_id=tracer_id,
            batch_index=batch.index,
            expected=_labeled_completion_statuses(
                simulation,
                samples,
                preceding,
                simulation.buffered_labeled_error_sample_ids,
            ),
            allow_unflushed=failed_before_send,
        )
        current = self._attempt_sample(
            simulation.model_copy(
                update={"failed_samples": 0, "failed_sample_ids": [], "error": None}
            ),
            sample,
            endpoint=endpoint,
            retry_existing=True,
        )
        if current.failed_sample_ids:
            current = self._buffer_labeled_error(
                current, samples, sample.sample_id, endpoint=endpoint
            )
        return current

    def _buffer_labeled_error(
        self,
        simulation: AcquisitionSimulation,
        samples: Sequence[AcquisitionSample],
        sample_id: str | None,
        *,
        endpoint: str,
    ) -> AcquisitionSimulation:
        batch, materializer, tracer_id = self._labeled_failure_batch(
            simulation, sample_id
        )
        assert sample_id is not None
        if (simulation.error or "").partition("\n")[0] != _BUFFERED_COMPLETION_ERROR:
            raise AcquisitionPaused(
                simulation.error or "The Tracer sample did not complete"
            )

        attempted = set(batch.sample_ids).intersection(simulation.attempted_sample_ids)
        buffered = [*simulation.buffered_labeled_error_sample_ids, sample_id]
        accounted = set(simulation.completed_sample_ids) | set(buffered)
        try:
            if not attempted.issubset(accounted):
                raise AcquisitionPaused("The Tracer batch has unaccounted attempts")
            expected = _labeled_completion_statuses(
                simulation, samples, attempted, buffered
            )
            status = self._labeled_batch_status(batch, endpoint=endpoint)
            collecting = (
                status.current_batch_index == batch.index
                and status.collected_data_size == len(attempted)
                and not status.inflight_count
            )
            if not collecting and not (
                len(attempted) == len(batch.sample_ids)
                and (status.current_batch_index, status.collected_data_size)
                in {(batch.index, len(attempted)), (batch.index + 1, 0)}
                and status.inflight_count == status.ready_count <= 1
                and materializer.platform_batch_ready(
                    tracer_id, batch.index, expected_samples=len(batch.sample_ids)
                )
            ):
                raise AcquisitionPaused(
                    "The Tracer batch does not match its reserved attempts"
                )
            materializer.verify_completion_statuses(
                tracer_resource_id=tracer_id,
                batch_index=batch.index,
                expected=expected,
                allow_unflushed=collecting,
            )
        except AcquisitionRuntimeError as exc:
            raise AcquisitionPaused(f"{_BUFFERED_COMPLETION_ERROR}\n{exc}") from None

        return self.store.save(
            simulation.model_copy(
                update={
                    "status": "feeding",
                    "error": None,
                    "failed_samples": 0,
                    "failed_sample_ids": [],
                    "buffered_labeled_error_sample_ids": buffered,
                    "updated_at": _utc_now(),
                }
            )
        )

    def _settle_buffered_labeled_errors(
        self,
        simulation: AcquisitionSimulation,
        batch: AcquisitionBatch,
        samples: Sequence[AcquisitionSample],
    ) -> AcquisitionSimulation:
        materializer = self.batch_materializer
        tracer_id = simulation.tracer_resource_id
        assert materializer is not None and tracer_id
        buffered = simulation.buffered_labeled_error_sample_ids
        materializer.verify_completion_statuses(
            tracer_resource_id=tracer_id,
            batch_index=batch.index,
            expected=_labeled_completion_statuses(
                simulation, samples, set(batch.sample_ids), buffered
            ),
        )
        return self.store.save(
            simulation.model_copy(
                update={
                    "completed_samples": simulation.completed_samples + len(buffered),
                    "completed_sample_ids": [
                        *simulation.completed_sample_ids,
                        *buffered,
                    ],
                    "recovered_labeled_error_sample_ids": [
                        *simulation.recovered_labeled_error_sample_ids,
                        *buffered,
                    ],
                    "buffered_labeled_error_sample_ids": [],
                    "updated_at": _utc_now(),
                }
            )
        )

    def _recover_labeled_error(
        self,
        simulation: AcquisitionSimulation,
        samples: Sequence[AcquisitionSample],
        *,
        endpoint: str,
    ) -> AcquisitionSimulation:
        sample_id = self.recover_labeled_error_sample_id
        if sample_id in simulation.recovered_labeled_error_sample_ids:
            return simulation
        batch = simulation.collecting_batch
        materializer = self.batch_materializer
        tracer_id = simulation.tracer_resource_id
        if (
            not self.platform_batch_trigger
            or simulation.source.input_format != "labeled_jsonl"
            or not simulation.source.origin_uri
            or simulation.release_id != self.published.release_id
            or materializer is None
            or not tracer_id
            or batch is None
            or sample_id is None
            or simulation.failed_sample_ids != [sample_id]
            or sample_id not in batch.sample_ids
        ):
            raise AcquisitionPaused(
                "No matching labeled Tracer failure can be recovered"
            )

        attempted = set(batch.sample_ids).intersection(simulation.attempted_sample_ids)
        completed = set(simulation.completed_sample_ids)
        expected = _labeled_completion_statuses(
            simulation, samples, attempted, [sample_id]
        )
        status = self._collection_status(
            endpoint=endpoint, access_key=self.tracer_secret
        )
        if (
            attempted - completed != {sample_id}
            or not status.batch_mode
            or status.current_batch_index != batch.index
            or status.collected_data_size != len(attempted)
            or status.inflight_count
        ):
            raise AcquisitionPaused(
                "The open Tracer batch does not match this recovery"
            )
        materializer.verify_completion_statuses(
            tracer_resource_id=tracer_id,
            batch_index=batch.index,
            expected=expected,
        )
        return self.store.save(
            simulation.model_copy(
                update={
                    "completed_samples": simulation.completed_samples + 1,
                    "completed_sample_ids": [
                        *simulation.completed_sample_ids,
                        sample_id,
                    ],
                    "failed_samples": 0,
                    "failed_sample_ids": [],
                    "recovered_labeled_error_sample_ids": [
                        *simulation.recovered_labeled_error_sample_ids,
                        sample_id,
                    ],
                    "updated_at": _utc_now(),
                }
            )
        )

    def _collection_status(
        self, *, endpoint: str, access_key: str
    ) -> TracerCollectionStatus:
        status = self.transport.status(endpoint=endpoint, access_key=access_key)
        if (
            not self.platform_batch_trigger
            or "batch_mode" in status.model_fields_set
            or "collected_data_size" not in status.model_fields_set
        ):
            return status
        tracer = self.slot.tracer
        materializer = self.batch_materializer
        assert tracer is not None and tracer.resource_id and materializer is not None
        buffer_size = status.buffer_size or tracer.buffer_config.batch_size
        collected = status.collected_data_size
        latest_index = materializer.latest_platform_batch_index(tracer.resource_id)
        if collected > buffer_size or (latest_index is None and collected):
            raise AcquisitionPaused("Platform Tracer status contradicts batch Storage")
        current_index = latest_index if latest_index is not None else 0
        # Legacy Tracer advances a full head when it stores the next span.
        if collected == buffer_size:
            current_index += 1
            collected = 0
        return status.model_copy(
            update={
                "batch_mode": True,
                "capacity": tracer.buffer_config.trajectory_buffer_size,
                "buffer_size": buffer_size,
                "collected_data_size": collected,
                "current_batch_index": current_index,
            }
        )

    def _next_collection_status(
        self, status: TracerCollectionStatus, *, round_size: int
    ) -> TracerCollectionStatus:
        if (
            not self.platform_batch_trigger
            or status.capacity is None
            or status.capacity - status.held < round_size
            or status.buffer_size == 0
            or status.collected_data_size != status.buffer_size
        ):
            return status
        tracer = self.slot.tracer
        materializer = self.batch_materializer
        assert tracer is not None and tracer.resource_id and materializer is not None
        if not materializer.platform_batch_ready(
            tracer.resource_id,
            status.current_batch_index,
            expected_samples=status.buffer_size,
        ):
            return status
        # Tracer opens the next index when it receives the first span after release.
        return status.model_copy(
            update={
                "collected_data_size": 0,
                "current_batch_index": status.current_batch_index + 1,
            }
        )

    def _wait_for_capacity(
        self,
        *,
        endpoint: str,
        access_key: str,
        round_size: int,
    ) -> TracerCollectionStatus:
        deadline = time.monotonic() + self.backpressure_timeout_seconds
        while True:
            status = self._collection_status(
                endpoint=endpoint,
                access_key=access_key,
            )
            if not status.batch_mode or status.capacity is None:
                raise AcquisitionPaused("Tracer batch mode is not enabled")
            free_slots = max(0, status.capacity - status.held)
            if self.platform_batch_trigger:
                # Sealed platform batches remain in the inventory after GraphRun ends.
                can_collect = free_slots >= round_size
            else:
                can_collect = (
                    free_slots > 0 and status.inflight_count < self.max_inflight_batches
                )
            if can_collect:
                return status
            if time.monotonic() >= deadline:
                if self.platform_batch_trigger:
                    raise AcquisitionPaused(
                        f"Tracer has {free_slots} free sample slots; "
                        f"this round needs {round_size}"
                    )
                raise AcquisitionPaused(
                    "Tracer backpressure did not clear before the timeout"
                )
            self.sleep(self.poll_seconds)

    def _wait_for_platform_batch(
        self, tracer_resource_id: str, batch: AcquisitionBatch
    ) -> int:
        materializer = self.batch_materializer
        assert materializer is not None
        deadline = time.monotonic() + self.backpressure_timeout_seconds
        while not materializer.platform_batch_ready(
            tracer_resource_id, batch.index, expected_samples=len(batch.sample_ids)
        ):
            if time.monotonic() >= deadline:
                raise AcquisitionPaused(
                    f"Platform Tracer batch {batch.index} did not publish its trigger "
                    "marker or sealed batch metadata before the timeout"
                )
            self.sleep(self.poll_seconds)
        return batch.index

    def _seal_batch(
        self,
        *,
        endpoint: str,
        before: TracerCollectionStatus,
        expected_index: int | None = None,
    ) -> int:
        if expected_index is not None:
            after = self.transport.status(
                endpoint=endpoint, access_key=self.tracer_secret
            )
            if after.current_batch_index > expected_index:
                return expected_index
            if after.current_batch_index != expected_index:
                raise AcquisitionPaused("The Tracer collecting batch has changed")
        try:
            sealed = self.transport.seal_batch(
                endpoint=endpoint,
                admin_key=self.tracer_admin_secret,
            )
        except TracerAdminUnavailable:
            after = self.transport.status(
                endpoint=endpoint,
                access_key=self.tracer_secret,
            )
            if (
                after.current_batch_index > before.current_batch_index
                and after.ready_count > before.ready_count
            ):
                return before.current_batch_index
            raise AcquisitionPaused(
                "Tracer did not seal a batch and the admin API is unavailable"
            ) from None
        if sealed is None:
            raise AcquisitionPaused("Tracer did not seal a batch")
        if expected_index is not None and sealed != expected_index:
            raise AcquisitionPaused("Tracer sealed a different batch")
        return sealed

    def _materialize_batch(
        self,
        simulation: AcquisitionSimulation,
        *,
        batch_id: str,
        samples: Sequence[AcquisitionSample],
    ) -> AcquisitionSimulation:
        materializer = self.batch_materializer
        tracer = self.slot.tracer
        assert materializer is not None and tracer is not None and tracer.resource_id
        batch = simulation.batches[batch_id]
        if batch.input_directory is not None:
            return simulation
        completed_sample_ids = None
        if self.platform_batch_trigger:
            completed_sample_ids = set(simulation.completed_sample_ids)
            if not completed_sample_ids.issuperset(batch.sample_ids):
                raise AcquisitionPaused("Platform Tracer batch has unconfirmed samples")
        recovered = set(batch.sample_ids).intersection(
            simulation.recovered_labeled_error_sample_ids
        )
        if recovered:
            materializer.verify_completion_statuses(
                tracer_resource_id=tracer.resource_id,
                batch_index=batch.index,
                expected={
                    _platform_task_id(simulation.simulation_id, sample): (
                        "ERROR" if sample.sample_id in recovered else "OK"
                    )
                    for sample in samples
                    if sample.sample_id in batch.sample_ids
                },
            )
        rows = materializer.rows(
            tracer_resource_id=tracer.resource_id,
            simulation_id=simulation.simulation_id,
            batch=batch,
            samples=samples,
            completed_sample_ids=completed_sample_ids,
            fixed_validation=simulation.source.input_format == "labeled_jsonl"
            or self.platform_batch_trigger
            and fixed_batch_validation(self.published),
            provided_labels=simulation.source.input_format == "labeled_jsonl",
        )
        if not batch.claimed:
            if self.batch_control is not None:
                self.batch_control.claim(
                    BatchReceipt(
                        batch_id=batch_id,
                        batch_index=batch.index,
                        tracer_resource_id=tracer.resource_id,
                        release_id=self.published.release_id,
                        created_at=simulation.created_at,
                    )
                )
            elif simulation.source.input_format == "labeled_jsonl":
                raise AcquisitionPaused("Tracer batch ownership is unavailable")
            if not self.platform_batch_trigger and not self.transport.claim_batch(
                endpoint=tracer.endpoint or "",
                admin_key=self.tracer_admin_secret,
                batch_index=batch.index,
            ):
                raise AcquisitionPaused("Tracer batch is already claimed elsewhere")
            batch = batch.model_copy(update={"claimed": True})
            simulation = self._save_batch(simulation, batch_id, batch)
        conversation_id = canonical_uuid(
            self.project.project.conversation_id, kind="conversation"
        ).replace("-", "")
        simulation_id = canonical_uuid(simulation.simulation_id, kind="simulation")
        directory = (
            f"/workspace/.pyromind-agent/{conversation_id}"
            f"/tracer-batches/{simulation_id}/{batch.index}"
        )
        if simulation.source.image_layout == "pcb_report_directory":
            materializer.write_pcb_report_batch(
                directory=directory, image_root=simulation.source.image_root, rows=rows
            )
        else:
            materializer.write(directory=directory, rows=rows)
        return self._save_batch(
            simulation,
            batch_id,
            batch.model_copy(update={"input_directory": directory}),
        )

    def _save_batch(
        self, simulation: AcquisitionSimulation, batch_id: str, batch: AcquisitionBatch
    ) -> AcquisitionSimulation:
        return self.store.save(
            simulation.model_copy(
                update={
                    "batches": {**simulation.batches, batch_id: batch},
                    "updated_at": _utc_now(),
                }
            )
        )

    def _platform_inputs(self) -> tuple[str, dict[str, str]]:
        return platform_run_inputs(self.published, self.slot)

    def _ready_batch(
        self, simulation: AcquisitionSimulation, batch_id: str
    ) -> ReadyBatch:
        tracer = self.slot.tracer
        assert tracer is not None and tracer.resource_id
        ready = _ready_batch(
            simulation=simulation,
            tracer_resource_id=tracer.resource_id,
            batch_id=batch_id,
            batch_index=_batch_index(batch_id),
        )
        if self.batch_materializer is None:
            return ready
        batch = simulation.batches[batch_id]
        assert batch.input_directory is not None
        source_name, inputs = self._platform_inputs()
        source_path = batch_input_path(
            self.published,
            source_name,
            batch.input_directory,
            labeled_jsonl=simulation.source.input_format == "labeled_jsonl"
            and simulation.source.image_layout is None,
        )
        return ready.model_copy(
            update={
                "inputs": {
                    **inputs,
                    **ready.inputs,
                    source_name: source_path,
                }
            }
        )

    def _dispatch(
        self,
        simulation: AcquisitionSimulation,
        *,
        ready_batches: Sequence[ReadyBatch],
    ) -> AcquisitionSimulation:
        tracer = self.slot.tracer
        assert tracer is not None
        assert tracer.resource_id
        started = self.scheduler.dispatch_ready_batches(
            project=self.project,
            published=self.published,
            source=StaticReadyBatchSource(ready_batches),
            tracer_resource_id=tracer.resource_id,
        )
        run_ids = [*simulation.graph_run_ids]
        for batch in ready_batches:
            existing = self.graph_run_store.find_by_batch_key(
                project_id=self.project.project.project_id,
                tracer_resource_id=batch.tracer_resource_id,
                batch_id=batch.batch_id,
            )
            if existing is None:
                continue
            if existing.training_strategy != simulation.training_strategy:
                raise AcquisitionPaused("本批次已按另一种训练策略启动。")
            if existing.run_id not in run_ids:
                run_ids.append(existing.run_id)
        for run in started:
            if run.run_id not in run_ids:
                run_ids.append(run.run_id)
        return self.store.save(
            simulation.model_copy(
                update={
                    "status": "graph_started" if run_ids else "waiting_batch",
                    "graph_run_ids": run_ids,
                    "updated_at": _utc_now(),
                }
            )
        )

    def _wait_for_dispatches(
        self,
        simulation: AcquisitionSimulation,
    ) -> AcquisitionSimulation:
        tracer = self.slot.tracer
        assert tracer is not None
        assert tracer.resource_id
        current = simulation
        batches = [
            self._ready_batch(current, batch_id) for batch_id in current.batch_ids
        ]
        deadline = time.monotonic() + self.dispatch_timeout_seconds
        while True:
            current = self._dispatch(current, ready_batches=batches)
            if len(current.graph_run_ids) >= len(current.batch_ids):
                return current
            if time.monotonic() >= deadline:
                raise AcquisitionPaused(
                    "Acquisition batches are ready but GraphRun dispatch is blocked"
                )
            active = self.graph_run_store.active(self.project.project.project_id)
            if active is not None and active.status != "paused":
                self.scheduler.recover(project=self.project, run_id=active.run_id)
            self.sleep(self.poll_seconds)

    def _pause(
        self,
        simulation: AcquisitionSimulation,
        error: str,
    ) -> AcquisitionSimulation:
        return self.store.save(
            simulation.model_copy(
                update={
                    "status": "paused",
                    "error": error[:4000],
                    "updated_at": _utc_now(),
                }
            )
        )

    def _pause_latest(
        self, simulation: AcquisitionSimulation, error: str
    ) -> AcquisitionSimulation:
        latest = self.store.load(
            project_id=simulation.project_id, simulation_id=simulation.simulation_id
        )
        return self._pause(latest, error)


class StaticReadyBatchSource:
    def __init__(self, batches: Sequence[ReadyBatch]) -> None:
        self.batches = list(batches)

    def list_ready_batches(
        self,
        *,
        project_id: str,
        tracer_resource_id: str,
    ) -> list[ReadyBatch]:
        del project_id
        return [
            batch
            for batch in self.batches
            if batch.tracer_resource_id == tracer_resource_id
        ]


def _sample_from_row(
    *,
    row: Mapping[str, Any],
    split: AcquisitionSplit,
    source: AcquisitionSource,
    location: str,
    dataset_labels: bool = False,
) -> AcquisitionSample:
    sample_id = str(row.get("id") or "").strip()
    user_prompt = str(row.get("user_prompt") or row.get("prompt") or "").strip()
    default_system = (
        "You are a helpful assistant."
        if source.input_format == "labeled_jsonl"
        else "You are a careful visual inspection assistant."
    )
    system_prompt = str(row.get("system_prompt") or default_system).strip()
    raw_gt = row.get("gt", row.get("ground_truth"))
    if not sample_id:
        raise AcquisitionRuntimeError(f"Acquisition sample has no id at {location}")
    if not user_prompt:
        raise AcquisitionRuntimeError(f"Acquisition sample has no prompt at {location}")
    if not dataset_labels and (raw_gt is None or not str(raw_gt).strip()):
        raise AcquisitionRuntimeError(
            f"Acquisition sample has no ground truth at {location}"
        )
    image_values = row.get("images")
    if image_values is None:
        image_values = []
    if not isinstance(image_values, list):
        raise AcquisitionRuntimeError(
            f"Acquisition sample images must be a list at {location}"
        )
    images = [
        _image_storage_path(str(value), image_root=source.image_root)
        for value in image_values
        if str(value).strip()
    ]
    if not images and source.input_format != "labeled_jsonl":
        raise AcquisitionRuntimeError(f"Acquisition sample has no images at {location}")
    ground_truth = None
    if not dataset_labels:
        ground_truth = (
            raw_gt
            if isinstance(raw_gt, str)
            else json.dumps(raw_gt, ensure_ascii=False)
        )
    hashes = row.get("image_sha256", []) if dataset_labels else []
    if not isinstance(hashes, list) or (
        hashes
        and (
            len(hashes) != len(images)
            or not all(
                isinstance(h, str) and re.fullmatch(r"[0-9a-f]{64}", h) for h in hashes
            )
        )
    ):
        raise AcquisitionRuntimeError(f"Invalid image fingerprints at {location}")
    return AcquisitionSample(
        sample_id=sample_id,
        split=split,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        images=images,
        ground_truth=ground_truth,
        image_sha256=hashes,
        record=dict(row) if source.input_format == "labeled_jsonl" else {},
    )


def direct_train_node(
    published: PublishedGraph, *, source_path: str | None = None
) -> ProjectNode | None:
    train = next(
        (
            node
            for node in published.nodes
            if node.type == "train" and "direct_train_fields" in node.config
        ),
        None,
    )
    if train is not None and source_path is not None:
        validation = train.inputs.get("validation_dataset")
        if not source_path.lower().endswith(".jsonl"):
            raise AcquisitionPaused("直连训练需要带标签的 JSONL 文件。")
        if source_path == train.config.get("direct_validation_dataset") or (
            validation is not None and source_path == validation.binding.value
        ):
            raise AcquisitionPaused("不能将固定验证集用作训练批次。")
    return train


def batch_input_path(
    published: PublishedGraph,
    source_name: str,
    directory: str,
    *,
    labeled_jsonl: bool = False,
) -> str:
    if direct_train_node(published) is not None:
        return str(PurePosixPath(directory) / "train.jsonl")
    if labeled_jsonl:
        dataset = next(node for node in published.nodes if node.type == "dataset")
        defaults = dataset.config.get("runtime_input_defaults")
        default = defaults.get(source_name) if isinstance(defaults, dict) else None
        if isinstance(default, str) and default.lower().endswith(".jsonl"):
            return str(PurePosixPath(directory) / "train.jsonl")
    return directory


def dataset_labels_batch(published: PublishedGraph) -> bool:
    dataset = next((node for node in published.nodes if node.type == "dataset"), None)
    return dataset is not None and dataset.config.get("batch_label_source") == "dataset"


def fixed_batch_validation(published: PublishedGraph) -> bool:
    if direct_train_node(published) is not None:
        return True
    dataset = next((node for node in published.nodes if node.type == "dataset"), None)
    return dataset is not None and dataset.config.get("batch_validation_source") in (
        "fixed",
        "none",
    )


def platform_run_inputs(
    published: PublishedGraph, slot: RuntimeSlot | None
) -> tuple[str, dict[str, str]]:
    dataset = next((node for node in published.nodes if node.type == "dataset"), None)
    if dataset is not None and "dataset_runtime" in dataset.config:
        port = dataset.inputs.get("source_batch")
    elif dataset is None and (train := direct_train_node(published)) is not None:
        port = train.inputs.get("train_dataset")
    else:
        raise AcquisitionPaused(
            "The active release needs a platform Dataset workflow or direct Train input"
        )
    if port is None or port.binding.kind != "run_input" or not port.binding.name:
        raise AcquisitionPaused("The source batch must bind to a run input")
    inputs: dict[str, str] = {}
    defaults: dict[str, str] = {}
    for node in published.nodes:
        declared = node.config.get("runtime_input_defaults")
        if isinstance(declared, dict):
            defaults.update(
                {
                    name: value
                    for name, value in declared.items()
                    if isinstance(value, str)
                }
            )
    serving = slot.serving_inference if slot is not None else None
    frozen_models: set[str] | None = None
    for node in published.nodes:
        for name, input_port in node.inputs.items():
            binding = input_port.binding
            if (
                binding.kind != "run_input"
                or binding.name is None
                or binding.name == port.binding.name
            ):
                continue
            value = defaults.get(binding.name)
            if not value and name == "base_model":
                if frozen_models is None:
                    frozen_models = {
                        model
                        for node in published.nodes
                        if node.type in {"train", "evaluator"}
                        for model in _workflow_base_models(node)
                    }
                if len(frozen_models) > 1:
                    raise AcquisitionPaused(
                        "Release Train and Eval bind different base models"
                    )
                value = next(
                    iter(frozen_models), serving.model_uri if serving else None
                )
            if value:
                inputs[binding.name] = value
            elif input_port.required:
                raise AcquisitionPaused(
                    f"Missing runtime input default: {binding.name}"
                )
    return port.binding.name, inputs


def _workflow_base_models(node: ProjectNode) -> set[str]:
    config = node.config.get(node.executor)
    if not isinstance(config, dict):
        config = node.config
    workflow = config.get("workflow")
    bindings = config.get("workflow_bindings")
    if not isinstance(workflow, dict) or not isinstance(bindings, dict):
        return set()
    models: set[str] = set()
    for path, port in bindings.items():
        if port != "base_model" or not isinstance(path, str):
            continue
        try:
            model = get_json_path(workflow, path)
        except (IndexError, KeyError, TypeError, ValueError) as exc:
            raise AcquisitionPaused("Release base model binding is invalid") from exc
        if isinstance(model, str) and model.startswith(("/workspace/", "storage://")):
            models.add(model)
    return models


def _messages(
    *,
    sample: AcquisitionSample,
    reader: AcquisitionStorageReader,
) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = [{"type": "text", "text": sample.user_prompt}]
    for index, path in enumerate(sample.images):
        try:
            payload = reader.read(path)
        except Exception as exc:
            raise AcquisitionRuntimeError(
                f"Could not read acquisition image: {path}"
            ) from exc
        if (
            sample.image_sha256
            and hashlib.sha256(payload).hexdigest() != sample.image_sha256[index]
        ):
            raise AcquisitionRuntimeError(
                f"Acquisition image changed since selection: {path}"
            )
        mime_type = mimetypes.guess_type(path)[0] or "image/jpeg"
        encoded = base64.b64encode(payload).decode("ascii")
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:{mime_type};base64,{encoded}"},
            }
        )
    return [
        {"role": "system", "content": sample.system_prompt},
        {"role": "user", "content": content},
    ]


def _assistant_text(response: Mapping[str, Any]) -> str:
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    first = choices[0]
    if not isinstance(first, dict):
        return ""
    message = first.get("message")
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(item.get("text") or "")
            for item in content
            if isinstance(item, dict) and item.get("type") == "text"
        )
    return ""


def _supervision_value(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError:
        return text.strip()


def _extract_json_result(text: str) -> dict[str, Any] | None:
    decoder = json.JSONDecoder()
    candidates: list[dict[str, Any]] = []
    index = 0
    while index < len(text):
        start = text.find("{", index)
        if start < 0:
            break
        try:
            value, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            index = start + 1
            continue
        if (
            isinstance(value, dict)
            and "result" in value
            and ("reason" in value or "category" in value)
        ):
            candidates.append(value)
        index = end
    return candidates[-1] if candidates else None


def _result_category(value: dict[str, Any]) -> str:
    if value.get("result") in ("真点", "假点") and "category" in value:
        return str(value["category"]).strip()
    return str(value.get("reason") or value.get("category") or "").strip()


def _score_prediction(
    expected: dict[str, Any] | None,
    prediction: dict[str, Any] | None,
) -> float:
    if expected is None or prediction is None:
        return 0.0
    if (
        str(expected.get("result", "")).strip()
        != str(prediction.get("result", "")).strip()
    ):
        return 0.0
    if _result_category(expected) != _result_category(prediction):
        return 0.0
    return 1.0


def _storage_path(uri: str) -> str:
    if uri.startswith("storage://"):
        uri = uri.removeprefix("storage://")
    if "://" in uri:
        raise AcquisitionRuntimeError(f"Unsupported acquisition URI: {uri}")
    return to_storage_api_path(f"/{uri.lstrip('/')}").lstrip("/")


def _image_storage_path(value: str, *, image_root: str) -> str:
    if value.startswith("storage://"):
        return _storage_path(value)
    path = PurePosixPath(value)
    if path.is_absolute():
        return _storage_path(str(path))
    return _storage_path(str(PurePosixPath(_storage_path(image_root)) / path))


def _task_id(simulation_id: str, sample_id: str) -> str:
    digest = hashlib.sha256(f"{simulation_id}:{sample_id}".encode()).hexdigest()
    return f"echomind-{digest}"


def _platform_task_id(simulation_id: str, sample: AcquisitionSample) -> str:
    # A legacy span may lack GT, so a resumed round must use the original source row.
    return _task_id(simulation_id, sample.model_dump_json())


def _labeled_completion_statuses(
    simulation: AcquisitionSimulation,
    samples: Sequence[AcquisitionSample],
    sample_ids: set[str],
    buffered: Sequence[str],
) -> dict[str, str]:
    errors = {*simulation.recovered_labeled_error_sample_ids, *buffered}
    expected = {
        _platform_task_id(simulation.simulation_id, sample): (
            "ERROR" if sample.sample_id in errors else "OK"
        )
        for sample in samples
        if sample.sample_id in sample_ids
        and sample.ground_truth
        and (sample.sample_id not in errors or sample.record.get("confirmed") is True)
    }
    if len(expected) != len(sample_ids):
        raise AcquisitionPaused("The Tracer attempts do not match the confirmed source")
    return expected


def _batch_id(index: int) -> str:
    return f"batch-{index:08d}"


def _batch_index(batch_id: str) -> int:
    return int(batch_id.removeprefix("batch-"))


def _ready_batch(
    *,
    simulation: AcquisitionSimulation,
    tracer_resource_id: str,
    batch_id: str,
    batch_index: int,
) -> ReadyBatch:
    return ReadyBatch(
        tracer_resource_id=tracer_resource_id,
        batch_id=batch_id,
        training_strategy=simulation.training_strategy,
        inputs={
            "tracer_batch": {
                "batch_id": batch_id,
                "batch_index": batch_index,
                "resource_id": tracer_resource_id,
                "uri": f"tracer://{tracer_resource_id}/batches/{batch_index}",
                "simulation_id": simulation.simulation_id,
            }
        },
    )


def _utc_now() -> datetime:
    return datetime.now(UTC)
