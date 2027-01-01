"""Register approved plan outputs and freeze a report for their execution."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import PurePosixPath

from pydantic import JsonValue

from pyromind_runtime.application.project_observations import (
    baseline_evaluation_metrics,
    dataset_report_checks,
    dataset_report_files,
    fill_dataset_file_statistics,
    with_dataset_output_files,
)
from pyromind_runtime.application.stage_analysis import (
    artifact_belongs_to_execution,
    report_metrics,
)
from pyromind_runtime.application.versions import Versions, snapshot_result
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.experiment_execution import ExperimentExecutionView
from pyromind_runtime.domain.experiment_plans import ExperimentTask
from pyromind_runtime.domain.observations import ObservationDatasetFile
from pyromind_runtime.domain.stage_analysis import ReportIssue
from pyromind_runtime.domain.storage_paths import (
    StoragePathError,
    from_storage_api_path,
    normalize_workspace_path,
    to_storage_api_path,
)
from pyromind_runtime.domain.versions import (
    ArtifactKind,
    ArtifactVersion,
    SaveVersion,
    SnapshotSource,
    VersionParent,
    canonical,
    check_persistable,
    fingerprint,
)
from pyromind_runtime.ports.observability import stage_step
from pyromind_runtime.ports.storage import (
    BoundedStorageReader,
    EvaluationStorage,
    EvaluationStorageTooLargeError,
)


DELIVERY_STAGE_KINDS = frozenset({"init", "dataset", "train", "eval"})
DATASET_REPORT_FORMAT_VERSION = 2
MERGED_DATASET_OUTPUTS = {"train_messages": "train", "val_messages": "val"}
REBUILT_REPORT = "report:rebuild"


class InvalidPlanDelivery(ValueError):
    def __init__(self, code: str, field: str | None = None) -> None:
        super().__init__(code)
        self.code = code
        self.field = field


def is_superseded_output(path: str, failed_output_dirs: tuple[str, ...]) -> bool:
    if not failed_output_dirs or not path.startswith("/"):
        return False
    try:
        normalized = PurePosixPath(to_storage_api_path(path))
        return any(
            normalized.is_relative_to(to_storage_api_path(directory))
            for directory in failed_output_dirs
        )
    except StoragePathError:
        return True


def delivery_key(run: ExperimentExecutionView, name: str) -> str:
    return "plan-delivery:" + fingerprint([run.plan_sequence, run.run_id, name])


def delivery_version_key(run: ExperimentExecutionView, name: str) -> str:
    if run.delivery_command_id is not None:
        return delivery_key(run, fingerprint([run.delivery_command_id, name]))
    if (run.stage_snapshot or {}).get("kind") == "dataset" and run.report_evidence_key:
        return delivery_key(run, fingerprint([run.report_evidence_key, name]))
    return delivery_key(run, name)


def delivery_report(
    run: ExperimentExecutionView,
    row: Mapping,
    artifacts: tuple[ArtifactVersion, ...],
    producers: Mapping[str, str | None],
    *,
    declared_report: bool = False,
    published_only: bool = False,
) -> ArtifactVersion | None:
    selected = row.get("report_version_id")
    eligible = [
        item
        for item in artifacts
        if item.state == "ready"
        and item.kind in {"report", "evaluation"}
        and artifact_belongs_to_execution(item, run, producers)
    ]
    by_key = {item.registration_key: item for item in eligible}
    pinned = next(
        (item for item in eligible if item.id in run.registered_report_ids), None
    )
    if published_only:
        return pinned
    registered = by_key.get(delivery_version_key(run, "report"))
    legacy = by_key.get(delivery_key(run, "report"))
    evidence_scoped = (
        run.delivery_command_id is None
        and (run.stage_snapshot or {}).get("kind") == "dataset"
        and run.report_evidence_key is not None
    )
    if (
        registered is None
        and evidence_scoped
        and pinned is not None
        and legacy == pinned
    ):
        registered = pinned
    if registered is None and not evidence_scoped and legacy is not None:
        if not run.delivery_requests or any(
            item.get("artifact_id") == legacy.id for item in run.artifacts
        ):
            registered = legacy
    if declared_report:
        return registered
    rebuilt = by_key.get(delivery_key(run, REBUILT_REPORT))
    return rebuilt or next(
        (item for item in eligible if item.id == selected), registered
    )


def finish_reserved_plan_report(
    versions: Versions,
    run: ExperimentExecutionView,
    artifacts: tuple[ArtifactVersion, ...],
    context: RequestContext,
) -> ArtifactVersion | None:
    key = delivery_version_key(run, "report")
    previous = next((item for item in artifacts if item.registration_key == key), None)
    return versions.finish(previous, context) if previous is not None else None


def registered_plan_report_outputs(
    report: ArtifactVersion, name: str, artifacts: tuple[ArtifactVersion, ...]
) -> dict[str, str]:
    by_id = {item.id: item for item in artifacts}
    outputs = {
        parent.relation: from_storage_api_path(path)
        for parent in report.manifest.parents
        if (source := by_id.get(parent.version_id)) is not None
        and (path := source.manifest.source.storage_ref) is not None
    }
    if report.manifest.storage_ref:
        outputs.setdefault(name, from_storage_api_path(report.manifest.storage_ref))
    return outputs


def _model_only_metrics(counters: Mapping) -> list[dict]:
    """Describe logged values separately from step counts and Eval scores."""
    metrics = []
    state = counters.get("trainer_state") or {}
    for key in ("global_step", "max_steps", "epoch", "save_steps", "train_batch_size"):
        if key in state:
            metrics.append(
                dict(
                    label=key,
                    value=state[key],
                    unit="number" if key == "epoch" else "count",
                )
            )
    logs = counters.get("training_log_summary") or {}
    for key in (
        "loss",
        "grad_norm",
        "reward",
        "reward_std",
        "train_runtime",
        "step_time",
    ):
        if entry := logs.get(key):
            metrics.append(
                dict(label=f"{key}_logged_mean", value=entry["mean"], unit="number")
            )
            metrics.append(
                dict(label=f"{key}_log_count", value=entry["count"], unit="count")
            )
    return metrics


def register_plan_delivery(
    versions: Versions,
    storage: EvaluationStorage,
    task: ExperimentTask,
    run: ExperimentExecutionView,
    row: Mapping,
    scope: str,
    context: RequestContext,
    *,
    platform_output_dirs: tuple[str, ...] = (),
    failed_output_dirs: tuple[str, ...] = (),
    training_counters: JsonObject | None = None,
) -> ArtifactVersion:
    with stage_step(
        "delivery.registration_index", parent="delivery.register_artifacts"
    ):
        project = versions.project(scope, context)
        assert project is not None
        artifacts = tuple(versions.store.list_versions(project.id))
        producers = {
            item.id: item.source.task_id
            for item in versions.store.list_runs(project.id)
        }
    report_output = task.report_output
    if report := delivery_report(
        run, row, artifacts, producers, declared_report=report_output is not None
    ):
        return report

    if previous := finish_reserved_plan_report(versions, run, artifacts, context):
        return previous

    outputs = row.get("verified_outputs")
    if not task.outputs or not isinstance(outputs, dict):
        raise InvalidPlanDelivery("missing_output")
    owned = {
        item.id: item
        for item in artifacts
        if item.state in {"ready", "reference_only"}
        and artifact_belongs_to_execution(item, run, producers)
    }
    paths: dict[str, str] = {}
    replacements: dict[str, ArtifactVersion] = {}
    for output in task.outputs:
        value = outputs.get(output.name)
        if not isinstance(value, str) or not value:
            raise InvalidPlanDelivery(
                "missing_output", f"verified_outputs.{output.name}"[:240]
            )
        if value in owned:
            artifact = owned[value]
            replacements[output.name] = artifact
            value = (
                artifact.manifest.source.storage_ref or artifact.manifest.storage_ref
            )
        if not isinstance(value, str):
            raise InvalidPlanDelivery("invalid_output")
        try:
            paths[output.name] = (
                to_storage_api_path(value)
                if output.name in replacements
                else to_storage_api_path(normalize_workspace_path(value))
            )
        except ValueError as exc:
            raise InvalidPlanDelivery("invalid_output") from exc

    stage = (run.stage_snapshot or {}).get("kind")
    kinds: dict[str, ArtifactKind] = {
        output.name: output.kind for output in task.outputs if output.kind is not None
    }
    with stage_step(
        "delivery.registration_validation", parent="delivery.register_artifacts"
    ):
        document = validate_plan_report(
            storage,
            task,
            run,
            paths,
            referenced_outputs=frozenset(replacements),
            platform_output_dirs=platform_output_dirs,
            failed_output_dirs=failed_output_dirs,
            require_schema_version=report_output is not None,
            freeze_attribution=True,
        )
        # In a model-only task no report agent is invoked. Preserve explicit
        # reports and legacy values. Only annotate the verified model itself.
        if (
            training_counters
            and not report_output
            and stage == "train"
            and run.state == "succeeded"
            and run.platform_task_id
            and training_counters.get("platform_task_id") == run.platform_task_id
            and kinds == {"final_model": "model"}
            and set(paths) == {"final_model"}
            and run.execution_outputs.get("final_model")
            == f"/workspace{paths['final_model']}"
            and document == {"metrics": []}
        ):
            document = _report_document(
                {"metrics": _model_only_metrics(training_counters)},
                stage,
                paths,
                strict=True,
            )

    binding: JsonObject = {"plan_execution": [run.plan_sequence, run.run_id]}
    if (
        run.delivery_command_id is None
        and (run.stage_snapshot or {}).get("kind") == "dataset"
        and run.report_evidence_key
    ):
        binding["report_evidence_key"] = run.report_evidence_key
    parents = []
    with stage_step(
        "delivery.registration_references", parent="delivery.register_artifacts"
    ):
        for name, path in paths.items():
            prior = replacements.get(name) or next(
                (
                    item
                    for item in owned.values()
                    if item.manifest.source.storage_ref in (path, f"/workspace{path}")
                ),
                None,
            )
            if prior is None:
                prior = versions.save(
                    project,
                    delivery_version_key(run, f"output:{name}"),
                    SaveVersion(
                        kind=kinds.get(name) or _output_kind(stage, name),
                        logical_key=f"{task.id}/{name}",
                        source=SnapshotSource(storage_ref=path, reference_only=True),
                        summary=binding,
                        output_role=name,
                    ),
                    context,
                )
            parents.append(VersionParent(version_id=prior.id, relation=name))
    with stage_step(
        "delivery.registration_report", parent="delivery.register_artifacts"
    ):
        return versions.save(
            project,
            delivery_version_key(run, "report"),
            SaveVersion(
                kind="report",
                logical_key=f"{task.id}/delivery-report",
                source=SnapshotSource(text=canonical(document), filename="report.json"),
                parents=parents,
                summary=binding,
            ),
            context,
        )


def validate_plan_report(
    storage: EvaluationStorage,
    task: ExperimentTask,
    run: ExperimentExecutionView,
    paths: dict[str, str],
    *,
    referenced_outputs: frozenset[str] = frozenset(),
    platform_output_dirs: tuple[str, ...] = (),
    failed_output_dirs: tuple[str, ...] = (),
    require_schema_version: bool = False,
    freeze_attribution: bool = False,
    draft_report: dict | None = None,
    list_directory: Callable[[str], set[str]] | None = None,
) -> JsonObject:
    stage = (run.stage_snapshot or {}).get("kind")
    report_output = task.report_output
    kinds: dict[str, ArtifactKind] = {
        output.name: output.kind for output in task.outputs if output.kind is not None
    }
    report_path = paths[report_output.name] if report_output else None
    host_bound_report = bool(report_output and report_output.name in referenced_outputs)
    if report_path and not host_bound_report:
        for directory in platform_output_dirs:
            try:
                bound = to_storage_api_path(directory)
            except ValueError:
                continue
            if bound != "/" and PurePosixPath(report_path).is_relative_to(bound):
                host_bound_report = True
                break
    bound_tasks = set(run.platform_task_ids)
    if run.platform_task_id:
        bound_tasks.add(run.platform_task_id)
    strict_source = (
        require_schema_version or run.delivery_command_id is not None
    ) and (not host_bound_report or len(bound_tasks) > 1)
    document = _read_report(
        storage,
        stage,
        paths,
        report_name=report_output.name if report_output else None,
        draft_report=draft_report,
        typed_outputs=kinds,
        platform_task_id=run.platform_task_id,
        platform_task_ids=run.platform_task_ids,
        require_platform_source=strict_source,
        allow_narrative=stage == "init" and task.kind == "analysis",
        freeze_attribution=freeze_attribution,
        require_schema_version=require_schema_version
        or run.delivery_command_id is not None,
    )
    check_paths = {
        path
        for name, path in paths.items()
        if name not in referenced_outputs
        and not (
            draft_report is not None and report_output and name == report_output.name
        )
    }
    dataset_files = dataset_report_files(document) if stage == "dataset" else []
    check_paths.update(to_storage_api_path(file.path) for file in dataset_files)
    if any(
        is_superseded_output(path, failed_output_dirs)
        for path in check_paths.union(paths.values())
    ):
        raise InvalidPlanDelivery("invalid_output", "superseded_platform_output")
    directories: dict[str, list[PurePosixPath]] = {}
    for path in sorted(check_paths):
        candidate = PurePosixPath(path)
        directories.setdefault(str(candidate.parent), []).append(candidate)

    def check_directory(entry: tuple[str, list[PurePosixPath]]) -> None:
        parent, paths_in_directory = entry
        names = (list_directory or storage.list)(parent)
        for candidate in paths_in_directory:
            if candidate.name not in names:
                raise InvalidPlanDelivery("missing_output", str(candidate)[:240])

    # Tool submission supplies its own request accounting callback. Official
    # registration can verify independent directories together.
    if list_directory is None and len(directories) > 1:
        with ThreadPoolExecutor(max_workers=min(len(directories), 4)) as pool:
            for _ in pool.map(check_directory, directories.items()):
                pass
    else:
        for entry in directories.items():
            check_directory(entry)
    if stage == "dataset":
        dataset_outputs = {
            name: path for name, path in paths.items() if kinds.get(name) == "dataset"
        }
        if dataset_outputs:
            dataset_files = with_dataset_output_files(dataset_files, dataset_outputs)
            if draft_report is None and isinstance(storage, BoundedStorageReader):
                dataset_files = fill_dataset_file_statistics(
                    dataset_files, set(dataset_outputs.values()), storage.read_bounded
                )
            document["files"] = [file.model_dump(mode="json") for file in dataset_files]
    return document


def rebuild_legacy_report(
    versions: Versions,
    storage: EvaluationStorage,
    tasks: Mapping[str, ExperimentTask],
    runs: tuple[ExperimentExecutionView, ...],
    report_id: str,
    scope: str,
    context: RequestContext,
) -> tuple[ExperimentExecutionView, ArtifactVersion]:
    project = versions.project(scope, context, create=False)
    if project is None:
        raise FileNotFoundError("No project versions")
    artifacts = {item.id: item for item in versions.store.list_versions(project.id)}
    previous = artifacts.get(report_id)
    if previous is None or previous.state != "ready" or previous.kind != "report":
        raise FileNotFoundError("No registered report")
    run = next(
        (
            item
            for item in runs
            if previous.registration_key == delivery_key(item, "report")
            and artifact_belongs_to_execution(previous, item, {})
        ),
        None,
    )
    task = tasks.get(run.task_id) if run is not None else None
    if run is None or task is None or task.report_output is not None:
        raise InvalidPlanDelivery("invalid_output")
    key = delivery_key(run, REBUILT_REPORT)
    rebuilt = next(
        (item for item in artifacts.values() if item.registration_key == key), None
    )
    if rebuilt is not None:
        return run, versions.finish(rebuilt, context)
    if not any(item.get("artifact_id") == report_id for item in run.artifacts):
        raise InvalidPlanDelivery("invalid_output")
    body = json.loads(versions.snapshots.read_text(snapshot_result(previous), context))
    if not isinstance(body, dict) or body.get("metrics") != []:
        raise InvalidPlanDelivery("invalid_report")

    outputs = {}
    names = {output.name for output in task.outputs}
    for parent in previous.manifest.parents:
        source = artifacts.get(parent.version_id)
        if (
            parent.relation not in names
            or source is None
            or source.state not in {"ready", "reference_only"}
            or not artifact_belongs_to_execution(source, run, {})
        ):
            continue
        path = source.manifest.source.storage_ref or source.manifest.storage_ref
        if path:
            outputs[parent.relation] = to_storage_api_path(path)
    document = _read_report(storage, (run.stage_snapshot or {}).get("kind"), outputs)
    if not document["metrics"]:
        raise InvalidPlanDelivery("invalid_report_metrics")
    rebuilt = versions.save(
        project,
        key,
        SaveVersion(
            kind="report",
            logical_key=previous.logical_key,
            source=SnapshotSource(text=canonical(document), filename="report.json"),
            parents=[
                *previous.manifest.parents,
                VersionParent(version_id=report_id, relation="supersedes"),
            ],
            summary=previous.manifest.summary,
        ),
        context,
    )
    return run, rebuilt


def _output_kind(stage: object, name: str) -> ArtifactKind:
    if name.endswith(("report", "metrics")):
        return "evaluation" if stage in ("init", "eval") else "report"
    if stage == "dataset":
        return "dataset"
    if stage == "train" and ("model" in name or "checkpoint" in name):
        return "model"
    return "config"


def _read_report(
    storage: EvaluationStorage,
    stage: object,
    outputs: dict[str, str],
    *,
    report_name: str | None = None,
    draft_report: dict | None = None,
    typed_outputs: Mapping[str, ArtifactKind] | None = None,
    platform_task_id: str | None = None,
    platform_task_ids: tuple[str, ...] = (),
    require_platform_source: bool = False,
    allow_narrative: bool = False,
    freeze_attribution: bool = False,
    require_schema_version: bool = False,
) -> JsonObject:
    if report_name is not None:
        body = (
            draft_report
            if draft_report is not None
            else _read_report_body(storage, outputs[report_name])
        )
        if "schema_version" in body or require_schema_version:
            if (
                type(body.get("schema_version")) is not int
                or body["schema_version"] != 1
            ):
                raise InvalidPlanDelivery("invalid_report", "schema_version")
            task_ids = set(platform_task_ids)
            if platform_task_id:
                task_ids.add(platform_task_id)
            if (
                require_schema_version
                and "source" in body
                and not isinstance(body["source"], dict)
            ):
                raise InvalidPlanDelivery("invalid_report", "source")
            if task_ids or require_schema_version:
                _validate_platform_source(
                    body, task_ids, required=require_platform_source
                )
        elif stage == "init":
            body = _normalize_legacy_init(body, platform_task_id)
        document = _report_document(body, stage, outputs, strict=require_schema_version)
        if body.get("schema_version") == 1:
            document["schema_version"] = 1
        if allow_narrative:
            findings = body.get("findings")
            valid_findings: list[JsonValue] = []
            if isinstance(findings, list):
                valid_findings = [
                    value.strip()
                    for value in findings[:24]
                    if isinstance(value, str) and 0 < len(value.strip()) <= 900
                ]
                document["findings"] = valid_findings
            if (
                require_schema_version
                and "findings" in body
                and (
                    not isinstance(findings, list)
                    or len(findings) != len(valid_findings)
                )
            ):
                raise InvalidPlanDelivery("invalid_report", "findings")
            if not document.get("summary") and not document.get("findings"):
                raise InvalidPlanDelivery("invalid_report", "summary")
            if freeze_attribution:
                try:
                    check_persistable(body)
                    json.dumps(body, allow_nan=False)
                except ValueError as exc:
                    raise InvalidPlanDelivery(
                        "invalid_report", "attribution_report"
                    ) from exc
                document["attribution_report"] = body
                document["attribution_report_filename"] = PurePosixPath(
                    outputs[report_name]
                ).name
            return document
        if stage == "dataset":
            if not (
                document.get("files")
                or document.get("summary")
                or document.get("metrics")
            ):
                raise InvalidPlanDelivery("invalid_report", "files")
        elif not document["metrics"] and (
            document.get("issues") or not document.get("summary")
        ):
            issues = document.get("issues")
            first = issues[0] if isinstance(issues, list) and issues else None
            field = first.get("field") if isinstance(first, dict) else None
            raise InvalidPlanDelivery(
                "invalid_report_metrics", field if isinstance(field, str) else "metrics"
            )
        return document

    untyped_outputs = {
        name: path
        for name, path in outputs.items()
        if name not in (typed_outputs or {})
    }
    candidates = {
        name: path for name, path in untyped_outputs.items() if path.endswith(".json")
    }
    needs_dataset_manifest = stage == "dataset" and any(
        name.endswith("report") for name in untyped_outputs
    )
    legacy_path = next(
        (path for name, path in candidates.items() if name.endswith("report")),
        None,
    ) or next(
        (
            path
            for name, path in candidates.items()
            if name.endswith(("metrics", "result"))
        ),
        None,
    )
    found = None
    legacy_document = None
    for path in dict.fromkeys(candidates.values()):
        try:
            body = _read_report_body(storage, path)
        except InvalidPlanDelivery:
            continue
        document = _report_document(body, stage, outputs, legacy=True)
        if path == legacy_path:
            legacy_document = document
        if document.get("files") or (
            document["metrics"] and not needs_dataset_manifest
        ):
            if found is not None:
                raise InvalidPlanDelivery("ambiguous_report")
            found = document
    if found is None and legacy_path is not None and legacy_document is None:
        raise InvalidPlanDelivery("invalid_report")

    document: JsonObject = found or legacy_document or {"metrics": []}
    if stage == "dataset" and not document.get("files"):
        if needs_dataset_manifest:
            raise InvalidPlanDelivery("invalid_report")
        document["files"] = [
            ObservationDatasetFile(name=name, path=f"/workspace{path}").model_dump(
                mode="json"
            )
            for name, path in _dataset_paths(outputs).items()
        ]
    return document


def _validate_platform_source(
    body: Mapping, expected: set[str], *, required: bool
) -> None:
    declared: set[str] = set()
    source = body.get("source")
    for container in (body, source):
        if not isinstance(container, Mapping):
            continue
        single = container.get("platform_task_id")
        multiple = container.get("platform_task_ids")
        if single is not None and type(single) not in (str, int):
            raise InvalidPlanDelivery("invalid_report", "source.platform_task_id")
        if multiple is not None and (
            not isinstance(multiple, list)
            or any(type(item) not in (str, int) for item in multiple)
        ):
            raise InvalidPlanDelivery("invalid_report", "source.platform_task_ids")
        if single is not None:
            declared.add(str(single))
        if multiple is not None:
            declared.update(str(item) for item in multiple)
    if (declared - expected) or (required and declared != expected):
        field = "platform_task_ids" if len(expected) > 1 else "platform_task_id"
        raise InvalidPlanDelivery("invalid_report", f"source.{field}")


def _read_report_body(storage: EvaluationStorage, path: str) -> dict:
    try:
        data = storage.read(path)
        if len(data) > 48 * 1024:
            raise InvalidPlanDelivery("invalid_report")
        body = json.loads(data)
    except (EvaluationStorageTooLargeError, UnicodeError, json.JSONDecodeError) as exc:
        raise InvalidPlanDelivery("invalid_report") from exc
    if not isinstance(body, dict):
        raise InvalidPlanDelivery("invalid_report")
    return body


def _dataset_paths(outputs: dict[str, str]) -> dict[str, str]:
    return {
        name: path
        for name, path in outputs.items()
        if path.endswith((".jsonl", ".csv", ".parquet"))
    }


def _report_document(
    body: dict,
    stage: object,
    outputs: dict[str, str],
    *,
    legacy: bool = False,
    strict: bool = False,
) -> JsonObject:
    issues: list[ReportIssue] = []
    if strict and "metrics" in body and not isinstance(body["metrics"], list):
        raise InvalidPlanDelivery("invalid_report_metrics", "metrics")
    checks = dataset_report_checks(body) if stage == "dataset" else None
    metrics = report_metrics(
        body, issues=issues, checks=checks, allow_comparisons=stage == "eval"
    )
    if legacy and not metrics and stage in ("init", "eval"):
        metrics = baseline_evaluation_metrics(body)
    document: JsonObject = {
        "metrics": [item.model_dump(mode="json") for item in metrics]
    }
    if isinstance(summary := body.get("summary"), str):
        summary = summary.strip()
        if 0 < len(summary) <= 900:
            document["summary"] = summary
    if strict and "summary" in body and "summary" not in document:
        raise InvalidPlanDelivery("invalid_report", "summary")
    if stage == "dataset":
        if (
            strict
            and "files" in body
            and (not isinstance(body.get("files"), list) or len(body["files"]) > 32)
        ):
            raise InvalidPlanDelivery("invalid_report", "files")
        files = dataset_report_files(body, issues=issues, explicit_only=strict)
        dataset_outputs = _dataset_paths(outputs)
        if not files and not strict:
            files = _merged_dataset_report_files(body, dataset_outputs)
        if not strict and not files and len(dataset_outputs) == 1:
            ((name, path),) = dataset_outputs.items()
            records = body.get("n_train_records")
            if (
                body.get("report_type") == "dataset_preparation"
                and (name == "train" or name.startswith("train_"))
                and type(records) is int
                and records >= 0
            ):
                files = dataset_report_files(
                    {
                        "files": [
                            {
                                "name": name,
                                "path": f"/workspace{path}",
                                "sample_count": records,
                                "distributions": {
                                    "label": body.get("label_distribution"),
                                    "category": body.get("category_distribution"),
                                },
                            }
                        ]
                    }
                )
        document["files"] = [item.model_dump(mode="json") for item in files]
        if (
            strict
            and "checks" in body
            and (
                not isinstance(body["checks"], dict)
                or checks is None
                or len(checks) != len(body["checks"])
            )
        ):
            raise InvalidPlanDelivery("invalid_report", "checks")
    if checks:
        document["checks"] = {name: passed for name, passed in checks.items()}
    if issues:
        if strict:
            field = issues[0].field
            raise InvalidPlanDelivery(
                "invalid_report_metrics"
                if field.startswith("metrics")
                else "invalid_report",
                field,
            )
        document["issues"] = [item.model_dump(mode="json") for item in issues[:32]]
    return document


def _normalize_legacy_init(body: dict, platform_task_id: str | None) -> dict:
    """Convert the saved Init baseline format, with proof of platform ownership."""
    source = body.get("source")
    metrics = body.get("metrics")
    if (
        body.get("report_kind") != "init_baseline"
        or not platform_task_id
        or not isinstance(source, dict)
        or str(source.get("platform_task_id")) != platform_task_id
        or not isinstance(metrics, dict)
        or type(metrics.get("result_accuracy")) not in (int, float)
    ):
        return body
    converted: list[JsonObject] = []

    def add(values: dict, key: str, unit: str, label: str = "") -> None:
        if type(value := values.get(key)) in (int, float):
            converted.append({"label": label or key, "value": value, "unit": unit})

    add(metrics, "result_accuracy", "ratio")
    add(metrics, "macro_f1", "ratio")
    add(metrics, "result_total", "count", "evaluated_samples")
    classes = metrics.get("per_class")
    if isinstance(classes, dict):
        for label in ("pass", "defect", "fail"):
            if isinstance(stats := classes.get(label), dict):
                for key in ("precision", "recall", "f1"):
                    add(stats, key, "ratio", f"{label}_{key}")
    for section, keys, unit in (
        ("boxes", ("box_precision", "box_recall", "box_f1", "box_hit_rate"), "ratio"),
        ("format", ("json_parse_failure_rate", "format_compliance_rate"), "ratio"),
        ("category", ("accuracy_vs_gt_reason", "accuracy_vs_sample_category"), "ratio"),
        ("latency", ("mean_latency_seconds", "p95_latency_seconds"), "seconds"),
        ("confidence", ("mean_when_correct", "mean_when_wrong"), "ratio"),
    ):
        if isinstance(stats := metrics.get(section), dict):
            for key in keys:
                add(stats, key, unit)
    return {**body, "schema_version": 1, "metrics": converted}


def _merged_dataset_report_files(
    body: dict, outputs: dict[str, str]
) -> list[ObservationDatasetFile]:
    directory = body.get("output_dir")
    if (
        not isinstance(directory, str)
        or outputs.keys() != MERGED_DATASET_OUTPUTS.keys()
    ):
        return []
    try:
        output_dir = PurePosixPath(
            to_storage_api_path(normalize_workspace_path(directory))
        )
    except ValueError:
        return []
    if len(set(outputs.values())) != len(outputs):
        return []
    files = []
    for name, split in MERGED_DATASET_OUTPUTS.items():
        path = PurePosixPath(outputs[name])
        records = body.get(f"n_{split}")
        if path.parent != output_dir or type(records) is not int or records < 0:
            return []
        files.append(
            {
                "name": name,
                "path": f"/workspace{path}",
                "sample_count": records,
                "distributions": {"label": body.get(f"{split}_labels")},
            }
        )
    return dataset_report_files({"files": files})
