from __future__ import annotations

import json
import re
from collections.abc import Callable
from copy import deepcopy
from hashlib import sha256
from pathlib import PurePosixPath

from pyromind_agent_server.echomind_consolidation import _validate_credentials
from pyromind_agent_server.echomind_failure_evidence import redact_graph_failure_text
from pyromind_agent_server.echomind_native_evaluation import (
    native_consolidation_evaluations,
    native_evaluation_runtime,
    verify_native_evaluation_script,
    verify_native_reward_inputs,
)
from pyromind_agent_server.echomind_train_backend import (
    _WANDB_KEY_MARKER,
    _WANDB_KEY_PATTERN,
    _reward_builder_configs,
)
from pyromind_agent_server.echomind_train_runtime import (
    TrainRuntimeError,
)
from pyromind_common.platform.llm_config import dataflow_llm_config
from pyromind_common.platform.workflow_replay import replay_runtime_config
from pyromind_common.tools.utils.training_source import (
    WANDB_BUILDER_NODE_TYPES,
)
from pyromind_runtime.application.consolidation_evidence import (
    ConsolidationEvidence,
    ConsolidationEvidenceError,
    ConsolidationStageEvidence,
    consolidation_definition_sha256,
    select_consolidation_evidence,
)
from pyromind_runtime.application.versions import Versions
from pyromind_runtime.domain.content import JsonObject, JsonValue
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.persisted_payload import validate_persisted_payload
from pyromind_runtime.domain.preparation import ProjectView
from pyromind_runtime.domain.sft_reader import archived_sft_input
from pyromind_runtime.domain.storage_paths import (
    StoragePathError,
    from_storage_api_path,
    normalize_workspace_path,
)
from pyromind_runtime.domain.workflow_execution import WorkflowExecutionRequest
from pyromind_runtime.infrastructure.file_product_store import FileProductStore
from pyromind_runtime.ports.storage import (
    EvaluationStorageMissingError,
    EvaluationStorageUnavailableError,
)


_EMPTY_REQUEST = RequestContext(user_id="reference")
_EVALUATION_ASSET_ROLES = {
    "business_scoring",
    "dataset_config",
    "evaluation_config",
    "prediction_evaluation",
    "runtime_script",
    "scoring_script",
}
_SENSITIVE_FIELD = re.compile(
    r"(?:api|access|secret|private|session)key|authorization|cookie|password|"
    r"credential|signature|clientsecret|token$"
)
_CODE_FIELDS = {"command", "script", "environment", "env", "headers"}
_EVAL_FIELDS = {
    "cpu",
    "dataset_config",
    "evaluation_config",
    "inference",
    "input_path",
    "memory",
    "report_spec",
    "runtime_sha256",
}


def _dataset_research_scripts(
    versions: Versions,
    context: RequestContext,
    receipt: WorkflowExecutionRequest,
) -> list[JsonValue]:
    reference = receipt.correlation.execution if receipt.correlation else None
    if reference is None:
        return []
    project = versions.project(receipt.conversation_id, context, create=False)
    if project is None:
        return []
    attempt = [
        reference.plan_sequence,
        f"{reference.project_id}:{reference.task_id}:{reference.attempt}",
    ]
    scripts: dict[str, JsonObject] = {}
    for version in versions.store.list_versions(project.id):
        if (
            version.kind == "code"
            and version.state == "ready"
            and version.manifest.digest
            and version.manifest.summary.get("plan_execution") == attempt
        ):
            scripts[version.logical_key] = {
                "artifact_id": version.id,
                "logical_key": version.logical_key,
                "version": version.version_no,
                "role": version.manifest.output_role,
                "snapshot_digest": version.manifest.digest,
            }
    return list(scripts.values())


def consolidation_references(
    store: FileProductStore,
    evidence: ConsolidationEvidence,
    *,
    approved_project: ProjectView | None = None,
    versions: Versions | None = None,
    request_context: RequestContext | None = None,
    read_asset: Callable[[str], bytes] | None = None,
) -> JsonObject:
    current = select_consolidation_evidence(
        store,
        approved_project=approved_project,
        task_ids=evidence.task_ids,
        direct_train=evidence.dataset is None,
        native_evaluations=native_consolidation_evaluations(
            store.conversation_dir.parent, approved_project
        )
        if evidence.eval.source == "checkpoint_evaluation"
        else (),
    )
    if current != evidence:
        raise ConsolidationEvidenceError("Development execution evidence changed")

    receipts = tuple(store.load_workflow_execution_requests().values())
    train = _workflow_receipt(receipts, evidence.train, evidence.conversation_id)
    if evidence.eval.source == "checkpoint_evaluation":
        eval_reference = consolidation_evaluation_reference(
            versions,
            evidence,
            request_context or _EMPTY_REQUEST,
            store=store,
            read_asset=read_asset,
        )
    elif evidence.eval.source == "workflow_execution_request":
        receipt = _workflow_receipt(receipts, evidence.eval, evidence.conversation_id)
        safe = _frozen_workflow_reference(receipt.workflow)
        eval_reference: JsonObject = {
            "workflow": safe,
            "workflow_path": _source_path(receipt.workflow_path),
        }
    else:
        evaluation = [
            run
            for run in store.load_pipeline_runs().values()
            if run.task_id == evidence.eval.task_id
            and run.submission_status == "submitted"
            and run.conversation_id == evidence.conversation_id
            and run.execution_revision == evidence.eval.revision
            and consolidation_definition_sha256(run.definition)
            == evidence.eval.definition_sha256
        ]
        if len(evaluation) != 1:
            raise ConsolidationEvidenceError("Evaluation execution receipt changed")
        (evaluation_run,) = evaluation
        eval_reference = {
            "definition": _project_fields(evaluation_run.definition, _EVAL_FIELDS),
            "output_dir": from_storage_api_path(evaluation_run.output_dir),
        }

    workflow = _frozen_workflow_reference(train.workflow)
    has_wandb_reference = _has_wandb_credential(train.workflow)
    train_reference: JsonObject = {
        "workflow": workflow,
        "wandb_credential_task_id": train.task_id if has_wandb_reference else None,
    }
    train_input = archived_sft_input(train.workflow)
    if train_input:
        train_reference["development_input"] = {
            **train_input,
            "task_id": evidence.train.task_id,
            "workflow_path": _source_path(train.workflow_path),
            "workflow_sha256": evidence.train.definition_sha256,
        }
    train_reference.update(_declared_runtime(train, read_asset=read_asset))
    if evidence.dataset is None:
        return {"train": train_reference, "eval": eval_reference}
    dataset = _workflow_receipt(receipts, evidence.dataset, evidence.conversation_id)
    dataset_reference: JsonObject = {
        "task_id": dataset.task_id,
        "workflow_path": _source_path(dataset.workflow_path),
        "source_nodes": _dataset_nodes(dataset.workflow),
        "workflow": _frozen_workflow_reference(dataset.workflow),
    }
    if dataset.replay_binding is not None:
        dataset_reference.update(_declared_runtime(dataset, read_asset=read_asset))
    if versions is not None and request_context is not None:
        scripts = _dataset_research_scripts(versions, request_context, dataset)
        if scripts:
            dataset_reference["research_scripts"] = scripts
    return {
        "dataset": dataset_reference,
        "train": train_reference,
        "eval": eval_reference,
    }


def _declared_runtime(
    receipt: WorkflowExecutionRequest,
    *,
    read_asset: Callable[[str], bytes] | None,
) -> JsonObject:
    binding = receipt.replay_binding
    if binding is None:
        return _binding_required()
    try:
        runtime = replay_runtime_config(receipt.workflow, binding)
        llm_config = (
            dataflow_llm_config(receipt.workflow)
            if receipt.dataset_recipe is not None
            and receipt.dataset_recipe.uses_labeling_gateway
            else None
        )
        for path in binding.assets:
            if normalize_workspace_path(path) != path:
                raise ValueError("Frozen asset paths must be canonical Storage paths.")
    except ValueError as exc:
        return {
            "runtime_blocker_code": "workflow_binding_invalid",
            "runtime_blocker": _safe_text(str(exc)),
            "standard_sdk": True,
        }
    has_wandb = _has_wandb_credential(receipt.workflow)
    if has_wandb:
        runtime["wandb_credential_task_id"] = receipt.task_id
    reward_manifests = {
        str(PurePosixPath(config["entry"].rsplit(":", 1)[0]).with_name("manifest.json"))
        for config in _reward_builder_configs(receipt.workflow).values()
    }
    code_manifests: set[str] = set()
    if (
        receipt.dataset_recipe is not None
        and receipt.dataset_recipe.uses_labeling_gateway
    ):
        if llm_config is None or llm_config.get("source") != "TokenPlan":
            runtime["dataflow_credential_task_id"] = receipt.task_id
    assets: JsonObject = {}
    for path, digest in binding.assets.items():
        assets[path] = {"path": path, "sha256": digest}
    for path, digest in binding.assets.items():
        try:
            if read_asset is None:
                raise EvaluationStorageUnavailableError("Asset reader is unavailable")
            content = read_asset(path)
        except (
            OSError,
            EvaluationStorageMissingError,
            EvaluationStorageUnavailableError,
        ):
            return {
                "assets": assets,
                "runtime_blocker_code": "workflow_asset_unavailable",
                "runtime_blocker": (
                    "无法读取已冻结的工作流资产，请恢复当前工作区连接后重试。"
                ),
                "standard_sdk": True,
            }
        if sha256(content).hexdigest() != digest:
            return {
                "assets": assets,
                "runtime_blocker_code": "workflow_asset_changed",
                "runtime_blocker": f"已冻结的工作流资产摘要不匹配：{path}",
                "standard_sdk": True,
            }
        if path in reward_manifests:
            try:
                manifest = json.loads(content)
            except ValueError:
                manifest = None
            if isinstance(manifest, dict) and manifest.get("judge_kind") == "code":
                code_manifests.add(path)
    if reward_manifests - code_manifests:
        runtime["reward_credential_task_id"] = receipt.task_id
    return {"runtime_candidate": runtime, "assets": assets, "standard_sdk": True}


def _binding_required() -> JsonObject:
    return {
        "runtime_blocker_code": "workflow_binding_required",
        "runtime_blocker": (
            "成功工作流已保留，请为原图补充动态输入和输出的显式绑定声明，"
            "无需重写节点或连边。"
        ),
        "standard_sdk": True,
    }


def _frozen_workflow_reference(workflow: JsonObject) -> JsonObject:
    frozen = deepcopy(workflow)
    validate_persisted_payload(frozen)
    has_wandb = _has_wandb_credential(frozen)
    _validate_credentials(frozen, wandb_reference=has_wandb)
    return frozen


def consolidation_evaluation_reference(
    versions: Versions | None,
    evidence: ConsolidationEvidence,
    context: RequestContext,
    *,
    store: FileProductStore | None = None,
    read_asset: Callable[[str], bytes] | None = None,
) -> JsonObject:
    if evidence.eval.source == "checkpoint_evaluation":
        native = evidence.eval.native_evaluation
        if native is None or context.user_id != native.owner_user_id:
            raise ConsolidationEvidenceError("Native Eval belongs to another account")
        if context.x_cluster != native.cluster:
            raise ConsolidationEvidenceError("Native Eval belongs to another cluster")
        if read_asset is None:
            return {"runtime_blocker": "需要读取已验证 Eval 的冻结评分脚本。"}
        verify_native_evaluation_script(native, read_asset(native.script_uri))
        verify_native_reward_inputs(native, read_asset)
        return {
            "runtime_candidate": native_evaluation_runtime(native),
            "assets": {
                "scoring_script": {
                    "path": native.script_uri,
                    "sha256": native.script_sha256,
                }
            },
            "report_uri": native.report_uri,
            "model_uri": native.model_uri,
        }
    if evidence.eval.source == "workflow_execution_request":
        if store is None:
            return {"runtime_blocker": "缺少 SDK 评测工作流的回执归档。"}
        try:
            store.authorize(context.user_id, context.profile_id)
            receipt = _workflow_receipt(
                tuple(store.load_workflow_execution_requests().values()),
                evidence.eval,
                evidence.conversation_id,
            )
            reference: JsonObject = {
                "workflow": _frozen_workflow_reference(receipt.workflow),
                "workflow_path": _source_path(receipt.workflow_path),
            }
            reference.update(_declared_runtime(receipt, read_asset=read_asset))
            return reference
        except (OSError, ValueError, TrainRuntimeError) as exc:
            return {
                "runtime_blocker_code": "workflow_binding_invalid",
                "runtime_blocker": _safe_text(str(exc)),
                "standard_sdk": True,
            }
    if versions is None:
        return {"runtime_blocker": "Eval 版本归档不可用。"}
    project = versions.project(evidence.conversation_id, context, create=False)
    if project is None:
        return {"runtime_blocker": "No versioned Eval archive for this conversation."}
    records = [
        run
        for run in versions.store.list_runs(project.id)
        if run.source.kind == "pipeline"
        and run.source.task_id == evidence.eval.task_id
        and run.source.execution_revision == evidence.eval.revision
    ]
    if len(records) != 1:
        return {"runtime_blocker": "Could not identify a unique archived Eval run."}
    (record,) = records
    assets: JsonObject = {}
    for role, version_id in record.spec.inputs.items():
        if role not in _EVALUATION_ASSET_ROLES:
            continue
        try:
            version = versions.store.get_version(project.id, version_id)
        except LookupError:
            continue
        storage_ref = version.manifest.storage_ref
        digest = version.manifest.digest
        if (
            version.state != "ready"
            or not storage_ref
            or not digest
            or not re.fullmatch(r"(?:sha256:)?[a-f0-9]{64}", digest)
        ):
            continue
        try:
            path = from_storage_api_path(storage_ref)
        except StoragePathError:
            continue
        if _safe_text(path) == path:
            assets[role] = {"path": path, "sha256": digest.removeprefix("sha256:")}
    reference: JsonObject = {"assets": assets}
    definition = record.spec.parameters.get("definition")
    if isinstance(definition, dict) and isinstance(
        workflow := definition.get("workflow"), dict
    ):
        reference["workflow"] = _frozen_workflow_reference(workflow)
        reference.update(_binding_required())
    return reference


def _workflow_receipt(
    receipts: tuple[WorkflowExecutionRequest, ...],
    stage: ConsolidationStageEvidence,
    conversation_id: str,
) -> WorkflowExecutionRequest:
    matches = [
        receipt
        for receipt in receipts
        if receipt.task_id == stage.task_id
        and receipt.status == "submitted"
        and receipt.conversation_id == conversation_id
        and receipt.revision == stage.revision
        and consolidation_definition_sha256(receipt.workflow) == stage.definition_sha256
    ]
    if len(matches) != 1:
        raise ConsolidationEvidenceError("Workflow execution receipt changed")
    return matches[0]


def _source_path(value: str) -> str | None:
    if re.fullmatch(r"version://[rv][0-9]+", value):
        return value
    if not re.fullmatch(r"[\w./-]+", value) or ".." in PurePosixPath(value).parts:
        return None
    return value if _safe_text(value) == value else None


def _dataset_nodes(workflow: JsonObject) -> list[JsonValue]:
    result: list[JsonValue] = []
    for node in _objects(workflow.get("nodes")):
        data = node.get("data")
        if not isinstance(data, dict):
            continue
        config = data.get("config")
        result.append(
            {
                "id": _sanitize(node.get("id")),
                "node_type": _sanitize(data.get("nodeType")),
                "config": _project_fields(config, {"cpu", "memory"})
                if isinstance(config, dict)
                else {},
            }
        )
    return result


def _objects(value: JsonValue) -> list[JsonObject]:
    return (
        [entry for entry in value if isinstance(entry, dict)]
        if isinstance(value, list)
        else []
    )


def _project_fields(source: JsonObject, fields: set[str]) -> JsonObject:
    return _safe_object({key: value for key, value in source.items() if key in fields})


def _safe_object(source: JsonObject) -> JsonObject:
    return {
        key: _sanitize(value)
        for key, value in source.items()
        if (normalized := re.sub(r"[^a-z0-9]", "", key.lower())) not in _CODE_FIELDS
        and _SENSITIVE_FIELD.search(normalized) is None
        and _safe_text(key) == key
    }


def _sanitize(value: JsonValue) -> JsonValue:
    if isinstance(value, dict):
        return _safe_object(value)
    if isinstance(value, list):
        return [_sanitize(item) for item in value]
    if isinstance(value, str):
        return _safe_text(value)
    return value


def _safe_text(value: str) -> str:
    try:
        validate_persisted_payload(value)
    except ValueError:
        return "[redacted]"
    return (
        value
        if redact_graph_failure_text(value, _EMPTY_REQUEST) == value
        else "[redacted]"
    )


def _has_wandb_credential(workflow: JsonObject) -> bool:
    for node in _objects(workflow.get("nodes")):
        data = node.get("data")
        if (
            not isinstance(data, dict)
            or data.get("nodeType") not in WANDB_BUILDER_NODE_TYPES
        ):
            continue
        config = data.get("config")
        key = config.get("wandb_api_key") if isinstance(config, dict) else None
        if isinstance(key, str) and (
            key == _WANDB_KEY_MARKER or _WANDB_KEY_PATTERN.fullmatch(key)
        ):
            return True
    return False
