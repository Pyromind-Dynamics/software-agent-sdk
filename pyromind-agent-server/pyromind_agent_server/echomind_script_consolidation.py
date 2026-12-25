from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

from pyromind_agent_server.echomind_consolidation import (
    ConsolidationBlocker,
    ConsolidationContext,
    ConsolidationDatasetReplay,
    ConsolidationProposal,
    ConsolidationRecipe,
    ConsolidationReview,
    ConsolidationStageName,
    ConsolidationStageStatus,
    compilation_path,
    compile_consolidation,
    consolidation_context,
    train_requires_batch_validation,
    validate_consolidation_stage,
)
from pyromind_agent_server.echomind_consolidation_references import (
    _declared_runtime,
    _workflow_receipt,
    consolidation_evaluation_reference,
    consolidation_references,
)
from pyromind_agent_server.echomind_consolidation_replay import (
    DatasetReplayResult,
    dataset_recipe_runtime,
    train_reader_fields,
    verify_local_dataset_replays,
)
from pyromind_agent_server.echomind_dataset_consolidation import extract_dataset_recipe
from pyromind_agent_server.echomind_failure_evidence import redact_graph_failure_text
from pyromind_agent_server.echomind_projects import ProjectInfo, ProjectStore
from pyromind_agent_server.echomind_publication import PublicationValidationError
from pyromind_agent_server.echomind_storage import (
    ProjectLease,
    canonical_sha256,
    read_model,
    write_model,
)
from pyromind_agent_server.echomind_train_runtime import TrainRuntimeError
from pyromind_common.platform.workflow_replay import ReplayBinding
from pyromind_runtime.application.consolidation_evidence import (
    ConsolidationStageEvidence,
)
from pyromind_runtime.application.sdk_execution_metadata import _verify_replay_command
from pyromind_runtime.application.versions import Versions
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.persisted_payload import validate_persisted_payload
from pyromind_runtime.domain.workflow_execution import DatasetRecipeReceipt
from pyromind_runtime.infrastructure.file_product_store import FileProductStore


class ConsolidationCompilation(BaseModel):
    evidence_sha256: str
    follow_serving_model: bool | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    proposal: ConsolidationProposal | None = None
    dataset_replay: ConsolidationDatasetReplay | None = None
    stages: tuple[ConsolidationStageStatus, ...]
    blockers: tuple[ConsolidationBlocker, ...]
    assets: JsonObject = Field(default_factory=dict)
    issue: str | None = None

    def review(
        self, project: ProjectInfo, context: ConsolidationContext
    ) -> ConsolidationReview:
        if self.evidence_sha256 != context.evidence_sha256:
            raise ValueError("执行方案的研发证据已改变，请重新生成。")
        proposal = self.proposal
        return ConsolidationReview(
            context=context,
            proposal_path=context.proposal_path,
            follow_serving_model=(
                proposal.follow_serving_model if proposal else self.follow_serving_model
            ),
            stages=self.stages,
            blockers=self.blockers,
            assets=self.assets,
            issue=self.issue,
            proposal_sha256=(
                canonical_sha256(proposal.model_dump(mode="json")) if proposal else None
            ),
            draft=compile_consolidation(project, context, proposal)
            if proposal
            else None,
        )


def load_script_compilation(
    store: ProjectStore, context: ConsolidationContext
) -> ConsolidationCompilation | None:
    try:
        return read_model(compilation_path(store, context), ConsolidationCompilation)
    except FileNotFoundError:
        return None


def save_script_compilation(
    store: ProjectStore,
    project: ProjectInfo,
    context: ConsolidationContext,
    built: ConsolidationCompilation,
    conversations_root: Path,
) -> ConsolidationReview:
    project_id = project.project.project_id
    with ProjectLease(store.root, project_id).acquire():
        current = store.load(project_id, owner_user_id=project.project.owner_user_id)
        fresh = consolidation_context(
            current,
            conversations_root,
            task_ids=context.evidence.task_ids,
            approved_project=context.approved_project,
        )
        review = built.review(current, fresh)
        write_model(compilation_path(store, fresh), built)
        return review


def _select_eval_runtime(reference: JsonObject) -> tuple[JsonObject | None, object]:
    candidate = reference.get("runtime_candidate")
    return (
        candidate if isinstance(candidate, dict) else None,
        reference.get("runtime_blocker"),
    )


def _research_runtime_reference(
    store: FileProductStore,
    stage: ConsolidationStageEvidence,
    conversation: str,
    reference: JsonObject,
    supplied: JsonObject | None,
    read_asset: Callable[[str], bytes] | None,
    request_context: RequestContext,
) -> JsonObject:
    if supplied is None:
        return reference
    if stage.source == "checkpoint_evaluation":
        if supplied != reference.get("runtime_candidate"):
            raise ValueError("Native Eval must retain its verified scoring recipe.")
        return reference
    retained = {
        key: value
        for key, value in reference.items()
        if key
        not in {
            "runtime_candidate",
            "runtime_blocker",
            "runtime_blocker_code",
            "assets",
        }
    }
    if supplied.get("replay_binding") is None:
        return {
            **retained,
            "standard_sdk": True,
            "runtime_blocker_code": "workflow_binding_required",
            "runtime_blocker": "请为成功研发原图补充显式绑定声明，无需重写工作流。",
        }
    try:
        receipt = _workflow_receipt(
            tuple(store.load_workflow_execution_requests().values()),
            stage,
            conversation,
        )
        declaration = ReplayBinding.model_validate(supplied.get("replay_binding"))
        if f"sha256:{declaration.workflow_sha256}" != stage.definition_sha256:
            raise ValueError("工作流绑定声明与所选研发任务不一致。")
        declared = _declared_runtime(
            receipt.model_copy(update={"replay_binding": declaration}),
            read_asset=read_asset,
        )
        expected = declared.get("runtime_candidate")
        if isinstance(expected, dict):
            execution = dict(expected)
            authored = dict(supplied)
            for field in (
                "wandb_credential_task_id",
                "dataflow_credential_task_id",
                "reward_credential_task_id",
            ):
                credential = execution.pop(field, None)
                if authored.pop(field, credential) != credential:
                    raise ValueError("工作流凭据引用与所选研发任务不一致。")
            if authored != execution:
                raise ValueError("工作流执行字段与原图绑定声明不一致。")
        return {**retained, **declared}
    except ValueError as exc:
        return {
            **retained,
            "standard_sdk": True,
            "runtime_blocker_code": "workflow_binding_invalid",
            "runtime_blocker": _configuration_error(exc, request_context),
        }


def build_script_compilation(
    project: ProjectInfo,
    context: ConsolidationContext,
    conversations_root: Path,
    request_context: RequestContext,
    *,
    versions: Versions | None,
    follow_serving_model: bool | None = None,
    recipe: ConsolidationRecipe | None = None,
    read_replay_file: Callable[[str], bytes] | None = None,
    check_replay: Callable[[DatasetRecipeReceipt], bytes] | None = None,
) -> ConsolidationCompilation:
    supplied = recipe or ConsolidationRecipe(evidence_sha256=context.evidence_sha256)
    if supplied.evidence_sha256 != context.evidence_sha256:
        raise ValueError("配方与所选研发任务不匹配，请核对证据摘要。")
    evidence = context.evidence
    if follow_serving_model is None and evidence.eval.native_evaluation is not None:
        follow_serving_model = True
    store = FileProductStore(conversations_root / evidence.conversation_id)
    references = consolidation_references(
        store,
        evidence,
        approved_project=context.approved_project,
        versions=versions,
        request_context=request_context,
        read_asset=read_replay_file,
    )
    direct = evidence.direct_training_data
    if direct and (supplied.dataset_local_runs or supplied.dataset_runtime is not None):
        raise ValueError("直连训练不接受额外的 Dataset 配方或回放记录。")
    dataset = (
        _workflow_receipt(
            tuple(store.load_workflow_execution_requests().values()),
            evidence.dataset,
            evidence.conversation_id,
        )
        if evidence.dataset
        else None
    )
    research_receipt = dataset.dataset_recipe if dataset else None
    research_runtime = None
    if research_receipt is not None and dataset and evidence.dataset:
        try:
            validate_persisted_payload(research_receipt.model_dump(mode="json"))
            _verify_replay_command(deepcopy(dataset.workflow), research_receipt)
            research_runtime = dataset_recipe_runtime(
                dataset.workflow,
                research_receipt,
                context,
                credential_task_id=evidence.dataset.task_id,
            )
        except (ValueError, TrainRuntimeError, TypeError):
            research_receipt = None
    train = references.get("train")
    train = _research_runtime_reference(
        store,
        evidence.train,
        evidence.conversation_id,
        train if isinstance(train, dict) else {},
        supplied.train_runtime,
        read_replay_file,
        request_context,
    )
    candidate = train.get("runtime_candidate") if isinstance(train, dict) else None
    train_runtime = candidate if isinstance(candidate, dict) else None
    train_fields = (
        direct.train_fields if direct else train_reader_fields(train_runtime or {})
    )
    if supplied.dataset_local_runs:
        replay = verify_local_dataset_replays(
            context,
            supplied.dataset_local_runs,
            read_replay_file,
            check_replay,
            train_fields=train_fields,
        )
    else:
        replay = DatasetReplayResult()
    dataset_reference = references.get("dataset")
    dataset_reference = dataset_reference if isinstance(dataset_reference, dict) else {}
    dataset_runtime = replay.runtime or supplied.dataset_runtime or research_runtime
    if (
        evidence.dataset is not None
        and supplied.dataset_runtime is not None
        and supplied.dataset_runtime != research_runtime
    ):
        dataset_reference = _research_runtime_reference(
            store,
            evidence.dataset,
            evidence.conversation_id,
            dataset_reference,
            supplied.dataset_runtime,
            read_replay_file,
            request_context,
        )
        candidate = dataset_reference.get("runtime_candidate")
        dataset_runtime = candidate if isinstance(candidate, dict) else None
    elif dataset_runtime is None:
        candidate = dataset_reference.get("runtime_candidate")
        dataset_runtime = candidate if isinstance(candidate, dict) else None
    source = (
        extract_dataset_recipe(
            archive_workflow=dataset.workflow,
            source_batch=context.source_batch,
            reviewed_runtime=dataset_runtime,
            conversation_id=evidence.conversation_id,
        )
        if dataset
        else None
    )
    evaluator = consolidation_evaluation_reference(
        versions,
        evidence,
        request_context,
        store=store,
        read_asset=read_replay_file,
    )
    evaluator = _research_runtime_reference(
        store,
        evidence.eval,
        evidence.conversation_id,
        evaluator,
        supplied.evaluator_runtime,
        read_replay_file,
        request_context,
    )
    eval_runtime, eval_blocker = _select_eval_runtime(evaluator)
    candidates: dict[ConsolidationStageName, JsonObject | None] = {}
    workflows: JsonObject = {"train": train, "eval": evaluator}
    assets: JsonObject = {
        "eval": evaluator.get("assets", {}),
        "train": train.get("assets", {}),
        "research_workflows": workflows,
        "train_input_fields": dict(train_fields),
        "train_development_input": train.get("development_input")
        if isinstance(train, dict)
        else None,
    }
    if source:
        candidates["dataset"] = source.runtime
        workflows["dataset"] = dataset_reference
        dataset_assets = replay.local_assets or (
            research_receipt.assets if research_receipt else source.assets
        )
        assets["dataset"] = dataset_reference.get("assets") or [
            asset.model_dump(mode="json") for asset in dataset_assets
        ]
    candidates["train"] = train_runtime
    candidates["eval"] = eval_runtime
    if research_receipt is not None:
        assets["dataset_research_recipe"] = research_receipt.model_dump(mode="json")
    if isinstance(dataset_reference, dict) and (
        scripts := dataset_reference.get("research_scripts")
    ):
        assets["dataset_research_scripts"] = scripts
    problems = {
        "dataset": "缺少已验证的 Dataset 运行配方。",
        "train": "成功任务的训练工作流未匹配已知绑定，请补充 Train 配方。",
        "eval": _error_text(
            eval_blocker,
            request_context,
            "缺少可验证的评测工作流或版本资产，请补充 Eval 配方。",
        ),
    }
    verified: dict[ConsolidationStageName, JsonObject] = {}
    blockers: list[ConsolidationBlocker] = []
    if replay.proof:
        node = next(node for node in project.graph.nodes if node.type == "dataset")
        for field, value in replay.proof.model_dump(
            include={
                "batch_label_source",
                "batch_validation_source",
                "fixed_validation_path",
            }
        ).items():
            if field == "batch_label_source" and value is None:
                continue
            if node.config.get(field) is not None and node.config[field] != value:
                blockers.append(
                    ConsolidationBlocker(
                        stage="dataset",
                        code="dataset_policy_conflict",
                        message=f"换批策略 {field} 与 Project 确认值不符，请核对。",
                    )
                )
        assets["dataset_replay"] = replay.proof.model_dump(mode="json")
    for stage, candidate in candidates.items():
        if stage == "dataset" and any(b.stage == stage for b in blockers):
            continue
        if stage == "dataset" and replay.blocker:
            blockers.append(replay.blocker)
            continue
        if candidate is None:
            if (
                stage == "dataset"
                and dataset_runtime is None
                and dataset is not None
                and dataset.dataset_recipe is not None
                and research_receipt is None
            ):
                blockers.append(
                    ConsolidationBlocker(
                        stage=stage,
                        code="dataset_recipe_invalid",
                        message=(
                            "已归档的 Dataset 配方无法与实际工作流匹配，"
                            "请核对原任务回执。"
                        ),
                    )
                )
            elif (
                stage == "dataset"
                and dataset_reference.get("runtime_blocker_code") is None
                and source is not None
                and source.blockers
            ):
                blockers.extend(source.blockers)
            else:
                reference = {
                    "dataset": dataset_reference,
                    "train": train,
                    "eval": evaluator,
                }.get(stage, {})
                code = reference.get("runtime_blocker_code")
                blockers.append(
                    ConsolidationBlocker(
                        stage=stage,
                        code=code if isinstance(code, str) else "recipe_required",
                        message=_error_text(
                            reference.get("runtime_blocker"),
                            request_context,
                            problems[stage],
                        ),
                    )
                )
            continue
        try:
            validate_consolidation_stage(project, context, stage, candidate)
        except (ValueError, RuntimeError, TypeError) as exc:
            blockers.append(
                ConsolidationBlocker(
                    stage=stage,
                    code="binding_invalid",
                    message=_configuration_error(exc, request_context),
                )
            )
            continue
        verified[stage] = candidate
    stages = tuple(
        ConsolidationStageStatus(
            stage=stage,
            status="ready" if stage in verified else "blocked",
            verification=(
                "replayed"
                if stage == "dataset" and stage in verified and replay.proof
                else "static"
                if stage in verified
                else None
            ),
            verification_task_ids=(
                replay.proof.task_ids
                if stage == "dataset" and stage in verified and replay.proof
                else ()
            ),
            verification_local_run_ids=(
                replay.proof.local_run_ids
                if stage == "dataset" and stage in verified and replay.proof
                else ()
            ),
        )
        for stage in candidates
    )
    if blockers:
        return ConsolidationCompilation(
            evidence_sha256=context.evidence_sha256,
            follow_serving_model=follow_serving_model,
            stages=stages,
            blockers=tuple(blockers),
            assets=assets,
        )
    policy = replay.proof or research_receipt
    if direct is not None:
        label_source = "collection"
        fixed_path = context.training_validation
        validation_source = "fixed" if fixed_path else "none"
    else:
        dataset_node = next(
            node for node in project.graph.nodes if node.type == "dataset"
        )
        label_source = (
            policy.batch_label_source
            if policy
            else dataset_node.config.get("batch_label_source")
        )
        fixed_path = policy.fixed_validation_path if policy else None
        validation_source = (
            "none"
            if not train_requires_batch_validation(context, verified["train"])
            else "fixed"
            if fixed_path
            else "batch"
        )
    if label_source not in (None, "dataset", "collection"):
        raise ValueError(
            "Dataset label source must match the confirmed Project policy."
        )
    proposal = ConsolidationProposal(
        batch_label_source=label_source,
        batch_validation_source=validation_source,
        fixed_validation_path=fixed_path,
        follow_serving_model=follow_serving_model,
        evidence_sha256=context.evidence_sha256,
        dataset_runtime=verified.get("dataset"),
        train_runtime=verified["train"],
        evaluator_runtime=verified["eval"],
    )
    try:
        compile_consolidation(project, context, proposal)
    except ValueError as exc:
        stage_names: dict[str, ConsolidationStageName] = {
            "dataset": "dataset",
            "train": "train",
            "evaluator": "eval",
        }
        node_stages: dict[str, ConsolidationStageName] = {
            node.id: stage_names[node.type] for node in project.graph.nodes
        }
        issues = exc.issues if isinstance(exc, PublicationValidationError) else ()
        failures = tuple(
            ConsolidationBlocker(
                stage=stage,
                code=issue.code,
                message=_error_text(
                    issue.message, request_context, "阶段组合校验失败。"
                ),
            )
            for issue in issues
            if (stage := node_stages.get(issue.node_id or "")) is not None
        )
        global_failure = not issues or len(failures) != len(issues)
        blocked_stages = (
            {row.stage for row in stages}
            if global_failure
            else {failure.stage for failure in failures}
        )
        return ConsolidationCompilation(
            evidence_sha256=context.evidence_sha256,
            follow_serving_model=follow_serving_model,
            stages=tuple(
                row.model_copy(update={"status": "blocked"})
                if row.stage in blocked_stages
                else row
                for row in stages
            ),
            blockers=failures,
            issue=_configuration_error(exc, request_context)
            if global_failure
            else None,
            assets=assets,
        )
    return ConsolidationCompilation(
        evidence_sha256=context.evidence_sha256,
        follow_serving_model=follow_serving_model,
        stages=stages,
        blockers=(),
        proposal=proposal,
        dataset_replay=replay.proof,
        assets=assets,
    )


def _configuration_error(error: Exception, context: RequestContext) -> str:
    if isinstance(error, ValidationError):
        fields = ", ".join(
            ".".join(map(str, issue["loc"]))
            for issue in error.errors(include_input=False)[:4]
        )
        return _error_text(fields, context, "配方字段无效。")
    return redact_graph_failure_text(str(error), context)[:500]


def _error_text(value: object, context: RequestContext, fallback: str) -> str:
    return (
        redact_graph_failure_text(value, context)[:500]
        if isinstance(value, str) and value
        else fallback
    )
