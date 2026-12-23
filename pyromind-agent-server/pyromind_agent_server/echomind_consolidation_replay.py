from __future__ import annotations

import base64
import hashlib
import json
import re
import shlex
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from importlib.metadata import version
from io import BytesIO
from pathlib import PurePosixPath
from typing import Annotated, Literal
from uuid import UUID

from datasets import Dataset
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from pyromind_agent_server.echomind_consolidation import (
    ConsolidationBlocker,
    ConsolidationContext,
    ConsolidationDatasetReplay,
    TrainReaderProbe,
)
from pyromind_agent_server.echomind_dataset_consolidation import _validated_runtime
from pyromind_agent_server.echomind_sandbox_storage import (
    SandboxEvaluationStorage,
    _require_sandbox,
)
from pyromind_agent_server.echomind_storage import canonical_sha256
from pyromind_agent_server.echomind_train_runtime import TrainRuntimeError
from pyromind_common.platform.dataset_replay import (
    MAX_DECODE_BYTES as _MAX_DECODE_BYTES,
    MAX_DECODE_IMAGES as _MAX_DECODE_IMAGES,
    MAX_IMAGE_BYTES as _MAX_IMAGE_BYTES,
    DatasetReplayPaths,
)
from pyromind_common.platform.llm_config import (
    dataflow_command_node,
    dataflow_llm_config,
)
from pyromind_common.platform.scene_core import DATAFLOW_RUNTIME_FILENAMES
from pyromind_runtime.application.sdk_execution_metadata import _verify_replay_command
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.persisted_payload import validate_persisted_payload
from pyromind_runtime.domain.sft_reader import train_reader_fields
from pyromind_runtime.domain.storage_paths import (
    normalize_workspace_path,
    to_storage_api_path,
)
from pyromind_runtime.domain.workflow_execution import (
    DatasetRecipeAsset,
    DatasetRecipeReceipt,
    WorkflowExecutionRequest,
)
from pyromind_runtime.ports.storage import (
    DatasetReplayReader,
    EvaluationStorage,
    EvaluationStorageMissingError,
    EvaluationStorageUnavailableError,
    StorageFileDigestReader,
)


Digest = Annotated[str, Field(pattern="^[0-9a-f]{64}$")]

_REPLAY_WORKSPACE_UNAVAILABLE = (
    "读取或复核换批验证产物未完成，请重试并检查当前工作区连接。"
)


@dataclass(frozen=True)
class ReplayAssetReader:
    storage: Callable[[], EvaluationStorage | DatasetReplayReader]

    def __call__(self, path: str) -> bytes:
        return self.storage().read(to_storage_api_path(path))

    def file_sha256(self, path: str) -> str:
        reader = self.storage()
        source = to_storage_api_path(path)
        if isinstance(reader, StorageFileDigestReader):
            return reader.file_sha256(source)
        return hashlib.sha256(reader.read(source)).hexdigest()


class _Verification(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    schema_version: Literal[1]
    source_kind: Literal["image_directory", "record_directory", "jsonl"]
    source_sha256: Digest
    train_identity_sha256: Digest
    train_sha256: Digest
    val_sha256: Digest | None
    train_rows: int = Field(gt=0)
    val_rows: int = Field(ge=0)


class _LiveVerification(_Verification):
    approved_source_member: bool
    train_reader_probe: TrainReaderProbe


class _LocalReplay(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)
    schema_version: Literal[1]
    run_id: UUID
    recipe: DatasetRecipeReceipt
    workflow: JsonObject


@dataclass(frozen=True)
class _Replay:
    identity: str
    recipe: DatasetRecipeReceipt
    workflow: JsonObject
    credential_task_id: str


@dataclass(frozen=True)
class _Sample:
    run: _Replay
    summary: _LiveVerification


@dataclass(frozen=True)
class DatasetReplayResult:
    runtime: JsonObject | None = None
    proof: ConsolidationDatasetReplay | None = None
    blocker: ConsolidationBlocker | None = None
    local_assets: tuple[DatasetRecipeAsset, ...] = ()


def _blocked(code: str, message: str) -> DatasetReplayResult:
    return DatasetReplayResult(
        blocker=ConsolidationBlocker(stage="dataset", code=code, message=message)
    )


def _cpu_config(workflow: JsonObject) -> JsonObject:
    return dataflow_command_node(workflow)[1]


def dataset_recipe_runtime(
    workflow: JsonObject,
    recipe: DatasetRecipeReceipt,
    context: ConsolidationContext,
    *,
    credential_task_id: str,
) -> JsonObject:
    frozen = deepcopy(workflow)
    command_index, command_config = dataflow_command_node(frozen)
    llm_config = dataflow_llm_config(frozen)
    command_config["command"] = recipe.command_template
    if recipe.uses_labeling_gateway and llm_config is None:
        command_config["param"] = "DF_API_KEY"
    runtime: JsonObject = {
        "workflow": frozen,
        "command_binding_path": f"nodes[{command_index}].data.config.command",
        "command_template": recipe.command_template,
        "output_uri": f"/workspace/.pyromind-agent/{context.evidence.conversation_id}"
        "/echomind-runs/{graph_run_id}/{stage_run_id}/dataset",
    }
    if recipe.uses_labeling_gateway and (
        llm_config is None or llm_config.get("source") != "TokenPlan"
    ):
        runtime["dataflow_credential_task_id"] = credential_task_id
    return _validated_runtime(runtime, context.source_batch)


def _finish_live_verification(
    output: str, read_split: Callable[[str], bytes] | None = None
) -> bytes:
    # Account for base64 padding per file plus bounded path/receipt metadata.
    if len(output) > 4 * _MAX_DECODE_BYTES // 3 + _MAX_DECODE_IMAGES * 8192:
        raise ValueError("换批小样超出图片复核大小限制")
    document = json.loads(output)
    if not isinstance(document, dict):
        raise ValueError("Invalid Dataset verification response")
    proof = document.pop("deferred_media", {})
    if not isinstance(proof, dict) or len(proof) > _MAX_DECODE_IMAGES:
        raise ValueError("Invalid Dataset media proof")
    total = 0
    for sha, entry in proof.items():
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            raise ValueError("Invalid Dataset media path")
        relative = PurePosixPath(entry["path"])
        if relative.is_absolute() or not relative.parts or ".." in relative.parts:
            raise ValueError("Replay media is outside Storage")
        encoded = entry.get("data")
        if (
            not isinstance(encoded, str)
            or len(encoded) > ((_MAX_IMAGE_BYTES + 2) // 3) * 4
        ):
            raise ValueError("换批小样中的图片超出复核范围")
        raw = base64.b64decode(encoded, validate=True)
        total += len(raw)
        if len(raw) > _MAX_IMAGE_BYTES or total > _MAX_DECODE_BYTES:
            raise ValueError("换批小样超出图片复核大小限制")
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError("换批小样图片摘要不匹配")
        try:
            with Image.open(BytesIO(raw)) as image:
                if image.width * image.height > 32_000_000:
                    raise ValueError("换批小样超出图片解码尺寸限制")
                image.load()
        except (Image.DecompressionBombError, OSError, SyntaxError) as exc:
            raise ValueError("换批小样图片无法解码") from exc
    if read_split is not None:
        _check_train_reader(document, read_split)
    return _LiveVerification.model_validate(document).model_dump_json().encode()


def _check_train_reader(document: dict, read_split: Callable[[str], bytes]) -> None:
    for split in ("train", "val"):
        count = document.get(f"{split}_rows")
        if not count:
            continue
        name = f"{split}_messages.jsonl"
        raw = read_split(name)
        if len(raw) > 8 * 1024 * 1024:
            raise _TrainReaderIssue("训练或验证 JSONL 超过 8 MiB，请选用更小的小样。")
        if hashlib.sha256(raw).hexdigest() != document.get(f"{split}_sha256"):
            raise _TrainReaderIssue(f"{name} 在验证期间发生变化，请重新验证。")
        try:
            rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
            loaded = Dataset.from_list(rows)
        except Exception as exc:
            raise _TrainReaderIssue(
                f"{name} 无法用 datasets.Dataset.from_list 整行建表。"
                "请核对各列及嵌套字段的数据类型。"
            ) from exc
        if loaded.num_rows != count:
            raise _TrainReaderIssue(f"{name} 的行数与沙箱验证结果不同。")
    document["train_reader_probe"] = {
        "method": "datasets.Dataset.from_list",
        "datasets_version": version("datasets"),
        "pyarrow_version": version("pyarrow"),
    }


def recheck_dataset_replay(
    storage: EvaluationStorage | DatasetReplayReader,
    recipe: DatasetRecipeReceipt,
    *,
    approved_source: str,
) -> bytes:
    paths = DatasetReplayPaths(
        approved_source=to_storage_api_path(approved_source),
        source_batch=to_storage_api_path(recipe.source_path),
        output_dir=to_storage_api_path(recipe.output_directory),
        fixed_validation=to_storage_api_path(recipe.fixed_validation_path)
        if recipe.fixed_validation_path
        else None,
        probe_train_reader=False,
        train_fields=recipe.train_fields,
        source_fields=recipe.source_fields,
        message_media=recipe.message_media,
        train_uses_validation=recipe.train_uses_validation,
        allow_train_oversampling=recipe.allow_train_oversampling,
    )
    if isinstance(storage, DatasetReplayReader):
        code, output, error = storage.verify_splits(paths)
    elif isinstance(storage, SandboxEvaluationStorage):
        config = storage.binding.config
        try:
            _require_sandbox(storage.client, config, require_writable=False)
            response = storage.client.exec_command(
                config.sandbox_id,
                paths.verification_command(config.mount_root),
                timeout=180,
            )
        except Exception:
            raise EvaluationStorageUnavailableError(
                "暂时无法从绑定的 Sandbox 复核 Dataset 输入和导出文件。"
            ) from None
        code, output, error = response.returncode, response.output, response.stderr
    else:
        raise EvaluationStorageUnavailableError("换批复核需要已绑定的 Storage 工作区。")
    if code != 0:
        diagnostics = (error or "") + "\n" + (output or "")
        for marker, message in (
            (
                "reader_probe_environment_missing",
                "沙箱没有可用的 datasets 与 PyArrow CPU 环境，请恢复该环境后重新验证。",
            ),
            (
                "reader_probe_sample_too_large",
                "训练或验证 JSONL 超过 8 MiB，请选用更小的独立小样。",
            ),
            (
                "reader_probe_source_changed",
                "读取时训练或验证 JSONL 已变化，请重新验证同一份导出。",
            ),
        ):
            if marker in diagnostics:
                raise _TrainReaderIssue(message)
        for split in ("train", "val"):
            if f"reader_probe_schema_{split}" in diagnostics:
                raise _TrainReaderIssue(
                    f"{split}_messages.jsonl 无法用 "
                    "datasets.Dataset.from_list 整行建表。"
                    "请统一各列及嵌套字段的数据类型，修正导出后重新验证。"
                )
        if any(
            marker in (error or output)
            for marker in (
                "Replay image exceeds the file limit",
                "Replay images exceed the batch limit",
            )
        ):
            raise ValueError("换批图片小样超过回放上限，请选更小的样本批次")
        raise ValueError("复核失败，请检查小样、训练文件及验证集")
    return _finish_live_verification(
        output, lambda name: storage.read(f"{paths.output_dir}/{name}")
    )


class _TrainReaderIssue(ValueError):
    """A bounded, safe diagnostic from the server-owned CPU probe."""


class _DatasetSplitIssue(ValueError):
    """The exported split differs from the approved train-time validation policy."""


def _summary(
    recipe: DatasetRecipeReceipt,
    context: ConsolidationContext,
    read: Callable[[str], bytes],
    check: Callable[[DatasetRecipeReceipt], bytes],
) -> _LiveVerification:
    output = normalize_workspace_path(recipe.output_directory)
    raw = read(f"{output}/verification.json")
    if len(raw) > 4096:
        raise ValueError("Unexpected validation artifact")
    result = _Verification.model_validate_json(raw)
    if result.val_sha256 is None and (
        result.val_rows or recipe.train_uses_validation or recipe.fixed_validation_path
    ):
        raise _DatasetSplitIssue("验证集缺少文件摘要，请重新验证小样。")
    needs_batch_val = context.train_uses_validation and not context.training_validation
    if needs_batch_val and not result.val_rows:
        raise _DatasetSplitIssue(
            "未导出验证样本，但当前 Train 绑定了训练中验证集。"
            "请使用能实际导出验证样本的小批，或复用已确认的固定训练验证集。"
        )
    if (
        context.training_validation
        and not recipe.fixed_validation_path
        and result.val_rows
    ):
        raise _DatasetSplitIssue(
            "当前 Train 已绑定固定训练验证集，Dataset 本批应全部用于训练，"
            "不应另行拆出验证样本。"
        )
    if not context.train_uses_validation and (
        result.val_rows or recipe.fixed_validation_path
    ):
        raise _DatasetSplitIssue(
            "当前 Train 只读取训练集，请按已确认的策略将本批全部导出为训练样本。"
        )
    live = _LiveVerification.model_validate_json(check(recipe))
    if (
        live.model_dump(exclude={"approved_source_member", "train_reader_probe"})
        != result.model_dump()
    ):
        raise ValueError("Original source or exported data changed since verification")
    return live


def _replay_key(
    recipe: DatasetRecipeReceipt,
    context: ConsolidationContext,
    read: Callable[[str], bytes],
    runtime: JsonObject,
) -> str:
    root = PurePosixPath("/workspace/.pyromind-agent", context.evidence.conversation_id)
    legacy = root / "data_preparation"
    output = PurePosixPath(normalize_workspace_path(recipe.output_directory))
    if not any(
        base in output.parents
        for base in (legacy, root / "public_data" / "data-preparation")
    ):
        raise ValueError("Dataset replay output is outside this conversation's staging")
    roles = {asset.role for asset in recipe.assets}
    if not {"pipeline", "export", "verifier"} <= roles or len(roles) != len(
        recipe.assets
    ):
        raise ValueError("Incomplete Dataset runtime assets")
    command = recipe.command_template
    normalized: dict[str, str] = {}

    def register(path: PurePosixPath, identity: str) -> None:
        normalized[str(path)] = identity
        normalized["/target-workspace" + to_storage_api_path(str(path))] = identity

    for asset in recipe.assets:
        path = PurePosixPath(normalize_workspace_path(asset.path))
        if path.parent not in (
            legacy / "recipe-assets" / asset.sha256,
            output / "recipe-assets" / asset.sha256,
        ):
            raise ValueError("Recipe assets must be pinned in the source conversation")
        if hashlib.sha256(read(path.as_posix())).hexdigest() != asset.sha256:
            raise ValueError("Frozen Dataset asset has changed")
        register(path, f"asset:{asset.role}:{asset.sha256}")
    # SDK staging keeps a copy of the DataFlow support bundle per run.
    for dirname in set(
        re.findall(
            re.escape(to_storage_api_path(str(output)))
            + r"/(runtime(?:-r[0-9]+)?)(?=[/'\"\s;]|$)",
            command,
        )
    ):
        directory = output / dirname
        digest = hashlib.sha256()
        for name in sorted(DATAFLOW_RUNTIME_FILENAMES):
            digest.update(name.encode() + b"\0" + read(str(directory / name)) + b"\0")
        fingerprint = digest.hexdigest()
        if f"DF_RUNTIME_FINGERPRINT={fingerprint}" not in command:
            raise ValueError("Frozen DataFlow runtime fingerprint has changed")
        register(directory, f"runtime:{fingerprint}")
        for name in DATAFLOW_RUNTIME_FILENAMES:
            register(directory / name, f"runtime:{fingerprint}/{name}")
    # A directory prefix alone must never normalize an unverified file inside it.
    pattern = "|".join(
        re.escape(path) for path in sorted(normalized, key=len, reverse=True)
    )
    command = re.sub(
        rf"(?<![\w/.-])(?:{pattern})(?![\w/.-])",
        lambda match: "\0" + normalized[match[0]] + "\0",
        command,
    )
    semantic_runtime = deepcopy(runtime)
    workflow = semantic_runtime.get("workflow")
    assert isinstance(workflow, dict)
    _cpu_config(workflow)["command"] = ""
    return canonical_sha256(
        {
            "runtime": {
                **{
                    k: v
                    for k, v in semantic_runtime.items()
                    if k != "dataflow_credential_task_id"
                },
                "command_template": command,
            },
            "assets": sorted((a.role, a.sha256) for a in recipe.assets),
            "fixed_validation": recipe.fixed_validation_path,
            "batch_label_source": recipe.batch_label_source,
        }
    )


def verify_dataset_replays(
    context: ConsolidationContext,
    receipts: list[WorkflowExecutionRequest],
    read: Callable[[str], bytes] | None,
    check: Callable[[DatasetRecipeReceipt], bytes] | None,
    *,
    train_fields: Mapping[str, str] | None = None,
) -> DatasetReplayResult:
    runs = [
        _Replay(
            receipt.task_id, receipt.dataset_recipe, receipt.workflow, receipt.task_id
        )
        for receipt in receipts
        if receipt.task_id is not None and receipt.dataset_recipe is not None
    ]
    return _verify_replays(context, runs, read, check, train_fields=train_fields)


def _read_local_replay(
    context: ConsolidationContext, path: str, read: Callable[[str], bytes]
) -> _Replay:
    location = PurePosixPath(normalize_workspace_path(path))
    root = PurePosixPath("/workspace/.pyromind-agent", context.evidence.conversation_id)
    output = location.parent
    if location.name != "local-replay.json" or output.parent not in (
        root / "data_preparation",
        root / "public_data" / "data-preparation",
    ):
        raise ValueError("Local Dataset proof must belong to this conversation.")
    if str(UUID(output.name)) != output.name:
        raise ValueError("Local Dataset replay directory must be its UUID.")
    raw = read(str(location))
    if len(raw) > 256 * 1024:
        raise ValueError("Local Dataset proof is too large.")
    proof = _LocalReplay.model_validate_json(raw)
    recipe = proof.recipe
    if context.evidence.dataset is None:
        raise ValueError("Direct Train does not use Dataset replay runs.")
    task_id = context.evidence.dataset.task_id
    if (
        str(proof.run_id) != output.name
        or recipe.replay_of_task_id != task_id
        or normalize_workspace_path(recipe.output_directory) != str(output)
    ):
        raise ValueError("Local Dataset proof does not match the run and source task.")
    validate_persisted_payload(proof.model_dump(mode="json"))
    config = _cpu_config(proof.workflow)
    llm_config = dataflow_llm_config(proof.workflow)
    param = config.get("param")
    if (
        recipe.uses_labeling_gateway
        and llm_config is None
        and param != "DF_API_KEY"
        or not recipe.uses_labeling_gateway
        and param not in (None, "")
    ):
        raise ValueError("Local Dataset proof cannot contain a credential.")
    _verify_replay_command(proof.workflow, recipe)
    return _Replay(str(proof.run_id), recipe, proof.workflow, task_id)


def verify_local_dataset_replays(
    context: ConsolidationContext,
    paths: tuple[str, ...],
    read: Callable[[str], bytes] | None,
    check: Callable[[DatasetRecipeReceipt], bytes] | None,
    *,
    train_fields: Mapping[str, str] | None = None,
) -> DatasetReplayResult:
    if not paths:
        return DatasetReplayResult()
    if read is None or check is None:
        return _blocked(
            "dataset_replay_storage_unavailable",
            "读取换批验证需要当前用户的 Storage 访问权限。",
        )
    if not train_fields or (
        "image_field" not in train_fields
        and train_fields != {"messages_field": "messages"}
    ):
        return _blocked(
            "dataset_train_reader_missing",
            f"无法从 Train {context.evidence.train.task_id} 核实训练数据读取契约。",
        )
    try:
        runs = [_read_local_replay(context, path, read) for path in paths]
    except EvaluationStorageUnavailableError:
        return _blocked(
            "dataset_replay_storage_unavailable",
            _REPLAY_WORKSPACE_UNAVAILABLE,
        )
    except (ValueError, EvaluationStorageMissingError, FileNotFoundError):
        return _blocked(
            "dataset_local_replay_invalid",
            "本地小样证明须由 SDK 生成，并与当前会话、研发任务和冻结工作流一致。",
        )
    return _verify_replays(
        context, runs, read, check, train_fields=train_fields, local=True
    )


def _verify_replays(
    context: ConsolidationContext,
    runs: list[_Replay],
    read: Callable[[str], bytes] | None,
    check: Callable[[DatasetRecipeReceipt], bytes] | None,
    *,
    train_fields: Mapping[str, str] | None,
    local: bool = False,
) -> DatasetReplayResult:
    if not runs:
        return DatasetReplayResult()
    if read is None or check is None:
        return _blocked(
            "dataset_replay_storage_unavailable",
            "读取换批验证需要当前用户的 Storage 访问权限。",
        )
    label = "本地小样" if local else "小样任务"
    latest: _Sample | None = None
    latest_runtime: JsonObject = {}
    latest_key = ""
    mismatches = False
    split_issue = None
    for run in reversed(runs):
        recipe = run.recipe
        if not train_fields or recipe.train_fields != train_fields:
            return _blocked(
                "dataset_train_fields_mismatch",
                "小样配方的读取字段与当前 Train 不一致，请使用当前读取字段重新验证。",
            )
        try:
            runtime = dataset_recipe_runtime(
                run.workflow, recipe, context, credential_task_id=run.credential_task_id
            )
            key = _replay_key(recipe, context, read, runtime)
            if latest and (
                key != latest_key
                or normalize_workspace_path(latest.run.recipe.source_path)
                == normalize_workspace_path(recipe.source_path)
                or latest.run.recipe.output_directory == recipe.output_directory
            ):
                continue
            proof = _summary(recipe, context, read, check)
            if train_fields and "image_field" in train_fields:
                splits = [("train", proof.train_sha256)]
                if proof.val_rows and proof.val_sha256:
                    splits.append(("val", proof.val_sha256))
                for split, sha in splits:
                    issue = _vision_export_issue(
                        read(f"{recipe.output_directory}/{split}_messages.jsonl"),
                        sha,
                        train_fields,
                        split=split,
                    )
                    if issue:
                        return _blocked(
                            "dataset_train_fields_mismatch",
                            f"{label} {run.identity} 的 {issue}。"
                            f"请按 Train {context.evidence.train.task_id} 的字段修正 "
                            "Dataset 导出，并用修正后的配方复核两批小样。",
                        )
        except _DatasetSplitIssue as exc:
            split_issue = _blocked(
                "dataset_validation_split_mismatch", f"{label} {run.identity}：{exc}"
            )
            if latest is None:
                return split_issue
            continue
        except _TrainReaderIssue as exc:
            return _blocked(
                "dataset_train_reader_failed", f"{label} {run.identity}：{exc}"
            )
        except EvaluationStorageUnavailableError:
            return _blocked(
                "dataset_replay_storage_unavailable",
                _REPLAY_WORKSPACE_UNAVAILABLE,
            )
        except (
            ValueError,
            TrainRuntimeError,
            EvaluationStorageMissingError,
            FileNotFoundError,
        ):
            if not latest:
                return _blocked(
                    "dataset_replay_invalid",
                    f"最新{label}的源数据、导出文件或校验脚本与保存的回放结果不匹配。",
                )
            mismatches = True
            continue
        if latest is None:
            latest = _Sample(run, proof)
            latest_key, latest_runtime = key, runtime
            continue
        if (
            not (latest.summary.approved_source_member or proof.approved_source_member)
            or latest.summary.source_sha256 == proof.source_sha256
            or latest.summary.train_identity_sha256 == proof.train_identity_sha256
            or (
                recipe.fixed_validation_path
                and latest.summary.val_sha256 != proof.val_sha256
            )
        ):
            continue
        if recipe.fixed_validation_path:
            mounted = "/target-workspace" + to_storage_api_path(
                recipe.fixed_validation_path
            )
            # Shell quoting happens at compilation; braces in filenames still
            # pass through the workflow's later format_map expansion.
            path = shlex.quote(mounted).replace("{", "{{").replace("}", "}}")
            latest_runtime["command_template"] = (
                f"{latest_runtime['command_template']}\n"
                f'test "$(sha256sum {path} | cut -c1-64)" = {proof.val_sha256}'
            )
        identities = (run.identity, latest.run.identity)
        return DatasetReplayResult(
            runtime=latest_runtime,
            local_assets=latest.run.recipe.assets if local else (),
            proof=ConsolidationDatasetReplay(
                batch_label_source=recipe.batch_label_source,
                batch_validation_source=(
                    "fixed"
                    if recipe.fixed_validation_path
                    else "batch"
                    if context.train_uses_validation and not context.training_validation
                    else "none"
                ),
                fixed_validation_path=recipe.fixed_validation_path,
                train_reader_probes=(
                    proof.train_reader_probe,
                    latest.summary.train_reader_probe,
                ),
                dataset_runtime_sha256=canonical_sha256(latest_runtime),
                task_ids=() if local else identities,
                local_run_ids=identities if local else (),
                source_kinds=(proof.source_kind, latest.summary.source_kind),
                source_fingerprints=(proof.source_sha256, latest.summary.source_sha256),
                train_fingerprints=(
                    proof.train_identity_sha256,
                    latest.summary.train_identity_sha256,
                ),
                train_rows=(proof.train_rows, latest.summary.train_rows),
                val_rows=(proof.val_rows, latest.summary.val_rows),
            ),
        )
    assert latest is not None
    if split_issue is not None:
        return split_issue
    message = ("另一次回放产物校验失败。" if mismatches else "") + (
        "请用相同配方及不同的小批输入重放。"
        "至少一批须能按图片相对路径和内容，或原始 JSONL 记录，"
        f"追溯到 Project 已确认的源数据。已核对{label} {latest.run.identity}。"
    )
    return _blocked("dataset_replay_required", message)


def compatible_train_reader(runtime: Mapping[str, object]) -> bool:
    """Whether a verified messages export alone meets the Train reader contract."""
    return train_reader_fields(runtime) == {"messages_field": "messages"}


def _vision_export_issue(
    raw: bytes, expected_sha: str, fields: Mapping[str, str], *, split: str
) -> str | None:
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise ValueError("Dataset export changed after verification")
    for line_number, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError("Expected a verified SFT record")
        invalid: list[str] = []
        for role, name in fields.items():
            value = row.get(name)
            if role == "image_field":
                valid = isinstance(value, list) and bool(value)
            else:
                valid = isinstance(value, str) and (
                    role == "system_prompt_field" or bool(value.strip())
                )
            if not valid:
                invalid.append(name)
        if invalid:
            return (
                f"{split}_messages.jsonl 第 {line_number} 行缺少或无法读取 "
                + "、".join(invalid)
            )
    return None
