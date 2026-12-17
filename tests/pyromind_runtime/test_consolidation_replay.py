import base64
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock
from uuid import UUID

import pytest
from PIL import Image

from pyromind_agent_server.echomind_consolidation import ConsolidationContext
from pyromind_agent_server.echomind_consolidation_replay import (
    _finish_live_verification,
    _vision_export_issue,
    compatible_train_reader,
    recheck_dataset_replay,
    train_reader_fields,
    verify_dataset_replays,
    verify_local_dataset_replays,
)
from pyromind_common.platform.dataset_replay import (
    VERIFIER as _VERIFIER,
    DatasetReplayPaths,
)
from pyromind_common.platform.recipe import (
    RECIPE_INPUT,
    RECIPE_OUTPUT,
    RecipeAsset,
    compose_recipe,
)
from pyromind_common.platform.scene_core import (
    DATAFLOW_RUNTIME_FILENAMES,
    _build_dataflow_command,
    runtime_bundle_fingerprint,
)
from pyromind_runtime.domain.workflow_execution import (
    DatasetRecipeReceipt,
    WorkflowExecutionRequest,
)
from pyromind_runtime.ports.storage import DatasetReplayReader


def _jsonl(path: Path, data: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in data))


def _message(text: str, images: list[Path] | None = None) -> dict:
    paths = [str(p) for p in images or []]
    return {
        "images": paths,
        "messages": [
            {"role": "user", "content": "<image>" * len(paths) + text},
            {"role": "assistant", "content": "yes"},
        ],
    }


def _run(source: Path, output: Path, *options: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            _VERIFIER.read_text(),
            "--source-batch",
            str(source),
            "--output-dir",
            str(output),
            *options,
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def test_train_only_recheck_preserves_absent_validation_file(tmp_path: Path):
    _jsonl(tmp_path / "source.jsonl", [{"text": "first"}])
    output = tmp_path / "output"
    output.mkdir()
    train = output / "train_messages.jsonl"
    _jsonl(train, [_message("first")])
    recipe = DatasetRecipeReceipt(
        source_path="/workspace/source.jsonl",
        output_directory="/workspace/output",
        command_template="prepare {source_batch} {output_uri}",
        assets=(),
        uses_labeling_gateway=False,
        train_uses_validation=False,
        train_fields={"messages_field": "messages"},
    )

    def verify(paths: DatasetReplayPaths):
        args = paths.verification_command(str(tmp_path))
        result = subprocess.run(
            [sys.executable, *args[1:]], capture_output=True, text=True
        )
        return result.returncode, result.stdout, result.stderr

    reader = Mock(spec=DatasetReplayReader)
    reader.verify_splits.side_effect = verify
    reader.read.return_value = train.read_bytes()
    proof = json.loads(
        recheck_dataset_replay(reader, recipe, approved_source=recipe.source_path)
    )
    assert proof["train_rows"] == 1
    assert proof["val_rows"] == 0 and proof["val_sha256"] is None
    reader.read.assert_called_once_with("/output/train_messages.jsonl")


def test_image_contract_decodes_media_and_links_to_approved_source(tmp_path: Path):
    source = tmp_path / "batch"
    source.mkdir()
    approved = tmp_path / "approved"
    approved.mkdir()
    output = tmp_path / "run"
    output.mkdir()
    image = source / "one.png"
    Image.new("RGB", (3, 3), "red").save(image)
    (approved / image.name).write_bytes(image.read_bytes())
    _jsonl(output / "train_messages.jsonl", [_message("describe", [image])])
    _jsonl(output / "val_messages.jsonl", [])
    options = ("--approved-source", str(approved), "--read-only")
    result = _run(source, output, *options)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["approved_source_member"] is True
    Image.new("RGB", (3, 3), "blue").save(approved / image.name)
    assert not json.loads(_run(source, output, *options).stdout)[
        "approved_source_member"
    ]
    row = _message("describe", [image])
    row["images"] = []
    _jsonl(output / "train_messages.jsonl", [row])
    assert "placeholders" in _run(source, output, *options).stderr
    (output / "train_messages.jsonl").unlink()
    (output / "train_messages.jsonl").symlink_to(approved / image.name)
    assert "symlinks" in _run(source, output, *options).stderr


def test_inline_message_images_keep_source_traceability_and_media_order(tmp_path: Path):
    source = tmp_path / "batch"
    sample = source / "sample"
    sample.mkdir(parents=True)
    output = tmp_path / "run"
    output.mkdir()
    images = [sample / "first.png", sample / "second.png"]
    for path, color in zip(images, ("red", "blue"), strict=True):
        Image.new("RGB", (2, 2), color).save(path)
    row = {
        "messages": [
            {
                "role": "user",
                "content": [
                    *({"type": "image_url", "value": str(path)} for path in images),
                    {"type": "text", "value": "describe"},
                ],
            },
            {"role": "assistant", "content": [{"type": "text", "value": "yes"}]},
        ]
    }
    train_path = output / "train_messages.jsonl"
    val_path = output / "val_messages.jsonl"
    _jsonl(train_path, [row])
    _jsonl(val_path, [])
    result = _run(source, output, "--read-only", "--approved-source", str(source))
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["train_rows"] == 1

    _jsonl(train_path, [{**row, "images": [str(path) for path in reversed(images)]}])
    assert "training media order" in _run(source, output).stderr

    _jsonl(train_path, [row])
    _jsonl(val_path, [row])
    fixed_validation = tmp_path / "fixed.jsonl"
    fixed_validation.write_bytes(val_path.read_bytes())
    result = _run(source, output, "--fixed-validation", str(fixed_validation))
    assert "Fixed validation overlaps with this batch" in result.stderr


@pytest.mark.parametrize("fixed", [False, True])
def test_jsonl_replay_preserves_record_splits_with_shared_images(
    tmp_path, fixed, train_reader_probe
):
    image = tmp_path / "shared.png"
    Image.new("RGB", (2, 2), "red").save(image)
    source = tmp_path / "source.jsonl"
    prompts = ["Is the object red?", "Is the object round?"]
    _jsonl(
        source,
        [
            {"id": str(i), "images": [str(image)], "user_prompt": prompt}
            for i, prompt in enumerate(prompts[:1] if fixed else prompts)
        ],
    )
    output = tmp_path / "output"
    output.mkdir()
    _jsonl(output / "train_messages.jsonl", [_message(prompts[0], [image])])
    _jsonl(output / "val_messages.jsonl", [_message(prompts[1], [image])])
    options = []
    frozen = tmp_path / "fixed.jsonl"
    if fixed:
        frozen.write_bytes((output / "val_messages.jsonl").read_bytes())
        options.extend(["--fixed-validation", str(frozen)])
    result = _run(source, output, *options)
    assert result.returncode == 0, result.stderr
    assert "image_overlap" in result.stderr
    saved = json.loads((output / "verification.json").read_bytes())
    assert "image_overlap" not in saved
    options.extend(["--read-only", "--approved-source", str(source)])
    live = _run(source, output, *options)
    assert live.returncode == 0, live.stderr
    proof = json.loads(live.stdout)
    proof["train_reader_probe"] = train_reader_probe.model_dump()
    _finish_live_verification(json.dumps(proof))
    assert (proof["train_rows"], proof["val_rows"]) == (1, 1)
    _jsonl(output / "val_messages.jsonl", [_message(prompts[0], [image])])
    if fixed:
        frozen.write_bytes((output / "val_messages.jsonl").read_bytes())
    duplicate = _run(source, output, *options)
    assert duplicate.returncode != 0
    assert (
        "Fixed validation overlaps" if fixed else "Sample duplicated"
    ) in duplicate.stderr


def test_read_only_replay_decodes_bounded_media_without_remote_pillow(
    tmp_path: Path, train_reader_probe
):
    source = tmp_path / "batch"
    source.mkdir()
    output = tmp_path / "run"
    output.mkdir()
    image = source / "sample.png"
    Image.new("RGB", (2, 2), "red").save(image)
    _jsonl(output / "train_messages.jsonl", [_message("sample", [image])])
    other = source / "other.png"
    Image.new("RGB", (2, 2), "green").save(other)
    _jsonl(output / "val_messages.jsonl", [_message("other", [other])])
    options = (
        "--mount-root",
        str(tmp_path),
        "--read-only",
        "--approved-source",
        str(source),
    )
    local = _run(source, output, *options)
    assert local.returncode == 0
    command = [
        sys.executable,
        "-I",
        "-S",
        str(_VERIFIER),
        "--source-batch",
        str(source),
        "--output-dir",
        str(output),
        *options,
        "--defer-image-decode",
        "2",
        "2048",
        "4096",
    ]
    remote = subprocess.run(command, capture_output=True, text=True, check=True)
    result = json.loads(remote.stdout)
    assert len(result["deferred_media"]) == 2
    result["train_reader_probe"] = train_reader_probe.model_dump()
    assert json.loads(_finish_live_verification(json.dumps(result))) == {
        **json.loads(local.stdout),
        "train_reader_probe": train_reader_probe.model_dump(),
    }
    entry = result["deferred_media"][hashlib.sha256(image.read_bytes()).hexdigest()]
    assert entry["path"] == "batch/sample.png"
    entry["data"] = base64.b64encode(b"invalid").decode()
    with pytest.raises(ValueError, match="摘要"):
        _finish_live_verification(json.dumps(result))
    result["deferred_media"] = {hashlib.sha256(b"invalid").hexdigest(): entry}
    with pytest.raises(ValueError, match="解码"):
        _finish_live_verification(json.dumps(result))
    limited = subprocess.run(
        command[:-2] + ["8", "4096"], capture_output=True, text=True
    )
    assert limited.returncode != 0 and "file limit" in limited.stderr


def test_read_only_fixed_validation_does_not_use_batch_media_budget(tmp_path: Path):
    source = tmp_path / "batch"
    source.mkdir()
    output = tmp_path / "run"
    output.mkdir()
    holdout = tmp_path / "holdout"
    holdout.mkdir()
    image = source / "sample.png"
    Image.new("RGB", (2, 2), "red").save(image)
    _jsonl(output / "train_messages.jsonl", [_message("sample", [image])])
    fixed_rows = []
    for index in range(65):
        fixed_image = holdout / f"sample-{index}.png"
        Image.new("RGB", (2, 2), (index, 1, 2)).save(fixed_image)
        fixed_rows.append(_message(f"fixed {index}", [fixed_image]))
    fixed_path = holdout / "fixed.jsonl"
    val_path = output / "val_messages.jsonl"
    _jsonl(fixed_path, fixed_rows)
    val_path.write_bytes(fixed_path.read_bytes())
    options = (
        "--mount-root",
        str(tmp_path),
        "--read-only",
        "--approved-source",
        str(source),
        "--fixed-validation",
        str(fixed_path),
    )
    local = _run(source, output, *options)
    assert local.returncode == 0, local.stderr
    command = [
        sys.executable,
        "-I",
        "-S",
        str(_VERIFIER),
        "--source-batch",
        str(source),
        "--output-dir",
        str(output),
        *options,
        "--defer-image-decode",
        "1",
        "2048",
        "4096",
    ]
    remote = subprocess.run(command, capture_output=True, text=True, check=True)
    proof = json.loads(remote.stdout)
    assert set(proof.pop("deferred_media")) == {
        hashlib.sha256(image.read_bytes()).hexdigest()
    }
    assert proof == json.loads(local.stdout)
    assert proof["val_rows"] == 65

    val_path.write_bytes(val_path.read_bytes() + b"\n")
    changed = subprocess.run(command, capture_output=True, text=True, check=False)
    assert "Fixed train-time validation has changed" in changed.stderr

    _jsonl(fixed_path, [*fixed_rows, _message("overlap", [image])])
    val_path.write_bytes(fixed_path.read_bytes())
    overlap = subprocess.run(command, capture_output=True, text=True, check=False)
    assert "Fixed validation overlaps with this batch" in overlap.stderr


@pytest.mark.parametrize(
    "change",
    [
        "original",
        "identical",
        "unrelated",
        "tampered",
        "sdk_train_only",
        "sdk_external_validation",
        "empty_required",
        "sdk_asset_changed",
        "sdk_bundle_changed",
        "sdk_external_command_changed",
        "local_pair",
        "local_gateway",
        "local_older_verifier",
        "local_cross_conversation",
        "local_wrong_output",
        "local_wrong_task",
        "local_wrong_command",
        "local_missing_reader",
        "local_split",
        "local_external_validation",
        "local_external_split",
    ],
)
def test_text_replay_compiles_only_a_verified_pair(
    tmp_path: Path, change: str, train_reader_probe
):
    conversation = "a" * 32
    project = "b" * 32
    evidence = dict(
        task_id="100",
        revision=1,
        source="workflow_execution_request",
        definition_sha256="sha256:" + "0" * 64,
    )
    approved = tmp_path / "approved.jsonl"
    _jsonl(approved, [{"text": "first"}, {"text": "fixed val"}])
    context = ConsolidationContext.model_validate(
        {
            "project_id": project,
            "source_graph_sha256": "sha256:" + "a" * 64,
            "evidence_sha256": "sha256:" + "1" * 64,
            "evidence": dict(
                conversation_id=conversation,
                dataset=evidence,
                train=evidence,
                eval=evidence,
            ),
            "source_batch": "/workspace/approved.jsonl",
            "base_model": "/workspace/model",
            "validation_dataset": "/workspace/eval.jsonl",
        }
    )
    local = change.startswith("local_")
    sdk = local or change.startswith("sdk_")
    if "external" in change:
        context = context.model_copy(
            update={"training_validation": "/workspace/eval.jsonl"}
        )
    elif sdk and change != "local_split":
        context = context.model_copy(update={"train_uses_validation": False})
    receipts = []
    local_paths = []
    local_ids = []
    snapshots = {}
    live = {}
    assets = []
    for role, raw in (
        ("pipeline", b"pipeline"),
        ("export", b"export"),
        (
            "verifier",
            _VERIFIER.read_bytes()
            + (
                b"\n# Frozen prior revision\n"
                if change == "local_older_verifier"
                else b""
            ),
        ),
    ):
        sha = hashlib.sha256(raw).hexdigest()
        asset_path = (
            f"/workspace/.pyromind-agent/{conversation}/data_preparation/"
            f"recipe-assets/{sha}/{role}.py"
        )
        assets.append((role, asset_path, sha))
        snapshots[asset_path] = raw
    for i, text in enumerate(("first", "first" if change == "identical" else "second")):
        source = tmp_path / f"batch{i}.jsonl"
        validation = (
            [{"text": "fixed val"}]
            if change == "local_external_split"
            else []
            if sdk or change == "empty_required"
            else [{"text": "fixed val"}]
        )
        _jsonl(source, [{"text": text}, *validation])
        output = tmp_path / f"run{i}"
        output.mkdir()
        _jsonl(output / "train_messages.jsonl", [_message(text)])
        _jsonl(
            output / "val_messages.jsonl", [_message(row["text"]) for row in validation]
        )
        run = _run(source, output)
        assert run.returncode == 0, run.stderr
        run_id = str(UUID(int=i + 1)) if local else f"run{i}"
        uri = f"/workspace/.pyromind-agent/{conversation}/data_preparation/{run_id}"
        run_assets = assets
        template = "prepare {source_batch} {output_uri}"
        gateway = change == "local_gateway"
        prepared = None
        command = ""
        if sdk:
            run_assets = []
            for role, original, sha in assets:
                path = f"{uri}/recipe-assets/{sha}/{role}.py"
                snapshots[path] = snapshots[original]
                if change == "sdk_asset_changed" and i == 0 and role == "export":
                    snapshots[path] += b"changed"
                run_assets.append((role, path, sha))
            fingerprint = runtime_bundle_fingerprint(
                _VERIFIER.parent, DATAFLOW_RUNTIME_FILENAMES
            )
            for name in DATAFLOW_RUNTIME_FILENAMES:
                snapshots[f"{uri}/runtime/{name}"] = (
                    _VERIFIER.parent / name
                ).read_bytes()
            if change == "sdk_bundle_changed" and i == 0:
                snapshots[f"{uri}/runtime/image_utils.py"] += b"changed"
            profile = (
                {
                    "DF_API_URL": "https://gateway.example/v1",
                    "DF_MODEL_NAME": "image-model",
                }
                if gateway
                else {}
            )
            prepared, command = compose_recipe(
                input_path="/workspace/" + source.name,
                output_dir=uri,
                assets=tuple(
                    RecipeAsset(role=role, path=path, sha256=sha)
                    for role, path, sha in run_assets
                ),
                dataflow_command=_build_dataflow_command(
                    input_path=RECIPE_INPUT,
                    output_dir=RECIPE_OUTPUT,
                    llm_env={},
                    convert_format="messages",
                    runtime_dir_name="runtime",
                    runtime_storage_dir=uri.removeprefix("/workspace") + "/runtime",
                    runtime_fingerprint=fingerprint,
                ),
                llm_env=profile,
                fixed_validation_path=None,
                replay_of_task_id="99" if change == "local_wrong_task" else "100",
                prepared_gateway=gateway if local else None,
                train_fields={"messages_field": "messages"},
            )
            template = prepared.command_template
            if change == "sdk_external_command_changed":
                template += f" --model /workspace/models/model{i}"
        snapshots[uri + "/verification.json"] = (
            output / "verification.json"
        ).read_bytes()
        result = _run(source, output, "--read-only", "--approved-source", str(approved))
        assert result.returncode == 0, result.stderr
        checked = json.loads(result.stdout)
        checked["train_reader_probe"] = train_reader_probe.model_dump()
        if change == "tampered":
            checked["train_rows"] += 1
        if change == "unrelated":
            checked["approved_source_member"] = False
        live[uri] = json.dumps(checked).encode()
        if local:
            assert prepared is not None
            recipe = prepared.model_dump(mode="json")
            if change == "local_wrong_output":
                recipe["output_directory"] = "/workspace/another-run"
            path = f"{uri}/local-replay.json"
            if change == "local_cross_conversation":
                path = path.replace(conversation, "c" * 32, 1)
            local_paths.append(path)
            local_ids.append(run_id)
            snapshots[path] = json.dumps(
                {
                    "schema_version": 1,
                    "run_id": run_id,
                    "recipe": recipe,
                    "workflow": {
                        "nodes": [
                            {
                                "id": "1",
                                "data": {
                                    "nodeType": "CustomCommandCPUNode",
                                    "config": {
                                        "command": "echo sample"
                                        if change == "local_wrong_command"
                                        else command,
                                        **({"param": "DF_API_KEY"} if gateway else {}),
                                    },
                                },
                            }
                        ],
                        "edges": [],
                    },
                }
            ).encode()
            continue
        receipts.append(
            WorkflowExecutionRequest.model_validate(
                {
                    "conversation_id": conversation,
                    "task_id": str(i + 100),
                    "request_id": str(i),
                    "fingerprint": "fingerprint",
                    "workflow_path": "workflow.py",
                    "summary": {},
                    "workflow": {
                        "nodes": [
                            {
                                "id": "1",
                                "data": {
                                    "nodeType": "CustomCommandCPUNode",
                                    "config": {"command": "echo sample"},
                                },
                            }
                        ],
                        "edges": [],
                    },
                    "dataset_recipe": {
                        "source_path": "/workspace/" + source.name,
                        "output_directory": uri,
                        "command_template": template,
                        "uses_labeling_gateway": False,
                        "train_fields": {"messages_field": "messages"},
                        "assets": [
                            {"role": role, "path": asset_path, "sha256": sha}
                            for role, asset_path, sha in run_assets
                        ],
                    },
                }
            )
        )
    if local:
        result = verify_local_dataset_replays(
            context,
            tuple(local_paths),
            snapshots.__getitem__,
            lambda r: live[r.output_directory],
            train_fields=None
            if change == "local_missing_reader"
            else {"messages_field": "messages"},
        )
        if change in (
            "local_pair",
            "local_gateway",
            "local_older_verifier",
            "local_external_validation",
        ):
            assert result.runtime and result.proof and result.local_assets
            assert result.proof.local_run_ids == tuple(local_ids)
            assert result.proof.task_ids == ()
            if change == "local_external_validation":
                assert result.proof.batch_validation_source == "none"
                assert result.proof.fixed_validation_path is None
                assert result.proof.val_rows == (0, 0)
            assert result.runtime.get("dataflow_credential_task_id") == (
                "100" if change == "local_gateway" else None
            )
        else:
            assert result.proof is None and result.blocker
            assert result.blocker.code == {
                "local_missing_reader": "dataset_train_reader_missing",
                "local_split": "dataset_validation_split_mismatch",
                "local_external_split": "dataset_validation_split_mismatch",
            }.get(change, "dataset_local_replay_invalid")
            if change == "local_external_split":
                assert "全部用于训练" in result.blocker.message
        return
    replay = verify_dataset_replays(
        context,
        receipts,
        snapshots.__getitem__,
        lambda r: live[r.output_directory],
        train_fields={"messages_field": "messages"},
    )
    if change in ("original", "sdk_train_only", "sdk_external_validation"):
        assert (
            replay.runtime and replay.proof and replay.proof.task_ids == ("100", "101")
        )
        assert "source_batch" in str(replay.runtime)
        if sdk:
            assert replay.proof.batch_validation_source == "none"
            assert replay.proof.fixed_validation_path is None
            assert replay.proof.val_rows == (0, 0)
            template = replay.runtime["command_template"]
            assert isinstance(template, str) and "run1/recipe-assets" in template
    else:
        assert replay.proof is None and replay.blocker
        if change == "empty_required":
            assert replay.blocker.code == "dataset_validation_split_mismatch"


def test_train_consumer_checks_the_actual_reader():
    nodes = [
        {"id": k, "data": {"nodeType": k, "config": {"messages_field": "messages"}}}
        for k in (
            "DatasetConfigBuilderMessageNode",
            "DatasetConfigBuilderNode",
            "ModelTrainSFTNode",
        )
    ]
    edges = [
        {"source": a["id"], "target": b["id"], "targetHandle": h, "sourceHandle": h}
        for a, b, h in zip(nodes, nodes[1:], ("dataset_kind_config", "dataset_config"))
    ]
    runtime = {"workflow": {"nodes": nodes, "edges": edges}}
    assert compatible_train_reader(runtime)
    nodes[0]["data"]["config"]["messages_field"] = "other_messages"
    assert not compatible_train_reader(runtime)
    nodes[0]["data"]["config"]["messages_field"] = "messages"
    edges.clear()
    assert not compatible_train_reader(runtime)


def test_vision_train_requires_fields_from_the_connected_reader():
    fields = {
        "image_field": "pictures",
        "system_prompt_field": "system_prompt",
        "user_prompt_field": "user_prompt",
        "assistant_response_field": "gt",
    }
    nodes = [
        {
            "id": "2",
            "data": {"nodeType": "DatasetConfigBuilderVisionNode", "config": fields},
        },
        {"id": "4", "data": {"nodeType": "DatasetConfigBuilderNode"}},
        {"id": "10", "data": {"nodeType": "ModelTrainSFTNode"}},
    ]
    edges = [
        {"source": a, "target": b, "sourceHandle": port, "targetHandle": port}
        for a, b, port in [
            ("2", "4", "dataset_kind_config"),
            ("4", "10", "dataset_config"),
        ]
    ]
    runtime = {"workflow": {"nodes": nodes, "edges": edges}}
    assert train_reader_fields(runtime) == fields
    good = {
        "pictures": ["pcb.png"],
        "system_prompt": "inspect PCB",
        "user_prompt": "describe",
        "gt": "OK",
    }
    raw = json.dumps(good).encode()
    sha = hashlib.sha256(raw).hexdigest()
    assert _vision_export_issue(raw, sha, fields, split="train") is None
    with pytest.raises(ValueError, match="changed"):
        _vision_export_issue(raw + b" ", sha, fields, split="train")
    incomplete = {**good, "pictures": [], "gt": None}
    rows = raw + b"\n" + json.dumps(incomplete).encode()
    issue = _vision_export_issue(
        rows,
        hashlib.sha256(rows).hexdigest(),
        fields,
        split="val",
    )
    assert (
        issue
        and "val_messages.jsonl 第 2 行" in issue
        and "pictures" in issue
        and "gt" in issue
    )
    edges.append({**edges[0], "source": "other"})
    assert not train_reader_fields(runtime)


def test_tracer_directory_reads_media_and_pins_fixed_validation(tmp_path: Path):
    batch = tmp_path / "batch"
    batch.mkdir()
    source = batch / "group.png"
    Image.new("RGB", (2, 2), "green").save(source)
    _jsonl(batch / "train.jsonl", [{"task_id": "group", "images": ["group.png"]}])
    output = tmp_path / "run"
    output.mkdir()
    fixed = tmp_path / "fixed.jsonl"
    _jsonl(fixed, [_message("fixed text")])
    _jsonl(output / "train_messages.jsonl", [_message("question", [source])])
    (output / "val_messages.jsonl").write_bytes(fixed.read_bytes())

    result = _run(batch, output, "--fixed-validation", str(fixed))
    assert result.returncode == 0, result.stderr
    summary = json.loads((output / "verification.json").read_bytes())
    assert summary["source_kind"] == "record_directory"
    assert summary["train_rows"] == summary["val_rows"] == 1

    _jsonl(fixed, [_message("changed")])
    assert "Fixed train-time validation has changed" in (
        _run(batch, output, "--fixed-validation", str(fixed)).stderr
    )


@pytest.mark.parametrize("bad_split", ["train", "val", None])
def test_cpu_reader_checks_every_column_of_both_splits(
    tmp_path, bad_split, train_reader_probe
):
    source = tmp_path / "source.jsonl"
    output = tmp_path / "replay"
    output.mkdir()
    _jsonl(source, [{"text": "train"}, {"text": "val"}])
    for split in ("train", "val"):
        row = _message(split)
        if bad_split == split:
            row["unused_metadata"] = 2**80
        _jsonl(output / f"{split}_messages.jsonl", [row])
    paths = DatasetReplayPaths("/source.jsonl", "/source.jsonl", "/replay")
    result = subprocess.run(
        paths.verification_command(str(tmp_path)), capture_output=True, text=True
    )
    if bad_split:
        assert result.returncode != 0
        assert f"reader_probe_schema_{bad_split}" in result.stderr
    else:
        result.check_returncode()
        proof = json.loads(_finish_live_verification(result.stdout))
        assert proof["train_reader_probe"] == train_reader_probe.model_dump()
        assert proof["train_rows"] == proof["val_rows"] == 1
