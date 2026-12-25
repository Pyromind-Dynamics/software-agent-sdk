import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from PIL import Image
from pyromind_sdk.client.studio import StudioClient
from pyromind_sdk.client.workflow import DslConverter

from pyromind_common.platform import (
    preparation as platform_preparation,
    workflows as platform_workflows,
)
from pyromind_common.platform.llm_config import (
    LLMConfigOptions,
    dataflow_command_node,
    dataflow_llm_config,
)
from pyromind_common.platform.preparation import (
    LocalDatasetExecutionError,
    LocalFiles,
    StagingDirectory,
    _prepare_local_dataset_runtime,
    _run_local_dataset_command,
    prepare_pipeline,
    run_pipeline_locally,
    verify_pipeline_locally,
)
from pyromind_common.platform.recipe import (
    VERIFIED_DATASET_SAMPLE,
    read_prepared_dataset_recipe,
)
from pyromind_common.platform.scene_options import PipelineOptions
from pyromind_runtime.application.sdk_execution_metadata import _verify_replay_command
from pyromind_runtime.domain.workflow_execution import DatasetRecipeReceipt


@pytest.mark.parametrize(
    ("sample_count", "uses_validation", "field", "original_task", "error"),
    [
        (2, True, "messages", "1547", None),
        (1, False, "messages", "1547", None),
        (1, True, "messages", "1547", "at least 2 rows"),
        (6, True, "messages", "1547", "1-5 manifest rows"),
        (2, True, "training_messages", "1547", "cannot read training_messages"),
        (2, True, "messages", None, None),
        (4, True, "adapted_messages", None, None),
        (6, True, "messages", None, "1-5 manifest rows"),
        (1, False, "vision", None, None),
        (1, False, "vision_source_mapping", None, None),
        (1, False, "vision_train_only", None, None),
        (1, False, "vision_missing_gt", None, "cannot read target"),
        (
            1,
            False,
            "vision_mixed_messages",
            None,
            "Incompatible Train reader types in messages",
        ),
        (
            1,
            False,
            "vision_optional_missing",
            None,
            "Optional-field export check failed",
        ),
        (
            1,
            False,
            "vision_optional_null",
            None,
            "Optional-field export check failed",
        ),
    ],
)
def test_local_replay_executes_frozen_recipe_and_only_marks_success(
    tmp_path,
    sdk_run_id,
    processing_scripts,
    sdk_model_profiles,
    monkeypatch,
    capsys,
    sample_count,
    uses_validation,
    field,
    original_task,
    error,
):
    mount = tmp_path.resolve()
    root = mount / "conversation"
    root.mkdir()
    staging = StagingDirectory(
        root / str(sdk_run_id), f"/workspace/conversation/{sdk_run_id}"
    )
    # Map the two production mount spellings into this test's isolated filesystem.
    monkeypatch.setattr(StagingDirectory, "mounted", lambda path: staging)
    monkeypatch.setattr(platform_preparation, "WORKSPACE_ROOT", str(mount))
    adapted = field == "adapted_messages"
    source = mount / ("raw-dataset" if adapted else "input.jsonl")
    if adapted:
        source.mkdir()
    vision = field.startswith("vision")
    optional_export = field.startswith("vision_optional_")
    source_rows = []
    for number in range(sample_count):
        row = {"id": number, "text": f"prompt {number}"}
        if vision:
            image = mount / f"image-{number}.png"
            Image.new("RGB", (2, 2), (number, 0, 0)).save(image)
            if field == "vision_source_mapping":
                row["media"] = [{"url": str(image)}]
            else:
                row["images"] = [str(image)]
        if optional_export:
            row["optional_info"] = "answer"
        source_rows.append(row)
    if adapted:
        pq.write_table(pa.Table.from_pylist(source_rows), source / "train.parquet")
    else:
        source.write_text("".join(json.dumps(row) + "\n" for row in source_rows))
    copy_script = (
        "import sys\nfrom pathlib import Path\n"
        "source, destination = map(Path, sys.argv[1:]); "
        "destination.write_bytes(source.read_bytes())\n"
    )
    prepare_script = copy_script
    if sample_count > 5:
        prepare_script = (
            "import sys\nfrom pathlib import Path\n"
            "source, destination = map(Path, sys.argv[1:])\n"
            "with source.open() as src, destination.open('w') as dst:\n"
            "    for _, line in zip(range(5), src): dst.write(line)\n"
        )
    elif adapted:
        prepare_script = (
            "import json, sys\nfrom pathlib import Path\n"
            "import pyarrow.parquet as pq\n"
            "source, destination = map(Path, sys.argv[1:])\n"
            "records = pq.read_table(source / 'train.parquet').to_pylist()\n"
            "lines = (json.dumps(row) + '\\n' for row in records)\n"
            "destination.write_text(''.join(lines))\n"
        )
    (root / "prepare.py").write_text(prepare_script)
    (root / "pipeline.py").write_text(
        "import os, sys\nassert os.environ.get('DF_API_KEY')\n"
        "print(os.environ['DF_API_KEY'])\n"
        "print(os.environ['DF_API_KEY'], file=sys.stderr)\n" + copy_script
    )
    if optional_export:
        metadata = {
            "output_format": "structured",
            "response_json_schema": {
                "type": "object",
                "required": ["text", "images"],
                "properties": {
                    "text": {"type": "string"},
                    "images": {"type": "array"},
                    "optional_info": {"type": ["string", "null"]},
                },
            },
        }
        with (root / "pipeline.py").open("a") as pipeline:
            pipeline.write(
                f"(destination.parent / 'runtime_metadata.json').write_text("
                f"{json.dumps(metadata)!r})\n"
            )
    target = (
        "    row['target'] = 'answer'\n"
        if field
        in {
            "vision",
            "vision_train_only",
            "vision_mixed_messages",
            "vision_source_mapping",
        }
        else ""
    )
    if field == "vision_optional_missing":
        target = "    row['target'] = row['optional_info']\n"
    elif field == "vision_optional_null":
        target = "    row['target'] = row.get('optional_info', 'answer').strip()\n"
    elif field == "vision_mixed_messages":
        target += (
            "    row['messages'] = [{'role': 'system', 'content': 'Inspect'}, "
            "{'role': 'user', 'content': [{'type': 'text', 'text': 'Inspect'}]}]\n"
        )
    image_export = (
        "    row['media'] = [item['url'] for item in row['media']]\n"
        if field == "vision_source_mapping"
        else "    row['media'] = row.pop('images')\n"
    )
    export_fields = (
        image_export + "    row['question'] = row['text']\n"
        "    row['instructions'] = ''\n" + target
        if vision
        else '    row["messages"] = [{"role": "user", "content": row["text"]},\n'
        '                       {"role": "assistant", "content": "answer"}]\n'
    )
    (root / "export.py").write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "assert 'DF_API_KEY' not in os.environ\n"
        "source, output = map(Path, sys.argv[1:])\n"
        "rows = []\n"
        "for line in source.read_text().splitlines():\n"
        "    row = json.loads(line)\n"
        + export_fields
        + "    rows.append(json.dumps(row) + '\\n')\n"
        "(output / 'train_messages.jsonl').write_text(rows[0])\n"
        + (
            "(output / 'val_messages.jsonl').write_text(''.join(rows[1:]))\n"
            if field != "vision_train_only"
            else ""
        )
    )
    real_process = subprocess.Popen

    def execute_in_test_mount(command, **kwargs):
        assert kwargs["start_new_session"]
        if command[-1] == "--prepare":
            assert "param" not in kwargs["env"]
            response = json.dumps({"ready": True, "interpreter": sys.executable})
            return real_process(
                [sys.executable, "-c", f"print({response!r})"], **kwargs
            )
        assert command[:2] == ["sh", "-c"]
        key = sdk_model_profiles["text"]["DF_API_KEY"]
        assert yaml.safe_load(kwargs["env"]["param"])["api_key"] == key
        assert key not in command[2]
        assert "PYROMIND_DATAFLOW_PROFILES" not in kwargs["env"]
        assert " -m venv " not in command[2]
        return real_process(
            [
                *command[:2],
                re.sub(r"(?<![\w/])/workspace\b", lambda _: str(mount), command[2]),
            ],
            **kwargs,
        )

    monkeypatch.setattr(subprocess, "Popen", execute_in_test_mount)

    def forbidden(*args, **kwargs):
        pytest.fail("Local proof must not call Studio or a platform validator")

    monkeypatch.setattr(httpx.Client, "send", forbidden)
    monkeypatch.setattr(StudioClient, "create", forbidden)
    options = PipelineOptions(
        script_path="pipeline.py",
        prepare_script_path="prepare.py",
        sft_export_script_path="export.py",
        input_path=f"/workspace/{source.name}",
        model_profile="text",
        llm_config=LLMConfigOptions(
            source="Custom"
            if original_task and field == "messages" and sample_count == 2
            else "TokenPlan"
        ),
        batch_label_source="dataset",
        replay_of_task_id=original_task,
    )

    train_fields = (
        {
            "image_field": "media",
            "user_prompt_field": "question",
            "assistant_response_field": "target",
            "system_prompt_field": "instructions",
        }
        if vision
        else {"messages_field": "messages" if adapted else field}
    )

    def execute(replay: bool = bool(original_task)):
        run = verify_pipeline_locally if replay else run_pipeline_locally
        return run(
            options,
            files=LocalFiles(root),
            staging=staging,
            runtime_dir=processing_scripts / "preparation",
            run_id=sdk_run_id,
            train_uses_validation=uses_validation,
            train_fields=train_fields,
            source_fields={
                "image_field": "media",
                "image_path_field": "url",
                "user_prompt_field": "text",
            }
            if field == "vision_source_mapping"
            else None,
        )

    marker = staging.local / "local-replay.json"
    if original_task is None:
        with pytest.raises(ValueError, match="requires an original task"):
            execute(replay=True)
        assert not staging.local.exists()
    if error:
        with pytest.raises(ValueError, match=error) as exc:
            execute()
        assert sdk_model_profiles["text"]["DF_API_KEY"] not in str(exc.value)
        assert sdk_model_profiles["text"]["DF_API_KEY"] not in capsys.readouterr().err
        if error.startswith("cannot read"):
            assert "at verification" in str(exc.value)
            assert isinstance(exc.value, LocalDatasetExecutionError)
            assert exc.value.exit_code == 1
        if optional_export or field == "vision_mixed_messages":
            assert isinstance(exc.value, LocalDatasetExecutionError)
            assert exc.value.stage == (
                "export_contract" if optional_export else "verification"
            )
            assert exc.value.exit_code == 1
            assert (staging.local / "train_messages.jsonl").is_file()
        assert not marker.exists()
        assert not (staging.local / VERIFIED_DATASET_SAMPLE).exists()
        if sample_count > 5:
            assert "before prepare" in str(exc.value)
            assert not (staging.local / "manifest.jsonl").exists()
        if error.endswith("rows"):
            assert not (staging.local / "processed.jsonl").exists()
        return
    outcome = execute()
    progress = capsys.readouterr().err
    stages = [
        line.split("stage=")[1].split()[0]
        for line in progress.splitlines()
        if line.startswith("PYROMIND_DATASET_PROGRESS ")
    ]
    assert stages == [
        "recipe_preparation",
        "runtime_preparation",
        "asset_verification",
        "input_preparation",
        "processing",
        "export",
        "verification",
        "export_contract",
        "completed",
    ]
    assert "exit=0" in progress
    assert (
        f"PYROMIND_DATASET_COUNTS source={sample_count} retained={sample_count} "
        f"train=1 val={sample_count - 1} unconsumed=0"
    ) in progress
    assert sdk_model_profiles["text"]["DF_API_KEY"] not in progress
    if original_task is None:
        assert isinstance(outcome, dict)
        assert not marker.exists()
        assert Path(outcome["output_dir"]) == staging.local
        if field == "messages" or adapted:
            monkeypatch.setattr(platform_workflows, "WORKSPACE_ROOT", str(mount))

            def full_graph(fields, *, mounted=True):
                full_id = uuid4()
                staged = prepare_pipeline(
                    options.model_copy(update={"input_path": "/workspace/full.jsonl"}),
                    files=LocalFiles(root),
                    staging=StagingDirectory(
                        (root if mounted else root / "detached") / str(full_id),
                        f"/workspace/conversation/{full_id}",
                    ),
                    runtime_dir=processing_scripts / "preparation",
                    run_id=full_id,
                    train_uses_validation=uses_validation,
                    train_fields=fields,
                )

                return DslConverter().from_python(staged.dsl, name=staged.name)

            workflow = full_graph(train_fields)
            platform_workflows._check_dataset_sample(workflow, outcome["output_dir"])
            with pytest.raises(ValueError, match="sample proof is missing"):
                platform_workflows._check_dataset_sample(workflow, root)
            changed = full_graph({"messages_field": "different_messages"})
            with pytest.raises(ValueError, match="recipe differs"):
                platform_workflows._check_dataset_sample(changed, outcome["output_dir"])
            detached = full_graph(train_fields, mounted=False)
            with pytest.raises(ValueError, match="missing or unreadable on Storage"):
                platform_workflows._check_dataset_sample(
                    detached, outcome["output_dir"]
                )
            command = dataflow_command_node(workflow)[1]["command"]
            receipt = read_prepared_dataset_recipe(command)
            assert receipt is not None
            assert '--prepared-manifest "$recipe_input"' in command
            if adapted:
                assert receipt.source_path == "/workspace/full.jsonl"
                verification = json.loads(
                    (staging.local / "verification.json").read_text()
                )
                assert verification["train_rows"] == 1
                assert verification["val_rows"] == 3
            asset = mount / receipt.assets[0].path.removeprefix("/workspace/")
            asset.write_text("changed after staging")
            with pytest.raises(ValueError, match="changed on Storage"):
                platform_workflows._check_dataset_sample(
                    workflow, outcome["output_dir"]
                )
        assert Path(outcome["train_path"]).is_file()
        if uses_validation:
            assert (
                outcome["validation_path"]
                and Path(outcome["validation_path"]).is_file()
            )
        else:
            assert outcome["validation_path"] is None
        persisted = json.dumps(outcome)
    else:
        assert isinstance(outcome, str) and Path(outcome) == marker
        persisted = marker.read_text()
    assert sdk_model_profiles["text"]["DF_API_KEY"] not in persisted
    result = json.loads(persisted)
    if original_task:
        workflow = result["workflow"]
    else:
        assert result["workflow_path"] == str(staging.local / "workflow.py")
        workflow = DslConverter().from_python(Path(result["workflow_path"]).read_text())
    config = dataflow_command_node(workflow)[1]
    builder = dataflow_llm_config(workflow)
    assert builder is not None
    if original_task:
        assert result["schema_version"] == 1
        assert result["run_id"] == str(sdk_run_id)
        assert "param" not in config
        if builder["source"] == "Custom":
            assert "api_key" not in builder
        else:
            assert builder["api_key"] == "Auto-fill"
    else:
        assert "param" not in config
        assert builder["api_key"] == "Auto-fill"
        assert "Replay requires 1-5 manifest rows" not in config["command"]
    assert "/target-workspace" in config["command"]
    assert ("--train-only" in config["command"]) is not uses_validation
    if field == "vision_train_only":
        assert not (staging.local / "val_messages.jsonl").exists()
        receipt = json.loads((staging.local / "verification.json").read_text())
        assert receipt["val_rows"] == 0 and receipt["val_sha256"] is None
    recipe = read_prepared_dataset_recipe(config["command"])
    assert recipe is not None and result["recipe"] == recipe.model_dump(mode="json")
    assert recipe.replay_of_task_id == original_task
    if field == "vision_source_mapping":
        assert recipe.source_fields == {
            "image_field": "media",
            "image_path_field": "url",
            "user_prompt_field": "text",
        }
    proof = json.loads((staging.local / "verification.json").read_text())
    assert proof["train_rows"] == 1 and proof["val_rows"] == sample_count - 1
    _verify_replay_command(
        workflow, DatasetRecipeReceipt.model_validate(result["recipe"])
    )
    with pytest.raises(FileExistsError):
        execute()


@pytest.fixture
def local_dataset_worker(tmp_path):
    script = tmp_path / "worker.py"
    script.write_text(
        "import os, time\n"
        "from pathlib import Path\n"
        "Path('worker.pid').write_text(str(os.getpid()))\n"
        "time.sleep(1.6)\n"
        "Path('unexpected-write').touch()\n"
        "time.sleep(10)\n"
    )
    return script


def assert_local_worker_stopped(directory):
    pid = int((directory / "worker.pid").read_text())
    deadline = time.monotonic() + 1
    while time.monotonic() < deadline:
        state = subprocess.run(
            ["ps", "-p", str(pid), "-o", "stat="],
            capture_output=True,
            text=True,
            check=False,
        )
        if state.returncode != 0 or state.stdout.strip().startswith("Z"):
            break
        time.sleep(0.02)
    else:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        pytest.fail(f"Local Dataset worker PID {pid} is still running")
    assert not (directory / "unexpected-write").exists()


@pytest.mark.parametrize("failure", ["execution_timeout", "runtime_timeout", "error"])
def test_local_dataset_failure_stops_the_process_tree(
    tmp_path, local_dataset_worker, monkeypatch, capsys, failure
):
    monkeypatch.setattr(
        "pyromind_common.platform.preparation.LOCAL_DATASET_STAGE_TIMEOUT", 1
    )
    environment = {"param": "dummy-secret-do-not-print"}
    if failure == "runtime_timeout":
        (tmp_path / "sandbox_sample.py").write_text(
            "import subprocess, sys\n"
            f"subprocess.run([sys.executable, {str(local_dataset_worker)!r}])\n"
        )
        with pytest.raises(LocalDatasetExecutionError) as caught:
            _prepare_local_dataset_runtime(
                runtime_dir=tmp_path,
                cwd=tmp_path,
                environment=environment,
                directory=tmp_path,
            )
        assert caught.value.stage == "runtime_preparation"
    else:
        worker_command = shlex.join([sys.executable, str(local_dataset_worker)])
        command = (
            "printf 'asset_verification\\nprocessing\\n' > local-stages.log; "
            'printf "%s\\n" "$param" >&2; '
            f"{worker_command} & wait"
        )
        if failure == "error":

            def read_error(_directory):
                raise OSError("Test progress read failure")

            monkeypatch.setattr(
                "pyromind_common.platform.preparation._local_dataset_stage_signals",
                read_error,
            )
        expected = OSError if failure == "error" else LocalDatasetExecutionError
        with pytest.raises(expected) as caught:
            _run_local_dataset_command(
                command,
                cwd=tmp_path,
                environment=environment,
                directory=tmp_path,
                started=time.monotonic(),
            )
        if failure == "execution_timeout":
            assert isinstance(caught.value, LocalDatasetExecutionError)
            assert caught.value.stage == "processing"
            assert caught.value.exit_code is None
            assert caught.value.output_dir == str(tmp_path)
            stderr = capsys.readouterr().err
            assert "stage=processing" in stderr
            assert f"logs_dir={tmp_path}" in stderr
            assert environment["param"] not in stderr + str(caught.value)
    assert_local_worker_stopped(tmp_path)


def test_local_dataset_sigterm_stops_the_process_tree(tmp_path, local_dataset_worker):
    shell = f"{shlex.join([sys.executable, str(local_dataset_worker)])} & wait"
    runner = (
        "import time\n"
        "from pathlib import Path\n"
        "from pyromind_common.platform.preparation import _run_local_dataset_command\n"
        f"_run_local_dataset_command({shell!r}, cwd=Path.cwd(), environment={{}}, "
        "directory=Path.cwd(), started=time.monotonic())\n"
    )
    parent = subprocess.Popen([sys.executable, "-c", runner], cwd=tmp_path)
    try:
        deadline = time.monotonic() + 4
        while not (tmp_path / "worker.pid").exists() and time.monotonic() < deadline:
            assert parent.poll() is None
            time.sleep(0.02)
        assert (tmp_path / "worker.pid").exists()
        parent.terminate()
        assert parent.wait(timeout=2) == 128 + signal.SIGTERM
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait()
    assert_local_worker_stopped(tmp_path)
