import json
import re
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

from PIL import Image
from pyromind_sdk.client.workflow import DslConverter

from pyromind_common.platform import preparation
from pyromind_common.platform.preparation import LocalFiles, StagingDirectory
from pyromind_common.platform.scene_options import PipelineOptions
from pyromind_runtime.application.sdk_execution_metadata import _verify_replay_command
from pyromind_runtime.domain.workflow_execution import DatasetRecipeReceipt


PREFIX = "Answer the statement with True or False.\nStatement: "


def test_complete_conversion_with_wrapped_prompt_fixed_split_and_directory_source(
    tmp_path, monkeypatch, processing_scripts
):
    mount = tmp_path.resolve()
    root = mount / "conversation"
    root.mkdir()
    dataset = mount / "dataset"
    (dataset / "splits").mkdir(parents=True)
    image = dataset / "shared.png"
    Image.new("RGB", (2, 2), "red").save(image)

    def records(start, count):
        return [
            {
                "id": str(i),
                "media": [{"url": str(image)}],
                "prompt": f"statement {i}",
                "answer": "True",
            }
            for i in range(start, start + count)
        ]

    train = dataset / "splits/train.jsonl"
    val = dataset / "splits/dev.jsonl"
    train.write_text("".join(json.dumps(row) + "\n" for row in records(0, 3)))
    val.write_text("".join(json.dumps(row) + "\n" for row in records(3, 2)))
    original = {path: path.read_bytes() for path in (train, val)}
    (root / "prepare.py").write_text(
        "import sys\nfrom pathlib import Path\n"
        "src, dest = map(Path, sys.argv[1:])\n"
        "if src.is_dir(): src = src / 'splits/train.jsonl'\n"
        "dest.write_bytes(src.read_bytes())\n"
    )
    (root / "process.py").write_text(
        "import sys\nfrom pathlib import Path\n"
        "src, dest = map(Path, sys.argv[1:])\ndest.write_bytes(src.read_bytes())\n"
    )
    (root / "export.py").write_text(
        "import json, sys\nfrom pathlib import Path\n"
        f"prefix = {PREFIX!r}\n"
        "def export(src, dest):\n"
        "    with open(src) as f, open(dest, 'w') as out:\n"
        "        for line in f:\n"
        "            row = json.loads(line)\n"
        "            result = {'images': [m['url'] for m in row['media']],\n"
        "                      'user_prompt': prefix + row['prompt'],\n"
        "                      'response': row['answer']}\n"
        "            out.write(json.dumps(result) + '\\n')\n"
        "output = Path(sys.argv[2])\n"
        "export(sys.argv[1], output / 'train_messages.jsonl')\n"
        "export(sys.argv[3], output / 'val_messages.jsonl')\n"
    )
    monkeypatch.setattr(preparation, "WORKSPACE_ROOT", str(mount))
    monkeypatch.setattr(
        StagingDirectory,
        "mounted",
        lambda path: StagingDirectory(
            path, "/workspace/" + path.relative_to(mount).as_posix()
        ),
    )
    monkeypatch.setattr(
        preparation, "_prepare_local_dataset_runtime", lambda **kw: sys.executable
    )
    popen = subprocess.Popen

    def mounted_process(command, **kwargs):
        return popen(
            [
                *command[:2],
                re.sub(
                    r"(?<![\w/])/(?:target-workspace|workspace)\b",
                    lambda _: str(mount),
                    command[2],
                ),
            ],
            **kwargs,
        )

    monkeypatch.setattr(subprocess, "Popen", mounted_process)
    source_fields = {
        "image_field": "media",
        "image_path_field": "url",
        "user_prompt_field": "prompt",
        "assistant_response_field": "answer",
        "user_prompt_template": PREFIX + "{value}",
        "records_path": "splits/train.jsonl",
    }
    fields = {
        "image_field": "images",
        "user_prompt_field": "user_prompt",
        "assistant_response_field": "response",
    }
    for source in ("/workspace/dataset/splits/train.jsonl", "/workspace/dataset"):
        run_id = uuid4()
        output = root / str(run_id)
        result = preparation.run_pipeline_locally(
            PipelineOptions(
                input_path=source,
                prepare_script_path="prepare.py",
                script_path="process.py",
                sft_export_script_path="export.py",
                fixed_validation_path="/workspace/dataset/splits/dev.jsonl",
                batch_label_source="collection",
                model_profile="none",
                python_only=True,
            ),
            files=LocalFiles(root),
            staging=StagingDirectory.mounted(output),
            runtime_dir=processing_scripts / "preparation",
            run_id=run_id,
            train_fields=fields,
            source_fields=source_fields,
        )
        receipt = json.loads((output / "verification.json").read_text())
        assert (receipt["train_rows"], receipt["val_rows"]) == (3, 2)
        recipe = DatasetRecipeReceipt.model_validate(result["recipe"])
        assert recipe.source_fields == source_fields
        dsl = Path(result["workflow_path"]).read_text()
        _verify_replay_command(DslConverter().from_python(dsl), recipe)
    assert all(path.read_bytes() == content for path, content in original.items())
