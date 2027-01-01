from __future__ import annotations

import csv
import json
import subprocess
import sys
from email.parser import Parser
from io import StringIO
from pathlib import Path
from zipfile import ZipFile

from packaging.requirements import Requirement

from harness_adapter.pi_adapter import platform_helper_bundle as bundle


def test_helper_wheel_uses_configured_skills_directory(tmp_path, monkeypatch):
    skills = tmp_path / "agent-server/.agents/skills"
    verifier = skills / "data-processing/scripts/preparation/verify_training_splits.py"
    verifier.parent.mkdir(parents=True)
    verifier.write_bytes(b"# installed verifier\n")
    reader = skills / "inference-evaluation/scripts/evaluate_inference.py"
    reader.parent.mkdir(parents=True)
    reader.write_bytes(b"# installed reader\n")
    monkeypatch.setenv("PYROMIND_SKILLS_PATH", str(skills))
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
from pathlib import Path
from harness_adapter.pi_adapter import platform_helper_bundle

platform_helper_bundle.build_platform_helper_wheel(Path.cwd())
""",
        ],
        cwd=tmp_path,
        check=True,
    )
    with ZipFile(next(tmp_path.glob("*.whl"))) as archive:
        assert (
            archive.read("pyromind_common/platform/_training_verifier.py")
            == verifier.read_bytes()
        )
        assert (
            archive.read("pyromind_common/platform/_inference_reader.py")
            == reader.read_bytes()
        )


def test_helper_wheel_installs_and_imports_without_host_packages(tmp_path):
    wheel = bundle.build_platform_helper_wheel(tmp_path / "wheels")
    installed = tmp_path / "installed"
    installed.mkdir()
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-index",
            "--no-deps",
            "--disable-pip-version-check",
            "--target",
            str(installed),
            str(wheel.path),
        ],
        cwd=installed,
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    with ZipFile(wheel.path) as archive:
        modules = sorted(
            ".".join(Path(name).with_suffix("").parts)
            for name in archive.namelist()
            if name.startswith("pyromind_common/platform/")
            and name.endswith(".py")
            and not name.endswith("/__init__.py")
        )
    assert "pyromind_common.platform.workflow_replay" in modules
    assert "pyromind_common.platform.extract_zip" not in modules
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import importlib
import json
import sys
from pathlib import Path

import pyromind_common
from pyromind_common.platform import workflows

root = Path.cwd().resolve()
assert Path(pyromind_common.__file__).resolve().is_relative_to(root)
for name in json.loads(sys.argv[1]):
    module = importlib.import_module(name)
    assert Path(module.__file__).resolve().is_relative_to(root), name
# The lazy parser import must work in the installed wheel, without Host files.
from pyromind_common.platform.rule_reward import numbered_xyxy_reward_source
reward = {}
exec(numbered_xyxy_reward_source(
    ["open", "short"], no_defect="无缺陷模板", iou_threshold=0.5,
), reward)
label = "0. open xyxy=[1.00, 2.00, 25.00, 32.00]"
other = label.replace("open", "short")
assert reward["business_reward"]([label, label], [label, other]) == [1.0, 0.0]
source = {"name": "installed", "execution_argos": []}
prepared = workflows.prepare_debug_workflow(source)
assert prepared["execution_argos"] == [{"execution_mode": "test"}]
assert source["execution_argos"] == []
from PIL import Image
from pyromind_common.platform.training_data import (
    TrainingDataSpec, check_grpo_epoch, inspect_training_model, verify_training_data,
)
assert check_grpo_epoch(train_rows=1050, batch_size=2, grad_accum=16,
                        data_parallel=1, num_generations=4)["tail_prompts"] == 2
base = root / "base"
base.mkdir()
(base / "config.json").write_text('{"model_type":"vision"}')
(base / "model.safetensors").write_bytes(b"test")
(base / "chat_template.json").write_text('{"chat_template":"test"}')
evidence = inspect_training_model("/workspace/base", mount=str(root))
assert evidence["template_sources"] == ["chat_template.json"]
Image.new("RGB", (2, 2)).save(root / "image.png")
from pyromind_common.platform.token_budget import check_token_budget, plan_token_budget
cases = root / "eval.jsonl"
cases.write_text(json.dumps({"q": "inspect", "media": [{"url": "image.png"}]}))
budget = plan_token_budget(
    stage="Eval", model="", datasets={cases: 0}, mount=str(root), reserve=256,
    fields={"user_prompt_field": "q", "media_field": "media"},
)
assert budget["source"] == "estimated"
check_token_budget(
    stage="Eval", model="", datasets={cases: 0}, mount=str(root),
    capacity=budget["suggested"]["max_model_len"], reserve=256,
    fields={"user_prompt_field": "q", "media_field": "media"},
)
row = {"images": ["image.png"], "question": "Inspect", "answer": "OK"}
(root / "train.jsonl").write_text(json.dumps(row))
spec = TrainingDataSpec(
    splits={"train": "/workspace/train.jsonl"},
    train_fields={"image_field": "images", "user_prompt_field": "question",
                  "assistant_response_field": "answer"},
    split_unit="record",
)
assert verify_training_data(spec, str(root))["image_validation"] == "decoded"
for name in sys.modules:
    for forbidden in (
        "pyromind_common.tools",
        "pyromind_common.sdk",
        "pyromind_runtime",
        "pyromind_agent_server",
        "harness_adapter",
        "litellm",
        "pyarrow",
    ):
        assert name != forbidden and not name.startswith(forbidden + "."), name
""",
            json.dumps(modules),
        ],
        cwd=installed,
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_helper_wheel_metadata_and_record_are_complete(tmp_path):
    wheel = bundle.build_platform_helper_wheel(tmp_path)
    with ZipFile(wheel.path) as archive:
        metadata_path = next(
            name for name in archive.namelist() if name.endswith(".dist-info/METADATA")
        )
        metadata = Parser().parsestr(archive.read(metadata_path).decode())
        assert metadata["Name"] == "pyromind-platform-helpers"
        assert metadata["Version"] == wheel.version
        dependencies = {
            Requirement(value).name for value in metadata.get_all("Requires-Dist", [])
        }
        assert {
            "pyromind-sdk",
            "httpx",
            "pydantic",
            "requests",
            "Pillow",
        } <= dependencies
        assert not dependencies & {
            "pyromind-common",
            "pyromind-runtime",
            "pyromind-agent-server",
            "harness-adapter",
            "litellm",
            "pyarrow",
        }
        record_path = metadata_path.removesuffix("METADATA") + "RECORD"
        records = list(csv.reader(StringIO(archive.read(record_path).decode())))
        assert {row[0] for row in records} == set(archive.namelist())


def test_helper_wheel_version_changes_with_source_bytes(tmp_path, monkeypatch):
    original = bundle.files("pyromind_common")
    copied = tmp_path / "source"
    for relative in bundle.HELPER_SOURCE_FILES:
        destination = copied / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(original.joinpath(relative).read_bytes())
    monkeypatch.setattr(bundle, "files", lambda package: copied)
    first = bundle.build_platform_helper_wheel(tmp_path / "first")
    repeated = bundle.build_platform_helper_wheel(tmp_path / "repeated")
    assert repeated.version == first.version
    workflow = copied / "platform/workflows.py"
    changed_source = workflow.read_bytes() + b"\nBUNDLE_VARIANT = 'updated'\n"
    workflow.write_bytes(changed_source)

    changed = bundle.build_platform_helper_wheel(tmp_path / "changed")

    assert changed.version != first.version
    with ZipFile(changed.path) as archive:
        assert archive.read("pyromind_common/platform/workflows.py") == changed_source

    verifier = tmp_path / "verifier.py"
    verifier.write_bytes(bundle.VERIFIER.read_bytes() + b"\n# verifier revision\n")
    monkeypatch.setattr(bundle, "VERIFIER", verifier)
    revised = bundle.build_platform_helper_wheel(tmp_path / "revised")
    assert revised.version != changed.version
    with ZipFile(revised.path) as archive:
        assert (
            archive.read("pyromind_common/platform/_training_verifier.py")
            == verifier.read_bytes()
        )
