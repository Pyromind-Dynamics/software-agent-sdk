"""Prepare a Studio Reward factory with an explicit Judge configuration."""

from __future__ import annotations

import hashlib
import json
from collections.abc import MutableMapping
from pathlib import Path
from typing import Any

from pyromind_common.platform.credentials import (
    dataflow_environment,
    frozen_judge_profile,
)
from pyromind_common.platform.preparation import StagingDirectory


REWARD_FACTORY_FILENAME = "pyromind_reward_worker.py"
REWARD_FACTORY_SOURCE = """\
import base64
import hashlib
import importlib.util
import io
import os
import sys
import threading
from contextlib import contextmanager
from functools import wraps

_LOCK = threading.RLock()


def _image_reference(value):
    if value is None:
        return None
    if isinstance(value, (str, os.PathLike)):
        return os.fspath(value)
    if isinstance(value, (list, tuple)):
        return [_image_reference(item) for item in value]
    from PIL import Image

    if isinstance(value, Image.Image):
        buffer = io.BytesIO()
        value.save(buffer, format="PNG")
        return (
            "data:image/png;base64,"
            + base64.b64encode(buffer.getvalue()).decode("ascii")
        )
    return value


@contextmanager
def _environment(values):
    with _LOCK:
        previous = {name: os.environ.get(name) for name in values}
        os.environ.update(values)
        try:
            yield
        finally:
            for name, value in previous.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value


def build_reward(entry, environment):
    path, name = entry.rsplit(":", 1)
    module_name = "frozen_training_reward_" + hashlib.sha256(path.encode()).hexdigest()
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    with _environment(environment):
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
    score = getattr(module, name)

    @wraps(score)
    def reward(*args, **kwargs):
        if "images" in kwargs:
            kwargs["images"] = _image_reference(kwargs["images"])
        if kwargs.get("cases") is not None:
            kwargs["cases"] = [
                {**case, "images": _image_reference(case["images"])}
                if "images" in case else case
                for case in kwargs["cases"]
            ]
        with _environment(environment):
            return score(*args, **kwargs)

    return reward
"""


def prepare_training_reward(
    *, entry: str, manifest_sha256: str, staging: StagingDirectory
) -> dict[str, str]:
    """Return Custom Reward node fields for the frozen entry and its Judge.

    Studio persists the returned factory kwargs, including the Judge API key.
    The generated Python file contains only the adapter code.
    """
    manifest = Path(entry.rsplit(":", 1)[0]).with_name("manifest.json")
    profile = frozen_judge_profile(manifest, manifest_sha256)
    if profile is None:
        return {"entry": entry, "kwargs": ""}
    values = dataflow_environment(profile)
    environment = {
        name: values.get(name, "")
        for name in ("DF_API_URL", "DF_API_BASE_URL", "DF_MODEL_NAME", "DF_API_KEY")
    }
    staging.local.mkdir(parents=True, exist_ok=True)
    (staging.local / REWARD_FACTORY_FILENAME).write_text(REWARD_FACTORY_SOURCE)
    return {
        "entry": f"{staging.storage}/{REWARD_FACTORY_FILENAME}:build_reward",
        "kwargs": json.dumps({"entry": entry, "environment": environment}),
    }


def bind_training_rewards(workflow: dict[str, Any]) -> None:
    """Bind frozen Judges in the actual transport graph before Studio creation."""
    for node in workflow.get("nodes", []):
        data = node.get("data", {})
        config = data.get("config", {})
        entry = config.get("entry")
        if (
            data.get("nodeType") == "RewardItemBuilderCustomNode"
            and isinstance(entry, str)
            and entry.endswith(f"/{REWARD_FACTORY_FILENAME}:build_reward")
        ):
            Path(entry.rsplit(":", 1)[0]).write_text(REWARD_FACTORY_SOURCE)
            continue
        if (
            data.get("nodeType") != "RewardItemBuilderCustomNode"
            or not isinstance(entry, str)
            or not entry.endswith(":studio_reward")
            or config.get("kwargs")
        ):
            continue
        script = Path(entry.rsplit(":", 1)[0])
        manifest = script.with_name("manifest.json")
        if not manifest.is_file():
            continue
        manifest_bytes = manifest.read_bytes()
        definition = json.loads(manifest_bytes)
        if definition.get("judge_kind") not in {
            "llm",
            "hybrid",
        } or script.name not in definition.get("files", {}):
            continue
        directory = script.parent.parent / "training-runtime"
        config.update(
            prepare_training_reward(
                entry=entry,
                manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
                staging=StagingDirectory(local=directory, storage=str(directory)),
            )
        )


def portable_reward_config(config: MutableMapping[str, Any]) -> None:
    """Keep the frozen scoring identity when archiving a bound factory graph."""
    entry = config.get("entry")
    if isinstance(entry, str) and entry.endswith(
        f"/{REWARD_FACTORY_FILENAME}:build_reward"
    ):
        parameters = json.loads(config["kwargs"])
        config["entry"] = parameters["entry"]
        config["kwargs"] = ""
    elif isinstance(entry, str) and entry.endswith(":studio_reward"):
        config.setdefault("kwargs", "")
