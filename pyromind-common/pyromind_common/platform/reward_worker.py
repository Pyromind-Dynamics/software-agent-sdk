"""Bind frozen Studio Rewards to training callbacks and optional Judge profiles."""

from __future__ import annotations

import ast
import hashlib
import json
from collections.abc import Mapping, MutableMapping
from pathlib import Path, PurePosixPath
from typing import Any

from pyromind_common.platform.credentials import (
    dataflow_environment,
    frozen_judge_profile,
)
from pyromind_common.platform.preparation import StagingDirectory
from pyromind_common.platform.workflow_replay import REPLAY_DECLARATION_KEY


REWARD_FACTORY_FILENAME = "pyromind_reward_worker.py"
REWARD_CALLBACK_SOURCE = """\
import inspect


def _assistant_text(value):
    if (isinstance(value, list) and len(value) == 1
            and isinstance(value[0], dict) and value[0].get("role") == "assistant"
            and isinstance(value[0].get("content"), str)):
        return value[0]["content"]
    return value


def _batch_cases(labels, size):
    if (not isinstance(labels, (tuple, list))
            or len(labels) != size
            or any(label is None for label in labels)):
        raise ValueError("Expected one ground truth per completion")
    return [{"gt": gt, "reference": gt, "sample": {"gt": gt}} for gt in labels]


def _training_callback(score, contract=None):
    params = inspect.signature(contract or score).parameters
    variadic = any(p.kind == p.VAR_KEYWORD for p in params.values())
    param = params.get("cases")
    if variadic and (param is None or param.default is not inspect.Parameter.empty):
        return score
    accepted = {
        name for name, p in params.items()
        if p.kind in (p.KEYWORD_ONLY, p.POSITIONAL_OR_KEYWORD)
    }

    def call(completions, *args, **kwargs):
        if "cases" in accepted:
            cases = kwargs.get("cases")
            if cases is None and not args:
                labels = kwargs.get("ground_truth")
                if labels is None:
                    labels = kwargs.get("gt")
                if labels is not None:
                    kwargs["cases"] = _batch_cases(labels, len(completions))
            elif cases is not None and len(cases) != len(completions):
                raise ValueError("Expected one case per completion")
            completions = [_assistant_text(value) for value in completions]
        if not variadic:
            kwargs = {key: value for key, value in kwargs.items() if key in accepted}
        return score(completions, *args, **kwargs)

    return call
"""

REWARD_FACTORY_SOURCE = (
    """\
import base64
import hashlib
import importlib.util
import io
import os
import sys
import threading
from contextlib import contextmanager
from functools import wraps

"""
    + REWARD_CALLBACK_SOURCE
    + """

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
    # Older verified entries forward **kwargs to a narrower frozen callback.
    contract = vars(module).get("_SCORE") if path.endswith("/studio_entry.py") else None
    invoke = _training_callback(score, contract)
    @wraps(score)
    def reward(*args, **kwargs):
        if not environment:
            return invoke(*args, **kwargs)
        if "images" in kwargs:
            kwargs["images"] = _image_reference(kwargs["images"])
        if kwargs.get("cases") is not None:
            kwargs["cases"] = [
                {**case, "images": _image_reference(case["images"])}
                if "images" in case else case
                for case in kwargs["cases"]
            ]
        with _environment(environment):
            return invoke(*args, **kwargs)

    return reward
"""
)


_FACTORY_DIGEST = hashlib.sha256(REWARD_FACTORY_SOURCE.encode()).hexdigest()


def _check_frozen_callback(script: Path, files: dict[str, str]) -> None:
    source = script.with_name("reward.py") if "reward.py" in files else script
    contents = {path: path.read_bytes() for path in {script, source}}
    for path, data in contents.items():
        if hashlib.sha256(data).hexdigest() != files[path.name]:
            raise ValueError(f"Frozen Reward member digest changed: {path.name}")
    # Preflight the signature without importing project code into the submitter.
    tree = ast.parse(contents[source], filename=str(source))
    for fn in tree.body:
        if isinstance(fn, ast.FunctionDef) and fn.name == "studio_reward":
            args = fn.args
            positional = args.posonlyargs + args.args
            required = len(positional) - len(args.defaults)
            if (positional or args.vararg) and min(
                len(args.posonlyargs), required
            ) <= 1:
                return
    raise ValueError("Frozen studio_reward must accept a completions batch")


def prepare_training_reward(
    *, entry: str, manifest_sha256: str, staging: StagingDirectory
) -> dict[str, str]:
    """Return Custom Reward node fields for the frozen entry and its Judge.

    Studio persists the returned factory kwargs, including the Judge API key.
    The generated Python file contains only the adapter code.
    """
    script = Path(entry.rsplit(":", 1)[0])
    manifest = script.with_name("manifest.json")
    profile = frozen_judge_profile(manifest, manifest_sha256)
    definition = json.loads(manifest.read_bytes())
    files = definition.get("files", {})
    if script.name in files:
        _check_frozen_callback(script, files)
    environment: dict[str, str] = {}
    if profile is not None:
        values = dataflow_environment(profile)
        environment = {
            name: values.get(name, "")
            for name in ("DF_API_URL", "DF_API_BASE_URL", "DF_MODEL_NAME", "DF_API_KEY")
        }
    elif definition.get("judge_kind") != "code" or script.name not in files:
        return {"entry": entry, "kwargs": ""}
    staging.local.mkdir(parents=True, exist_ok=True)
    (staging.local / REWARD_FACTORY_FILENAME).write_text(REWARD_FACTORY_SOURCE)
    return _factory_config(entry, staging.storage, environment)


def _factory_config(
    entry: str, directory: str, environment: dict[str, str]
) -> dict[str, str]:
    return {
        "entry": f"{directory}/{REWARD_FACTORY_FILENAME}:build_reward",
        "kwargs": json.dumps({"entry": entry, "environment": environment}),
    }


def bind_replay_code_reward(config: dict[str, Any], assets: Mapping[str, str]) -> None:
    """Restore only the SDK adapter pinned alongside a frozen code Reward."""
    entry = config["entry"]
    script = PurePosixPath(entry.rsplit(":", 1)[0])
    directory = script.parent.parent / "training-runtime"
    worker = str(directory / REWARD_FACTORY_FILENAME)
    if worker not in assets or str(script.with_name("manifest.json")) not in assets:
        return
    if assets[worker] != _FACTORY_DIGEST or config.get("kwargs"):
        raise ValueError("Frozen Reward adapter or parameters differ from the SDK")
    config.update(_factory_config(entry, str(directory), {}))


def bind_training_rewards(workflow: dict[str, Any]) -> None:
    """Bind frozen Rewards in the transport graph before Studio creation."""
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
            "code",
            "llm",
            "hybrid",
        } or script.name not in definition.get("files", {}):
            continue
        directory = script.parent.parent / "training-runtime"
        manifest_digest = hashlib.sha256(manifest_bytes).hexdigest()
        declaration = (workflow.get("extra") or {}).get(REPLAY_DECLARATION_KEY)
        if definition["judge_kind"] == "code" and declaration is not None:
            assets = declaration.setdefault("assets", {})
            for path, digest in (
                (manifest, manifest_digest),
                (directory / REWARD_FACTORY_FILENAME, _FACTORY_DIGEST),
            ):
                if assets.setdefault(str(path), digest) != digest:
                    raise ValueError(f"Frozen Reward replay asset changed: {path.name}")
        config.update(
            prepare_training_reward(
                entry=entry,
                manifest_sha256=manifest_digest,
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
