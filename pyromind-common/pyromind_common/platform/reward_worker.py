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
    # Keep the raw aliases even for structured labels. Only explicit objects add fields.
    return [
        {**(gt if isinstance(gt, dict) else {}),
         "gt": gt, "reference": gt, "sample": {"gt": gt}}
        for gt in labels
    ]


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
    # Frozen adapters hide the original signature behind (completions, *args, **kwargs).
    if (inspect.isfunction(contract)
            and contract.__qualname__ == "_training_callback.<locals>.call"):
        contract = inspect.getclosurevars(contract).nonlocals.get("score", contract)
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


# The ordinary worker is a pinned replay asset. Keep the opt-in monitor in
# a separate directory and never rewrite that asset for historical runs.
_GRPO_MONITOR = """
import math

_score_factory = build_reward


def build_reward(entry, environment):
    score = _score_factory(entry, environment)

    @wraps(score)
    def checked(*args, **kwargs):
        state = kwargs.get("trainer_state")
        step = getattr(state, "global_step", None)
        history = getattr(state, "log_history", None)
        if type(step) is not int or not isinstance(history, list):
            raise RuntimeError("GRPO guard requires trainer_state with optimizer logs")
        if 0 < step <= ZERO_SIGNAL_STEPS:
            rows = {}
            for row in history:
                if "step" in row and "reward" in row:
                    rows[row["step"]] = row
            zero = True
            for i in range(1, step + 1):
                for key in ("reward", "reward_std", "grad_norm"):
                    value = rows.get(i, {}).get(key)
                    if type(value) not in (int, float):
                        raise RuntimeError(
                            f"GRPO guard: missing {key} at optimizer step {i}"
                        )
                    if not math.isfinite(value):
                        raise RuntimeError(
                            f"GRPO guard: non-finite {key} at optimizer step {i}"
                        )
                    zero = zero and value == 0
            if zero and step == ZERO_SIGNAL_STEPS:
                raise RuntimeError(
                    f"GRPO guard: zero signal for first {step} optimizer steps"
                )
        return score(*args, **kwargs)

    return checked
"""


def _factory_source(steps: int | None) -> str:
    if steps is None:
        return REWARD_FACTORY_SOURCE
    if type(steps) is not int or not 1 <= steps <= 100:
        raise ValueError("Invalid GRPO monitoring window")
    return REWARD_FACTORY_SOURCE + f"\nZERO_SIGNAL_STEPS = {steps}\n" + _GRPO_MONITOR


_FACTORY_DIGEST = hashlib.sha256(REWARD_FACTORY_SOURCE.encode()).hexdigest()
# The unversioned path can also contain a freshly staged worker.
_FACTORY_VERSION = "v3"
_REPLAY_FACTORIES = {
    _FACTORY_VERSION: {_FACTORY_DIGEST},
    "v2": {"813ea77778ebefddd118a88f8b4756b0978e6d4389c172ae200b0f546cc6e27a"},
    "": {
        _FACTORY_DIGEST,
        "9cf857587036a59a3b6f89e99600c6ab3f1bd588923a83008303bfa9c9e0ec5e",
    },
}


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
    *,
    entry: str,
    manifest_sha256: str,
    staging: StagingDirectory,
    zero_signal_steps: int | None = None,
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
    (staging.local / REWARD_FACTORY_FILENAME).write_text(
        _factory_source(zero_signal_steps)
    )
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
    if str(script.with_name("manifest.json")) not in assets:
        return
    for version, digests in _REPLAY_FACTORIES.items():
        worker = directory / version / REWARD_FACTORY_FILENAME
        if str(worker) not in assets:
            continue
        if assets[str(worker)] not in digests or config.get("kwargs"):
            raise ValueError("Frozen Reward adapter or parameters differ from the SDK")
        config.update(_factory_config(entry, str(worker.parent), {}))
        return


def frozen_task_prompt(
    config: dict[str, Any], expected_manifest: str | None = None
) -> str | None:
    """Read the reviewed instruction, including for an already bound Reward."""
    entry = config.get("entry")
    if isinstance(entry, str) and entry.endswith(
        f"/{REWARD_FACTORY_FILENAME}:build_reward"
    ):
        entry = json.loads(config["kwargs"])["entry"]
    if not isinstance(entry, str) or not entry.endswith(":studio_reward"):
        return None
    script = Path(entry.rsplit(":", 1)[0])
    manifest = script.with_name("manifest.json")
    if not manifest.is_file():
        return None
    content = manifest.read_bytes()
    if expected_manifest and hashlib.sha256(content).hexdigest() != expected_manifest:
        raise ValueError("GRPO Reward differs from the approved Project manifest")
    files = json.loads(content).get("files", {})
    if script.name not in files or "task_prompt.md" not in files:
        return None
    prompt = script.with_name("task_prompt.md").read_bytes()
    if hashlib.sha256(prompt).hexdigest() != files["task_prompt.md"]:
        raise ValueError("Frozen Reward member digest changed: task_prompt.md")
    return " ".join(prompt.decode().split())


def bind_training_rewards(
    workflow: dict[str, Any], *, zero_signal_steps: int | None = None
) -> None:
    """Bind frozen Rewards in the transport graph before Studio creation."""
    guarded = False
    for node in workflow.get("nodes", []):
        data = node.get("data", {})
        config = data.get("config", {})
        entry = config.get("entry")
        if (
            data.get("nodeType") == "RewardItemBuilderCustomNode"
            and isinstance(entry, str)
            and entry.endswith(f"/{REWARD_FACTORY_FILENAME}:build_reward")
        ):
            worker = Path(entry.rsplit(":", 1)[0])
            if zero_signal_steps is not None or worker.parent.name.startswith("guard-"):
                raise ValueError(
                    "Use the original approved Reward entry for monitored GRPO"
                )
            # Re-submission must not upgrade an already bound, archived worker.
            declaration = (workflow.get("extra") or {}).get(
                REPLAY_DECLARATION_KEY
            ) or {}
            pinned = declaration.get("assets", {}).get(str(worker))
            digest = hashlib.sha256(worker.read_bytes()).hexdigest()
            if (pinned is not None and digest != pinned) or not any(
                digest in accepted for accepted in _REPLAY_FACTORIES.values()
            ):
                raise ValueError("Frozen Reward adapter digest changed")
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
        directory = script.parent.parent / "training-runtime" / _FACTORY_VERSION
        if zero_signal_steps is not None:
            directory = directory / f"guard-{zero_signal_steps}"
        manifest_digest = hashlib.sha256(manifest_bytes).hexdigest()
        declaration = (workflow.get("extra") or {}).get(REPLAY_DECLARATION_KEY)
        if definition["judge_kind"] == "code" and declaration is not None:
            assets = declaration.setdefault("assets", {})
            for path, digest in (
                (manifest, manifest_digest),
                (
                    directory / REWARD_FACTORY_FILENAME,
                    hashlib.sha256(
                        _factory_source(zero_signal_steps).encode()
                    ).hexdigest(),
                ),
            ):
                if assets.setdefault(str(path), digest) != digest:
                    raise ValueError(f"Frozen Reward replay asset changed: {path.name}")
        config.update(
            prepare_training_reward(
                entry=entry,
                manifest_sha256=manifest_digest,
                staging=StagingDirectory(local=directory, storage=str(directory)),
                zero_signal_steps=zero_signal_steps,
            )
        )
        guarded = True
    if zero_signal_steps is not None and not guarded:
        raise ValueError("Cannot monitor GRPO without a bound frozen Reward")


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
