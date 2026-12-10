from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from pyromind_common.storage.atomic import _atomic_write_json
from pyromind_common.tools.utils.platform_env import platform_cluster_route
from pyromind_runtime.domain.content import ContentBlock, JsonObject
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.events import HarnessEvent
from pyromind_runtime.domain.persisted_payload import validate_persisted_payload
from pyromind_runtime.domain.user_input import PendingUserInput
from pyromind_runtime.ports.harness import SessionSpec


def session_extra(extra: JsonObject) -> JsonObject:
    result: JsonObject = {}
    raw = extra.get("sandbox")
    if isinstance(raw, dict):
        allowed: JsonObject = {
            name: value
            for name, value in raw.items()
            if name in {"image", "cpu", "memory", "gpu", "gpu_card"}
            and isinstance(value, str)
        }
        if allowed:
            result["sandbox"] = allowed
    default_image = extra.get("sandbox_default_image")
    if isinstance(default_image, str):
        result["sandbox_default_image"] = default_image
    validate_persisted_payload(result)
    return result


class SessionRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    spec: SessionSpec
    cluster: str
    thread_id: str | None = None
    active_run: str | None = None
    active_turn: str | None = None
    active_user_input: tuple[ContentBlock, ...] | None = None
    last_run: str | None = None
    last_status: str | None = None
    pending_completion: HarnessEvent | None = None
    pending_context: str = ""
    queued_inputs: dict[str, str] = Field(default_factory=dict)
    queued_user_inputs: dict[str, tuple[ContentBlock, ...]] = Field(
        default_factory=dict
    )
    previous_threads: tuple[str, ...] = ()
    automatic_turns_suspended: bool = False
    pending_inputs: dict[str, PendingUserInput] = Field(default_factory=dict)
    pending_permissions: dict[str, str] = Field(default_factory=dict)

    def authorize(self, context: RequestContext) -> None:
        if (
            self.spec.user_id != context.user_id
            or self.spec.profile_id != context.profile_id
            or self.cluster != platform_cluster_route(context.x_cluster)
        ):
            raise PermissionError("Conversation execution identity does not match")


class CodexSessionStore:
    def __init__(self, root: Path, conversation_id: str) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", conversation_id):
            raise ValueError("Invalid conversation id")
        self.directory = root.resolve() / conversation_id / "codex"
        if self.directory.resolve() != self.directory:
            raise ValueError("Codex private state cannot use symlinked directories")
        self.path = self.directory / "session.json"
        self.home = self.directory / "home"

    def save(self, record: SessionRecord) -> None:
        if record.spec.model_configuration.keys() - {"model"}:
            raise ValueError("Only the model identity can be persisted")
        if (
            record.spec.extra != session_extra(record.spec.extra)
            or record.spec.initial_message
        ):
            raise ValueError("Session request payload cannot be persisted")
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        _atomic_write_json(self.path, record.model_dump(mode="json"))

    def load(self, context: RequestContext) -> SessionRecord:
        record = SessionRecord.model_validate(json.loads(self.path.read_text()))
        record.authorize(context)
        return record
