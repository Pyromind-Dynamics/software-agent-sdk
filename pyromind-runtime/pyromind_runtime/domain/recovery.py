from __future__ import annotations

from typing import Literal
from uuid import uuid4

from pydantic import Field

from pyromind_runtime.domain.base import ContractModel
from pyromind_runtime.domain.commands import UserMessageCommand


class RecoveryAction(ContractModel):
    recovery_id: str
    revision: int
    command_id: str = Field(min_length=1, max_length=128)
    action: Literal["stop", "recheck"]


class RecoveryView(ContractModel):
    recovery_id: str
    revision: int
    phase: str
    reason_code: str
    attempt: int
    next_retry_at: str | None
    step: str
    actions: tuple[str, ...]


class TurnRecovery(ContractModel):
    recovery_id: str = Field(default_factory=lambda: uuid4().hex)
    revision: int = 0
    generation: int = 0
    root_run_id: str
    run_id: str
    dispatch_from_run_id: str | None = None
    task_id: str | None = None
    command: UserMessageCommand | None = None
    user_id: str
    profile_id: str
    cluster: str | None
    plan_sequence: int | None = None
    through_seq: int
    phase: Literal[
        "executing",
        "dispatching",
        "checking",
        "waiting",
        "blocked",
        "stopped",
        "authorization",
    ] = "executing"
    reason: str = ""
    attempts: int = Field(default=0, ge=0)
    probes: int = Field(default=0, ge=0)
    since: float = 0
    due: float = 0
    last_action: RecoveryAction | None = None
    step: str = "恢复会话"
    operation_ids: tuple[str, ...] = ()
    pending_commands: tuple[UserMessageCommand, ...] = ()
