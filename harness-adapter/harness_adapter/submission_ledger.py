from __future__ import annotations

import hashlib
import json
from collections.abc import Awaitable, Callable, Collection
from pathlib import Path
from typing import Literal

from filelock import AsyncFileLock
from pydantic import BaseModel, ConfigDict, Field

from pyromind_common.storage.atomic import _atomic_write_json
from pyromind_runtime.domain.content import JsonObject


class SubmissionUncertain(RuntimeError):
    """A submission needs a platform receipt or a verified rejection."""


class SubmissionRejected(RuntimeError):
    def __init__(self, status_code: int) -> None:
        if not 400 <= status_code < 500:
            raise ValueError("Only a verified client rejection permits another create")
        super().__init__("Platform rejected this submission")
        self.status_code = status_code


class SubmissionOwner(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    user_id: str
    cluster: str
    profile_id: str | None
    conversation_id: str


class SubmissionReceipt(BaseModel):
    model_config = ConfigDict(extra="ignore")

    task_id: str = Field(min_length=1)
    name: str
    status: str


class _Entry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    owner: SubmissionOwner
    request_sha256: str
    state: Literal["started", "accepted", "rejected"]
    receipt: SubmissionReceipt | None = None


type Submit = Callable[[JsonObject], Awaitable[SubmissionReceipt]]


class SubmissionLedger:
    """Serialize a platform create by its server-issued correlation identity."""

    def __init__(self, root: Path, owner: SubmissionOwner) -> None:
        self._root = root
        self._owner = owner

    def receipts(self) -> tuple[SubmissionReceipt, ...]:
        receipts = []
        for path in self._root.glob("*.json"):
            entry = self._load(path)
            if entry is not None and entry.receipt is not None:
                receipts.append(entry.receipt)
        return tuple(receipts)

    def receipt_for(self, out_id: str) -> SubmissionReceipt | None:
        entry = self._load(self._path(out_id))
        return entry.receipt if entry is not None else None

    def unresolved(self, out_id: str) -> bool:
        entry = self._load(self._path(out_id))
        return entry is not None and entry.state == "started"

    async def submit(
        self,
        payload: JsonObject,
        *,
        authorized_out_ids: Collection[str],
        create: Submit,
    ) -> SubmissionReceipt:
        out_id = payload.get("out_id")
        if not isinstance(out_id, str) or out_id not in authorized_out_ids:
            raise PermissionError(
                "Submission is outside the current task authorization"
            )
        canonical = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
        signature = hashlib.sha256(canonical).hexdigest()
        path = self._path(out_id)
        async with AsyncFileLock(str(self._root / ".submission.lock"), mode=0o600):
            existing = self._load(path)
            if existing is not None:
                if (
                    existing.state != "rejected"
                    and existing.request_sha256 != signature
                ):
                    raise ValueError(
                        "Submission identity is already bound to another request"
                    )
                if existing.state == "accepted":
                    assert existing.receipt is not None
                    return existing.receipt
                if existing.state == "started":
                    raise SubmissionUncertain("Check the existing platform submission")
            for pending_path in self._root.glob("*.json"):
                pending = self._load(pending_path)
                if pending is not None and pending.state == "started":
                    raise SubmissionUncertain(
                        "Reconcile the earlier platform submission"
                    )
            entry = _Entry(owner=self._owner, request_sha256=signature, state="started")
            _atomic_write_json(path, entry.model_dump(mode="json"))
            try:
                receipt = await create(payload)
            except SubmissionRejected:
                entry.state = "rejected"
                _atomic_write_json(path, entry.model_dump(mode="json"))
                raise
            except Exception:
                raise SubmissionUncertain(
                    "Check the existing platform submission"
                ) from None
            entry.state = "accepted"
            entry.receipt = receipt
            _atomic_write_json(path, entry.model_dump(mode="json"))
            return receipt

    async def accept_verified_receipt(
        self, out_id: str, receipt: SubmissionReceipt
    ) -> None:
        path = self._path(out_id)
        async with AsyncFileLock(str(self._root / ".submission.lock"), mode=0o600):
            entry = self._load(path)
            if entry is None:
                raise ValueError("No local submission exists for this receipt")
            if entry.receipt is not None:
                if entry.receipt.task_id != receipt.task_id:
                    raise ValueError(
                        "Platform receipt conflicts with the accepted submission"
                    )
                return
            entry.state = "accepted"
            entry.receipt = receipt
            _atomic_write_json(path, entry.model_dump(mode="json"))

    def _path(self, out_id: str) -> Path:
        self._root.mkdir(mode=0o700, parents=True, exist_ok=True)
        return self._root / (hashlib.sha256(out_id.encode()).hexdigest() + ".json")

    def _load(self, path: Path) -> _Entry | None:
        try:
            entry = _Entry.model_validate_json(path.read_text())
        except FileNotFoundError:
            return None
        if entry.owner != self._owner:
            raise PermissionError("Submission belongs to a different execution owner")
        return entry
