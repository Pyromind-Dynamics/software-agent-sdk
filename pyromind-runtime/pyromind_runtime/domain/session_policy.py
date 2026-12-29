from __future__ import annotations

from pyromind_runtime.domain.base import ContractModel
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.preparation import PreparationPolicy


class SessionRelay(ContractModel):
    """An optional dialogue session alongside the existing execution session."""

    system_prompt: str
    tool_allowlist: tuple[str, ...]
    skill_allowlist: tuple[str, ...]
    preparation_instructions: str = ""
    development_instructions: str = ""
    execution_instructions: str = ""
    compaction_instructions: str = ""
    execution_compaction_instructions: str = ""


class SessionPolicy(ContractModel):
    create_project_on_open: bool = False
    resource_scope: str | None = None
    preparation_policy: PreparationPolicy | None = None
    tool_allowlist: tuple[str, ...] | None = None
    skill_allowlist: tuple[str, ...] | None = None
    development_tool_allowlist: tuple[str, ...] | None = None
    development_skill_allowlist: tuple[str, ...] | None = None
    development_product_instructions: str | None = None
    configuration_version: int = 0
    product_instructions: str | None = None
    replace_default_prompt: bool | None = None
    delegated_roles: tuple[JsonObject, ...] | None = None
    command_allowlist: tuple[str, ...] | None = None
    session_relay: SessionRelay | None = None
