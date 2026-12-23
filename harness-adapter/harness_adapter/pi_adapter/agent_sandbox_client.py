"""Agent sandbox REST and Rift access through the authenticated platform SDK.

Use the SDK request model with explicit POST options to prevent replay.
Keep Rift credentials out of logged and serialized responses.
"""

from __future__ import annotations

import asyncio
import re
from typing import Annotated, Any

from pydantic import (
    AfterValidator,
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    StringConstraints,
    ValidationError,
)
from pyromind_sdk.client.models import (
    ListQuery,
    ResourceConfig,
    SandboxRequest,
    SandboxStartType,
    SandboxType,
    VolumeMount,
    parse_pagination,
)
from pyromind_sdk.client.sandbox import SandboxClient
from pyromind_sdk.rift.config import load_rift_config
from pyromind_sdk.rift.ws_client import RiftWsClient

from pyromind_common.sdk.utils.pydantic_secrets import validate_secret


_SANDBOX_ID = r"^[A-Za-z0-9_-]+$"


class AgentSandbox(BaseModel):
    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)

    id: str = Field(
        validation_alias=AliasChoices("sandbox_id", "id"), pattern=_SANDBOX_ID
    )
    name: str = Field(min_length=1)
    status: Annotated[
        str, StringConstraints(strip_whitespace=True, to_lower=True, min_length=1)
    ]
    uid: str | None = None
    fail_reason: str | None = Field(default=None, repr=False, exclude=True)
    rift_enabled: bool | None = None
    rift_password: Annotated[SecretStr | None, AfterValidator(validate_secret)] = Field(
        default=None, repr=False, exclude=True
    )


def _data(response: dict[str, Any]) -> Any:
    if response.get("success") is False:
        raise RuntimeError("Agent sandbox request failed")
    return response.get("data", response)


def _is_agent(item: dict[str, Any]) -> bool:
    return item.get("sandbox_type", item.get("type")) == SandboxType.AGENT.value


def _parse(response: dict[str, Any], expected_id: str | None = None) -> AgentSandbox:
    data = _data(response)
    if not isinstance(data, dict) or not _is_agent(data):
        raise RuntimeError("Expected an agent sandbox response")
    try:
        sandbox = AgentSandbox.model_validate(data)
    except ValidationError:
        raise RuntimeError("Invalid agent sandbox response") from None
    if expected_id is not None and sandbox.id != expected_id:
        raise RuntimeError("Mismatched agent sandbox ID")
    return sandbox


def _checked_id(sandbox_id: str) -> str:
    if not re.fullmatch(_SANDBOX_ID, sandbox_id):
        raise ValueError("Invalid agent sandbox ID")
    return sandbox_id


class AgentSandboxClient:
    def __init__(self, client: SandboxClient) -> None:
        self._client = client

    @property
    def sdk(self) -> SandboxClient:
        return self._client

    @property
    def base_url(self) -> str:
        return self._client.base_url

    def find_by_name(self, name: str) -> AgentSandbox | None:
        match = None
        page = 1
        seen = 0
        total = None
        while True:
            params = ListQuery(name=name, page_num=page).to_params(
                default_page_size=200
            )
            data = _data(
                self._client.get(
                    "/sandboxes", params=params, response_log_filter=lambda _: None
                )
            )
            items = data.get("sandboxes") if isinstance(data, dict) else data
            if not isinstance(items, list):
                raise RuntimeError("Invalid agent sandbox list")
            for item in items:
                if not isinstance(item, dict) or not isinstance(item.get("name"), str):
                    raise RuntimeError("Invalid sandbox list entry")
                if item["name"] != name:
                    continue
                kind = item.get("sandbox_type", item.get("type"))
                if kind in (SandboxType.CUSTOM, SandboxType.OSWORLD):
                    continue
                if match is not None:
                    raise RuntimeError("Multiple agent sandboxes have the same name")
                match = _parse(item)
            pagination = data.get("pagination") if isinstance(data, dict) else None
            if page == 1 and pagination is None:
                return match
            # Only a complete listing can establish that a pending create is absent.
            if not isinstance(pagination, dict) or pagination.get("total") is None:
                raise RuntimeError("Incomplete sandbox pagination")
            size, number = parse_pagination(pagination, params["page_size"], page)
            if total is None:
                total = int(pagination["total"])
            if (
                number != page
                or size <= 0
                or (page - 1) * size != seen
                or int(pagination.get("offset", seen)) != seen
                or int(pagination["total"]) != total
            ):
                raise RuntimeError("Invalid sandbox pagination")
            if len(items) != min(size, total - seen):
                raise RuntimeError("Incomplete sandbox list")
            seen += len(items)
            if seen == total:
                return match
            page += 1

    def create(
        self,
        *,
        name: str,
        image: str,
        resources: ResourceConfig,
        volume_mounts: list[VolumeMount],
    ) -> AgentSandbox:
        if resources.gpu is not None or resources.gpu_card is not None:
            raise ValueError("Agent sandboxes do not support GPU resources")
        request = SandboxRequest(
            sandbox_type=SandboxType.AGENT,
            start_type=SandboxStartType.IMAGE,
            name=name,
            image=image,
            # A command alone would still start the image's HTTP executor.
            entrypoint=["sleep", "infinity"],
            resources=resources,
            volume_mounts=volume_mounts,
        )
        request.require_name_for_create()
        return _parse(self._post("/sandboxes", request.model_dump(exclude_none=True)))

    def _post(self, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._client.post(
            path,
            json_data=payload,
            retry=False,
            allow_redirects=False,
            response_log_filter=lambda _: None,
        )

    def get(self, sandbox_id: str) -> AgentSandbox:
        response = self._client.get(
            f"/sandboxes/{_checked_id(sandbox_id)}", response_log_filter=lambda _: None
        )
        return _parse(response, sandbox_id)

    def resume(self, sandbox_id: str) -> AgentSandbox:
        return _parse(
            self._post(f"/sandboxes/{_checked_id(sandbox_id)}/resume"), sandbox_id
        )

    def pause(self, sandbox_id: str) -> AgentSandbox:
        return _parse(
            self._post(f"/sandboxes/{_checked_id(sandbox_id)}/pause"), sandbox_id
        )

    def delete(self, sandbox_id: str) -> None:
        self._client.delete(_checked_id(sandbox_id))

    async def connect(self, sandbox: AgentSandbox) -> RiftWsClient:
        if sandbox.rift_enabled is False or sandbox.rift_password is None:
            raise RuntimeError("Agent sandbox has no Rift credentials")
        gateway = await asyncio.to_thread(self._client.fetch_rift_gateway)
        config = load_rift_config(gateway, use_env_override=False)
        return RiftWsClient(
            config, sandbox.rift_password.get_secret_value(), sandbox.id
        )
