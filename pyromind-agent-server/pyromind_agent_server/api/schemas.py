from __future__ import annotations

import os
from typing import Any, Literal

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    field_validator,
)

from pyromind_common.platform.llm_gateways import (
    gateway_key,
    normalize_gateway_url,
    save_gateway_key,
    validated_gateway_key,
)
from pyromind_common.sdk.utils.pydantic_secrets import is_redacted_secret
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.ports.harness import SessionModel


_OPENAI_CHAT_COMPLETIONS_SUFFIX = "/chat/completions"


class ModelSelection(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    model: str = Field(
        min_length=1, max_length=180, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.:/@+-]*$"
    )
    base_url: str = Field(min_length=1, max_length=512)

    key_ref: str | None = Field(default=None, pattern="^[a-f0-9]{32}$")
    api_key: SecretStr | None = Field(default=None, exclude=True, repr=False)

    @field_validator("base_url")
    @classmethod
    def normalize_url(cls, value: str) -> str:
        return normalize_gateway_url(value)

    def connection_key(self, user_id: str) -> str:
        if self.api_key is None:
            return gateway_key(self.base_url, self.key_ref, user_id)
        if self.key_ref or is_redacted_secret(self.api_key):
            raise ValueError("密钥配置冲突")
        return validated_gateway_key(self.api_key, user_id)

    def resolve(self, user_id: str) -> SessionModel:
        url = self.base_url
        key = self.connection_key(user_id)
        ref = self.key_ref
        if self.api_key is not None:
            ref = save_gateway_key(url, user_id, SecretStr(key))
        return SessionModel(
            model=self.model,
            base_url=url,
            managed=True,
            key_ref=ref,
            key_owner=user_id if ref else None,
        )


class AgentLLMConfig(BaseModel):
    """前端提交的模型配置，供 Product API 与 Pi 链路使用。"""

    model: str = Field(
        default_factory=lambda: os.environ.get("LLM_MODEL", "gpt-4o"),
    )
    use_gateway: bool = Field(default=False, exclude=True)
    key_ref: str | None = Field(default=None, exclude=True, pattern="^[a-f0-9]{32}$")
    api_key: str | None = Field(
        default_factory=lambda: os.environ.get("OPENAI_API_KEY"),
    )
    base_url: str | None = Field(
        default_factory=lambda: os.environ.get("LLM_BASE_URL"),
    )
    api: Literal["openai-completions", "openai-responses"] | None = None
    thinking_level: (
        Literal["off", "minimal", "low", "medium", "high", "xhigh", "max"] | None
    ) = None
    context_window: int | None = Field(default=None, gt=0)
    timeout: int | None = Field(
        default=None,
        description=("LLM request timeout in seconds. Server-default 60s when unset."),
    )

    def echomind_configuration(self, user_id: str) -> JsonObject:
        # Only creation resolves a preset. Pin its key just like a custom key,
        # so that restarting a runner never reads a different gateway default.
        config = self.model_dump(mode="json", exclude={"api_key"})
        endpoint = self.base_url or os.getenv("LLM_BASE_URL")
        url = normalize_gateway_url(endpoint or "https://api.openai.com/v1")
        reference = self.key_ref
        if reference:
            if self.api_key and "api_key" in self.model_fields_set:
                raise ValueError("密钥配置冲突")
            gateway_key(url, reference, user_id)
        else:
            if (
                "api_key" in self.model_fields_set
                and self.api_key
                and not self.use_gateway
            ):
                value = self.api_key
            elif self.use_gateway or endpoint:
                value = gateway_key(url)
            else:
                value = self.api_key or os.getenv("LLM_API_KEY")
                if not value:
                    return config
            if is_redacted_secret(SecretStr(value)):
                raise ValueError("模型密钥不可用")
            reference = save_gateway_key(url, user_id, SecretStr(value))
        return {
            **config,
            "base_url": url if endpoint else None,
            "managed_gateway": True,
            "key_ref": reference,
            "key_owner": user_id,
        }

    @field_validator("base_url", mode="before")
    @classmethod
    def normalize_base_url(cls, value: Any) -> str | None:
        if not isinstance(value, str):
            return value

        base_url = value.strip().rstrip("/")
        if not base_url:
            return None

        if base_url.endswith(_OPENAI_CHAT_COMPLETIONS_SUFFIX):
            return base_url[: -len(_OPENAI_CHAT_COMPLETIONS_SUFFIX)]

        return base_url


class CreateConversationRequest(BaseModel):
    """The proven Pyromind create inputs, exposed through the Product API."""

    llm: AgentLLMConfig
    message: str | None = None
    workflow_xyflow: JsonObject | None = Field(
        default=None,
        validation_alias=AliasChoices("workflow_xyflow", "workflowXyflow"),
    )
    user_input_enabled: bool = False
    extra: dict[str, Any] = Field(default_factory=dict)

    model_config = {"populate_by_name": True, "extra": "forbid"}


class ForkConversationRequest(BaseModel):
    event_id: str = Field(
        alias="eventId",
        min_length=1,
        description="Existing Pyromind workflow snapshot event id.",
    )
    title: str | None = Field(default=None, max_length=200)

    model_config = {"populate_by_name": True, "extra": "forbid"}
