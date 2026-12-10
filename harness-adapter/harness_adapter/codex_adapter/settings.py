from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from pydantic import SecretStr

from harness_adapter.codex_adapter.rpc import CodexRpcClient, CodexRpcError


MODEL_ID = "gpt-6.1-sol"
CLI_VERSION = "0.171.0-alpha.13"
_PASSTHROUGH = (
    "PATH",
    "LANG",
    "LC_ALL",
    "TMPDIR",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "CODEX_CA_CERTIFICATE",
    "HTTPS_PROXY",
    "HTTP_PROXY",
    "NO_PROXY",
)


@dataclass(frozen=True, slots=True)
class CodexSettings:
    binary: str = "codex"
    model: str = MODEL_ID
    base_url: str = "https://api.openai.com/v1"
    api_key: SecretStr = field(default_factory=lambda: SecretStr(""), repr=False)
    request_timeout: float = 30
    startup_timeout: float = 600

    def __post_init__(self) -> None:
        url = urlsplit(self.base_url)
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or url.username is not None
            or url.password is not None
            or url.query
            or url.fragment
        ):
            raise ValueError("Codex model provider must be a credential-free HTTP URL")
        if self.model != MODEL_ID:
            raise ValueError(f"Codex requires the configured model {MODEL_ID}")
        if (
            not self.binary.strip()
            or self.request_timeout <= 0
            or self.startup_timeout <= 0
        ):
            raise ValueError("Invalid Codex binary or request timeout")

    @classmethod
    def from_environment(cls) -> CodexSettings:
        default_timeout = "120" if os.getenv("PYROMIND_SANDBOX_ACTOR_TARGET") else "30"
        return cls(
            binary=os.getenv("PYROMIND_CODEX_BINARY", "codex"),
            base_url=(
                os.getenv("PYROMIND_CODEX_BASE_URL")
                or os.getenv("LLM_BASE_URL")
                or "https://api.openai.com/v1"
            ),
            api_key=SecretStr(
                os.getenv("PYROMIND_CODEX_API_KEY") or os.getenv("OPENAI_API_KEY", "")
            ),
            request_timeout=float(
                os.getenv("PYROMIND_CODEX_RPC_TIMEOUT", default_timeout)
            ),
            startup_timeout=float(os.getenv("PYROMIND_CODEX_STARTUP_TIMEOUT", "600")),
        )

    def command(self) -> tuple[str, ...]:
        overrides = {
            "model": self.model,
            "model_provider": "product",
            "model_providers.product.name": "Product model gateway",
            "model_providers.product.base_url": self.base_url,
            "model_providers.product.env_key": "PYROMIND_CODEX_API_KEY",
            "model_providers.product.wire_api": "responses",
            "model_providers.product.supports_websockets": False,
            "shell_environment_policy.inherit": "none",
            "web_search": "disabled",
            "features.multi_agent": False,
            "features.multi_agent_v2": False,
            "features.goals": False,
            "features.apps": False,
            "features.plugins": False,
            "features.remote_plugin": False,
            "features.hooks": False,
            "features.browser_use": False,
            "features.image_generation": False,
            "features.computer_use": False,
            "features.sleep_tool": False,
            "features.workspace_dependencies": False,
            "features.skill_search": False,
            "features.skill_mcp_dependency_install": False,
            "features.skip_host_skill_discovery": True,
            "features.shell_snapshot": False,
        }
        arguments = [self.binary, "app-server", "--listen", "stdio://"]
        for name, value in overrides.items():
            arguments.extend(("-c", f"{name}={json.dumps(value)}"))
        return tuple(arguments)

    def process_environment(
        self, home: Path, parent: Mapping[str, str] | None = None
    ) -> dict[str, str]:
        source = os.environ if parent is None else parent
        isolated_home = home / "user"
        isolated_home.mkdir(parents=True, exist_ok=True, mode=0o700)
        return {
            **{name: source[name] for name in _PASSTHROUGH if name in source},
            "HOME": str(isolated_home),
            "CODEX_HOME": str(home),
            "PYROMIND_CODEX_API_KEY": self.api_key.get_secret_value(),
        }

    def validate_model_request(self, configuration: Mapping[str, object]) -> None:
        requested = configuration.get("model")
        if requested and requested != self.model:
            raise ValueError(f"This harness uses {self.model}")
        requested_url = configuration.get("base_url")
        if requested_url and requested_url != self.base_url:
            raise ValueError("Model provider is configured by the server")

    async def initialize(self, rpc: CodexRpcClient) -> None:
        hello = await rpc.start()
        if not str(hello.get("userAgent", "")).startswith(
            "pyromind_harness_adapter/" + CLI_VERSION + " "
        ):
            raise CodexRpcError("The configured Codex CLI version is not supported")
        result = await rpc.request("config/read", {"includeLayers": False})
        config = result.get("config")
        if not isinstance(config, dict):
            raise CodexRpcError("Codex did not expose its effective configuration")
        servers = config.get("mcp_servers", {})
        if not isinstance(servers, dict) or any(
            not isinstance(server, dict) or server.get("enabled", True)
            for server in servers.values()
        ):
            raise CodexRpcError("Inherited MCP servers are not authorized")
        if any(
            config.get(name)
            for name in (
                "instructions",
                "model_instructions_file",
                "compact_prompt",
                "experimental_compact_prompt_file",
            )
        ):
            raise CodexRpcError("Native model instructions cannot be replaced")
        features = config.get("features", {})
        if not isinstance(features, dict) or any(
            features.get(name) is True
            for name in (
                "multi_agent",
                "multi_agent_v2",
                "apps",
                "plugins",
                "remote_plugin",
                "goals",
                "hooks",
                "browser_use",
                "computer_use",
                "image_generation",
                "skill_search",
                "skill_mcp_dependency_install",
                "sleep_tool",
                "workspace_dependencies",
                "shell_snapshot",
            )
        ):
            raise CodexRpcError("Inherited native capabilities are not authorized")
