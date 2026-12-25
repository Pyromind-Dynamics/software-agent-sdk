"""Factory helpers for the Pyromind SDK HTTP client."""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
import os
import time
from functools import lru_cache
from threading import Condition
from typing import TYPE_CHECKING, Any

import httpx
import jwt
from cachetools import TTLCache, cached
from pydantic import SecretStr

from pyromind_common.tools.utils.platform_env import (
    cluster_header,
    platform_client_route,
    platform_cluster_target,
    platform_headers,
)


if TYPE_CHECKING:
    from pyromind_sdk.client.client import PyroMindAPIClient


_PROD_ENVS = frozenset({"prod", "production", "online"})

_BASE_DOMAIN = "api-portal.pyromind.ai"
_SENSITIVE_DATA_ACCESS_KEY_URI = "/account/sensitive_data/find_access_key"
_API_URI = "/api/v1"
_SENSITIVE_DATA_FIND_ACCESS_KEY_EVENT = "sensitive_data.find_access_key"
_SENSITIVE_DATA_REQUEST_CLIENT = "pyromind-server"
_SENSITIVE_DATA_REQUEST_TTL_SECONDS = 60
_SENSITIVE_DATA_REQUEST_SECRET_ENV = "PYROMIND_SENSITIVE_DATA_REQUEST_SECRET"
_LEGACY_AGENT_REQUEST_SECRET_ENV = "PYROMIND_AGENT_ACCESS_KEY_REQUEST_SECRET"
_DEV_SECRET_KEY = "Kij823420JITRE21i21248cbsxhuexvS"

_access_key_cache: TTLCache[tuple[str, str], SecretStr] = TTLCache(
    maxsize=256, ttl=1800, timer=lambda: time.monotonic()
)
_access_key_cache_condition = Condition()


class AccessKeyExchangeError(RuntimeError):
    """A credential-free diagnostic for the Portal access-key exchange."""


def _get_domain(env: str | None, api_uri: str) -> str:
    if env in _PROD_ENVS:
        return f"https://{_BASE_DOMAIN}{api_uri}"
    if env == "pre2":
        return f"https://pre2-{_BASE_DOMAIN}{api_uri}"
    if env == "pre":
        return f"https://pre-{_BASE_DOMAIN}{api_uri}"
    return f"https://{_BASE_DOMAIN}{api_uri}"


def _access_key_url(env: str | None) -> str:
    return _get_domain(env, _SENSITIVE_DATA_ACCESS_KEY_URI)


def _api_url(env: str | None) -> str:
    return _get_domain(env, _API_URI)


def _parse_cookie_pairs(cookie_header: str) -> dict[str, str]:
    cookies: dict[str, str] = {}
    for part in cookie_header.split(";"):
        part = part.strip()
        if not part or "=" not in part:
            continue
        name, value = part.split("=", 1)
        name = name.strip()
        if name:
            cookies[name] = value.strip()
    return cookies


def _serialize_cookie_pairs(cookies: dict[str, str]) -> str:
    return "; ".join(f"{name}={value}" for name, value in cookies.items())


def _extract_cookie_header(
    headers: dict[str, str],
) -> tuple[dict[str, str], dict[str, str]]:
    remaining = dict(headers)
    cookies: dict[str, str] = {}
    for key in list(remaining):
        if key.lower() == "cookie":
            cookies.update(_parse_cookie_pairs(remaining.pop(key)))
    return remaining, cookies


@lru_cache
def _find_secret_key() -> str:
    env_secret = os.getenv(_SENSITIVE_DATA_REQUEST_SECRET_ENV, "").strip()
    if not env_secret:
        env_secret = os.getenv(_LEGACY_AGENT_REQUEST_SECRET_ENV, "").strip()
    if env_secret:
        return env_secret
    if os.getenv("APP_ENV", "dev") == "dev":
        return _DEV_SECRET_KEY
    secret_path = os.getenv("PYROMIND_SECRET_PATH", "/etc/secrets")
    try:
        with open(f"{secret_path}/web_secret_key") as secret_file:
            return secret_file.read().strip()
    except FileNotFoundError as exc:
        raise RuntimeError("Secret file not found: web_secret_key") from exc
    except PermissionError as exc:
        raise RuntimeError("Permission denied reading secret: web_secret_key") from exc


def _user_id_from_auth_token(auth_token: str) -> int:
    try:
        payload = jwt.decode(
            auth_token,
            options={"verify_signature": False, "verify_exp": False},
        )
    except jwt.InvalidTokenError as exc:
        raise AccessKeyExchangeError("Invalid auth token") from exc
    user_id = payload.get("user_id")
    if type(user_id) is not int:
        raise AccessKeyExchangeError("Auth token has no integer user_id")
    return user_id


def _build_sensitive_data_request_key(
    auth_token: str,
    *,
    event: str,
    now: int | None = None,
) -> str:
    issued_at = int(time.time()) if now is None else now
    return jwt.encode(
        {
            "client": _SENSITIVE_DATA_REQUEST_CLIENT,
            "event": event,
            "exp": issued_at + _SENSITIVE_DATA_REQUEST_TTL_SECONDS,
            "iat": issued_at,
            "user_id": _user_id_from_auth_token(auth_token),
        },
        _find_secret_key(),
        algorithm="HS256",
    )


def _build_sensitive_access_key_request(
    auth_token: str,
    *,
    now: int | None = None,
) -> str:
    return _build_sensitive_data_request_key(
        auth_token,
        event=_SENSITIVE_DATA_FIND_ACCESS_KEY_EVENT,
        now=now,
    )


def get_api_key(
    env: str | None,
    auth_token: str,
    origin_headers: dict[str, str],
    timeout: int = 30,
) -> str:
    """Exchange a short-lived agent request for a Pyromind access key.

    Parses the platform response shape ``{"success": true, "data": {"accessKey": ...}}``
    and returns the access key. Raises on HTTP errors or unexpected payloads.

    用短期 agent 请求凭证换取 Pyromind access key。解析平台返回的
    ``{"success": true, "data": {"accessKey": ...}}`` 格式并返回 access key。
    HTTP 错误或响应格式异常时抛出异常。
    """
    # Construct the request
    if route := cluster_header(origin_headers):
        env, _ = platform_cluster_target(route)
    endpoint_url = _access_key_url(env)

    # 构建请求头
    headers = _build_access_key_request_headers(origin_headers, auth_token=auth_token)

    # 发送请求
    response = httpx.post(
        endpoint_url,
        headers=headers,
        json={"request_key": _build_sensitive_access_key_request(auth_token)},
        timeout=timeout,
    )

    if response.status_code != 200:
        raise AccessKeyExchangeError(f"Portal access-key HTTP {response.status_code}")

    try:
        payload = response.json()
    except ValueError as exc:
        raise AccessKeyExchangeError("Portal returned invalid JSON") from exc
    if not isinstance(payload, dict):
        raise AccessKeyExchangeError("Portal response must be a JSON object")
    if not payload.get("success"):
        raise AccessKeyExchangeError("Portal rejected the access-key request")

    data = payload.get("data")
    if not isinstance(data, dict):
        raise AccessKeyExchangeError("Portal response is missing data")

    access_key = data.get("accessKey")
    if not isinstance(access_key, str) or not access_key.strip():
        raise AccessKeyExchangeError("Portal response is missing accessKey")

    return access_key


def _access_key_cache_key(
    env: str | None,
    auth_token: str,
    origin_headers: dict[str, str],
    _timeout: int = 30,
) -> tuple[str, str]:
    if route := cluster_header(origin_headers):
        env, _ = platform_cluster_target(route)
    headers = _build_access_key_request_headers(origin_headers, auth_token=auth_token)
    fingerprint = hashlib.sha256(
        json.dumps(headers, sort_keys=True).encode()
    ).hexdigest()
    return _access_key_url(env), fingerprint


@cached(
    cache=_access_key_cache,
    key=_access_key_cache_key,
    condition=_access_key_cache_condition,
)
def _cached_api_key(
    env: str | None,
    auth_token: str,
    origin_headers: dict[str, str],
    timeout: int,
) -> SecretStr:
    return SecretStr(
        get_api_key(
            env=env,
            auth_token=auth_token,
            origin_headers=origin_headers,
            timeout=timeout,
        )
    )


def invalidate_cached_api_key(
    env: str | None,
    auth_token: str,
    origin_headers: dict[str, str],
    rejected_key: str,
) -> None:
    """A delayed 401 must not evict a different key fetched by another worker."""
    identity = _access_key_cache_key(env, auth_token, origin_headers)
    with _access_key_cache_condition:
        current = _access_key_cache.get(identity)
        if current is not None and current.get_secret_value().strip() == rejected_key:
            del _access_key_cache[identity]


def get_cached_api_key(
    env: str | None,
    auth_token: str,
    origin_headers: dict[str, str],
    timeout: int = 30,
) -> str:
    """Reuse the account key for thirty minutes within the same login and route."""
    return _cached_api_key(env, auth_token, origin_headers, timeout).get_secret_value()


def decompress_gzip_base64_data(value: str) -> Any:
    """Decode a gzip+base64 compressed payload back into JSON data.

    还原 middleware 以 gzip+base64 压缩下发的 JSON 载荷。
    """
    raw = gzip.decompress(base64.b64decode(value))
    return json.loads(raw.decode("utf-8"))


def _build_access_key_request_headers(
    origin_headers: dict[str, str],
    *,
    auth_token: str,
) -> dict[str, str]:
    base_headers, existing_cookies = _extract_cookie_header(origin_headers)
    cookies = {**existing_cookies, "auth_token": auth_token}
    return {
        "accept": "*/*",
        "content-type": "application/json",
        **platform_headers(base_headers),
        "auth_token": auth_token,
        "cookie": _serialize_cookie_pairs(cookies),
    }


def get_pyromind_api_client(
    *,
    env: str | None,
    cluster: str | None,
    api_key: str | None,
    timeout: int = 30,
    max_retries: int = 3,
) -> PyroMindAPIClient:
    """Create an SDK client with an explicit route, defaulting to us-west-1."""
    route = platform_client_route({}, cluster=cluster, env=env)
    if "#" in route:
        env, _ = platform_cluster_target(route)
    base_url = _api_url(env)
    client_type = _load_pyromind_api_client_type()
    return client_type(
        api_key=api_key,
        base_url=base_url,
        cluster=route,
        timeout=timeout,
        max_retries=max_retries,
    )


def _load_pyromind_api_client_type() -> type[PyroMindAPIClient]:
    try:
        from pyromind_sdk import PyroMindAPIClient
    except ImportError as exc:
        raise RuntimeError(
            "pyromind-sdk with pyromind_sdk.PyroMindAPIClient is required."
        ) from exc
    return PyroMindAPIClient
