"""One bounded, stateless compatibility check for an EchoMind gateway."""

import asyncio
import ipaddress
import json
import socket
import time

import aiohttp

from pyromind_agent_server.api.schemas import ModelSelection
from pyromind_common.platform.llm_gateways import TOKEN_PLAN_URL, gateway_keys


def _public_socket(info: aiohttp.AddrInfoType) -> socket.socket:
    # Check the actual address used for each connection, including DNS retries.
    family, kind, protocol, _, address = info
    ip = ipaddress.ip_address(address[0])
    if not ip.is_global or ip.is_multicast:
        raise PermissionError("private address")
    return socket.socket(family, kind, protocol)


def _failure(status: int) -> str:
    if status in (401, 403):
        return "密钥无效或没有模型访问权限"
    if status == 404:
        return "未找到模型或接口，请检查模型名称和网关地址"
    if status == 429:
        return "请求受限，请检查额度或稍后再试"
    if status in (400, 422):
        return "网关拒绝请求，请检查模型名称和接口兼容性"
    if 300 <= status < 400:
        return "网关返回重定向，请填写最终接口地址"
    return "网关请求失败，请稍后重试"


async def _request(body: ModelSelection, user_id: str) -> str | None:
    key = await asyncio.to_thread(body.connection_key, user_id)
    configured = (
        body.base_url == TOKEN_PLAN_URL
        or body.base_url in await asyncio.to_thread(gateway_keys)
    )
    model = body.model.removeprefix("openai/")
    if "openrouter.ai" in body.base_url.lower():
        model = body.model.removeprefix("openrouter/")
    token_limit = (
        "max_completion_tokens"
        if model.startswith(("gpt-", "o1", "o3", "o4"))
        else "max_tokens"
    )
    async with (
        aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(
                socket_factory=None if configured else _public_socket
            ),
            timeout=aiohttp.ClientTimeout(total=20, connect=6),
            cookie_jar=aiohttp.DummyCookieJar(),
            trust_env=False,
        ) as client,
        client.post(
            body.base_url + "/chat/completions",
            json={
                "model": model,
                "messages": [{"role": "user", "content": "Reply OK."}],
                token_limit: 16,
                "stream": False,
            },
            headers={"Authorization": f"Bearer {key}"},
            allow_redirects=False,
        ) as response,
    ):
        if response.status != 200:
            return f"{_failure(response.status)}（HTTP {response.status}）"
        data = bytearray()
        async for chunk in response.content.iter_chunked(8192):
            data.extend(chunk)
            if len(data) > 65536:
                return "网关返回的数据过大，请检查接口地址"
        try:
            result = json.loads(data)
        except (ValueError, RecursionError):
            return "网关返回的不是有效的模型响应"
        choices = (
            result.get("choices")
            if isinstance(result, dict) and not result.get("error")
            else None
        )
        if not (
            isinstance(choices, list)
            and choices
            and isinstance(choices[0], dict)
            and isinstance(choices[0].get("message"), dict)
            and choices[0]["message"].get("role") == "assistant"
        ):
            return "网关未返回有效的对话结果，请检查模型和接口兼容性"
    return None


async def probe_connection(body: ModelSelection, user_id: str) -> dict[str, object]:
    start = time.monotonic()
    try:
        error = await _request(body, user_id)
    except TimeoutError:
        error = "连接超时，请稍后重试"
    except aiohttp.ClientSSLError:
        error = "无法验证网关的 HTTPS 证书"
    except aiohttp.ClientConnectorDNSError:
        error = "网关域名解析失败"
    except aiohttp.ClientConnectorError as exc:
        error = (
            "内网地址需要先配置为服务端预设网关"
            if isinstance(exc.os_error, PermissionError)
            else "无法连接网关，请检查地址和网络"
        )
    except (aiohttp.ClientError, OSError):
        error = "网关连接异常，请检查地址和网络"
    except ValueError:
        error = "网关或密钥不可用，请检查配置"
    return {
        "ok": error is None,
        "message": error or "连接成功",
        "latency_ms": round((time.monotonic() - start) * 1000),
    }
