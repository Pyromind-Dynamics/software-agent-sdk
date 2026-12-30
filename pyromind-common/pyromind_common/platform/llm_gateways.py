"""Resolve configured gateways or user-supplied endpoints with dedicated keys."""

import json
import os
import re
import secrets
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

from pydantic import AnyHttpUrl, SecretStr

from pyromind_common.sdk.utils.cipher import Cipher
from pyromind_common.storage.atomic import (
    _atomic_write_json,
    _ensure_secure_directory,
    _file_lock,
)


TOKEN_PLAN_URL = "https://token-plan-cn-east-1.pyromind-asia.cn/v1"


def normalize_gateway_url(value: str) -> str:
    url = value.strip().rstrip("/").removesuffix("/chat/completions").rstrip("/")
    parts = urlsplit(url)
    if (
        not parts.hostname
        or parts.username is not None
        or any(c in url for c in ("?", "#", "\\"))
        or any(c.isspace() or not c.isprintable() for c in url)
        or "%" in parts.netloc
        or parts.netloc.endswith(":")
        or parts.port == 0
        or (
            parts.scheme != "https"
            and not (
                parts.scheme == "http"
                and parts.hostname in {"localhost", "127.0.0.1", "::1"}
            )
        )
    ):
        raise ValueError("模型网关地址无效")
    parsed = AnyHttpUrl(url)
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("请勿在地址中填写密钥")
    return url


def gateway_keys() -> dict[str, SecretStr]:
    path = os.getenv("ECHOMIND_LLM_GATEWAYS_FILE")
    result: dict[str, SecretStr] = {}
    if path:
        try:
            entries = json.loads(Path(path).read_text())
        except (OSError, ValueError):
            raise ValueError("模型网关配置无法读取") from None
        if not isinstance(entries, dict):
            raise ValueError("模型网关配置格式错误")
        for url, key in entries.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError("模型网关未配置密钥")
            result[normalize_gateway_url(url)] = SecretStr(key.strip())
    default = os.getenv("LLM_BASE_URL") or "https://api.openai.com/v1"
    key = os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY")
    if default and key:
        result[normalize_gateway_url(default)] = SecretStr(key)
    return result


def _vault() -> Path:
    config = os.getenv("ECHOMIND_LLM_GATEWAYS_FILE")
    if not config:
        return Path.home() / ".config" / "echomind" / "model-credentials"
    return Path(config).resolve().parent / "model-credentials"


def _cipher(root: Path, *, create: bool = False) -> Cipher:
    path = root / "master"
    if create:
        _ensure_secure_directory(root)
        with _file_lock(root / "master.lock"):
            if not path.exists():
                with os.fdopen(
                    os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w"
                ) as out:
                    out.write(secrets.token_urlsafe(48))
    secret = path.read_text().strip()
    if len(secret) < 32:
        raise ValueError("模型密钥存储不可用")
    return Cipher(secret)


def validated_gateway_key(api_key: SecretStr, user_id: str) -> str:
    value = api_key.get_secret_value().strip()
    if not re.fullmatch(r"[!-~]{1,4096}", value) or not user_id:
        raise ValueError("密钥格式无效")
    return value


def save_gateway_key(url: str, user_id: str, api_key: SecretStr) -> str:
    url = normalize_gateway_url(url)
    value = validated_gateway_key(api_key, user_id)
    root = _vault()
    reference = uuid4().hex
    path = root / f"{reference}.json"
    ciphertext = _cipher(root, create=True).encrypt(
        SecretStr(
            json.dumps(
                {
                    "owner": user_id,
                    "url": url,
                    "reference": reference,
                    "api_key": value,
                }
            )
        )
    )
    _atomic_write_json(path, {"ciphertext": ciphertext})
    return reference


def gateway_key(
    url: str, reference: str | None = None, user_id: str | None = None
) -> str:
    if reference is None:
        key = gateway_keys().get(url)
        if not key:
            raise ValueError("手动填写的新网关需要专用密钥")
        return key.get_secret_value()
    normalize_gateway_url(url)
    if not user_id or not re.fullmatch("[a-f0-9]{32}", reference):
        raise ValueError("模型密钥不可用")
    try:
        root = _vault()
        entry = json.loads((root / f"{reference}.json").read_text())
        data = json.loads(_cipher(root).try_decrypt_str(entry["ciphertext"]) or "")
        if (
            data["owner"] == user_id
            and data["url"] == url
            and data["reference"] == reference
            and isinstance(data["api_key"], str)
            and data["api_key"]
        ):
            return data["api_key"]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    raise ValueError("模型密钥不可用，请重新设置")
