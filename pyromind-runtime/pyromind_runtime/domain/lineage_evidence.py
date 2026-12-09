"""Validate documents transferred from the execution ledger to Project Storage."""

import base64
import binascii
import json
import re
from urllib.parse import parse_qsl, urlsplit

from pyromind_runtime.domain.persisted_payload import without_platform_key_references


_SENSITIVE_NAME = re.compile(
    r"(?:password|passwd|secret(?:access)?key|privatekey|apikey|accesskey|"
    r"(?:access|refresh|auth|session|bearer)token|authorization|cookie|"
    r"clientsecret|^token$|^secret$|^credentials$)$",
    re.I,
)
_ASSIGNMENT = re.compile(
    r"""(?ix)(?<![\w])(?:[\w-]*(?:api[_-]?key|auth[_-]?token|access[_-]?key|"""
    r"""password|passwd|secret[_-]?key|client[_-]?secret)|token|cookie|"""
    r"""authorization)["']?[ \t]*(?P<separator>=|:)[ \t]*"""
)
_CREDENTIAL_TEXT = re.compile(
    r"-----BEGIN (?:[A-Z]+ )*PRIVATE KEY-----|\bBearer\s+[a-z0-9._~+/=-]{4,}|"
    r"\b(?:sk-[a-z0-9_-]{12,}|gh[pousr]_[a-z0-9]{16,}|AKIA[A-Z0-9]{16})\b",
    re.I,
)
_BASIC_AUTH = re.compile(r"\bBasic[ \t]+([A-Za-z0-9+/]+=*)", re.I)
_URL = re.compile(r"""(?:https?|s3|oss)://[^\s<>'"\\]+""", re.I)
_COMMAND_FLAG = re.compile(
    r"""(?i)--(?:[\w-]*api-key|password|access-token|auth-token|secret-key)[ \t]+"""
)
_BINDINGS = frozenset(
    {"WANDB_API_KEY", "DF_API_KEY", "PYROMIND_API_KEY", "LLM_AUTH_TOKEN"}
)


_ENV_NAME = r"[A-Za-z_][A-Za-z0-9_]*"
_ENV_REF = rf"\$(?:{_ENV_NAME}|\{{{_ENV_NAME}\}})"
_BINDING_VALUE = "|".join(sorted(_BINDINGS)) + "|" + _ENV_REF
_ALLOWED_RHS = re.compile(
    rf"""(?P<quote>["']?)(?:{_BINDING_VALUE}|null|None)?(?P=quote)"""
    r"(?=$|[\s;]|(?P<structure>[,}\]]))"
)
_RECIPE_HEADER = "# pyromind-dataset-recipe-v1 "


def _binding(value: object) -> bool:
    return isinstance(value, str) and (
        value in _BINDINGS or re.fullmatch(_ENV_REF, value) is not None
    )


def _recipe_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate archive recipe field")
        validate_archive_document(key)
        result[key] = value
    return result


def validate_archive_document(value: object) -> None:
    """Reject credentials without echoing the offending value or command."""
    if isinstance(value, dict):
        value = without_platform_key_references(value)
        for name, child in value.items():
            key = re.sub(r"[^a-z0-9]", "", str(name).lower())
            if _SENSITIVE_NAME.search(key) and child not in (None, ""):
                if not _binding(child):
                    raise ValueError("Credential-bearing archive field")
            validate_archive_document(child)
    elif isinstance(value, (tuple, list)):
        for child in value:
            validate_archive_document(child)
    elif isinstance(value, str):
        if value.startswith(_RECIPE_HEADER):
            header, _, body = value.partition("\n")
            recipe = json.loads(
                header.removeprefix(_RECIPE_HEADER), object_pairs_hook=_recipe_fields
            )
            if not isinstance(recipe, dict):
                raise ValueError("Invalid archive recipe header")
            validate_archive_document(recipe)
            value = body
        if _CREDENTIAL_TEXT.search(value):
            raise ValueError("Credential-bearing archive text")
        for match in _BASIC_AUTH.finditer(value):
            try:
                decoded = base64.b64decode(match[1], validate=True)
            except binascii.Error:
                continue
            if b":" in decoded:
                raise ValueError("Credential-bearing archive text")
        for pattern in (_ASSIGNMENT, _COMMAND_FLAG):
            for match in pattern.finditer(value):
                rhs = _ALLOWED_RHS.match(value, match.end())
                if rhs is None or (
                    rhs["structure"] and match.groupdict().get("separator") != ":"
                ):
                    raise ValueError("Credential assignment in archive text")
        for match in _URL.finditer(value):
            url = urlsplit(match[0])
            if (
                url.username
                or url.password
                or any(
                    _SENSITIVE_NAME.search(re.sub(r"[^a-z0-9]", "", key.lower()))
                    or key.lower() == "sig"
                    or key.lower().endswith(
                        ("signature", "credential", "security-token")
                    )
                    for key, _ in parse_qsl(url.query, keep_blank_values=True)
                )
            ):
                raise ValueError("Credential-bearing archive URL")
