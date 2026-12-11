from pathlib import Path

from pydantic import BaseModel, SecretStr

from pyromind_agent_server.config import Config
from pyromind_agent_server.echomind_storage import (
    canonical_sha256,
    canonical_uuid,
    project_directory,
    read_model,
    write_model,
)
from pyromind_common.sdk.utils.cipher import Cipher


class _TracerAdminSecret(BaseModel):
    resource_id: str
    ciphertext: str


def build_tracer_admin_cipher(config: Config | None) -> Cipher | None:
    return (
        config.cipher if config is not None and config.secret_key is not None else None
    )


def _scope(project_id: str, resource_id: str) -> str:
    return f"{canonical_uuid(project_id, kind='project')}:{resource_id}:"


def _candidate_key_path(directory: Path, resource_id: str) -> Path:
    key_id = canonical_sha256(resource_id).removeprefix("sha256:")
    return directory / "tracer_admin" / f"{key_id}.json"


def save_tracer_admin_key(
    *,
    projects_root: Path,
    project_id: str,
    resource_id: str,
    cipher: Cipher,
    key: str,
    candidate: bool = False,
) -> None:
    ciphertext = cipher.encrypt(SecretStr(_scope(project_id, resource_id) + key))
    assert ciphertext is not None
    directory = project_directory(projects_root, project_id)
    path = (
        _candidate_key_path(directory, resource_id)
        if candidate
        else directory / "tracer_admin.json"
    )
    write_model(
        path, _TracerAdminSecret(resource_id=resource_id, ciphertext=ciphertext)
    )


def load_tracer_admin_key(
    *,
    projects_root: Path,
    project_id: str,
    resource_id: str,
    cipher: Cipher | None,
) -> str | None:
    if cipher is None:
        return None
    directory = project_directory(projects_root, project_id)
    scope = _scope(project_id, resource_id)
    for path in (
        directory / "tracer_admin.json",
        _candidate_key_path(directory, resource_id),
    ):
        try:
            stored = read_model(path, _TracerAdminSecret)
        except FileNotFoundError:
            continue
        if stored.resource_id == resource_id:
            value = cipher.try_decrypt_str(stored.ciphertext)
            if value and value.startswith(scope):
                return value.removeprefix(scope)
    return None
