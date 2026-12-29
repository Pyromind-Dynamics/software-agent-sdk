import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest
import yaml

from pyromind_agent_server import plan_database
from pyromind_agent_server.api.schemas import AgentLLMConfig
from pyromind_common.tools.data_preparation.runner import build_dataflow_env


DEPLOY = Path(__file__).resolve().parents[2] / "deploy"
PROD = {
    "PROD_IMAGE_PULL_SECRET": "prod-registry",
    "PROD_SANDBOX_IMAGE": "registry.invalid/sandbox:v1",
}


def render(stage: str, **settings: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(DEPLOY / "render.py"), stage],
        env=settings,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize("missing", ["IMAGE_TAG", *PROD])
def test_production_requires_all_release_parameters(missing: str) -> None:
    settings = {"IMAGE_TAG": "test", **PROD}
    del settings[missing]
    result = render("prod", **settings)
    assert result.returncode != 0 and missing in result.stderr
    assert not result.stdout


def test_render_rejects_multiline_values() -> None:
    result = render("pre2", IMAGE_TAG="v1\nother: value")
    assert result.returncode != 0 and not result.stdout


def load_deployment(stage: str) -> tuple[dict[str, Any], dict[str, Any]]:
    result = render(stage, IMAGE_TAG="test-tag", **(PROD if stage == "prod" else {}))
    assert result.returncode == 0, result.stderr
    sts, service = yaml.safe_load_all(result.stdout)
    return sts, service


@pytest.mark.parametrize(
    ("stage", "namespace"), [("pre2", "webapp-pre2"), ("prod", "webapp")]
)
def test_deployment_contract(stage: str, namespace: str) -> None:
    sts, service = load_deployment(stage)
    for resource, kind in ((sts, "StatefulSet"), (service, "Service")):
        assert resource["kind"] == kind
        assert resource["metadata"]["namespace"] == namespace
        assert resource["metadata"]["name"] == "software-agent-sdk"
    spec = sts["spec"]
    (claim,) = spec["volumeClaimTemplates"]
    assert claim["metadata"]["name"] == "workspace"
    # Omitting the field would allow a default StorageClass to be assigned.
    assert claim["spec"]["storageClassName"] == ""
    assert claim["spec"]["accessModes"] == ["ReadWriteOnce"]
    assert claim["spec"]["resources"]["requests"]["storage"] == "100Gi"
    assert service["spec"]["selector"] == spec["selector"]["matchLabels"]
    pod = spec["template"]["spec"]
    container = pod["containers"][0]
    assert {"name": "workspace", "mountPath": "/workspace"} in container["volumeMounts"]
    assert container["image"].endswith("/software-agent-sdk:test-tag")
    init = pod["initContainers"][0]
    assert init["image"] == container["image"]
    assert init["command"][:2] == ["/bin/sh", "-ec"]
    assert container["readinessProbe"]["httpGet"]["path"] == "/ready"
    assert all("hostPath" not in volume for volume in pod["volumes"])
    mount = next(
        m for m in container["volumeMounts"] if m["mountPath"] == "/etc/secrets"
    )
    assert mount["readOnly"]
    secret = next(v["secret"] for v in pod["volumes"] if v["name"] == mount["name"])
    assert secret["secretName"] == "software-agent-sdk-secret"
    assert secret["items"] == [{"key": "web_secret_key", "path": "web_secret_key"}]

    env = {item["name"]: item for item in container["env"]}
    assert len(env) == len(container["env"])
    for key, value in {
        "APP_ENV": stage,
        "PYROMIND_HARNESS_BACKEND": "pi",
        "PYROMIND_PI_TERMINAL_BACKEND": "sandbox",
        "PYROMIND_SANDBOX_TYPE": "agent",
        "PYROMIND_CONVERSATION_RELEASE_GRACE_SECONDS": "300",
        "PYROMIND_SANDBOX_IDLE_DELETE_SECONDS": "600",
        "PYROMIND_AGENT_SANDBOX_IDLE_PAUSE_SECONDS": "600",
        "OH_STORAGE_QUOTA_REQUIRED": "1",
        "DATABASE_BACKEND": "mariadb",
    }.items():
        assert env[key]["value"] == value
    for key in (
        "DATABASE_PASSWORD" if stage == "pre2" else "DATABASE_URL",
        "SESSION_API_KEY",
        "OH_SECRET_KEY",
        "LLM_MODEL",
        "LLM_BASE_URL",
        "OPENAI_API_KEY",
        "PYROMIND_WANDB_BASE_URL",
        "DF_API_BASE_URL",
        "DF_MODEL_NAME",
        "DF_API_KEY",
    ):
        assert env[key]["valueFrom"]["secretKeyRef"] == {
            "name": secret["secretName"],
            "key": key,
        }


def test_production_has_independent_resources() -> None:
    sts, service = load_deployment("prod")
    pod = sts["spec"]["template"]["spec"]
    container = pod["containers"][0]
    env = {item["name"]: item for item in container["env"]}
    manifest = yaml.safe_dump_all([sts, service])
    assert env["PYROMIND_PUBLIC_API_BASE"]["value"] == "https://agent.pyromind.ai"
    assert "DATABASE_PASSWORD" not in env
    assert env["DATABASE_EXPECTED_NAME"]["value"] == "echomind"
    url = plan_database.resolve_database_url(
        {
            "DATABASE_BACKEND": "mariadb",
            "DATABASE_EXPECTED_NAME": env["DATABASE_EXPECTED_NAME"]["value"],
            "DATABASE_URL": "mariadb+pymysql://user:dummy@db.invalid/echomind",
        }
    )
    assert url and url.database == "echomind"
    assert all(
        marker not in manifest
        for marker in (
            "webapp-pre",
            "pre2-",
            "pre-label-studio",
            "echomind-pre",
            "rds.aliyuncs.com",
            "niqi-dev-secret",
        )
    )
    assert pod["imagePullSecrets"][0]["name"] == PROD["PROD_IMAGE_PULL_SECRET"]
    assert env["PYROMIND_SANDBOX_IMAGE"]["value"] == PROD["PROD_SANDBOX_IMAGE"]


def test_pre2_uses_ack_image_and_existing_database() -> None:
    sts, _ = load_deployment("pre2")
    container = sts["spec"]["template"]["spec"]["containers"][0]
    env = {item["name"]: item for item in container["env"]}
    assert container["image"].startswith("pyromind-registry-vpc.cn-shanghai.")
    assert env["DATABASE_EXPECTED_NAME"]["value"] == "echomind-pre"
    assert list(env).index("DATABASE_PASSWORD") < list(env).index("DATABASE_URL")
    url = plan_database.resolve_database_url(
        {
            "DATABASE_BACKEND": "mariadb",
            "DATABASE_EXPECTED_NAME": env["DATABASE_EXPECTED_NAME"]["value"],
            "DATABASE_URL": env["DATABASE_URL"]["value"].replace(
                "$(DATABASE_PASSWORD)", "test="
            ),
        }
    )
    assert url and (url.database, url.password) == ("echomind-pre", "test=")


@pytest.mark.parametrize("stage", ["pre2", "prod"])
def test_dataflow_overrides_image_defaults(
    stage: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    sts, _ = load_deployment(stage)
    container = sts["spec"]["template"]["spec"]["containers"][0]
    env = {item["name"]: item for item in container["env"]}
    # Simulate the kubelet resolving a custom gateway distinct from the main LLM.
    assert list(env).index("DF_API_BASE_URL") < list(env).index("DF_API_URL")
    assert env["DF_API_URL"]["value"] == "$(DF_API_BASE_URL)/chat/completions"
    base = f"https://df-{stage}.invalid/v1"
    for key, value in {
        "LLM_BASE_URL": "https://main.invalid/v1",
        "LLM_MODEL": "main-model",
        "OPENAI_API_KEY": "test-main",
        "DF_API_KEY": "test-df",
        "DF_MODEL_NAME": f"df-{stage}",
        "DF_API_BASE_URL": base,
        "DF_API_URL": env["DF_API_URL"]["value"].replace("$(DF_API_BASE_URL)", base),
    }.items():
        monkeypatch.setenv(key, value)
    conversation = Mock()
    llm = AgentLLMConfig()
    assert (llm.model, llm.base_url, llm.api_key) == (
        "main-model",
        "https://main.invalid/v1",
        "test-main",
    )
    conversation.state.agent.llm = llm
    for profile in ("text", "vision"):
        df = build_dataflow_env(conversation, profile)
        assert df["DF_API_BASE_URL"] == base
        assert df["DF_API_URL"] == f"{base}/chat/completions"
        assert df["DF_MODEL_NAME"] == f"df-{stage}"
        assert df["DF_API_KEY"] == "test-df"


@pytest.mark.parametrize(
    ("stage", "wrong_database"),
    [
        ("prod", "echomind-pre"),
        ("pre2", "echomind"),
        ("prod", "echomind?database=echomind-pre"),
        ("prod", "echomind?db=echomind-pre"),
        ("prod", "echomind?init_command=USE%20other"),
    ],
)
def test_wrong_database_stops_before_migration(
    stage: str, wrong_database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    sts, _ = load_deployment(stage)
    container = sts["spec"]["template"]["spec"]["containers"][0]
    env = {item["name"]: item for item in container["env"]}
    for key in ("APP_ENV", "DATABASE_BACKEND", "DATABASE_EXPECTED_NAME"):
        monkeypatch.setenv(key, env[key]["value"])
    monkeypatch.setenv(
        "DATABASE_URL", f"mariadb+pymysql://user:dummy@db.invalid/{wrong_database}"
    )
    with patch.object(plan_database, "upgrade_database") as migrate:
        with pytest.raises(ValueError, match="DATABASE_EXPECTED_NAME"):
            plan_database.build_experiment_plan_store()
        migrate.assert_not_called()
