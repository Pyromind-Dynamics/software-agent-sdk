import json
from unittest.mock import Mock, patch

import pytest
from pyromind_sdk.client.base import PyroMindAPIError
from pyromind_sdk.client.models import ResourceConfig, VolumeMount
from pyromind_sdk.client.sandbox import SandboxClient

from harness_adapter.pi_adapter.agent_sandbox_client import AgentSandboxClient


async def test_agent_lifecycle_uses_user_cluster_and_rift_gateway(monkeypatch):
    monkeypatch.setenv("DOCKER_RT_RIFT_GATEWAY", "unrelated.invalid")
    base = "https://cluster.invalid/api/v1"
    ticket = ("session-token", 3600, base, "rift.invalid:443")
    detail = {
        "sandbox_id": "sb-test",
        "sandbox_type": "agent",
        "name": "agent-test",
        "status": "Pending",
        "rift_password": "sandbox-secret",
    }
    response = Mock(status_code=200, ok=True, headers={}, content=b"body")
    response.json.return_value = {"success": True, "data": detail}
    with (
        SandboxClient(api_key="user-key", cluster="cn-east-1#pre") as sdk,
        patch("pyromind_sdk.token.fetch_token", return_value=ticket) as exchange,
        patch.object(sdk.session, "send", return_value=response) as request,
        patch.object(sdk, "post", wraps=sdk.post) as post,
    ):
        client = AgentSandboxClient(sdk)
        mount = VolumeMount(host_path="/workspace", mount_path="/workspace")
        created = client.create(
            name="agent-test",
            image="example/image",
            resources=ResourceConfig(cpu="1", memory="2Gi"),
            volume_mounts=[mount],
        )
        assert created.status == "pending"
        assert exchange.call_args.kwargs["cluster"] == "cn-east-1#pre"
        assert post.call_args.kwargs["retry"] is False
        assert request.call_args.kwargs["allow_redirects"] is False
        assert client.base_url == base
        prepared = request.call_args.args[0]
        assert prepared.headers["X-Cluster"] == "cn-east-1#pre"
        assert prepared.headers["Authorization"] == "Bearer session-token"
        assert json.loads(prepared.body) == {
            "sandbox_type": "agent",
            "start_type": "image",
            "name": "agent-test",
            "image": "example/image",
            "entrypoint": ["sleep", "infinity"],
            "resources": {"cpu": "1", "memory": "2Gi"},
            "volume_mounts": [
                {
                    "host_path": "/workspace",
                    "mount_path": "/workspace",
                    "read_only": False,
                }
            ],
        }

        detail["status"] = "Running"
        sandbox = client.get(created.id)
        assert sandbox.status == "running"
        assert "sandbox-secret" not in repr(sandbox)
        assert "rift_password" not in sandbox.model_dump()
        connection = await client.connect(sandbox)
        try:
            assert connection.cfg.gateway == "rift.invalid:443"
            assert connection.sandbox_id == "sb-test"
        finally:
            await connection.close()

        detail["status"] = "Stopped"
        assert client.pause(created.id).status == "stopped"
        detail["status"] = "Pending"
        assert client.resume(created.id).status == "pending"
        detail["status"] = "Stopped"
        client.pause(created.id)
        client.delete(created.id)
        assert [
            (call.args[0].method, call.args[0].url) for call in request.call_args_list
        ] == [
            ("POST", f"{base}/sandboxes"),
            ("GET", f"{base}/sandboxes/sb-test"),
            ("POST", f"{base}/sandboxes/sb-test/pause"),
            ("POST", f"{base}/sandboxes/sb-test/resume"),
            ("POST", f"{base}/sandboxes/sb-test/pause"),
            ("DELETE", f"{base}/sandboxes/sb-test"),
        ]


@pytest.mark.parametrize(
    "change", [{"type": "custom"}, {"id": "other"}, {"status": None}]
)
def test_agent_details_fail_closed_without_printing_credentials(change):
    sdk = Mock(spec=SandboxClient)
    sdk.get.return_value = {
        "id": "sb-test",
        "type": "agent",
        "status": "Running",
        "name": "agent-test",
        "rift_password": "sandbox-secret",
        **change,
    }
    with pytest.raises(RuntimeError) as error:
        AgentSandboxClient(sdk).get("sb-test")
    assert "sandbox-secret" not in str(error.value)


def test_agent_get_propagates_platform_not_found():
    sdk = Mock(spec=SandboxClient)
    failure = PyroMindAPIError("not found", status_code=404)
    sdk.get.side_effect = failure
    with pytest.raises(PyroMindAPIError) as raised:
        AgentSandboxClient(sdk).get("sb-test")
    assert raised.value is failure


def test_agent_recovery_requires_a_unique_exact_name_across_pages():
    sdk = Mock(spec=SandboxClient)
    client = AgentSandboxClient(sdk)
    agent = {"id": "sb-test", "type": "agent", "name": "test", "status": "Pending"}

    def page(number, items):
        return {
            "data": {
                "sandboxes": items,
                "pagination": {"total": 3, "limit": 2, "offset": 2 * (number - 1)},
            }
        }

    sdk.get.side_effect = [
        page(1, [dict(agent, type="custom"), dict(agent, name="test-2")]),
        page(2, [agent]),
    ]
    recovered = client.find_by_name("test")
    assert recovered and recovered.id == "sb-test"
    assert [call.kwargs["params"]["page_num"] for call in sdk.get.call_args_list] == [
        1,
        2,
    ]
    assert sdk.get.call_args.kwargs["params"]["name"] == "test"

    sdk.get.side_effect = [
        page(1, [dict(agent, type="custom"), agent]),
        page(2, [dict(agent, id="sb-other")]),
    ]
    with pytest.raises(RuntimeError, match="Multiple"):
        client.find_by_name("test")


@pytest.mark.parametrize(
    "data",
    [
        {"sandboxes": [{"name": "test"}]},
        {"sandboxes": [], "pagination": {"limit": 20, "offset": 0}},
        {"sandboxes": [], "pagination": {"total": 1, "limit": 20, "offset": 0}},
    ],
)
def test_agent_recovery_rejects_inconclusive_listings(data):
    sdk = Mock(spec=SandboxClient)
    sdk.get.return_value = {"data": data}
    with pytest.raises(RuntimeError):
        AgentSandboxClient(sdk).find_by_name("test")


def test_agent_recovery_accepts_unpaginated_and_empty_lists():
    sdk = Mock(spec=SandboxClient)
    client = AgentSandboxClient(sdk)
    sdk.get.return_value = {"data": [{"name": "test", "sandbox_type": "custom"}]}
    assert client.find_by_name("test") is None
    sdk.get.return_value = {"data": {"sandboxes": []}}
    assert client.find_by_name("test") is None
    sdk.get.return_value = {"data": {"sandboxes": [], "pagination": {"total": 0}}}
    assert client.find_by_name("test") is None
