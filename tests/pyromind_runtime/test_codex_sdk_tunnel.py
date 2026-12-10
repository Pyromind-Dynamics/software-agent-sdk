from __future__ import annotations

import asyncio
import sys

import httpx
import pytest
from pydantic import SecretStr
from pyromind_sdk import PyroMindAPIClient
from pyromind_sdk.client.base import PyroMindAPIError
from pyromind_sdk.client.models import TrainingTaskCreateRequest
from pyromind_sdk.token import TokenError

from harness_adapter.codex_adapter.sdk_tunnel import (
    SandboxSDKTunnel,
    SDKReply,
    SDKRequest,
)
from harness_adapter.submission_ledger import SubmissionRejected, SubmissionUncertain


async def test_normal_sdk_uses_scoped_ticket_through_the_terminal(
    platform_terminal_pty,
):
    calls = []

    async def handle(request: SDKRequest) -> SDKReply:
        if request.cluster != "cn-east-1":
            raise PermissionError("wrong cluster")
        calls.append(request)
        return SDKReply(
            200,
            {
                "success": True,
                "data": {
                    "task_id": "verified-task",
                    "name": "probe",
                    "status": "pending",
                },
            },
        )

    terminal_url, _ = platform_terminal_pty
    tunnel = SandboxSDKTunnel(SecretStr(terminal_url), handle, python=sys.executable)
    await tunnel.start()
    assert tunnel.base_url is not None
    base_url = tunnel.base_url
    try:
        async with httpx.AsyncClient() as client:
            response = await client.post(tunnel.base_url + "/studio/tasks", json={})
            assert response.status_code == 401
            response = await client.post(
                tunnel.base_url + "/studio/tasks",
                headers={
                    "Authorization": "Bearer " + tunnel.ticket.get_secret_value(),
                    "X-Cluster": "us-west-2",
                },
                json={},
            )
            assert response.status_code == 403
            for body in (
                {"purpose": "ws_terminal", "cluster": "cn-east-1"},
                {
                    "purpose": "http",
                    "cluster": "cn-east-1",
                    "api_base_url": "https://untrusted.example",
                },
            ):
                response = await client.post(
                    tunnel.base_url + "/auth/token",
                    headers={
                        "Authorization": "Bearer " + tunnel.ticket.get_secret_value()
                    },
                    json=body,
                )
                assert response.status_code == 403
        assert not calls

        def submit():
            with PyroMindAPIClient(
                base_url=tunnel.base_url,
                api_key=tunnel.ticket.get_secret_value(),
                cluster="cn-east-1",
                max_retries=0,
            ) as client:
                return client.studio.create(
                    TrainingTaskCreateRequest(
                        name="probe",
                        workflow={"nodes": [], "edges": []},
                        out_id="authorized",
                    )
                )

        receipt = await asyncio.to_thread(submit)
        assert receipt.task_id == "verified-task"
        assert len(calls) == 1
        assert calls[0].path == "/studio/tasks"
        assert calls[0].method == "POST"
        assert isinstance(calls[0].body, dict)
        assert calls[0].body["out_id"] == "authorized"
    finally:
        await tunnel.close()
    async with httpx.AsyncClient() as client:
        with pytest.raises(httpx.ConnectError):
            await client.get(base_url)


@pytest.mark.parametrize(
    ("failure", "status"),
    [
        (RuntimeError("server-only-marker-secret"), 502),
        (SubmissionRejected(422), 422),
        (PermissionError("private-authorization-detail"), 403),
        (SubmissionUncertain("private-receipt-detail"), 409),
    ],
)
async def test_sdk_expiry_and_errors_do_not_expose_trusted_secrets(
    platform_terminal_pty, failure, status
):
    async def handle(request: SDKRequest) -> SDKReply:
        raise failure

    terminal_url, _ = platform_terminal_pty
    tunnel = SandboxSDKTunnel(SecretStr(terminal_url), handle, python=sys.executable)
    await tunnel.start()
    assert tunnel.base_url is not None
    headers = {"Authorization": "Bearer " + tunnel.ticket.get_secret_value()}
    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(tunnel.base_url + "/nodes", headers=headers)
            assert response.status_code == status
            assert "server-only-marker-secret" not in response.text

            def submit_with_sdk():
                with PyroMindAPIClient(
                    base_url=tunnel.base_url,
                    api_key=tunnel.ticket.get_secret_value(),
                    cluster="cn-east-1",
                    max_retries=0,
                ) as sdk:
                    sdk.studio.create(
                        TrainingTaskCreateRequest(
                            name="denied-probe",
                            workflow={"nodes": [], "edges": []},
                            out_id="untrusted-context",
                        )
                    )

            with pytest.raises(PyroMindAPIError) as sdk_failure:
                await asyncio.to_thread(submit_with_sdk)
            assert sdk_failure.value.status_code == (None if status == 502 else status)
            assert "private-" not in str(sdk_failure.value)
            tunnel._expires = 0
            response = await client.get(tunnel.base_url + "/nodes", headers=headers)
            assert response.status_code == 401
            with pytest.raises(TokenError, match="HTTP 401"):
                await asyncio.to_thread(submit_with_sdk)
    finally:
        await tunnel.close()
