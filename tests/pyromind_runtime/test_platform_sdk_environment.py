import asyncio
import json
import re
from contextlib import closing, nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, Mock

import httpx
import pytest
from pyromind_sdk import PyroMindAPIClient
from pyromind_sdk.client.base import PyroMindAPIError
from pyromind_sdk.client.evaluation import EvaluationClient
from pyromind_sdk.exec_stream import SandboxExecStreamError
from pyromind_sdk.token import TokenError
from requests.exceptions import ReadTimeout

import harness_adapter.pi_adapter.business_tool_host as host_module
from harness_adapter.pi_adapter import checkpoint_preflight
from harness_adapter.pi_adapter.actor_workspace import (
    ActorStartupUnconfirmed,
    ActorTransport,
)
from harness_adapter.pi_adapter.adapter import PI_CAPABILITIES, PiAdapter, _PiSession
from harness_adapter.pi_adapter.agent_workspace import AgentWorkspace
from harness_adapter.pi_adapter.business_tool_host import (
    PLATFORM_SDK_TOOL_NAMES,
    ToolExecutionContext,
)
from harness_adapter.pi_adapter.fixed_actor import FixedActorExecutionManager
from harness_adapter.pi_adapter.persistence import PiSessionFiles
from harness_adapter.pi_adapter.sdk_environment import (
    PLATFORM_SDK_INSTRUCTIONS,
    SDK_ATOMIC_TOOL_NAMES,
    SDK_REMOTE_STORAGE_TOOL_NAMES,
    PlatformSDKSetupError,
)
from harness_adapter.pi_adapter.sdk_reads import Query
from pyromind_agent_server.agent_profiles.pyromind import PYROMIND_TOOL_ALLOWLIST
from pyromind_common.platform.evaluation_jobs import CheckpointEvalRequest
from pyromind_common.platform.workflows import submit_validated_workflow
from pyromind_common.tools.data_preparation.platform_submit import (
    TASK_ASSOCIATION_DIRNAME,
    DataPreparationTaskAssociation,
    DataPreparationTaskStore,
)
from pyromind_common.tools.sandbox.definition import default_sandbox_image
from pyromind_common.tools.utils import pyromind_api_client
from pyromind_runtime.application.checkpoint_ready import register_ready
from pyromind_runtime.application.pipeline_runs import PipelineRuns
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.snapshot import ConversationSnapshot, ExternalTaskState
from pyromind_runtime.domain.task_correlation import TaskOrigin
from pyromind_runtime.infrastructure.sqlite_checkpoint_evaluations import (
    CheckpointEvaluations,
)
from pyromind_runtime.ports.checkpoint_evaluations import current_eval_claim


_LEGACY_SUBMISSION_TOOLS = frozenset(
    {
        "df_submit_pipeline",
        "df_submit_evaluation",
        "submit_workflow",
        "workflow_debug",
        "run_dataset_cleaning",
        "edp_render",
        "edp_submit",
        "edp_aggregate",
    }
)
_MIGRATED_SUBMISSION_TOOLS = frozenset(
    {
        "df_submit_pipeline",
        "submit_workflow",
        "workflow_debug",
        "run_dataset_cleaning",
        "edp_render",
        "edp_submit",
        "edp_aggregate",
        "df_submit_evaluation",
    }
)


def test_sdk_instructions_provide_executable_client_and_submission_imports():
    reference = "knowledge/sdk/agent-operations.mdx"
    assert reference in PLATFORM_SDK_INSTRUCTIONS
    assert "submit_validated_workflow" not in PLATFORM_SDK_INSTRUCTIONS
    guide = (Path(__file__).resolve().parents[2] / reference).read_text()
    examples = re.findall(r"```python\n(.*?)\n```", guide, flags=re.DOTALL)
    submission = next(
        block for block in examples if "task = submit_validated_workflow(" in block
    )
    imports = "\n".join(
        line for line in submission.splitlines() if line.startswith("from ")
    )
    namespace: dict[str, object] = {}
    exec(compile(imports, reference, "exec"), namespace)
    assert namespace["PyroMindAPIClient"] is PyroMindAPIClient
    assert namespace["submit_validated_workflow"] is submit_validated_workflow
    assert "validated_workflow_path" in submission
    assert "list_tasks_by_out_id" in guide


@pytest.fixture
def sdk_session(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "harness_adapter.pi_adapter.adapter.prepare_host_sdk",
        lambda: "/prepared/sdk/bin/python",
    )
    adapter = PiAdapter(tmp_path, terminal_backend="os-sandbox")
    files = PiSessionFiles(tmp_path)
    config = {"profile_id": "pyromind", "tool_allowlist": None}
    files.initialize(config)
    session = _PiSession(
        "sdk-conversation",
        tmp_path,
        files,
        config,
        RequestContext(
            user_id="42",
            profile_id="pyromind",
            cookie="auth_token=request-token",
            x_cluster="cn-east-1#pre2",
        ),
    )
    return adapter, session, adapter._business_tools


@pytest.fixture
def historical_sdk_session(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "local-model-key")

    async def attach(task, *, profile="pyromind", allowlist=None):
        conversation_id = "historical-sdk-session"
        workspace = tmp_path / conversation_id
        files = PiSessionFiles(workspace)
        files.initialize(
            {
                "profile_id": profile,
                "tool_allowlist": allowlist,
                "delegated_roles": [],
                "model": {"id": "local-model"},
            }
        )
        snapshot = ConversationSnapshot(
            conversation_id=conversation_id,
            capabilities=PI_CAPABILITIES,
            external_tasks=(ExternalTaskState.model_validate(task),) if task else (),
        )
        product = workspace / "product"
        product.mkdir()
        (product / "snapshot.json").write_text(snapshot.model_dump_json())
        context = RequestContext(
            user_id="42", profile_id=profile, cookie="auth_token=current-request-token"
        )
        adapter = PiAdapter(tmp_path, terminal_backend="os-sandbox")
        adapter.set_sdk_context_provider(AsyncMock())
        adapter.set_workflow_preparer(AsyncMock())
        monkeypatch.setattr(adapter, "_start_runner", AsyncMock())

        await adapter.attach_session(conversation_id, context)

        return adapter, adapter._sessions[conversation_id]

    return attach


@pytest.mark.parametrize(
    ("route", "env", "cluster"),
    [
        (None, "prod", "us-west-1"),
        ("cn-east-1#pre2", "pre2", "cn-east-1"),
        ("us-west-2#pre", "pre", "us-west-2"),
    ],
)
async def test_sdk_environment_uses_request_identity_and_explicit_route(
    tmp_path, monkeypatch, sdk_session, route, env, cluster
):
    _, session, host = sdk_session
    # This route test expects no optional model credentials from the host.
    for name in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    prefix = "" if env == "prod" else f"{env}-"
    base_url = f"https://{prefix}api-portal.pyromind.ai/api/v1"
    calls = []

    def client_factory(**params: Any) -> PyroMindAPIClient:
        calls.append(params)
        return PyroMindAPIClient(
            api_key="derived-sdk-key",
            base_url=base_url,
            cluster=route or "us-west-1",
        )

    monkeypatch.setattr(host_module, "create_workflow_api_client", client_factory)
    monkeypatch.setenv("PYROMIND_API_KEY", "unrelated-host-account")
    context = ToolExecutionContext(
        conversation_id=session.session_id,
        workspace_root=tmp_path,
        request_context=replace(session.context, x_cluster=route),
        model_configuration={},
    )

    environment = await host.sdk_environment(context)

    assert environment == {
        "PYROMIND_API_KEY": "derived-sdk-key",
        "PYROMIND_BASE_URL": base_url,
        "PYROMIND_CLUSTER": route or "us-west-1",
        "PYROMIND_SANDBOX_DEFAULT_IMAGE": default_sandbox_image(route),
        "PYROMIND_TASK_ASSOCIATIONS": "[]",
    }
    assert calls == [
        {
            "env": env,
            "cluster": cluster,
            "auth_token": "request-token",
            "headers": {
                "cookie": "auth_token=request-token",
                "x-cluster": route or "us-west-1",
            },
            "cache_access_key": True,
        }
    ]


async def test_sdk_environment_exports_configured_image_and_current_task_snapshot(
    monkeypatch, sdk_session
):
    adapter, session, host = sdk_session
    session.extra["sandbox_default_image"] = " registry.local/custom-sandbox:1 "
    records = [{"task_id": "123", "run_id": "run-1", "output_dir": "/workspace/run-1"}]
    runs = Mock(spec=PipelineRuns)
    runs.task_associations.return_value = records
    provider = Mock(return_value=runs)
    monkeypatch.setattr(host, "_pipeline_runs", provider)
    monkeypatch.setattr(
        host_module,
        "create_workflow_api_client",
        lambda **params: PyroMindAPIClient(api_key="derived-sdk-key"),
    )

    environment = await host.sdk_environment(adapter._control_tool_context(session))

    assert environment["PYROMIND_SANDBOX_DEFAULT_IMAGE"] == (
        "registry.local/custom-sandbox:1"
    )
    assert json.loads(environment["PYROMIND_TASK_ASSOCIATIONS"]) == records
    provider.assert_called_once_with(session.session_id)
    runs.task_associations.assert_called_once_with()


async def test_sdk_environment_reuses_key_without_caching_task_associations(
    monkeypatch, sdk_session
):
    adapter, session, host = sdk_session
    context = adapter._control_tool_context(session)
    context = replace(
        context,
        request_context=replace(
            context.request_context, cookie="auth_token=sdk-cache-integration-token"
        ),
    )
    exchange = Mock(return_value="cached-sdk-key")
    monkeypatch.setattr(pyromind_api_client, "get_api_key", exchange)
    runs = Mock(spec=PipelineRuns)
    runs.task_associations.return_value = []
    monkeypatch.setattr(host, "_pipeline_runs", Mock(return_value=runs))

    first = await host.sdk_environment(context)
    records = [{"task_id": "123", "run_id": "run-1", "output_dir": "/workspace/run-1"}]
    runs.task_associations.return_value = records
    second = await host.sdk_environment(context)

    assert first["PYROMIND_API_KEY"] == second["PYROMIND_API_KEY"] == "cached-sdk-key"
    assert json.loads(first["PYROMIND_TASK_ASSOCIATIONS"]) == []
    assert json.loads(second["PYROMIND_TASK_ASSOCIATIONS"]) == records
    assert exchange.call_count == 1


@pytest.mark.parametrize("configured", [True, False])
async def test_sdk_environment_exports_only_configured_session_model_credentials(
    monkeypatch, sdk_session, configured
):
    adapter, session, host = sdk_session
    for name in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(
        host_module,
        "create_workflow_api_client",
        lambda **params: PyroMindAPIClient(api_key="derived-sdk-key"),
    )
    model = (
        {
            "base_url": " https://model.example/v1/ ",
            "api_key": "model-access-key",
            "model": "session-model",
        }
        if configured
        else {}
    )
    context = replace(adapter._control_tool_context(session), model_configuration=model)

    environment = await host.sdk_environment(context)

    expected = (
        {
            "LLM_BASE_URL": "https://model.example",
            "LLM_AUTH_TOKEN": "model-access-key",
            "LLM_MODEL": "session-model",
        }
        if configured
        else {}
    )
    actual = {
        name: value for name, value in environment.items() if name.startswith("LLM_")
    }
    assert actual == expected
    assert "request-token" not in repr(environment)


async def test_sdk_snapshot_preserves_legacy_aliases_only_for_current_conversation(
    tmp_path, monkeypatch, sdk_session
):
    adapter, session, host = sdk_session
    session.workspace_root = tmp_path / "workspace"
    store = DataPreparationTaskStore(tmp_path / TASK_ASSOCIATION_DIRNAME)
    for task_id, owner, updated_at in (
        ("legacy-old", session.session_id, "2024-01-01"),
        ("legacy-new", session.session_id, "2025-01-01"),
        ("foreign", "another-conversation", "2026-01-01"),
    ):
        association = DataPreparationTaskAssociation(
            task_id=task_id,
            conversation_id=owner,
            run_id="same-run",
            output_dir="/workspace/same-output",
            input_path="/workspace/input.jsonl",
            script_path="/workspace/pipeline.py",
        )
        association.updated_at = updated_at
        store.save(association)
    (store.root / "broken.json").write_text("{broken")
    (store.root / "incomplete.json").write_text('{"task_id": "incomplete"}')
    product_record = {
        "task_id": "product-task",
        "run_id": "same-run",
        "output_dir": "/workspace/same-output",
    }
    runs = Mock(spec=PipelineRuns)
    runs.task_associations.return_value = [product_record]
    monkeypatch.setattr(host, "_pipeline_runs", lambda scope: runs)
    monkeypatch.setattr(
        host_module,
        "create_workflow_api_client",
        lambda **params: PyroMindAPIClient(api_key="derived-sdk-key"),
    )

    environment = await host.sdk_environment(adapter._control_tool_context(session))
    records = json.loads(environment["PYROMIND_TASK_ASSOCIATIONS"])

    assert records == [
        product_record,
        {**product_record, "task_id": "legacy-new"},
        {**product_record, "task_id": "legacy-old"},
    ]
    assert str(tmp_path) not in environment["PYROMIND_TASK_ASSOCIATIONS"]


async def test_sdk_environment_does_not_return_authentication_errors(
    tmp_path, monkeypatch, sdk_session, caplog
):
    adapter, session, host = sdk_session

    def failed_factory(**params):
        raise RuntimeError("request-token and derived-sdk-key must not escape")

    monkeypatch.setattr(host_module, "create_workflow_api_client", failed_factory)

    with pytest.raises(PermissionError, match="credentials are unavailable") as error:
        await host.sdk_environment(adapter._control_tool_context(session))

    assert "request-token" not in str(error.value)
    assert "derived-sdk-key" not in str(error.value)
    assert "reason=RuntimeError" in caplog.text
    assert "request-token" not in caplog.text
    assert "derived-sdk-key" not in caplog.text


async def test_sdk_rpc_credentials_failure_returns_no_environment(
    monkeypatch, sdk_session
):
    adapter, session, host = sdk_session
    provider = AsyncMock(side_effect=PermissionError("Credentials are unavailable"))
    monkeypatch.setattr(host, "sdk_environment", provider)
    task_context = AsyncMock()
    adapter.set_sdk_context_provider(task_context)

    assert await adapter._runner_request(session, "platform.sdk_environment", {}) == {}
    provider.assert_awaited_once()
    task_context.assert_not_awaited()


@pytest.mark.parametrize("ca_bundle", [None, "/etc/ssl/certs/actor-ca.pem"])
async def test_fixed_actor_keeps_local_sdk_when_portal_key_is_unavailable(
    monkeypatch, sdk_session, ca_bundle
):
    adapter, session, host = sdk_session
    monkeypatch.setenv("PYROMIND_SANDBOX_ACTOR_URL", "http://router.test")
    monkeypatch.setenv("PYROMIND_SANDBOX_ACTOR_TARGET", "dev/test")
    if ca_bundle:
        monkeypatch.setenv("PYROMIND_SANDBOX_ACTOR_CA_BUNDLE", ca_bundle)
    else:
        monkeypatch.delenv("PYROMIND_SANDBOX_ACTOR_CA_BUNDLE", raising=False)
    actor = FixedActorExecutionManager.from_env()
    assert actor is not None
    monkeypatch.setattr(adapter, "_sandbox", actor)
    monkeypatch.setattr(adapter, "_terminal_backend", "sandbox")
    python = "/tmp/actor-sdk/bin/python"
    monkeypatch.setattr(actor, "sdk_python", AsyncMock(return_value=python))
    monkeypatch.setattr(
        ActorTransport,
        "execute",
        Mock(side_effect=httpx.ConnectError("Optional processor probe unavailable")),
    )
    monkeypatch.setattr(
        actor, "debug_state_path", AsyncMock(return_value="/workspace/state")
    )
    exchange = AsyncMock(
        side_effect=[PermissionError(), {"PYROMIND_API_KEY": "fresh-ak"}]
    )
    monkeypatch.setattr(host, "sdk_environment", exchange)
    signing = AsyncMock(return_value={})
    adapter.set_sdk_context_provider(signing)

    first = await adapter._runner_request(session, "platform.sdk_environment", {})
    assert first == {"PYROMIND_SDK_PYTHON": python}
    signing.assert_not_awaited()
    second = await adapter._runner_request(session, "platform.sdk_environment", {})
    assert second["PYROMIND_API_KEY"] == "fresh-ak"
    assert second["PYROMIND_SDK_PYTHON"] == python
    assert "PYROMIND_TRAIN_PROCESSOR_PYTHON" not in second
    assert second.get("REQUESTS_CA_BUNDLE") == ca_bundle
    assert second.get("SSL_CERT_FILE") == ca_bundle
    signing.assert_awaited_once()


async def test_sdk_rpc_refreshes_signed_context_without_persisting_it(
    tmp_path, monkeypatch, sdk_session
):
    adapter, session, host = sdk_session
    environments = [
        {"PYROMIND_API_KEY": "first-account-key"},
        {"PYROMIND_API_KEY": "second-account-key"},
    ]
    monkeypatch.setattr(host, "sdk_environment", AsyncMock(side_effect=environments))
    contexts = [
        {
            "PYROMIND_TASK_CONTEXTS": json.dumps({"workflow_run": f"signed-{index}"}),
            "PYROMIND_PROJECT_EXECUTIONS": "[]",
        }
        for index in (1, 2)
    ]
    provider = AsyncMock(side_effect=contexts)
    adapter.set_sdk_context_provider(provider)
    first_request = session.context

    first = await adapter._runner_request(session, "platform.sdk_environment", {})
    session.context = replace(
        session.context, cookie="auth_token=renewed-token", x_cluster="us-west-1"
    )
    second = await adapter._runner_request(session, "platform.sdk_environment", {})

    for result, expected in ((first, contexts[0]), (second, contexts[1])):
        assert {name: result[name] for name in expected} == expected
        assert result["PYROMIND_SDK_PYTHON"] == "/prepared/sdk/bin/python"
        assert result["PYROMIND_DEBUG_STATE_PATH"] == str(
            tmp_path / "public_data/.pyromind/workflow-debug-state.json"
        )
    assert [call.args for call in provider.await_args_list] == [
        (session.session_id, first_request),
        (session.session_id, session.context),
    ]
    for path in tmp_path.rglob("*.json"):
        assert "signed-1" not in path.read_text()
        assert "signed-2" not in path.read_text()


async def test_sdk_rpc_merges_project_and_legacy_stop_aliases(monkeypatch, sdk_session):
    adapter, session, host = sdk_session
    legacy = {
        "task_id": "legacy-task",
        "run_id": "legacy-run",
        "output_dir": "/workspace/legacy-output",
    }
    project = {"task_id": "sdk-project-task", "run_id": None, "output_dir": None}
    monkeypatch.setattr(
        host,
        "sdk_environment",
        AsyncMock(
            return_value={
                "PYROMIND_API_KEY": "current-account-key",
                "PYROMIND_TASK_ASSOCIATIONS": json.dumps([legacy]),
            }
        ),
    )
    adapter.set_sdk_context_provider(
        AsyncMock(return_value={"PYROMIND_TASK_ASSOCIATIONS": json.dumps([project])})
    )

    result = await adapter._runner_request(session, "platform.sdk_environment", {})

    assert json.loads(result["PYROMIND_TASK_ASSOCIATIONS"]) == [project, legacy]


@pytest.mark.parametrize("stage", ["preparation", "project"])
async def test_echomind_main_uses_current_account_sdk_without_adding_legacy_tools(
    monkeypatch, sdk_session, stage
):
    adapter, session, host = sdk_session
    submissions = {"df_submit_pipeline", "df_submit_evaluation", "submit_workflow"}
    allowed = ["read", "write", "edit", "terminal"]
    if stage == "project":
        allowed += [*sorted(submissions), "df_stop_task"]
    session.config.update(
        profile_id="echomind", tool_allowlist=allowed, delegated_roles=[]
    )
    session.context = replace(session.context, profile_id="echomind")
    adapter.set_workflow_preparer(AsyncMock())
    monkeypatch.setattr(
        host,
        "sdk_environment",
        AsyncMock(return_value={"PYROMIND_API_KEY": "current-account-key"}),
    )
    context_provider = AsyncMock(
        return_value={
            "PYROMIND_TASK_CONTEXTS": "{}",
            "PYROMIND_PROJECT_EXECUTIONS": "[]",
        }
    )
    adapter.set_sdk_context_provider(context_provider)

    result = await adapter._runner_request(session, "platform.sdk_environment", {})
    names = {spec["name"] for spec in adapter._tool_specs(session)}

    assert result["PYROMIND_API_KEY"] == "current-account-key"
    context_provider.assert_awaited_once_with(session.session_id, session.context)
    assert SDK_ATOMIC_TOOL_NAMES.isdisjoint(names)
    assert _LEGACY_SUBMISSION_TOOLS & names == (
        submissions - _MIGRATED_SUBMISSION_TOOLS if stage == "project" else set()
    )


async def test_sdk_context_authority_can_reject_legacy_roles(monkeypatch, sdk_session):
    adapter, session, host = sdk_session
    session.config.update(profile_id="echomind", tool_allowlist=["terminal"])
    session.context = replace(session.context, profile_id="echomind")
    monkeypatch.setattr(
        host,
        "sdk_environment",
        AsyncMock(return_value={"PYROMIND_API_KEY": "current-account-key"}),
    )
    provider = AsyncMock(side_effect=PermissionError("Legacy roles are not enabled"))
    adapter.set_sdk_context_provider(provider)

    with pytest.raises(PermissionError, match="Legacy roles"):
        await adapter._runner_request(session, "platform.sdk_environment", {})
    provider.assert_awaited_once_with(session.session_id, session.context)


@pytest.mark.parametrize("backend", ["os-sandbox", "sandbox"])
async def test_sdk_setup_failure_is_explicit_without_leaking_credentials(
    monkeypatch, sdk_session, caplog, backend
):
    adapter, session, host = sdk_session
    adapter._terminal_backend = backend
    monkeypatch.setattr(
        host,
        "sdk_environment",
        AsyncMock(
            return_value={
                "PYROMIND_API_KEY": "derived-sdk-key",
                "PYROMIND_BASE_URL": "https://api-portal.pyromind.ai/api/v1",
                "PYROMIND_CLUSTER": "us-west-1",
            }
        ),
    )
    prepare = AsyncMock(side_effect=RuntimeError("derived-sdk-key must not escape"))
    monkeypatch.setattr(adapter._sandbox_for(session), "sdk_python", prepare)
    prepare_host = Mock(side_effect=RuntimeError("derived-sdk-key must not escape"))
    monkeypatch.setattr(
        "harness_adapter.pi_adapter.adapter.prepare_host_sdk", prepare_host
    )

    with pytest.raises(RuntimeError, match="Platform SDK setup failed") as error:
        await adapter._runner_request(session, "platform.sdk_environment", {})
    if backend == "sandbox":
        prepare.assert_awaited_once()
        prepare_host.assert_not_called()
    else:
        prepare_host.assert_called_once_with()
        prepare.assert_not_awaited()
    migrated = SDK_ATOMIC_TOOL_NAMES - (
        {"sandbox_terminal"} if backend == "os-sandbox" else set()
    )
    assert migrated.isdisjoint(spec["name"] for spec in adapter._tool_specs(session))
    assert "derived-sdk-key" not in str(error.value)
    assert "derived-sdk-key" not in caplog.text


@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        (
            "timeout",
            {"connection_reason": "token_exchange", "transport_error": "ReadTimeout"},
        ),
        ("denied", {"connection_reason": "token_exchange", "http_status": 403}),
        ("gateway", {"connection_reason": "access_denied", "ws_close_code": 4001}),
    ],
)
async def test_debug_budget_setup_reports_safe_stream_failure_once(
    sdk_session, monkeypatch, caplog, failure, expected
):
    adapter, session, host = sdk_session
    adapter._terminal_backend = "sandbox"
    monkeypatch.setattr(
        host, "sdk_environment", AsyncMock(return_value={"PYROMIND_API_KEY": "sdk-key"})
    )
    manager = adapter._sandbox_for(session)
    monkeypatch.setattr(manager, "sdk_python", AsyncMock(return_value="/sdk/python"))

    def reject(**kwargs):
        if failure == "timeout":
            raise TokenError("private-message") from ReadTimeout("private-cause")
        if failure == "denied":
            raise TokenError("token exchange rejected (HTTP 403) at private-url")
        raise SandboxExecStreamError(
            "exec stream closed by server before any exit: private-reason", "4001"
        )

    sdk = Mock()
    sdk.exec_command_stream.side_effect = reject
    workspace = AgentWorkspace(
        "/workspace", Mock(sandbox_id="private-sandbox"), sdk=sdk
    )

    async def sync(*args, **kwargs):
        return await asyncio.to_thread(workspace.checked_command, "private-script")

    monkeypatch.setattr(manager, "debug_state_path", sync)
    with pytest.raises(RuntimeError, match="Platform SDK setup failed") as caught:
        await adapter._runner_request(session, "platform.sdk_environment", {})
    details = json.loads(str(caught.value).split(": ", 1)[1])
    assert details.pop("elapsed_ms") >= 0
    if failure == "timeout":
        hint = details.pop("next_action")
        assert "before the requested terminal command started" in hint
        assert "no earlier write is unresolved" in hint
        assert "identical command once" in hint
    assert details == {
        "stage": "debug_budget_sync",
        "exception": "AgentCommandRejected",
        "channel": "middleware" if failure == "gateway" else "unknown",
        "output_bytes": 0,
        **expected,
    }
    sdk.exec_command_stream.assert_called_once()
    for secret in ("private-", "sdk-key"):
        assert secret not in str(caught.value) + caplog.text


@pytest.mark.parametrize("stage", ["sdk_interpreter", "debug_budget_sync"])
@pytest.mark.parametrize("failure", ["unauthorized", "unavailable", "unconfirmed"])
async def test_sdk_preflight_reports_safe_stage_and_http_details(
    sdk_session, monkeypatch, caplog, stage, failure
):
    adapter, session, host = sdk_session
    adapter._terminal_backend = "sandbox"
    monkeypatch.setattr(
        host, "sdk_environment", AsyncMock(return_value={"PYROMIND_API_KEY": "sdk-key"})
    )
    interpreter = AsyncMock(return_value="/tmp/sdk/bin/python")
    budget = AsyncMock(return_value="/workspace/state.json")
    monkeypatch.setattr(adapter._sandbox_for(session), "sdk_python", interpreter)
    monkeypatch.setattr(adapter._sandbox_for(session), "debug_state_path", budget)
    request = httpx.Request(
        "GET",
        "https://user:private-password@router.test/exec/remote-run?token=query-secret",
    )
    status = 401 if failure == "unauthorized" else 503
    error = httpx.HTTPStatusError(
        "private-exception-text",
        request=request,
        response=httpx.Response(status, text="private-response-body"),
    )
    failing = interpreter if stage == "sdk_interpreter" else budget
    failing.side_effect = (
        ActorStartupUnconfirmed("remote-run", error)
        if failure == "unconfirmed"
        else error
    )
    with pytest.raises(RuntimeError, match="Platform SDK setup failed") as caught:
        await adapter._runner_request(session, "platform.sdk_environment", {})
    details = json.loads(str(caught.value).split(": ", 1)[1])
    assert details == {
        "stage": stage,
        "exception": "ActorStartupUnconfirmed"
        if failure == "unconfirmed"
        else "HTTPStatusError",
        "http_status": status,
        "method": "GET",
        "path": "/exec/remote-run",
        "run_id": "remote-run",
    }
    assert failing.await_count == 1
    if stage == "sdk_interpreter":
        budget.assert_not_awaited()
    else:
        assert budget.call_args.kwargs == {"initialize_only": True}
    for secret in (
        "private-password",
        "query-secret",
        "private-exception-text",
        "private-response-body",
        "sdk-key",
    ):
        assert secret not in str(caught.value) + caplog.text
    failing.side_effect = None
    ready = await adapter._runner_request(session, "platform.sdk_environment", {})
    assert ready["PYROMIND_SDK_PYTHON"] == "/tmp/sdk/bin/python"
    assert ready["PYROMIND_DEBUG_STATE_PATH"] == "/workspace/state.json"


@pytest.mark.parametrize("backend", ["os-sandbox", "sandbox"])
def test_sdk_migration_omits_covered_atomic_schemas(sdk_session, backend):
    adapter, session, host = sdk_session
    adapter._terminal_backend = backend
    retained = {"sandbox_terminal"} if backend == "os-sandbox" else set()

    exposed = {spec["name"] for spec in adapter._tool_specs(session)}

    assert SDK_ATOMIC_TOOL_NAMES & exposed == retained
    assert SDK_ATOMIC_TOOL_NAMES <= {
        spec["name"] for spec in host.specs(sandbox=backend == "sandbox")
    }


@pytest.mark.parametrize("profile", ["pyromind", "echomind"])
@pytest.mark.parametrize("sdk_enabled", [True, False])
def test_inspection_uses_sdk_without_requiring_submission_context(
    sdk_session, profile, sdk_enabled
):
    adapter, session, host = sdk_session
    session.config["profile_id"] = profile
    session.context = replace(session.context, profile_id=profile)
    if profile == "echomind":
        session.config["tool_allowlist"] = ["terminal", "inspect_workflow_task"]
    adapter._platform_sdk_configured = sdk_enabled

    exposed = {spec["name"] for spec in adapter._tool_specs(session)}

    assert ("inspect_workflow_task" in exposed) is not sdk_enabled
    assert "inspect_workflow_task" in {
        spec["name"] for spec in host.specs(sandbox=False)
    }


def test_remote_main_keeps_only_four_platform_tools(sdk_session):
    adapter, session, host = sdk_session
    adapter._terminal_backend = "sandbox"
    session.config["tool_allowlist"] = list(PYROMIND_TOOL_ALLOWLIST)
    adapter.set_sdk_context_provider(AsyncMock())
    adapter.set_workflow_preparer(AsyncMock())
    host.version_call = AsyncMock()

    names = {spec["name"] for spec in adapter._tool_specs(session)}
    platform_names = PLATFORM_SDK_TOOL_NAMES | {
        "training_analysis",
        "label_studio_project",
    }

    assert names & platform_names == {
        "get_storage_url",
        "validate_workflow_dsl",
        "training_analysis",
        "label_studio_project",
    }
    assert {"product_versions", "update_plan"} <= names
    assert SDK_REMOTE_STORAGE_TOOL_NAMES.isdisjoint(names)
    assert SDK_REMOTE_STORAGE_TOOL_NAMES <= {
        spec["name"] for spec in host.specs(sandbox=False)
    }


@pytest.mark.parametrize("backend", ["os-sandbox", "sandbox"])
@pytest.mark.parametrize("sdk_enabled", [True, False])
def test_storage_tool_filter_requires_remote_sdk(sdk_session, backend, sdk_enabled):
    adapter, session, host = sdk_session
    adapter._terminal_backend = backend
    adapter._platform_sdk_configured = sdk_enabled
    exposed = {spec["name"] for spec in adapter._tool_specs(session)}
    original = {spec["name"] for spec in host.specs(sandbox=backend == "sandbox")}
    retained = (
        set()
        if backend == "sandbox" and sdk_enabled
        else SDK_REMOTE_STORAGE_TOOL_NAMES & original
    )

    assert SDK_REMOTE_STORAGE_TOOL_NAMES & exposed == retained


@pytest.mark.parametrize("backend", ["os-sandbox", "sandbox"])
@pytest.mark.parametrize("sdk_enabled", [True, False])
@pytest.mark.parametrize("context_enabled", [True, False])
def test_submission_catalog_hides_only_deployed_sdk_paths(
    sdk_session, backend, sdk_enabled, context_enabled
):
    adapter, session, _ = sdk_session
    adapter._terminal_backend = backend
    adapter._platform_sdk_configured = sdk_enabled
    adapter.set_workflow_preparer(AsyncMock())
    if context_enabled:
        adapter.set_sdk_context_provider(AsyncMock())

    names = {spec["name"] for spec in adapter._tool_specs(session)}

    migrated = (
        _MIGRATED_SUBMISSION_TOOLS if sdk_enabled and context_enabled else frozenset()
    )
    assert _LEGACY_SUBMISSION_TOOLS & names == _LEGACY_SUBMISSION_TOOLS - migrated
    assert "execute_business_plan" not in names
    assert session.config["tool_allowlist"] is None


@pytest.mark.parametrize("sdk_enabled", [True, False])
@pytest.mark.parametrize(
    "permitted",
    [
        {"df_submit_pipeline", "df_submit_evaluation", "submit_workflow"},
        _LEGACY_SUBMISSION_TOOLS,
    ],
)
def test_echomind_keeps_existing_submission_permissions_and_project_binding(
    sdk_session, sdk_enabled, permitted
):
    adapter, session, _ = sdk_session
    session.config.update(
        profile_id="echomind",
        tool_allowlist=["terminal", *sorted(permitted)],
        command_allowlist=["enqueue_task"],
    )
    session.context = replace(session.context, profile_id="echomind")
    adapter.set_workflow_preparer(AsyncMock())
    adapter.set_plan_submission_handler(AsyncMock())
    adapter.set_sdk_context_provider(AsyncMock())
    adapter._platform_sdk_configured = sdk_enabled

    specs = {spec["name"]: spec for spec in adapter._tool_specs(session)}

    assert set(specs) == (
        permitted - _MIGRATED_SUBMISSION_TOOLS if sdk_enabled else permitted
    )
    for name in {"df_submit_pipeline", "df_submit_evaluation", "submit_workflow"} & (
        specs.keys()
    ):
        assert {"plan_task_id", "plan_attempt"} <= (
            specs[name]["input_schema"]["properties"].keys()
        )


@pytest.mark.parametrize("backend", ["os-sandbox", "sandbox"])
def test_submission_catalog_survives_restart_without_changing_legacy_permissions(
    tmp_path, sdk_session, backend
):
    adapter, session, _ = sdk_session
    adapter._terminal_backend = backend
    adapter.set_workflow_preparer(AsyncMock())
    adapter.set_sdk_context_provider(AsyncMock())
    names = {spec["name"] for spec in adapter._tool_specs(session)}
    restored_adapter = PiAdapter(tmp_path, terminal_backend=backend)
    restored_adapter.set_workflow_preparer(AsyncMock())
    restored_adapter.set_sdk_context_provider(AsyncMock())
    restored = _PiSession(
        session.session_id,
        tmp_path,
        session.files,
        session.files.load_session(),
        session.context,
    )

    assert {spec["name"] for spec in restored_adapter._tool_specs(restored)} == names
    assert _MIGRATED_SUBMISSION_TOOLS.isdisjoint(names)
    assert restored.config["tool_allowlist"] is None
    restored_adapter._platform_sdk_configured = False
    assert _LEGACY_SUBMISSION_TOOLS <= {
        spec["name"] for spec in restored_adapter._tool_specs(restored)
    }


@pytest.mark.parametrize("kind", ["data_preparation", "data_cleaning"])
async def test_unsigned_historical_runs_do_not_reintroduce_submission_tools(
    historical_sdk_session, kind
):
    adapter, session = await historical_sdk_session(
        {
            "task_id": "historical-task",
            "kind": kind,
            "status": "running",
            "submitted_at": "2026-01-01T00:00:00Z",
            "updated_at": "2026-01-01T00:00:00Z",
        }
    )

    names = {spec["name"] for spec in adapter._tool_specs(session)}

    assert _MIGRATED_SUBMISSION_TOOLS.isdisjoint(names)
    assert session.active_external_tasks == {"historical-task": kind}
    assert session.files.load_session()["tool_allowlist"] is None


async def test_remote_sdk_budget_environment_uses_execution_workspace_path(
    monkeypatch, sdk_session
):
    adapter, session, host = sdk_session
    adapter._terminal_backend = "sandbox"
    monkeypatch.setattr(
        host, "sdk_environment", AsyncMock(return_value={"PYROMIND_API_KEY": "sdk-key"})
    )
    monkeypatch.setattr(
        adapter._sandbox_for(session),
        "sdk_python",
        AsyncMock(return_value="/tmp/sdk/bin/python"),
    )
    path = "/workspace/conversation/public_data/.pyromind/workflow-debug-state.json"
    prepare = AsyncMock(return_value=path)
    monkeypatch.setattr(adapter._sandbox_for(session), "debug_state_path", prepare)

    result = await adapter._runner_request(session, "platform.sdk_environment", {})

    assert result["PYROMIND_DEBUG_STATE_PATH"] == path
    assert str(session.workspace_root) not in result["PYROMIND_DEBUG_STATE_PATH"]
    prepare.assert_awaited_once()


@pytest.mark.parametrize("backend", ["os-sandbox", "sandbox"])
async def test_sdk_rollback_restores_legacy_schemas_and_disables_environment(
    tmp_path, monkeypatch, sdk_session, backend
):
    _, session, _ = sdk_session
    adapter = PiAdapter(tmp_path, terminal_backend=backend, platform_sdk_enabled=False)
    provider = AsyncMock()
    monkeypatch.setattr(adapter._business_tools, "sdk_environment", provider)

    assert SDK_ATOMIC_TOOL_NAMES <= {
        spec["name"] for spec in adapter._tool_specs(session)
    }
    assert await adapter._runner_request(session, "platform.sdk_environment", {}) == {}
    provider.assert_not_awaited()


@pytest.mark.parametrize("backend", ["os-sandbox", "sandbox"])
@pytest.mark.parametrize(
    "scope",
    [
        "config-echomind",
        "request-echomind",
        "restricted",
        "no-auth",
        "anonymous",
        "custom-roles",
        "child",
        "no-read-spec",
    ],
)
async def test_sdk_rpc_does_not_expand_other_scopes(
    monkeypatch, sdk_session, scope, backend
):
    adapter, session, host = sdk_session
    adapter._terminal_backend = backend
    provider = AsyncMock(return_value={"PYROMIND_API_KEY": "must-not-be-issued"})
    monkeypatch.setattr(host, "sdk_environment", provider)
    task_context = AsyncMock()
    adapter.set_sdk_context_provider(task_context)
    if scope == "config-echomind":
        session.config["profile_id"] = "echomind"
    elif scope == "request-echomind":
        session.context = replace(session.context, profile_id="echomind")
    elif scope == "restricted":
        session.config["tool_allowlist"] = [
            "terminal",
            "sandbox_read_file",
            "sandbox_delete_file",
        ]
    elif scope == "no-auth":
        session.context = replace(session.context, cookie=None)
    elif scope == "anonymous":
        session.context = replace(session.context, user_id="anonymous")
    elif scope == "custom-roles":
        session.config["delegated_roles"] = [{"name": "helper", "tools": ["read"]}]
    elif scope == "child":
        session.context = replace(
            session.context,
            task_origin=TaskOrigin(type="subagent", subagent_id="child-1"),
        )
    else:
        monkeypatch.setattr(host, "specs", lambda **kwargs: [])

    assert await adapter._runner_request(session, "platform.sdk_environment", {}) == {}
    provider.assert_not_awaited()
    task_context.assert_not_awaited()
    if scope != "no-read-spec":
        retained = SDK_ATOMIC_TOOL_NAMES
        if scope == "restricted":
            retained = frozenset({"sandbox_read_file", "sandbox_delete_file"})
        assert retained <= {spec["name"] for spec in adapter._tool_specs(session)}


@pytest.mark.parametrize(
    "params", [{"owner": "main"}, {"origin": {"type": "main"}}, {"user_id": "42"}]
)
async def test_sdk_rpc_rejects_caller_supplied_identity(
    monkeypatch, sdk_session, params
):
    adapter, session, host = sdk_session
    provider = AsyncMock()
    monkeypatch.setattr(host, "sdk_environment", provider)

    with pytest.raises(PermissionError, match="not enabled"):
        await adapter._runner_request(session, "platform.sdk_environment", params)

    provider.assert_not_awaited()


async def test_sdk_rpc_refreshes_and_masks_rotated_keys_before_events(
    tmp_path: Path, monkeypatch, sdk_session
):
    adapter, session, host = sdk_session
    session.config["tool_allowlist"] = ["terminal", *PLATFORM_SDK_TOOL_NAMES]
    environments = [
        {
            "PYROMIND_API_KEY": key,
            "PYROMIND_BASE_URL": "https://pre2-api-portal.pyromind.ai/api/v1",
            "PYROMIND_CLUSTER": "cn-east-1#pre2",
        }
        for key in ("first-sdk-key", "second-sdk-key")
    ]
    credentials = []
    model_environments = []
    for index, environment in enumerate(environments):
        environment["LLM_AUTH_TOKEN"] = f"model-key-{index}"
        profile_key = f"dataflow-key-{index}"
        model_environments.append(
            {
                "PYROMIND_DATAFLOW_PROFILES": json.dumps(
                    {"text": {"DF_API_KEY": profile_key}, "vision": {}}
                )
            }
        )
        credentials.extend(
            [
                environment["PYROMIND_API_KEY"],
                environment["LLM_AUTH_TOKEN"],
                profile_key,
            ]
        )
    provider = AsyncMock(side_effect=environments)
    monkeypatch.setattr(host, "sdk_environment", provider)
    monkeypatch.setattr(
        host, "terminal_environment", Mock(side_effect=model_environments)
    )

    for expected in environments:
        result = await adapter._runner_request(session, "platform.sdk_environment", {})
        assert result["PYROMIND_API_KEY"] == expected["PYROMIND_API_KEY"]
        assert result["LLM_AUTH_TOKEN"] == expected["LLM_AUTH_TOKEN"]
    assert provider.await_count == 2

    frame = {
        "protocolVersion": 2,
        "type": "pi.event",
        "sessionId": session.session_id,
        "eventId": "sdk-output",
        "kind": "message.completed",
        "payload": {
            "message_id": "message-1",
            "role": "assistant",
            "content": [{"type": "text", "text": " ".join(credentials)}],
        },
    }
    await adapter._runner_event(session, frame)
    event = session.queue.get_nowait()
    content = event.payload["content"]
    assert content == [
        {"type": "text", "text": " ".join(["<secret-hidden>"] * len(credentials))}
    ]
    assert all(credential not in repr(session) for credential in credentials)
    for path in tmp_path.rglob("*.json"):
        assert all(credential not in path.read_text() for credential in credentials)

    session.context = replace(session.context, cookie=None)
    assert await adapter._runner_request(session, "platform.sdk_environment", {}) == {}
    assert provider.await_count == 2


async def test_cluster_preflight_checks_project_route_before_access_key_exchange(
    monkeypatch, sdk_session
):
    adapter, session, host = sdk_session
    session.config.update(
        profile_id="echomind", tool_allowlist=["terminal", "get_available_gpu"]
    )
    session.context = replace(
        session.context, profile_id="echomind", x_cluster="cn-east-1"
    )
    exchange = AsyncMock()
    monkeypatch.setattr(host, "sdk_environment", exchange)

    with pytest.raises(ValueError, match=r"pre2.*bound to cn-east-1"):
        await adapter._runner_request(
            session,
            "tool.execute",
            {
                "tool_name": "get_available_gpu",
                "arguments": {"expected_cluster": "cn-east-1#pre2"},
            },
        )

    exchange.assert_not_awaited()


async def test_cluster_preflight_reports_portal_access_failure_without_actor(
    monkeypatch, sdk_session
):
    adapter, session, host = sdk_session
    session.config.update(
        profile_id="echomind", tool_allowlist=["terminal", "get_available_gpu"]
    )
    session.context = replace(session.context, profile_id="echomind")
    monkeypatch.setattr(
        host,
        "sdk_environment",
        AsyncMock(side_effect=PermissionError("Portal HTTP 401")),
    )
    stage = AsyncMock()
    monkeypatch.setattr(adapter, "_stage_runner", stage)
    schedule = Mock()
    monkeypatch.setattr(adapter, "_schedule_evaluations", schedule)

    result = await adapter._runner_request(
        session,
        "tool.execute",
        {
            "tool_name": "get_available_gpu",
            "arguments": {"expected_cluster": "cn-east-1#pre2"},
        },
    )

    assert result["is_error"] is False
    assert result["details"] == {
        "status": "waiting",
        "stage": "access_key",
        "cluster": "cn-east-1#pre2",
        "reason": "Portal HTTP 401",
    }
    assert json.loads(result["content"][0]["text"]) == result["details"]
    stage.assert_not_awaited()
    schedule.assert_not_called()


async def test_cluster_preflight_is_independent_and_read_only(monkeypatch, sdk_session):
    adapter, session, host = sdk_session
    session.config.update(
        profile_id="echomind", tool_allowlist=["terminal", "get_available_gpu"]
    )
    session.context = replace(session.context, profile_id="echomind")
    cluster = session.context.x_cluster
    portal = "https://eval.example/api/v1"
    exchange = AsyncMock(
        return_value={
            "PYROMIND_API_KEY": "test-key",
            "PYROMIND_BASE_URL": portal,
            "PYROMIND_CLUSTER": cluster,
        }
    )
    monkeypatch.setattr(host, "sdk_environment", exchange)
    client = Mock()
    client.evaluations.cluster = cluster
    client.evaluations.base_url = portal
    client.evaluations.list_jobs.return_value = {"items": []}
    client.get_gpu_info.return_value = [SimpleNamespace(display_name="NVIDIA-H20")]
    sdk = Mock(return_value=nullcontext(client))
    monkeypatch.setattr("harness_adapter.pi_adapter.adapter.PyroMindAPIClient", sdk)
    schedule = Mock()
    monkeypatch.setattr(adapter, "_schedule_evaluations", schedule)

    tools = {spec["name"]: spec for spec in adapter._tool_specs(session)}
    assert "run_checkpoint_eval" not in tools
    assert set(tools["get_available_gpu"]["input_schema"]["properties"]) == {
        "expected_cluster",
        "wait_for_available",
        "purpose",
    }
    result = await adapter._runner_request(
        session,
        "tool.execute",
        {"tool_name": "get_available_gpu", "arguments": {}},
    )

    assert result["details"]["cluster"] == cluster
    assert result["details"]["gpu"] == ["NVIDIA-H20"]
    assert result["details"]["jobs"] == {"reachable": True}
    sdk.assert_called_once_with(
        api_key="test-key", base_url=portal, cluster=cluster, max_retries=0
    )
    client.get_gpu_info.assert_called_once_with(available_only=True)
    client.evaluations.list_jobs.assert_called_once_with(page_size=1)
    client.evaluations.create_job.assert_not_called()
    client.evaluations.create_run.assert_not_called()
    schedule.assert_not_called()

    session.config["tool_allowlist"] = ["terminal", "run_checkpoint_eval"]
    tools = {spec["name"]: spec for spec in adapter._tool_specs(session)}
    assert "get_available_gpu" not in tools
    assert (
        "builds and probes its scoring adapter"
        in tools["run_checkpoint_eval"]["description"]
    )
    assert (
        "requires_checkpoint_watch=true" in tools["run_checkpoint_eval"]["description"]
    )
    fields = tools["run_checkpoint_eval"]["input_schema"]["properties"]
    assert fields["operation"]["enum"] == [
        "submit",
        "inspect",
        "watch",
        "retry",
        "retry_failed",
    ]
    assert fields["attempt_id"]["pattern"] == "^[a-f0-9]{32}$"
    assert "checkpoint_status" in fields["attempt_id"]["description"]
    assert fields["run_id"]["minimum"] == 1
    assert "including kind=test" in fields["checkpoint"]["description"]
    assert "LoRA" in fields["checkpoint"]["description"]
    assert fields["recipe"]["maxLength"] == 128
    assert "rubric" in fields["recipe"]["description"]
    assert fields["report_html"]["type"] == "string"
    assert fields["report_html"]["maxLength"] == 12288
    assert "No JavaScript" in fields["report_html"]["description"]
    assert fields["step"]["type"] == "integer" and fields["step"]["minimum"] == 0
    assert fields["gpu_product"]["type"] == "string"
    assert "frozen_reward" not in fields
    with pytest.raises(ValueError, match="Invalid Eval request"):
        await adapter._runner_request(
            session,
            "tool.execute",
            {
                "tool_name": "run_checkpoint_eval",
                "arguments": {"operation": "preflight", "expected_cluster": cluster},
            },
        )
    exchange.assert_awaited_once()
    schedule.assert_not_called()

    session.config["tool_allowlist"] = [
        "terminal",
        "get_available_gpu",
        "validate_workflow_dsl",
    ]
    tools = {spec["name"]: spec for spec in adapter._tool_specs(session)}
    assert (
        "include_gpu_products"
        in tools["validate_workflow_dsl"]["input_schema"]["properties"]
    )
    # A pair of concurrent Studio probes shares SDK setup, not an Eval Jobs request.
    workflow = {"purpose": "workflow", "wait_for_available": False}
    first, second = await asyncio.gather(
        adapter._cluster_preflight(session, workflow),
        adapter._cluster_preflight(session, workflow),
    )
    assert first["gpu"] == second["gpu"] == ["NVIDIA-H20"]
    assert "jobs" not in first and second["joined"]
    assert exchange.await_count == 2 and client.get_gpu_info.call_count == 2
    client.evaluations.list_jobs.assert_called_once()
    results = {
        "details": {"valid": True, "available_resources": [], "timings_ms": {}},
        "content": [],
    }
    await adapter._workflow_gpu_hints(session, results)
    assert results["details"]["gpu_hints"]["gpu"] == ["NVIDIA-H20"]
    assert client.get_gpu_info.call_count == 3
    client.evaluations.list_jobs.assert_called_once()
    results["details"]["available_resources"] = [
        {"gpu_type": "A100", "max_gpu_count": 4},
        {"gpu_type": None, "max_gpu_count": 0},
    ]
    await adapter._workflow_gpu_hints(session, results)
    assert results["details"]["gpu_hints"]["gpu"] == ["A100"]
    failed = {"details": {"valid": False, "available_resources": []}, "content": []}
    await adapter._workflow_gpu_hints(session, failed)
    assert not failed["content"] and client.get_gpu_info.call_count == 3

    # Python and Pi validation both accept the stage shorthand. It shares
    # the evaluation probe, including Jobs access, never the Studio-only probe.
    fields = tools["get_available_gpu"]["input_schema"]["properties"]
    assert set(fields["purpose"]["enum"]) == {"evaluation", "workflow", "eval"}
    compact, canonical = await asyncio.gather(
        adapter._cluster_preflight(
            session,
            {
                "purpose": "eval",
                "expected_cluster": cluster,
                "wait_for_available": True,
            },
        ),
        adapter._cluster_preflight(session, {"purpose": "evaluation"}),
    )
    assert compact["jobs"] == {"reachable": True}
    assert canonical == {**compact, "joined": True}
    assert client.evaluations.list_jobs.call_count == 2
    assert client.get_gpu_info.call_count == 4
    with pytest.raises(ValueError, match="purpose"):
        await adapter._cluster_preflight(session, {"purpose": "other"})
    with pytest.raises(ValueError, match="purpose"):
        await adapter._cluster_preflight(
            session, {"purpose": "eval", "cluster": cluster}
        )
    client.evaluations.create_job.assert_not_called()
    client.evaluations.create_run.assert_not_called()


@pytest.mark.parametrize(
    ("arguments", "receipt", "wait"),
    [
        ({"operation": "retry"}, {"phase": "submitted", "run_id": 8}, True),
        ({}, {"phase": "submitted", "run_id": 8, "task_status": "Running"}, True),
        ({"operation": "inspect"}, {"phase": "submitted", "run_id": 8}, False),
        ({"operation": "watch"}, {"phase": "submitted", "run_id": 8}, False),
        ({"kind": "test"}, {"phase": "submitted", "run_id": 8}, False),
        ({"operation": "retry"}, {"phase": "script_validation_failed"}, False),
        ({}, {"phase": "submitted", "run_id": 8, "task_status": "Succeeded"}, False),
    ],
)
async def test_checkpoint_wait_only_ends_submitting_main_turn(
    sdk_session, monkeypatch, arguments, receipt, wait
):
    adapter, session, _ = sdk_session
    session.config["tool_allowlist"] = ["run_checkpoint_eval"]
    session.files.save_inflight({"run_id": "main"})
    adapter.set_external_wait_provider(AsyncMock(return_value=()))
    monkeypatch.setattr(adapter, "_checkpoint_eval", AsyncMock(return_value=receipt))
    monitor = Mock()
    monkeypatch.setattr(adapter, "_schedule_evaluations", monitor)
    await adapter._runner_request(
        session,
        "tool.execute",
        {"tool_name": "run_checkpoint_eval", "arguments": arguments},
    )
    if wait:
        monitor.assert_called_once_with(session)
    for run in ("main", "user-progress", "callback"):
        result = await adapter._runner_request(
            session, "external_task.waiting", {"run_id": run}
        )
        assert result["task_ids"] == (["8"] if wait and run == "main" else [])


async def test_eval_tool_keeps_full_details_but_returns_bounded_model_summary(
    sdk_session, monkeypatch
):
    adapter, session, _ = sdk_session
    session.config["tool_allowlist"] = ["run_checkpoint_eval"]
    rows = [{"id": str(i), "prediction": "response " * 30} for i in range(1838)]
    receipt = {
        "phase": "report_ready",
        "run_id": 123,
        "predictions_path": "/workspace/results/predictions.jsonl",
        "metrics_path": "/workspace/results/metrics.json",
        "sample_metrics": rows,
        "atif_paths": [f"/workspace/results/atif/{i}.json" for i in range(50)],
        "aggregate_metrics": {
            "correct": 1220,
            "rows": 1838,
            "accuracy": 1220 / 1838,
            "rows_detail": rows,
        },
    }
    original = json.dumps(receipt)
    monkeypatch.setattr(adapter, "_checkpoint_eval", AsyncMock(return_value=receipt))
    monkeypatch.setattr(adapter, "_schedule_evaluations", Mock())

    response = await adapter._runner_request(
        session,
        "tool.execute",
        {
            "tool_name": "run_checkpoint_eval",
            "arguments": {"operation": "inspect", "run_id": 123},
        },
    )

    text = response["content"][0]["text"]
    assert len(text) < 8000
    summary = json.loads(text)
    assert summary["phase"] == "report_ready" and summary["run_id"] == 123
    assert summary["aggregate_metrics"]["correct"] == 1220
    assert summary["aggregate_metrics"]["rows_detail_count"] == 1838
    assert summary["sample_metrics_count"] == 1838
    assert summary["atif_paths_count"] == 50
    assert summary["predictions_path"] == receipt["predictions_path"]
    assert summary["metrics_path"] == receipt["metrics_path"]
    assert response["details"] == receipt
    assert json.dumps(receipt) == original


@pytest.mark.parametrize(
    ("status", "select"),
    [("running", False), ("failed", False), ("stopped", False), ("succeeded", True)],
)
async def test_checkpoint_selection_waits_for_successful_training(
    monkeypatch, sdk_session, status, select
):
    from harness_adapter.pi_adapter import adapter as pi

    adapter, session, _ = sdk_session
    directory = "/workspace/checkpoints"
    watch = {
        "owner": "owner",
        "conversation": "c",
        "project": "p",
        "route": "r",
        "training_run": "train",
        "directory": directory,
        "config": {"managed": True, "node_id": "eval"},
    }
    ledger, storage = Mock(), Mock()
    ledger.attempts.return_value = []
    ledger.summary.return_value = None
    ledger.remember_watch_steps.return_value = {10}
    adapter._checkpoint_training_task = AsyncMock(return_value=("studio", status))
    adapter._checkpoint_training_graph = AsyncMock(
        return_value=SimpleNamespace(directory=directory, kind="full")
    )
    summarize = AsyncMock()
    monkeypatch.setattr(adapter, "_summarize_checkpoint_watch", summarize)
    monkeypatch.setattr(pi, "checkpoint_steps", Mock(return_value={10}))
    refresh = Mock(return_value=[])
    monkeypatch.setattr(pi, "refresh_watch", refresh)
    monkeypatch.setattr(pi, "record_missing_checkpoints", Mock())

    await adapter._refresh_checkpoint_watch(session, ledger, watch, storage, {})

    refresh.assert_called_once()
    if select:
        summarize.assert_awaited_once_with(session, ledger, watch, storage, {10})
    else:
        summarize.assert_not_awaited()


@pytest.fixture
def eval_session(tmp_path, monkeypatch, sdk_session):
    adapter, session, host = sdk_session
    session.config.update(
        profile_id="echomind",
        resource_scope="test-project",
        tool_allowlist=["terminal", "run_checkpoint_eval"],
    )
    session.context = replace(session.context, profile_id="echomind")
    ledger = CheckpointEvaluations(tmp_path)
    adapter.set_checkpoint_eval_storage(Mock(), ledger)
    exchange = AsyncMock()
    monkeypatch.setattr(host, "sdk_environment", exchange)
    return adapter, session, ledger, exchange


@pytest.fixture
def watch_request():
    return {
        "operation": "watch",
        "training_run": "train",
        "training_node": "sft",
        "directory": "/workspace/checkpoints",
        "node_id": "eval",
        "recipe": "pcb",
        "rubric": "JSON",
        "sample_data": "/workspace/val.jsonl",
        "gpu_product": "NVIDIA-H20",
    }


async def test_eval_watch_registers_before_exchanging_platform_credentials(
    eval_session, watch_request
):
    adapter, session, ledger, exchange = eval_session
    result = await adapter._checkpoint_eval(session, watch_request)
    assert result == {
        "status": "waiting",
        "reason": "checkpoint_manifest_pending",
        "training_run": "train",
        "checkpoint_directory": "/workspace/checkpoints",
        "managed": False,
    }
    (watch,) = ledger.watches(
        session.context.user_id, "cn-east-1#pre2", conversation=session.session_id
    )
    assert watch["project"] == "test-project" and watch["training_node"] == "sft"
    assert watch["config"]["node_id"] == "eval"
    assert "report_html" not in watch["config"]
    exchange.assert_not_awaited()


@pytest.fixture
async def registered_watch(eval_session, watch_request):
    adapter, session, ledger, _ = eval_session
    adapter._configure_checkpoint_watch = AsyncMock(return_value="eval-stage")
    adapter._checkpoint_comparison_criteria = AsyncMock(
        return_value={"evaluation_task_id": "eval"}
    )
    await adapter._checkpoint_eval(session, watch_request)
    (watch,) = ledger.watches(session.context.user_id, session.context.x_cluster)
    return watch


@pytest.mark.asyncio
async def test_platform_creation_wakes_registered_watch_before_next_poll(
    eval_session, registered_watch, monkeypatch
):
    adapter, session, ledger, exchange = eval_session
    scans = asyncio.Queue()
    release = asyncio.Event()

    async def refresh(_session, _ledger, watch, _storage, _producers):
        scans.put_nowait(watch["training_run"])
        await release.wait()
        return []

    monkeypatch.setattr(adapter, "_refresh_checkpoint_watch", refresh)
    session.eval_monitor = asyncio.create_task(
        adapter._watch_ready_checkpoints(session, ledger)
    )
    marker = "Workflow submission: platform_create completed in 1.2s"

    async def complete(mode, text, tool="terminal"):
        await adapter._runner_event(
            session,
            {
                "protocolVersion": 2,
                "type": "pi.event",
                "sessionId": session.session_id,
                "eventId": f"platform-{mode}-{tool}",
                "runId": "run",
                "kind": "tool.completed",
                "payload": {
                    "tool_name": tool,
                    "tool_call_id": "submit",
                    "details": {"execution_mode": mode},
                    "content": [{"type": "text", "text": text}],
                },
            },
        )

    try:
        assert await asyncio.wait_for(scans.get(), 3) == "train"
        await complete("local", marker)
        await complete("platform", marker, "read")
        await complete(
            "platform", "Workflow submission: platform_create failed after 1.2s"
        )
        assert not session.checkpoint_wakeup.is_set()
        # Wakeups during an in-flight scan coalesce, even if the terminal
        # output is replayed. No credentials are acquired from the hint.
        await complete("platform", marker)
        await complete("platform", marker)
        assert session.checkpoint_wakeup.is_set()
        release.set()
        assert await asyncio.wait_for(scans.get(), 3) == "train"
        assert not session.checkpoint_wakeup.is_set()
        assert scans.empty()
        exchange.assert_not_awaited()
    finally:
        session.eval_monitor.cancel()
        await asyncio.gather(session.eval_monitor, return_exceptions=True)


@pytest.fixture
async def watched_checkpoint(eval_session, registered_watch):
    _, _, ledger, _ = eval_session
    watch = registered_watch
    path = "/workspace/checkpoints/checkpoint-10"
    evidence = {
        "training_run": "train",
        "training_node": "sft",
        "step": 10,
        "checkpoint": path,
        "model_path": path,
    }
    attempt, _ = register_ready(ledger, watch, evidence, directory=path)
    return watch, evidence, attempt


async def test_merged_checkpoint_scorer_gets_approved_selection_without_init_files(
    eval_session, registered_watch, monkeypatch
):
    adapter, session, ledger, _ = eval_session
    watch = registered_watch
    criteria = {
        "selection": "Maximize macro F1",
        "baseline": {"metrics_path": "/baseline/metrics.json"},
    }
    adapter._checkpoint_comparison_criteria = AsyncMock(return_value=criteria)
    work = Mock()
    work.read.return_value = {}
    work.restore_script.return_value = False
    work.storage.read.return_value = b'{"id":"a","question":"Q"}\n'
    monkeypatch.setattr(adapter, "_checkpoint_evaluation_work", Mock(return_value=work))
    monkeypatch.setattr(
        adapter, "_cluster_sdk_client", AsyncMock(return_value=nullcontext())
    )
    runner = AsyncMock(return_value={"phase": "waiting_submission"})
    monkeypatch.setattr(adapter, "_stage_runner", runner)
    request = {
        **watch["config"],
        "operation": "submit",
        "step": 20,
        "checkpoint": "/workspace/checkpoints/checkpoint-20",
        "model_path": "/workspace/checkpoints/checkpoint-20/merged",
    }
    request.pop("managed")
    await adapter._checkpoint_eval(session, request)
    assert runner.await_args is not None
    evidence = runner.await_args.args[2]
    assert evidence["approved_comparison"] == criteria
    work.storage.read.assert_called_once_with("/val.jsonl")


async def test_follower_waits_then_uses_verified_scorer_without_agent(
    eval_session, watched_checkpoint, monkeypatch
):
    adapter, session, ledger, _ = eval_session
    watch, _, pilot = watched_checkpoint
    baseline = {
        "evaluation_config_path": "/init/evaluation_config.json",
        "dataset_sha256": "c" * 64,
    }
    adapter._checkpoint_comparison_criteria = AsyncMock(
        return_value={"baseline": baseline}
    )
    work = Mock()
    work.read.return_value = {}
    work.submit.return_value = {"phase": "submitted", "run_id": 99}
    monkeypatch.setattr(adapter, "_checkpoint_evaluation_work", Mock(return_value=work))
    monkeypatch.setattr(
        adapter, "_cluster_sdk_client", AsyncMock(return_value=MagicMock())
    )
    runner = AsyncMock()
    monkeypatch.setattr(adapter, "_stage_runner", runner)
    request = {
        **watch["config"],
        "operation": "submit",
        "step": 20,
        "checkpoint": "/workspace/checkpoints/checkpoint-20",
        "model_path": "/workspace/checkpoints/checkpoint-20/merged",
    }
    request.pop("managed")
    waiting = await adapter._checkpoint_eval(session, request)
    assert waiting["pilot_attempt_id"] == pilot
    work.submit.assert_not_called()
    ledger.record(
        pilot,
        {
            "phase": "waiting_report",
            "scoring_verified": True,
            "script_sha256": "a" * 64,
            "run_id": 98,
        },
    )
    assert (await adapter._checkpoint_eval(session, request))["run_id"] == 99
    assert work.submit.call_args.kwargs["verified_script_sha256"] == "a" * 64
    assert work.submit.call_args.kwargs["init_baseline"] == baseline
    runner.assert_not_awaited()


@pytest.mark.parametrize("provider_failure", [False, True])
async def test_checkpoint_summary_waits_for_every_platform_eval_and_retry(
    eval_session, watched_checkpoint, watch_request, monkeypatch, provider_failure
):
    from pyromind_runtime.ports.harness import StageAnalysisModelError

    adapter, session, ledger, exchange = eval_session
    watch, evidence, first = watched_checkpoint
    storage = Mock()
    runner = AsyncMock(
        return_value={
            "selected_step": 10,
            "ranking_order": ["accuracy"],
            "summary": "Step 10",
            "findings": [],
        }
    )
    monkeypatch.setattr(adapter, "_stage_runner", runner)
    scope = {key: watch[key] for key in ("owner", "conversation", "route")}
    steps = ledger.remember_watch_steps(watch, {10, 20})

    def completed(step, node):
        path = f"{watch['directory']}/checkpoint-{step}"
        return {
            "phase": "report_ready",
            "run_id": step,
            "report_path": f"/reports/{step}.html",
            "verified_execution": {
                "run_id": step,
                "training_run": watch["training_run"],
                "stage": node,
                "step": step,
                "checkpoint": path,
                "model_path": path,
            },
            "aggregate_metrics": {"ranking_order": ["accuracy"], "accuracy": 0.8},
        }

    ledger.record(first, completed(10, "eval-stage"))
    await adapter._summarize_checkpoint_watch(session, ledger, watch, storage, steps)
    assert ledger.summary(watch) is None
    progress = await adapter._checkpoint_eval(session, watch_request)
    assert progress["pending_steps"] == [20]
    path = f"{watch['directory']}/checkpoint-20"
    second = {**evidence, "step": 20, "checkpoint": path, "model_path": path}
    adapter._checkpoint_training_task = AsyncMock(
        side_effect=[("studio", "running"), ("studio", "succeeded")]
    )
    adapter._checkpoint_training_graph = AsyncMock(
        return_value=SimpleNamespace(directory=watch["directory"], kind="full")
    )
    storage.list.return_value = ["checkpoint-10", "checkpoint-20"]
    storage.read.return_value = b"{}"
    await adapter._refresh_checkpoint_watch(session, ledger, watch, storage, {})
    assert len(ledger.attempts(**scope, project=watch["project"])) == 1
    await adapter._refresh_checkpoint_watch(session, ledger, watch, storage, {})
    summary = ledger.summary(watch)
    assert summary and "20" in summary["error"] and "重试" in summary["error"]
    assert "failed validation" in summary["reports"][1]["error"]
    assert "selected_step" not in summary
    runner.assert_not_awaited()
    storage.write.assert_not_called()
    assert not ledger.has_active_attempts(**scope)

    retry_watch = {**watch, "config": {**watch["config"], "node_id": "eval"}}
    retry, _ = register_ready(ledger, retry_watch, second, directory=path)
    assert ledger.has_active_attempts(**scope)
    ledger.record(retry, completed(20, "eval"))
    if provider_failure:
        runner.side_effect = StageAnalysisModelError(
            "provider",
            first_response_received=False,
            deadline_ms=5000,
            provider_status=400,
        )
        for revision in (None, "changed", "changed"):
            session.config["model_revision"] = revision
            await adapter._summarize_checkpoint_watch(
                session, ledger, watch, storage, steps
            )
        assert runner.await_count == 2
        assert ledger.summary(watch)["error"] == "provider"
        storage.write.assert_not_called()
        runner.reset_mock(side_effect=True)
        session.config["model_revision"] = "restored"
    await adapter._summarize_checkpoint_watch(session, ledger, watch, storage, steps)
    session.config["model_revision"] = "after-success"
    await adapter._summarize_checkpoint_watch(session, ledger, watch, storage, steps)
    summary = ledger.summary(watch)
    assert summary and summary["selected_step"] == 10
    assert summary["attempt_ids"] == [first, retry]
    assert not ledger.has_active_attempts(**scope)
    runner.assert_awaited_once()
    exchange.assert_not_awaited()
    if not provider_failure:
        # Simulate the old parser exhausting its generation on a fenced
        # answer. A second malformed response must not cause a polling loop.
        legacy = {
            "error": "invalid_response",
            "summary_input_key": summary["summary_input_key"],
            "attempt_ids": summary["attempt_ids"],
            "reports": summary["reports"],
        }
        # A restored legacy receipt can outlive its execution lease history.
        with closing(ledger.connect()) as db, db:
            db.execute(
                "DELETE FROM eval_summary_execution WHERE input_key=?",
                (legacy["summary_input_key"],),
            )
        ledger.record_summary(watch, legacy)
        assert ledger.has_active_attempts(**scope)
        runner.reset_mock()
        runner.side_effect = StageAnalysisModelError(
            "invalid_response", first_response_received=True, deadline_ms=5000
        )
        storage.write.reset_mock()
        for _ in range(3):
            await adapter._summarize_checkpoint_watch(
                session, ledger, watch, storage, steps
            )
        assert runner.await_count == 2
        assert ledger.summary(watch)["error"] == "invalid_response"
        assert not ledger.has_active_attempts(**scope)
        storage.write.assert_not_called()

        path = f"{watch['directory']}/checkpoint-30"
        third = {**evidence, "step": 30, "checkpoint": path, "model_path": path}
        added, _ = register_ready(ledger, watch, third, directory=path)
        ledger.record(added, completed(30, "eval-stage"))
        steps = ledger.remember_watch_steps(watch, {30})
        runner.reset_mock(side_effect=True)
        await adapter._summarize_checkpoint_watch(
            session, ledger, watch, storage, steps
        )
        runner.assert_awaited_once()
        assert ledger.summary(watch)["attempt_ids"] == [first, retry, added]
        assert ledger.summary(watch)["selected_step"] == 10


async def test_eval_watch_reports_latest_attempt_and_safe_blocker(
    eval_session, watch_request, watched_checkpoint
):
    adapter, session, ledger, exchange = eval_session
    watch, evidence, attempt = watched_checkpoint
    path = evidence["checkpoint"]
    other = {**watch, "training_run": "other"}
    register_ready(ledger, other, {**evidence, "training_run": "other"}, directory=path)
    result = await adapter._checkpoint_eval(session, watch_request)
    assert result["reason"] == "checkpoint_submission_pending"
    assert result["attempts"] == [
        {
            "step": 10,
            "attempt_id": attempt,
            "status": "waiting",
            "phase": "waiting_submission",
        }
    ]
    ledger.record(
        attempt,
        {
            "phase": "waiting_submission",
            "reason": "Platform HTML validation failed",
            "error": "private details: Playwright is unavailable in the Eval sandbox",
        },
    )
    result = await adapter._checkpoint_eval(session, watch_request)
    assert "Playwright" in result["attempts"][0]["submission_blocker"]
    assert "private details" not in str(result)
    ledger.record(attempt, {"phase": "failed"})
    retry = {**watch, "config": {**watch["config"], "node_id": "eval"}}
    retry_id, _ = register_ready(ledger, retry, evidence, directory=path)
    ledger.record(retry_id, {"phase": "submitted", "run_id": 81})
    result = await adapter._checkpoint_eval(session, watch_request)
    assert result["status"] == "watching"
    (latest,) = result["attempts"]
    assert latest["attempt_id"] == retry_id and latest["status"] == "running"
    ledger.record(retry_id, {"phase": "report_ready", "run_id": 81})
    result = await adapter._checkpoint_eval(session, watch_request)
    assert result["attempts"][0]["status"] == "completed"
    assert result["attempts"][0]["run_id"] == 81
    exchange.assert_not_awaited()


@pytest.mark.parametrize("existing_blocker", [False, True])
async def test_watch_reports_rejected_automatic_submission_without_private_details(
    eval_session, watch_request, watched_checkpoint, existing_blocker
):
    adapter, session, ledger, exchange = eval_session
    _, _, attempt = watched_checkpoint
    if existing_blocker:
        ledger.record(
            attempt,
            {
                "phase": "waiting_submission",
                "reason": "evaluation_input_binding_mismatch",
            },
        )
    changed = asyncio.Event()
    adapter._checkpoint_eval_changed = lambda *_: changed.set()
    adapter._validate_checkpoint_submission = AsyncMock(
        side_effect=ValueError("unverified private path")
    )
    monitor = asyncio.create_task(adapter._reconcile_eval_attempts(session, ledger))
    try:
        await asyncio.wait_for(changed.wait(), timeout=3)
    finally:
        monitor.cancel()
        with pytest.raises(asyncio.CancelledError):
            await monitor
    result = await adapter._checkpoint_eval(session, watch_request)
    [registered] = result["attempts"]
    assert registered["attempt_id"] == attempt
    assert registered["phase"] == "waiting_submission"
    assert "评测尚未提交" in registered["submission_blocker"]
    assert "private path" not in str(result)
    saved = next(
        row
        for row in ledger.attempts(
            session.context.user_id,
            session.session_id,
            str(session.config.get("resource_scope") or session.session_id),
            session.context.x_cluster or "",
        )
        if row["id"] == attempt
    )
    assert saved["receipt"]["error"] == "unverified private path"
    assert ledger.terminal_receipt(attempt) is None
    exchange.assert_not_awaited()


async def test_main_cannot_submit_new_baseline_to_platform_eval(
    monkeypatch, sdk_session
):
    adapter, session, host = sdk_session
    session.config.update(
        profile_id="echomind", tool_allowlist=["terminal", "run_checkpoint_eval"]
    )
    session.context = replace(session.context, profile_id="echomind")
    exchange = AsyncMock()
    monkeypatch.setattr(host, "sdk_environment", exchange)

    with pytest.raises(ValueError, match="Studio Init"):
        await adapter._runner_request(
            session,
            "tool.execute",
            {
                "tool_name": "run_checkpoint_eval",
                "arguments": {
                    "kind": "baseline",
                    "checkpoint": "/workspace/models/base",
                    "recipe": "baseline",
                    "rubric": "JSON",
                    "sample_data": "/workspace/data/init.jsonl",
                    "gpu_product": "NVIDIA-H20",
                },
            },
        )
    exchange.assert_not_awaited()


async def test_inspect_uses_saved_eval_identity_without_resubmission(eval_session):
    adapter, session, ledger, exchange = eval_session
    attempt, _ = ledger.register(
        owner=session.context.user_id,
        conversation=session.session_id,
        project="test-project",
        route="cn-east-1#pre2",
        training_run="train",
        node="eval",
        checkpoint="/workspace/models/base",
        step=None,
        kind="baseline",
        attempt=1,
        config={},
    )
    ledger.record(attempt, {"phase": "report_ready", "run_id": 80})
    result = await adapter._checkpoint_eval(
        session, {"operation": "inspect", "run_id": 80}
    )
    assert result == {"phase": "report_ready", "run_id": 80, "attempt_id": attempt}
    with pytest.raises(ValueError, match="does not belong"):
        await adapter._checkpoint_eval(session, {"operation": "inspect", "run_id": 81})
    exchange.assert_not_awaited()


async def test_retry_reuses_failed_checkpoint_and_revalidates_before_submit(
    eval_session, watched_checkpoint, monkeypatch
):
    adapter, session, ledger, exchange = eval_session
    watch, _, attempt = watched_checkpoint
    scope = (
        session.context.user_id,
        session.session_id,
        "test-project",
        watch["route"],
    )
    retry = {"operation": "retry", "attempt_id": attempt}
    with pytest.raises(ValueError, match="failed checkpoint"):
        await adapter._checkpoint_eval(session, retry)
    ledger.record(
        attempt,
        {"phase": "failed", "run_id": 49, "task_status": "Failed", "error": "media"},
    )
    with pytest.raises(ValueError, match="Extra inputs"):
        await adapter._checkpoint_eval(session, {**retry, "step": 5})
    with pytest.raises(ValueError, match="public_data"):
        await adapter._checkpoint_eval(
            session, {**retry, "scoring_script_path": "public_data/../bad.py"}
        )
    with pytest.raises(ValueError, match="retry"):
        await adapter._checkpoint_eval(
            session,
            {
                **retry,
                "operation": "inspect",
                "scoring_script_path": "public_data/a.py",
            },
        )
    validate = AsyncMock(side_effect=PermissionError("plan changed"))
    monkeypatch.setattr(adapter, "_validate_checkpoint_submission", validate)
    with pytest.raises(PermissionError, match="plan changed"):
        await adapter._checkpoint_eval(session, retry)
    (row,) = ledger.attempts(*scope)
    assert validate.await_args is not None
    request = validate.await_args.args[-1]
    assert request.model_dump(exclude={"operation", "expected_cluster"}) == {
        **row["config"],
        "attempt": 2,
    }
    assert request.operation == "submit"
    exchange.assert_not_awaited()


async def test_inspect_cannot_register_or_supersede_an_attempt(
    eval_session, watched_checkpoint, monkeypatch
):
    adapter, session, ledger, exchange = eval_session
    watch, _, attempt = watched_checkpoint
    scope = (
        session.context.user_id,
        session.session_id,
        "test-project",
        watch["route"],
    )
    (row,) = ledger.attempts(*scope)
    inspect = {**row["config"], "operation": "inspect"}
    scheduled = Mock()
    monkeypatch.setattr(adapter, "_schedule_evaluations", scheduled)
    for changes in ({"model_path": "/workspace/other"}, {"attempt": 2}):
        with pytest.raises(ValueError, match="does not belong"):
            await adapter._checkpoint_eval(session, {**inspect, **changes})
    result = await adapter._runner_request(
        session,
        "tool.execute",
        {"tool_name": "run_checkpoint_eval", "arguments": inspect},
    )
    assert result["details"] == {"phase": "waiting_submission", "attempt_id": attempt}
    scheduled.assert_not_called()
    assert ledger.attempts(*scope) == [row]
    ledger.record(attempt, {"phase": "submitted", "run_id": 82})
    lookup = {
        "operation": "inspect",
        "attempt_id": attempt,
        "step": None,
        "model_path": None,
        "gpu_product": None,
    }
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        await adapter._checkpoint_eval(session, {**lookup, "step": 0})
    exchange.assert_not_awaited()

    work = Mock()
    work.read.return_value = {"phase": "submitted", "run_id": 82}
    work.inspect.return_value = {"phase": "report_ready", "run_id": 82}
    monkeypatch.setattr(adapter, "_checkpoint_evaluation_work", Mock(return_value=work))
    monkeypatch.setattr(
        adapter, "_cluster_sdk_client", AsyncMock(return_value=nullcontext())
    )
    monkeypatch.setattr(ledger, "register", Mock(side_effect=AssertionError))
    await adapter._checkpoint_eval(session, lookup)
    assert ledger.terminal_receipt(attempt) == work.inspect.return_value
    work.submit.assert_not_called()

    work.inspect.return_value = {
        "phase": "failed",
        "run_id": 82,
        "result_validation_failed": True,
        "error": "Inference evaluation reused prior predictions",
    }
    rechecked = await adapter._checkpoint_eval(session, lookup)
    assert rechecked["phase"] == "failed"
    assert ledger.terminal_receipt(attempt) == work.inspect.return_value
    assert ledger.attempts(*scope)[0]["status"] == "failed"
    work.submit.assert_not_called()


async def test_managed_completion_only_shortens_the_status_get(
    eval_session, watched_checkpoint, monkeypatch
):
    adapter, session, ledger, _ = eval_session
    watch, _, attempt = watched_checkpoint
    route = watch["route"]
    receipt = {"phase": "submitted", "run_id": 924, "task_id": 4471}
    ledger.record(attempt, receipt)
    (row,) = ledger.attempts(watch["owner"], session.session_id, "test-project", route)
    work = adapter._checkpoint_evaluation_work(
        session,
        CheckpointEvalRequest.model_validate(row["config"]),
        "test-project",
        route,
    )
    work.receipt.write_text(json.dumps(receipt))
    monkeypatch.setattr(adapter, "_checkpoint_evaluation_work", Mock(return_value=work))
    monkeypatch.setattr(work, "submit", Mock(side_effect=AssertionError))
    sdk = PyroMindAPIClient(api_key="test", cluster=route, timeout=30, max_retries=0)
    monkeypatch.setattr(adapter, "_cluster_sdk_client", AsyncMock(return_value=sdk))
    monkeypatch.setattr(sdk.evaluations, "_tokens", Mock(api_base_url=None))
    timeouts = []

    def transport(method, url, timeout, **kwargs):
        assert method == "GET" and url.endswith("/evaluations/runs/924")
        timeouts.append(timeout)
        if len(timeouts) == 2:
            raise ReadTimeout()
        response = Mock()
        response.json.return_value = {"data": {"task_status": "Running", "live": True}}
        return response

    monkeypatch.setattr(sdk.evaluations.session, "request", transport)
    event = dict(
        owner=watch["owner"],
        route=route,
        workflow_id="4471",
        payload={"status": "Succeeded", "finished_at": "2026-12-29T08:54:23Z"},
    )
    query = {"operation": "inspect", "attempt_id": attempt}
    claim = ledger.claim_attempt(attempt, receipt)
    assert claim
    token = current_eval_claim.set((attempt, claim))
    try:
        assert ledger.add_event(**event, message_id="node", node="10")
        assert (await adapter._checkpoint_eval(session, query))["live"]
        assert ledger.add_event(**event, message_id="task", node=None)
        pending = await adapter._checkpoint_eval(session, query)
        assert pending["stage"] == "get_run" and pending["phase"] == "submitted"
        assert pending["run_id"] == 924 and ledger.terminal_receipt(attempt) is None
        assert sdk.evaluations.timeout == 30
        recovered = await adapter._checkpoint_eval(session, query)
        assert recovered["live"] and "error" not in recovered
    finally:
        current_eval_claim.reset(token)
        ledger.release_attempt(attempt, claim)
    assert (await adapter._checkpoint_eval(session, query))["live"]
    assert timeouts == [30, 5, 30, 30]
    work.submit.assert_not_called()


@pytest.mark.parametrize(
    ("first_status", "second_status"), [(401, 200), (401, 401), (403, None)]
)
async def test_inspect_refreshes_rejected_key_once_without_resubmitting(
    eval_session,
    watched_checkpoint,
    isolated_sdk_access_key_cache,
    monkeypatch,
    first_status,
    second_status,
):
    adapter, session, ledger, _ = eval_session
    watch, _, attempt = watched_checkpoint
    monkeypatch.delattr(adapter._business_tools, "sdk_environment")
    lookup = Mock(side_effect=["old-key", "new-key", "next-key"])
    monkeypatch.setattr(pyromind_api_client, "get_api_key", lookup)
    receipt = {"phase": "submitted", "run_id": 695, "task_id": 3725}
    ledger.record(attempt, receipt)
    row = ledger.attempts(
        session.context.user_id, session.session_id, "test-project", watch["route"]
    )[0]
    work = adapter._checkpoint_evaluation_work(
        session,
        CheckpointEvalRequest.model_validate(row["config"]),
        "test-project",
        watch["route"],
    )
    work.receipt.write_text(json.dumps(receipt))
    monkeypatch.setattr(adapter, "_checkpoint_evaluation_work", Mock(return_value=work))
    monkeypatch.setattr(work, "submit", Mock(side_effect=AssertionError))
    reads = []

    def get_run(client, run_id):
        assert client.cluster == watch["route"]
        reads.append((client.api_key, run_id))
        status = first_status if len(reads) == 1 else second_status
        if status != 200:
            raise TokenError(f"token exchange rejected (HTTP {status})")
        return {"task_id": 3725, "task_status": "Failed", "live": False}

    monkeypatch.setattr(EvaluationClient, "get_run", get_run)
    result = await adapter._checkpoint_eval(
        session, {"operation": "inspect", "attempt_id": attempt}
    )
    expected = [("old-key", 695)]
    if first_status == 401:
        expected.append(("new-key", 695))
    assert reads == expected
    assert lookup.call_count == len(expected)
    assert result["attempt_id"] == attempt
    assert result["task_id"] == 3725
    assert "old-key" not in str(result) and "new-key" not in str(result)
    if second_status == 200:
        assert result["phase"] == "failed"
        assert "http_status" not in result
        assert ledger.terminal_receipt(attempt)["task_status"] == "Failed"
    else:
        assert result["http_status"] == first_status
        assert ledger.terminal_receipt(attempt) is None
    if second_status == 401:
        env = await adapter._business_tools.sdk_environment(
            adapter._control_tool_context(session)
        )
        assert env["PYROMIND_API_KEY"] == "next-key"


async def test_inspect_preserves_database_receipt_when_local_cache_is_missing(
    eval_session, watched_checkpoint, monkeypatch
):
    adapter, session, ledger, _ = eval_session
    _, _, attempt = watched_checkpoint
    receipt = {
        "phase": "report_ready",
        "run_id": 82,
        "report_url": "/workspace/report.html",
    }
    ledger.record(attempt, receipt)
    work = Mock()
    work.read.return_value = {}
    monkeypatch.setattr(adapter, "_checkpoint_evaluation_work", Mock(return_value=work))
    monkeypatch.setattr(
        adapter, "_cluster_sdk_client", AsyncMock(return_value=nullcontext())
    )
    result = await adapter._checkpoint_eval(
        session, {"operation": "inspect", "attempt_id": attempt}
    )
    assert result == {
        **receipt,
        "attempt_id": attempt,
        "receipt_source": "database_fallback",
        "local_receipt_missing": True,
    }
    work.submit.assert_not_called()
    work.inspect.assert_not_called()


async def test_version_argument_errors_identify_fields_without_echoing_values(
    sdk_session,
):
    from pyromind_runtime.domain.versions import PlanDeliveryRequest

    adapter, session, host = sdk_session

    async def reject(scope, request, command, context):
        PlanDeliveryRequest.model_validate(request.arguments)
        raise AssertionError("Invalid delivery must not reach registration")

    adapter.set_version_handler(reject, AsyncMock())
    result = await host.execute(
        "product_versions",
        {
            "action": "deliver_plan_outputs",
            "command_id": "report",
            "arguments": {
                "plan_task_id": "summary",
                "plan_attempt": 1,
                "verified_outputs": [{"private": "do-not-echo-this-value"}],
            },
        },
        adapter._control_tool_context(session),
    )
    assert result["is_error"]
    text = result["content"][0]["text"]
    assert "verified_outputs" in text and "dictionary" in text
    assert "do-not-echo-this-value" not in str(result)


async def test_ledger_validation_uses_the_current_conversation(sdk_session):
    adapter, session, _ = sdk_session
    validate = AsyncMock(side_effect=ValueError("plan.goal differs"))
    adapter.set_project_validators(validate, AsyncMock())
    content = json.dumps({"runtime": {"tasks": {"train": {}}}})
    with pytest.raises(ValueError, match="plan.goal"):
        await adapter._runner_request(
            session, "workflow.plan_write.validate", {"content": content}
        )
    validate.assert_awaited_once_with(session.session_id, session.context, content)


async def test_native_eval_validation_precedes_job_and_registration(
    tmp_path, monkeypatch, sdk_session
):
    from pyromind_runtime.infrastructure.sqlite_checkpoint_evaluations import (
        CheckpointEvaluations,
    )

    adapter, session, _ = sdk_session
    session.config.update(
        profile_id="echomind",
        resource_scope="project",
        tool_allowlist=["terminal", "run_checkpoint_eval"],
    )
    session.context = replace(session.context, profile_id="echomind")
    ledger = CheckpointEvaluations(tmp_path)
    adapter.set_checkpoint_eval_storage(Mock(), ledger)
    validate = AsyncMock(side_effect=ValueError("wrong dataset"))
    adapter.set_project_validators(AsyncMock(), validate)
    client = AsyncMock(return_value=nullcontext(Mock()))
    monkeypatch.setattr(adapter, "_cluster_sdk_client", client)
    work = Mock()
    work.read.return_value = {}
    work.restore_script.return_value = True
    work.submit.return_value = {"phase": "submitted", "run_id": 123}
    monkeypatch.setattr(adapter, "_checkpoint_evaluation_work", Mock(return_value=work))

    async def stage(scope, kind, evidence, context, submit, role, *, observation_group):
        assert "report_html" not in evidence
        return await submit("submit_checkpoint", {})

    monkeypatch.setattr(adapter, "_stage_runner", stage)
    request = {
        "kind": "test",
        "training_run": "project:eval:1",
        "report_html": '<div data-eval="prediction"></div>',
        "node_id": "eval",
        "checkpoint": "/workspace/model",
        "model_path": "/workspace/model",
        "sample_data": "/workspace/data.jsonl",
        "recipe": "exact",
        "rubric": "score",
        "gpu_product": "GPU",
        "attempt": 4,
    }
    scope = (
        session.context.user_id,
        session.session_id,
        "project",
        session.context.x_cluster,
    )
    with pytest.raises(ValueError, match="wrong dataset"):
        await adapter._checkpoint_eval(session, request)
    assert not ledger.attempts(*scope)
    client.assert_not_awaited()
    work.submit.assert_not_called()
    validate.side_effect = None
    result = await adapter._checkpoint_eval(session, request)
    assert result["run_id"] == 123
    work.submit.assert_called_once()
    (attempt,) = ledger.attempts(*scope)
    assert attempt["attempt"] == 4
    ledger.record(attempt["id"], {"phase": "failed", "run_id": 123})
    validate.reset_mock()
    receipt = await adapter._checkpoint_eval(
        session, {"operation": "inspect", "run_id": 123}
    )
    assert receipt["phase"] == "failed"
    validate.assert_not_awaited()


async def test_frozen_reward_rejects_explicit_scoring_repair(eval_session):
    adapter, session, ledger, exchange = eval_session
    adapter.set_evaluation_reward_reader(
        AsyncMock(return_value={"directory": "/reward", "manifest_sha256": "a" * 64})
    )
    with pytest.raises(ValueError, match="Frozen Reward"):
        await adapter._checkpoint_eval(
            session,
            {
                "kind": "checkpoint",
                "training_run": "project:train:1",
                "node_id": "eval",
                "checkpoint": "/workspace/checkpoint-10",
                "model_path": "/workspace/checkpoint-10",
                "step": 10,
                "sample_data": "/workspace/val.jsonl",
                "recipe": "pcb",
                "rubric": "Score JSON arrays",
                "gpu_product": "NVIDIA-H20",
                "attempt": 2,
                "scoring_script_path": "public_data/score.py",
            },
        )
    exchange.assert_not_awaited()
    assert not ledger.attempts(
        session.context.user_id,
        session.session_id,
        session.config["resource_scope"],
        session.context.x_cluster,
    )


@pytest.mark.parametrize(
    ("changes", "repairs", "scoring_script_path"),
    [
        ({"model": "display-name"}, True, None),
        ({"model_path": "/workspace/other-model"}, False, None),
        ({"model": "display-name"}, True, "public_data/eval_repair/score.py"),
        ({"model_path": "/workspace/other-model"}, False, "public_data/score.py"),
        ({"operation": "retry"}, True, "public_data/score.py"),
    ],
)
async def test_local_checkpoint_retry_uses_the_failed_script_for_repair(
    eval_session, monkeypatch, changes, repairs, scoring_script_path
):
    adapter, session, ledger, _ = eval_session
    request = CheckpointEvalRequest(
        kind="checkpoint",
        training_run="project:train:1",
        node_id="eval",
        checkpoint="/workspace/checkpoint-10",
        model_path="/workspace/checkpoint-10/merged",
        step=10,
        sample_data="/workspace/val.jsonl",
        recipe="pcb",
        rubric="Score JSON arrays",
        gpu_product="NVIDIA-H20",
    )
    original, _ = ledger.register(
        owner=session.context.user_id,
        conversation=session.session_id,
        project=session.config["resource_scope"],
        route=session.context.x_cluster,
        training_run=request.training_run,
        node=request.node_id,
        checkpoint=request.checkpoint,
        step=request.step,
        kind=request.kind,
        attempt=request.attempt,
        config=request.model_dump(exclude={"operation", "expected_cluster"}),
    )
    failed_sha = "a" * 64
    ledger.record(
        original,
        {
            "phase": "failed",
            "run_id": "123",
            "task_status": "Failed",
            "error": "Invalid ground truth JSON",
            "script_sha256": failed_sha,
        },
    )
    work = Mock()
    work.read.return_value = {}
    work.restore_script.return_value = True
    work.submit.return_value = {"phase": "submitted", "run_id": "124"}
    monkeypatch.setattr(adapter, "_checkpoint_evaluation_work", Mock(return_value=work))
    monkeypatch.setattr(
        adapter, "_cluster_sdk_client", AsyncMock(return_value=nullcontext())
    )

    async def stage(scope, kind, evidence, context, submit, role, *, observation_group):
        return await submit("submit_checkpoint", {})

    stage_runner = AsyncMock(side_effect=stage)
    repaired = (
        "config = echomind_read_runner_config('config.json')\n"
        "samples = echomind_load_samples(config['sample_data'])\n"
        "endpoint = echomind_openai_endpoint(config)\n"
    )
    read_script = AsyncMock(return_value=repaired)
    monkeypatch.setattr(adapter, "_stage_runner", stage_runner)
    monkeypatch.setattr(adapter, "_read_session_workspace_text", read_script)
    retry = {**request.model_dump(), **changes, "attempt": 2}
    if changes.get("operation") == "retry":
        retry = {"operation": "retry", "attempt_id": original}
    if scoring_script_path is not None:
        retry["scoring_script_path"] = scoring_script_path
    scope = (
        session.context.user_id,
        session.session_id,
        session.config["resource_scope"],
        session.context.x_cluster,
    )
    if scoring_script_path is not None and not repairs:
        with pytest.raises(ValueError, match="matching failed checkpoint attempt"):
            await adapter._checkpoint_eval(session, retry)
        read_script.assert_not_awaited()
        work.submit.assert_not_called()
        assert [row["id"] for row in ledger.attempts(*scope)] == [original]
        return
    if scoring_script_path is not None:
        read_script.return_value = "invalid python !!!"
        result = await adapter._checkpoint_eval(session, retry)
        assert result["phase"] == "script_validation_failed"
        assert [row["id"] for row in ledger.attempts(*scope)] == [original]
        work.submit.assert_not_called()
        read_script.reset_mock()
        read_script.return_value = repaired
    result = await adapter._checkpoint_eval(session, retry)

    assert result["run_id"] == "124"
    expected = failed_sha if repairs else None
    if scoring_script_path is None:
        work.restore_script.assert_called_once_with(exclude_sha256=expected)
        read_script.assert_not_awaited()
    else:
        stage_runner.assert_not_awaited()
        work.restore_script.assert_not_called()
        read_script.assert_awaited_once_with(
            session, scoring_script_path, max_bytes=1024 * 1024
        )
        assert work.submit.call_args.args[-1] == repaired
        assert work.submit.call_args.kwargs["use_repair_script"] is True
    assert work.submit.call_args.kwargs["failed_script_sha256"] == expected
    if retry["operation"] == "retry":
        with pytest.raises(ValueError, match="newer checkpoint"):
            await adapter._checkpoint_eval(
                session,
                {
                    "operation": "retry",
                    "run_id": 123,
                    "scoring_script_path": scoring_script_path,
                },
            )
        work.submit.assert_called_once()


@pytest.mark.parametrize("attempt", [1, 2, 3, 4, 40])
async def test_background_reconciliation_leaves_retry_to_the_agent(
    sdk_session, monkeypatch, attempt
):
    import asyncio

    from pyromind_common.platform.evaluation_jobs import can_repair_evaluation

    adapter, session, _ = sdk_session
    failed = {
        "phase": "failed",
        "task_status": "Failed",
        "run_id": 311,
        "error": "score failed",
    }
    row = {
        "id": "failure",
        "training_run": "project:eval:1",
        "node": "eval",
        "kind": "test",
        "checkpoint": "/workspace/model",
        "status": "failed",
        "attempt": attempt,
        "config": {},
        "receipt": failed,
    }
    assert can_repair_evaluation(row)
    ledger = Mock()
    ledger.attempts.return_value = [
        row,
        {
            **row,
            "id": "active",
            "node": "other",
            "status": "running",
            "receipt": {"phase": "submitted", "run_id": 312},
        },
    ]
    inspect = AsyncMock(return_value={**failed, "run_id": 312})
    monkeypatch.setattr(adapter, "_checkpoint_eval", inspect)
    notify = AsyncMock()
    adapter._checkpoint_failure = notify
    monkeypatch.setattr(
        session.eval_wakeup, "wait", AsyncMock(side_effect=asyncio.CancelledError)
    )
    with pytest.raises(asyncio.CancelledError):
        await adapter._reconcile_eval_attempts(session, ledger)
    inspect.assert_awaited_once_with(
        session, {"operation": "inspect", "attempt_id": "active"}
    )
    notify.assert_awaited_once_with(session.session_id, session.context, "active")


@pytest.mark.parametrize("has_log", [True, False])
async def test_sdk_install_diagnostics_reach_terminal_with_secrets_masked(
    sdk_session, monkeypatch, caplog, has_log
):
    adapter, session, host = sdk_session
    adapter._terminal_backend = "sandbox"
    monkeypatch.setattr(
        host,
        "sdk_environment",
        AsyncMock(
            return_value={
                "PYROMIND_API_KEY": "private-platform-key",
            }
        ),
    )
    log = (
        (
            "Looking in indexes: https://user:private-password@mirror.test/"
            "simple?token=private-query\n"
            "request failed with private-platform-key\n"
            "ERROR: Could not find a version that satisfies the requirement "
            "missing-package"
        )
        if has_log
        else None
    )
    prepare = AsyncMock(
        side_effect=PlatformSDKSetupError("install", 1, False, log_tail=log)
    )
    monkeypatch.setattr(adapter._sandbox_for(session), "sdk_python", prepare)
    with pytest.raises(RuntimeError, match="Platform SDK setup failed") as caught:
        await adapter._runner_request(session, "platform.sdk_environment", {})
    details = json.loads(str(caught.value).split(": ", 1)[1])
    assert details["setup_stage"] == "install"
    assert details["setup_log_available"] is has_log
    if has_log:
        assert "missing-package" in details["setup_log_tail"]
        assert len(details["setup_log_tail"]) <= 12000
    else:
        assert "setup_log_tail" not in details
    for secret in ("private-platform-key", "private-password", "private-query"):
        assert secret not in str(caught.value) + caplog.text
    prepare.assert_awaited_once()


async def test_verified_pilot_publishes_after_queued_submissions(
    eval_session, watched_checkpoint, monkeypatch
):
    adapter, session, ledger, _ = eval_session
    watch, evidence, pilot = watched_checkpoint
    path = "/workspace/checkpoints/checkpoint-20"
    register_ready(
        ledger,
        watch,
        {**evidence, "step": 20, "checkpoint": path, "model_path": path},
        directory=path,
    )
    ledger.record(
        pilot,
        {
            "phase": "waiting_report",
            "scoring_verified": True,
            "script_sha256": "a" * 64,
            "run_id": 98,
        },
    )
    actions = []

    async def evaluate(_, arguments):
        if arguments["operation"] == "submit":
            actions.append(("submit", arguments["step"]))
            return {"phase": "submitted", "run_id": 99}
        actions.append(("inspect", arguments["attempt_id"]))
        return {"phase": "report_ready", "run_id": 98}

    monkeypatch.setattr(adapter, "_checkpoint_eval", evaluate)
    monkeypatch.setattr(
        session.eval_wakeup, "wait", AsyncMock(side_effect=asyncio.CancelledError)
    )
    with pytest.raises(asyncio.CancelledError):
        await adapter._reconcile_eval_attempts(session, ledger)
    assert actions == [("submit", 20), ("inspect", pilot)]


async def test_ready_during_inflight_report_does_not_wait_for_publisher(
    eval_session, watched_checkpoint, monkeypatch
):
    adapter, session, ledger, _ = eval_session
    watch, evidence, pilot = watched_checkpoint
    ledger.record(pilot, {"phase": "submitted", "run_id": 98})
    publishing = asyncio.Event()
    release = asyncio.Event()
    dispatched = asyncio.Event()
    actions = []

    async def evaluate(_, arguments):
        if arguments["operation"] == "submit":
            actions.append(("submit", arguments["step"]))
            dispatched.set()
            await release.wait()
            return {"phase": "submitted", "run_id": 99}
        actions.append(("inspect", arguments["attempt_id"]))
        ledger.record(
            pilot,
            {
                "phase": "waiting_report",
                "run_id": 98,
                "scoring_verified": True,
                "script_sha256": "a" * 64,
            },
        )
        publishing.set()
        await release.wait()
        return {"phase": "report_ready", "run_id": 98}

    monkeypatch.setattr(adapter, "_checkpoint_eval", evaluate)
    monitor = asyncio.create_task(adapter._reconcile_eval_attempts(session, ledger))
    try:
        await asyncio.wait_for(publishing.wait(), timeout=3)
        path = "/workspace/checkpoints/checkpoint-20"
        register_ready(
            ledger,
            watch,
            {**evidence, "step": 20, "checkpoint": path, "model_path": path},
            directory=path,
        )
        session.eval_wakeup.set()
        await asyncio.wait_for(dispatched.wait(), timeout=3)
        assert actions == [("inspect", pilot), ("submit", 20)]
        assert len(session.eval_claims) == 2
    finally:
        monitor.cancel()
        with pytest.raises(asyncio.CancelledError):
            await monitor
    assert not session.eval_claims


@pytest.fixture
def read_session(sdk_session):
    adapter, session, host = sdk_session
    session.context = replace(session.context, profile_id="echomind")
    session.config.update(
        profile_id="echomind", tool_allowlist=["terminal", "sdk_query", "sdk_describe"]
    )
    scope = AsyncMock(
        return_value={
            "cluster": session.context.x_cluster,
            "executions": [{"task_id": "train", "platform_task_ids": ["owned"]}],
        }
    )
    adapter.set_sdk_read_scope(scope)
    return adapter, session, host, scope


async def test_sdk_local_tools_have_no_submission_environment(
    read_session, monkeypatch
):
    adapter, session, host, scope = read_session
    forbidden = AsyncMock(side_effect=AssertionError("no SDK grants for offline use"))
    monkeypatch.setattr(host, "sdk_environment", forbidden)
    adapter.set_sdk_context_provider(forbidden)
    assert {"sdk_describe", "sdk_query"} <= {
        s["name"] for s in adapter._tool_specs(session)
    }
    assert await adapter._runner_request(session, "platform.sdk_interpreter", {}) == {
        "path": "/prepared/sdk/bin/python"
    }
    params = {
        "tool_name": "sdk_describe",
        "arguments": {
            "symbols": [
                "pyromind_common.platform.preparation._build_dataflow_command",
                "PipelineOptions",
                "_prepare_pipeline_inputs",
                "StudioClient.get_task",
            ]
        },
    }
    result = await adapter._runner_request(session, "tool.execute", params)
    assert not result["is_error"]
    symbols = json.loads(result["content"][0]["text"])["symbols"]
    assert "get_task(" in symbols["StudioClient.get_task"]["signature"]
    assert "fields" in symbols["PipelineOptions"]
    assert "prepare_pipeline" in symbols["_prepare_pipeline_inputs"]["candidates"]
    assert "scene_core" in next(iter(symbols.values()))["definition"]
    forbidden.assert_not_called()
    scope.assert_awaited_once()
    with pytest.raises(PermissionError):
        await adapter._runner_request(
            session, "tool.execute", {**params, "origin": {"type": "subagent"}}
        )
    monkeypatch.setenv("PYROMIND_SDK_LOCAL", "0")
    with pytest.raises(PermissionError):
        await adapter._runner_request(session, "platform.sdk_interpreter", {})
    with pytest.raises(PermissionError):
        await adapter._runner_request(session, "tool.execute", params)


async def test_discover_sdk_entries_without_import_or_credentials(
    read_session, monkeypatch
):
    adapter, session, host, scope = read_session
    unexpected = Mock(side_effect=AssertionError("offline lookup"))
    monkeypatch.setattr(host, "sdk_read", unexpected)

    async def lookup(**arguments):
        result = await adapter._runner_request(
            session,
            "tool.execute",
            {"tool_name": "sdk_describe", "arguments": arguments},
        )
        text = result["content"][0]["text"]
        assert not result["is_error"] and len(text.encode()) < 6144
        return json.loads(text)

    found = await lookup(query="Prediction Init")
    target = "pyromind_common.platform.evaluation.stage_prediction_init"
    assert target in [hit["definition"] for hit in found["matches"]]
    readers = await lookup(query="inline image blocks")
    reader = "verify_training_splits.read_message_row"
    assert reader in [hit["definition"] for hit in readers["matches"]]
    details = await lookup(
        symbols=[
            target,
            reader,
            "pyromind_common.platform.checkpoint_eval",
            "EchoMindClient",
        ]
    )
    symbols = details["symbols"]
    assert any("Vision reader" in s for s in symbols[reader]["validation_errors"])
    assert "source_path: str" in symbols[target]["signature"]
    assert any(
        "Omit reference_field" in s for s in symbols[target]["validation_errors"]
    )
    assert (
        symbols["pyromind_common.platform.checkpoint_eval"]["status"] == "not_indexed"
    )
    assert symbols["EchoMindClient"]["definition"].endswith(".echomind.EchoMindClient")
    legacy = await lookup(symbols=["get_node_info", "AsyncStudioClient.get_node_info"])
    assert legacy["symbols"]["get_node_info"]["definition"].endswith(
        ".StudioClient.get_node_info"
    )
    assert "signature" in legacy["symbols"]["AsyncStudioClient.get_node_info"]
    first = await lookup(query="*")
    second = await lookup(query="*", offset=first["next_offset"])
    assert first["total"] == second["total"] > len(first["matches"])
    assert not any(hit in first["matches"] for hit in second["matches"])
    missing = await lookup(query="exclude_modules")
    assert missing["matches"] == []
    assert missing["related_lookup"] == {
        "tool": "sdk_query",
        "arguments": {"operation": "get_node_info", "query": "exclude_modules"},
    }
    assert scope.await_count == 7
    for query, expected in (
        ("preparation_plan", "set_preparation_plan"),
        ("training_hyperparameters", "DatasetExtraConfigBuilderNode"),
        ("hyperparameters", "estimate_sft_schedule"),
    ):
        result = await lookup(query=query)
        assert expected in result["plan_hint"] and "related_lookup" not in result
    monkeypatch.setenv("PYROMIND_SDK_QUERY", "0")
    assert "related_lookup" not in await lookup(query="exclude_modules")
    assert scope.await_count == 11
    source = await lookup(query=target, source=True)
    assert any("source" in hit for hit in source["matches"])
    words = await lookup(query="iteration", source=True)
    assert "symbols" in words["source_hint"]
    hint = await lookup(query="rule_rl", source=True)
    assert "set_iteration_plan" in hint["plan_hint"]
    assert "related_lookup" not in hint
    # Inspect a module and a set of helpers with one scoped index lookup.
    before = scope.await_count
    helpers = ["submit_prediction_init", "stage_prediction_init", "audit_image_splits"]
    mixed = await lookup(query="dataset_scan", symbols=helpers)
    assert mixed["matches"] and mixed["total"] > 0
    assert set(mixed["symbols"]) == set(helpers)
    assert "submit_prediction_init(" in mixed["symbols"][helpers[0]]["signature"]
    assert "source" not in mixed["symbols"][helpers[0]]
    page = await lookup(query="dataset_scan", symbols=helpers, offset=1)
    assert page["matches"][0] == mixed["matches"][1]
    assert page["symbols"] == mixed["symbols"]
    assert scope.await_count == before + 2
    for args in ({}, {"query": "dataset_scan", "symbols": helpers, "source": True}):
        rejected = await adapter._runner_request(
            session, "tool.execute", {"tool_name": "sdk_describe", "arguments": args}
        )
        assert rejected["is_error"]
    assert scope.await_count == before + 2
    invalid = await adapter._runner_request(
        session,
        "tool.execute",
        {"tool_name": "sdk_describe", "arguments": {"query": "*", "source": True}},
    )
    assert invalid["is_error"]
    assert "symbols" in invalid["content"][0]["text"]
    unexpected.assert_not_called()


async def test_sdk_queries_reauthorize_and_only_join_inflight(
    read_session, monkeypatch
):
    adapter, session, host, scope = read_session

    async def call(**arguments):
        return await adapter._runner_request(
            session, "tool.execute", {"tool_name": "sdk_query", "arguments": arguments}
        )

    started = asyncio.Event()
    release = asyncio.Event()
    loop = asyncio.get_running_loop()

    def read(context, request):
        loop.call_soon_threadsafe(started.set)
        asyncio.run_coroutine_threadsafe(release.wait(), loop).result(3)
        return '{"status":"running"}', {"platform": 10}

    mock = Mock(side_effect=read)
    monkeypatch.setattr(host, "sdk_read", mock)
    assert (await call(operation="get_task", task_id="foreign"))["is_error"]
    assert (await call(operation="get_task", task_id="owned", url="invalid"))[
        "is_error"
    ]
    assert (await call(operation="create"))["is_error"]
    assert (await call(operation="get_task", task_id="../foreign"))["is_error"]
    assert (await call(operation="context", query="*"))["is_error"]
    empty = await call(operation="get_node_info")
    assert empty["is_error"] and "query" in empty["content"][0]["text"]
    assert not (await call(operation="context"))["is_error"]
    mock.assert_not_called()
    args = {"operation": "get_task", "task_id": "owned"}
    first = asyncio.create_task(call(**args))
    await asyncio.wait_for(started.wait(), 3)
    second = asyncio.create_task(call(**args))
    await asyncio.sleep(0)
    release.set()
    results = await asyncio.gather(first, second)
    assert [r["details"]["joined"] for r in results] == [False, True]
    assert mock.call_count == 1
    assert not (await call(**args))["is_error"]
    assert mock.call_count == 2
    scope.side_effect = PermissionError("request-token")
    refused = await call(**args)
    assert refused["is_error"] and "request-token" not in str(refused)
    assert mock.call_count == 2
    monkeypatch.setenv("PYROMIND_SDK_QUERY", "0")
    with pytest.raises(PermissionError):
        await call(**args)


def test_sdk_read_retries_http_401_with_new_redaction_key(
    read_session, monkeypatch, isolated_sdk_access_key_cache
):
    adapter, session, host, _ = read_session
    lookup = Mock(side_effect=["old-key", "fresh-key"])
    monkeypatch.setattr(pyromind_api_client, "get_api_key", lookup)
    read = Mock(
        side_effect=[
            PyroMindAPIError("unauthorized", status_code=401),
            {"data": "fresh-key"},
        ]
    )
    monkeypatch.setattr(host_module.sdk_reads, "read_platform", read)
    result, _ = host.sdk_read(
        adapter._control_tool_context(session),
        Query(operation="get_node_info", names=["A"]),
    )
    assert "fresh-key" not in result
    assert [c.args[0].studio.api_key for c in read.call_args_list] == [
        "old-key",
        "fresh-key",
    ]


def test_sdk_read_receipts_keep_all_pages_and_hide_credentials(
    read_session, monkeypatch
):
    _, _, host, _ = read_session
    client = MagicMock()
    client.studio.api_key = "private-key"
    client.studio.cluster = "cn-east-1#pre2"
    client.studio.list_tasks_by_out_id.side_effect = [
        SimpleNamespace(
            items=[SimpleNamespace(task_id=t, status="ok", out_id="original")],
            next_cursor=cursor,
        )
        for t, cursor in [("first", "next"), ("second", None)]
    ]
    monkeypatch.setattr(
        host_module, "create_workflow_api_client", lambda **kwargs: nullcontext(client)
    )
    adapter, session, _, _ = read_session
    context = adapter._control_tool_context(session)
    receipt = Query(operation="list_tasks_by_out_id", out_id="original")
    text, _ = host.sdk_read(context, receipt)
    assert [row["task_id"] for row in json.loads(text)["items"]] == ["first", "second"]
    client.studio.list_tasks_by_out_id.side_effect = [
        SimpleNamespace(items=[], next_cursor=None)
    ]
    text, _ = host.sdk_read(context, receipt)
    assert json.loads(text)["receipt_status"] == "not_found"
    assert "Do not resubmit" in json.loads(text)["next_action"]
    client.studio.get_node_info.return_value = {
        "A": {"token": "sensitive", "data": "private-key"},
        "B": {},
    }
    text, _ = host.sdk_read(context, Query(operation="get_node_info", names=["A", "A"]))
    client.studio.get_node_info.assert_called_once_with("A")
    assert "private-key" not in text and "sensitive" not in text
    assert list(json.loads(text)["nodes"]) == ["A"]


def test_node_lookup_uses_visible_names_and_separates_search_from_details(
    read_session, monkeypatch
):
    adapter, session, host, _ = read_session
    client = MagicMock()
    client.studio.cluster = session.context.x_cluster
    client.studio.api_key = "private-key"
    client.studio.get_node_info.return_value = {
        "CustomCommandNode": {
            "display_name": "CustomCommandGPUNode",
            "description": "自定义命令",
            "category": "utils",
            "input": {"large": "x" * 10000},
        },
        "ModelTrainSFTNode": {"display_name": "SFT Training"},
        "LoraConfigBuilderNode": {
            "input": {
                "optional": {"exclude_modules": ["STRING", {"default": "q_proj"}]}
            }
        },
    }
    monkeypatch.setattr(
        host_module, "create_workflow_api_client", lambda **kwargs: nullcontext(client)
    )

    def lookup(**arguments):
        text, _ = host.sdk_read(
            adapter._control_tool_context(session),
            Query(operation="get_node_info", **arguments),
        )
        assert len(text.encode()) < 6144
        return json.loads(text)

    results = lookup(query="CustomCommandGPUNode")
    client.studio.get_node_info.assert_called_once_with()
    assert [hit["name"] for hit in results["matches"]] == ["CustomCommandNode"]
    assert "input" not in results["matches"][0]
    assert lookup(query="命令") == results
    assert lookup(query="exclude_modules")["matches"] == [
        {"name": "LoraConfigBuilderNode"}
    ]
    assert lookup(query="q_proj")["matches"] == []
    details = lookup(names=["CustomCommandGPUNode", "ModelTrainSFTNode"])
    assert list(details["nodes"]) == ["ModelTrainSFTNode"]
    assert details["missing_names"] == ["CustomCommandGPUNode"]
    assert lookup(query="not_in_catalog")["total"] == 0
    client.studio.get_node_info.reset_mock()
    joint = lookup(query="命令", names=["ModelTrainSFTNode", "UnknownNode"])
    client.studio.get_node_info.assert_called_once_with()
    assert joint["matches"] == results["matches"]
    assert joint["nodes"] == details["nodes"]
    assert joint["missing_names"] == ["UnknownNode"]
    assert "large" not in str(joint)
    page = lookup(query="*", names=["ModelTrainSFTNode"], offset=1)
    assert page["matches"] == lookup(query="*", offset=1)["matches"]
    assert page["nodes"] == details["nodes"]


async def test_grpo_reader_callback_exposes_only_task_metrics(
    read_session, monkeypatch
):
    adapter, session, _, scope = read_session
    monkeypatch.setenv("PYROMIND_ECHOMIND_TOOL_ROLLOUT", "100")
    specs = {tool["name"]: tool for tool in adapter._tool_specs(session)}
    assert "grpo_reader" in specs["sdk_query"]["description"]
    client = MagicMock()
    client.studio.api_key = "private-key"
    client.studio.cluster = session.context.x_cluster
    monkeypatch.setattr(
        host_module, "create_workflow_api_client", lambda **kwargs: nullcontext(client)
    )
    metrics = {"validated_rows": 0, "grpo_collator_invoked": False}
    output = {
        "name": "metrics_json",
        "truncated": False,
        "value": json.dumps({**metrics, "ids": ["private-sample"]}),
    }
    node = {
        "node_id": "7",
        "status": "Succeeded",
        "error": "private-error",
        "outputs": [output],
        "node_type": "ModelValidateGRPODataloaderNode",
    }
    client.studio.get.return_value = {
        "data": {"task_id": "standalone", "status": "Succeeded", "nodes": [node]}
    }

    async def inspect():
        return await adapter._runner_request(
            session,
            "tool.execute",
            {
                "tool_name": "sdk_query",
                "arguments": {
                    "operation": "inspect_workflow_task",
                    "task_id": "standalone",
                },
            },
        )

    assert (await inspect())["is_error"]
    client.studio.get.assert_not_called()
    scope.return_value["workflow_callback"] = {
        "task_id": "standalone",
        "status": "succeeded",
    }
    response = await inspect()
    assert not response["is_error"]
    body = json.loads(response["content"][0]["text"])
    assert body["nodes"][0]["grpo_reader"] == {
        "source": "node_type",
        "metrics": metrics,
    }
    assert "Zero rows" in body["next_action"]
    assert "training_node_id" in body["timing_hint"]
    assert "private-" not in str(response)
    del scope.return_value["workflow_callback"]
    assert (await inspect())["is_error"]
    client.studio.get.assert_called_once_with("/studio/tasks/standalone")
    client.studio.get_node_logs.assert_not_called()


async def test_bound_trainer_timing_uses_only_selected_node_and_numeric_fields(
    read_session, monkeypatch
):
    adapter, session, _, scope = read_session
    client = MagicMock()
    client.studio.cluster = session.context.x_cluster
    client.studio.api_key = "secret-token"
    monkeypatch.setattr(
        host_module, "create_workflow_api_client", lambda **kwargs: nullcontext(client)
    )
    client.studio.get.return_value = {
        "data": {
            "task_id": "4878",
            "status": "Succeeded",
            "nodes": [
                {"node_id": "20159", "node_code": "sft_train", "status": "Succeeded"}
            ],
        }
    }
    client.studio.get_node_logs.return_value = [
        "private-log {'train_runtime': 99, 'train_loss': 1}",
        "2027-01-01T00:24:25 {'train_runtime",
        "': '273.2', 'train_samples_per_second': '0.117', "
        "'train_loss': 0.004795, 'data': 'private-sample'}",
    ]

    async def inspect(node):
        return await adapter._runner_request(
            session,
            "tool.execute",
            {
                "tool_name": "sdk_query",
                "arguments": dict(
                    operation="inspect_workflow_task",
                    task_id="4878",
                    training_node_id=node,
                ),
            },
        )

    assert (await inspect("20159"))["is_error"]
    client.studio.get.assert_not_called()
    scope.return_value["executions"] = [{"platform_task_ids": ["4878"]}]
    for selector in ("20160", "grpo"):
        rejected = await inspect(selector)
        assert rejected["is_error"]
        assert "training_nodes[].training_node_id" in rejected["content"][0]["text"]
    client.studio.get_node_logs.assert_not_called()
    response = await inspect("sft_train")
    assert not response["is_error"]
    assert "private-" not in str(response)
    assert json.loads(response["content"][0]["text"])["trainer_summary"] == {
        "train_runtime": 273.2,
        "train_samples_per_second": 0.117,
        "train_loss": 0.004795,
    }
    client.studio.get_node_logs.assert_called_once_with("4878", "20159")
    client.studio.get_node_logs.return_value = [
        "{'train_runtime': 1e999, 'train_loss': 1}"
    ]
    body = json.loads((await inspect("20159"))["content"][0]["text"])
    assert body["trainer_summary"] == {} and "unavailable" in body["timing_note"]
    with pytest.raises(ValueError, match="training_node_id"):
        Query(operation="get_task", task_id="4878", training_node_id="20159")


async def test_checkpoint_status_reads_receipts_without_running_inspection(
    read_session, monkeypatch
):
    adapter, session, host, _ = read_session
    session.config["tool_allowlist"].append("run_checkpoint_eval")
    ledger = MagicMock()
    ledger.attempts.return_value = [
        {
            "kind": "checkpoint",
            "id": "attempt",
            "step": 50,
            "status": "running",
            "config": {"token": "sensitive"},
            "receipt": {"error": "sensitive invalid_line"},
        },
        {
            "kind": "checkpoint",
            "status": "failed",
            "receipt": {
                "error": "FileNotFoundError: Required file not found: /sensitive"
            },
        },
        {
            "kind": "checkpoint",
            "status": "failed",
            "receipt": {"error": "invalid_line: sensitive"},
        },
        {
            "kind": "checkpoint",
            "status": "failed",
            "receipt": {"error": "sensitive"},
        },
    ]
    ledger.attempts.return_value.extend(
        [
            {
                "kind": "test",
                "id": "holdout",
                "node": "test_v2",
                "step": 50,
                "attempt": 1,
                "status": "running",
                "config": {"token": "sensitive"},
                "receipt": {
                    "phase": "submitted",
                    "run_id": 30,
                    "task_id": "80",
                    "aggregate_metrics": {"mean_score": 1},
                    "error": "sensitive",
                },
            },
            {"kind": "test", "id": "reserved", "status": "waiting", "receipt": {}},
            {
                "kind": "baseline",
                "status": "running",
                "receipt": {"task_id": "sensitive"},
            },
        ]
    )
    monkeypatch.setattr(adapter, "_checkpoint_store", ledger)
    monkeypatch.setattr(
        host, "sdk_environment", AsyncMock(side_effect=AssertionError())
    )
    result = await adapter._runner_request(
        session,
        "tool.execute",
        {"tool_name": "sdk_query", "arguments": {"operation": "checkpoint_status"}},
    )
    receipt = json.loads(result["content"][0]["text"])
    assert receipt["source"] == "recorded"
    assert receipt["attempts"][0]["step"] == 50
    holdout, reserved = receipt["test_attempts"]
    assert holdout == {
        "id": "holdout",
        "node": "test_v2",
        "step": 50,
        "attempt": 1,
        "status": "running",
        "phase": "submitted",
        "run_id": 30,
        "task_id": "80",
    }
    assert reserved["status"] == "waiting" and "task_id" not in reserved
    assert [r.get("failure_kind") for r in receipt["attempts"]] == [
        None,
        "required_file_missing",
        "invalid_line",
        None,
    ]
    assert "sensitive" not in str(result)
    ledger.record.assert_not_called()


def test_validation_only_reuses_successful_identical_local_checks(monkeypatch):
    validator = host_module.RewardChecks()
    reward = Mock()
    reward.model_dump.return_value = {"manifest_digest": "A"}
    converter = Mock(return_value={"nodes": [], "edges": []})
    monkeypatch.setattr(
        "harness_adapter.pi_adapter.business_tools.DslConverter.from_python", converter
    )
    assert not validator.check("project", "source", "name", reward)
    assert validator.check("project", "source", "name", reward)
    assert not validator.check("project", "changed", "name", reward)
    assert not validator.check("other", "source", "name", reward)
    reward.model_dump.return_value = {"manifest_digest": "B"}
    assert not validator.check("project", "source", "name", reward)
    converter.side_effect = ValueError("invalid")
    for _ in range(2):
        with pytest.raises(ValueError):
            validator.check("project", "invalid", "name", reward)
    assert converter.call_count == 6


async def test_iteration_lookup_and_baseline_task_scope(read_session, monkeypatch):
    adapter, session, host, scope = read_session
    remote = Mock(return_value=('{"status":"succeeded"}', {}))
    monkeypatch.setattr(host, "sdk_read", remote)

    async def call(**args):
        return await adapter._runner_request(
            session, "tool.execute", {"tool_name": "sdk_query", "arguments": args}
        )

    for operation in ("list_tasks_by_out_id", "list_jobs"):
        invalid = await call(operation=operation, out_id=None)
        assert invalid["details"]["error_code"] == "ValidationError"
        assert "original signed out_id" in invalid["content"][0]["text"]
    scope.assert_not_awaited()
    scope.side_effect = PermissionError("private-scope-detail")
    unavailable = await call(operation="iteration_baseline")
    assert unavailable["details"]["error_code"] == "PermissionError"
    assert "active Project" in unavailable["content"][0]["text"]
    assert "private-scope-detail" not in str(unavailable)
    scope.side_effect = None
    scope.return_value = {"approved": False}
    response = await call(operation="iteration_baseline")
    assert json.loads(response["content"][0]["text"]) == {"approved": False}
    assert (await call(operation="iteration_baseline", task_id="1"))["is_error"]
    scope.return_value = {
        "cluster": session.context.x_cluster,
        "baseline_task_id": "3497",
        "executions": [],
    }
    unbound = await call(operation="get_task", task_id="3565")
    assert unbound["is_error"] and unbound["details"]["error_code"] == "PermissionError"
    assert "not bound" in unbound["content"][0]["text"]
    assert (await call(operation="inspect_workflow_task", task_id="3497"))["is_error"]
    remote.assert_not_called()
    assert not (await call(operation="get_task", task_id="3497"))["is_error"]
    remote.assert_called_once()
    remote.reset_mock()
    scope.return_value["workflow_callback"] = {"task_id": "3853", "status": "succeeded"}
    assert (await call(operation="inspect_workflow_task", task_id="3854"))["is_error"]
    remote.assert_not_called()
    assert not (await call(operation="inspect_workflow_task", task_id="3853"))[
        "is_error"
    ]
    remote.assert_called_once()


def test_gpu_and_eval_access_probes_overlap():
    from threading import Barrier

    from pyromind_common.platform.evaluation_jobs import check_evaluation_routes

    barrier = Barrier(2, timeout=3)

    def gpu(**kwargs):
        barrier.wait()
        return [SimpleNamespace(display_name="H20")]

    def jobs(**kwargs):
        barrier.wait()
        return {"items": []}

    client = Mock()
    client.get_gpu_info.side_effect = gpu
    client.evaluations.list_jobs.side_effect = jobs
    result = check_evaluation_routes(client)
    assert result["gpu"] == ["H20"]
    assert result["jobs"] == {"reachable": True}


async def test_validation_gpu_hints_are_opt_in_and_never_replace_validation(
    sdk_session, monkeypatch
):
    adapter, session, host = sdk_session
    session.config.update(
        profile_id="echomind",
        tool_allowlist=["terminal", "validate_workflow_dsl", "get_available_gpu"],
    )
    session.context = replace(session.context, profile_id="echomind")
    monkeypatch.setattr(adapter, "_workspace", AsyncMock(return_value=None))
    probe = AsyncMock(return_value={"gpu": ["H20"]})
    monkeypatch.setattr(adapter, "_cluster_preflight", probe)

    async def validate(name, arguments, *args, **kwargs):
        assert name == "validate_workflow_dsl" and arguments == {"dsl": "wf()"}
        return {
            "details": {
                "valid": True,
                "validated_workflow_path": "original",
                "timings_ms": {},
            },
            "content": [],
            "is_error": False,
        }

    validate_call = AsyncMock(side_effect=validate)
    monkeypatch.setattr(host, "execute", validate_call)

    async def call(**fields):
        return await adapter._runner_request(
            session,
            "tool.execute",
            {
                "tool_name": "validate_workflow_dsl",
                "arguments": {"dsl": "wf()", **fields},
            },
        )

    assert "gpu_hints" not in (await call())["details"]
    probe.assert_not_awaited()
    result = await call(include_gpu_products=True)
    assert result["details"]["gpu_hints"]["gpu"] == ["H20"]
    assert result["details"]["validated_workflow_path"] == "original"
    assert validate_call.await_count == 2
    probe.assert_awaited_once_with(
        session, {"purpose": "workflow", "wait_for_available": False}
    )
    session.config["tool_allowlist"].remove("get_available_gpu")
    with pytest.raises(PermissionError):
        await call(include_gpu_products=True)
    assert validate_call.await_count == 2


@pytest.mark.parametrize(
    "change", ["equivalent", "token", "route", "permission", "task"]
)
async def test_gpu_probe_rechecks_scope_across_refresh(
    monkeypatch, sdk_session, change
):
    adapter, session, _ = sdk_session
    session.config.update(
        profile_id="echomind", tool_allowlist=["terminal", "get_available_gpu"]
    )
    session.context = replace(session.context, profile_id="echomind")
    monkeypatch.setitem(adapter._sessions, session.session_id, session)
    started, release = asyncio.Event(), asyncio.Event()
    client = Mock()
    client.evaluations.cluster = session.context.x_cluster
    client.evaluations.base_url = "https://eval.example/api/v1"
    client.get_gpu_info.return_value = [SimpleNamespace(display_name="NVIDIA-H20")]

    async def acquire(_session):
        started.set()
        await release.wait()
        return nullcontext(client)

    monkeypatch.setattr(adapter, "_cluster_sdk_client", acquire)
    args = {"expected_cluster": "current", "purpose": "workflow"}
    probe = asyncio.create_task(adapter._cluster_preflight(session, args))
    await asyncio.wait_for(started.wait(), timeout=2)
    previous = session.context
    adapter.refresh_execution_context(
        adapter._handle(session),
        replace(
            previous,
            cookie="auth_token=rotated"
            if change == "token"
            else "theme=light; auth_token=request-token",
            x_cluster="cn-east-1" if change == "route" else previous.x_cluster,
        ),
    )
    assert session.context is not previous
    if change == "permission":
        session.config["tool_allowlist"] = ["terminal"]
    if change == "task":
        session.context = replace(session.context, plan_task_id="new-task")
    if change != "equivalent":
        release.set()
        with pytest.raises(PermissionError, match="Changed cluster preflight"):
            await probe
        return

    other = asyncio.create_task(
        adapter._cluster_preflight(
            session, {**args, "expected_cluster": previous.x_cluster}
        )
    )
    await asyncio.sleep(0)
    release.set()
    first, second = await asyncio.gather(probe, other)
    assert first["gpu"] == ["NVIDIA-H20"]
    assert first["cluster"] == previous.x_cluster
    assert second == {**first, "joined": True}
    client.get_gpu_info.assert_called_once()
    client.evaluations.list_jobs.assert_not_called()


async def test_compact_plan_write_checks_merged_content_before_returning(read_session):
    adapter, session, _, _ = read_session
    merged = '{"runtime":{"tasks":{"t":{"business_status":"pending"}}}}'
    patch = AsyncMock(return_value=merged)
    plan, validate = AsyncMock(), AsyncMock()
    adapter.set_project_validators(plan, AsyncMock())
    adapter.set_plan_validation_handler(validate, patch=patch)
    args = {"content": "{}", "task_update": {"task_id": "t"}}
    result = await adapter._runner_request(
        session, "workflow.plan_write.validate", args
    )
    assert result == {"content": merged}
    plan.assert_awaited_once_with(session.session_id, session.context, merged)
    validate.assert_awaited_once_with(session.session_id, merged, session.context)
    validate.side_effect = ValueError("blocked")
    with pytest.raises(ValueError, match="blocked"):
        await adapter._runner_request(session, "workflow.plan_write.validate", args)


async def test_query_recovery_and_batch_context_are_scoped(read_session, monkeypatch):
    adapter, session, host, scope = read_session

    async def query(**args):
        return await adapter._runner_request(
            session, "tool.execute", {"tool_name": "sdk_query", "arguments": args}
        )

    denied = await query(operation="get_task", task_id="wrong")
    assert denied["details"]["failure_stage"] == "unbound_task"
    assert "owned" in str(denied["content"]) and "wrong" not in str(denied)

    malformed = await query(operation="list_tasks_by_out_id", out_id="")
    assert malformed["details"]["failure_stage"] == "invalid_arguments"
    scope.side_effect = ValueError("private out_id")
    failed = await query(operation="list_tasks_by_out_id", out_id="wrong")
    assert failed["details"]["failure_stage"] == "invalid_receipt"
    assert "private" not in str(failed)
    monkeypatch.setenv("PYROMIND_ECHOMIND_TOOL_ROLLOUT", "100")
    invalid = await query(operation="list_tasks_by_out_id", out_id="a" * 32)
    assert "Never pass project_id" in str(invalid)
    assert "studio_task_status" in str(invalid) and "a" * 32 not in str(invalid)
    for operation in ("list_jobs", "list_tasks_by_out_id"):
        job = await query(operation=operation, out_id="echomind-eval-" + "a" * 64)
        assert job["details"]["failure_stage"] == "managed_eval_reference"
        assert "checkpoint_status" in str(job) and "a" * 64 not in str(job)
    scope.side_effect = PermissionError("private")
    refused = await query(operation="list_jobs", out_id="echomind-eval-" + "a" * 64)
    assert refused["details"]["failure_stage"] == "access_denied"
    scope.side_effect = None
    scope.return_value["project_id"] = "project"
    session.config["resource_scope"] = "project"
    store = Mock()
    store.checkpoint_overview.return_value = (
        21,
        [
            {
                "id": "i",
                "step": 250,
                "kind": "checkpoint",
                "updated_at": 123,
                "receipt": {"run_id": 11, "phase": "submitted", "error": "private"},
                "config": {"key": "secret"},
            }
        ],
    )
    monkeypatch.setattr(adapter, "_checkpoint_store", store)
    assert "recorded_checkpoints" not in str(await query(operation="context"))
    store.checkpoint_overview.assert_not_called()
    session.config["tool_allowlist"].append("run_checkpoint_eval")
    assert "recorded_checkpoints" not in str(await query(operation="context"))
    store.checkpoint_overview.assert_not_called()
    scope.return_value["checkpoint_read_allowed"] = True
    result = await query(operation="context")
    data = json.loads(result["content"][0]["text"])
    assert data["checkpoint_attempt_count"] == 21
    assert data["checkpoint_source"] == "recorded"
    assert data["recorded_checkpoints"][0]["run_id"] == 11
    assert data["recorded_checkpoints"][0]["updated_at"] == 123
    assert "private" not in str(result) and "secret" not in str(result)
    store.checkpoint_overview.assert_called_once_with(
        session.context.user_id,
        session.session_id,
        "project",
        session.context.x_cluster,
    )
    store.checkpoint_overview.side_effect = RuntimeError("private")
    result = await query(operation="context")
    data = json.loads(result["content"][0]["text"])
    assert (
        data["project_id"] == "project" and data["checkpoint_source"] == "unavailable"
    )
    assert "private" not in str(result)


async def test_sdk_setup_inflight_shares_only_workspace_and_survives_cancellation(
    sdk_session, monkeypatch
):
    adapter, session, host = sdk_session
    credentials = AsyncMock(side_effect=lambda _: {"PYROMIND_API_KEY": "test-key"})
    monkeypatch.setattr(host, "sdk_environment", credentials)
    provider = AsyncMock(return_value={"PYROMIND_PROJECT_EXECUTIONS": "[]"})
    adapter.set_sdk_context_provider(provider)
    started, release = asyncio.Event(), asyncio.Event()

    async def setup(*args):
        started.set()
        await release.wait()
        return {"PYROMIND_SDK_PYTHON": "/tmp/sdk/bin/python"}

    prepare = AsyncMock(side_effect=setup)
    monkeypatch.setattr(adapter, "_prepare_sdk_workspace", prepare)

    def call():
        return asyncio.create_task(
            adapter._runner_request(session, "platform.sdk_environment", {})
        )

    first = call()
    await asyncio.wait_for(started.wait(), 2)
    second, third = call(), call()
    await asyncio.sleep(0)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    release.set()
    a, b = await asyncio.gather(second, third)
    assert a == b and a is not b
    assert (
        prepare.await_count == 1
        and provider.await_count == 2
        and credentials.await_count == 3
    )
    await call()
    assert prepare.await_count == 2 and provider.await_count == 3


async def test_sdk_setup_rejects_rotation_before_return(sdk_session, monkeypatch):
    adapter, session, host = sdk_session
    monkeypatch.setattr(
        host,
        "sdk_environment",
        AsyncMock(return_value={"PYROMIND_API_KEY": "test-key"}),
    )

    async def change(*args):
        session.context = replace(session.context, cookie="auth_token=changed")
        return {}

    monkeypatch.setattr(adapter, "_prepare_sdk_workspace", change)
    with pytest.raises(PermissionError, match="identity changed"):
        await adapter._runner_request(session, "platform.sdk_environment", {})


def test_checkpoint_overview_bounds_and_isolates_receipts(tmp_path):
    ledger = CheckpointEvaluations(tmp_path)
    for step in range(20):
        ledger.register(
            owner="user",
            conversation="c",
            project="p",
            route="r",
            training_run="train",
            node="node",
            checkpoint=str(step),
            step=step,
            kind="checkpoint",
            attempt=1,
            config={"private": "x"},
        )
    count, rows = ledger.checkpoint_overview("user", "c", "p", "r")
    assert count == 20
    assert [row["step"] for row in rows] == list(range(4, 20))
    assert all("config" not in row for row in rows)
    assert ledger.checkpoint_overview("other", "c", "p", "r") == (0, [])


def test_managed_checkpoint_hint_is_specific_to_invalid_train_graph():
    from harness_adapter.pi_adapter.business_tool_host import _managed_checkpoint_hint

    config = {"model_path": "org/model"}
    graph = {
        "nodes": [
            {
                "id": "m",
                "data": {"nodeType": "ModelConfigBuilderNode", "config": config},
            },
            {
                "id": "t",
                "data": {
                    "nodeType": "ModelTrainSFTNode",
                    "config": {
                        "output_path": "/workspace/output",
                        "lora_config": {"rank": 8},
                    },
                },
            },
        ],
        "edges": [{"source": "m", "target": "t", "targetHandle": "model_config"}],
    }
    details = {"raw_response": {"data": {"workflow": graph}}}
    assert "ModelConfigBuilderNode.model_path" in (
        _managed_checkpoint_hint(details) or ""
    )
    config["model_path"] = "/workspace/model"
    assert _managed_checkpoint_hint(details) is None
    assert _managed_checkpoint_hint({}) is None


@pytest.mark.parametrize(
    ("reason", "kind"),
    [
        ("Reference ID mismatch: 0 missing, 225 unexpected", "reference_id_mismatch"),
        ("expected str, bytes or os.PathLike object, not dict", "path_received_dict"),
    ],
)
def test_failure_hints_do_not_expose_logs(reason, kind):
    from harness_adapter.pi_adapter.focused_reads import failure_summary

    row = {"status": "failed", "receipt": {"error": "private " + reason}}
    assert failure_summary(row) == {"failure_kind": kind}
    assert failure_summary({**row, "status": "submitted"}) == {}


@pytest.mark.parametrize(
    ("error", "issue"),
    [
        (
            "Define load_references with 1 positional arguments",
            "load_references_signature",
        ),
        ("ValueError: Use run_scorer for the probe", "scorer_cli_not_invoked"),
        (
            "Host parser rejected a verified numbered xyxy box",
            "prediction_parser_mismatch",
        ),
        ("unclassified", None),
    ],
)
def test_preflight_inspection_exposes_only_bounded_repair_evidence(error, issue):
    from harness_adapter.pi_adapter.focused_reads import failure_summary

    receipt = {
        "failure_category": "script_preflight",
        "reason": "script_validation_failed",
        "error": error + " /private/secret.txt",
        "validation_failures": 4,
        "repair_round": 3,
    }
    row = {"status": "failed", "receipt": receipt}
    assert failure_summary(row) == {
        "failure_category": "script_preflight",
        "failure_kind": "script_validation_failed",
        "validation_failures": 4,
        "repair_round": 3,
        **({"validation_issue": issue} if issue else {}),
    }
    receipt.update(
        reason="preflight_input_invalid",
        validation_failures=True,
        repair_round=-1,
        error=None,
    )
    assert failure_summary(row) == {
        "failure_category": "script_preflight",
        "failure_kind": "preflight_input_invalid",
    }
    assert failure_summary({**row, "status": "waiting"}) == {}


async def test_standard_watch_inspect_routes_to_single_script_repair(
    eval_session, watched_checkpoint, monkeypatch
):
    adapter, session, ledger, exchange = eval_session
    watch, _, attempt = watched_checkpoint
    failure = {
        "phase": "failed",
        "run_id": 695,
        "task_status": "Failed",
        "error": "Malformed GT answer: invalid_line",
        "script_sha256": "a" * 64,
    }
    ledger.record(attempt, failure)
    inspect = {"operation": "inspect", "run_id": 695}
    receipt = await adapter._checkpoint_eval(session, inspect)
    assert receipt["retry_request"] == {"operation": "retry", "attempt_id": attempt}
    with pytest.raises(ValueError, match="operation='retry'"):
        await adapter._checkpoint_eval(
            session,
            {"operation": "retry_failed", "training_run": watch["training_run"]},
        )
    exchange.assert_not_awaited()
    work = Mock()
    work.read.return_value = {}
    work.restore_script.return_value = False
    work.repair_source.return_value = "# original scorer"
    work.storage.read.return_value = b'{"id":"a","question":"Q"}\n'
    monkeypatch.setattr(adapter, "_checkpoint_evaluation_work", Mock(return_value=work))
    monkeypatch.setattr(
        adapter, "_cluster_sdk_client", AsyncMock(return_value=nullcontext())
    )
    monkeypatch.setattr(
        "harness_adapter.pi_adapter.adapter.prepare_full_checkpoint_for_inference",
        Mock(),
    )
    runner = AsyncMock(return_value={"phase": "waiting_submission"})
    monkeypatch.setattr(adapter, "_stage_runner", runner)
    await adapter._checkpoint_eval(session, receipt["retry_request"])
    work.repair_source.assert_called_once_with(failure["script_sha256"])
    assert runner.await_args is not None
    evidence = runner.await_args.args[2]
    assert evidence["previous_script"] == "# original scorer"
    assert evidence["previous_failure"] == failure["error"]
    assert evidence["sample_data"] == watch["config"]["sample_data"]
    assert evidence["attempt"] == 2
    assert "retry_request" not in await adapter._checkpoint_eval(session, inspect)
    with pytest.raises(ValueError, match="newer checkpoint"):
        await adapter._checkpoint_eval(session, receipt["retry_request"])
    runner.assert_awaited_once()
    work.submit.assert_not_called()


async def test_model_context_supports_older_revision_only_clients(read_session):
    adapter, session, _, _ = read_session
    session.config["tool_allowlist"].append("set_preparation_plan")
    data = {"revision": 3, "training_init": {"status": "unverified"}}
    adapter.set_preparation_handler(AsyncMock(), AsyncMock(return_value=data))
    query = {"include_training_init": True}
    assert await adapter._runner_request(session, "preparation.version", query) == data
    assert await adapter._runner_request(session, "preparation.version", {}) == 3
    adapter.set_preparation_handler(AsyncMock(), AsyncMock(return_value=4))
    assert await adapter._runner_request(session, "preparation.version", query) == 4


def test_prepare_catalog_defers_checkpoint_tools_until_execution(
    read_session, monkeypatch
):
    adapter, session, _, _ = read_session
    monkeypatch.setenv("PYROMIND_ECHOMIND_TOOL_ROLLOUT", "100")
    adapter.set_preparation_handler(AsyncMock(), AsyncMock())
    grants = session.config["tool_allowlist"]
    grants.extend(["set_preparation_plan", "run_checkpoint_eval"])

    def catalog():
        return {spec["name"]: spec for spec in adapter._tool_specs(session)}

    prepare = catalog()
    assert "set_preparation_plan" in prepare and "plan_validate" in prepare
    assert "wait for verified Init" in prepare["set_preparation_plan"]["description"]
    assert "training_init" in prepare["sdk_query"]["description"]
    for name in ("set_preparation_plan", "plan_validate"):
        assert "start_execution" not in prepare[name]["input_schema"]["properties"]
        assert "start_execution" not in prepare[name]["description"]
    assert not {"run_checkpoint_eval", "eval_inspect"} & prepare.keys()
    fields = prepare["sdk_query"]["input_schema"]["properties"]
    assert "task_id" not in fields
    assert "get_node_info" in fields["query"]["description"]
    assert set(fields["operation"]["enum"]) == {
        "context",
        "get_node_info",
        "list_tasks_by_out_id",
        "list_jobs",
    }
    grants.remove("set_preparation_plan")
    execute = catalog()
    assert {"run_checkpoint_eval", "eval_inspect"} <= execute.keys()
    assert (
        "checkpoint_status"
        in execute["sdk_query"]["input_schema"]["properties"]["operation"]["enum"]
    )


@pytest.mark.parametrize(
    "change",
    ["command", "revision", "key", "success", "callback", "other_run", "missing"],
)
async def test_plan_repair_is_single_use_and_never_inherits_approvals(
    read_session, monkeypatch, change
):
    from pyromind_runtime.domain.preparation import PlanCorrectionRequired

    adapter, session, _, _ = read_session
    monkeypatch.setenv("PYROMIND_ECHOMIND_TOOL_ROLLOUT", "100")
    session.config["tool_allowlist"].append("set_preparation_plan")
    save = AsyncMock(
        side_effect=[
            PlanCorrectionRequired("invalid", missing_method=change == "missing"),
            {"phase": "review"},
        ]
    )
    adapter.set_preparation_handler(save, AsyncMock())

    origin = None if change in {"callback", "other_run"} else "cmd"
    if origin is None:
        session.files.save_inflight({"run_id": "r1"})

    async def call(arguments, command=origin, version=1):
        return await adapter._runner_request(
            session,
            "tool.execute",
            {
                "tool_name": "set_preparation_plan",
                "origin_command_id": command,
                "preparation_revision": version,
                "arguments": arguments,
            },
        )

    with pytest.raises(ValueError, match="repair_id=") as error:
        await call(
            {
                "plan": {"goal": "keep", "stages": [1]},
                "start_execution": True,
                "reward_approval_id": "old",
                "entry_task_id": "old",
            }
        )
    key = str(error.value).split("=", 1)[1].split(".")[0]
    patch = {"repair_id": key, "plan": {"stages": [2]}, "entry_task_id": "new"}
    if change == "other_run":
        session.files.save_inflight({"run_id": "r2"})
    if change == "missing":
        for _ in range(2):
            with pytest.raises(ValueError, match=f"repair_id={key}.*training_method"):
                await call({**patch, "plan": {}})
        assert save.await_count == 1
        await call({**patch, "plan": {}, "training_method": "sft"})
        assert save.await_count == 2
        assert save.await_args is not None
        assert save.await_args.args[2] == {
            "plan": {"goal": "keep", "stages": [1]},
            "entry_task_id": "new",
            "training_method": "sft",
        }
    elif change in {"success", "callback"}:
        await call(patch)
        assert save.await_args is not None
        assert save.await_args.args[2] == {
            "plan": {"goal": "keep", "stages": [2]},
            "entry_task_id": "new",
        }
    else:
        with pytest.raises(ValueError, match="expired"):
            await call(
                {**patch, "repair_id": "other" if change == "key" else key},
                "other" if change == "command" else origin,
                2 if change == "revision" else 1,
            )
        assert save.await_count == 1
    with pytest.raises(ValueError, match="expired"):
        await call(patch)


@pytest.mark.parametrize("state", ["queued", "preparing", "needs_input"])
async def test_focused_status_distinguishes_an_unbound_plan_attempt(
    read_session, monkeypatch, state
):
    adapter, session, host, scope = read_session
    monkeypatch.setenv("PYROMIND_ECHOMIND_TOOL_ROLLOUT", "100")
    read = Mock()
    monkeypatch.setattr(host, "sdk_read", read)
    row = {
        "task_id": "rl",
        "attempt": 2,
        "state": state,
        "platform_task_ids": [],
    }
    scope.return_value["executions"] = [row]

    async def query():
        return await adapter._runner_request(
            session,
            "tool.execute",
            {"tool_name": "studio_task_status", "arguments": {"plan_task_id": "rl"}},
        )

    answer = await query()
    assert not answer["is_error"]
    payload = answer["details"]
    assert payload["source"] == "plan" and payload["status"] == "no_binding"
    assert payload["data"] == {"plan_task_id": "rl", "state": state, "attempt": 2}
    assert "Submission is unknown" in payload["next_action"]
    for bad in [[row, row], [{**row, "state": "succeeded"}], [{**row, "attempt": 0}]]:
        scope.return_value["executions"] = bad
        assert (await query())["details"]["code"] == "unbound_task"
    read.assert_not_called()


async def test_focused_task_resolution_and_shadow(read_session, monkeypatch, caplog):
    adapter, session, host, scope = read_session
    monkeypatch.setenv("PYROMIND_ECHOMIND_TOOL_ROLLOUT", "100")
    read = Mock(return_value=('{"task_id":"owned","status":"Running"}', {}))
    monkeypatch.setattr(host, "sdk_read", read)

    async def call(**args):
        return await adapter._runner_request(
            session,
            "tool.execute",
            {"tool_name": "studio_task_status", "arguments": args},
        )

    specs = {s["name"]: s["input_schema"] for s in adapter._tool_specs(session)}
    assert "studio_task_status" in specs
    assert "get_task" not in specs["sdk_query"]["properties"]["operation"]["enum"]
    fields = specs["sdk_query"]["properties"]
    assert "get_node_info only" in fields["names"]["description"]
    assert "Optional with query" in fields["names"]["description"]
    assert "operation=context" in fields["names"]["description"]
    assert "Add names for schemas" in fields["query"]["description"]
    assert "signed receipt" in fields["out_id"]["description"]
    invalid = await adapter._runner_request(
        session,
        "tool.execute",
        {
            "tool_name": "sdk_query",
            "arguments": {"operation": "context", "names": ["DeepPCB"]},
        },
    )
    assert invalid["is_error"] and "only operation" in str(invalid)
    read.assert_not_called()
    field = specs["studio_task_status"]["properties"]["plan_task_id"]
    assert "selection" in field["description"]
    assert "checkpoint_status" in field["description"]
    missing = await call(plan_task_id="missing")
    assert missing["is_error"] and missing["details"]["code"] == "unbound_task"
    assert "checkpoint_status" in str(missing) and "Never resubmit" in str(missing)
    assert (await call(studio_task_id="foreign"))["details"]["retryable"] is False
    assert (await call(plan_task_id="train", studio_task_id="owned"))["is_error"]
    scope.return_value["evaluation_callback"] = {
        "task_id": "3848",
        "status": "succeeded",
        "error_summary": "private",
    }
    callback = await call(studio_task_id="3848")
    assert callback["details"]["source"] == "studio_callback"
    assert callback["details"]["status"] == "succeeded"
    assert "private" not in str(callback)
    assert (await call(studio_task_id="3849"))["is_error"]
    read.assert_not_called()
    scope.return_value["executions"][0]["platform_task_ids"].append("new")
    ambiguous = await call(plan_task_id="train")
    assert ambiguous["details"]["data"]["candidates"] == ["owned", "new"]
    read.assert_not_called()
    scope.return_value["executions"][0]["platform_task_ids"].pop()
    scope.reset_mock()
    task = await call(plan_task_id="train")
    assert task["details"]["status"] == "Running"
    assert task["details"]["data"]["binding"] == "plan_task_id"
    scope.assert_awaited_once()
    read.assert_called_once()
    with pytest.raises(PermissionError):
        await adapter._runner_request(
            session,
            "tool.execute",
            {
                "tool_name": "studio_task_status",
                "origin": {"type": "subagent"},
                "arguments": {"studio_task_id": "owned"},
            },
        )
    for group in ["0", "shadow", "bad"]:
        monkeypatch.setenv("PYROMIND_ECHOMIND_TOOL_ROLLOUT", group)
        assert "studio_task_status" not in {
            s["name"] for s in adapter._tool_specs(session)
        }
        with pytest.raises(PermissionError):
            await call(studio_task_id="owned")
    monkeypatch.setenv("PYROMIND_ECHOMIND_TOOL_ROLLOUT", "shadow")
    with caplog.at_level("INFO"):
        response = await adapter._sdk_read(
            session, "sdk_query", {"operation": "get_task", "task_id": "owned"}
        )
    assert (
        not response["is_error"]
        and "shadow studio_task_status match=True" in caplog.text
    )
    assert read.call_count == 2


async def test_inspect_offers_retry_only_for_unsubmitted_preflight_mismatch(
    eval_session, watched_checkpoint, monkeypatch
):
    from pyromind_common.platform.evaluation_jobs import can_repair_evaluation

    adapter, session, ledger, exchange = eval_session
    _, _, attempt = watched_checkpoint
    monkeypatch.setenv("PYROMIND_ECHOMIND_TOOL_ROLLOUT", "100")
    receipt = {
        "phase": "failed",
        "failure_category": "script_binding",
        "error": "Scorer differs from the preflight version",
    }
    ledger.record(attempt, receipt)
    result = await adapter._runner_request(
        session,
        "tool.execute",
        {"tool_name": "eval_inspect", "arguments": {"attempt_id": attempt}},
    )
    data = result["details"]["data"]
    assert data["failure_kind"] == "preflight_version_mismatch"
    assert data["retry_request"] == {"operation": "retry", "attempt_id": attempt}
    for extra in (
        {"job_id": 11},
        {"run_id": 12},
        {"live": True},
        {"error": "other"},
        {"workflow_id": "w"},
        {"out_id": "o"},
        {"canceled": True},
        {"scoring_proof": {"run_id": 12}},
    ):
        assert not can_repair_evaluation(
            {
                "kind": "checkpoint",
                "status": "failed",
                "receipt": {**receipt, **extra},
            }
        )
    exchange.assert_not_awaited()


@pytest.mark.parametrize("legacy", [True, False])
@pytest.mark.parametrize("category", ["script_binding", "script_preflight"])
async def test_preflight_retry_denied_if_receipt_survives(
    eval_session, watched_checkpoint, monkeypatch, legacy, category
):
    from pyromind_common.platform.evaluation_jobs import (
        PREFLIGHT_VERSION_MISMATCH,
        CheckpointEvalRequest,
    )

    adapter, session, ledger, exchange = eval_session
    watch, _, attempt = watched_checkpoint
    scope = [watch[k] for k in ("owner", "conversation", "project", "route")]
    monkeypatch.setenv("PYROMIND_ECHOMIND_TOOL_ROLLOUT", "100")
    ledger.record(
        attempt,
        {
            "phase": "failed",
            "failure_category": category,
            "reason": "script_validation_failed",
            "error": PREFLIGHT_VERSION_MISMATCH
            if category == "script_binding"
            else "bad scorer",
        },
    )
    [row] = ledger.attempts(*scope)
    original = CheckpointEvalRequest.model_validate(
        {
            **row["config"],
            "expected_cluster": None if legacy else watch["route"],
        }
    )
    work = adapter._checkpoint_evaluation_work(
        session, original, watch["project"], watch["route"]
    )
    work.receipt.write_text('{"phase": "creating_run", "job_id": 345}')
    inspection = await adapter._runner_request(
        session,
        "tool.execute",
        {"tool_name": "eval_inspect", "arguments": {"attempt_id": attempt}},
    )
    assert "retry_request" not in inspection["details"]["data"]
    with pytest.raises(ValueError, match="Retry requires"):
        await adapter._checkpoint_eval(
            session, {"operation": "retry", "attempt_id": attempt}
        )
    monkeypatch.setattr(
        adapter, "_cluster_sdk_client", AsyncMock(return_value=nullcontext())
    )
    with pytest.raises(ValueError, match="prior submission"):
        await adapter._checkpoint_eval(
            session, {**row["config"], "operation": "submit", "attempt": 2}
        )
    assert ledger.attempts(*scope) == [row]
    exchange.assert_not_awaited()


async def test_eval_inspect_projects_receipt_without_waking_monitor(
    eval_session, watched_checkpoint, monkeypatch
):
    adapter, session, ledger, exchange = eval_session
    watch, _, attempt = watched_checkpoint
    monkeypatch.setenv("PYROMIND_ECHOMIND_TOOL_ROLLOUT", "100")
    monitor = Mock()
    monkeypatch.setattr(adapter, "_schedule_evaluations", monitor)
    ledger.record(
        attempt,
        {
            "phase": "failed",
            "run_id": 49,
            "task_status": "Failed",
            "error": "FileNotFoundError: Required file not found: /private media",
        },
    )
    args = (session.context.user_id, session.session_id, "test-project", watch["route"])
    before = ledger.attempts(*args)
    specs = {s["name"]: s["input_schema"] for s in adapter._tool_specs(session)}
    assert "operation" not in specs["eval_inspect"]["properties"]
    assert (
        "inspect" not in specs["run_checkpoint_eval"]["properties"]["operation"]["enum"]
    )

    async def call(**kwargs):
        return await adapter._runner_request(
            session, "tool.execute", {"tool_name": "eval_inspect", "arguments": kwargs}
        )

    for invalid in [
        {},
        {"attempt_id": "bad"},
        {"run_id": 49, "attempt_id": attempt},
        {"run_id": True},
        {"run_id": 49, "operation": "retry"},
        {"run_id": 49, "expected_cluster": "foreign"},
        {"run_id": 50},
    ]:
        assert (await call(**invalid))["is_error"]
    for query in [{"run_id": 49}, {"attempt_id": attempt}]:
        result = await call(**query)
        assert result["details"]["status"] == "failed"
        assert result["details"]["data"]["retry_request"] == {
            "operation": "retry",
            "attempt_id": attempt,
        }
        assert "private media" not in str(result)
        assert result["details"]["data"]["failure_kind"] == "required_file_missing"
    assert before == ledger.attempts(*args)
    exchange.assert_not_awaited()
    monitor.assert_not_called()


@pytest.mark.parametrize("nested", [False, True])
async def test_checkpoint_scores_are_verified_bounded_and_read_only(
    read_session, monkeypatch, nested
):
    adapter, session, host, _ = read_session
    monkeypatch.setenv("PYROMIND_ECHOMIND_TOOL_ROLLOUT", "100")
    session.config["tool_allowlist"].append("run_checkpoint_eval")
    ledger = MagicMock()
    binding = {"step": 396, "training_run": "sft", "checkpoint": "/private/396"}
    scores = {
        "box_f1_iou50": 0.78,
        "invalid_output_count": 9,
        "format_failure_count": 4,
        "parse_failures": 4,
        "fully_unparseable": 2,
        "num_inference_failures": 0,
        "fp": 0,
        "tp": True,
        "recall": float("inf"),
        "precision": "sensitive",
        "private": 42,
        "fn": 10**100,
    }
    receipt = {
        "phase": "report_ready",
        "run_id": 736,
        "scoring_verified": True,
        "verified_execution": {
            **binding,
            "run_id": 736,
            "stage": "select",
            "model_path": "model",
        },
        "aggregate_metrics": {
            "num_samples": 225,
            **({"metrics": scores} if nested else scores),
        },
    }
    row = {
        "kind": "checkpoint",
        "id": "a" * 32,
        "attempt": 1,
        "status": "completed",
        "receipt": receipt,
        "node": "select",
        **binding,
        "config": {**binding, "node_id": "select", "model_path": "model"},
    }
    ledger.attempts.return_value = [row]
    monkeypatch.setattr(adapter, "_checkpoint_store", ledger)
    monkeypatch.setattr(
        host, "sdk_environment", AsyncMock(side_effect=AssertionError())
    )

    async def read(name, args):
        result = await adapter._runner_request(
            session, "tool.execute", {"tool_name": name, "arguments": args}
        )
        assert "sensitive" not in str(result) and "private" not in str(result)
        return json.loads(result["content"][0]["text"])

    expected = {
        "num_samples": 225,
        "box_f1_iou50": 0.78,
        "fp": 0,
        "invalid_output_count": 9,
        "format_failure_count": 4,
        "parse_failures": 4,
        "fully_unparseable": 2,
        "num_inference_failures": 0,
    }
    report = await read("eval_inspect", {"run_id": 736})
    assert report["data"]["verified_metrics"] == expected
    assert "saved Init predictions" not in str(report)
    receipt["preflight"] = {"references_sha256": "confidential-proof"}
    managed = await read("eval_inspect", {"run_id": 736})
    assert "saved Init predictions" in managed["next_action"]
    assert "confidential-proof" not in str(managed)
    peer = dict(
        row,
        id="new",
        step=528,
        attempt=2,
        status="running",
        receipt={"run_id": 737, "task_id": 4077, "reason": "private"},
    )
    ledger.attempts.return_value = [
        row,
        dict(peer, id="old", attempt=1, status="failed", receipt={"run_id": 712}),
        dict(peer, node="other", step=90, receipt={"run_id": 900}),
        dict(peer, training_run="other", step=91, receipt={"run_id": 901}),
        peer,
    ]
    assert (await read("eval_inspect", {"run_id": 736}))["data"]["related_steps"] == [
        {"step": 528, "attempt": 2, "status": "running", "run_id": 737, "task_id": 4077}
    ]
    ledger.attempts.return_value = [row]
    summary = await read("sdk_query", {"operation": "checkpoint_status"})
    assert summary["attempts"][0]["verified_metrics"] == expected
    receipt.update(
        worker_timings_ms={
            "inference": 1490,
            "scoring": 0,
            "total": True,
            "raw": "private",
        },
        envelope_timings_ms={
            "submit_to_worker": 238953,
            "worker_end_to_completion_observed": -1,
        },
        platform_timings_ms={"task": "secret", "finish_to_observed": 7562},
    )
    timed = (await read("sdk_query", {"operation": "checkpoint_status"}))["attempts"][0]
    assert timed["worker_timings_ms"] == {"inference": 1490, "scoring": 0}
    assert timed["envelope_timings_ms"] == {"submit_to_worker": 238953}
    assert timed["platform_timings_ms"] == {"finish_to_observed": 7562}
    assert "predictions_path" not in report["data"]
    path = "/workspace/evaluations/output/runs/736/predictions.jsonl"
    receipt["predictions_path"] = path
    assert (await read("eval_inspect", {"run_id": 736}))["data"][
        "predictions_path"
    ] == path
    checkpoints = await read("sdk_query", {"operation": "checkpoint_status"})
    assert checkpoints["attempts"][0]["predictions_path"] == path
    for invalid in (
        path.replace("736", "123"),
        path + "?sensitive",
        "/private/answers.jsonl",
    ):
        row["receipt"] = {**receipt, "predictions_path": invalid}
        assert (
            "predictions_path"
            not in (await read("eval_inspect", {"run_id": 736}))["data"]
        )
    for change in (
        {"scoring_verified": False},
        {"phase": "submitted"},
        {"result_validation_failed": True},
        {"verified_execution": {**receipt["verified_execution"], "step": 132}},
    ):
        row["receipt"] = {**receipt, **change}
        data = (await read("eval_inspect", {"run_id": 736}))["data"]
        assert "verified_metrics" not in data and "predictions_path" not in data
        assert "worker_timings_ms" not in data
    ledger.record.assert_not_called()


async def test_frozen_read_pages_are_bounded_and_scoped(read_session, monkeypatch):
    adapter, session, _, _ = read_session
    monkeypatch.setenv("PYROMIND_ECHOMIND_TOOL_ROLLOUT", "100")
    content = '文件\n"\\\t' * 1000
    version = AsyncMock(return_value={"artifact_id": "frozen", "text": content})
    adapter.set_version_handler(version)

    async def call(**kwargs):
        return await adapter._runner_request(
            session,
            "tool.execute",
            {
                "tool_name": "artifact_read",
                "arguments": {"artifact_id": "frozen", **kwargs},
                "tool_call_id": "read-1",
            },
        )

    with pytest.raises(PermissionError):
        await call()
    session.config["tool_allowlist"].append("product_versions")
    assert (await call(action="save"))["is_error"]
    version.assert_not_awaited()
    cursor = 0
    parts = []
    while cursor is not None:
        result = await call(cursor=cursor, limit=4096)
        assert len(result["content"][0]["text"]) <= 4096
        page = result["details"]["data"]
        assert page["cursor"] == cursor
        parts.append(page["text"])
        cursor = page["next_cursor"]
    assert "".join(parts) == content
    assert all(
        c.args[0] == session.session_id
        and c.args[1].action == "read"
        and c.args[3] == session.context
        for c in version.await_args_list
    )
    version.side_effect = PermissionError("private")
    error = await call()
    assert error["is_error"] and "private" not in str(error)


async def test_focused_inspection_only_recommends_latest_frozen_step(
    eval_session, monkeypatch
):
    adapter, session, ledger, exchange = eval_session
    monkeypatch.setenv("PYROMIND_ECHOMIND_TOOL_ROLLOUT", "100")
    config = {
        "frozen_reward": {"approval_id": "approved"},
        "node_id": "eval",
        "managed": True,
    }
    watch = {
        "directory": "/m",
        "training_run": "train",
        "project": "test-project",
        "config": config,
    }
    failed = {
        "training_run": "train",
        "node": "eval",
        "status": "failed",
        "id": "a" * 32,
        "kind": "checkpoint",
        "attempt": 1,
        "checkpoint": "/m/checkpoint-10",
        "step": 10,
        "config": config,
        "receipt": {"phase": "failed", "run_id": 695, "task_status": "Failed"},
    }
    rows = [failed]
    monkeypatch.setattr(ledger, "watches", Mock(return_value=[watch]))
    monkeypatch.setattr(ledger, "attempts", Mock(return_value=rows))

    async def inspect():
        result = await adapter._runner_request(
            session,
            "tool.execute",
            {"tool_name": "eval_inspect", "arguments": {"run_id": 695}},
        )
        return result["details"]["data"].get("retry_request")

    assert await inspect() == {
        "operation": "retry_failed",
        "training_run": "train",
        "step": 10,
    }
    rows.append(
        {**failed, "id": "b" * 32, "attempt": 2, "receipt": {}, "status": "waiting"}
    )
    assert await inspect() is None
    exchange.assert_not_awaited()


async def test_focused_plan_check_is_read_only_and_requires_main(
    read_session, monkeypatch
):
    adapter, session, _, _ = read_session
    monkeypatch.setenv("PYROMIND_ECHOMIND_TOOL_ROLLOUT", "100")
    session.config["tool_allowlist"].append("set_iteration_plan")
    check = AsyncMock(return_value={"revision": 3, "issues": []})
    adapter.set_preparation_handler(check, AsyncMock())
    args = {"plan": {"tasks": []}, "start_execution": True}
    params = {
        "tool_name": "plan_validate",
        "arguments": args,
        "preparation_revision": 3,
    }
    result = await adapter._runner_request(session, "tool.execute", params)
    assert result["details"]["status"] == "valid_static"
    check.assert_awaited_once_with(
        session.session_id,
        "plan_validate",
        args,
        replace(session.context, preparation_revision=3),
    )
    with pytest.raises(PermissionError):
        await adapter._runner_request(
            session, "tool.execute", {**params, "origin": {"type": "subagent"}}
        )
    assert check.await_count == 1


async def test_inspect_does_not_wait_for_an_attempt_lease(
    eval_session, watched_checkpoint, monkeypatch
):
    adapter, session, ledger, exchange = eval_session
    _, _, identity = watched_checkpoint
    monkeypatch.setenv("PYROMIND_ECHOMIND_TOOL_ROLLOUT", "100")
    assert ledger.claim_attempt(identity, {})
    async with session.eval_lock, asyncio.timeout(2):
        response = await adapter._runner_request(
            session,
            "tool.execute",
            {"tool_name": "eval_inspect", "arguments": {"attempt_id": identity}},
        )
    assert response["details"]["data"]["attempt_id"] == identity
    assert not response["is_error"]
    exchange.assert_not_awaited()


@pytest.mark.parametrize("mismatch", [False, True])
async def test_training_prepares_one_scorer_before_checkpoint_and_reuses_it(
    eval_session, registered_watch, monkeypatch, mismatch
):
    from harness_adapter.pi_adapter import adapter as pi

    adapter, session, ledger, _ = eval_session
    adapter._terminal_backend = "sandbox"
    watch = registered_watch
    baseline = {
        "dataset_mapping": {"id_field": "id"},
        "task_prompt": "detect",
        "evaluation_config_path": "/init/config.json",
    }
    criteria = {"baseline": baseline}
    adapter._checkpoint_comparison_criteria = AsyncMock(return_value=criteria)
    prepared = {
        "phase": "preflight_ready",
        "script": "prepared",
        "script_sha256": "a" * 64,
        "binding": {
            **baseline,
            "generation": {},
            "dataset_sha256": "b" * 64,
            "expected_sample_ids_sha256": "c" * 64,
            "references_sha256": "d" * 64,
            "ranking_order": ["f1"],
        },
        "ready_at": 1,
        "sample_count": 200,
        "probe_count": 3,
        "cli_count": 1,
        "validation_failures": 0,
    }
    author = AsyncMock(return_value=prepared)
    monkeypatch.setattr(pi, "prepare_checkpoint", author)
    storage = Mock()
    await adapter._warm_checkpoint_preflight(session, ledger, watch, storage)
    await adapter._warm_checkpoint_preflight(session, ledger, watch, storage)
    await asyncio.gather(*session.preflights.values())
    scope = [watch[k] for k in ("owner", "conversation", "project", "route")]
    assert not ledger.attempts(*scope)
    assert ledger.progress(*scope)[0]["status"] == "completed"
    work = Mock()
    work.read.return_value = {}
    work.submit.return_value = {"phase": "submitted", "run_id": 32}
    monkeypatch.setattr(adapter, "_checkpoint_evaluation_work", Mock(return_value=work))
    monkeypatch.setattr(
        adapter, "_cluster_sdk_client", AsyncMock(return_value=nullcontext())
    )
    runner = AsyncMock()
    monkeypatch.setattr(adapter, "_stage_runner", runner)
    request = {
        **watch["config"],
        "operation": "submit",
        "step": 20,
        "checkpoint": "/workspace/checkpoints/checkpoint-20",
        "model_path": "/workspace/checkpoints/checkpoint-20/merged",
    }
    request.pop("managed")
    if mismatch:
        reopen = Mock(return_value=True)
        monkeypatch.setattr(pi, "reopen_unsubmitted_preflight", reopen)
        work.submit.side_effect = [
            pi.InvalidEvaluationScript(pi.PREFLIGHT_VERSION_MISMATCH),
            work.submit.return_value,
        ]
        pending = await adapter._checkpoint_eval(session, request)
        assert pending["reason"] == "preflight_in_progress"
        assert session.eval_wakeup.is_set() and not session.preflights
        reopen.assert_called_once()
        assert len(ledger.attempts(*scope)) == 1
        await adapter._warm_checkpoint_preflight(session, ledger, watch, storage)
        await asyncio.gather(*session.preflights.values())
    result = await adapter._checkpoint_eval(session, request)
    assert result["run_id"] == 32
    assert work.submit.call_args.args[1] == "prepared"
    assert work.submit.call_args.kwargs["preflight"]["sample_count"] == 200
    runner.assert_not_awaited()
    assert author.await_count == 1 + int(mismatch)


@pytest.mark.parametrize("interrupted", [False, True])
async def test_warmup_rejects_and_repairs_before_any_checkpoint_or_gpu_attempt(
    eval_session, registered_watch, monkeypatch, interrupted
):
    from harness_adapter.pi_adapter import checkpoint_preflight as preflight
    from harness_adapter.pi_adapter.sandbox_workspace import RemoteSandboxWorkspace

    adapter, session, ledger, exchange = eval_session
    adapter._terminal_backend = "sandbox"
    watch = registered_watch
    scope = [watch[k] for k in ("owner", "conversation", "project", "route")]
    criteria = {
        "baseline": {
            "dataset_mapping": {"id_field": "id"},
            "task_prompt": "detect",
            "evaluation_config_path": "/init/config.json",
        }
    }
    adapter._checkpoint_comparison_criteria = AsyncMock(return_value=criteria)
    binding = {"expected_sample_count": 6}
    proof = {
        "sample_count": 6,
        "probe_count": 3,
        "cli_count": 0,
        "references_sha256": "a" * 64,
        "ranking_order": ["accuracy"],
    }
    monkeypatch.setattr(preflight, "prepare_protocol", lambda *args: (binding, {}))
    monkeypatch.setattr(preflight, "probe_scorer", Mock(return_value=proof))
    workspace = Mock(spec=RemoteSandboxWorkspace)
    monkeypatch.setattr(adapter, "_workspace", AsyncMock(return_value=workspace))
    storage = Mock()
    repairing = asyncio.Event()
    release = asyncio.Event()
    rounds = []

    async def runner(_id, _role, evidence, _context, validate, _mode, **kwargs):
        rounds.append(evidence.get("repair_round", 0))
        if len(rounds) == 1:
            if interrupted:
                return {"phase": "waiting_submission", "generation_issue": "model_idle"}
            return await validate("submit_checkpoint", {"script_content": "invalid"})
        if interrupted:
            assert evidence["generation_retry"] == 1
            assert "previous_script" not in evidence and "repair_round" not in evidence
        else:
            assert evidence["previous_script"] == "invalid"
            assert "load_references" in evidence["previous_failure"]
        repairing.set()
        await release.wait()
        return await validate(
            "submit_checkpoint",
            {
                "script_content": (
                    "def load_references(samples): return {}\n"
                    "def score_predictions(samples, references, predictions): return {}"
                )
            },
        )

    monkeypatch.setattr(adapter, "_stage_runner", runner)
    await adapter._warm_checkpoint_preflight(session, ledger, watch, storage)
    try:
        await asyncio.wait_for(repairing.wait(), 5)
        # A competing poll must attach to this repair, never start a second one.
        await adapter._warm_checkpoint_preflight(session, ledger, watch, storage)
        (progress,) = ledger.progress(*scope)
        assert progress["phase"] == "preflight"
        assert progress["status"] == "running"
        assert progress["reason"] == (
            "preflight_generation_retry" if interrupted else "preflight_repair_1"
        )
        assert progress["step"] is None
        assert progress["attempt"] == 1
        assert ledger.attempts(*scope) == []
    finally:
        release.set()
    (result,) = await asyncio.gather(*session.preflights.values())
    assert result["phase"] == "preflight_ready"
    if interrupted:
        assert result["generation_retries"] == 1
        assert result["validation_failures"] == 0 and "repair_round" not in result
        assert "generation_pending" not in result
        assert rounds == [0, 0]
    else:
        assert result["repair_round"] == result["validation_failures"] == 1
        assert rounds == [0, 1]
    assert ledger.attempts(*scope) == []
    assert ledger.progress(*scope)[0]["status"] == "completed"
    assert ledger.progress(*scope)[0]["reason"] == (
        "preflight_generation_retried" if interrupted else "preflight_repaired_1"
    )
    assert ledger.progress(*scope)[0]["started_at"] == progress["started_at"]
    exchange.assert_not_awaited()


async def test_active_runs_and_publishers_do_not_limit_new_checkpoint_submissions(
    eval_session, watched_checkpoint, monkeypatch
):
    adapter, session, ledger, _ = eval_session
    watch, evidence, pilot = watched_checkpoint

    def add(step):
        path = f"/workspace/checkpoints/checkpoint-{step}"
        return register_ready(
            ledger,
            watch,
            {**evidence, "step": step, "checkpoint": path, "model_path": path},
            directory=path,
        )[0]

    existing = [pilot, add(20), add(30), add(40), add(50)]
    for run, key in enumerate(existing, start=1):
        receipt = dict(phase="submitted", run_id=run)
        if run < 3:
            receipt.update(
                phase="waiting_report", scoring_verified=True, script_sha256="a" * 64
            )
        ledger.record(key, receipt)
    steps = list(range(60, 140, 10))
    publishing = asyncio.Event()
    ready = asyncio.Event()
    release = asyncio.Event()
    inspections = []
    submissions = []

    async def evaluate(_, args):
        if args["operation"] == "inspect":
            inspections.append(args["attempt_id"])
            if len(inspections) == len(existing):
                publishing.set()
        else:
            submissions.append(args["step"])
            if len(submissions) == len(steps):
                ready.set()
        await release.wait()
        return {}

    monkeypatch.setattr(adapter, "_checkpoint_eval", evaluate)
    monitor = asyncio.create_task(adapter._reconcile_eval_attempts(session, ledger))
    try:
        await asyncio.wait_for(publishing.wait(), 3)
        eligible = [add(step) for step in steps]
        session.eval_wakeup.set()
        await asyncio.wait_for(ready.wait(), 3)
        assert sorted(submissions) == steps
        assert set(inspections) == set(existing)
        assert all(ledger.claim_attempt(key, None) is None for key in eligible)
        assert session.eval_claims == set(existing + eligible)
        scope = [watch[k] for k in ("owner", "conversation", "project", "route")]
        assert all(item["phase"] != "capacity" for item in ledger.progress(*scope))
    finally:
        monitor.cancel()
        with pytest.raises(asyncio.CancelledError):
            await monitor
    assert not session.eval_claims


async def test_verified_pilot_releases_all_waiters_while_report_is_blocked(
    eval_session, watched_checkpoint, monkeypatch
):
    adapter, session, ledger, _ = eval_session
    watch, evidence, pilot = watched_checkpoint
    scope = [watch[k] for k in ("owner", "conversation", "project", "route")]
    ledger.record(pilot, {"phase": "submitted", "run_id": 98})
    steps = [20, 30, 40, 50, 60]
    for step in steps:
        path = f"/workspace/checkpoints/checkpoint-{step}"
        register_ready(
            ledger,
            watch,
            {**evidence, "step": step, "checkpoint": path, "model_path": path},
            directory=path,
        )
    checking, ready, blocked = asyncio.Event(), asyncio.Event(), asyncio.Event()
    submissions = []

    async def evaluate(_, args):
        if args["operation"] == "inspect":
            assert args["attempt_id"] == pilot
            checking.set()
        else:
            submissions.append(args["step"])
            if len(submissions) == len(steps):
                ready.set()
        await blocked.wait()

    monkeypatch.setattr(adapter, "_checkpoint_eval", evaluate)
    monitor = asyncio.create_task(adapter._reconcile_eval_attempts(session, ledger))
    try:
        await asyncio.wait_for(checking.wait(), 3)
        assert not submissions
        assert all(
            row["receipt"]["pilot_attempt_id"] == pilot
            for row in ledger.attempts(*scope)[1:]
        )
        ledger.record(
            pilot,
            dict(
                phase="waiting_report",
                run_id=98,
                scoring_verified=True,
                script_sha256="a" * 64,
            ),
        )
        session.eval_wakeup.set()
        await asyncio.wait_for(ready.wait(), 3)
        assert sorted(submissions) == steps
    finally:
        monitor.cancel()
        with pytest.raises(asyncio.CancelledError):
            await monitor
    assert not session.eval_claims
    assert all(ledger.claim_attempt(row["id"], None) for row in ledger.attempts(*scope))


async def test_cancellation_during_sqlite_claim_cannot_strand_an_eval_attempt(
    eval_session, watched_checkpoint, monkeypatch
):
    from threading import Event

    from harness_adapter.pi_adapter import adapter as pi

    _, _, ledger, _ = eval_session
    _, _, key = watched_checkpoint
    original = ledger.claim_attempt
    acquired = asyncio.Event()
    release = Event()
    loop = asyncio.get_running_loop()

    def slow_claim(*args):
        lease = original(*args)
        assert lease
        loop.call_soon_threadsafe(acquired.set)
        assert release.wait(timeout=5)
        return lease

    monkeypatch.setattr(ledger, "claim_attempt", slow_claim)
    task = asyncio.create_task(pi._claim_eval_attempt(ledger, key, {}))
    try:
        await asyncio.wait_for(acquired.wait(), timeout=3)
        task.cancel()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert original(key, {})


async def test_lora_merge_rewarms_paused_browser_once_without_blocking_scan(
    eval_session, watched_checkpoint, monkeypatch
):
    from harness_adapter.pi_adapter import adapter as pi

    adapter, session, ledger, _ = eval_session
    watch, _, _ = watched_checkpoint
    watch = {**watch, "config": {**watch["config"], "managed": True}}
    adapter._checkpoint_training_task = AsyncMock(return_value=("task", "running"))
    adapter._checkpoint_training_graph = AsyncMock(
        return_value=SimpleNamespace(directory=watch["directory"], kind="lora")
    )
    monkeypatch.setattr(adapter, "_warm_checkpoint_preflight", AsyncMock())
    monkeypatch.setattr(adapter, "_cluster_sdk_client", AsyncMock(return_value=None))
    storage = Mock()
    storage.list.return_value = ["checkpoint-10"]
    started, resume = asyncio.Event(), asyncio.Event()

    async def warm(*args):
        started.set()
        await resume.wait()

    rewarm = AsyncMock(side_effect=warm)
    monkeypatch.setattr(adapter, "_warm_report_template", rewarm)
    producers = {}

    async def scan():
        await adapter._refresh_checkpoint_watch(
            session, ledger, watch, storage, producers
        )

    key = pi.preflight_key(watch, 1)
    session.eval_monitor = asyncio.current_task()
    try:
        for phase in ("failed", "preflight_ready"):
            prepared = asyncio.create_task(AsyncMock(return_value={"phase": phase})())
            session.preflights[key] = prepared
            await prepared
            if phase == "failed":
                await scan()
                assert session.template_warmup is None
        await asyncio.wait_for(scan(), timeout=3)
        await asyncio.wait_for(started.wait(), timeout=3)
        assert session.template_warmup and not session.template_warmup.done()
        await scan()
        resume.set()
        await session.template_warmup
        await scan()
        rewarm.assert_awaited_once_with(session, watch, key)
        storage.list.return_value.append("checkpoint-20")
        await scan()
        await session.template_warmup
        assert rewarm.await_count == 2
        storage.list.return_value.append("checkpoint-30")
        session.validation_retry_at = float("inf")
        await scan()
        assert session.template_warmup.done()
        assert rewarm.await_count == 2
    finally:
        session.eval_monitor = None
        resume.set()
        if session.template_warmup:
            await session.template_warmup


async def test_training_scans_skip_submitted_steps_only_until_final_reconciliation(
    eval_session, watched_checkpoint, monkeypatch
):
    from harness_adapter.pi_adapter import adapter as pi

    adapter, session, ledger, _ = eval_session
    watch, _, first = watched_checkpoint
    watch = {**watch, "config": {**watch["config"], "managed": True}}
    updates = [("task", s) for s in ("running", "running", "running", "succeeded")]
    adapter._checkpoint_training_task = AsyncMock(side_effect=updates)
    adapter._checkpoint_training_graph = AsyncMock(
        return_value=SimpleNamespace(directory=watch["directory"], kind="full")
    )
    monkeypatch.setattr(adapter, "_warm_checkpoint_preflight", AsyncMock())
    monkeypatch.setattr(adapter, "_summarize_checkpoint_watch", AsyncMock())
    storage = Mock()
    storage.list.side_effect = [
        ["checkpoint-10"],
        ["checkpoint-10"],
        ["checkpoint-10", "checkpoint-20"],
        ["checkpoint-10", "checkpoint-20"],
    ]
    refresh = Mock(return_value=[])
    monkeypatch.setattr(pi, "refresh_watch", refresh)
    producers = {}

    async def scan():
        await adapter._refresh_checkpoint_watch(
            session, ledger, watch, storage, producers
        )

    await scan()  # A waiting attempt is not proof of an accepted Run.
    assert refresh.call_args.kwargs["steps"] == {10}
    ledger.record(first, dict(phase="submitted", run_id=1))
    await scan()
    assert refresh.call_count == 1
    session.eval_wakeup.clear()
    await scan()
    assert session.eval_wakeup.is_set()
    assert refresh.call_args.kwargs["steps"] == {20}
    await scan()
    assert refresh.call_args.kwargs["steps"] == {10, 20}
    assert refresh.call_count == 3


async def test_eval_sdk_keeps_claim_and_leaves_default_pool_free_for_callbacks(
    eval_session, monkeypatch
):
    from harness_adapter.pi_adapter import adapter as pi
    from pyromind_runtime.ports.checkpoint_evaluations import current_eval_claim

    _, session, _, _ = eval_session
    loop = asyncio.get_running_loop()
    claim = ("ck", "lease")
    token = current_eval_claim.set(claim)
    monkeypatch.setattr(pi, "with_sdk_auth_retry", lambda _, sdk, op, **kwargs: op(sdk))

    def inspect(_):
        import threading

        caller = threading.current_thread().name
        callback = asyncio.run_coroutine_threadsafe(
            asyncio.to_thread(lambda: threading.current_thread().name), loop
        )
        return current_eval_claim.get(), caller, callback.result(timeout=3)

    try:
        saved, caller, worker = await pi._eval_sdk_call(
            session.context, Mock(), inspect, rejected=lambda _: False
        )
        assert saved == claim
        assert caller.startswith("eval-sdk") and not worker.startswith("eval-sdk")
    finally:
        current_eval_claim.reset(token)


@pytest.mark.parametrize("retry_delay", [0, 0.15])
async def test_report_resumes_after_claim_release_without_waiting_for_scan(
    eval_session, watched_checkpoint, monkeypatch, retry_delay
):
    import time

    adapter, session, ledger, _ = eval_session
    _, _, pilot = watched_checkpoint
    ledger.record(pilot, {"phase": "submitted", "run_id": 98})
    inspected = []
    due = []

    async def evaluate(_, args):
        if due:
            assert time.time() >= due[0]
        inspected.append(args["attempt_id"])
        receipt = dict(
            phase="waiting_report" if len(inspected) == 1 else "report_ready",
            run_id=98,
            scoring_verified=True,
            script_sha256="b" * 64,
        )
        if retry_delay and len(inspected) == 1:
            due.append(time.time() + retry_delay)
            receipt["report_retry_at"] = due[0]
        ledger.record(pilot, receipt)
        return receipt

    monkeypatch.setattr(adapter, "_checkpoint_eval", evaluate)
    session.checkpoint_wakeup.clear()
    monitor = asyncio.create_task(adapter._reconcile_eval_attempts(session, ledger))
    try:
        await asyncio.wait_for(session.checkpoint_wakeup.wait(), 3)
        assert inspected == [pilot, pilot]
        assert pilot not in session.eval_claims
    finally:
        monitor.cancel()
        with pytest.raises(asyncio.CancelledError):
            await monitor


def test_poll_only_accelerates_live_merges_and_runs_near_completion():
    from harness_adapter.pi_adapter.checkpoint_gate import (
        checkpoint_poll_interval as interval,
    )

    active = dict(
        training_run="t",
        stage="eval",
        phase="execution",
        status="running",
        step=66,
        started_at=1000,
        ended_at=None,
    )
    past = {
        **active,
        "step": 44,
        "status": "completed",
        "started_at": 20,
        "ended_at": 330,
    }
    assert interval([past, active], "execution", 1310) == 3
    assert interval([past, active], "execution", 1285) == 7.5
    assert interval([past, active], "execution", 1335) == 7.5
    assert interval([past, active], "execution", 1190) == 15
    assert interval([past, active], "execution", 1380) == 15
    for patch in [{"stage": "other"}, {"training_run": "x"}, {"status": "failed"}]:
        assert interval([{**past, **patch}, active], "execution", 1310) == 15
    pilot = {
        **active,
        "step": 88,
        "pilot_step": 66,
        "phase": "pilot",
        "status": "waiting",
        "started_at": 1200,
    }
    assert interval([pilot, active], "execution", 1220) == 7.5
    assert interval([past, pilot, active], "execution", 1310) == 3
    assert (
        interval([past, {**active, "started_at": 1024}, active], "execution", 1310) == 3
    )
    assert interval([pilot, active], "execution", 1390) == 15
    assert interval([{**pilot, "pilot_step": 44}, active], "execution", 1220) == 15
    merge = {**active, "phase": "merge", "reason": "model_merge"}
    assert interval([merge], "merge", 1080) == 7.5
    assert (
        interval([{**past, "phase": "merge", "ended_at": 110}, merge], "merge", 1080)
        == 3
    )
    assert interval([merge], "merge", 1150) == 15
    assert interval([{**merge, "reason": "model_ready_check"}], "merge", 1080) == 15


def test_first_live_eval_shortens_only_its_own_bounded_read_window():
    from harness_adapter.pi_adapter.checkpoint_gate import (
        checkpoint_poll_interval as interval,
    )

    event = dict(
        training_run="t",
        stage="eval",
        phase="execution",
        status="running",
        step=2,
        started_at=10,
        run_id=41,
    )
    receipt = dict(phase="submitted", live=True, run_id=41)
    row = dict(kind="checkpoint", receipt=receipt)
    for age, expected in [(209, 15), (210, 7.5), (252, 7.5), (299, 7.5), (300, 15)]:
        assert interval([event], "execution", age + 10, pending=[row]) == expected
    for patch in (
        dict(phase="waiting_report"),
        dict(live=False),
        dict(run_id=42),
        dict(reason="Platform Eval Run lookup failed"),
        dict(error="timeout"),
    ):
        assert (
            interval(
                [event],
                "execution",
                252,
                pending=[{**row, "receipt": {**receipt, **patch}}],
            )
            == 15
        )
    for rows in ([], [row, row], [{**row, "kind": "test"}]):
        assert interval([event], "execution", 252, pending=rows) == 15
    assert (
        interval([event, {**event, "run_id": 42}], "execution", 252, pending=[row])
        == 15
    )
    past = {**event, "status": "completed", "ended_at": 440}
    assert interval([past, event], "execution", 252, pending=[row]) == 15


@pytest.fixture
def attempt_receipts(eval_session, watched_checkpoint, monkeypatch):
    adapter, session, ledger, _ = eval_session
    watch, _, attempt = watched_checkpoint
    scope = [watch[k] for k in ("owner", "conversation", "project", "route")]
    primary, legacy = Mock(), Mock()
    primary.read.return_value = {}
    legacy.read.return_value = {}
    monkeypatch.setattr(
        adapter, "_checkpoint_evaluation_work", Mock(side_effect=[primary, legacy])
    )
    monkeypatch.setattr(
        adapter, "_cluster_sdk_client", AsyncMock(return_value=nullcontext())
    )
    monkeypatch.setattr(
        "harness_adapter.pi_adapter.adapter.prepare_full_checkpoint_for_inference",
        Mock(side_effect=AssertionError),
    )
    monkeypatch.setattr(adapter, "_stage_runner", AsyncMock(side_effect=AssertionError))
    return adapter, session, ledger, scope, attempt, primary, legacy


@pytest.mark.parametrize("legacy_key", [False, True])
@pytest.mark.parametrize(
    ("prior", "blocked"),
    [
        ({"phase": "creating_job", "out_id": "prior"}, True),
        ({"phase": "job_created", "job_id": 14}, True),
        ({"phase": "creating_run", "job_id": 14}, True),
        ({"phase": "submitted", "job_id": 14, "run_id": 41}, True),
        ({"phase": "waiting_submission", "job_id": 14}, True),
        ("truncated", True),
        (None, False),
        ({"phase": "waiting_submission", "reason": "evaluation_capacity"}, False),
        ({"status": "waiting", "reason": "gpu_unavailable"}, False),
        (
            {"phase": "failed", "run_id": 41, "task_status": "Failed", "error": "OOM"},
            False,
        ),
    ],
)
async def test_retry_checks_local_receipts_after_an_expired_claim(
    attempt_receipts, monkeypatch, legacy_key, prior, blocked
):
    from pyromind_runtime.infrastructure import sqlite_checkpoint_evaluations as sqlite

    adapter, session, ledger, scope, attempt, primary, legacy = attempt_receipts
    (before,) = ledger.attempts(*scope)
    assert ledger.claim_attempt(attempt, before["receipt"])
    previous = PiAdapter._checkpoint_evaluation_work(
        adapter,
        session,
        CheckpointEvalRequest.model_validate(
            {**before["config"], "expected_cluster": None if legacy_key else scope[3]}
        ),
        scope[2],
        scope[3],
    )
    if prior is not None:
        previous.receipt.write_text("{" if prior == "truncated" else json.dumps(prior))
    # The host can crash between a local write and ledger.record. Only
    # the terminal control case has already persisted its platform failure.
    terminal = isinstance(prior, dict) and prior.get("phase") == "failed"
    if terminal:
        ledger.record(attempt, prior)
    if isinstance(prior, dict) and prior.get("phase") == "job_created":
        # Guard supersession even when the new attempt already has a script.
        primary.read.return_value = {"script_sha256": "warm"}
    expired = sqlite.time() + 901
    monkeypatch.setattr(sqlite, "time", lambda: expired)
    monkeypatch.setattr(
        "harness_adapter.pi_adapter.adapter.prepare_full_checkpoint_for_inference",
        Mock(),
    )
    primary.restore_script.return_value = True
    primary.submit.return_value = {"phase": "submitted", "job_id": 15, "run_id": 42}

    async def generate(_session, _role, _inputs, _context, submit, *_args, **_kwargs):
        return await submit("submit_checkpoint", {})

    monkeypatch.setattr(adapter, "_stage_runner", generate)
    request = {**before["config"], "operation": "submit", "attempt": 2}
    if blocked:
        with pytest.raises(ValueError, match="prior submission"):
            await adapter._checkpoint_eval(session, request)
        assert ledger.attempts(*scope) == [before]
        primary.submit.assert_not_called()
    else:
        result = await adapter._checkpoint_eval(session, request)
        assert result["run_id"] == 42
        first, second = ledger.attempts(*scope)
        assert second["attempt"] == 2
        if terminal:
            assert first["receipt"] == prior
        else:
            assert first["receipt"]["reason"] == "superseded"
        primary.submit.assert_called_once()
    legacy.submit.assert_not_called()


@pytest.mark.parametrize(
    ("proof", "local"),
    [
        ({"phase": "creating_job", "out_id": "a"}, {}),
        ({"phase": "job_created", "job_id": 14}, {"phase": "waiting_submission"}),
        (
            {"phase": "creating_run", "job_id": 14},
            {"phase": "job_created", "job_id": 14},
        ),
        (
            {"phase": "job_created", "job_id": 14},
            {"phase": "creating_run", "job_id": 15},
        ),
        (
            {"phase": "creating_job", "out_id": "a"},
            {"phase": "creating_job", "out_id": "b"},
        ),
        (
            {"phase": "creating_job", "job_retried": True},
            {"phase": "creating_job"},
        ),
        (
            {"phase": "creating_run", "job_id": 14},
            {
                "phase": "creating_run",
                "job_id": 14,
                "submission_failure": {"delivery": "not_sent"},
            },
        ),
        ({"phase": "submitted", "run_id": 41}, {}),
    ],
)
async def test_submit_never_restarts_a_lost_or_stale_receipt(
    attempt_receipts, proof, local
):
    adapter, session, ledger, scope, attempt, primary, legacy = attempt_receipts
    ledger.record(attempt, proof)
    primary.read.return_value = local
    (before,) = ledger.attempts(*scope)
    progress = ledger.progress(*scope)
    result = await adapter._checkpoint_eval(
        session, {**before["config"], "operation": "submit"}
    )
    assert result["receipt_source"] == "database_fallback"
    assert result["attempt_id"] == attempt
    assert all(result[k] == v for k, v in proof.items())
    assert ledger.attempts(*scope) == [before]
    assert ledger.progress(*scope) == progress
    primary.submit.assert_not_called()
    legacy.submit.assert_not_called()


@pytest.mark.parametrize("matching_legacy", [False, True])
@pytest.mark.parametrize(
    ("proof", "other"),
    [
        (
            {"phase": "job_created", "job_id": 14},
            {"phase": "submitted", "job_id": 15, "run_id": 41},
        ),
        (
            {"phase": "job_created", "job_id": 14},
            {"phase": "creating_run", "job_id": 15},
        ),
        (
            {"phase": "creating_run", "job_id": 14},
            {"phase": "creating_run", "job_id": 15},
        ),
        (
            {"phase": "job_created", "job_id": 14},
            {"phase": "submitted", "job_id": 15},
        ),
        (
            {"phase": "job_created", "job_id": 14, "out_id": "current"},
            {"phase": "submitted", "job_id": 14, "out_id": "old", "run_id": 41},
        ),
    ],
)
async def test_submit_blocks_conflicting_run_even_with_a_matching_job_cache(
    attempt_receipts, matching_legacy, proof, other
):
    adapter, session, ledger, scope, attempt, primary, legacy = attempt_receipts
    ledger.record(attempt, proof)
    matching, conflict = (legacy, primary) if matching_legacy else (primary, legacy)
    matching.read.return_value = proof
    conflict.read.return_value = other
    matching.submit.return_value = {"phase": "submitted", "job_id": 14, "run_id": 42}
    (before,) = ledger.attempts(*scope)
    progress = ledger.progress(*scope)
    result = await adapter._checkpoint_eval(
        session, {**before["config"], "operation": "submit"}
    )
    primary.submit.assert_not_called()
    legacy.submit.assert_not_called()
    assert result == {
        **proof,
        "attempt_id": attempt,
        "receipt_source": "database_fallback",
        "local_receipt_conflict": True,
    }
    assert ledger.attempts(*scope) == [before]
    assert ledger.progress(*scope) == progress


@pytest.mark.parametrize("matching_legacy", [False, True])
async def test_inspect_requires_the_ledger_run_even_with_two_caches(
    attempt_receipts, matching_legacy
):
    adapter, session, ledger, scope, attempt, primary, legacy = attempt_receipts
    proof = {"phase": "submitted", "run_id": 41}
    ledger.record(attempt, proof)
    primary.read.return_value = {**proof, "run_id": 42}
    primary.inspect.side_effect = AssertionError
    if matching_legacy:
        legacy.read.return_value = proof
        legacy.inspect.return_value = {**proof, "phase": "report_ready"}
    result = await adapter._checkpoint_eval(
        session, {"operation": "inspect", "attempt_id": attempt}
    )
    assert result["run_id"] == 41
    if matching_legacy:
        legacy.inspect.assert_called_once()
        assert ledger.terminal_receipt(attempt) == legacy.inspect.return_value
    else:
        legacy.inspect.assert_not_called()
        assert result["receipt_source"] == "database_fallback"
        assert ledger.attempts(*scope)[0]["receipt"] == proof


@pytest.mark.parametrize("local_count", [1, 3])
async def test_reconcile_quota_receipt_after_restart(attempt_receipts, local_count):
    adapter, session, ledger, scope, attempt, primary, legacy = attempt_receipts

    def rejected(count):
        return {
            "phase": "creating_run",
            "job_id": 14,
            "capacity_retries": count,
            "submission_failure": {
                "stage": "create_run",
                "delivery": "capacity_rejected",
                "trace_id": f"request-{count}",
            },
        }

    ledger.record(attempt, rejected(2))
    primary.read.return_value = rejected(local_count)
    primary.submit.return_value = {"phase": "submitted", "job_id": 14, "run_id": 41}
    (row,) = ledger.attempts(*scope)
    result = await adapter._checkpoint_eval(
        session, {**row["config"], "operation": "submit"}
    )
    if local_count < 2:
        assert result["receipt_source"] == "database_fallback"
        primary.submit.assert_not_called()
    else:
        primary.submit.assert_called_once()
        assert result["run_id"] == 41
    legacy.submit.assert_not_called()


@pytest.mark.parametrize("delivery", [None, "capacity_rejected", "not_sent"])
async def test_job_retry_restores_approved_init_and_preflight(
    attempt_receipts, delivery, monkeypatch
):
    monkeypatch.setattr(
        "harness_adapter.pi_adapter.adapter.prepare_full_checkpoint_for_inference",
        Mock(),
    )
    adapter, session, ledger, scope, attempt, primary, legacy = attempt_receipts
    baseline = {"dataset_sha256": "a" * 64, "evaluation_config_sha256": "b" * 64}
    adapter._checkpoint_comparison_criteria = AsyncMock(
        return_value={"baseline": baseline}
    )
    preflight = {"script_sha256": "c" * 64, "generation": {"max_tokens": 1024}}
    failure = {"stage": "create_job", "error": "SSLError", "http_status": None}
    if delivery:
        failure["delivery"] = delivery
    proof = {
        "phase": "creating_job",
        "out_id": "x",
        "preflight": preflight,
        "submission_failure": failure,
        "job_missing_since": 100,
    }
    ledger.record(attempt, proof)
    primary.read.return_value = proof
    primary.submit.return_value = {"phase": "submitted", "job_id": 14, "run_id": 41}
    (row,) = ledger.attempts(*scope)
    await adapter._checkpoint_eval(session, {**row["config"], "operation": "submit"})
    primary.submit.assert_called_once()
    assert primary.submit.call_args.kwargs["init_baseline"] == baseline
    assert primary.submit.call_args.kwargs["preflight"] == preflight
    legacy.submit.assert_not_called()


async def test_submit_continues_reconciliation_with_matching_job(attempt_receipts):
    adapter, session, ledger, scope, attempt, primary, legacy = attempt_receipts
    proof = {"phase": "creating_run", "job_id": 14}
    ledger.record(attempt, proof)
    primary.read.return_value = proof
    primary.submit.return_value = {"phase": "submitted", "job_id": 14, "run_id": 41}
    (row,) = ledger.attempts(*scope)
    result = await adapter._checkpoint_eval(
        session, {**row["config"], "operation": "submit"}
    )
    assert result["run_id"] == 41
    primary.submit.assert_called_once()
    legacy.submit.assert_not_called()


async def test_duplicate_submit_preserves_authoritative_run(attempt_receipts):
    adapter, session, ledger, scope, attempt, primary, legacy = attempt_receipts
    proof = {"phase": "waiting_report", "run_id": 41, "scoring_verified": True}
    ledger.record(attempt, proof)
    primary.read.return_value = {"phase": "submitted", "run_id": 41}
    (row,) = ledger.attempts(*scope)
    result = await adapter._checkpoint_eval(
        session, {**row["config"], "operation": "submit"}
    )
    assert result == {**proof, "attempt_id": attempt}
    assert ledger.attempts(*scope) == [row]
    primary.submit.assert_not_called()
    legacy.submit.assert_not_called()


async def test_preflight_retry_accepts_adapter_before_a_worker_exists(
    attempt_receipts, registered_watch, monkeypatch
):
    from harness_adapter.pi_adapter.checkpoint_preflight import preflight_key

    adapter, session, ledger, scope, attempt, primary, _ = attempt_receipts
    failure = {
        "phase": "failed",
        "failure_category": "script_preflight",
        "reason": "script_validation_failed",
        "error": "No complete adapter returned",
    }
    ledger.record(attempt, failure)
    root = (
        adapter._conversation_root / ".platform-eval" / session.session_id / "preflight"
    )
    root.mkdir(parents=True, exist_ok=True)
    key = preflight_key(registered_watch, 1)
    error = "ValueError: Use run_scorer for the probe"
    (root / f"{key}.json").write_text(json.dumps({"failures": {"first": error}}))
    receipt = await adapter._checkpoint_eval(
        session, {"operation": "inspect", "attempt_id": attempt}
    )
    assert receipt["error"] == error
    monkeypatch.setattr(
        "harness_adapter.pi_adapter.adapter.prepare_full_checkpoint_for_inference",
        Mock(),
    )
    preflight = AsyncMock(
        return_value={"phase": "waiting_submission", "reason": "preflight_in_progress"}
    )
    monkeypatch.setattr(adapter, "_checkpoint_preflight", preflight)
    monkeypatch.setattr(
        adapter, "_read_session_workspace_text", AsyncMock(return_value="candidate")
    )
    result = await adapter._checkpoint_eval(
        session,
        {**receipt["retry_request"], "scoring_script_path": "public_data/fix.py"},
    )
    assert result["reason"] == "preflight_in_progress"
    assert preflight.await_args is not None
    assert preflight.await_args.kwargs["adapter_source"] == "candidate"
    assert [row["attempt"] for row in ledger.attempts(*scope)] == [1, 2]
    primary.submit.assert_not_called()


@pytest.mark.parametrize("category", ["script_binding", "script_preflight"])
async def test_explicit_retry_of_unsubmitted_scorer_still_preflights(
    attempt_receipts, monkeypatch, category
):
    from pyromind_common.platform.evaluation_jobs import PREFLIGHT_VERSION_MISMATCH

    adapter, session, ledger, scope, attempt, primary, _ = attempt_receipts
    proof = {
        "phase": "failed",
        "failure_category": category,
        "reason": "script_validation_failed",
        "error": PREFLIGHT_VERSION_MISMATCH
        if category == "script_binding"
        else "bad scorer",
    }
    ledger.record(attempt, proof)
    monkeypatch.setattr(
        "harness_adapter.pi_adapter.adapter.prepare_full_checkpoint_for_inference",
        Mock(),
    )
    preflight = AsyncMock(
        return_value={"phase": "waiting_submission", "reason": "preflight_in_progress"}
    )
    monkeypatch.setattr(adapter, "_checkpoint_preflight", preflight)
    result = await adapter._checkpoint_eval(
        session, {"operation": "retry", "attempt_id": attempt}
    )
    first, retry = ledger.attempts(*scope)
    assert first["receipt"] == proof
    assert retry["attempt"] == 2
    assert result["attempt_id"] == retry["id"]
    assert result["reason"] == "preflight_in_progress"
    preflight.assert_awaited_once()
    assert preflight.await_args is not None
    assert preflight.await_args.kwargs["allow_worker_reuse"] is True
    primary.submit.assert_not_called()


async def test_inspect_recovers_masked_cli_error_without_mutating_attempt(
    eval_session, watched_checkpoint, monkeypatch
):
    adapter, session, ledger, exchange = eval_session
    watch, _, attempt = watched_checkpoint
    monkeypatch.setenv("PYROMIND_ECHOMIND_TOOL_ROLLOUT", "100")
    proof = {
        "phase": "failed",
        "failure_category": "script_preflight",
        "reason": "script_validation_failed",
        "error": "No complete adapter returned. Implement both required functions.",
    }
    ledger.record(attempt, proof)
    root = (
        adapter._conversation_root / ".platform-eval" / session.session_id / "preflight"
    )
    root.mkdir(parents=True)
    key = checkpoint_preflight.preflight_key(watch, 1)
    _, criteria = await adapter._checkpoint_watch_with_criteria(session, watch)
    context = checkpoint_preflight.digest(json.dumps([key, criteria], sort_keys=True))
    draft = "private_example = 1"
    failure = checkpoint_preflight.validation_failure(
        draft, checkpoint_preflight.LEGACY_CLI_ERROR, context, {}
    )
    (root / f"{key}.json").write_text(
        json.dumps(
            {
                **proof,
                "context": context,
                "rejected_adapter": draft,
                "failures": {failure["failure_fingerprint"]: failure["error"]},
            }
        )
    )
    result = await adapter._runner_request(
        session,
        "tool.execute",
        {"tool_name": "eval_inspect", "arguments": {"attempt_id": attempt}},
    )
    data = result["details"]["data"]
    assert data["validation_issue"] == "scorer_cli_arguments"
    assert draft not in str(result)
    assert data["retry_request"] == {"operation": "retry", "attempt_id": attempt}
    direct = await adapter._checkpoint_eval(
        session, {"operation": "inspect", "attempt_id": attempt}
    )
    assert direct["error"] == checkpoint_preflight.LEGACY_CLI_ERROR
    assert ledger.terminal_receipt(attempt)["error"] == proof["error"]
    exchange.assert_not_awaited()


@pytest.mark.parametrize("status", ["succeeded", "failed", "terminated", "stopped"])
async def test_recovered_scan_warms_only_unsubmitted_successful_training(
    eval_session, registered_watch, monkeypatch, status
):
    from harness_adapter.pi_adapter import adapter as pi

    adapter, session, ledger, _ = eval_session
    watch = {
        **registered_watch,
        "config": {**registered_watch["config"], "managed": True},
    }
    adapter._checkpoint_training_task = AsyncMock(return_value=("task", status))
    adapter._checkpoint_training_graph = AsyncMock(
        return_value=SimpleNamespace(directory=watch["directory"], kind="full")
    )
    order = []
    warm = AsyncMock(side_effect=lambda *_: order.append("preflight"))
    monkeypatch.setattr(adapter, "_warm_checkpoint_preflight", warm)
    monkeypatch.setattr(adapter, "_summarize_checkpoint_watch", AsyncMock())
    monkeypatch.setattr(
        pi, "refresh_watch", lambda *a, **kw: order.append("scan") or []
    )
    storage = Mock()
    storage.list.side_effect = [[], ["checkpoint-10"]]
    for _ in range(2):
        await adapter._refresh_checkpoint_watch(session, ledger, watch, storage, {})
    assert warm.await_count == int(status == "succeeded")
    if status == "succeeded":
        assert order[-2:] == ["preflight", "scan"]


async def test_final_scan_rechecks_ready_manifests_after_pilot_wait(
    eval_session, watched_checkpoint, monkeypatch
):
    from harness_adapter.pi_adapter import adapter as pi

    adapter, session, ledger, _ = eval_session
    watch, _, first = watched_checkpoint
    watch = {**watch, "config": {**watch["config"], "managed": True}}
    adapter._checkpoint_training_task = AsyncMock(return_value=("task", "succeeded"))
    adapter._checkpoint_training_graph = AsyncMock(
        return_value=SimpleNamespace(directory=watch["directory"], kind="full")
    )
    monkeypatch.setattr(adapter, "_summarize_checkpoint_watch", AsyncMock())
    storage = Mock()
    storage.list.side_effect = [["checkpoint-10", "checkpoint-20"]] * 2
    refresh = Mock(return_value=[])
    monkeypatch.setattr(pi, "refresh_watch", refresh)
    scope = {k: watch[k] for k in ("owner", "conversation", "project", "route")}
    row = ledger.attempts(**scope)[0]
    path = watch["directory"] + "/checkpoint-20"
    peer, _ = ledger.register(
        **scope,
        training_run=watch["training_run"],
        node=row["node"],
        checkpoint=path,
        step=20,
        kind="checkpoint",
        attempt=1,
        config={**row["config"], "checkpoint": path, "model_path": path, "step": 20},
    )
    ledger.record(first, dict(phase="submitted", run_id=1))
    ledger.record(
        peer,
        dict(
            phase="waiting_submission",
            reason="awaiting_checkpoint_script_verification",
            pilot_step=10,
        ),
    )
    await adapter._refresh_checkpoint_watch(session, ledger, watch, storage, {})
    refresh.assert_not_called()
    ledger.record(first, dict(phase="report_ready", run_id=1))
    await adapter._refresh_checkpoint_watch(session, ledger, watch, storage, {})
    assert refresh.call_args.kwargs["steps"] == {10, 20}


@pytest.mark.parametrize(
    "case",
    [
        "match",
        "changed",
        "stale",
        "rejected",
        "unavailable",
        "crash",
        "invalid",
        "late",
        "revoke",
        "quota",
        "quota_locked",
        "stale_metrics",
        "legacy_projection",
        "raced",
        "slow",
        "late_failure",
        "new_step",
    ],
)
async def test_comparison_draft_requires_exact_published_evidence(
    eval_session, watched_checkpoint, monkeypatch, case
):
    from pyromind_common.platform.evaluation_jobs import digest

    adapter, session, ledger, _ = eval_session
    watch, evidence, attempt = watched_checkpoint
    storage = Mock()
    storage.list.return_value = ["checkpoint-10"]
    adapter._checkpoint_training_task = AsyncMock(return_value=("studio", "succeeded"))
    adapter._checkpoint_training_graph = AsyncMock(
        return_value=SimpleNamespace(directory=watch["directory"], kind="full")
    )
    metrics = {"ranking_order": ["accuracy"], "accuracy": 0.8, "num_samples": 3}
    execution = {**evidence, "stage": watch["config"]["node_id"], "run_id": 92}
    receipt = {
        "phase": "waiting_report",
        "run_id": 92,
        "task_status": "Succeeded",
        "verified_execution": execution,
        "scoring_verified": True,
        "script_sha256": "script",
        "dataset_sha256": "data",
        "expected_sample_count": 3,
        "expected_sample_ids_sha256": "samples",
        "verified_sample_ids_sha256": "samples",
        "scoring_proof": {
            "complete_aggregate": True,
            "metrics_sha256": digest(json.dumps(metrics, sort_keys=True)),
            "execution": execution,
            "script_sha256": "script",
            "dataset_sha256": "data",
            "num_samples": 3,
            "sample_ids_sha256": "samples",
        },
    }
    ledger.record(attempt, receipt)
    session.comparison_candidates[attempt] = (
        {**metrics, "accuracy": 1.0} if case == "invalid" else metrics
    )
    release = asyncio.Event()
    if case != "late":
        release.set()
    calls = []

    async def analyze(_session, role, inputs, _actor, tool, *args, **kwargs):
        assert role == "checkpoint_summary"
        calls.append(inputs["reports"][0]["metrics"]["accuracy"])
        await release.wait()
        if case in {"quota", "quota_locked"} and len(calls) == 1:
            from pyromind_runtime.ports.harness import StageAnalysisModelError

            raise StageAnalysisModelError(
                "provider",
                first_response_received=False,
                deadline_ms=55_000,
                provider_status=429,
                retry_after_ms=100_000,
            )
        if case == "unavailable" and len(calls) == 1:
            raise TimeoutError
        return {
            "selected_step": 20
            if case in ("raced", "rejected") and len(calls) == 1
            else 10,
            "summary": f"Analysis {len(calls)}",
            "findings": [],
            "ranking_order": ["accuracy"],
        }

    deferred: list[float] = []
    if case == "quota_locked":
        import sqlite3

        defer = ledger.defer_summary_draft

        def transient_lock(watch, key, not_before):
            deferred.append(not_before)
            if len(deferred) == 1:
                raise sqlite3.OperationalError("database is locked")
            defer(watch, key, not_before)

        monkeypatch.setattr(ledger, "defer_summary_draft", transient_lock)
    if case == "raced":
        reserve = ledger.reserve_summary_draft
        loop = asyncio.get_running_loop()

        def failure_during_reservation(watch, key):
            loop.call_soon_threadsafe(session.comparison_candidates.clear)
            return reserve(watch, key)

        monkeypatch.setattr(ledger, "reserve_summary_draft", failure_during_reservation)
    monkeypatch.setattr(adapter, "_stage_runner", analyze)
    await adapter._refresh_checkpoint_watch(session, ledger, watch, storage, {})
    if case in ("invalid", "raced"):
        assert not session.comparison_drafts
    else:
        (draft,) = session.comparison_drafts.values()
        if case != "late":
            await asyncio.wait_for(draft.task, 2)
        await adapter._refresh_checkpoint_watch(session, ledger, watch, storage, {})
        assert len(session.comparison_drafts) == 1
        assert not ledger.reserve_summary_draft(watch, draft.key)
        if case == "crash":
            session.comparison_drafts.clear()
        if case == "stale":
            draft.discarded = True
    assert not ledger.summary(watch)
    assert ledger.terminal_receipt(attempt) is None
    storage.write.assert_not_called()

    final = {
        **receipt,
        "phase": "report_ready",
        "aggregate_metrics": metrics,
        "report_path": "/evaluations/reports/run-92/report.html",
    }
    if case in {"changed", "stale_metrics"}:
        final["aggregate_metrics"] = {**metrics, "accuracy": 0.7}
    if case == "changed":
        final["scoring_proof"] = {
            **receipt["scoring_proof"],
            "metrics_sha256": digest(
                json.dumps(final["aggregate_metrics"], sort_keys=True)
            ),
        }
    if case == "legacy_projection":
        # Old receipts can hash additional private fields omitted at publication.
        final["scoring_proof"] = dict(receipt["scoring_proof"])
        del final["scoring_proof"]["complete_aggregate"]
        final["scoring_proof"]["metrics_sha256"] = "unprojected"
    if case == "revoke":
        final["scoring_proof"] = {
            **receipt["scoring_proof"],
            "metrics_sha256": "changed",
        }
    ledger.record(attempt, final)
    if case in {"quota", "quota_locked"}:
        import time

        from pyromind_runtime.infrastructure import (
            sqlite_checkpoint_evaluations as sqlite,
        )

        later = time.time() + 60
        monkeypatch.setattr(sqlite, "time", lambda: later)
        await adapter._summarize_checkpoint_watch(session, ledger, watch, storage, {10})
        assert len(calls) == 1 and not ledger.summary(watch)
        if case == "quota_locked":
            assert len(deferred) == 2 and deferred[0] == deferred[1]
        later += 41
    if case == "late":
        await adapter._summarize_checkpoint_watch(session, ledger, watch, storage, {10})
        assert not ledger.summary(watch)
        storage.write.assert_not_called()
        release.set()
        await asyncio.wait_for(next(iter(session.comparison_drafts.values())).task, 2)
    if case in {"slow", "late_failure", "new_step"}:
        import time

        from pyromind_runtime.infrastructure import (
            sqlite_checkpoint_evaluations as sqlite,
        )

        def during_write(*_args):
            if case == "slow":
                later = time.time() + 31
                monkeypatch.setattr(sqlite, "time", lambda: later)
            elif case == "late_failure":
                ledger.record(
                    attempt,
                    {"phase": "failed", "run_id": 92, "result_validation_failed": True},
                )
            else:
                ledger.remember_watch_steps(watch, {10, 20})

        storage.write.side_effect = during_write
    for _ in range(2):
        await adapter._summarize_checkpoint_watch(session, ledger, watch, storage, {10})
    result = ledger.summary(watch)
    if case in {"revoke", "stale_metrics"}:
        assert result and result.get("error") and "selected_step" not in result
        assert calls == [0.8]
        storage.write.assert_not_called()
        return
    if case in {"late_failure", "new_step"}:
        assert not result or "selected_step" not in result
        return
    assert result and result.get("selected_step") == 10
    assert result["summary"] == f"Analysis {len(calls)}"
    assert calls == (
        [0.8]
        if case in ("match", "late", "invalid", "slow")
        else [0.8, 0.7]
        if case == "changed"
        else [0.8, 0.8]
    )
    storage.write.assert_called_once()


async def test_independent_retry_preserves_approved_inputs_and_preflights_once(
    attempt_receipts, monkeypatch
):
    from harness_adapter.pi_adapter import adapter as pi

    adapter, session, ledger, scope, _, primary, _ = attempt_receipts
    (checkpoint,) = ledger.attempts(*scope)
    config = {
        **checkpoint["config"],
        "kind": "test",
        "sample_data": "/workspace/holdout.jsonl",
        "node_id": "holdout",
        "max_model_len": 4096,
    }
    attempt, _ = ledger.register(
        owner=scope[0],
        conversation=scope[1],
        project=scope[2],
        route=scope[3],
        training_run=config["training_run"],
        node=config["node_id"],
        checkpoint=config["checkpoint"],
        step=config["step"],
        kind="test",
        attempt=1,
        config=config,
    )
    failure = {
        "phase": "failed",
        "task_status": "Failed",
        "run_id": 1064,
        "script_sha256": "a" * 64,
        "error": "Missing dependency",
        "live": False,
    }
    ledger.record(attempt, failure)
    monkeypatch.setenv("PYROMIND_ECHOMIND_TOOL_ROLLOUT", "100")
    result = await adapter._runner_request(
        session,
        "tool.execute",
        {"tool_name": "eval_inspect", "arguments": {"attempt_id": attempt}},
    )
    retry = {"operation": "retry", "attempt_id": attempt}
    assert result["details"]["data"]["retry_request"] == retry
    inspected = await adapter._checkpoint_eval(
        session, {"operation": "inspect", "attempt_id": attempt}
    )
    assert inspected["retry_request"] == retry
    row = next(r for r in ledger.attempts(*scope) if r["id"] == attempt)
    for extra in (
        {"live": True},
        {"canceled": True},
        {"run_id": None},
        {"script_sha256": None},
        {"task_status": "Running"},
        {"aggregate_metrics": {"score": 0}},
        {"scoring_proof": {"run_id": 1064}},
        {"reason": "superseded"},
        {"result_validation_failed": True},
    ):
        assert not adapter._can_retry_evaluation(
            session, {**row, "receipt": {**failure, **extra}}, *scope[2:]
        )
    script = {"scoring_script_path": "public_data/repair.py"}
    with pytest.raises(ValueError, match="failed test attempt_id"):
        await adapter._checkpoint_eval(session, {**config, "attempt": 2, **script})
    validate = AsyncMock()
    monkeypatch.setattr(adapter, "_validate_checkpoint_submission", validate)
    monkeypatch.setattr(
        adapter, "_read_session_workspace_text", AsyncMock(return_value="bad")
    )
    check = Mock(side_effect=pi.InvalidEvaluationScript("invalid scorer"))
    monkeypatch.setattr(pi, "validated_submission_script", check)
    result = await adapter._checkpoint_eval(session, {**retry, **script})
    assert result["phase"] == "script_validation_failed"
    validate.assert_awaited_once()
    assert validate.await_args is not None
    bound = validate.await_args.args[2]
    assert bound.model_dump(exclude={"operation", "expected_cluster"}) == {
        **config,
        "attempt": 2,
    }
    assert check.call_args.kwargs["failed_script_sha256"] == failure["script_sha256"]
    assert len(ledger.attempts(*scope)) == 2
    primary.submit.assert_not_called()

    # Once the scorer validates, bind it to exactly one successor.
    monkeypatch.setattr(
        adapter, "_checkpoint_evaluation_work", Mock(return_value=primary)
    )
    check.side_effect = None
    check.return_value = "fixed"
    monkeypatch.setattr(
        adapter, "_read_session_workspace_text", AsyncMock(return_value="fixed")
    )
    primary.submit.return_value = {"phase": "submitted", "job_id": 15, "run_id": 1065}
    await adapter._checkpoint_eval(session, {**retry, **script})
    primary.submit.assert_called_once()
    assert primary.submit.call_args.args[1] == "fixed"
    assert primary.submit.call_args.kwargs["use_repair_script"]
    with pytest.raises(ValueError, match="newer"):
        await adapter._checkpoint_eval(session, {**retry, **script})
    primary.submit.assert_called_once()


async def test_watch_rejects_retry_adapter_before_registration(eval_session):
    adapter, session, ledger, exchange = eval_session
    with pytest.raises(ValueError, match="Omit scoring_script_path.*rubric"):
        await adapter._checkpoint_eval(
            session,
            {
                "operation": "watch",
                "training_run": "test-project:train:1",
                "node_id": "eval",
                "training_node": "train",
                "directory": "/workspace/run",
                "recipe": "boxes",
                "rubric": "Match labeled boxes",
                "sample_data": "/workspace/val.jsonl",
                "gpu_product": "H20",
                "scoring_script_path": "public_data/repair.py",
            },
        )
    exchange.assert_not_awaited()
    assert not ledger.watches(
        session.context.user_id,
        session.context.x_cluster,
        conversation=session.session_id,
    )
