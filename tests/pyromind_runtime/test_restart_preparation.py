from contextlib import nullcontext
from dataclasses import replace
from unittest.mock import Mock

import httpx
import pytest

from pyromind_agent_server.api.router import create_product_router
from pyromind_agent_server.experiment_plan_projects import (
    EchoMindExperimentPlanProjectBinder,
)
from pyromind_agent_server.profiles import ECHOMIND_PRODUCT_PROFILE
from pyromind_runtime.application.conversation_runtime import ConversationRuntime
from pyromind_runtime.application.preparation import Preparations
from pyromind_runtime.domain.commands import RestartPreparationCommand
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.echomind_chat import MANAGER_PROFILE
from pyromind_runtime.domain.errors import ProductRuntimeError
from pyromind_runtime.domain.experiment_execution import ExperimentExecutionView
from pyromind_runtime.domain.experiment_plans import PlanConflictError
from pyromind_runtime.domain.session_policy import SessionPolicy
from pyromind_runtime.ports.experiment_plans import ExperimentPlanProjectBinder
from pyromind_runtime.ports.harness import SessionSpec

from .fake_adapter import FakeAdapter
from .test_preparation import (
    preparation_setup as preparation_setup,
    ready_request as ready_request,
)
from .test_product_api import _app


async def test_restart_only_from_owner_when_settled(
    preparation_setup, ready_request, tmp_path
):
    store, owner, policy = preparation_setup
    owner = owner.model_copy(update={"profile_id": MANAGER_PROFILE})
    store.initialize(owner)
    policy = policy.model_copy(
        update={
            "allowed_roles": (),
            "workflow_nodes": tuple(
                node.model_copy(update={"roles": ()}) for node in policy.workflow_nodes
            ),
        }
    )
    first = Preparations(store).set_plan(owner, ready_request, policy, 0)
    project = store.activate(owner, first.revision, "start", cluster="test")
    binder = Mock(spec=ExperimentPlanProjectBinder)
    binder.guard_restart.return_value = nullcontext()
    context = RequestContext(
        user_id=owner.user_id, profile_id=owner.profile_id, x_cluster="test"
    )
    adapter = FakeAdapter()
    runtime = ConversationRuntime(
        tmp_path / "conversations",
        adapter,
        preparation_store=store,
        experiment_plan_project_binder=binder,
    )
    command = RestartPreparationCommand(
        command_id="restart",
        expected_preparation_revision=first.revision,
        reuse_baseline=False,
    )
    session = SessionPolicy(
        command_allowlist=(command.type,),
        preparation_policy=policy,
        tool_allowlist=("set_preparation_plan", "review_reward_cases"),
        development_tool_allowlist=("set_iteration_plan",),
        product_instructions="prepare",
        development_product_instructions="develop",
    )
    cid = owner.conversation_id

    async def submit(request=command, user=context):
        return await runtime.submit_command(
            cid, request, user, preparation_policy=session
        )

    try:
        await runtime.create_conversation(
            SessionSpec(
                conversation_id=cid,
                user_id=owner.user_id,
                profile_id=owner.profile_id,
                workspace_root=str(tmp_path / "conversations"),
                preparation_policy=policy,
                tool_allowlist=session.development_tool_allowlist,
                development_tool_allowlist=session.development_tool_allowlist,
                development_product_instructions="develop",
                command_allowlist=session.command_allowlist,
            ),
            context,
        )
        product = runtime._store(cid)
        with pytest.raises(PermissionError):
            await runtime.submit_command(cid, command, context)
        with pytest.raises((PermissionError, FileNotFoundError)):
            await submit(user=replace(context, user_id="different"))
        with pytest.raises(PlanConflictError):
            await submit(
                command.model_copy(
                    update={
                        "command_id": "stale",
                        "expected_preparation_revision": 0,
                    }
                )
            )
        execution = ExperimentExecutionView(
            run_id="research",
            project_id=project.project_id,
            plan_sequence=project.plan_sequence,
            task_id="first",
            stage_id="evaluation",
            task_name="First",
            role_id="main",
            state="running",
            report_state="pending",
        )
        runtime._record_execution(product, execution)
        with pytest.raises(ProductRuntimeError, match="结束当前任务"):
            await submit()
        binder.guard_restart.assert_not_called()
        runtime._record_execution(
            product, execution.model_copy(update={"state": "needs_input"})
        )
        binder.guard_restart.side_effect = ValueError("published")
        with pytest.raises(ValueError, match="published"):
            await submit()
        assert store.project(owner) == project
        assert product.permits_tool("set_iteration_plan")
        assert adapter.session_policies[-1][1].product_instructions == "develop"
        binder.guard_restart.side_effect = None
        receipt = await submit()
        assert receipt.status == "completed"
        assert await submit() == receipt
        assert binder.guard_restart.call_count == 2
        assert store.project(owner) is None
        assert product.permits_tool("set_preparation_plan")
        assert not product.permits_tool("set_iteration_plan")
        assert adapter.session_policies[-1][1].resource_scope == project.project_id
        assert adapter.session_policies[-1][1].product_instructions == "prepare"
        snapshot = await runtime.get_snapshot(cid, context)
        assert snapshot.project is None
        assert snapshot.preparation is not None
        assert snapshot.preparation.plan_history[0].plan == project.plan
        assert not snapshot.experiment_queue
    finally:
        await runtime.close()


async def test_existing_conversation_refreshes_then_restarts_over_http(
    preparation_setup, ready_request, tmp_path
):
    store, owner, policy = preparation_setup
    root = tmp_path / "conversations"
    binder = EchoMindExperimentPlanProjectBinder(root)
    adapter = FakeAdapter("pi")
    adapter.capabilities = adapter.capabilities.model_copy(
        update={"user_input_reply": True}
    )
    runtime = ConversationRuntime(
        root,
        adapter,
        default_harness_id="pi",
        preparation_store=store,
        experiment_plan_project_binder=binder,
    )
    app = _app(tmp_path, runtime)
    profile = ECHOMIND_PRODUCT_PROFILE
    old = replace(
        profile,
        route_prefix="/old",
        configuration_version=1,
        command_allowlist=("user_message",),
    )
    app.include_router(create_product_router(old))
    app.include_router(create_product_router(profile))
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
            headers={
                "x-pyromind-debug-user-id": "42",
                "x-cluster": "test",
                "authorization": "Bearer local-test",
            },
        ) as client:
            response = await client.post("/old", json={"llm": {"model": "test"}})
            assert response.status_code == 201, response.text
            cid = response.json()["conversation_id"]
            owner = owner.model_copy(
                update={"profile_id": MANAGER_PROFILE, "conversation_id": cid}
            )
            draft = Preparations(store).set_plan(owner, ready_request, policy, 0)
            project = store.activate(owner, draft.revision, "start", cluster="test")
            binder.bind_preparation(project, owner, cluster="test")
            command = RestartPreparationCommand(
                command_id="restart",
                expected_preparation_revision=draft.revision,
                reuse_baseline=False,
            ).model_dump()
            assert (
                await client.post(f"/old/{cid}/commands", json=command)
            ).status_code == 404
            url = f"{profile.route_prefix}/{cid}"
            snapshot = (await client.get(f"{url}/snapshot")).json()
            assert snapshot["preparation"]["restart_available"]
            assert "restart_preparation" not in (
                adapter.session_policies[-1][1].tool_allowlist or ()
            )
            response = await client.post(f"{url}/commands", json=command)
            assert response.status_code == 202, response.text
            snapshot = (await client.get(f"{url}/snapshot")).json()
            assert not snapshot.get("project")
            assert snapshot["project_identity"]["project_id"] == project.project_id
            assert snapshot["preparation"]["phase"] == "collecting"
            assert not snapshot["preparation"].get("restart_available")
            assert "set_preparation_plan" in (
                adapter.session_policies[-1][1].tool_allowlist or ()
            )
    finally:
        await runtime.close()
