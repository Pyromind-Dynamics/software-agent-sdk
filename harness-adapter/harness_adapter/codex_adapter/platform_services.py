from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import shlex
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

import httpx
from pydantic import SecretStr, TypeAdapter, ValidationError
from pyromind_sdk.token import async_fetch_token

from harness_adapter.actor_workspace import ActorWorkspace
from harness_adapter.business_tool_host import PlatformBusinessToolHost
from harness_adapter.codex_adapter.actor_manager import ActorExecutionManager
from harness_adapter.codex_adapter.environment import CodexEnvironment
from harness_adapter.codex_adapter.execution import PreparedExecution
from harness_adapter.codex_adapter.platform_executor import (
    PlatformExecutor,
    SandboxEndpoint,
)
from harness_adapter.codex_adapter.product_tools import (
    PreparedReview,
    ProductHooks,
    ProductTools,
)
from harness_adapter.codex_adapter.rpc import CodexRpcError, RpcObject
from harness_adapter.codex_adapter.sdk_credentials import (
    bind_wandb_credential,
    platform_wandb_credential,
    requires_wandb_credential,
)
from harness_adapter.codex_adapter.sdk_gateway import PlatformSDKGateway
from harness_adapter.codex_adapter.sdk_tunnel import (
    SandboxSDKTunnel,
    SDKReply,
    SDKRequest,
)
from harness_adapter.codex_adapter.state import SessionRecord
from harness_adapter.codex_adapter.terminal_bridge import TerminalExecServerBridge
from harness_adapter.sandbox_runtime import SandboxExecutionManager
from harness_adapter.sandbox_workspace import SandboxWorkspace
from harness_adapter.sdk_environment import PLATFORM_SDK_INSTRUCTIONS
from harness_adapter.session_files import SessionFiles
from harness_adapter.submission_ledger import (
    SubmissionLedger,
    SubmissionOwner,
    SubmissionReceipt,
    SubmissionRejected,
    SubmissionUncertain,
)
from harness_adapter.tool_context import ToolExecutionContext
from pyromind_common.sdk.conversation.secret_registry import SecretRegistry
from pyromind_common.sdk.secret import StaticSecret
from pyromind_common.tools.sandbox.definition import default_sandbox_image
from pyromind_common.tools.utils.platform_env import platform_cluster_route
from pyromind_runtime.application.reward_workflows import (
    training_workflow,
    validate_reward_workflow,
)
from pyromind_runtime.domain.content import JsonObject
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.task_correlation import TaskCorrelation
from pyromind_runtime.ports.harness import (
    ExternalTaskNotification,
    ResourceReporter,
    SessionSpec,
)


logger = logging.getLogger(__name__)
_UNSCOPED_WORKER_TOOLS = frozenset({"df_submit_pipeline", "df_submit_evaluation"})


@dataclass(slots=True)
class _Lease:
    spec: SessionSpec
    context: RequestContext = field(repr=False)
    executor: PlatformExecutor
    bridge: TerminalExecServerBridge
    ledger: SubmissionLedger
    secrets: SecretRegistry = field(default_factory=SecretRegistry, repr=False)
    sdk: SandboxSDKTunnel | None = None
    sdk_python: str | None = None
    revoked: bool = False


class PlatformExecutionServices:
    def __init__(
        self,
        conversation_root: Path,
        *,
        business_tools: PlatformBusinessToolHost,
        skills_directory: Path,
        hooks: ProductHooks,
        knowledge_directory: Path | None = None,
        platform_sdk_enabled: bool = True,
        resource_reporter: ResourceReporter | None = None,
        manager_factory: Callable[
            [SessionSpec], SandboxExecutionManager | ActorExecutionManager
        ]
        | None = None,
    ) -> None:
        self._root = conversation_root.resolve()
        self.business_tools = business_tools
        self.product_tools = ProductTools(hooks)
        self._skills = skills_directory.resolve()
        self._knowledge = knowledge_directory
        self._sdk_enabled = platform_sdk_enabled
        self._report_resource = resource_reporter
        self._manager_factory = manager_factory or self._manager
        self._leases: dict[str, _Lease] = {}

    def _manager(
        self, spec: SessionSpec
    ) -> SandboxExecutionManager | ActorExecutionManager:
        names = spec.skill_allowlist
        if names is None:
            names = tuple(p.name for p in self._skills.iterdir() if p.is_dir())
        resources: list[tuple[str, Path]] = []
        for name in names:
            path = self._skills / name
            if (
                not re.fullmatch(r"[A-Za-z0-9_-]+", name)
                or not path.resolve().is_relative_to(self._skills)
                or not path.is_dir()
            ):
                raise ValueError("Session skill is outside the configured catalog")
            resources.append((f".agents/skills/{name}", path))
        if self._knowledge is not None:
            resources.append(("knowledge", self._knowledge))
        actor = ActorExecutionManager.from_environment(resources)
        if actor is not None:
            directory = self._root / spec.conversation_id
            state = directory / "codex/session.json"
            established_sandbox = (
                (directory / "codex-tools/sandbox.json").exists()
                and not (directory / "codex-tools/actor-workspace.json").exists()
                and state.exists()
                and SessionRecord.model_validate_json(state.read_text()).thread_id
            )
            if not established_sandbox:
                return actor
        return SandboxExecutionManager(
            resource_roots=resources, terminal_readiness_timeout=180
        )

    def _control(
        self, spec: SessionSpec, context: RequestContext
    ) -> ToolExecutionContext:
        root = self._root / spec.conversation_id
        if root.resolve() != root or Path(spec.workspace_root).resolve() != root:
            raise PermissionError("Execution workspace does not match the conversation")
        if spec.user_id != context.user_id or spec.profile_id != context.profile_id:
            raise PermissionError("Execution identity differs from the session owner")
        return ToolExecutionContext(
            spec.conversation_id,
            root,
            context,
            {},
            extra=dict(spec.extra),
            resource_scope=spec.resource_scope,
            resource_reporter=self._report_resource,
        )

    def _authorize(self, lease: _Lease, context: RequestContext) -> None:
        self._control(lease.spec, context)
        if (
            lease.revoked
            or self._leases.get(lease.spec.conversation_id) is not lease
            or platform_cluster_route(context.x_cluster)
            != platform_cluster_route(lease.context.x_cluster)
        ):
            raise PermissionError("Execution binding is no longer authorized")

    async def prepare(
        self, spec: SessionSpec, context: RequestContext
    ) -> PreparedExecution:
        control = self._control(spec, context)
        if spec.tool_allowlist is not None and "terminal" not in spec.tool_allowlist:
            raise PermissionError(
                "Native roles require a separately isolated execution view"
            )
        if self._sdk_enabled and self.product_tools.hooks.sdk_context is None:
            raise CodexRpcError("Platform SDK authorization is not configured")
        if spec.conversation_id in self._leases:
            raise CodexRpcError("Conversation already has an execution binding")
        manager = self._manager_factory(spec)
        files = SessionFiles(control.workspace_root, namespace="codex-tools")
        try:
            executor = await PlatformExecutor.prepare(manager, files, control)
            await manager.stage_resources(control, files)
        except BaseException:
            try:
                await manager.pause(control, files)
            except Exception as cleanup_error:
                logger.warning(
                    "Execution cleanup deferred conversation_id=%s error=%s",
                    spec.conversation_id,
                    type(cleanup_error).__name__,
                )
            raise
        bridge = TerminalExecServerBridge(
            executor.endpoint.terminal_connection,
            process_factory=executor.process,
            command=[
                *executor.command_prefix(),
                executor.identity.executable,
                "exec-server",
                "--listen",
                "stdio",
            ],
        )
        lease = _Lease(
            spec,
            context,
            executor,
            bridge,
            SubmissionLedger(
                files.directory / "submissions",
                SubmissionOwner(
                    user_id=spec.user_id,
                    cluster=platform_cluster_route(context.x_cluster),
                    profile_id=spec.profile_id,
                    conversation_id=spec.conversation_id,
                ),
            ),
        )
        self._leases[spec.conversation_id] = lease
        self._remember_secret(lease, executor.endpoint.api_key)
        try:
            await bridge.start()
            if self._sdk_enabled:
                lease.sdk_python = await manager.sdk_python(control, files)
                await self._start_sdk(lease)
            assert bridge.url is not None
            home = executor.identity.home
            definitions = [
                {
                    "name": tool["name"],
                    "description": tool["description"],
                    "inputSchema": tool["input_schema"],
                }
                for tool in self.business_tools.specs(sandbox=True)
            ] + self.product_tools.definitions(spec)
            tools = tuple(
                tool
                for tool in definitions
                if tool["name"] not in _UNSCOPED_WORKER_TOOLS
                and (spec.tool_allowlist is None or tool["name"] in spec.tool_allowlist)
            )
            return PreparedExecution(
                CodexEnvironment(
                    executor.endpoint.sandbox_id,
                    executor.endpoint.workspace_path,
                    bridge.url,
                    bridge.token,
                ),
                executor.workspace,
                tools,
                instructions=self._instructions(lease),
                environment_variables={
                    "PATH": "/usr/local/bin:/usr/bin:/bin",
                    "SHELL": "/bin/bash",
                    "HOME": home,
                    **(
                        {
                            "BASH_ENV": home + "/sdk-env.sh",
                            "PYROMIND_SDK_PYTHON": home + "/sdk-python",
                        }
                        if lease.sdk is not None
                        else {}
                    ),
                },
                sandbox_policy={"type": "externalSandbox", "networkAccess": "enabled"},
                before_turn=lambda current: self._before_turn(lease, current),
                refresh_context=lambda current: self._refresh_context(lease, current),
                external_task=lambda notification, current: self._external_task(
                    lease, notification, current
                ),
            )
        except BaseException:
            try:
                await self.release(spec, context)
            except Exception as cleanup_error:
                logger.warning(
                    "Execution cleanup deferred conversation_id=%s error=%s",
                    spec.conversation_id,
                    type(cleanup_error).__name__,
                )
            raise

    def _instructions(self, lease: _Lease) -> str:
        lines = [
            "The authoritative workspace is "
            + lease.executor.endpoint.workspace_path
            + ".",
            "Product instructions use the capability names read/find/grep/write/"
            "edit/terminal. Use Codex's native execution and patch tools in the "
            "selected remote environment for those operations. Resolve relative "
            "paths against the authoritative workspace, including "
            "public_data/workflowPLAN.json.",
        ]
        for name in lease.spec.skill_allowlist or ():
            lines.append(f"Available skill {name}: .agents/skills/{name}/SKILL.md")
        if self._knowledge is not None:
            lines.append("Read platform documentation under knowledge/ when needed.")
        if lease.sdk is not None:
            lines.append(PLATFORM_SDK_INSTRUCTIONS)
            lines.append(
                "For PyroMindWandbConfigBuilderNode, set wandb_api_key to the "
                "literal reference WANDB_API_KEY. The server resolves the current "
                "platform account's configured credential only when submitting. "
                "Never read or copy credential values into the workspace."
            )
        return "\n".join(lines)

    @staticmethod
    def _remember_secret(lease: _Lease, value: SecretStr) -> None:
        name = (
            "PLATFORM_" + hashlib.sha256(value.get_secret_value().encode()).hexdigest()
        )
        lease.secrets.update_secrets({name: StaticSecret(value=value)})
        lease.secrets.get_secret_value(name)

    async def _sdk_context(self, lease: _Lease) -> dict[str, str]:
        self._authorize(lease, lease.context)
        provider = self.product_tools.hooks.sdk_context
        if provider is None:
            raise PermissionError("SDK authorization is unavailable")
        return await provider(lease.spec.conversation_id, lease.context)

    async def _start_sdk(self, lease: _Lease) -> None:
        gateway = PlatformSDKGateway(
            owner=SubmissionOwner(
                user_id=lease.spec.user_id,
                cluster=platform_cluster_route(lease.context.x_cluster),
                profile_id=lease.spec.profile_id,
                conversation_id=lease.spec.conversation_id,
            ),
            ledger=lease.ledger,
            context_provider=lambda: self._sdk_context(lease),
            forward=lambda request: self._forward(lease, request),
            guard_submission=lambda payload, correlation: self._guard(
                lease, payload, correlation
            ),
            record_receipt=lambda _payload, receipt, correlation: self._record(
                lease, receipt, correlation
            ),
        )
        tunnel = SandboxSDKTunnel(
            lease.executor.endpoint.terminal_connection,
            gateway.handle,
            command_prefix=lease.executor.command_prefix(),
            python=lease.executor.control_python,
            process_factory=lease.executor.process,
        )
        lease.sdk = tunnel
        await tunnel.start()
        await self._write_sdk_entry(lease)

    async def _write_sdk_entry(self, lease: _Lease) -> None:
        sdk = lease.sdk
        assert (
            sdk is not None
            and sdk.base_url is not None
            and lease.sdk_python is not None
        )
        executor = lease.executor
        home = executor.identity.home
        source = Path(__file__).with_name("sdk_python.py")
        await executor.write_private_text(home + "/sdk-entry.py", source.read_text())
        config = {
            "python": lease.sdk_python,
            "environment": {
                "PYROMIND_BASE_URL": sdk.base_url,
                "PYROMIND_API_KEY": sdk.ticket.get_secret_value(),
                "PYROMIND_CLUSTER": executor.endpoint.cluster,
                "PYROMIND_SANDBOX_DEFAULT_IMAGE": default_sandbox_image(
                    executor.endpoint.cluster
                ),
            },
        }
        await executor.write_private_text(home + "/sdk-config.json", json.dumps(config))
        command = shlex.join([executor.control_python, home + "/sdk-entry.py"])
        config_path = shlex.quote(home + "/sdk-config.json")
        await executor.write_private_text(
            home + "/sdk-python",
            f'#!/bin/sh\nexec {command} --python {config_path} "$@"\n',
            executable=True,
        )
        await executor.write_private_text(
            home + "/sdk-env.sh", f'eval "$({command} --shell {config_path})"\n'
        )

    async def _before_turn(self, lease: _Lease, context: RequestContext) -> None:
        self._refresh_context(lease, context)
        lease.context = await self.product_tools.turn_context(lease.spec, context)
        control = self._control(lease.spec, context)
        endpoint = SandboxEndpoint.model_validate(
            await lease.executor.manager.ensure(control, lease.executor.files)
        )
        if endpoint.sandbox_id != lease.executor.endpoint.sandbox_id:
            raise CodexRpcError("Execution instance changed; reattach the conversation")
        workspace = await lease.executor.manager.workspace(
            control, lease.executor.files
        )
        if isinstance(lease.executor.workspace, SandboxWorkspace):
            if not isinstance(workspace, SandboxWorkspace):
                raise CodexRpcError("Execution transport changed; reattach")
            lease.executor.workspace.refresh_binding(workspace)
        elif not isinstance(workspace, ActorWorkspace) or (
            workspace.transport != lease.executor.workspace.transport
            or workspace.working_dir != lease.executor.workspace.working_dir
        ):
            raise CodexRpcError("Actor execution binding changed; reattach")
        lease.executor.endpoint = endpoint
        self._remember_secret(lease, endpoint.api_key)
        if lease.sdk is not None and not lease.sdk.active:
            await lease.sdk.close()
            await self._start_sdk(lease)

    def _refresh_context(self, lease: _Lease, context: RequestContext) -> None:
        self._authorize(lease, context)
        lease.context = replace(
            context, preparation_revision=lease.context.preparation_revision
        )

    async def _external_task(
        self,
        lease: _Lease,
        notification: ExternalTaskNotification,
        context: RequestContext,
    ) -> None:
        self._refresh_context(lease, context)
        correlation = notification.correlation
        if correlation is None:
            return
        if correlation.conversation_id != lease.spec.conversation_id or (
            correlation.cluster is not None
            and platform_cluster_route(correlation.cluster)
            != platform_cluster_route(context.x_cluster)
        ):
            raise PermissionError("Platform receipt belongs to another execution scope")
        out_id = correlation.to_out_id()
        if await asyncio.to_thread(lease.ledger.unresolved, out_id):
            await lease.ledger.accept_verified_receipt(
                out_id,
                SubmissionReceipt(
                    task_id=notification.task_id,
                    name="Recovered platform task",
                    status=notification.status,
                ),
            )

    async def _forward(self, lease: _Lease, request: SDKRequest) -> SDKReply:
        self._authorize(lease, lease.context)
        endpoint = lease.executor.endpoint
        token, _, base_url = await async_fetch_token(
            endpoint.base_url,
            endpoint.api_key.get_secret_value(),
            cluster=endpoint.cluster,
        )
        self._remember_secret(lease, SecretStr(token))
        async with httpx.AsyncClient(timeout=60, follow_redirects=False) as client:
            headers = {
                "Authorization": "Bearer " + token,
                "X-Cluster": endpoint.cluster,
            }
            payload = request.body
            if (
                request.method == "POST"
                and isinstance(payload, dict)
                and requires_wandb_credential(payload)
            ):
                try:
                    metadata = await client.get(
                        base_url.rstrip("/")
                        + "/nodes?names=PyroMindWandbConfigBuilderNode",
                        headers=headers,
                    )
                    metadata.raise_for_status()
                    secret = platform_wandb_credential(
                        TypeAdapter(JsonObject).validate_json(metadata.content)
                    )
                except (httpx.HTTPError, ValidationError, KeyError, ValueError):
                    raise SubmissionRejected(422) from None
                self._remember_secret(lease, secret)
                payload = bind_wandb_credential(payload, secret)
            self._authorize(lease, lease.context)
            response = await client.request(
                request.method,
                base_url.rstrip("/") + "/" + request.path.lstrip("/"),
                headers=headers,
                json=payload,
            )
        if not response.is_success:
            return SDKReply(
                response.status_code, {"error": "Platform rejected the SDK operation"}
            )
        safe = lease.secrets.mask_secrets_in_output(response.text)
        return SDKReply(
            response.status_code, TypeAdapter(JsonObject).validate_json(safe)
        )

    async def _guard(
        self, lease: _Lease, payload: JsonObject, correlation: TaskCorrelation
    ) -> None:
        self._authorize(lease, lease.context)
        workflow = payload.get("workflow")
        if not isinstance(workflow, dict):
            raise ValueError("Studio submission requires a workflow")
        preparation = "set_preparation_plan" in (lease.spec.tool_allowlist or ())
        if preparation and training_workflow(workflow):
            raise PermissionError("Training requires plan confirmation")
        if (
            not preparation
            and lease.spec.preparation_policy is not None
            and correlation.execution is None
        ):
            raise PermissionError(
                "Project submissions require an authorized task attempt"
            )
        if (
            training_workflow(workflow)
            and self.business_tools.project_reward is not None
        ):
            reward = await self.business_tools.project_reward(
                lease.spec.conversation_id, lease.context
            )
            if reward is not None:
                validate_reward_workflow(workflow, reward)
        if correlation.execution is not None:
            callback = self.product_tools.hooks.plan_submission
            if callback is None:
                raise PermissionError("Project submission authorization is unavailable")
            previous = await callback(
                lease.spec.conversation_id,
                correlation.execution.task_id,
                correlation.execution.attempt,
                lease.context,
                workflow=workflow,
            )
            if previous:
                receipt = await asyncio.to_thread(
                    lease.ledger.receipt_for, correlation.to_out_id()
                )
                if receipt is None or receipt.task_id != previous:
                    raise SubmissionUncertain(
                        "This task attempt already has a platform submission"
                    )

    async def _record(
        self, lease: _Lease, receipt: SubmissionReceipt, correlation: TaskCorrelation
    ) -> None:
        callback = self.product_tools.hooks.record_receipt
        if callback is None:
            raise PermissionError("Platform receipt registration is unavailable")
        await callback(lease.spec.conversation_id, receipt, correlation, lease.context)

    async def execute_tool(
        self,
        spec: SessionSpec,
        context: RequestContext,
        name: str,
        arguments: RpcObject,
        operation_id: str,
    ) -> RpcObject | PreparedReview:
        lease = self._leases[spec.conversation_id]
        self._authorize(lease, context)
        if lease.spec != spec or (
            spec.tool_allowlist is not None and name not in spec.tool_allowlist
        ):
            raise PermissionError("Tool policy is no longer current")
        if name in _UNSCOPED_WORKER_TOOLS:
            raise PermissionError("Worker execution requires a scoped credential proxy")
        current = replace(
            context, preparation_revision=lease.context.preparation_revision
        )
        result = await self.product_tools.execute(spec, current, name, arguments)
        if result is not None:
            return result
        control = replace(
            self._control(spec, current),
            workspace=lease.executor.workspace,
            sdk_submissions_enabled=lease.sdk is not None,
            sdk_secrets=lease.secrets,
        )
        result = await self.business_tools.execute(
            name, arguments, control, tool_call_id=operation_id
        )
        return json.loads(
            lease.secrets.mask_secrets_in_output(json.dumps(result, ensure_ascii=False))
        )

    async def release(
        self, spec: SessionSpec, context: RequestContext, *, pause: bool = True
    ) -> None:
        lease = self._leases.get(spec.conversation_id)
        if lease is None:
            return
        self._authorize(lease, context)
        lease.revoked = True
        self._leases.pop(spec.conversation_id)
        try:
            try:
                if lease.sdk is not None:
                    await lease.sdk.close()
            finally:
                await lease.bridge.close()
        finally:
            if pause:
                await lease.executor.manager.pause(
                    self._control(spec, context), lease.executor.files
                )

    async def purge(self, spec: SessionSpec, context: RequestContext) -> None:
        await self.release(spec, context)
        control = self._control(spec, context)
        await self._manager_factory(spec).delete(
            control, SessionFiles(control.workspace_root, namespace="codex-tools")
        )
