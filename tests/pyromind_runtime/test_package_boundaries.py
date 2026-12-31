import ast
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import httpx
import pytest
import yaml
from fastapi.dependencies.models import Dependant
from fastapi.routing import APIRoute

from harness_adapter.pi_adapter.business_tool_host import (
    PyromindBusinessToolHost,
    ToolExecutionContext,
    _ToolConversationFacade,
)
from pyromind_agent_server.api.echomind_projects import (
    router as echomind_projects_router,
)
from pyromind_agent_server.api.evaluation_runs import (
    create_evaluation_runs_router,
    get_evaluation_storage,
)
from pyromind_agent_server.api.router import create_product_router
from pyromind_agent_server.dependencies import check_session_api_key
from pyromind_common.tools.data_preparation.evaluation_submit import (
    DfSubmitEvaluationAction,
)
from pyromind_common.tools.data_preparation.inference import InferenceOptions
from pyromind_common.tools.data_preparation.platform_submit import (
    DfSubmitPipelineAction,
)
from pyromind_common.tools.workflow.validate_workflow_dsl import (
    ValidateWorkflowDslAction,
)
from pyromind_runtime.application.event_projection import ProductEventProjector
from pyromind_runtime.application.snapshot_projector import SnapshotProjector
from pyromind_runtime.domain.capabilities import HarnessCapabilities
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.events import HarnessEvent
from pyromind_runtime.domain.preparation import PREPARATION_REVIEW_TOOLS
from pyromind_runtime.domain.snapshot import ConversationSnapshot


ROOT = Path(__file__).resolve().parents[2]


def test_evaluation_auth_boundary_is_separate_from_product_api() -> None:
    def dependency_calls(dependant: Dependant):
        yield dependant.call
        for dependency in dependant.dependencies:
            yield from dependency_calls(dependency)

    for route in create_evaluation_runs_router().routes:
        assert isinstance(route, APIRoute)
        calls = set(dependency_calls(route.dependant))
        assert get_evaluation_storage in calls
        assert check_session_api_key not in calls

    snapshot = next(
        route
        for route in create_product_router().routes
        if isinstance(route, APIRoute) and route.path.endswith("/snapshot")
    )
    assert check_session_api_key in dependency_calls(snapshot.dependant)


def test_echomind_debug_adoption_routes_use_product_authentication() -> None:
    routes = [
        route
        for route in echomind_projects_router.routes
        if isinstance(route, APIRoute)
        and route.path.endswith(("/debug-candidates", "/debug-adoption"))
    ]
    assert len(routes) == 3
    for route in routes:
        dependencies = {dep.call for dep in route.dependant.dependencies}
        assert check_session_api_key in dependencies


@pytest.mark.parametrize("env", ["pre", "pre2", "prod"])
def test_evaluation_validation_shares_submission_route_and_identity(
    tmp_path, monkeypatch, env
):
    monkeypatch.setenv("APP_ENV", "pre2" if env == "prod" else "prod")
    route = "test-cluster" if env == "prod" else f"test-cluster#{env}"
    context = ToolExecutionContext(
        conversation_id="test-conversation",
        workspace_root=tmp_path,
        request_context=RequestContext(
            user_id="test",
            authorization="Bearer test-token",
            cookie="auth_token=test-cookie",
            x_cluster=route,
        ),
        model_configuration={},
    )
    host = PyromindBusinessToolHost(
        [], skills_directory=ROOT / ".agents/skills", pipeline_runs=Mock()
    )
    params = host._evaluation_params(context)
    requests = []

    def post(url, **kwargs):
        requests.append((url, kwargs["headers"]))
        return httpx.Response(200, json={"success": True, "data": {"valid": True}})

    monkeypatch.setattr(httpx, "post", post)
    result = params["inference_handler"].validator(
        ValidateWorkflowDslAction(dsl="# workflow: test"),
        _ToolConversationFacade(context),
    )
    assert result.valid is True
    assert params["env"] == env and params["cluster"] == "test-cluster"
    prefix = "" if env == "prod" else f"{env}-"
    assert requests[0][0] == (
        f"https://{prefix}api-portal.pyromind.ai/std2/studio_api/api/workflows/dsl/validate"
    )
    headers = requests[0][1]
    assert headers["x-cluster"] == params["headers"]["x-cluster"] == route
    assert headers["authorization"] == "Bearer test-token"
    assert headers["cookie"] == "auth_token=test-cookie"


def test_activity_timestamp_flows_through_generic_event_contract() -> None:
    occurred_at = datetime(2026, 9, 15, tzinfo=UTC)
    event = ProductEventProjector().project(
        "conversation-1",
        HarnessEvent(
            session_id="native-session-1",
            type="status.changed",
            payload={"status": "running"},
            occurred_at=occurred_at,
        ),
    )
    assert event is not None
    projector = SnapshotProjector()
    snapshot = projector.reduce(
        ConversationSnapshot(
            conversation_id="conversation-1", capabilities=HarnessCapabilities()
        ),
        event.model_copy(update={"seq": 1}),
    )
    assert snapshot.updated_at == occurred_at
    delayed = event.model_copy(
        update={"seq": 2, "occurred_at": datetime(2026, 9, 14, tzinfo=UTC)}
    )
    assert projector.reduce(snapshot, delayed).updated_at == occurred_at


def _imports(package_root: Path) -> set[str]:
    imported: set[str] = set()
    for path in package_root.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
    return imported


def test_runtime_has_no_server_or_harness_dependencies() -> None:
    imports = _imports(ROOT / "pyromind-runtime" / "pyromind_runtime")
    forbidden = (
        "fastapi",
        "openhands",
        "harness_adapter",
        "pyromind_agent_server",
        "agentgenome",
    )
    assert not any(name.startswith(forbidden) for name in imports)


def test_conversation_read_routes_use_shared_runtime() -> None:
    source = (
        ROOT / "pyromind-agent-server/pyromind_agent_server/api/router.py"
    ).read_text()
    tree = ast.parse(source)
    for route_name, runtime_method in (
        ("get_snapshot", "get_snapshot"),
        ("list_summaries", "list_summaries"),
        ("stream_events", "authorize_event_stream"),
    ):
        route = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.AsyncFunctionDef) and node.name == route_name
        )
        calls = {
            node.func.attr
            for node in ast.walk(route)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        }
        assert runtime_method in calls
        if route_name == "stream_events":
            assert "get_snapshot" not in calls


def test_adapter_does_not_depend_on_pyromind_server() -> None:
    imports = _imports(ROOT / "harness-adapter" / "harness_adapter")
    assert not any(name.startswith("pyromind_agent_server") for name in imports)


def test_evaluation_model_sources_stay_out_of_harness_and_tool_protocol() -> None:
    assert "model_source" not in InferenceOptions.model_fields
    assert "model_source" not in DfSubmitPipelineAction.model_fields
    preparation_nodes = {"CloneAndCacheModel", "DownloadAndCacheModel"}
    for path in (ROOT / "harness-adapter/harness_adapter").rglob("*.py"):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                assert node.attr != "model_source", str(path)
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert node.value not in preparation_nodes, str(path)


def test_preflight_bindings_are_owned_by_the_runtime() -> None:
    imports = _imports(ROOT / "harness-adapter" / "harness_adapter")
    for module in ("native_evaluation_delivery", "model_artifact_bindings"):
        assert f"pyromind_runtime.application.{module}" not in imports
    bootstrap = (
        ROOT / "pyromind-agent-server/pyromind_agent_server/bootstrap.py"
    ).read_text()
    assert "runtime.validate_workflow_plan" in bootstrap
    assert "runtime.prepare_plan_task_update" in bootstrap
    assert "runtime.get_project_assets" in bootstrap
    assert "runtime.validate_evaluation_submission" in bootstrap
    assert "runtime.queue_evaluation_failure" in bootstrap


def test_watch_protocol_is_loaded_from_the_evaluation_skill() -> None:
    from pyromind_agent_server.profiles import ECHOMIND_PRODUCT_PROFILE

    skill = (ROOT / ".agents/skills/inference-evaluation/SKILL.md").read_text()
    assert "requires_checkpoint_watch=true" in skill
    assert "before submitting Train with downstream Eval" not in skill
    assert 'run_checkpoint_eval(operation="watch")' in skill
    assert "managed=true" in skill
    assert "不得用终端算分" in skill
    assert "inference-evaluation" in (
        ECHOMIND_PRODUCT_PROFILE.development_skill_allowlist or ()
    )


@pytest.mark.parametrize("model", ["gpt-5", "deepseek/deepseek-v4.1-flash-1017"])
def test_project_prompts_keep_evidence_and_reply_contracts_across_phases(model):
    from pyromind_agent_server.profiles import ECHOMIND_PRODUCT_PROFILE

    profile = ECHOMIND_PRODUCT_PROFILE.for_model(model)
    execution = profile.development_product_instructions
    assert execution
    for prompt in (profile.instructions, execution):
        assert prompt.count("[[echomind:reply]]") == 1
        assert prompt.count("## Intermediate commentary") == 1
        assert "Keep human decisions with the user" in prompt
        assert "tasks[].inputs" not in prompt
        assert "workflowPLAN.json" not in prompt
        assert "set_iteration_plan" not in prompt
        assert "requires_checkpoint_watch" not in prompt
        assert "register HTML" not in prompt
    skills = ROOT / ".agents/skills"
    planning = (skills / "model-evaluation-preparation/SKILL.md").read_text()
    assert "tasks[].inputs" in planning
    assert "task_id" in planning and "output_name" in planning
    assert (
        "用户要求的独立附件" in (skills / "inference-evaluation/SKILL.md").read_text()
    )
    assert "set_iteration_plan" in planning
    workflow = (skills / "workflow-execution/SKILL.md").read_text()
    assert "record_plan_task" in planning and "record_plan_task" in workflow
    assert "get_project_assets" in workflow
    assert "without inferring a workbench reauthorization step" in workflow
    dataset = (skills / "data-processing/SKILL.md").read_text()
    assert "独立小样路径" in dataset and "run_pipeline_locally" in dataset
    assert "原始全量路径" in dataset and "prepare_pipeline" in dataset
    assert "当前尝试登记 `business_status=failed`" in dataset
    assert "同一任务登记 `attempt+1` 和 `business_status=in_progress`" in dataset
    assert (
        "看板由 Stage Report Agent 负责"
        in (skills / "stage-dashboard/SKILL.md").read_text()
    )
    assert "ask_user" in (profile.tool_allowlist or ())
    assert "rubric-elicitation" not in (profile.skill_allowlist or ())
    assert "prepare-init.json" in planning
    assert "list_tasks_by_out_id(out_id)" in planning
    assert "prepare-init.json" not in profile.instructions
    assert "public_data/workflowPLAN.json" in planning


@pytest.mark.parametrize("model", ["gpt-6.2-sol", "deepseek/deepseek-v4-flash"])
def test_main_prompt_keeps_autonomy_and_approval_scope_across_phases(model):
    from pyromind_agent_server.profiles import ECHOMIND_PRODUCT_PROFILE

    profile = ECHOMIND_PRODUCT_PROFILE.for_model(model)
    relay = profile.session_relay
    assert relay is not None
    assert ECHOMIND_PRODUCT_PROFILE.session_relay is not None
    assert relay.system_prompt == ECHOMIND_PRODUCT_PROFILE.session_relay.system_prompt
    main = " ".join(relay.system_prompt.split())
    assert main.startswith("You are EchoMind, a senior algorithm engineer.")
    assert "Autonomy and persistence" in main and "Coding Style" in main
    assert "complete work that is already authorized" in main
    assert "Make reasonable, reversible assumptions" in main
    assert "Advice and planning alone do not authorize execution" in main
    assert "Keep human decisions with the user" in main
    assert "permission_guidance" not in main
    assert main.count("[[echomind:reply]]") == 1
    assert main.count("## Intermediate commentary") == 1
    preparation = " ".join(relay.preparation_instructions.split())
    assert "analyze baseline evidence" in preparation
    assert "delegate the reviewable plan to the platform engineer" in preparation
    assert (
        "Starting a saved plan requires separate confirmation in the UI" in preparation
    )
    assert "ask_user" not in preparation
    assert "only to the active plan" in relay.development_instructions
    assert "analyze new baseline evidence" in relay.development_instructions
    assert "under the active plan" in relay.development_instructions
    assert "next-round plan saved for UI confirmation" in relay.development_instructions
    for detail in ("platform", "train and eval"):
        assert detail not in main.lower()
        assert preparation.lower().count(detail) == 1
        assert detail not in relay.development_instructions.lower()
    for stage in (relay.preparation_instructions, relay.development_instructions):
        prompt = f"{main} {stage}".lower()
        for detail in (
            "handoff",
            "set_preparation_plan",
            "set_iteration_plan",
            "baseline evaluation",
            "engineering judgment",
            "move forward once",
            "system_reminder",
        ):
            assert detail not in prompt
    assert "unapproved draft" in relay.execution_instructions
    platform = " ".join(relay.execution_instructions.split())
    assert "When handoff_to_main is available" in platform
    assert "Return new baseline evidence for Main to analyze" in platform
    assert "When Main delegates a new or revised plan, save it" in platform
    assert "When handoff_to_main is unavailable" in platform
    assert "experiment's validity" in platform and "supporting evidence" in platform
    assert "unless new evidence" in platform
    assert "reply directly to the user when requested" in platform
    assert "Main owns the user-facing technical answer" not in platform
    for summary in (
        relay.compaction_instructions,
        relay.execution_compaction_instructions,
    ):
        assert "superseded status" in summary and "next action" in summary
        assert "requirements from hypotheses" in summary
    assert "uncertain submissions" in relay.execution_compaction_instructions
    assert "completed checks" in relay.execution_compaction_instructions
    for prompt in (profile.instructions, profile.development_product_instructions):
        assert prompt and "permission_guidance" not in prompt
        assert "handoff_to_platform" not in prompt
        assert "handoff_to_main" not in prompt
        assert "# Engineering judgment" not in prompt


@pytest.mark.parametrize("model", ["gpt-6.2-sol", "deepseek/deepseek-v4-flash"])
def test_echomind_research_prompt_preserves_user_priority_and_profile_scope(model):
    from pyromind_agent_server.profiles import (
        DEFAULT_PRODUCT_PROFILE,
        ECHOMIND_PRODUCT_PROFILE,
    )

    profile = ECHOMIND_PRODUCT_PROFILE.for_model(model)
    role = "You are EchoMind, a senior algorithm engineer."
    assert profile.replace_default_prompt
    assert not DEFAULT_PRODUCT_PROFILE.replace_default_prompt
    assert role not in DEFAULT_PRODUCT_PROFILE.instructions
    for prompt in (profile.instructions, profile.development_product_instructions):
        assert prompt and prompt.startswith(role)
        assert "As Codex" not in prompt
        assert "Explore promising" in prompt
        assert "hypotheses" in prompt
        assert "functions.exec" not in prompt
        if model == "gpt-6.2-sol":
            assert "The user's instructions take precedence over guidelines" in prompt
            assert "Do not use a skill based solely on keywords" in prompt
            assert "Do not invent requirements" in prompt


@pytest.mark.parametrize("model", ["gpt-6.2-sol", "deepseek/deepseek-v4-flash"])
def test_echomind_loads_domain_guidance_on_demand(model):
    from pyromind_agent_server.profiles import ECHOMIND_PRODUCT_PROFILE

    profile = ECHOMIND_PRODUCT_PROFILE.for_model(model)
    relay = profile.session_relay
    assert relay is not None
    assert "research-methodology" in relay.skill_allowlist
    main = " ".join(relay.system_prompt.split())
    assert (
        "read research-methodology at its listed location in the first tool batch"
        in main
    )
    assert "Use read to inspect images directly" in profile.instructions
    for prompt, skills in (
        (profile.instructions, profile.skill_allowlist),
        (profile.development_product_instructions, profile.development_skill_allowlist),
    ):
        assert skills and prompt
        assert "load relevant skills on demand" in prompt
        assert "dataflow_environment" not in prompt
        assert "For visual scoring" not in prompt
        assert "rubric-elicitation" not in skills
        assert "rubric-elicitation" not in prompt
        for name in (
            "model-evaluation-preparation",
            "inference-evaluation",
            "research-methodology",
        ):
            assert name in skills
            assert name not in prompt
            path = ROOT / ".agents/skills" / name / "SKILL.md"
            metadata = yaml.safe_load(path.read_text().split("---", 2)[1])
            assert metadata["name"] == name
            assert metadata["description"]
            if name == "model-evaluation-preparation":
                assert "明确要求" in metadata["description"]
                assert "核对数据" not in metadata["description"]


def test_evaluation_routes_delegate_to_product_runtime() -> None:
    route = ROOT / "pyromind-agent-server/pyromind_agent_server/api/evaluation_runs.py"
    tree = ast.parse(route.read_text(encoding="utf-8"), filename=str(route))
    imports = {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module
    }
    assert not imports.intersection(
        {
            "pyromind_runtime.infrastructure.file_product_store",
            "pyromind_runtime.application.pipeline_runs",
            "pyromind_agent_server.external_task_registry",
        }
    )
    imported_names = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }
    assert {
        "EvaluationAnnotationService",
        "EvaluationLockRegistry",
        "PyromindEvaluationStorage",
    }.isdisjoint(imported_names)
    assert "build_evaluation_storage" in imported_names
    calls = {
        node.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "get_product_runtime"
    }
    assert {
        "load_evaluation_annotations",
        "save_evaluation_annotations",
        "read_evaluation_report",
        "export_evaluation_annotations",
    } <= calls


def test_pyromind_start_scripts_use_composed_server_entrypoint() -> None:
    for script_name in ("start.sh", "start_inference.sh"):
        script = (ROOT / script_name).read_text(encoding="utf-8")
        assert (
            "python -m pyromind_agent_server" in script
            or '"${server_python}" -m pyromind_agent_server' in script
        )
        assert "python -m openhands.agent_server" not in script
        assert "from openhands." not in script


def test_inference_start_defaults_to_platform_sandbox_for_pi_terminal() -> None:
    script = (ROOT / "start_inference.sh").read_text(encoding="utf-8")

    assert 'export APP_ENV="${APP_ENV:-prod}"' in script
    assert (
        "export PYROMIND_PI_TERMINAL_BACKEND="
        '"${PYROMIND_PI_TERMINAL_BACKEND:-sandbox}"' in script
    )


def test_product_image_defaults_to_os_sandbox_for_pi_terminal() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    product_stage = dockerfile.split("FROM base-image-minimal AS product", maxsplit=1)[
        1
    ]

    assert "ENV PYROMIND_PI_TERMINAL_BACKEND=os-sandbox" in product_stage


def test_local_startup_checks_platform_specific_sandbox_dependencies() -> None:
    script = (ROOT / "start_inference.sh").read_text(encoding="utf-8")

    # The checks belong to the os-sandbox backend only; the platform sandbox
    # default must not require host sandbox binaries.
    assert 'if [[ "${PYROMIND_PI_TERMINAL_BACKEND}" == "os-sandbox" ]]; then' in script
    assert "[[ ! -x /usr/bin/sandbox-exec ]]" in script
    assert "for sandbox_dependency in rg bwrap socat" in script


def test_pi_sandbox_initializes_before_using_conversation_temp_path() -> None:
    tools_source = (
        ROOT / "harness-adapter" / "pi-runtime" / "src" / "tools.ts"
    ).read_text(encoding="utf-8")

    terminal_tmp_declaration = tools_source.index(
        "const terminalOutputTemp = options.workspaceOnly"
    )
    sandbox_initialization = tools_source.index("await createWorkspaceBashOperations(")
    temp_selection = tools_source[terminal_tmp_declaration:sandbox_initialization]
    assert '"relay-staging"' in temp_selection
    assert "policy.terminalTempRoot" in temp_selection
    sandbox_tmpdir = tools_source.index("process.env.TMPDIR = runtimeTmp")
    conversation_tmpdir = tools_source.index("process.env.TMPDIR = terminalOutputTemp")
    assert terminal_tmp_declaration < sandbox_tmpdir < sandbox_initialization
    assert sandbox_initialization < conversation_tmpdir


def test_internal_workflow_lifecycle_events_never_enter_public_protocol() -> None:
    from typing import get_args

    from pyromind_runtime.application.event_projection import ProductEventProjector
    from pyromind_runtime.domain.events import HarnessEvent, ProductEventType

    for kind in ("workflow.modified", "run.finished"):
        assert kind not in get_args(ProductEventType.__value__)
        event = HarnessEvent.model_validate(
            {
                "session_id": "conversation",
                "run_id": "run",
                "type": kind,
                "payload": {},
            }
        )
        assert ProductEventProjector().project("conversation", event) is None


def test_reusable_workflow_runtime_has_no_engine_or_harness_imports() -> None:
    runtime = ROOT / "pyromind-runtime" / "pyromind_runtime"
    for relative in (
        "ports/workflows.py",
        "application/reusable_workflows.py",
        "application/conversation_runtime.py",
    ):
        tree = ast.parse((runtime / relative).read_text())
        imports = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.append(node.module)
        assert not any(
            name.split(".")[0] in {"agentgenome", "core", "harness_adapter", "fastapi"}
            for name in imports
        ), relative


def test_agentgenome_is_absent_from_runtime_dependencies_and_injection() -> None:
    adapter = ROOT / "harness-adapter"
    bootstrap = ROOT / "pyromind-agent-server/pyromind_agent_server/bootstrap.py"
    assert not (adapter / "harness_adapter/agentgenome_bridge.py").exists()
    assert "agentgenome" not in (adapter / "pyproject.toml").read_text()
    assert "agentgenome" not in (adapter / "pi-runtime/package.json").read_text()
    assert "agentgenome" not in bootstrap.read_text()
    assert (
        "genomeHostAccess" not in (adapter / "pi-runtime/src/pi-session.ts").read_text()
    )
    session = (adapter / "pi-runtime/src/pi-session.ts").read_text()
    manifest = (adapter / "pi-runtime/package.json").read_text()
    assert "@agentgenome/pi-extension" not in manifest
    for path in (adapter / "pi-runtime/src").rglob("*.ts"):
        source = path.read_text()
        assert "createGenomeExtension" not in source, path
        assert "createBridgeHost" not in source, path
        assert "provideGenomeHost" not in source, path
        assert "@agentgenome/pi-extension" not in source, path
    assert 'peer.request("workflow.invoke"' not in session
    assert "NativeClient" not in session
    assert "nativeHost" not in session


def test_subagent_lifecycle_has_no_harness_specific_product_branch() -> None:
    source = (
        ROOT / "pyromind-runtime/pyromind_runtime/application/conversation_runtime.py"
    ).read_text()
    tree = ast.parse(source)
    guard = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_has_active_subagents"
    )
    literals = {
        node.value
        for node in ast.walk(guard)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    assert literals == {"subagent", "running"}
    dockerfile = (ROOT / "Dockerfile").read_text()
    assert "COPY harness-adapter/pi-runtime/agents ./agents" in dockerfile
    assert "COPY harness-adapter/pi-runtime/scripts ./scripts" in dockerfile


def test_native_subagent_report_delivery_stays_in_adapter() -> None:
    for package in ("pyromind-runtime", "pyromind-agent-server"):
        for path in (ROOT / package).rglob("*.py"):
            source = path.read_text()
            assert "subagent-artifacts" not in source, path
            assert "public_data/subagents/" not in source, path
            assert "SubagentReports" not in source, path


def test_stage_projection_cannot_schedule_manager_turns() -> None:
    source = (
        ROOT / "pyromind-runtime/pyromind_runtime/application/snapshot_projector.py"
    )
    tree = ast.parse(source.read_text())
    handler = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "project_stage_activity"
    )
    attributes = {
        node.attr for node in ast.walk(handler) if isinstance(node, ast.Attribute)
    }
    assert not attributes & {"enqueue_manager_message", "notify_external_task", "send"}
    for path in (
        "application/delegated_execution.py",
        "application/work_queue.py",
        "infrastructure/sql_experiment_execution.py",
        "infrastructure/sql_work_queue.py",
    ):
        assert not (ROOT / "pyromind-runtime/pyromind_runtime" / path).exists()


def test_subagent_display_rpc_remains_adapter_private() -> None:
    for package in ("pyromind-runtime", "pyromind-agent-server"):
        for path in (ROOT / package).rglob("*.py"):
            source = path.read_text()
            assert "subagents:rpc:v1" not in source, path
            assert "transcriptWindow" not in source, path
            assert "subagent.progress" not in source, path


def test_generated_business_scoring_only_executes_in_cpu_worker():
    runtime = ROOT / "pyromind-runtime/pyromind_runtime"
    for path in runtime.rglob("*.py"):
        tree = ast.parse(path.read_text(), filename=str(path))
        imports = {
            node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
        }
        assert not {
            "evaluate_predictions",
            "evaluation_products",
            "frozen_business_scoring",
        }.intersection(imports)
        if path.name in {
            "checkpoint_selection.py",
            "training_evaluations.py",
            "review_tasks.py",
            "test_evaluation.py",
        }:
            calls = [
                node.func.id
                for node in ast.walk(tree)
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            ]
            assert not {"eval", "exec", "compile", "__import__"}.intersection(calls)
    from pyromind_runtime.ports.harness import SessionSpec

    assert SessionSpec.model_fields["product_instructions"].default == ""
    assert not {"inference", "evaluation", "products"}.intersection(
        DfSubmitPipelineAction.model_fields
    )
    assert {
        "operation",
        "model_path",
        "scoring_script_path",
        "manifest_path",
    } <= DfSubmitEvaluationAction.model_fields.keys()


def test_return_addresses_stay_in_the_product_contract_and_out_of_model_arguments():
    from pyromind_common.tools.workflow.submit_workflow import SubmitWorkflowAction
    from pyromind_common.tools.workflow_debug.definition import WorkflowDebugAction
    from pyromind_runtime.domain.task_correlation import TaskCorrelation
    from pyromind_runtime.ports.harness import ExternalTaskNotification

    assert "correlation" in ExternalTaskNotification.model_fields
    assert set(TaskCorrelation.model_fields) == {
        "version",
        "source",
        "conversation_id",
        "type",
        "subagent_id",
        "task_kind",
        "cluster",
        "execution",
        "origin_run_id",
        "signature",
    }
    legacy = TaskCorrelation(conversation_id="c", task_kind="workflow_run").to_out_id()
    assert not {"cluster", "execution", "origin_run_id", "signature"}.intersection(
        json.loads(legacy)
    )
    for action in (SubmitWorkflowAction, WorkflowDebugAction, DfSubmitPipelineAction):
        assert not {
            "correlation",
            "origin",
            "subagent_id",
            "signature",
            "execution",
            "origin_run_id",
        }.intersection(action.model_fields)


def test_preparation_policy_is_trusted_profile_configuration():
    from pydantic import ValidationError

    from pyromind_agent_server.api.schemas import CreateConversationRequest
    from pyromind_agent_server.profiles import (
        DEFAULT_PRODUCT_PROFILE,
        ECHOMIND_PRODUCT_PROFILE,
    )

    assert DEFAULT_PRODUCT_PROFILE.preparation_policy is None
    policy = ECHOMIND_PRODUCT_PROFILE.preparation_policy
    assert policy is not None
    roles = ECHOMIND_PRODUCT_PROFILE.delegated_roles
    assert policy.allowed_roles == ()
    assert [role.name for role in roles or ()] == ["workflow_failure_diagnosis"]
    policy = ECHOMIND_PRODUCT_PROFILE.preparation_policy
    assert policy is not None
    eval_tasks = {
        task.id: task.evaluation_target
        for node in policy.workflow_nodes
        if node.id == "eval"
        for task in node.tasks
    }
    assert eval_tasks["model_eval"] == "model"
    assert eval_tasks["analysis"] is None
    assert DEFAULT_PRODUCT_PROFILE.preparation_policy is None
    tools = set(ECHOMIND_PRODUCT_PROFILE.tool_allowlist or ())
    review_tool = "review_reward_cases"
    iteration_review = "review_iteration_reward"
    assert set(PREPARATION_REVIEW_TOOLS) == {review_tool, iteration_review}
    assert iteration_review not in tools
    assert iteration_review not in (DEFAULT_PRODUCT_PROFILE.tool_allowlist or ())
    assert iteration_review in (
        ECHOMIND_PRODUCT_PROFILE.development_tool_allowlist or ()
    )
    assert "request_reward_bundle_review" not in tools
    assert review_tool in tools
    model_id = "openrouter/deepseek/deepseek-v4-flash-0731"
    assert DEFAULT_PRODUCT_PROFILE.for_model(model_id) is DEFAULT_PRODUCT_PROFILE
    assert ECHOMIND_PRODUCT_PROFILE.for_model("gpt-5") is ECHOMIND_PRODUCT_PROFILE
    assert (
        ECHOMIND_PRODUCT_PROFILE.for_model("vendor-deepseek-v4-flash")
        is ECHOMIND_PRODUCT_PROFILE
    )
    selected = ECHOMIND_PRODUCT_PROFILE.for_model(model_id)
    assert selected is not ECHOMIND_PRODUCT_PROFILE
    assert {"sdk_describe", "sdk_query"} <= tools
    assert "run_checkpoint_eval" in tools
    assert "get_available_gpu" in tools
    planning = (
        ROOT / ".agents/skills/model-evaluation-preparation/SKILL.md"
    ).read_text()
    assert "get_available_gpu" in planning
    assert "training_validation" in planning
    assert "只读核对" in planning and "prepare-init.json" in planning
    skills = ROOT / ".agents/skills"
    assert not (skills / "rubric-elicitation/SKILL.md").exists()
    preparation_refs = skills / "model-evaluation-preparation/references"
    evaluation_refs = skills / "inference-evaluation/references"
    review = (preparation_refs / "reward-review.md").read_text()
    assert review_tool in review and iteration_review in review
    assert "reward.py" in (preparation_refs / "reward-freeze.md").read_text()
    assert "studio_reward" in (evaluation_refs / "reward-interface.md").read_text()
    assert (
        "stage_iteration_score" in (evaluation_refs / "reward-rescoring.md").read_text()
    )
    assert (
        'dataflow_environment("vision")'
        in (evaluation_refs / "visual-judge.md").read_text()
    )
    workflow = (ROOT / ".agents/skills/workflow-execution/SKILL.md").read_text()
    assert "public_data/workflowPLAN.json" in workflow
    assert "retry the ledger update without resubmitting" in workflow
    assert "every saved checkpoint" in workflow
    assert "set_preparation_plan" in planning
    for profile in (ECHOMIND_PRODUCT_PROFILE, selected):
        assert "model-evaluation-preparation" in (profile.skill_allowlist or ())
        assert "frozen-reward-evaluation" not in (profile.skill_allowlist or ())
        assert {"workflow-execution", "frozen-reward-evaluation"} <= set(
            profile.development_skill_allowlist or ()
        )
        for prompt in (profile.instructions, profile.development_product_instructions):
            assert prompt
            for detail in (
                "Studio Init",
                'dataflow_environment("vision")',
                "workflowPLAN.json",
                "training_validation",
                "get_available_gpu",
                "set_preparation_plan",
                "frozen-reward-evaluation",
                "managed=true",
            ):
                assert detail not in prompt
    assert DEFAULT_PRODUCT_PROFILE.development_product_instructions is None
    assert "rubric-elicitation" not in (ECHOMIND_PRODUCT_PROFILE.skill_allowlist or ())
    assert review_tool not in (
        ECHOMIND_PRODUCT_PROFILE.development_tool_allowlist or ()
    )
    assert review_tool not in (DEFAULT_PRODUCT_PROFILE.tool_allowlist or ())
    assert "get_project_reward" not in tools
    assert "get_project_reward" in (
        ECHOMIND_PRODUCT_PROFILE.development_tool_allowlist or ()
    )
    assert "set_preparation_plan" in tools
    assert "set_iteration_plan" not in tools
    assert "record_plan_task" not in tools
    assert "get_project_assets" not in tools
    assert not {"get_preparation", "update_preparation", "inspect_resource"} & tools
    assert {"read", "find", "grep", "write", "edit", "terminal"} <= tools
    assert not {
        "ls",
        "sandbox_create",
        "df_submit_evaluation",
        "request_experiment_task",
        "propose_runtime_resources",
        "graph_repair_proposal",
    }.intersection(tools)
    assert set(ECHOMIND_PRODUCT_PROFILE.development_tool_allowlist or ()) == {
        "sdk_describe",
        "sdk_query",
        "get_available_gpu",
        "run_checkpoint_eval",
        "read",
        "inspect_inputs",
        "find",
        "grep",
        "write",
        "edit",
        "terminal",
        "ask_user",
        "subagent",
        "get_storage_url",
        "propose_runtime_resources",
        "graph_repair_proposal",
        "get_project_reward",
        "review_iteration_reward",
        "df_submit_evaluation",
        "df_submit_pipeline",
        "df_check_progress",
        "df_stop_task",
        "label_studio_project",
        "validate_workflow_dsl",
        "submit_workflow",
        "training_analysis",
        "product_versions",
        "set_iteration_plan",
        "record_plan_task",
        "get_project_assets",
    }
    assert set(ECHOMIND_PRODUCT_PROFILE.development_skill_allowlist or ()) == {
        "model-evaluation-preparation",
        "dataset-labeling",
        "data-processing",
        "label-studio",
        "inference-evaluation",
        "avi-baseline-evaluation",
        "research-methodology",
        "frozen-reward-evaluation",
        "generate-workflow-dsl",
        "training-resource-config",
        "workflow-execution",
        "training-analysis",
        "stage-dashboard",
    }
    with pytest.raises(ValidationError):
        CreateConversationRequest.model_validate(
            {
                "llm": {"model": "test"},
                "preparation_policy": policy.model_dump(mode="json"),
            }
        )


@pytest.mark.parametrize("layout", ["source", "bundle", "configured"])
def test_preparation_checklist_resolves_from_source_bundle_or_configured_root(
    tmp_path, monkeypatch, layout
):
    from pyromind_agent_server import profiles

    package = tmp_path / "bundle" / "pyromind_agent_server" / "profiles.py"
    if layout == "source":
        package = (
            tmp_path
            / "source"
            / "pyromind-agent-server"
            / "pyromind_agent_server"
            / "profiles.py"
        )
        root = package.parents[2] / ".agents/skills"
    elif layout == "configured":
        root = tmp_path / "configured-skills"
    else:
        root = package.parents[1] / ".agents/skills"
    monkeypatch.setattr(profiles, "__file__", str(package))
    monkeypatch.delenv("PYROMIND_SKILLS_PATH", raising=False)
    if layout == "configured":
        monkeypatch.setenv("PYROMIND_SKILLS_PATH", str(root))
    policy = profiles.ECHOMIND_PRODUCT_PROFILE.preparation_policy
    assert policy is not None
    target = root / "model-evaluation-preparation/workflow-nodes.json"
    target.parent.mkdir(parents=True)
    target.write_text(policy.model_dump_json())
    assert profiles._load_preparation_policy() == policy


def test_frozen_bundle_includes_preparation_and_role_skill_assets():
    spec = ROOT / "pyromind-agent-server/pyromind_agent_server/agent-server.spec"
    function = next(
        node
        for node in ast.parse(spec.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "get_pi_skill_datas"
    )
    namespace: dict[str, Any] = {"project_root": ROOT}
    exec(
        compile(ast.Module(body=[function], type_ignores=[]), str(spec), "exec"),
        namespace,
    )
    targets = {
        (Path(target) / Path(source).name).as_posix()
        for source, target in namespace["get_pi_skill_datas"]()
    }
    assert ".agents/skills/model-evaluation-preparation/workflow-nodes.json" in targets
    assert ".agents/skills/avi-baseline-evaluation/SKILL.md" in targets
    assert ".agents/skills/research-methodology/SKILL.md" in targets


def test_execution_capabilities_are_profile_owned_and_cannot_be_model_supplied():
    from pydantic import ValidationError

    from pyromind_agent_server.profiles import (
        DEFAULT_PRODUCT_PROFILE,
        ECHOMIND_PRODUCT_PROFILE,
    )
    from pyromind_runtime.domain.preparation import PreparationPolicy

    roles = {role.name: role for role in ECHOMIND_PRODUCT_PROFILE.delegated_roles or ()}
    policy = ECHOMIND_PRODUCT_PROFILE.preparation_policy
    assert policy is not None
    assert set(roles) == {"workflow_failure_diagnosis"}
    assert roles["workflow_failure_diagnosis"].tools == ("inspect_workflow_task",)
    assert policy.allowed_roles == ()
    assert all(not node.roles for node in policy.workflow_nodes)
    assert {node.id for node in policy.workflow_nodes if node.tasks} == {
        "init",
        "dataset",
        "train",
        "eval",
    }
    assert DEFAULT_PRODUCT_PROFILE.delegated_roles is None
    assert "enqueue_task" in (ECHOMIND_PRODUCT_PROFILE.command_allowlist or ())
    for name in ("init", "dataset", "train", "eval"):
        assert not (ROOT / "harness-adapter/pi-runtime/agents" / f"{name}.md").exists()
    obsolete = {
        "request_experiment_task",
        "get_experiment_execution",
        "get_experiment_context",
        "update_experiment_context",
        "control_experiment_task",
        "read_experiment_artifact",
        "record_experiment_result",
        "record_execution_checkpoint",
    }
    assert not obsolete & set(ECHOMIND_PRODUCT_PROFILE.development_tool_allowlist or ())
    with pytest.raises(ValidationError):
        PreparationPolicy.model_validate(
            {**policy.model_dump(mode="json"), "execution_policies": {}}
        )


def test_repeat_detection_does_not_encode_profile_or_planning_policy():
    guard = (ROOT / "harness-adapter/pi-runtime/src/no-progress-guard.ts").read_text()
    for name in ("echomind", "pyromind", "set_preparation_plan", "set_iteration_plan"):
        assert name not in guard.lower()


def test_shared_execution_rules_do_not_dispatch_on_agent_or_role_names():
    names = {"echomind", "pyromind", "avi", "pcb", "init", "dataset", "train", "eval"}
    for filename in (
        "application/conversation_runtime.py",
        "application/experiments.py",
        "application/plan_execution.py",
        "application/plan_task_update.py",
        "application/project_memory.py",
        "application/snapshot_projector.py",
        "infrastructure/sql_preparation.py",
        "infrastructure/file_product_store.py",
    ):
        path = ROOT / "pyromind-runtime/pyromind_runtime" / filename
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.Compare):
                continue
            operands = [node.left, *node.comparators]
            discriminants = [
                value
                for value in operands
                if any(
                    key in ast.unparse(value).lower()
                    for key in ("role", "profile", "scenario")
                )
            ]
            literals = {
                value.value.lower()
                for value in operands
                if isinstance(value, ast.Constant) and isinstance(value.value, str)
            }
            assert not (discriminants and literals & names), (path, node.lineno)


@pytest.mark.parametrize(
    "source",
    [
        "pyromind-runtime/pyromind_runtime/application/preparation.py",
        "pyromind-common/pyromind_common/platform/workflows.py",
        "pyromind-common/pyromind_common/platform/training_data.py",
    ],
)
def test_training_input_checks_are_independent_of_agent_identity(source):
    # Input roles (dataset, model) describe the data. Agent selection belongs
    # to the profile and must not be consulted to validate a training graph.
    identity = {"profile", "profile_id", "scenario", "agent", "agent_id", "role_id"}
    for node in ast.walk(ast.parse((ROOT / source).read_text())):
        if isinstance(node, (ast.If, ast.IfExp, ast.Compare)):
            test = node if isinstance(node, ast.Compare) else node.test
            for value in ast.walk(test):
                if isinstance(value, (ast.Name, ast.Attribute)):
                    key = value.id if isinstance(value, ast.Name) else value.attr
                    assert key not in identity, (source, value.lineno)


def test_preparation_exposes_only_review_state_and_catalog():
    from pyromind_agent_server.profiles import ECHOMIND_PRODUCT_PROFILE
    from pyromind_runtime.domain.preparation import PreparationState, PreparationView

    policy = ECHOMIND_PRODUCT_PROFILE.preparation_policy
    assert policy is not None
    assert set(type(policy).model_fields) == {
        "allowed_roles",
        "workflow_nodes",
        "baseline_required_for",
        "baseline_provides",
        "training_constraints",
    }
    assert not policy.training_constraints
    legacy = type(policy).model_validate(
        policy.model_dump(exclude={"training_constraints"})
    )
    assert (
        legacy.training_constraints == {}
        and "training_constraints" not in legacy.model_dump()
    )
    from pyromind_agent_server.profiles import DEFAULT_PRODUCT_PROFILE

    tools = {
        "start_preparation_baseline",
        "get_preparation_baseline",
        "score_preparation_baseline",
    }
    assert ECHOMIND_PRODUCT_PROFILE.tool_allowlist is not None
    assert ECHOMIND_PRODUCT_PROFILE.skill_allowlist is not None
    assert tools.isdisjoint(ECHOMIND_PRODUCT_PROFILE.tool_allowlist)
    assert "validate_workflow_dsl" in ECHOMIND_PRODUCT_PROFILE.tool_allowlist
    assert {"avi-baseline-evaluation", "inference-evaluation"} <= set(
        ECHOMIND_PRODUCT_PROFILE.skill_allowlist
    )
    assert tools.isdisjoint(DEFAULT_PRODUCT_PROFILE.tool_allowlist or ())
    assert tools.isdisjoint(ECHOMIND_PRODUCT_PROFILE.development_tool_allowlist or ())
    for phase in ("collecting", "planning", "ready", "active"):
        state = PreparationState(phase=phase)
        view = PreparationView.from_state(state, policy)
        assert view.phase == phase and view.policy == policy
        assert set(view.model_dump()) == set(state.model_dump()) | {"policy"}
        assert (
            not {"policy", "facts", "missing", "evidence"} & state.model_dump().keys()
        )


def test_session_relay_is_opt_in_and_keeps_business_tools_in_execution():
    from pyromind_agent_server.profiles import (
        DEFAULT_PRODUCT_PROFILE,
        ECHOMIND_PRODUCT_PROFILE,
    )

    assert DEFAULT_PRODUCT_PROFILE.session_relay is None
    profile = ECHOMIND_PRODUCT_PROFILE
    relay = profile.session_relay
    assert relay is not None
    assert set(relay.tool_allowlist) == {
        "read",
        "inspect_inputs",
        "find",
        "grep",
        "write",
        "edit",
        "terminal",
        "ask_user",
    }
    for allowed in (profile.tool_allowlist, profile.development_tool_allowlist):
        assert allowed and set(relay.tool_allowlist).issubset(allowed)
    assert set(relay.skill_allowlist).issubset(profile.skill_allowlist or ())
    assert set(relay.skill_allowlist).issubset(
        profile.development_skill_allowlist or ()
    )
    assert "handoff_to_platform" not in relay.system_prompt
    assert "handoff_to_main" in relay.execution_instructions
    assert "handoff_to_main" not in relay.system_prompt
    assert "handoff_to_platform" not in profile.instructions
    assert "inference-evaluation" in (profile.skill_allowlist or ())
    assert "inference-evaluation" in (profile.development_skill_allowlist or ())
    assert "submit_workflow" not in (profile.tool_allowlist or ())
    assert "submit_workflow" in (profile.development_tool_allowlist or ())
    assert "dataset-labeling" in relay.skill_allowlist
    assert "rubric-elicitation" not in relay.skill_allowlist
    platform_skills = {"data-processing", "label-studio"}
    assert platform_skills.isdisjoint(relay.skill_allowlist)
    for skills in (profile.skill_allowlist, profile.development_skill_allowlist):
        assert platform_skills <= set(skills or ())
        assert "rubric-elicitation" not in (skills or ())
    for tools in (profile.tool_allowlist, profile.development_tool_allowlist):
        assert {t for t in tools or () if t.startswith("label_studio_")} == {
            "label_studio_project"
        }


def test_early_resource_scope_only_enabled_by_manager_profile():
    from pyromind_agent_server.profiles import (
        DEFAULT_PRODUCT_PROFILE,
        ECHOMIND_PRODUCT_PROFILE,
    )
    from pyromind_runtime.domain.echomind_chat import CHAT_TOOLS

    assert ECHOMIND_PRODUCT_PROFILE.create_project_on_open
    assert not DEFAULT_PRODUCT_PROFILE.create_project_on_open
    assert DEFAULT_PRODUCT_PROFILE.preparation_policy is None
    assert ECHOMIND_PRODUCT_PROFILE.tool_allowlist is not None
    assert "set_preparation_plan" in ECHOMIND_PRODUCT_PROFILE.tool_allowlist
    assert "set_preparation_plan" not in CHAT_TOOLS


def test_project_activation_is_a_command_not_a_plan_tool_capability():
    from pyromind_agent_server.profiles import ECHOMIND_PRODUCT_PROFILE
    from pyromind_runtime.domain.preparation import PREPARATION_TOOLS

    profile = ECHOMIND_PRODUCT_PROFILE
    assert "create_project" in (profile.command_allowlist or ())
    for tools in (profile.tool_allowlist, profile.development_tool_allowlist):
        assert "create_project" not in (tools or ())
    for plan_tool in PREPARATION_TOOLS.values():
        assert "start_execution" not in plan_tool.model_json_schema()["properties"]
