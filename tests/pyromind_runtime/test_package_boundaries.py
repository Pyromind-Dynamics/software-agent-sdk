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
    assert "runtime.validate_evaluation_submission" in bootstrap
    assert "runtime.queue_evaluation_failure" in bootstrap


def test_execution_prompts_and_eval_skill_follow_the_runtime_watch_flag() -> None:
    from pyromind_agent_server.agent_profiles.echomind_manager import (
        DEEPSEEK_PROMPTS,
        ECHOMIND_MANAGER_PROFILE,
    )

    skill = (ROOT / ".agents/skills/inference-evaluation/SKILL.md").read_text()
    for guidance in (
        DEEPSEEK_PROMPTS.execution,
        ECHOMIND_MANAGER_PROFILE.system_prompt,
        skill,
    ):
        assert guidance is not None
        assert "requires_checkpoint_watch=true" in guidance
        assert "before submitting Train with downstream Eval" not in guidance


@pytest.mark.parametrize("model", ["gpt-5", "deepseek/deepseek-v4.1-flash-1017"])
def test_project_prompts_keep_evidence_and_reply_contracts_across_phases(model):
    from pyromind_agent_server.profiles import ECHOMIND_PRODUCT_PROFILE

    profile = ECHOMIND_PRODUCT_PROFILE.for_model(model)
    execution = profile.development_product_instructions
    assert execution
    for prompt in (profile.instructions, execution):
        assert prompt.count("[[echomind:reply]]") == 1
    planning = (
        ROOT / ".agents/skills/model-evaluation-preparation/SKILL.md"
    ).read_text()
    for prompt in (planning, execution):
        assert "tasks[].inputs" in prompt
        assert "task_id" in prompt and "output_name" in prompt
    assert "standalone attachment" in execution
    assert "Stage Report Agent owns RSI HTML dashboards" in execution
    assert "register HTML" not in execution
    assert "set_iteration_plan" in execution
    assert "set_iteration_plan" not in profile.instructions
    assert "ask_user" in (profile.tool_allowlist or ())
    assert "rubric-elicitation" in (profile.skill_allowlist or ())
    assert "user's choice before Init" in profile.instructions
    assert "prepare-init.json" in planning
    assert "list_tasks_by_out_id(out_id)" in planning
    assert "prepare-init.json" not in profile.instructions
    assert "public_data/workflowPLAN.json" not in profile.instructions
    assert "public_data/workflowPLAN.json" in execution


def test_echomind_research_prompt_preserves_user_priority_and_profile_scope():
    from pyromind_agent_server.profiles import (
        DEFAULT_PRODUCT_PROFILE,
        ECHOMIND_PRODUCT_PROFILE,
    )

    profile = ECHOMIND_PRODUCT_PROFILE.for_model("gpt-6.2-sol")
    prompt = profile.instructions
    role = "You are EchoMind, a senior algorithm engineer."
    assert prompt.startswith(role)
    assert "As Codex" not in prompt
    assert "The user's instructions take precedence over guidelines" in prompt
    assert "Do not use a skill based solely on keywords" in prompt
    assert role not in (profile.development_product_instructions or "")
    assert role not in DEFAULT_PRODUCT_PROFILE.instructions
    assert role not in profile.for_model("deepseek/deepseek-v4-flash").instructions


@pytest.mark.parametrize("model", ["gpt-6.2-sol", "deepseek/deepseek-v4-flash"])
def test_echomind_preparation_routes_by_deliverable(model):
    from pyromind_agent_server.agent_profiles.echomind_manager import (
        MODEL_TRAINING_LOOP,
    )
    from pyromind_agent_server.profiles import ECHOMIND_PRODUCT_PROFILE

    profile = ECHOMIND_PRODUCT_PROFILE.for_model(model)
    prompt = " ".join(profile.instructions.split())
    assert "No skill is required" in prompt
    assert "Use read to view images directly" in prompt
    assert "Read model-evaluation-preparation from available_skills" not in prompt
    assert "dataflow_environment" not in prompt
    assert "For visual scoring" not in prompt
    assert (
        "For an explicit experiment plan, training request or Studio Init, "
        "use model-evaluation-preparation" in prompt
    )
    assert (
        "For a requested model evaluation or an authorized baseline run, "
        "use inference-evaluation" in prompt
    )
    assert "For reward design or calibration, use rubric-elicitation" in prompt
    assert MODEL_TRAINING_LOOP not in profile.instructions
    assert MODEL_TRAINING_LOOP in (profile.development_product_instructions or "")
    skill = ROOT / ".agents/skills/model-evaluation-preparation/SKILL.md"
    metadata = yaml.safe_load(skill.read_text().split("---", 2)[1])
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


def test_pre2_deployment_uses_platform_sandbox_and_mariadb() -> None:
    from pyromind_agent_server.plan_database import resolve_database_url

    manifest = (ROOT / "deploy" / "sts.yaml").read_text(encoding="utf-8")
    documents = list(yaml.safe_load_all(manifest))
    assert all(doc["metadata"]["namespace"] == "webapp-pre2" for doc in documents)
    assert not any(doc["kind"] == "Secret" for doc in documents)
    stateful_set = next(
        document for document in documents if document.get("kind") == "StatefulSet"
    )
    container = stateful_set["spec"]["template"]["spec"]["containers"][0]
    environment = {item["name"]: item.get("value") for item in container["env"]}

    assert environment["PYROMIND_HARNESS_BACKEND"] == "pi"
    assert environment["APP_ENV"] == "pre2"
    assert environment["DATABASE_BACKEND"] == "mariadb"
    names = list(environment)
    assert names.index("DATABASE_PASSWORD") < names.index("DATABASE_URL")
    password = container["env"][names.index("DATABASE_PASSWORD")]
    assert password["valueFrom"]["secretKeyRef"] == {
        "name": "software-agent-sdk-secret",
        "key": "DATABASE_PASSWORD",
    }
    url = resolve_database_url(
        {
            "DATABASE_BACKEND": environment["DATABASE_BACKEND"],
            "DATABASE_URL": environment["DATABASE_URL"].replace(
                "$(DATABASE_PASSWORD)", "test="
            ),
        }
    )
    assert url and url.drivername == "mariadb+pymysql"
    assert (url.username, url.password, url.database) == (
        "echomind",
        "test=",
        "echomind-pre",
    )
    assert url.host == "rm-6nnjw0xo97b9z3pyb.mariadb.rds.aliyuncs.com"
    assert url.port == 3306 and url.query["charset"] == "utf8mb4"
    assert environment["PYROMIND_PI_TERMINAL_BACKEND"] == "sandbox"
    assert environment["PYROMIND_CONVERSATION_RELEASE_GRACE_SECONDS"] == "300"
    assert environment["PYROMIND_SANDBOX_IDLE_DELETE_SECONDS"] == "600"
    assert environment["PYROMIND_AGENT_SANDBOX_IDLE_PAUSE_SECONDS"] == "600"


def test_pre2_ack_workspace_and_runtime_dependencies() -> None:
    deploy = ROOT / "deploy"
    storage = yaml.safe_load((deploy / "ack-storage.yaml").read_text())
    sts, service = yaml.safe_load_all((deploy / "sts.yaml").read_text())
    pod = sts["spec"]["template"]["spec"]
    container = pod["containers"][0]
    assert service["spec"]["selector"] == sts["spec"]["selector"]["matchLabels"]
    assert container["readinessProbe"]["httpGet"]["path"] == "/ready"
    assert container["image"].startswith("pyromind-registry-vpc.cn-shanghai.")
    assert pod["initContainers"][0]["image"] == container["image"]

    claim = sts["spec"]["volumeClaimTemplates"][0]["spec"]
    assert claim["storageClassName"] == storage["metadata"]["name"]
    assert storage["provisioner"] == "diskplugin.csi.alibabacloud.com"
    assert storage["parameters"]["fstype"] == "xfs"
    assert "prjquota" in storage["mountOptions"]
    assert all("hostPath" not in volume for volume in pod["volumes"])

    env = {item["name"]: item for item in container["env"]}
    assert env["OH_STORAGE_QUOTA_REQUIRED"]["value"] == "1"
    assert "OH_STORAGE_QUOTA_DEVICE" not in env
    mount = next(
        m for m in container["volumeMounts"] if m["mountPath"] == "/etc/secrets"
    )
    assert mount["readOnly"]
    secret = next(v for v in pod["volumes"] if v["name"] == mount["name"])["secret"]
    assert secret["secretName"] == "software-agent-sdk-secret"
    assert secret["items"] == [{"key": "web_secret_key", "path": "web_secret_key"}]


def test_ack_model_secrets_match_inference_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pyromind_agent_server.api.schemas import AgentLLMConfig
    from pyromind_common.tools.data_preparation.runner import build_dataflow_env

    sts = next(yaml.safe_load_all((ROOT / "deploy/sts.yaml").read_text()))
    container = sts["spec"]["template"]["spec"]["containers"][0]
    env = {item["name"]: item for item in container["env"]}
    example = (ROOT / "deploy/llm-config.env.example").read_text()
    defaults = dict(
        line.split("=", 1)
        for line in example.splitlines()
        if "=" in line and not line.startswith("#")
    )
    assert set(defaults) == {
        "LLM_MODEL",
        "LLM_BASE_URL",
        "DF_API_BASE_URL",
        "DF_MODEL_NAME",
    }
    script = (ROOT / "start_inference.sh").read_text().splitlines()
    for key, value in defaults.items():
        assert (
            f'export {key}="{value}"' in script
            or f'export {key}="${{{key}:-{value}}}"' in script
        )
    for key, value in {
        **defaults,
        "OPENAI_API_KEY": "test-main",
        "DF_API_KEY": "test-df",
    }.items():
        assert env[key]["valueFrom"]["secretKeyRef"] == {
            "name": "software-agent-sdk-secret",
            "key": key,
        }
        monkeypatch.setenv(key, value)
    assert list(env).index("DF_API_BASE_URL") < list(env).index("DF_API_URL")
    df_url = env["DF_API_URL"]["value"].replace(
        "$(DF_API_BASE_URL)", defaults["DF_API_BASE_URL"]
    )
    assert f'export DF_API_URL="{df_url}"' in script
    monkeypatch.setenv("DF_API_URL", df_url)

    llm = AgentLLMConfig()
    assert llm.api_key == "test-main"
    assert llm.base_url == defaults["LLM_BASE_URL"]
    assert llm.model == defaults["LLM_MODEL"]
    conversation = Mock()
    conversation.state.agent.llm = llm
    df = build_dataflow_env(conversation)
    assert df["DF_API_KEY"] == "test-df"
    assert df["DF_API_BASE_URL"] != llm.base_url
    assert df["DF_API_URL"] == df["DF_API_BASE_URL"] + "/chat/completions"
    assert df["DF_MODEL_NAME"] == defaults["DF_MODEL_NAME"]
    assert env["PYROMIND_SANDBOX_TYPE"]["value"] == "auto"
    assert env["PYROMIND_RUN_ARCHIVES_ENABLED"]["value"] == "1"
    assert env["PYROMIND_PUBLIC_API_BASE"]["value"] == "https://pre2-agent.pyromind.ai"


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
        "const { terminalTempRoot: terminalOutputTemp } = policy"
    )
    sandbox_initialization = tools_source.index("await createWorkspaceBashOperations(")
    conversation_tmpdir = tools_source.index("process.env.TMPDIR = terminalOutputTemp")
    assert terminal_tmp_declaration < sandbox_initialization < conversation_tmpdir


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
    rubric = (ROOT / ".agents/skills/rubric-elicitation/SKILL.md").read_text()
    assert 'dataflow_environment("vision")' in rubric
    for profile in (ECHOMIND_PRODUCT_PROFILE, selected):
        assert "model-evaluation-preparation" in (profile.skill_allowlist or ())
        assert "Studio Init" in profile.instructions
        assert 'dataflow_environment("vision")' not in profile.instructions
        assert "workflowPLAN.json" not in profile.instructions
        assert "training_validation" not in profile.instructions
        execution = profile.development_product_instructions
        assert execution and "get_available_gpu" in execution
        assert "public_data/workflowPLAN.json" in execution
        assert "retry the ledger update without resubmitting" in execution
        assert 'run_checkpoint_eval(operation="watch")' in execution
        assert "managed=true" in execution
        assert "every saved checkpoint" in execution
        assert "Never substitute terminal scoring" in execution
    assert "set_preparation_plan" in selected.instructions
    assert "frozen-reward-evaluation" not in selected.instructions
    assert selected.development_product_instructions
    assert "set_preparation_plan" not in selected.development_product_instructions
    assert "frozen-reward-evaluation" in selected.development_product_instructions
    assert DEFAULT_PRODUCT_PROFILE.development_product_instructions is None
    assert "set_preparation_plan" in ECHOMIND_PRODUCT_PROFILE.instructions
    assert "frozen-reward-evaluation" not in ECHOMIND_PRODUCT_PROFILE.instructions
    execution = ECHOMIND_PRODUCT_PROFILE.development_product_instructions
    assert execution and "frozen-reward-evaluation" in execution
    assert "set_preparation_plan" not in execution
    assert "rubric-elicitation" in (ECHOMIND_PRODUCT_PROFILE.skill_allowlist or ())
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
        "validate_workflow_dsl",
        "submit_workflow",
        "training_analysis",
        "product_versions",
        "set_iteration_plan",
    }
    assert set(ECHOMIND_PRODUCT_PROFILE.development_skill_allowlist or ()) == {
        "model-evaluation-preparation",
        "rubric-elicitation",
        "data-processing",
        "inference-evaluation",
        "avi-baseline-evaluation",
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


def test_shared_execution_rules_do_not_dispatch_on_agent_or_role_names():
    names = {"echomind", "pyromind", "avi", "pcb", "init", "dataset", "train", "eval"}
    for filename in (
        "application/conversation_runtime.py",
        "application/experiments.py",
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
