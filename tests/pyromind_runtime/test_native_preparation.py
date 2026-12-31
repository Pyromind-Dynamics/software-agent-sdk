"""Real Pi calls with model responses supplied by a local streaming server."""

import asyncio
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import httpx
import pytest
import yaml
from aiohttp import web
from aiohttp.test_utils import TestServer

from harness_adapter.pi_adapter import PiAdapter
from harness_adapter.pi_adapter.business_tools import execute_validation_tool
from pyromind_agent_server.api.router import create_product_router
from pyromind_agent_server.profiles import ECHOMIND_PRODUCT_PROFILE
from pyromind_common.sdk.workspace.local import LocalWorkspace
from pyromind_common.tools.workflow.dsl_to_xyflow import convert_dsl_to_xyflow
from pyromind_runtime.application.conversation_runtime import ConversationRuntime
from pyromind_runtime.application.versions import Versions
from pyromind_runtime.domain.commands import (
    CreateProjectCommand,
    InputResponseCommand,
    UserMessageCommand,
)
from pyromind_runtime.domain.content import JsonObject, TextContent
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.experiment_plans import ResearchHypothesis
from pyromind_runtime.domain.preparation import (
    BaselineInputs,
    BaselineScore,
    PreparationBaseline,
)
from pyromind_runtime.infrastructure.file_artifact_snapshots import (
    FileArtifactSnapshots,
)
from pyromind_runtime.infrastructure.sqlite_version_store import SQLiteVersionStore
from pyromind_runtime.ports.harness import DelegatedRole, SessionSpec

from .test_preparation import (
    preparation_setup as preparation_setup,
    ready_request as ready_request,
)
from .test_product_api import _app
from .test_workflow_execution import FakeSubmission


def stream(
    tool=None, arguments=None, call="call", *, text="Plan submitted for review."
):
    delta = (
        {
            "tool_calls": [
                {
                    "index": 0,
                    "id": call,
                    "type": "function",
                    "function": {"name": tool, "arguments": json.dumps(arguments)},
                }
            ]
        }
        if tool
        else {"content": text}
    )
    chunks = [
        {"choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {},
                    "finish_reason": "tool_calls" if tool else "stop",
                }
            ]
        },
    ]
    return web.Response(
        text="".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
        + "data: [DONE]\n\n",
        content_type="text/event-stream",
    )


@pytest.mark.parametrize("handoff", [{}, {"objective": "Plan the audit"}])
async def test_relay_survives_approved_project_start(
    preparation_setup, tmp_path, register_model_gateway, handoff
):
    store, _, _ = preparation_setup
    requests = []
    plan = {
        "entry_task_id": "inspect",
        "plan": {
            "goal": "Inspect training inputs",
            "resources": [
                {
                    "id": "source",
                    "name": "Source",
                    "storage_path": "/workspace/source.jsonl",
                }
            ],
            "stages": [{"id": "data", "kind": "dataset", "name": "Data"}],
            "tasks": [
                {
                    "id": "inspect",
                    "kind": "distribution_analysis",
                    "name": "Distribution",
                    "stage_id": "data",
                    "inputs": [{"name": "train_data", "resource_id": "source"}],
                    "outputs": [{"name": "distribution_stats", "kind": "annotation"}],
                }
            ],
        },
    }

    async def respond(request):
        body = await request.json()
        if not body.get("tools"):
            return stream(text='{"continue":false,"next_action":""}')
        requests.append(body)
        match len(requests):
            case 1:
                return stream("handoff_to_platform", handoff, "delegate")
            case 2:
                return stream("set_preparation_plan", plan, "plan")
            case 3:
                return stream(text="[[echomind:reply]]Review the data audit.")
            case 4:
                return stream(
                    "handoff_to_main", {"summary": "Two incompatible schemas"}, "return"
                )
            case _:
                return stream(text="[[echomind:reply]]The input schemas differ.")

    root = tmp_path / "conversations"
    adapter = PiAdapter(root, terminal_backend="os-sandbox")
    runtime = ConversationRuntime(root, adapter, preparation_store=store)
    adapter.set_preparation_handler(
        runtime.preparation_call, runtime.preparation_revision
    )
    adapter.set_plan_validation_handler(
        runtime.validate_plan_content,
        task_update=runtime.prepare_plan_task_update,
        assets=runtime.get_project_assets,
        patch=runtime.patch_workflow_plan,
    )
    adapter.set_external_wait_provider(runtime.pending_external_tasks)
    adapter.set_turn_settlement_provider(runtime.can_settle_turn)
    api = _app(tmp_path, runtime)
    profile = ECHOMIND_PRODUCT_PROFILE
    api.include_router(create_product_router(profile))
    llm = web.Application()
    llm.router.add_post("/v1/chat/completions", respond)
    try:
        async with (
            TestServer(llm) as server,
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=api),
                base_url="http://test",
                headers={"x-pyromind-debug-user-id": "42", "x-cluster": "test"},
            ) as client,
        ):
            base_url = str(server.make_url("/v1"))
            register_model_gateway(base_url)
            created = await client.post(
                profile.route_prefix,
                json={
                    "llm": {"model": "mock", "base_url": base_url},
                    "message": "Audit the input distribution.",
                },
            )
            assert created.status_code == 201, created.text
            cid = created.json()["conversation_id"]
            resource = f"{profile.route_prefix}/{cid}"

            async def settled(turns):
                async with asyncio.timeout(20):
                    while True:
                        snapshot = (await client.get(f"{resource}/snapshot")).json()
                        if len(requests) >= turns and snapshot["status"] != "running":
                            return snapshot
                        await asyncio.sleep(0.03)

            ready = await settled(3)
            assert ready["preparation"]["phase"] == "ready"
            assert "Review the data audit." in json.dumps(ready["timeline"])
            assert ready.get("project") is None
            assert len(requests) == 3
            assert await runtime._release(cid, reason="test-reload")
            approved = await client.post(
                f"{resource}/commands",
                json={
                    "type": "create_project",
                    "command_id": "approve",
                    "expected_preparation_revision": ready["preparation"]["revision"],
                },
            )
            assert approved.status_code == 202, approved.text
            completed = await settled(5)
            assert "The input schemas differ." in json.dumps(completed["timeline"])
            roles = {
                item["name"]: item.get("agent_role")
                for item in completed["timeline"]
                if item["kind"] == "operation"
            }
            assert roles["handoff_to_platform"] == "main"
            assert roles["set_preparation_plan"] == "platform"
            assert roles["handoff_to_main"] == "platform"
            messages = [
                item for item in completed["timeline"] if item["kind"] == "message"
            ]
            assert all(
                "agent_role" not in m for m in messages if m["role"] != "assistant"
            )
            for text, expected in (
                ("Review the data audit.", "platform"),
                ("The input schemas differ.", "main"),
            ):
                reply = next(m for m in messages if text in json.dumps(m))
                assert reply.get("agent_role") == expected
            assert len(requests) == 5
            tools = [
                {tool["function"]["name"] for tool in req["tools"]} for req in requests
            ]
            assert (
                "handoff_to_platform" in tools[0]
                and "set_preparation_plan" not in tools[0]
            )
            assert (
                "set_preparation_plan" in tools[1] and "submit_workflow" not in tools[1]
            )
            assert {"handoff_to_main", "record_plan_task"} <= tools[3]
            skill = (
                Path(__file__).resolve().parents[2]
                / ".agents/skills/research-methodology/SKILL.md"
            )
            _, header, body = skill.read_text(encoding="utf-8").split("---", 2)
            description = yaml.safe_load(header)["description"]
            for turn in (0, 4):
                assert "label_studio_project" not in tools[turn]
                delegate = next(
                    tool["function"]
                    for tool in requests[turn]["tools"]
                    if tool["function"]["name"] == "handoff_to_platform"
                )
                assert delegate["description"] == (
                    "Transfer control to the platform agent. "
                    "Conversation context is shared automatically."
                )
                schema = delegate["parameters"]
                assert set(schema["properties"]) == {"objective"}
                assert not schema.get("required")
                messages = requests[turn]["messages"]
                prompt = messages[0]["content"]
                assert "dataset-labeling" in prompt
                assert "<name>research-methodology</name>" in prompt
                assert description in prompt
                assert body.strip() not in prompt
                assert "rubric-elicitation" not in prompt
                assert "handoff_to_platform" not in prompt
                assert "system_reminder" not in json.dumps(messages)
            for turn in (1, 3):
                assert {"label_studio_project", "validate_workflow_dsl"} <= tools[turn]
                history = json.dumps(requests[turn]["messages"])
                assert "Audit the input distribution." in history
                assert ("Plan the audit" in history) == bool(handoff)
                prompt = requests[turn]["messages"][0]["content"]
                assert "data-processing" in prompt and "label-studio" in prompt
                assert "model-evaluation-preparation" in prompt
                assert "inference-evaluation" in prompt
                assert "rubric-elicitation" not in prompt
                # Keep reference examples out of the initial platform prompt.
                assert "from review_cards import" not in prompt
                assert "stage_iteration_score(" not in prompt
                assert 'dataflow_environment("vision")' not in prompt
            assert "set_preparation_plan" not in tools[3]
            assert (
                "handoff_to_platform" in tools[4] and "record_plan_task" not in tools[4]
            )
            assert profile.session_relay
            relay = profile.session_relay
            prepare = requests[0]["messages"][0]["content"]
            experiment = requests[4]["messages"][0]["content"]
            assert relay.system_prompt in prepare and relay.system_prompt in experiment
            assert relay.preparation_instructions in prepare
            assert "delegate the reviewable plan to the platform engineer" in prepare
            assert "separate confirmation in the UI" in prepare
            assert "platform engineer" not in experiment.lower()
            assert relay.development_instructions not in prepare
            assert relay.development_instructions in experiment
            assert relay.preparation_instructions not in experiment
            for turn in (1, 3):
                platform = requests[turn]["messages"][0]["content"]
                assert relay.execution_instructions in platform
                assert "Summarize an unapproved draft for UI confirmation" in platform
                assert relay.system_prompt not in platform
            main = json.dumps(requests[4]["messages"])
            assert (
                "Audit the input distribution" in main
                and "Two incompatible schemas" in main
            )
            assert "distribution_stats" not in main
    finally:
        await runtime.close()


@pytest.mark.parametrize(
    ("concurrent_edit", "encoded_plan"), [(False, False), (True, False), (False, True)]
)
async def test_single_plan_tool_after_question_and_stale_model_request(
    preparation_setup,
    ready_request,
    tmp_path,
    monkeypatch,
    concurrent_edit,
    encoded_plan,
):
    store, owner, policy = preparation_setup
    context = RequestContext(user_id=owner.user_id, profile_id=owner.profile_id)
    if encoded_plan:
        plan = ready_request.plan.model_copy(
            update={
                "goal": "x" * (1024 * 1024),
                "hypotheses": (ResearchHypothesis(claim="Imbalanced labels"),),
                "open_questions": ("Is recall stable?",),
            }
        )
        ready_request = ready_request.model_copy(update={"plan": plan})
    captured = []
    request_started, release = asyncio.Event(), asyncio.Event()

    async def respond(request):
        payload = await request.json()
        captured.append(payload)
        if len(captured) == 1:
            return stream(
                "ask_user",
                {
                    "questions": [
                        {"id": "scope", "prompt": "Which data?", "options": []}
                    ]
                },
                "question",
            )
        if len(captured) == 2:
            request_started.set()
            await release.wait()
            arguments = ready_request.model_dump(mode="json")
            if encoded_plan:
                # A provider may serialize the plan and lift optional fields.
                for key in ("hypotheses", "open_questions"):
                    arguments[key] = arguments["plan"].pop(key)
                arguments["plan"] = json.dumps(arguments["plan"])
            return stream("set_preparation_plan", arguments, "plan-first")
        if concurrent_edit and len(captured) == 3:
            return stream(
                "set_preparation_plan",
                ready_request.model_dump(mode="json"),
                "plan-latest",
            )
        return stream()

    app = web.Application(client_max_size=2 * 1024 * 1024)
    app.router.add_post("/v1/chat/completions", respond)
    monkeypatch.setenv("OPENAI_API_KEY", "local-test-key")
    root = tmp_path / "conversations"
    adapter = PiAdapter(root, terminal_backend="os-sandbox")
    runtime = ConversationRuntime(
        root, adapter, default_harness_id="pi", preparation_store=store
    )
    adapter.set_preparation_handler(
        runtime.preparation_call, runtime.preparation_revision
    )
    try:
        async with TestServer(app) as server:
            await runtime.create_conversation(
                SessionSpec(
                    conversation_id=owner.conversation_id,
                    user_id=owner.user_id,
                    profile_id=owner.profile_id,
                    workspace_root=str(root / owner.conversation_id),
                    user_input_enabled=True,
                    tool_allowlist=("ask_user", "set_preparation_plan"),
                    delegated_roles=(DelegatedRole(name="eval"),),
                    preparation_policy=policy,
                    model_configuration={
                        "model": "eval-test-model",
                        "base_url": str(server.make_url("/v1")),
                        "api_key": "local-test-key",
                    },
                ),
                context,
            )
            await runtime.submit_command(
                owner.conversation_id,
                UserMessageCommand(
                    command_id="start", content=(TextContent(text="Evaluate data"),)
                ),
                context,
            )
            async with asyncio.timeout(20):
                while not (
                    snapshot := await runtime.get_snapshot(
                        owner.conversation_id, context
                    )
                ).pending_inputs:
                    await asyncio.sleep(0.01)
                await runtime.submit_command(
                    owner.conversation_id,
                    InputResponseCommand.model_validate(
                        {
                            "command_id": "answer",
                            "request_id": snapshot.pending_inputs[0].request_id,
                            "status": "answered",
                            "answers": [{"question_id": "scope", "text": "All"}],
                        }
                    ),
                    context,
                )
                await request_started.wait()
                if concurrent_edit:
                    store.invalidate(owner, "newer-input")
                release.set()
                while (
                    await runtime.get_preparation(owner.conversation_id, context)
                ).phase != "ready":
                    await asyncio.sleep(0.01)
            ready = store.get(owner)
            assert ready.plan == ready_request.plan
            assert ready.revision == (4 if concurrent_edit else 3)
            assert store.project(owner) is None
            names = {tool["function"]["name"] for tool in captured[0]["tools"]}
            assert names == {"ask_user", "set_preparation_plan"}
            answer = json.loads(captured[1]["messages"][-1]["content"])
            assert set(answer) == {"status", "answers"}
            properties = next(
                tool["function"]["parameters"]["properties"]
                for tool in captured[0]["tools"]
                if tool["function"]["name"] == "set_preparation_plan"
            )
            assert set(properties) == {
                "plan",
                "entry_task_id",
                "training_method",
                "reward_approval_id",
                "baseline_run_id",
                "route_evidence",
            }
            assert "start_execution" not in json.dumps(captured[0]["tools"])
            if concurrent_edit:
                assert "Review context changed" in json.dumps(captured[2]["messages"])
    finally:
        release.set()
        await runtime.close()


async def test_reward_review_freezes_the_approved_bytes_and_registers_once(
    preparation_setup, ready_request, tmp_path, monkeypatch
):
    store, owner, policy = preparation_setup
    scope = owner.conversation_id
    context = RequestContext(
        user_id=owner.user_id, profile_id=owner.profile_id, x_cluster="test-cluster"
    )
    calls = []

    async def respond(request):
        calls.append(await request.json())
        if len(calls) == 1:
            return stream("review_reward_cases", review_arguments, "review")
        if len(calls) == 2:
            answer = json.loads(calls[-1]["messages"][-1]["content"])
            assert answer["status"] == "approved"
            return stream(
                "set_preparation_plan",
                {
                    **ready_request.model_dump(mode="json"),
                    "training_method": "rubric_rl",
                    "reward_approval_id": answer["approval_id"],
                },
                "plan",
            )
        return stream()

    review_arguments: JsonObject = {
        "candidate_directory": "candidate",
        "judge_kind": "code",
        "requirements": "Python 3.12",
    }
    app = web.Application()
    app.router.add_post("/v1/chat/completions", respond)
    monkeypatch.setenv("OPENAI_API_KEY", "local-test-key")
    root = tmp_path / "conversations"
    snapshots = FileArtifactSnapshots(tmp_path / "storage")
    version_store = SQLiteVersionStore(tmp_path / "versions.sqlite")
    versions = Versions(version_store, snapshots)
    submission = FakeSubmission()
    adapter = PiAdapter(root, terminal_backend="os-sandbox")
    runtime = ConversationRuntime(
        root,
        adapter,
        default_harness_id="pi",
        preparation_store=store,
        versions=versions,
        workflow_submission=submission,
    )
    adapter.set_preparation_handler(
        runtime.preparation_call,
        runtime.preparation_revision,
        runtime.preparation_review,
    )
    try:
        async with TestServer(app) as server:
            await runtime.create_conversation(
                SessionSpec(
                    conversation_id=scope,
                    user_id=owner.user_id,
                    profile_id=owner.profile_id,
                    workspace_root=str(root / scope),
                    user_input_enabled=True,
                    tool_allowlist=(
                        "ask_user",
                        "set_preparation_plan",
                        "review_reward_cases",
                    ),
                    development_tool_allowlist=("read",),
                    delegated_roles=(DelegatedRole(name="eval"),),
                    preparation_policy=policy,
                    model_configuration={
                        "model": "eval-test-model",
                        "base_url": str(server.make_url("/v1")),
                        "api_key": "local-test-key",
                    },
                ),
                context,
            )
            candidate = root / scope / "public_data/rubric_work/candidate"
            candidate.mkdir(parents=True)
            original_task = "Return the classification and a supporting reason.\n"
            for name, content in {
                "task_prompt.md": original_task,
                "rubric.json": json.dumps(
                    {
                        "items": [{"criterion": "Reason matches evidence"}],
                        "aggregation": "Mean",
                    }
                ),
                "reward.py": (
                    "def studio_reward(completions, **kwargs):\n"
                    "    return [1.0] * len(completions)\n"
                    "def parse_record(record):\n    return record\n"
                    "def score_case(case, response):\n    return 1.0\n"
                ),
            }.items():
                (candidate / name).write_text(content, encoding="utf-8")

            baseline = PreparationBaseline(
                run_id="init",
                status="completed",
                cluster="test-cluster",
                output_dir="/out",
                predictions_sha256="1" * 64,
                sample_ids=("case-1",),
                request=BaselineInputs(
                    source_path="/source",
                    dataset_path="/eval.jsonl",
                    dataset_sha256="a" * 64,
                    model_path="base",
                    task_prompt=original_task,
                    dataset_mapping={},
                ),
            )
            current = store.get(owner)
            store.save(
                owner,
                current.model_copy(update={"baseline": baseline}),
                current.revision,
            )
            html = "<p>Supported reason</p>"
            (candidate.parent / "case.html").write_text(html)
            raw = json.dumps(
                {
                    "baseline_run_id": "init",
                    "predictions_sha256": "1" * 64,
                    "cases": [
                        {
                            "case_id": "case-1",
                            "overall_score": 1,
                            "html_artifact": {
                                "path": "public_data/rubric_work/case.html",
                                "sha256": hashlib.sha256(html.encode()).hexdigest(),
                            },
                            "criteria": [
                                {
                                    "id": "reason",
                                    "label": "Reason matches evidence",
                                    "levels": ["pass", "fail"],
                                    "machine_level": "pass",
                                    "reason": "Supported reason",
                                }
                            ],
                        }
                    ],
                }
            )
            (candidate.parent / "batch.json").write_text(raw)
            review_arguments.update(
                batch_path="public_data/rubric_work/batch.json",
                batch_sha256=hashlib.sha256(raw.encode()).hexdigest(),
            )
            (candidate / "calibration_review.json").write_text(
                json.dumps(
                    [
                        {
                            "case_id": "case-1",
                            "score": 1,
                            "predictions_sha256": "1" * 64,
                            "summary": "Supported reason, user agreed.",
                        }
                    ]
                )
            )

            with pytest.raises(PermissionError):
                await runtime.preparation_review(
                    scope,
                    "review_reward_cases",
                    review_arguments,
                    "foreign",
                    replace(context, profile_id="foreign"),
                )

            await runtime.submit_command(
                scope,
                UserMessageCommand(
                    command_id="start-reward", content=(TextContent(text="Review"),)
                ),
                context,
            )
            async with asyncio.timeout(20):
                while not (
                    snapshot := await runtime.get_snapshot(scope, context)
                ).pending_inputs:
                    await asyncio.sleep(0.01)
                pending = snapshot.pending_inputs[0]
                assert pending.presentation is not None
                task_summary, criteria, _ = pending.presentation.content
                assert isinstance(task_summary, TextContent)
                assert isinstance(criteria, TextContent)
                assert original_task.strip() in task_summary.text
                assert "Reason matches evidence" in criteria.text
                state = store.get(owner)
                assert state.reward_review is not None and state.approved_reward is None
                unapproved_id = state.reward_review.bundle.approval_id
                with pytest.raises(ValueError, match="user-approved"):
                    await runtime.preparation_call(
                        scope,
                        "set_preparation_plan",
                        {
                            **ready_request.model_dump(mode="json"),
                            "training_method": "rubric_rl",
                            "reward_approval_id": unapproved_id,
                        },
                        replace(context, preparation_revision=state.revision),
                    )

                (candidate / "task_prompt.md").write_text(
                    "Edited draft", encoding="utf-8"
                )
                await runtime.submit_command(
                    scope,
                    InputResponseCommand.model_validate(
                        {
                            "command_id": "approve-current-review",
                            "request_id": pending.request_id,
                            "status": "answered",
                            "answers": [
                                {"question_id": "case-1", "option_id": "correct"},
                                {
                                    "question_id": "reward_bundle",
                                    "option_id": "approve",
                                },
                            ],
                        }
                    ),
                    context,
                )
                while True:
                    state = store.get(owner)
                    snapshot = await runtime.get_snapshot(scope, context)
                    if state.phase == "ready" and snapshot.status != "running":
                        break
                    await asyncio.sleep(0.01)
            command = CreateProjectCommand(
                command_id="create-reward-project",
                expected_preparation_revision=state.revision,
            )

            def unavailable(*args, **kwargs):
                raise OSError("version store temporarily unavailable")

            with monkeypatch.context() as patch:
                patch.setattr(version_store, "reserve_version", unavailable)
                with pytest.raises(OSError, match="temporarily unavailable"):
                    await runtime.submit_command(scope, command, context)
                assert runtime._store(scope).permits_tool("review_reward_cases")
            with monkeypatch.context() as patch:
                patch.setattr(snapshots, "verify", unavailable)
                receipt = await runtime.submit_command(scope, command, context)
                assert receipt.status == "completed"
                assert not runtime._store(scope).permits_tool("review_reward_cases")
                assert await runtime.submit_command(scope, command, context) == receipt
            project = await runtime.get_project(scope, context)
            assert project is not None and project.reward_bundle is not None
            snapshot_ref = project.reward_bundle.snapshot
            assert (
                snapshots.path(
                    snapshot_ref.storage_ref + "/task_prompt.md", context
                ).read_text()
                == original_task
            )
            ledger = versions.project(scope, context, create=False)
            assert ledger is not None
            (version,) = version_store.list_versions(ledger.id)
            (run,) = version_store.list_runs(ledger.id)
            assert version.logical_key == "reward_bundle"
            assert version.manifest.storage_ref == snapshot_ref.storage_ref
            assert version.producer_run_id == run.id
            assert run.spec.kind == "rubric_calibration"
            assert "reward_bundle" not in project.plan.model_dump_json()
            assert await runtime.project_reward(scope, context) == project.reward_bundle
            score = BaselineScore(
                run_id="score",
                output_dir="/score",
                status="completed",
                reward_directory=snapshot_ref.storage_ref,
                reward_manifest_sha256=project.reward_bundle.manifest_digest,
            )
            scored = store.get(owner).model_copy(
                update={"baseline": baseline.model_copy(update={"scoring": score})}
            )
            warmup = scored.model_copy(
                update={
                    "training_method": "sft",
                    "plan_history": scored.archive_active_plan(),
                    "reward_approval_id": None,
                }
            )
            assert warmup.reward_for_plan() == project.reward_bundle
            for change in (
                {"plan_history": ()},
                {"baseline": baseline},
                {"approved_reward": None},
            ):
                assert warmup.model_copy(update=change).reward_for_plan() is None
            dsl = (
                f'reward = RewardItemBuilderCustomNode(name="rubric", '
                f'entry="{project.reward_bundle.studio_entry}", weight=1.0)\n'
                "config = RewardConfigBuilderNode(reward_item_1=reward.reward_item)\n"
                "train = ModelTrainGRPONode(reward_config=config.reward_config)\n"
            )
            workflow = convert_dsl_to_xyflow(dsl)
            assert await runtime.validate_training_reward(scope, workflow, context) == {
                "reward_bundle": version.id
            }
            supervised = (
                'reader = DatasetConfigBuilderVisionNode(image_field="images", '
                'user_prompt_field="prompt", assistant_response_field="response")\n'
                "dataset = DatasetConfigBuilderNode("
                "dataset_kind_config=reader.dataset_kind_config, "
                'train_data_path="/workspace/data/train.jsonl")\n'
                "warmup = ModelTrainSFTNode(dataset_config=dataset.dataset_config)\n"
            )
            assert await runtime.validate_training_reward(
                scope, convert_dsl_to_xyflow(supervised), context
            ) == {"reward_bundle": version.id}
            for invalid in (
                supervised + "extra = ModelTrainGRPONode()\n",
                supervised.replace("ModelTrainSFTNode", "ModelTrainGRPONode"),
                supervised.replace('image_field="images"', 'image_field="prompt"'),
                supervised.replace(
                    "dataset_config=", 'reward_config="x", dataset_config='
                ),
            ):
                with pytest.raises(ValueError, match="Reward Custom Entry"):
                    await runtime.validate_training_reward(
                        scope, convert_dsl_to_xyflow(invalid), context
                    )
            weighted = convert_dsl_to_xyflow(dsl.replace("weight=1.0", "weight=0.5"))
            assert await runtime.validate_training_reward(scope, weighted, context) == {
                "reward_bundle": version.id
            }
            factory = convert_dsl_to_xyflow(
                dsl.replace(
                    project.reward_bundle.studio_entry,
                    "/workspace/train/pyromind_reward_worker.py:build_reward",
                )
            )
            factory["nodes"][0]["data"]["config"]["kwargs"] = json.dumps(
                {"entry": project.reward_bundle.studio_entry, "environment": {}}
            )
            assert await runtime.validate_training_reward(scope, factory, context) == {
                "reward_bundle": version.id
            }
            factory["nodes"][0]["data"]["config"]["kwargs"] = json.dumps(
                {"entry": "/workspace/other.py:score", "environment": {}}
            )
            with pytest.raises(ValueError, match="Reward Custom Entry"):
                await runtime.validate_training_reward(scope, factory, context)
            wrong_weight = convert_dsl_to_xyflow(
                dsl.replace("weight=1.0", "weight=0.0")
            )
            with pytest.raises(ValueError, match="positive weight"):
                await runtime.submit_versioned_workflow(
                    scope, "bad-training", wrong_weight, None, context
                )
            validation = await execute_validation_tool(
                LocalWorkspace(working_dir=str(candidate)),
                {"dsl": dsl.replace("weight=1.0", "weight=0.0")},
                context,
                project.reward_bundle,
            )
            assert validation["is_error"] and validation["details"]["valid"] is False
            wrong_entry = convert_dsl_to_xyflow(
                dsl.replace(
                    project.reward_bundle.studio_entry, "/workspace/other.py:score"
                )
            )
            with pytest.raises(ValueError, match="Reward Custom Entry"):
                await runtime.validate_training_reward(scope, wrong_entry, context)
            await runtime.submit_versioned_workflow(
                scope, "bound-training", workflow, dsl, context
            )
            training = next(
                run
                for run in version_store.list_runs(ledger.id)
                if run.request_key == "tool:bound-training"
            )
            assert training.spec.inputs["reward_bundle"] == version.id
    finally:
        await runtime.close()
