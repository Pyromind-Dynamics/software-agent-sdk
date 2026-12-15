import json
import logging
from copy import deepcopy
from hashlib import sha256
from traceback import format_exception
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from pyromind_sdk.client.base import PyroMindAPIError

from pyromind_agent_server import echomind_train_backend as backend_module
from pyromind_agent_server.echomind_consolidation_references import _declared_runtime
from pyromind_agent_server.echomind_runtime_contracts import (
    RuntimeCredentialUnavailableError,
    RuntimeSubmissionNotAttemptedError,
)
from pyromind_agent_server.echomind_train_backend import PlatformTrainWorkflowBackend
from pyromind_agent_server.echomind_train_runtime import (
    TrainRuntimeExecutor,
    TrainWorkflowSpec,
)
from pyromind_common.platform.reward_worker import (
    REWARD_FACTORY_FILENAME,
    REWARD_FACTORY_SOURCE,
)
from pyromind_common.platform.workflow_replay import prepare_replay_binding
from pyromind_runtime.application.sdk_execution_metadata import portable_sdk_workflow
from pyromind_runtime.domain.context import RequestContext

from ..pyromind_runtime.test_echomind_workflow_artifacts import (
    archived_wandb_workflow as archived_wandb_workflow,
    signed_wandb_workflow as signed_wandb_workflow,
)
from .test_echomind_train_runtime import _train_fixture


@pytest.fixture
def reward_runtime(signed_wandb_workflow, monkeypatch):
    directory, original_spec, store = signed_wandb_workflow
    entry = "/workspace/frozen/content/studio_entry.py:studio_reward"
    secret = "synthetic-judge-key-for-test"
    transport = {
        "nodes": [
            {
                "id": "reward",
                "data": {
                    "nodeType": "RewardItemBuilderCustomNode",
                    "config": {
                        "name": "quality",
                        "weight": 0.5,
                        "entry": (
                            "/workspace/frozen/training-runtime/"
                            f"{REWARD_FACTORY_FILENAME}:build_reward"
                        ),
                        "kwargs": json.dumps(
                            {
                                "entry": entry,
                                "environment": {
                                    "DF_API_KEY": secret,
                                    "DF_API_URL": "https://judge.test/v1",
                                    "DF_API_BASE_URL": "https://judge.test/v1",
                                    "DF_MODEL_NAME": "frozen-judge",
                                },
                            }
                        ),
                    },
                },
            },
            {
                "id": "train",
                "data": {
                    "nodeType": "ModelTrainGRPONode",
                    "config": {"output_path": "/workspace/research/train"},
                },
            },
        ],
        "edges": [],
    }
    portable = portable_sdk_workflow(transport)
    manifest = b'{"judge_kind":"hybrid"}'
    manifest_path = "/workspace/frozen/content/manifest.json"
    assets = {manifest_path: manifest}
    binding = prepare_replay_binding(
        portable,
        workflow_templates={"nodes[1].data.config.output_path": "{output_uri}"},
        original_inputs={"output_uri": "/workspace/research/train"},
        output_uri="/workspace/echomind/{project_id}/{graph_run_id}/{stage_run_id}/train",
        assets={manifest_path: sha256(manifest).hexdigest()},
    )
    previous = store.load_workflow_execution_requests()["archived-request"]
    receipt, _ = store.save_workflow_execution_request(
        previous.model_copy(update={"workflow": portable, "replay_binding": binding}),
        expected_revision=previous.revision,
    )
    reference = _declared_runtime(receipt, read_asset=assets.__getitem__)
    candidate = reference["runtime_candidate"]
    assert isinstance(candidate, dict)
    spec = TrainWorkflowSpec.model_validate(
        {
            **original_spec.model_dump(),
            "wandb_credential_task_id": None,
            "workflow": candidate["workflow"],
            "workflow_templates": candidate["workflow_templates"],
            "output_uri": "/workspace/runtime/train",
            "reward_credential_task_id": candidate["reward_credential_task_id"],
            "asset_sha256": binding.assets,
            "template_values": {
                "project_id": "project",
                "output_uri": "/workspace/runtime/train",
            },
        }
    )
    client = Mock()
    client.studio.create.return_value.task_id = 42
    monkeypatch.setattr(backend_module, "_client", lambda **_: client)
    reader = AsyncMock(return_value=transport)
    monkeypatch.setattr(backend_module, "read_accepted_workflow", reader)
    storage = Mock()
    storage.read.side_effect = lambda path: assets["/workspace" + path]
    monkeypatch.setattr(backend_module, "build_runtime_storage", lambda **_: storage)
    return SimpleNamespace(
        backend=PlatformTrainWorkflowBackend(conversations_dir=directory),
        spec=spec,
        transport=transport,
        portable=portable,
        entry=entry,
        secret=secret,
        store=store,
        receipt=receipt,
        reference=reference,
        client=client,
        reader=reader,
        assets=assets,
        context=RequestContext(
            user_id="owner",
            x_cluster=spec.cluster,
            authorization="Bearer owner-session",
        ),
    )


def test_frozen_reward_reference_restores_only_transport_credentials(
    reward_runtime, caplog
):
    case = reward_runtime
    assert case.reference["runtime_candidate"]["reward_credential_task_id"] == "10237"
    assert case.secret not in json.dumps(case.reference)
    assert (
        case.backend.submit_workflow(spec=case.spec, request_context=case.context)
        == "42"
    )
    submitted = case.client.studio.create.call_args.args[0].workflow
    config = submitted["nodes"][0]["data"]["config"]
    assert config == case.transport["nodes"][0]["data"]["config"]
    assert case.spec.workflow["nodes"][0]["data"]["config"]["entry"] == case.entry
    assert case.secret not in str(case.store.load_workflow_execution_requests())
    assert case.secret not in str(case.spec)
    assert case.secret not in caplog.text

    def rejected(_request):
        logging.getLogger("pyromind_sdk").error("Rejected Reward: %s", case.secret)
        raise PyroMindAPIError(message=case.secret, status_code=400)

    case.client.studio.create.side_effect = rejected
    with pytest.raises(PyroMindAPIError) as failure:
        case.backend.submit_workflow(spec=case.spec, request_context=case.context)
    assert case.secret not in "".join(format_exception(failure.value))
    assert case.secret not in caplog.text


@pytest.mark.parametrize("change", ["node", "entry", "factory", "environment"])
def test_frozen_reward_rejects_mismatched_factory(reward_runtime, change):
    case = reward_runtime
    source = deepcopy(case.transport)
    node = source["nodes"][0]
    config = node["data"]["config"]
    if change == "node":
        node["id"] = "other-reward"
    elif change == "entry":
        parameters = json.loads(config["kwargs"])
        parameters["entry"] = "/workspace/different.py:studio_reward"
        config["kwargs"] = json.dumps(parameters)
    elif change == "factory":
        config["entry"] = "/workspace/custom.py:build_reward"
    else:
        parameters = json.loads(config["kwargs"])
        parameters["environment"]["PYTHONPATH"] = "/workspace/foreign"
        config["kwargs"] = json.dumps(parameters)
    case.reader.return_value = source
    with pytest.raises(RuntimeSubmissionNotAttemptedError, match="Reward factory"):
        case.backend.submit_workflow(spec=case.spec, request_context=case.context)
    case.client.studio.create.assert_not_called()


def test_frozen_reward_waits_for_the_source_owner_session(reward_runtime):
    case = reward_runtime
    with pytest.raises(
        RuntimeCredentialUnavailableError, match="owner's Studio session"
    ):
        case.backend.submit_workflow(spec=case.spec, request_context=None)
    case.reader.assert_not_awaited()
    case.client.studio.create.assert_not_called()


def test_verified_code_reward_does_not_require_credentials(reward_runtime):
    case = reward_runtime
    path = "/workspace/frozen/content/manifest.json"
    manifest = b'{"judge_kind":"code"}'
    binding = case.receipt.replay_binding.model_copy(
        update={"assets": {path: sha256(manifest).hexdigest()}}
    )
    receipt = case.receipt.model_copy(update={"replay_binding": binding})
    reference = _declared_runtime(receipt, read_asset=lambda _: manifest)
    candidate = reference["runtime_candidate"]
    assert isinstance(candidate, dict)
    assert "reward_credential_task_id" not in candidate
    spec = case.spec.model_copy(
        update={"reward_credential_task_id": None, "asset_sha256": {}}
    )
    assert case.backend.submit_workflow(spec=spec, request_context=None) == "42"
    case.reader.assert_not_awaited()
    config = case.client.studio.create.call_args.args[0].workflow["nodes"][0]["data"][
        "config"
    ]
    assert config["entry"] == case.entry and config["kwargs"] == ""


def test_replay_restores_pinned_code_reward_adapter_without_judge(reward_runtime):
    case = reward_runtime
    factory = f"/workspace/frozen/training-runtime/{REWARD_FACTORY_FILENAME}"
    case.assets["/workspace/frozen/content/manifest.json"] = b'{"judge_kind":"code"}'
    case.assets[factory] = REWARD_FACTORY_SOURCE.encode()
    spec = case.spec.model_copy(
        update={
            "reward_credential_task_id": None,
            "asset_sha256": {
                path: sha256(data).hexdigest() for path, data in case.assets.items()
            },
        }
    )
    assert case.backend.submit_workflow(spec=spec, request_context=None) == "42"
    case.reader.assert_not_awaited()
    graph = case.client.studio.create.call_args.args[0].workflow
    config = graph["nodes"][0]["data"]["config"]
    assert config["entry"] == f"{factory}:build_reward"
    assert json.loads(config["kwargs"]) == {"entry": case.entry, "environment": {}}
    nodes = portable_sdk_workflow(graph)["nodes"]
    assert isinstance(nodes, list) and nodes[0] == case.portable["nodes"][0]
    case.assets[factory] = b"changed"
    with pytest.raises(RuntimeSubmissionNotAttemptedError, match="asset changed"):
        case.backend.submit_workflow(spec=spec, request_context=None)
    assert case.client.studio.create.call_count == 1


def test_reward_failure_status_cannot_echo_transport_secrets(reward_runtime, caplog):
    case = reward_runtime
    case.client.studio.get_task.return_value = Mock(
        status="Failed", error_message=case.secret, task_id="42"
    )
    result = case.backend.query_task(
        task_id="42", spec=case.spec, request_context=case.context
    )
    assert result.status == "failed" and case.secret not in result.message
    assert case.secret not in caplog.text


def test_train_runtime_carries_the_frozen_reward_task_reference(tmp_path):
    root = tmp_path / "projects"
    _, context, task = _train_fixture(root)
    context = context.model_copy(
        update={
            "node": context.node.model_copy(
                update={
                    "config": {
                        **context.node.config,
                        "reward_credential_task_id": "10237",
                    }
                }
            )
        }
    )
    backend = Mock()
    backend.find_task_by_name.return_value = None
    backend.submit_workflow.return_value = "42"
    executor = TrainRuntimeExecutor(projects_root=str(root), backend=backend)
    executor.submit(context, task)
    assert (
        backend.submit_workflow.call_args.kwargs["spec"].reward_credential_task_id
        == "10237"
    )
