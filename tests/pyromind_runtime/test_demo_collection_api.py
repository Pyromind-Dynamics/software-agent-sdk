import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI

from pyromind_agent_server.api import (
    batch_sample_runs as samples,
    demo_collection as demo,
    echomind_projects as projects_api,
)
from pyromind_agent_server.config import Config
from pyromind_agent_server.echomind_acquisition import (
    AcquisitionSimulationStore,
    AcquisitionSource,
)
from pyromind_agent_server.echomind_acquisition_runtime import AcquisitionPaused
from pyromind_agent_server.echomind_acquisition_tasks import (
    EchoMindAcquisitionTaskManager,
)
from pyromind_agent_server.echomind_graph_runs import (
    GraphRunExecutionMode,
    GraphRunStore,
)
from pyromind_agent_server.echomind_projects import (
    ProjectGraph,
    ProjectInfo,
    ProjectRecord,
    ProjectStore,
)
from pyromind_agent_server.echomind_publication import PublicationStore
from pyromind_agent_server.echomind_runtime_slots import RuntimeSlotStore
from pyromind_agent_server.echomind_sandbox_storage import SandboxEvaluationStorage
from pyromind_agent_server.echomind_storage import project_directory
from pyromind_agent_server.service_context import ProductServiceContext
from pyromind_runtime.ports.storage import (
    EvaluationStorageMissingError,
    EvaluationStorageUnavailableError,
)

from .test_training_strategy import acceptance_workflow as acceptance_workflow


@pytest.fixture
async def project_client(tmp_path, monkeypatch):
    monkeypatch.setenv("APP_ENV", "dev")
    conversations = tmp_path / "conversations"
    app = FastAPI()
    app.state.config = Config(
        conversations_path=conversations,
        enable_session_api_key_auth=False,
        enable_pyromind_jwt_auth=False,
    )
    app.state.conversation_service = ProductServiceContext(
        conversations_dir=conversations
    )
    app.include_router(demo.router)
    app.include_router(samples.router)
    app.include_router(projects_api.router)
    projects = ProjectStore.for_conversations_dir(conversations)
    pid = str(uuid4())
    project = ProjectInfo(
        project=ProjectRecord(
            project_id=pid,
            conversation_id=uuid4().hex,
            name="Demo",
            description="",
            skill="test",
            owner_user_id="42",
            cluster="cn-east-1",
            lifecycle="frozen",
            active_release_id="release",
        ),
        graph=ProjectGraph(project_id=pid, graph_id=str(uuid4()), lifecycle="frozen"),
    )
    projects.save(project)
    async with httpx.AsyncClient(
        base_url="http://test",
        transport=httpx.ASGITransport(app=app),
        headers={"x-pyromind-debug-user-id": "42", "x-cluster": "cn-east-1"},
    ) as client:
        yield client, project, AcquisitionSimulationStore(projects.root)


def seed(simulations, pid, *, manual):
    return simulations.create(
        project_id=pid,
        request_id="fixture",
        requested_samples=5,
        requested_rounds=1,
        source=AcquisitionSource(
            train_uri="/workspace/train.jsonl",
            val_uri="/workspace/val.jsonl",
            image_root="/workspace/images",
        ),
        splits=["train", "val"],
        auto_start_graph_run=True,
        manual_start=manual,
    )


def selection():
    return {
        "request_id": str(uuid4()),
        "offset": 17,
        "limit": 5,
        "image_directory": "/workspace/images/",
    }


async def test_collection_requires_an_explicit_manual_seed(project_client):
    client, project, simulations = project_client
    pid = project.project.project_id
    url = f"/api/echomind/projects/{pid}/demo-collection"
    seed(simulations, str(uuid4()), manual=True)
    assert (await client.post(url, json=selection())).status_code == 404
    seed(simulations, pid, manual=False)
    assert (await client.post(url, json=selection())).status_code == 404
    assert len(simulations.list(pid)) == 1


@pytest.mark.parametrize("dataset_labels", [True, False])
async def test_selected_page_starts_one_real_tracer_runner(
    project_client, monkeypatch, dataset_labels
):
    client, project, simulations = project_client
    pid = project.project.project_id
    original = seed(simulations, pid, manual=True)
    slot = Mock(
        status="ready", active_release_id="release", batch_execution_available=True
    )
    slot.serving_inference.resource_id = "model-1"
    slot.tracer.resource_id = "tracer-1"
    slot.tracer.endpoint = "https://tracer.test"
    slot.tracer.custom_runtime_script_path = None
    slot.tracer.buffer_config.batch_size = 5
    monkeypatch.setattr(RuntimeSlotStore, "load", Mock(return_value=slot))
    monkeypatch.setattr(
        PublicationStore,
        "load_active",
        Mock(
            return_value=Mock(
                publication_mode="production",
                release_id="release",
                nodes=[
                    Mock(
                        type="dataset",
                        config={
                            "batch_label_source": "dataset",
                            "batch_validation_source": "fixed",
                        }
                        if dataset_labels
                        else {},
                    )
                ],
            )
        ),
    )
    service = Mock()
    service.provider.serving_binding.return_value = (
        Mock(endpoint="https://model.test"),
        "test",
    )
    service.provider.secret_key.return_value = "test"
    for module in (demo, projects_api):
        monkeypatch.setattr(
            module, "_runtime_slot_service", AsyncMock(return_value=service)
        )
    storage = Mock(spec=SandboxEvaluationStorage)
    monkeypatch.setattr(
        demo, "build_bound_evaluation_storage", Mock(return_value=storage)
    )
    monkeypatch.setattr(
        projects_api, "build_acquisition_storage", Mock(return_value=storage)
    )
    monkeypatch.setattr(
        projects_api, "load_tracer_admin_key", Mock(return_value="test")
    )
    monkeypatch.setattr(projects_api, "_runtime_scheduler", Mock())
    monkeypatch.setattr(
        demo.HttpTracerAcquisitionTransport, "models", Mock(return_value=["model"])
    )
    status = Mock(side_effect=AcquisitionPaused("test tracer is paused"))
    monkeypatch.setattr(demo.HttpTracerAcquisitionTransport, "status", status)

    def prepare(*, project, raw_directory, request_id, **kwargs):
        return demo.demo_expected_source(project, request_id, raw_directory)

    prepared = Mock(side_effect=prepare)
    monkeypatch.setattr(demo, "prepare_demo_source", prepared)
    monkeypatch.setattr(
        EchoMindAcquisitionTaskManager,
        "start",
        lambda self, *, runner, simulation: runner.run(simulation),
    )
    body = selection()
    url = f"/api/echomind/projects/{pid}/demo-collection"
    response = await client.post(url, json=body)
    assert response.status_code == 202
    simulation_id = response.json()["simulation_id"]
    simulation = simulations.load(project_id=pid, simulation_id=simulation_id)
    assert simulation.status == "paused" and simulation.error == "test tracer is paused"
    assert simulation.simulation_id != original.simulation_id
    assert (
        simulations.load(project_id=pid, simulation_id=original.simulation_id).status
        == "pending"
    )
    prepared.assert_called_once()
    args = prepared.call_args.kwargs
    assert (args["offset"], args["limit"], args["raw_directory"]) == (
        17,
        5,
        "/workspace/images",
    )
    assert args["seed_source"] == original.source
    assert simulation.splits == (["train"] if dataset_labels else ["train", "val"])
    assert args["fixed_validation"] == dataset_labels
    assert (args["infer"] is None) == dataset_labels
    assert service.provider.serving_binding.call_count == (0 if dataset_labels else 1)
    again = await client.post(url, json=body)
    assert again.status_code == 202 and again.json()["simulation_id"] == simulation_id
    for changed in (
        {"offset": 18},
        {"limit": 4},
        {"image_directory": "/workspace/new"},
    ):
        assert (await client.post(url, json={**body, **changed})).status_code == 409
    assert len(simulations.list(pid)) == 2
    prepared.assert_called_once()
    status.assert_called_once_with(endpoint="https://tracer.test", access_key="test")


async def test_registered_directory_uses_fixed_eval_and_all_five_training_groups(
    project_client, monkeypatch
):
    client, project, simulations = project_client
    pid = project.project.project_id
    root = simulations.projects_root
    directory = "/workspace/datasets/pcb/images"
    config = demo.PcbCollectionConfig(
        release_digest="sha256:" + "a" * 64,
        image_directory=directory,
        system_prompt="reviewed system",
        user_prompt="reviewed user",
    )
    (project_directory(root, pid) / "pcb_image_collection.json").write_text(
        config.model_dump_json()
    )
    evaluator = Mock(type="evaluator", inputs={"validation_dataset": Mock()})
    evaluator.inputs["validation_dataset"].binding.kind = "literal"
    evaluator.inputs[
        "validation_dataset"
    ].binding.value = "/workspace/datasets/eval.jsonl"
    release = Mock(
        content_sha256="sha256:" + "b" * 64,
        release_id="release",
        nodes=[
            Mock(
                type="dataset",
                config={
                    "batch_label_source": "dataset",
                    "batch_validation_source": "none",
                },
            ),
            evaluator,
        ],
    )
    monkeypatch.setattr(PublicationStore, "load_active", lambda *args: release)
    url = f"/api/echomind/projects/{pid}/demo-collection"
    assert (await client.get(url + "/config")).json() is None
    slot = Mock(
        active_release_id="release", status="ready", batch_execution_available=True
    )
    slot.tracer.custom_runtime_script_path = (
        f"/app/trigger/echomind-project-{pid}-" + "f" * 64 + ".sh"
    )
    slot.tracer.buffer_config.batch_size = 5
    monkeypatch.setattr(RuntimeSlotStore, "load", lambda *args: slot)
    release.content_sha256 = config.release_digest
    assert (await client.get(url + "/config")).json() == {"image_directory": directory}
    runtime = Mock()
    rows = [
        {
            "id": f"report_{i}",
            "images": [
                f"{directory}/report_{i}/{f}"
                for f in ("defect.jpg", "diff.jpg", "gt.jpg")
            ],
            "image_sha256": ["0" * 64] * 3,
        }
        for i in range(5)
    ]
    reader = Mock(spec=demo.PcbCollectionReader)
    runtime.recorded_workflow_storage.return_value = reader
    reader.select_pcb_groups.return_value = rows
    monkeypatch.setattr(demo, "get_product_runtime", lambda request: runtime)
    monkeypatch.setattr(demo, "build_bound_evaluation_storage", lambda **kwargs: None)
    storage = Mock()
    storage.read.side_effect = EvaluationStorageMissingError
    monkeypatch.setattr(demo, "build_evaluation_storage", lambda ctx: storage)
    launch = AsyncMock()
    monkeypatch.setattr(demo, "_launch_collection_simulation", launch)
    body = {**selection(), "image_directory": directory}
    wrong = await client.post(
        url, json={**body, "image_directory": "/workspace/datasets/other"}
    )
    assert wrong.status_code == 422
    response = await client.post(url, json=body)
    assert response.status_code == 202
    sim = simulations.load(
        project_id=pid, simulation_id=response.json()["simulation_id"]
    )
    assert sim.error is None
    assert sim.source.image_layout == "pcb_report_directory"
    assert sim.splits == ["train"]
    reader.select_pcb_groups.assert_called_once_with(
        directory, evaluator.inputs["validation_dataset"].binding.value, 17
    )
    train, val = storage.write.call_args_list
    assert [json.loads(line)["user_prompt"] for line in train.args[1].splitlines()] == [
        "reviewed user"
    ] * 5
    assert all("gt" not in json.loads(line) for line in train.args[1].splitlines())
    assert val.args[1] == b"\n"
    launch.assert_awaited_once()


@pytest.fixture
def sample_endpoint(project_client, monkeypatch):
    client, project, simulations = project_client
    pid = project.project.project_id
    runs = GraphRunStore(simulations.projects_root)
    source = "original_dataset"
    fixed_eval = "fixed_evaluation_data"
    ports = {
        name: Mock(binding=Mock(kind="run_input"), required=True)
        for name in ("source_batch", "eval")
    }
    ports["source_batch"].binding.name = source
    ports["eval"].binding.name = fixed_eval
    release = Mock(
        publication_mode="production",
        release_id="release",
        content_sha256="sha256:" + "a" * 64,
        nodes=[
            Mock(
                type="dataset",
                config={
                    "dataset_runtime": {},
                    "runtime_input_defaults": {fixed_eval: "/workspace/eval.jsonl"},
                },
                inputs=ports,
            )
        ],
    )
    monkeypatch.setattr(PublicationStore, "load_active", Mock(return_value=release))
    actor = SimpleNamespace(materialize_sample_batch=Mock())
    actor.materialize_sample_batch.side_effect = lambda **kw: (
        kw["output_root"] + "/data"
    )
    runtime = Mock()
    runtime.recorded_workflow_storage.return_value = actor
    monkeypatch.setattr(projects_api, "get_product_runtime", Mock(return_value=runtime))

    def start(
        *,
        request_id,
        project,
        published,
        inputs,
        training_strategy,
        execution_mode: GraphRunExecutionMode = "published",
    ):
        return runs.create(
            project_id=project.project.project_id,
            release_id=published.release_id,
            release_digest=published.content_sha256,
            request_id=request_id,
            training_strategy=training_strategy,
            execution_mode=execution_mode,
            trigger="manual",
            inputs=inputs,
        )

    scheduler = Mock()
    scheduler.start.side_effect = start
    monkeypatch.setattr(samples, "_runtime_scheduler", Mock(return_value=scheduler))
    body = {
        "request_id": str(uuid4()),
        "source_path": "/workspace/shared/raw/",
        "offset": 4,
        "limit": 3,
    }
    return (
        client,
        f"/api/echomind/projects/{pid}/batch-sample-runs",
        body,
        project,
        runs,
        actor.materialize_sample_batch,
        release,
    )


@pytest.mark.parametrize(
    ("direct", "bound", "sample_limit"),
    [(True, True, 4), (True, False, None), (False, False, 4)],
)
async def test_debug_samples_only_training_source(
    sample_endpoint, acceptance_workflow, monkeypatch, direct, bound, sample_limit
):
    client, _, _, project, runs, prepare, release = sample_endpoint
    record = project.project.model_copy(
        update={"lifecycle": "development", "active_release_id": None}
    )
    ProjectStore(runs.projects_root).save(
        ProjectInfo(
            project=record,
            graph=project.graph.model_copy(update={"lifecycle": "development"}),
        )
    )
    release.publication_mode = "debug"
    dataset = release.nodes[0]
    dataset.id = "source"
    holdout = "/workspace/fixed_eval.jsonl"
    config = {
        "train_runtime": {"workflow": acceptance_workflow},
        "fixed_validation_path": holdout,
    }
    port = Mock(binding=Mock(kind="node_output", node_id="source"))
    if direct:
        release.nodes.clear()
        config["direct_train_fields"] = {"image": "images"}
        port = dataset.inputs["source_batch"]
        prepare.side_effect = lambda **kw: kw["output_root"] + "/data/train.jsonl"
    release.nodes.append(
        Mock(
            type="train",
            executor="train_runtime",
            config=config,
            inputs={"train_dataset": port},
        )
    )
    monkeypatch.setattr(
        projects_api.ProjectPublicationService,
        "prepare_debug",
        Mock(return_value=release),
    )
    monkeypatch.setattr(
        projects_api, "_refresh_runtime_access_for_request", AsyncMock()
    )
    factory = Mock()
    runtime = Mock()
    if bound:
        factory.return_value = Mock(spec=SandboxEvaluationStorage)
        factory.return_value.materialize_sample_batch = prepare
        runtime.recorded_workflow_storage.return_value = None
        monkeypatch.setattr(projects_api, "get_product_runtime", lambda _: runtime)
        monkeypatch.setattr(projects_api, "build_bound_evaluation_storage", factory)
    monkeypatch.setattr(projects_api, "_runtime_scheduler", samples._runtime_scheduler)
    url = f"/api/echomind/projects/{record.project_id}/graph-runs/debug"
    body = {
        "request_id": str(uuid4()),
        "expected_contract_sha256": release.content_sha256,
        "training_strategy": "quick",
        "sample_limit": 4,
        "inputs": {"original_dataset": holdout},
    }
    assert (await client.post(url, json=body)).status_code == 422
    source = "/workspace/train.jsonl" if direct else "/workspace/images"
    body["inputs"]["original_dataset"] = source
    for invalid in ({"sample_limit": 1001}, {"training_strategy": "published"}):
        assert (await client.post(url, json={**body, **invalid})).status_code == 422
    prepare.assert_not_called()
    if sample_limit is None:
        body.pop("sample_limit")
    response = await client.post(url, json=body)
    assert response.status_code == 202, response.text
    assert response.json()["training_strategy"] == "quick"
    assert response.json()["execution_mode"] == "debug"
    if bound:
        runtime.recorded_workflow_storage.assert_not_called()
        assert factory.call_args.kwargs["write_prefixes"] == (
            f"/.pyromind-agent/{record.conversation_id}/project-batches",
        )
    request = prepare.call_args.kwargs
    assert request["source_path"] == source
    assert request["limit"] == (sample_limit or 2)
    assert request.get("train_fields") == config.get("direct_train_fields")
    assert response.json()["inputs"]["original_dataset"].startswith(
        f"/workspace/.pyromind-agent/{record.conversation_id}/project-batches/"
        f"debug/{body['request_id']}/data"
    )
    assert config["fixed_validation_path"] == holdout
    assert not runs.projects_root.joinpath(
        record.project_id, "active_release.json"
    ).exists()


async def test_quick_sample_previews_before_collection_and_binds_strategy(
    sample_endpoint, acceptance_workflow
):
    client, url, body, _, _, prepare, release = sample_endpoint
    body.update(training_strategy="quick", limit=20)
    assert (await client.post(url, json=body)).status_code == 422
    prepare.assert_not_called()
    release.nodes.append(
        Mock(type="train", config={"workflow": acceptance_workflow}, inputs={})
    )
    response = await client.get(f"{url}/preview", params={"sample_count": 20})
    assert response.status_code == 200
    assert response.json() == {
        "sample_count": 20,
        "recommended_sample_count": 2,
        "steps": 10,
        "save_steps": 10,
        "checkpoints": 1,
        "algorithm": "GRPO",
        "training_strategy": "quick",
        "filtered": True,
    }
    prepare.assert_not_called()
    response = await client.post(url, json=body)
    assert response.status_code == 202, response.text
    assert response.json()["training_strategy"] == "quick"
    body["training_strategy"] = "published"
    assert (await client.post(url, json=body)).status_code == 409
    prepare.assert_called_once()


async def test_sft_sample_defaults_follow_one_step_or_one_save(
    sample_endpoint, acceptance_workflow
):
    client, url, body, _, _, prepare, release = sample_endpoint
    acceptance_workflow["nodes"][0]["data"]["nodeType"] = "ModelTrainSFTNode"
    acceptance_workflow["nodes"][2]["data"]["config"].update(
        grad_accum=16, num_epochs=2, save_steps=240
    )
    acceptance_workflow["edges"].pop()
    release.nodes.append(
        Mock(type="train", config={"workflow": acceptance_workflow}, inputs={})
    )
    for strategy, count, steps in [("quick", 16, 1), ("published", 1920, 240)]:
        params = {"sample_count": count, "training_strategy": strategy}
        response = await client.get(f"{url}/preview", params=params)
        plan = response.raise_for_status().json()
        assert plan["recommended_sample_count"] == count
        assert plan["steps"] == plan["save_steps"] == steps
        assert plan["checkpoints"] == 1
    for strategy, size in [("quick", 1920), ("published", 1921)]:
        rejected = await client.post(
            url, json={**body, "training_strategy": strategy, "limit": size}
        )
        assert rejected.status_code == 422
    prepare.assert_not_called()
    response = await client.post(url, json={**body, "limit": 1920})
    assert response.status_code == 202, response.text
    assert prepare.call_args.kwargs["limit"] == 1920


async def test_direct_sample_binds_prepared_file_and_rejects_holdout(sample_endpoint):
    client, url, body, _, _, prepare, release = sample_endpoint
    fields = {"image_field": "images", "assistant_response_field": "gt"}
    port = Mock(binding=Mock(kind="run_input"), required=True)
    port.binding.name = "source_batch"
    release.nodes = [
        Mock(
            type="train",
            config={
                "direct_train_fields": fields,
                "direct_validation_dataset": "/workspace/eval.jsonl",
            },
            inputs={"train_dataset": port},
        )
    ]
    body["source_path"] = "/workspace/eval.jsonl"
    response = await client.post(url, json=body)
    assert response.status_code == 409
    prepare.assert_not_called()
    body["source_path"] = "/workspace/flywheel/batch_01.jsonl"
    prepare.side_effect = lambda **kw: kw["output_root"] + "/data/batch_01.jsonl"
    response = await client.post(url, json=body)
    assert response.status_code == 202, response.text
    assert prepare.call_args.kwargs["train_fields"] == fields
    assert response.json()["inputs"]["source_batch"].endswith("/data/batch_01.jsonl")


async def test_sample_range_keeps_release_inputs_and_reuses_started_run(
    sample_endpoint,
):
    client, url, body, project, runs, prepare, release = sample_endpoint
    response = await client.post(url, json=body)
    assert response.status_code == 202, response.text
    accepted = response.json()
    root = (
        f"/workspace/.pyromind-agent/{project.project.conversation_id}/project-batches/"
        f"batch-sample-runs/{body['request_id']}"
    )
    prepare.assert_called_once_with(
        source_path="/workspace/shared/raw", output_root=root, offset=4, limit=3
    )
    assert accepted["inputs"] == {
        "original_dataset": root + "/data",
        "fixed_evaluation_data": "/workspace/eval.jsonl",
    }
    assert accepted["trigger"] == "manual" and accepted["source_batch_id"] is None
    detail_url = (
        f"/api/echomind/projects/{project.project.project_id}/graph-runs/"
        f"{accepted['run_id']}"
    )
    detail = await client.get(detail_url)
    assert detail.status_code == 200, detail.text
    assert detail.json()["sample_batch"] == {
        "source_path": "/workspace/shared/raw",
        "offset": 4,
        "limit": 3,
    }
    recorded = runs.load(
        project_id=project.project.project_id, run_id=accepted["run_id"]
    )
    runs.save(
        recorded.model_copy(
            update={
                "inputs": {
                    **recorded.inputs,
                    "original_dataset": "/workspace/unmatched",
                },
            }
        )
    )
    mismatched = await client.get(detail_url)
    assert mismatched.json()["sample_batch"] is None
    runs.save(recorded)
    release.release_id = "new"
    again = await client.post(url, json=body)
    assert again.status_code == 202 and again.json()["run_id"] == accepted["run_id"]
    assert (await client.post(url, json={**body, "offset": 5})).status_code == 409
    assert len(runs.list(project.project.project_id)) == 1
    assert prepare.call_count == 1


async def test_bound_sample_unavailable_does_not_switch_storage(
    sample_endpoint, monkeypatch
):
    client, url, body, project, runs, prepare, _ = sample_endpoint
    monkeypatch.setattr(
        projects_api,
        "build_bound_evaluation_storage",
        Mock(side_effect=EvaluationStorageUnavailableError("private platform error")),
    )
    response = await client.post(url, json=body)
    assert response.status_code == 503 and "private" not in response.text
    prepare.assert_not_called()
    assert not runs.list(project.project.project_id)


async def test_sample_error_does_not_start_or_switch_release(sample_endpoint):
    client, url, body, project, runs, prepare, release = sample_endpoint
    prepare.side_effect = EvaluationStorageUnavailableError("private platform error")
    response = await client.post(url, json=body)
    assert response.status_code == 503 and "private" not in response.text
    assert not runs.list(project.project.project_id)
    release.content_sha256 = "sha256:" + "b" * 64
    assert (await client.post(url, json=body)).status_code == 409
    prepare.assert_called_once()
    assert not runs.list(project.project.project_id)


async def test_sample_rejects_invalid_input_and_unpublished_graph(sample_endpoint):
    client, url, body, project, runs, prepare, release = sample_endpoint
    for invalid in (
        {"source_path": "/workspace/raw/../models"},
        {"eval": "/workspace/override.jsonl"},
        {"limit": 1001},
        {"offset": -1},
    ):
        assert (await client.post(url, json={**body, **invalid})).status_code == 422
    release.publication_mode = "validation_only"
    assert (await client.post(url, json=body)).status_code == 409
    prepare.assert_not_called()
    release.publication_mode = "production"
    prepare.side_effect = lambda **kwargs: kwargs["output_root"]
    assert (await client.post(url, json=body)).status_code == 409
    assert not runs.list(project.project.project_id)
