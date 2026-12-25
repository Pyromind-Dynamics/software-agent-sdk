import asyncio
import json
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pyarrow as pa
import pyarrow.parquet as parquet
import pytest
from fastapi import FastAPI

from pyromind_agent_server import (
    echomind_acquisition_runtime,
    project_flywheel,
)
from pyromind_agent_server.api import echomind_projects, tracer_collections
from pyromind_agent_server.dependencies import check_session_api_key
from pyromind_agent_server.echomind_acquisition import AcquisitionSimulationStore
from pyromind_agent_server.echomind_acquisition_runtime import (
    HttpTracerAcquisitionTransport,
)
from pyromind_agent_server.echomind_batch_schedule import PlatformBatchScheduleRuntime
from pyromind_agent_server.echomind_graph_runs import GraphRunStore
from pyromind_agent_server.echomind_projects import (
    ProjectEdge,
    ProjectNode,
    ProjectNodeInput,
    ProjectNodeInputBinding,
    ProjectNodeOutput,
    ProjectStore,
)
from pyromind_agent_server.echomind_publication import PublicationStore, PublishedGraph
from pyromind_agent_server.echomind_release_management import ReleaseManager
from pyromind_agent_server.echomind_runtime_contracts import (
    ArtifactReplayRuntimeExecutor,
    ContractProbeRuntimeExecutor,
)
from pyromind_agent_server.echomind_runtime_scheduler import RuntimeGraphScheduler
from pyromind_agent_server.echomind_runtime_slots import RuntimeSlotStore
from pyromind_agent_server.echomind_sandbox_storage import SandboxEvaluationStorage
from pyromind_agent_server.echomind_storage import read_model
from pyromind_runtime.domain.batch_schedule import BatchReceipt
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.ports.storage import EvaluationStorageUnavailableError
from tests.agent_server.test_echomind_acquisition_runtime import (
    _published_platform_inputs,
)
from tests.pyromind_runtime.test_project_storage import storage_setup as storage_setup
from tests.pyromind_runtime.test_training_strategy import (
    acceptance_workflow as acceptance_workflow,
)


@pytest.fixture
def tracer_jsonl_protocol(
    tmp_path, storage_setup, monkeypatch, source_default, direct, acceptance_workflow
):
    mount, sandbox, binding, _ = storage_setup
    root, conversation = tmp_path / "projects", uuid4().hex
    project, original, slot = _published_platform_inputs(
        root,
        project_id=binding.project_id,
        conversation_id=conversation,
        fixed_validation=True,
    )
    evaluation = ProjectNode(
        id="evaluate",
        type="evaluator",
        title="Evaluate",
        executor="evaluator_runtime",
        inputs={
            "candidate_model": ProjectNodeInput(
                artifact_type="fixture",
                schema_ref="fixture",
                binding=ProjectNodeInputBinding(
                    kind="literal", value="/workspace/models/training"
                ),
            )
        },
        outputs={
            "report": ProjectNodeOutput(
                artifact_type="evaluation.report", schema_ref="fixture"
            )
        },
        config={
            "replay_artifacts": {"report": {"uri": "/workspace/reports/summary.json"}}
        },
    )
    dataset, *remaining = original.nodes
    if source_default is not None:
        dataset = dataset.model_copy(
            update={
                "config": {
                    **dataset.config,
                    "runtime_input_defaults": {"data": source_default},
                }
            }
        )
    nodes = [dataset, *remaining, evaluation]
    edges = [*original.edges, ProjectEdge(source="train", target="evaluate")]
    if direct:
        train = remaining[0]
        model = train.config["train_runtime"]["workflow"]["nodes"][0]
        model["id"] = "model"
        model["data"]["nodeType"] = "ModelConfigBuilderNode"
        acceptance_workflow["nodes"].insert(0, model)
        train.config["train_runtime"]["workflow"] = acceptance_workflow
        train.inputs["train_dataset"] = ProjectNodeInput(
            artifact_type="dataset.messages.train",
            schema_ref="fixture",
            binding=ProjectNodeInputBinding(kind="run_input", name="source_batch"),
        )
        train.config.update(
            direct_train_fields={
                "user_prompt_field": "prompt",
                "assistant_response_field": "gt",
            },
            direct_validation_dataset="/workspace/data/heldout.jsonl",
            runtime_input_defaults={"source_batch": "/workspace/history.jsonl"},
        )
        nodes = [train, evaluation]
        edges = [ProjectEdge(source="train", target="evaluate")]
    published = PublishedGraph.build(
        project_id=binding.project_id,
        release_id=str(uuid4()),
        source_graph_id=original.source_graph_id,
        source_graph_digest=original.source_graph_digest,
        runtime_requirements=original.runtime_requirements,
        promotion_policy=original.promotion_policy,
        nodes=nodes,
        edges=edges,
        published_by=binding.owner_user_id,
        publication_mode="production",
    )
    project = ProjectStore(root).save(
        project.model_copy(
            update={
                "project": project.project.model_copy(
                    update={
                        "owner_user_id": binding.owner_user_id,
                        "cluster": binding.cluster,
                        "active_release_id": published.release_id,
                    }
                ),
                "graph": project.graph.model_copy(
                    update={"nodes": nodes, "edges": edges}
                ),
            }
        )
    )
    PublicationStore(root).activate(published)
    assert slot.tracer is not None
    tracer = slot.tracer.model_copy(
        update={
            "custom_runtime_script_path": (
                f"/app/trigger/echomind-project-{binding.project_id}-{'a' * 64}.sh"
            ),
            "buffer_config": slot.tracer.buffer_config.model_copy(
                update={"batch_size": 5, "trajectory_buffer_size": 15}
            ),
        }
    )
    slot = RuntimeSlotStore(root).save(
        slot.model_copy(
            update={"active_release_id": published.release_id, "tracer": tracer}
        )
    )
    storage = SandboxEvaluationStorage(
        client=sandbox,
        binding=binding,
        write_prefixes=(f"/workspace/.pyromind-agent/{conversation}",),
    )
    source = mount / "data/samples.jsonl"
    source.parent.mkdir()
    records: list[dict[str, Any]] = [
        {"id": f"sample-{i}", "prompt": f"prompt-{i}", "gt": f"text answer {i}"}
        for i in range(12)
    ]
    records[2]["images"] = ["image.png"]
    records[3]["system_prompt"] = "Use the supplied labels."
    source.write_text("".join(json.dumps(row) + "\n" for row in records))
    (source.parent / "image.png").write_bytes(b"original-image")
    (mount / "reports").mkdir()
    (mount / "reports/summary.json").write_text(
        json.dumps(
            {
                "status": "succeeded",
                "evaluation_status": "validated",
                "report_status": "ready",
                "metrics": {"scorable_rows": 5},
                "artifacts": {},
                "validation": {},
                "badcase_count": 0,
            }
        )
    )
    data = mount / "EchoMind" / tracer.resource_id / "data"
    state = {"index": 0, "rows": []}
    requests, completed = [], []

    def metadata(index, *, ready=False):
        directory = data / "spans" / str(index)
        directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "index": index,
            "state": "ready" if ready else "collecting",
            "collected": 5 if ready else 0,
            "buffer_size": 5,
        }
        if ready:
            payload["ready_at"] = datetime.now(UTC).isoformat()
        (directory / "batch.json").write_text(json.dumps(payload))
        return directory

    metadata(0)

    def handle(request):
        requests.append(request)
        path = request.url.path
        if path == "/status":
            batches = [
                json.loads(path.read_bytes())
                for path in (data / "spans").glob("[0-9]*/batch.json")
            ]
            return httpx.Response(
                200,
                json={
                    "batch_mode": True,
                    "capacity": 15,
                    "buffer_size": 5,
                    "held": sum(item["collected"] for item in batches),
                    "current_batch_index": state["index"],
                    "collected_data_size": len(state["rows"]),
                    "inflight_count": sum(
                        item["state"] != "collecting" for item in batches
                    ),
                },
            )
        assert request.headers["Authorization"] == "Bearer test-proxy"
        if path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "test-model"}]})
        body = json.loads(request.content)
        if path == "/v1/chat/completions":
            if len(completed) == 0:
                changed = [json.loads(line) for line in source.read_text().splitlines()]
                changed[2]["gt"] = "source changed after snapshot"
                source.write_text("".join(json.dumps(row) + "\n" for row in changed))
                (source.parent / "image.png").write_bytes(b"changed-image")
            assert request.headers["X-Task-Trace"] == "true"
            state["rows"].append(
                {
                    "name": "llm.completion",
                    "rollout_id": request.headers["X-Task-ID"],
                    "attributes": "{}",
                }
            )
            if len(state["rows"]) == 5:
                directory = metadata(state["index"], ready=True)
                parquet.write_table(
                    pa.Table.from_pylist(state["rows"]),
                    directory / "spans_test.parquet",
                )
                marker = data / "project-batches" / f"{state['index']}.json"
                marker.parent.mkdir(exist_ok=True)
                marker.write_text(json.dumps({"batch_index": state["index"]}))
                state["index"] += 1
                state["rows"] = []
                metadata(state["index"])
            return httpx.Response(
                200, json={"choices": [{"message": {"content": "some prediction"}}]}
            )
        assert path == "/end_task"
        completed.append(body)
        return httpx.Response(200, json={"task_id": body["task_id"]})

    http = httpx.Client(transport=httpx.MockTransport(handle))
    transport = HttpTracerAcquisitionTransport(client=http)
    for module in (echomind_projects, echomind_acquisition_runtime, project_flywheel):
        monkeypatch.setattr(
            module, "HttpTracerAcquisitionTransport", lambda **_: transport
        )
    monkeypatch.setattr(
        echomind_projects,
        "_runtime_slot_service",
        AsyncMock(
            return_value=SimpleNamespace(
                provider=SimpleNamespace(secret_key=lambda _: "test-proxy")
            )
        ),
    )
    provisioning = []

    def storage_for_tracer(*, provision_if_missing, simulation_id, **kwargs):
        provisioning.append((simulation_id, provision_if_missing))
        if direct and len(provisioning) == 1:
            raise EvaluationStorageUnavailableError("Storage not ready")
        return storage

    monkeypatch.setattr(
        echomind_projects, "build_acquisition_storage", storage_for_tracer
    )
    scheduler = RuntimeGraphScheduler(
        projects_root=root,
        executors={
            "dataset_runtime": ContractProbeRuntimeExecutor(),
            "train_runtime": ContractProbeRuntimeExecutor(),
            "evaluator_runtime": ArtifactReplayRuntimeExecutor(),
        },
    )
    monkeypatch.setattr(
        echomind_projects, "_runtime_scheduler", lambda *_, **__: scheduler
    )
    context = RequestContext(user_id=binding.owner_user_id, x_cluster=binding.cluster)
    monkeypatch.setattr(
        tracer_collections,
        "_load_project",
        lambda *_args, **_kwargs: (context, project, ProjectStore(root)),
    )
    monkeypatch.setattr(
        echomind_projects, "_load_project", tracer_collections._load_project
    )
    app = FastAPI()
    app.state.config = None
    app.include_router(tracer_collections.router)
    app.include_router(echomind_projects.router)
    app.dependency_overrides[check_session_api_key] = lambda: None
    service = project_flywheel.ProjectFlywheelServices(
        projects_root=root,
        conversations_dir=tmp_path / "conversations",
        credential_store=None,
        cipher=None,
    )
    batch_runtime = PlatformBatchScheduleRuntime(
        projects_root=root,
        project=project,
        published=published,
        slot=slot,
        scheduler=scheduler,
        storage=storage,
        admin_key=None,
        report_archived=lambda _: True,
    )
    monkeypatch.setattr(service, "_batch_runtime", lambda *_: batch_runtime)
    monkeypatch.setenv("PYROMIND_ECHOMIND_ACQUISITION_POLL_SECONDS", "0.001")
    monkeypatch.setenv(
        "PYROMIND_ECHOMIND_ACQUISITION_BACKPRESSURE_TIMEOUT_SECONDS", "1"
    )
    monkeypatch.setenv("PYROMIND_ECHOMIND_ACQUISITION_DISPATCH_TIMEOUT_SECONDS", "1")
    yield SimpleNamespace(
        app=app,
        root=root,
        mount=mount,
        project=project,
        published=published,
        context=context,
        service=service,
        storage=storage,
        transport=transport,
        requests=requests,
        completed=completed,
        records=records,
        provisioning=provisioning,
        data=data,
    )
    http.close()


@pytest.mark.parametrize(("source_default", "direct"), [(None, False)])
async def test_tracer_collection_accepts_one_full_large_batch(
    tracer_jsonl_protocol, monkeypatch
):
    case = tracer_jsonl_protocol
    pid = case.project.project.project_id
    endpoint = f"/api/echomind/projects/{pid}/tracer-collections"
    slots = RuntimeSlotStore(case.root)
    slot = slots.load(pid)
    assert slot.tracer
    config = slot.tracer.buffer_config.model_copy(
        update={"batch_size": 1920, "trajectory_buffer_size": 5760}
    )
    tracer = slot.tracer.model_copy(update={"buffer_config": config})
    slots.save(slot.model_copy(update={"tracer": tracer}))
    selection = {
        "request_id": str(uuid4()),
        "source_path": "/workspace/data/samples.jsonl",
        "offset": 0,
        "limit": 1920,
    }
    monkeypatch.setattr(tracer_collections, "_start_tracer_collection", AsyncMock())
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=case.app), base_url="http://product.test"
    ) as client:
        oversized = await client.post(endpoint, json={**selection, "limit": 3840})
        assert oversized.status_code == 422
        response = await client.post(endpoint, json=selection)
    assert response.status_code == 202, response.text
    assert response.json()["requested_rounds"] == 1
    assert response.json()["requested_samples"] == 1920


@pytest.mark.parametrize(("source_default", "direct"), [(None, False)])
async def test_scheduled_publication_allows_only_existing_tracer_reservations(
    tracer_jsonl_protocol, monkeypatch
):
    case = tracer_jsonl_protocol
    pid = case.project.project.project_id
    endpoint = f"/api/echomind/projects/{pid}/tracer-collections"
    selection = {
        "request_id": str(uuid4()),
        "source_path": "/workspace/data/samples.jsonl",
        "offset": 0,
        "limit": 5,
    }
    manager = ReleaseManager(ProjectStore(case.root), case.project)
    draft = manager.create(1, None)
    monkeypatch.setattr(tracer_collections, "_start_tracer_collection", AsyncMock())
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=case.app), base_url="http://product.test"
    ) as client:
        first = (await client.post(endpoint, json=selection)).raise_for_status()
        manager.versions.save_draft(
            draft.model_copy(
                update={
                    "scheduled_at": datetime.now(UTC),
                    "scheduled_release_id": str(uuid4()),
                }
            )
        )
        retry = (await client.post(endpoint, json=selection)).raise_for_status()
        assert retry.json()["simulation_id"] == first.json()["simulation_id"]
        blocked = await client.post(
            endpoint, json={**selection, "request_id": str(uuid4())}
        )
    assert blocked.status_code == 409 and "等待生效" in blocked.json()["detail"]
    assert len(AcquisitionSimulationStore(case.root).list(pid)) == 1


@pytest.mark.parametrize(("source_default", "direct"), [(None, False)])
async def test_unsupported_quick_trainer_refused_before_collection(
    tracer_jsonl_protocol,
):
    case = tracer_jsonl_protocol
    pid = case.project.project.project_id
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=case.app), base_url="http://product.test"
    ) as client:
        response = await client.post(
            f"/api/echomind/projects/{pid}/tracer-collections",
            json={
                "request_id": str(uuid4()),
                "source_path": "/workspace/data/samples.jsonl",
                "offset": 0,
                "limit": 5,
                "training_strategy": "quick",
            },
        )
    assert response.status_code == 422
    assert not case.provisioning and not case.completed
    assert not AcquisitionSimulationStore(case.root).list(pid)


@pytest.mark.parametrize(
    ("selection_size", "source_default", "source_suffix", "direct", "strategy"),
    [
        (5, None, "", False, None),
        (10, None, "", False, None),
        (5, "/workspace/data/verified-input.jsonl", "/train.jsonl", False, None),
        (5, "/workspace/data/verified-input.jsonl/", "", False, None),
        (10, None, "/train.jsonl", True, "published"),
        (10, None, "/train.jsonl", True, "quick"),
    ],
)
async def test_jsonl_api_claims_archives_releases_and_continues_next_batch(
    tracer_jsonl_protocol, selection_size, source_suffix, direct, strategy
):
    case = tracer_jsonl_protocol
    pid = case.project.project.project_id
    endpoint = f"/api/echomind/projects/{pid}/tracer-collections"
    simulations = AcquisitionSimulationStore(case.root)
    graph_runs = GraphRunStore(case.root)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=case.app), base_url="http://product.test"
    ) as client:
        simulation_ids = []
        for offset in range(2, 12, selection_size):
            selection = {
                "request_id": str(uuid4()),
                "source_path": "/workspace/data/samples.jsonl",
                "offset": offset,
                "limit": selection_size,
            }
            if strategy:
                selection["training_strategy"] = strategy
            response = await client.post(endpoint, json=selection)
            assert response.status_code == 202, response.text
            simulation_id = response.json()["simulation_id"]
            simulation_ids.append(simulation_id)
            assert case.provisioning[-1] == (simulation_id, True)
            if direct and len(simulation_ids) == 1:
                paused = simulations.load(project_id=pid, simulation_id=simulation_id)
                assert paused.status == "paused" and not paused.attempted_sample_ids
                resumed = await client.post(
                    f"/api/echomind/projects/{pid}/collection-simulations/"
                    f"{simulation_id}/resume"
                )
                assert resumed.status_code == 202, resumed.text
                assert resumed.json()["status"] == "pending"
                assert case.provisioning == [(simulation_id, True)] * 2
            async with asyncio.timeout(10):
                while True:
                    simulation = simulations.load(
                        project_id=pid, simulation_id=simulation_id
                    )
                    if simulation.status not in {
                        "pending",
                        "feeding",
                        "waiting_batch",
                        "graph_started",
                    }:
                        break
                    await asyncio.sleep(0.01)
            assert simulation.status == "succeeded", simulation.error
            assert simulation.training_strategy == (strategy or "published")
            assert simulation.source.offset == offset
            assert (
                simulation.completed_samples == selection_size
                and simulation.completed_rounds == selection_size // 5
            )
            for batch_id, batch in simulation.batches.items():
                assert batch.claimed and batch.input_directory
                assert simulation.tracer_resource_id
                run = graph_runs.find_by_batch_key(
                    project_id=pid,
                    tracer_resource_id=simulation.tracer_resource_id,
                    batch_id=batch_id,
                )
                assert run is not None
                assert run.training_strategy == simulation.training_strategy
                if strategy == "quick":
                    assert run.outcome == "baseline_retained"
                name = "source_batch" if direct else "data"
                assert run.inputs[name] == batch.input_directory + source_suffix
                rows = [
                    json.loads(line)
                    for line in case.storage.read(
                        batch.input_directory + "/train.jsonl"
                    ).splitlines()
                ]
                start = 2 + batch.index * 5
                expected = case.records[start : start + 5]
                assert [
                    {key: value for key, value in row.items() if key != "images"}
                    for row in rows
                ] == [
                    {key: value for key, value in row.items() if key != "images"}
                    for row in expected
                ]
                source = case.data / "spans" / str(batch.index)
                claimed = json.loads((source / "batch.json").read_bytes())
                assert claimed["state"] == "in_training"
                assert (
                    claimed["pyromind_claim"]["release_id"] == case.published.release_id
                )
                assert set(
                    parquet.read_table(source / "spans_test.parquet")[
                        "attributes"
                    ].to_pylist()
                ) == {"{}"}
            runs = graph_runs.list(pid)
            assert len(runs) == len(case.completed) // 5 and all(
                run.status == "succeeded" for run in runs
            )
            assert (
                case.transport.status(endpoint="http://tracer.test", access_key="").held
                == selection_size
            )
            case.service._reconcile_acquisition_batches(pid, case.context)
            for run_id in simulation.graph_run_ids:
                receipt = read_model(
                    case.root / pid / "acquisition_archives" / f"{run_id}.json",
                    BatchReceipt,
                )
                assert receipt.status == "released" and receipt.released_at is not None
                archive = (
                    case.mount
                    / ".pyromind-agent"
                    / case.project.project.conversation_id
                    / "project-batches/archives/tracer-1"
                    / str(receipt.batch_index)
                )
                assert (archive / "manifest.json").is_file()
                assert not (case.data / "spans" / str(receipt.batch_index)).exists()
            assert (
                case.transport.status(endpoint="http://tracer.test", access_key="").held
                == 0
            )
            before = len(case.completed)
            repeated = await client.post(endpoint, json=selection)
            assert repeated.status_code == 202
            assert repeated.json()["simulation_id"] == simulation_id
            changed = await client.post(
                endpoint,
                json={
                    **selection,
                    "training_strategy": "published"
                    if strategy == "quick"
                    else "quick",
                },
            )
            assert changed.status_code == 409
            assert len(case.completed) == before
        assert len(set(simulation_ids)) == 10 // selection_size
        assert len(case.completed) == 10
        assert [item["gt"] for item in case.completed] == [
            row["gt"] for row in case.records[2:12]
        ]
        assert all("final_reward" not in item for item in case.completed)
        assert len({item["task_id"] for item in case.completed}) == 10
        assert not any("/admin/" in request.url.path for request in case.requests)
        await case.app.state.echomind_acquisition_tasks.stop()
