import pytest

from pyromind_agent_server import echomind_platform_evaluator_runtime as native_runtime
from pyromind_agent_server.echomind_sandbox_storage import SandboxEvaluationStorage
from pyromind_common.platform.paths import to_storage_api_path
from pyromind_runtime.ports.storage import EvaluationStorageUnavailableError

from ..pyromind_runtime.test_project_storage import storage_setup as storage_setup
from .test_echomind_checkpoint_evaluator_runtime import (
    checkpoint_evaluator as checkpoint_evaluator,
    save_checkpoint,
    submitted,
    training_complete,
)
from .test_echomind_platform_evaluator_runtime import (
    native_evaluator as native_evaluator,
)


def test_native_bound_storage_writes_only_its_checkpoint_and_confirmed_run(
    checkpoint_evaluator, storage_setup, monkeypatch
):
    case = checkpoint_evaluator
    mount, client, binding, _ = storage_setup
    binding = binding.model_copy(
        update={
            "project_id": case.context.project_id,
            "owner_user_id": case.frozen.owner_user_id,
            "cluster": case.frozen.cluster,
        }
    )
    base = SandboxEvaluationStorage(client=client, binding=binding)
    monkeypatch.setattr(
        native_runtime, "build_bound_evaluation_storage", lambda **_: base
    )

    def sync_files():
        for path, payload in case.files.items():
            target = mount / path.removeprefix("/")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)

    create_run = case.client.evaluations.create_run.side_effect

    def create_and_mount(job_id):
        result = create_run(job_id)
        sync_files()
        return result

    case.client.evaluations.create_run.side_effect = create_and_mount
    case.files["/images/photo.jpg"] = b"image"
    case.client.evaluations.read_atifs.return_value = {
        "atifs": [
            {
                "path": "/workspace/evaluations/output/runs/200/sample/atif.json",
                "atif": {
                    "steps": [],
                    "extra": {
                        "image": "/workspace/images/photo.jpg",
                        "eval": {"score": 1},
                    },
                },
            }
        ]
    }
    save_checkpoint(case, 10)
    sync_files()
    task = submitted(case)
    training_complete(case)
    result = case.executor.poll(case.context, task)
    assert result.status == "completed"
    report = result.artifacts[0].payload.content
    checkpoint = report["checkpoint_uri"]
    assert (
        mount / to_storage_api_path(checkpoint).lstrip("/") / "checkpoint-ready.json"
    ).is_file()
    internal = mount / ".pyromind-agent" / case.frozen.conversation_id
    assert list((internal / "evaluations").glob("*/score.py"))
    assert list((internal / "graph-evaluations").glob("*/comparison-*.json"))
    assert (mount / "evaluations/reports/run-200/report.html").is_file()
    images = list(
        (mount / "evaluations/reports/run-200/workspace-assets").glob("*.jpg")
    )
    assert len(images) == 1 and images[0].read_bytes() == b"image"
    case.client.evaluations.read_asset.assert_not_called()

    frozen, request = case.executor._scope(case.context)
    initial = case.executor._storage(case.context, frozen, request)
    scoped = case.executor._run_storage(initial, 200)
    scoped.write("/evaluations/reports/run-200/media/image.png", b"image")
    scoped.write("/evaluations/output/runs/200/trajectory.atif.json", b"{}")
    for path in (
        "/.pyromind-agent/another-conversation/evaluations/score.py",
        "/evaluations/reports/run-201/report.html",
        "/evaluations/output/runs/201/trajectory.atif.json",
        "/evaluations/output/runs/200/.runner/config.json",
        checkpoint + "/model.safetensors",
        "/data/validation.jsonl",
    ):
        with pytest.raises(EvaluationStorageUnavailableError, match="restricted"):
            scoped.write(path, b"not authorized")
    with pytest.raises(EvaluationStorageUnavailableError, match="restricted"):
        base.write(
            f"/.pyromind-agent/{case.frozen.conversation_id}/evaluations/score.py",
            b"readonly",
        )
    assert client.write_file.call_count > 5


def test_native_write_scope_cannot_promote_a_read_only_proxy(storage_setup):
    _, client, binding, _ = storage_setup
    proxy = SandboxEvaluationStorage(
        client=client, binding=binding, require_writable_mount=False
    )
    with pytest.raises(ValueError, match="read-only"):
        proxy.with_write_prefixes("/.pyromind-agent/conversation/evaluations")
    client.write_file.assert_not_called()


def test_bound_report_copy_is_batched_and_enforces_paths_and_mount(
    storage_setup, tmp_path
):
    mount, client, binding, _ = storage_setup
    source = mount / "images"
    source.mkdir()
    files = {}
    for index in range(150):
        (source / f"{index}.jpg").write_bytes(f"image-{index}".encode())
        files[f"/images/{index}.jpg"] = f"/evaluations/reports/run-9/assets/{index}.jpg"
    base = SandboxEvaluationStorage(client=client, binding=binding)
    storage = base.with_write_prefixes("/evaluations/reports/run-9")
    assert storage.copy_report_assets(files) == set(files)
    assert client.exec_command.call_count == 2
    client.read_file.assert_not_called()
    client.write_file.assert_not_called()
    assert (
        mount / "evaluations/reports/run-9/assets/149.jpg"
    ).read_bytes() == b"image-149"
    for target in ("/evaluations/reports/run-10/a.jpg", "/images/overwrite.jpg"):
        with pytest.raises(EvaluationStorageUnavailableError, match="restricted"):
            storage.copy_report_assets({"/images/0.jpg": target})
    with pytest.raises(EvaluationStorageUnavailableError, match="restricted"):
        base.copy_report_assets({"/images/0.jpg": files["/images/0.jpg"]})
    outside = tmp_path / "outside.jpg"
    outside.write_bytes(b"outside")
    (source / "escape.jpg").symlink_to(outside)
    (mount / "evaluations/reports/run-9/escape").symlink_to(
        tmp_path, target_is_directory=True
    )
    assert (
        storage.copy_report_assets(
            {
                "/images/escape.jpg": "/evaluations/reports/run-9/escape-source.jpg",
                "/images/0.jpg": "/evaluations/reports/run-9/escape/overwritten.jpg",
                "/images/missing.jpg": "/evaluations/reports/run-9/missing.jpg",
            }
        )
        == set()
    )
    assert not (tmp_path / "overwritten.jpg").exists()
    client.get_sandbox.return_value.volume_mounts[0].read_only = True
    with pytest.raises(EvaluationStorageUnavailableError, match="read-write"):
        storage.copy_report_assets({"/images/0.jpg": files["/images/0.jpg"]})
