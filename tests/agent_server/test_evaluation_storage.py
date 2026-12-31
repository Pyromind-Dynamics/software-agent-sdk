import json
import time

import httpx
import pytest

from pyromind_agent_server import evaluation_storage
from pyromind_common.tools.pyromind_dataset.definition import StorageFileTooLargeError
from pyromind_runtime.application.checkpoint_ready import (
    checkpoint_steps,
    complete_model,
)
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.ports.storage import (
    EvaluationStorageTooLargeError,
    EvaluationStorageUnavailableError,
)


@pytest.mark.parametrize(("status", "retryable"), [(502, True), (403, False)])
def test_storage_listing_classifies_gateway_failures(monkeypatch, status, retryable):
    def post(url, **kwargs):
        return httpx.Response(status, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    storage = evaluation_storage.PyromindEvaluationStorage(
        base_url="https://storage.example.test/api", headers={}
    )
    with pytest.raises(EvaluationStorageUnavailableError) as error:
        storage.list("/outputs")
    assert error.value.retryable is retryable


def test_empty_checkpoint_directory_needs_one_successful_request(monkeypatch):
    calls = []

    def post(url, **kwargs):
        calls.append(kwargs["timeout"].as_dict())
        return httpx.Response(
            200,
            json={"success": True, "data": {"list": []}},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx, "post", post)
    storage = evaluation_storage.PyromindEvaluationStorage(
        base_url="https://portal.test/api", headers={}
    )
    assert checkpoint_steps(storage, "/train") == set()
    assert calls == [httpx.Timeout(60, connect=5).as_dict()]


@pytest.mark.parametrize(
    "failure",
    [
        httpx.ConnectTimeout("handshake timed out"),
        httpx.ConnectError("unexpected EOF"),
        httpx.ReadTimeout("timed out"),
        httpx.ReadError("unexpected EOF"),
        httpx.RemoteProtocolError("Server disconnected without sending a response."),
        408,
        502,
        503,
        504,
    ],
)
def test_checkpoint_listing_retries_once_and_preserves_read_timeout(
    monkeypatch, failure
):
    waits = []
    calls = []
    monkeypatch.setattr(time, "sleep", waits.append)

    def handler(request):
        assert request.url.path == "/api/file_list"
        assert json.loads(request.content) == {"path": "/train", "search": ""}
        calls.append(request.extensions["timeout"])
        if len(calls) == 1:
            if isinstance(failure, Exception):
                raise failure
            return httpx.Response(failure)
        files = ["checkpoint-132", {"name": "checkpoint-396"}, "checkpoint-01", "log"]
        return httpx.Response(200, json={"success": True, "data": {"list": files}})

    storage = evaluation_storage.PyromindEvaluationStorage(
        base_url="https://portal.test/api", headers={}, timeout=43
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        monkeypatch.setattr(httpx, "post", client.post)
        assert checkpoint_steps(storage, "/workspace/train") == {132, 396}
    assert calls == [{"connect": 5, "read": 43, "write": 43, "pool": 43}] * 2
    assert waits == [0.5]


@pytest.mark.parametrize(("budget", "expected"), [(1, 1), (3, 2)])
def test_checkpoint_listing_exhaustion_raises(monkeypatch, budget, expected):
    calls = []
    waits = []

    def post(url, **kwargs):
        calls.append(kwargs["timeout"].as_dict())
        raise httpx.ConnectTimeout("unavailable")

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr(time, "sleep", waits.append)
    storage = evaluation_storage.PyromindEvaluationStorage(
        base_url="https://portal.test/api", headers={}, timeout=2, read_attempts=budget
    )
    with pytest.raises(EvaluationStorageUnavailableError):
        checkpoint_steps(storage, "/train")
    assert calls == [httpx.Timeout(2).as_dict()] * expected
    assert waits == [0.5] * (expected - 1)


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (401, {}),
        (403, {}),
        (429, {}),
        (500, {}),
        (200, {"success": False, "message": "unavailable"}),
        (200, {"success": True, "data": {"isLoggedIn": False, "list": []}}),
        (200, {"success": True, "data": {"list": None}}),
        (200, None),
    ],
)
def test_checkpoint_listing_rejects_nontransient_failures(monkeypatch, status, body):
    calls = []

    def post(url, **kwargs):
        calls.append(url)
        return httpx.Response(status, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr(time, "sleep", lambda _: pytest.fail("unexpected backoff"))
    storage = evaluation_storage.PyromindEvaluationStorage(
        base_url="https://portal.test/api", headers={}
    )
    with pytest.raises(EvaluationStorageUnavailableError):
        checkpoint_steps(storage, "/train")
    assert calls == ["https://portal.test/api/file_list"]


def test_checkpoint_listing_keeps_normal_list_and_legacy_storage(monkeypatch):
    calls = []

    def post(url, **kwargs):
        calls.append(kwargs["timeout"])
        raise httpx.ConnectTimeout("unavailable")

    monkeypatch.setattr(httpx, "post", post)
    storage = evaluation_storage.PyromindEvaluationStorage(
        base_url="https://portal.test/api", headers={}, timeout=40
    )
    with pytest.raises(EvaluationStorageUnavailableError):
        storage.list("/train")
    assert calls == [40]

    class LegacyStorage:
        def read(self, path: str) -> bytes:
            raise AssertionError(path)

        def write(self, path: str, payload: bytes) -> None:
            raise AssertionError(path)

        def list(self, prefix: str) -> set[str]:
            assert prefix == "/train"
            return {"checkpoint-66", "checkpoint-0a"}

    assert checkpoint_steps(LegacyStorage(), "/workspace/train") == {66}


def test_observation_storage_reads_large_run_manifest_with_bounded_metrics(monkeypatch):
    manifest = json.dumps({"run_id": "run", "metadata": "x" * (64 * 1024)}).encode()
    metrics = b'{"total":2700}'
    files = {"/run/run_manifest.json": manifest, "/run/metrics.json": metrics}

    def download(*, storage_path, max_bytes, timeout, attempts, **kwargs):
        assert timeout == 5
        assert attempts == 2
        payload = files[storage_path]
        if len(payload) > max_bytes:
            raise StorageFileTooLargeError("file exceeds download limit")
        return payload

    monkeypatch.setattr(evaluation_storage, "download_file_from_pyromind", download)
    storage = evaluation_storage.build_observation_evaluation_storage(
        RequestContext(user_id="test")
    )

    assert storage.read("/run/run_manifest.json") == manifest
    assert storage.read("/run/metrics.json") == metrics

    files["/run/metrics.json"] = manifest
    with pytest.raises(EvaluationStorageTooLargeError) as error:
        storage.read("/run/metrics.json")
    assert error.value.retryable is False


@pytest.mark.parametrize("phase", ["sign", "connect", "stream"])
def test_evidence_range_timeout_is_unavailable(monkeypatch, phase):
    def timeout(*args, **kwargs):
        raise httpx.ConnectTimeout("sensitive URL")

    class BrokenStream(httpx.SyncByteStream):
        def __iter__(self):
            raise httpx.ReadTimeout("sensitive URL")

    def stream(*args, **kwargs):
        if phase == "connect":
            timeout()
        from contextlib import nullcontext

        return nullcontext(httpx.Response(200, stream=BrokenStream()))

    monkeypatch.setattr(httpx, "post", timeout)
    if phase != "sign":
        monkeypatch.setattr(
            evaluation_storage,
            "request_storage_url",
            lambda **kw: "https://example.test",
        )
    monkeypatch.setattr(httpx, "stream", stream)
    storage = evaluation_storage.PyromindEvaluationStorage(
        base_url="https://storage.example.test/api", headers={}
    )
    with pytest.raises(EvaluationStorageUnavailableError) as error:
        storage.read_evidence_range("/report.json", 0, 1024)
    assert error.value.retryable is True
    assert "sensitive URL" not in str(error.value)


@pytest.mark.parametrize("shard_available", [True, False])
def test_merge_retries_only_the_failed_index_and_checks_all_shards(
    monkeypatch, shard_available
):
    directory = "/train/checkpoint-396/merged-model-abc"
    storage = evaluation_storage.PyromindEvaluationStorage(
        base_url="https://portal.test/api", headers={}
    )
    requests = []
    waits = []
    monkeypatch.setattr(time, "sleep", waits.append)

    def handler(request):
        requests.append(request.url.path)
        if request.url.path.endswith("/file_list"):
            files = ["config.json", "model.safetensors.index.json"]
            if shard_available:
                files.append("weights.safetensors")
            return httpx.Response(200, json={"success": True, "data": {"list": files}})
        assert request.extensions["timeout"]["read"] == 5
        if request.url.path.endswith("/get_url"):
            assert json.loads(request.content)["path"] == (
                directory + "/model.safetensors.index.json"
            )
            return httpx.Response(
                200, json={"success": True, "data": {"url": "https://cdn.test/index"}}
            )
        if requests.count("/index") == 1:
            raise httpx.ReadError("disconnected")
        return httpx.Response(200, json={"weight_map": {"w": "weights.safetensors"}})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        monkeypatch.setattr(httpx, "post", client.post)
        monkeypatch.setattr(httpx, "stream", client.stream)
        assert complete_model(storage, directory) is shard_available
    assert requests == [
        "/api/file_list",
        "/api/get_url",
        "/index",
        "/api/get_url",
        "/index",
    ]
    assert waits == [0.5]


@pytest.mark.parametrize(
    ("path", "status", "attempts"),
    [
        ("/train/checkpoint-396/trainer_state.json", 503, 2),
        ("/train/checkpoint-396/trainer_state.json", 403, 1),
        ("/train/checkpoint-396/checkpoint-ready.json", 401, 1),
        ("/other/trainer_state.json", 503, 1),
        ("/train/checkpoint-396/config.json", 503, 1),
    ],
)
def test_checkpoint_probe_retry_budget(monkeypatch, path, status, attempts):
    calls = []

    def post(url, **kwargs):
        calls.append(kwargs["timeout"])
        return httpx.Response(status, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr(time, "sleep", lambda _: None)
    storage = evaluation_storage.PyromindEvaluationStorage(
        base_url="https://portal.test/api", headers={}, timeout=2
    )
    with pytest.raises(EvaluationStorageUnavailableError):
        storage.read_bounded(path, 1024)
    assert calls == [2] * attempts


@pytest.mark.parametrize("prior_failure", [False, True])
def test_upload_login_requires_definite_pretransfer_denial(monkeypatch, prior_failure):
    from pyromind_runtime.ports.storage import EvaluationUploadLoginRequired

    calls = []

    def post(url, **kwargs):
        assert url.endswith("/presigned_upload_url")
        calls.append(url)
        if prior_failure and len(calls) == 1:
            return httpx.Response(503, request=httpx.Request("POST", url))
        return httpx.Response(
            401, json={"error": "private-fixture"}, request=httpx.Request("POST", url)
        )

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr(time, "sleep", lambda _: None)
    storage = evaluation_storage.PyromindEvaluationStorage(
        base_url="https://storage.example.test/api", headers={}
    )
    with pytest.raises(EvaluationStorageUnavailableError) as error:
        storage.write("/output/report.json", b"{}")
    assert len(calls) == (2 if prior_failure else 1)
    assert isinstance(error.value, EvaluationUploadLoginRequired) is not prior_failure
    assert "private-fixture" not in str(error.value.__cause__)
