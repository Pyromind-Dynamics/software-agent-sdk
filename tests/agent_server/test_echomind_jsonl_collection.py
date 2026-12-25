import hashlib
import json
from unittest.mock import Mock

import pytest

from pyromind_agent_server.echomind_jsonl_collection import prepare_jsonl_collection
from pyromind_agent_server.echomind_sandbox_storage import SandboxEvaluationStorage
from pyromind_runtime.domain.storage_paths import to_storage_api_path
from pyromind_runtime.ports.storage import (
    EvaluationStorage,
    EvaluationStorageMissingError,
    EvaluationStorageUnavailableError,
)

from ..pyromind_runtime.test_project_storage import storage_setup as storage_setup


SOURCE = "/workspace/data/samples.jsonl"
DIRECTORY = "/workspace/.pyromind-agent/conversation/tracer-batches/simulation"
SNAPSHOT = DIRECTORY + "/source"


@pytest.fixture
def collection_storage():
    files: dict[str, bytes] = {}
    storage = Mock(spec=EvaluationStorage)

    def read(path):
        try:
            return files[path]
        except KeyError:
            raise EvaluationStorageMissingError(path) from None

    def write(path, payload):
        files[path] = payload

    storage.read.side_effect = read
    storage.write.side_effect = write
    return storage, files


def prepare(storage, **kwargs):
    return prepare_jsonl_collection(
        storage=storage,
        source_path=SOURCE,
        offset=kwargs.get("offset", 0),
        limit=kwargs.get("limit", 1),
        directory=DIRECTORY,
    )


def jsonl(*rows):
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()


def test_full_tracer_batch_can_be_snapshotted_and_restored(collection_storage):
    storage, files = collection_storage
    files[to_storage_api_path(SOURCE)] = jsonl(
        *({"id": str(i), "prompt": "inspect", "gt": "pass"} for i in range(1920))
    )
    source = prepare(storage, limit=1920)
    assert len(files[to_storage_api_path(source.train_uri)].splitlines()) == 1920
    assert prepare(storage, limit=1920) == source


def test_selection_freezes_media_and_ground_truth_and_survives_source_changes(
    collection_storage,
):
    storage, files = collection_storage
    files[to_storage_api_path(SOURCE)] = b"\xef\xbb\xbf\n" + jsonl(
        {"id": "skip", "prompt": "skip", "gt": "skip"},
        {
            "id": "image-1",
            "user_prompt": "Inspect this image",
            "images": ["images/check.png"],
            "gt": {"result": "pass"},
            "metadata": {"reviewer": None, "language": "中文"},
        },
        {"id": "text-1", "prompt": "Return an empty list", "gt": []},
    )
    files["/data/images/check.png"] = b"original-image"

    source = prepare(storage, offset=1, limit=2)

    assert source.input_format == "labeled_jsonl"
    assert source.train_uri == source.val_uri == SNAPSHOT + "/train.jsonl"
    records = [
        json.loads(line)
        for line in files[to_storage_api_path(source.train_uri)].splitlines()
    ]
    image = (
        SNAPSHOT + "/images/" + hashlib.sha256(b"original-image").hexdigest() + ".png"
    )
    assert records[0]["images"] == [image]
    assert records[0]["gt"] == {"result": "pass"}
    assert records[0]["metadata"] == {"reviewer": None, "language": "中文"}
    assert records[1] == {
        "id": "text-1",
        "prompt": "Return an empty list",
        "gt": [],
        "images": [],
    }
    assert files[to_storage_api_path(image)] == b"original-image"

    del files["/data/images/check.png"]
    files[to_storage_api_path(SOURCE)] = b"source replaced after collection"
    storage.read.reset_mock()
    storage.write.reset_mock()
    assert prepare(storage, offset=1, limit=2) == source
    storage.write.assert_not_called()
    assert to_storage_api_path(SOURCE) not in [
        call.args[0] for call in storage.read.call_args_list
    ]
    with pytest.raises(ValueError, match="another source or range"):
        prepare(storage)


def test_explicit_image_ground_truth_is_snapshotted_without_rewriting_other_gt(
    collection_storage,
):
    storage, files = collection_storage
    files[to_storage_api_path(SOURCE)] = jsonl(
        {
            "id": "mask-1",
            "prompt": "Segment defects",
            "gt": {"type": "image", "uri": "labels/mask.png", "format": "mask"},
        },
        {
            "id": "other-1",
            "prompt": "Interpret annotation",
            "gt": {"reference": "business-data/reference", "result": []},
        },
    )
    files["/data/labels/mask.png"] = b"mask-image"

    source = prepare(storage, limit=2)

    rows = [
        json.loads(line)
        for line in files[to_storage_api_path(source.train_uri)].splitlines()
    ]
    target = rows[0]["gt"]["uri"]
    assert target.startswith(SNAPSHOT + "/images/")
    assert files[to_storage_api_path(target)] == b"mask-image"
    assert rows[0]["gt"]["format"] == "mask"
    assert rows[1]["gt"] == {
        "reference": "business-data/reference",
        "result": [],
    }


def test_message_images_follow_the_frozen_top_level_images(collection_storage):
    storage, files = collection_storage
    files[to_storage_api_path(SOURCE)] = jsonl(
        {
            "id": "pcb-1",
            "prompt": "Inspect these images",
            "gt": {"result": "pass"},
            "images": ["a.png", "b.png"],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": "/workspace/data/a.png"},
                        {
                            "type": "image_url",
                            "image_url": {"url": "b.png", "detail": "high"},
                        },
                        {"type": "text", "text": "Compare a.png and b.png"},
                    ],
                },
                {"role": "assistant", "content": "pass"},
            ],
        }
    )
    files["/data/a.png"] = b"first-image"
    files["/data/b.png"] = b"second-image"

    source = prepare(storage)

    row = json.loads(files[to_storage_api_path(source.train_uri)])
    first, second = row["images"]
    assert files[to_storage_api_path(first)] == b"first-image"
    assert files[to_storage_api_path(second)] == b"second-image"
    assert row["messages"][0]["content"] == [
        {"type": "image", "image": first},
        {"type": "image_url", "image_url": {"url": second, "detail": "high"}},
        {"type": "text", "text": "Compare a.png and b.png"},
    ]
    assert row["messages"][1]["content"] == "pass"
    assert row["gt"] == {"result": "pass"}
    assert prepare(storage) == source


def test_numeric_sample_id_is_preserved_as_a_stable_string(collection_storage):
    storage, files = collection_storage
    files[to_storage_api_path(SOURCE)] = jsonl(
        {"id": 23, "prompt": "p", "gt": "answer"}
    )

    source = prepare(storage)

    row = json.loads(files[to_storage_api_path(source.train_uri)])
    assert row["id"] == "23"


@pytest.mark.parametrize(
    "rows",
    [
        [{"id": "a", "prompt": "p"}],
        [{"id": "a", "prompt": "p", "gt": ""}],
        [{"id": "a", "gt": "answer"}],
        [{"id": "a", "prompt": "p", "gt": "x"}] * 2,
        [
            {"id": 1, "prompt": "p", "gt": "x"},
            {"id": "1", "prompt": "p", "gt": "x"},
        ],
        [{"id": True, "prompt": "p", "gt": "x"}],
    ],
)
def test_invalid_selected_samples_are_rejected_before_writing(collection_storage, rows):
    storage, files = collection_storage
    files[to_storage_api_path(SOURCE)] = jsonl(*rows)

    with pytest.raises(ValueError):
        prepare(storage, limit=len(rows))

    storage.write.assert_not_called()


@pytest.mark.parametrize(
    "path", ["../outside.png", "https://example.com/image.png", "/tmp/image.png"]
)
def test_media_paths_must_stay_in_storage(collection_storage, path):
    storage, files = collection_storage
    files[to_storage_api_path(SOURCE)] = jsonl(
        {"id": "a", "prompt": "p", "gt": "answer", "images": [path]}
    )

    with pytest.raises(ValueError):
        prepare(storage)

    storage.write.assert_not_called()


def test_partial_write_cannot_publish_a_complete_snapshot(collection_storage):
    storage, files = collection_storage
    files[to_storage_api_path(SOURCE)] = jsonl(
        {"id": "a", "prompt": "p", "gt": "answer"}
    )

    def partial_write(path, payload):
        files[path] = payload[:-1]

    storage.write.side_effect = partial_write

    with pytest.raises(ValueError, match="differs from its source"):
        prepare(storage)

    assert to_storage_api_path(SNAPSHOT + "/manifest.json") not in files


def test_completed_snapshot_corruption_is_not_rebuilt_from_changed_source(
    collection_storage,
):
    storage, files = collection_storage
    files[to_storage_api_path(SOURCE)] = jsonl(
        {"id": "a", "prompt": "p", "gt": "answer", "images": ["image.png"]}
    )
    files["/data/image.png"] = b"image"
    source = prepare(storage)
    row = json.loads(files[to_storage_api_path(source.train_uri)])
    files[to_storage_api_path(row["images"][0])] = b"corrupted"
    storage.write.reset_mock()

    with pytest.raises(ValueError, match="checksum differs"):
        prepare(storage)

    storage.write.assert_not_called()


def test_source_read_failure_is_not_treated_as_missing_snapshot(collection_storage):
    storage, _ = collection_storage
    storage.read.side_effect = [
        EvaluationStorageMissingError(),
        EvaluationStorageUnavailableError("Storage read timed out"),
    ]

    with pytest.raises(EvaluationStorageUnavailableError, match="timed out"):
        prepare(storage)

    storage.write.assert_not_called()


def test_sandbox_copies_and_verifies_images_without_media_network_transfers(
    storage_setup,
):
    mount, client, binding, _ = storage_setup
    (mount / "data").mkdir()
    (mount / "data/samples.jsonl").write_bytes(
        jsonl(
            {
                "id": "image-1",
                "prompt": "Segment defects",
                "images": ["image.png"],
                "gt": {"type": "image", "uri": "mask.png"},
            }
        )
    )
    (mount / "data/image.png").write_bytes(b"input image")
    (mount / "data/mask.png").write_bytes(b"target mask")
    storage = SandboxEvaluationStorage(
        client=client, binding=binding, write_prefixes=(DIRECTORY,)
    )

    source = prepare(storage)

    rows_path = mount / to_storage_api_path(source.train_uri).lstrip("/")
    row = json.loads(rows_path.read_bytes())
    for path, contents in (
        (row["images"][0], b"input image"),
        (row["gt"]["uri"], b"target mask"),
    ):
        assert (mount / to_storage_api_path(path).lstrip("/")).read_bytes() == contents
    transfers = [
        call.args[1]
        for method in (client.read_file, client.write_file)
        for call in method.call_args_list
    ]
    assert all(not path.endswith(".png") for path in transfers)
    (mount / "data/samples.jsonl").unlink()
    (mount / "data/image.png").unlink()
    (mount / "data/mask.png").unlink()
    client.read_file.reset_mock()
    client.write_file.reset_mock()

    assert prepare(storage) == source
    client.write_file.assert_not_called()
    assert all(
        not call.args[1].endswith(".png") for call in client.read_file.call_args_list
    )
    target = mount / to_storage_api_path(row["gt"]["uri"]).lstrip("/")
    target.write_bytes(b"corrupted mask")
    with pytest.raises(EvaluationStorageUnavailableError):
        prepare(storage)
