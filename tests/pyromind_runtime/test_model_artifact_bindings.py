import pytest

from pyromind_runtime.application.model_artifact_bindings import (
    model_copy_binding,
    registered_serving_copies,
)
from pyromind_runtime.domain.versions import ArtifactVersion


def model(identity, path, *, parent=None, weights=None):
    return ArtifactVersion.model_validate(
        {
            "id": identity,
            "project_id": "project",
            "kind": "model",
            "logical_key": identity,
            "version_no": 1,
            "registration_key": identity,
            "state": "reference_only",
            "manifest": {
                "storage_ref": path,
                "source": {"storage_ref": path, "reference_only": True},
                "target": path,
                "request_digest": identity,
                "parents": [{"version_id": parent, "relation": "serving_copy_of"}]
                if parent
                else [],
                "summary": {
                    "weight_files_sha256": weights
                    if weights is not None
                    else {"weights-1.bin": "a" * 64, "weights-2.bin": "b" * 64}
                },
            },
        }
    )


@pytest.mark.parametrize(
    "invalid",
    [
        None,
        "weights",
        "empty",
        "malformed",
        "traversal",
        "project",
        "state",
        "kind",
        "relation",
        "parent",
    ],
)
def test_only_explicit_same_project_same_weight_copies_bind(invalid):
    source = model("source", "/workspace/model")
    copy = model("copy", "/workspace/serving", parent="source")
    if invalid in {"weights", "empty", "malformed", "traversal"}:
        copy.manifest.summary["weight_files_sha256"] = {
            "weights": {"weights-1.bin": "c" * 64},
            "empty": {},
            "malformed": {"weights-1.bin": "not-a-digest"},
            "traversal": {"../weights.bin": "a" * 64},
        }[invalid]
    if invalid == "project":
        copy = copy.model_copy(update={"project_id": "other"})
    if invalid == "state":
        copy = copy.model_copy(update={"state": "failed"})
    if invalid == "kind":
        copy = copy.model_copy(update={"kind": "dataset"})
    if invalid == "relation":
        copy.manifest.parents[0] = copy.manifest.parents[0].model_copy(
            update={"relation": "derived_from"}
        )
    if invalid == "parent":
        copy.manifest.parents[0] = copy.manifest.parents[0].model_copy(
            update={"version_id": "unregistered"}
        )
    bindings = registered_serving_copies((source, copy))
    assert bindings == (
        frozenset({("/model", "/serving")}) if invalid is None else frozenset()
    )
    assert (
        model_copy_binding("/workspace/unrelated", "/workspace/serving", bindings)
        == frozenset()
    )
    if invalid is None:
        assert (
            model_copy_binding("/workspace/model", "/workspace/serving", bindings)
            == bindings
        )


def test_serving_copy_requires_both_sources_on_the_same_target_version():
    checkpoint = model("snapshot", "/workspace/checkpoint")
    export = model("export", "/workspace/final")
    copy = model("copy", "/workspace/serving", parent="snapshot")
    second = model("second", "/workspace/serving", parent="export")
    receipt = ("/workspace/checkpoint", "/workspace/serving")
    separate = registered_serving_copies(
        (checkpoint, export, copy, second), receipt_pair=receipt
    )
    assert separate == {("/checkpoint", "/serving")}
    combined = copy.model_copy(
        update={
            "id": "combined",
            "manifest": copy.manifest.model_copy(
                update={"parents": (*copy.manifest.parents, *second.manifest.parents)}
            ),
        }
    )
    group = (checkpoint, export, combined)
    assert registered_serving_copies(group, receipt_pair=receipt) == {
        ("/checkpoint", "/serving"),
        ("/final", "/serving"),
    }
    assert not registered_serving_copies((*group, copy), receipt_pair=receipt)
    assert not registered_serving_copies(
        group, receipt_pair=("/workspace/other", "/workspace/serving")
    )
    export.manifest.summary["weight_files_sha256"] = {"different": "b" * 64}
    assert registered_serving_copies(group, receipt_pair=receipt) == separate
