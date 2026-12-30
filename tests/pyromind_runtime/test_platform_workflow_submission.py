from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from harness_adapter import workflow_submission as module
from pyromind_runtime.domain.context import RequestContext


@pytest.mark.parametrize("found", [True, False])
async def test_training_lookup_checks_addresses_until_a_match(monkeypatch, found):
    seen = []

    def page(out_id, limit):
        seen.append(out_id)
        assert limit == 1
        return SimpleNamespace(
            items=["job"] if found and out_id == "b" else [], next_cursor=None
        )

    client = SimpleNamespace(studio=SimpleNamespace(list_tasks_by_out_id=page))
    monkeypatch.setattr(
        module, "create_workflow_api_client", lambda **kwargs: nullcontext(client)
    )
    result = await module.PlatformWorkflowSubmission().has_tasks_for_out_ids(
        ("a", "b", "c"), RequestContext(user_id="42", cookie="auth_token=ephemeral")
    )
    assert result is found
    assert seen == (["a", "b"] if found else ["a", "b", "c"])


async def test_query_preserves_platform_failure_details(monkeypatch):
    task = SimpleNamespace(status="Failed", error_message="Model preparation failed")
    client = SimpleNamespace(studio=SimpleNamespace(get_task=lambda _: task))
    monkeypatch.setattr(module, "create_workflow_api_client", lambda **kwargs: client)

    result = await module.PlatformWorkflowSubmission().query(
        "42", RequestContext(user_id="42", cookie="auth_token=ephemeral")
    )

    assert result == {
        "task_id": "42",
        "status": "Failed",
        "error_summary": "Model preparation failed",
    }


def test_prepare_uses_storage_dsl_validation_and_marks_training(monkeypatch):
    downloaded: list[str] = []
    monkeypatch.setattr(module, "_default_storage_base_url", lambda: "https://storage")

    def download(**kwargs):
        downloaded.append(kwargs["storage_path"])
        return b"workflow = 'sft'"

    monkeypatch.setattr(module, "download_file_from_pyromind", download)
    monkeypatch.setattr(
        module,
        "ResourceValidatedWorkflowDslExecutor",
        lambda **kwargs: (
            lambda action: SimpleNamespace(
                is_error=False,
                valid=True,
                validated_workflow={
                    "name": "server-normalized",
                    "nodes": [{"data": {"nodeType": "ModelTrainSFTNode"}}],
                    "edges": [],
                },
            )
        ),
    )

    result = module.PlatformWorkflowSubmission._prepare(
        "/workspace/.pyromind-agent/conversation/workflow.py",
        RequestContext(user_id="42", cookie="auth_token=ephemeral"),
    )
    assert downloaded == ["/.pyromind-agent/conversation/workflow.py"]
    summary = result["summary"]
    assert isinstance(summary, dict)
    assert summary["has_training_node"] is True
    workflow = result["workflow"]
    assert isinstance(workflow, dict)
    assert workflow["name"] == "server-normalized"
    assert result["fingerprint"]


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("/workspace/project/workflow.py", "/project/workflow.py"),
        ("/project/workflow.py", "/project/workflow.py"),
    ],
)
def test_prepare_accepts_public_and_storage_api_workflow_paths(
    monkeypatch, path, expected
):
    downloaded: list[str] = []
    monkeypatch.setattr(module, "_default_storage_base_url", lambda: "https://storage")
    monkeypatch.setattr(
        module,
        "download_file_from_pyromind",
        lambda **kwargs: (
            downloaded.append(kwargs["storage_path"]) or b"workflow = 'sft'"
        ),
    )
    monkeypatch.setattr(
        module,
        "ResourceValidatedWorkflowDslExecutor",
        lambda **kwargs: (
            lambda action: SimpleNamespace(
                is_error=False,
                valid=True,
                validated_workflow={
                    "name": "server-normalized",
                    "nodes": [{"data": {"nodeType": "ModelTrainSFTNode"}}],
                    "edges": [],
                },
            )
        ),
    )

    module.PlatformWorkflowSubmission._prepare(path, RequestContext(user_id="42"))

    assert downloaded == [expected]


def test_prepare_rejects_the_former_pi_mount():
    with pytest.raises(ValueError, match="execution-only path"):
        module.PlatformWorkflowSubmission._prepare(
            "/target-workspace/project/workflow.py",
            RequestContext(user_id="42"),
        )


@pytest.mark.parametrize(
    "path",
    [
        "storage/../workflow.py",
        "storage/project/file.txt",
        "/workflow.py",
        # 已删除的别名不能再用于指定工作流。
        "storage/project/workflow.py",
    ],
)
def test_prepare_rejects_non_storage_workflow(path):
    with pytest.raises(ValueError, match="workflow_path"):
        module.PlatformWorkflowSubmission._prepare(path, RequestContext(user_id="42"))


@pytest.mark.parametrize(
    ("route", "env", "cluster", "header"),
    [("c#pre", "pre", "c", "c#pre"), (None, "prod", "us-west-1", "us-west-1")],
)
def test_submit_never_retries_platform_create(monkeypatch, route, env, cluster, header):
    monkeypatch.setenv("APP_ENV", "prod")
    seen: dict = {}

    def create_client(**kwargs):
        seen["routing"] = kwargs
        return object()

    monkeypatch.setattr(module, "create_workflow_api_client", create_client)

    def submit(**kwargs):
        seen.update(kwargs)
        return SimpleNamespace(task_id="task-123")

    monkeypatch.setattr(module, "submit_workflow_task", submit)
    task_id = module.PlatformWorkflowSubmission._submit(
        {"name": "sft"},
        "conversation-1",
        RequestContext(user_id="42", cookie="auth_token=ephemeral", x_cluster=route),
    )
    assert task_id == "task-123"
    assert seen["routing"]["env"] == env
    assert seen["routing"]["cluster"] == cluster
    assert seen["routing"]["headers"] == {"x-cluster": header}
    assert seen["retry_create"] is False
    assert seen["conversation_id"] == "conversation-1"


def test_final_resource_check_uses_effective_workflow_and_request_identity(monkeypatch):
    seen = {}
    effective = {
        "name": "frozen",
        "nodes": [{"id": "gpu", "data": {"config": {"gpu_count": 8}}}],
    }

    class Validator:
        def __init__(self, headers):
            seen["headers"] = headers

        def validate_resources(self, workflow):
            seen["workflow"] = workflow
            return SimpleNamespace(
                valid=False, is_error=True, text="资源不足，max_gpu_count=4"
            )

    monkeypatch.setattr(module, "ResourceValidatedWorkflowDslExecutor", Validator)
    with pytest.raises(ValueError, match="资源不足"):
        module.PlatformWorkflowSubmission._validate_resources(
            effective,
            RequestContext(
                user_id="42",
                cookie="auth_token=test",
                authorization="Bearer test",
                x_cluster="cluster#pre",
            ),
        )
    assert seen["workflow"] == effective
    assert seen["headers"]["x-cluster"] == "cluster#pre"
    assert seen["headers"]["authorization"] == "Bearer test"


def test_final_resource_check_does_not_omit_values_equal_to_client_defaults(
    monkeypatch,
):
    seen = []
    workflow = {
        "name": "w",
        "nodes": [
            {
                "id": "1",
                "data": {
                    "nodeType": "CustomCommandNode",
                    "config": {"gpu_count": 4, "cpu": 8, "memory": 64},
                    "nodeDefinition": {
                        "input": {
                            "required": {
                                "gpu_count": ["INT", {"default": 4}],
                                "cpu": ["INT", {"default": 8}],
                                "memory": ["INT", {"default": 64}],
                            }
                        }
                    },
                },
            }
        ],
        "edges": [],
    }

    class Validator:
        def __init__(self, **kwargs):
            pass

        def validate_resources(self, workflow):
            seen.append(workflow)
            return SimpleNamespace(is_error=False, valid=True)

    monkeypatch.setattr(module, "ResourceValidatedWorkflowDslExecutor", Validator)
    module.PlatformWorkflowSubmission._validate_resources(
        workflow, RequestContext(user_id="42")
    )
    assert seen[0]["nodes"][0]["data"]["config"] == {
        "gpu_count": 4,
        "cpu": 8,
        "memory": 64,
    }
    assert "nodeDefinition" in workflow["nodes"][0]["data"]


def test_prepare_requires_the_validated_workflow_instead_of_reparsing(monkeypatch):
    monkeypatch.setattr(module, "download_file_from_pyromind", lambda **kw: b"workflow")
    monkeypatch.setattr(
        module,
        "ResourceValidatedWorkflowDslExecutor",
        lambda **kw: lambda action: SimpleNamespace(is_error=False, valid=True),
    )
    with pytest.raises(ValueError, match="no validated definition"):
        module.PlatformWorkflowSubmission._prepare(
            "/project/workflow.py", RequestContext(user_id="42")
        )


def test_preparation_defers_only_live_inventory_until_after_version_resolution(
    monkeypatch,
):
    from harness_adapter import workflow_validation as validation

    graph = {"nodes": [], "edges": []}
    calls = []
    monkeypatch.setattr(module, "download_file_from_pyromind", lambda **kw: b"workflow")
    monkeypatch.setattr(
        validation.StructureValidationExecutor,
        "_validate_structure",
        lambda *_: validation.ValidateWorkflowDslObservation.from_text(
            text="ok", valid=True, raw_response={"data": {"workflow": graph}}
        ),
    )

    def inventory(self, workflow, **kwargs):
        calls.append(workflow)
        return validation.WorkflowResourceValidationObservation.from_text(
            text="ok", valid=True
        )

    monkeypatch.setattr(
        validation.ResourceValidatedWorkflowDslExecutor, "validate_resources", inventory
    )
    context = RequestContext(user_id="42")
    prepared = module.PlatformWorkflowSubmission._prepare(
        "/project/workflow.py", context
    )
    assert prepared["workflow"] == graph
    assert calls == []
    resolved = {**graph, "name": "resolved"}
    module.PlatformWorkflowSubmission._validate_resources(resolved, context)
    assert calls == [resolved]
    validation.ResourceValidatedWorkflowDslExecutor()(
        module.ValidateWorkflowDslAction(dsl="workflow", name="tool")
    )
    assert calls == [resolved, graph]


@pytest.mark.parametrize("mode", ["unique", "many", "wrong", "partial", "missing"])
async def test_unique_signed_training_receipt(monkeypatch, mode):
    def page(out_id, limit):
        assert limit == 2
        matches = mode == "many" or (mode != "missing" and out_id == "b")
        item = SimpleNamespace(
            task_id="3602", out_id="wrong" if mode == "wrong" else out_id
        )
        return SimpleNamespace(
            items=[item] if matches else [],
            next_cursor="more" if mode == "partial" else None,
        )

    client = SimpleNamespace(studio=SimpleNamespace(list_tasks_by_out_id=page))
    monkeypatch.setattr(
        module, "create_workflow_api_client", lambda **kw: nullcontext(client)
    )
    result = await module.PlatformWorkflowSubmission().unique_training_receipt(
        ("a", "b"), RequestContext(user_id="42", cookie="auth_token=ephemeral")
    )
    assert result == (("b", "3602") if mode == "unique" else None)
