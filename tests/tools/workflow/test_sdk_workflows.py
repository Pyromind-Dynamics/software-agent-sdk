from __future__ import annotations

import hashlib
import json
import logging
import runpy
import shlex
import subprocess
from pathlib import Path
from unittest.mock import MagicMock
from uuid import uuid4

import httpx
import pytest
from PIL import Image
from pyromind_sdk import DslSubmissionValidationError, PyroMindAPIClient
from pyromind_sdk.client.base import PyroMindAPIError
from pyromind_sdk.client.workflow import DslConverter
from requests import HTTPError, Response
from requests.exceptions import ConnectTimeout, ReadTimeout, SSLError

from pyromind_common.platform import workflows as sdk_workflows
from pyromind_common.platform.credentials import (
    materialize_runtime_environment,
    runtime_environment_prefix,
)
from pyromind_common.platform.evaluation import stage_evaluation
from pyromind_common.platform.evaluation_core import (
    EvaluationOptions,
    inference_command_template,
)
from pyromind_common.platform.preparation import LocalFiles, StagingDirectory
from pyromind_common.platform.reward_worker import bind_training_rewards
from pyromind_common.platform.workflow_replay import render_workflow_template
from pyromind_common.platform.workflows import (
    DebugBudget,
    DebugBudgetPersistenceError,
    WorkflowBatchSubmissionError,
    WorkflowPreparationError,
    WorkflowSubmissionUncertain,
    prepare_debug_workflow,
    prepare_sft_tracking,
    prepare_workflow,
    project_task_out_id,
    submit_debug_workflow,
    submit_validated_workflow,
    submit_validated_workflows,
    submit_workflow,
    submit_workflow_batch,
    validate_resources,
    validate_sft_tracking,
)


PRIVATE_SUBMISSION_DETAILS = (
    "Authorization: fakeKey; rawbody; Cookie: private-cookie; "
    "https://private-user:private-password@studio.test/private-path?private-query=fakeKey"
)


def test_project_evaluation_saves_signed_receipt(
    monkeypatch, tmp_path, direct_sdk, studio_http, capsys
):
    monkeypatch.setenv("PYROMIND_TRAIN_SUBMISSION_DIRECTORY", str(tmp_path))
    monkeypatch.setenv(
        "PYROMIND_PROJECT_EXECUTIONS",
        json.dumps(
            [
                {
                    "project_id": "project",
                    "task_id": "eval",
                    "attempt": 2,
                    "out_ids": {"evaluation": "signed-address"},
                }
            ]
        ),
    )
    studio_http.responses.append(
        (200, {"data": {"task_id": "124", "name": "Eval", "status": "Pending"}})
    )
    submit_workflow(
        direct_sdk,
        {"id": "frozen", "name": "Eval", "nodes": [], "edges": []},
        out_id="signed-address",
    )
    (file,) = tmp_path.glob("eval-*.json")
    assert json.loads(file.read_bytes()) == {
        "task_id": "124",
        "out_id": "signed-address",
        "workflow_id": "frozen",
    }
    output = capsys.readouterr()
    assert "evaluation receipt saved" in output.err
    assert "signed-address" not in output.err + output.out
    assert len(studio_http.requests) == 1


@pytest.mark.parametrize(
    "data",
    [
        {"nodeType": "ModelEvalApiNode"},
        {
            "nodeType": "CustomCommandCPUNode",
            "config": {
                "command": "python3 /workspace/eval/evaluate_predictions.py --run-id 1"
            },
        },
    ],
)
def test_managed_main_agent_cannot_submit_studio_evaluation(monkeypatch, data):
    monkeypatch.setenv("PYROMIND_EVAL_SUBAGENT_ONLY", "1")
    client = MagicMock()
    with pytest.raises(PermissionError, match="run_checkpoint_eval"):
        submit_workflow(
            client,
            {
                "name": "old-evaluation",
                "nodes": [{"data": data}],
                "edges": [],
            },
            out_id="signed",
        )
    client.studio.create.assert_not_called()


def _staged_init(tmp_path):
    run = uuid4()
    relative = f".pyromind-agent/owner/public_data/init/runs/{run}"
    folder = tmp_path / relative
    (tmp_path / "dataset.json").write_text('{"user_prompt_field":"question"}')
    (tmp_path / "evaluation.json").write_text(
        json.dumps(
            {
                "mode": "baseline_predictions",
                "task_prompt": "Evaluate",
                "baseline_dataset_sha256": "a" * 64,
                "generation": {"chat_template_kwargs": {"enable_thinking": True}},
            }
        )
    )
    staged = stage_evaluation(
        EvaluationOptions(
            operation="inference",
            input_path="/workspace/validation.jsonl",
            model_path="/workspace/models/base",
            dataset_config_path="dataset.json",
            evaluation_config_path="evaluation.json",
        ),
        files=LocalFiles(tmp_path),
        run_id=run,
        runtime_dir=Path(__file__).resolve().parents[3]
        / ".agents/skills/inference-evaluation/scripts",
        staging=StagingDirectory(folder, f"/workspace/{relative}"),
    )
    graph = DslConverter().from_python(staged.dsl, name=staged.name)
    graph["id"] = "validated-init"
    return run, folder, staged, graph


@pytest.mark.parametrize(
    "case",
    [
        "ok",
        "missing_context",
        "other_owner",
        "project",
        "wrong_mode",
        "training",
        "changed",
        "wrong_declaration",
        "bad_replay",
        "missing_receipt",
        "wrong_receipt",
        "uncertain",
        "overlap",
        "rejected",
    ],
)
def test_submit_prediction_init(
    case, tmp_path, monkeypatch, direct_sdk, studio_http, capsys
):
    monkeypatch.setattr(sdk_workflows, "WORKSPACE_ROOT", str(tmp_path))
    monkeypatch.setenv("PYROMIND_PREPARATION_CONVERSATION_ID", "owner")
    monkeypatch.setenv("PYROMIND_TASK_CONTEXTS", '{"evaluation":"signed-init"}')
    monkeypatch.setenv("PYROMIND_PROJECT_EXECUTIONS", "[]")
    client = MagicMock()
    client.return_value.__enter__.return_value = direct_sdk
    monkeypatch.setattr(sdk_workflows, "PyroMindAPIClient", client)
    run, folder, staged, graph = _staged_init(tmp_path)
    assert staged.replay_declaration_path is not None
    declaration = staged.replay_declaration_path
    if case == "missing_context":
        monkeypatch.setenv("PYROMIND_TASK_CONTEXTS", '{"workflow_run":"other"}')
    if case == "other_owner":
        monkeypatch.setenv("PYROMIND_PREPARATION_CONVERSATION_ID", "other")
    if case == "project":
        monkeypatch.setenv("PYROMIND_PROJECT_EXECUTIONS", "[{}]")
    if case == "wrong_mode":
        (folder / "evaluation_config.json").write_text('{"mode":"agent_rubric"}')
    if case == "training":
        graph["nodes"].append({"id": "3", "data": {"nodeType": "ModelTrainSFTNode"}})
    if case == "wrong_declaration":
        declaration = tmp_path / "replay-declaration.json"
        declaration.write_bytes(staged.replay_declaration_path.read_bytes())
    if case == "bad_replay":
        declaration.write_text('{"node_bindings":{"unknown":{}}}')
    document = json.dumps(graph).encode()
    path = tmp_path / (hashlib.sha256(document).hexdigest() + ".json")
    path.write_bytes(document + (b" " if case == "changed" else b""))
    receipt = tmp_path / "agent-runs/owner/prepare-init.json"
    if case == "missing_receipt":
        monkeypatch.setattr(
            sdk_workflows, "_save_submission_receipt", MagicMock(side_effect=OSError)
        )
    if case == "wrong_receipt":

        def save(path, data):
            path.write_text(json.dumps({**data, "run_id": str(uuid4())}))

        monkeypatch.setattr(sdk_workflows, "_save_submission_receipt", save)

    def submit():
        sdk_workflows.submit_prediction_init(path, declaration)

    if case == "overlap":
        create = sdk_workflows.create_studio_task

        def overlap(*args, **kwargs):
            # A second caller has passed the same initial receipt check.
            monkeypatch.setattr(sdk_workflows, "create_studio_task", create)
            with pytest.raises(ValueError, match="Do not resubmit"):
                submit()
            return create(*args, **kwargs)

        monkeypatch.setattr(sdk_workflows, "create_studio_task", overlap)
        studio_http.responses.append(
            (
                200,
                {"data": {"task_id": "124", "name": staged.name, "status": "Pending"}},
            )
        )
        submit()
        assert len(studio_http.requests) == 1
        assert json.loads(receipt.read_bytes())["task_id"] == "124"
        return
    if case == "rejected":
        studio_http.responses.extend(
            [
                (403, {"message": "rejected"}),
                (
                    200,
                    {
                        "data": {
                            "task_id": "124",
                            "name": staged.name,
                            "status": "Pending",
                        }
                    },
                ),
            ]
        )
        with pytest.raises(PyroMindAPIError):
            submit()
        assert not receipt.exists()
        submit()
        assert len(studio_http.requests) == 2
        assert json.loads(receipt.read_bytes())["task_id"] == "124"
        return
    if case == "uncertain":
        studio_http.responses.append((503, {"detail": "not confirmed"}))
        with pytest.raises(WorkflowSubmissionUncertain):
            submit()
        with pytest.raises(ValueError, match="Do not resubmit"):
            submit()
        assert len(studio_http.requests) == 1 and not receipt.exists()
        assert not capsys.readouterr().out
        return
    if case not in {"ok", "missing_receipt", "wrong_receipt"}:
        with pytest.raises(ValueError):
            submit()
        assert not studio_http.requests and not receipt.exists()
        return
    studio_http.responses.append(
        (200, {"data": {"task_id": "124", "name": staged.name, "status": "Pending"}})
    )
    if case == "ok":
        submit()
        assert json.loads(receipt.read_bytes())["run_id"] == str(run)
        with pytest.raises(ValueError, match="Do not resubmit"):
            submit()
    else:
        with pytest.raises(RuntimeError, match="accepted.*Do not resubmit"):
            submit()
    client.assert_called_once_with(max_retries=0)
    if case != "ok":
        with pytest.raises(ValueError, match="Do not resubmit"):
            submit()
    assert len(studio_http.requests) == 1
    sent = studio_http.requests[0][1]["workflow"]
    assert sent["execution_argos"][0] == {"out_id": "signed-init"}
    assert sdk_workflows.detach_replay_declaration(sent)[1]
    assert json.loads(capsys.readouterr().out) == {
        "task_id": "124",
        "status": "Pending",
    }


def test_managed_sft_init_binds_validated_graph_and_both_receipts(
    tmp_path, monkeypatch, direct_sdk, studio_http
):
    monkeypatch.setattr(sdk_workflows, "WORKSPACE_ROOT", str(tmp_path))
    monkeypatch.setenv("PYROMIND_TRAIN_SUBMISSION_DIRECTORY", str(tmp_path))
    monkeypatch.setenv("PYROMIND_EVAL_SUBAGENT_ONLY", "1")
    run, folder, staged, graph = _staged_init(tmp_path)
    identity: dict = dict(project_id="project", task_id="bench", attempt=2)
    route = dict(
        conversation_id="owner",
        dataset_sha256="b" * 64,
        validated_graphs=[sdk_workflows.workflow_sha256(graph)],
    )
    entry = dict(**identity, sft_init=route, out_ids={"evaluation": "signed"})
    monkeypatch.setenv("PYROMIND_PROJECT_EXECUTIONS", json.dumps([entry]))
    address = project_task_out_id(**identity, task_kind="evaluation")
    with pytest.raises(ValueError, match="validation set"):
        submit_workflow(direct_sdk, graph, out_id=address)
    route["dataset_sha256"] = "a" * 64
    monkeypatch.setenv("PYROMIND_PROJECT_EXECUTIONS", json.dumps([entry]))
    with pytest.raises(ValueError, match="built-in SFT Init"):
        submit_workflow(direct_sdk, {**graph, "id": "different"}, out_id=address)
    with pytest.raises(PermissionError, match="run_checkpoint_eval"):
        submit_workflow(direct_sdk, graph, out_id="unrelated")
    assert not studio_http.requests
    document = json.dumps(graph).encode()
    receipt = tmp_path / f"{hashlib.sha256(document).hexdigest()}.json"
    receipt.write_bytes(document)
    studio_http.responses.append(
        (200, {"data": {"task_id": "124", "name": staged.name, "status": "Pending"}})
    )
    submit_validated_workflow(
        direct_sdk,
        receipt,
        out_id=address,
        replay_declaration_path=staged.replay_declaration_path,
    )
    assert json.loads((folder / "iteration-init.json").read_bytes()) == {
        "run_id": str(run),
        "task_id": "124",
        "output_dir": str(folder),
    }
    filename = sdk_workflows.evaluation_submission_filename("project:bench:2")
    assert json.loads((tmp_path / filename).read_bytes()) == {
        "task_id": "124",
        "out_id": address,
        "workflow_id": graph["id"],
    }
    with pytest.raises(ValueError, match="iteration-init.json"):
        submit_workflow(direct_sdk, graph, out_id=address)
    assert len(studio_http.requests) == 1


def test_managed_init_rescore_cannot_replace_checkpoint_eval(
    tmp_path, monkeypatch, direct_sdk, studio_http
):
    monkeypatch.setattr(sdk_workflows, "WORKSPACE_ROOT", str(tmp_path))
    monkeypatch.setenv("PYROMIND_EVAL_SUBAGENT_ONLY", "1")
    monkeypatch.setenv("PYROMIND_TASK_CONTEXTS", '{"baseline_score":"signed"}')
    entry = dict(step=0, path="/init/predictions.jsonl", sha256="b" * 64)
    options = EvaluationOptions(
        operation="score", input_path="/init", source_manifest_path="source.json"
    )

    def stage(role):
        (tmp_path / "source.json").write_text(
            json.dumps({"schema_version": 2, "evaluations": [dict(entry, role=role)]})
        )
        return stage_evaluation(
            options,
            files=LocalFiles(tmp_path),
            run_id=uuid4(),
            runtime_dir=Path(__file__).resolve().parents[3]
            / ".agents/skills/inference-evaluation/scripts",
            staging=StagingDirectory(tmp_path / "score", "/workspace/score"),
            frozen_reward={"directory": "/new", "manifest_sha256": "a" * 64},
        )

    with pytest.raises(PermissionError, match="run_checkpoint_eval"):
        stage("checkpoint")
    staged = stage("baseline")
    graph = DslConverter().from_python(staged.dsl, name=staged.name)
    with pytest.raises(PermissionError, match="run_checkpoint_eval"):
        submit_workflow(direct_sdk, graph, out_id="other")
    studio_http.responses.append(
        (200, {"data": {"task_id": "201", "name": staged.name, "status": "Pending"}})
    )
    assert submit_workflow(direct_sdk, graph, out_id="signed").task_id == "201"
    assert len(studio_http.requests) == 1


@pytest.mark.parametrize(
    ("trainer", "context", "out_id"),
    [
        ("ModelTrainSFTNode", "[]", "unknown"),
        ("ModelTrainDPONode", "invalid", "unknown"),
        ("ModelTrainGRPONode", None, "other-task"),
        ("ModelTrainSFTNode", None, "wrong-kind"),
    ],
)
def test_managed_training_requires_current_train_context(
    monkeypatch, trainer, context, out_id
):
    monkeypatch.setenv("PYROMIND_EVAL_SUBAGENT_ONLY", "1")
    if context is None:
        context = json.dumps(
            [
                {
                    "project_id": "project",
                    "task_id": "task",
                    "attempt": 1,
                    "out_ids": {"workflow_run": "other-task", "job": "wrong-kind"},
                    "requires_checkpoint_watch": out_id == "wrong-kind",
                }
            ]
        )
    monkeypatch.setenv("PYROMIND_PROJECT_EXECUTIONS", context)
    client = MagicMock()
    with pytest.raises(ValueError, match="current Train task"):
        submit_workflow(
            client,
            {"nodes": [{"data": {"nodeType": trainer}}], "edges": []},
            out_id=out_id,
        )
    client.studio.create.assert_not_called()


@pytest.mark.parametrize(
    ("directory", "error"),
    [
        (None, "Register the Eval checkpoint watch"),
        ("/workspace/other", "differs from"),
    ],
)
def test_managed_training_requires_a_matching_watch(monkeypatch, directory, error):
    monkeypatch.setenv(
        "PYROMIND_PROJECT_EXECUTIONS",
        json.dumps(
            [
                {
                    "project_id": "project",
                    "task_id": "train",
                    "attempt": 1,
                    "out_ids": {"workflow_run": "signed"},
                    "is_current_turn": True,
                    "requires_checkpoint_watch": True,
                    "checkpoint_directory": directory,
                }
            ]
        ),
    )
    client = MagicMock()
    with pytest.raises(ValueError, match=error):
        submit_workflow(
            client,
            {
                "name": "sft",
                "nodes": [
                    {
                        "id": "train",
                        "data": {
                            "nodeType": "ModelTrainSFTNode",
                            "config": {"output_path": "/workspace/train"},
                        },
                    }
                ],
                "edges": [],
            },
            out_id="signed",
        )
    client.studio.create.assert_not_called()


def test_checkpoint_training_publishes_the_accepted_sdk_receipt(
    monkeypatch, tmp_path, direct_sdk, studio_http
):
    monkeypatch.setenv("PYROMIND_EVAL_SUBAGENT_ONLY", "1")
    monkeypatch.setenv("PYROMIND_TRAIN_SUBMISSION_DIRECTORY", str(tmp_path))
    monkeypatch.setenv(
        "PYROMIND_PROJECT_EXECUTIONS",
        json.dumps(
            [
                {
                    "project_id": "project",
                    "task_id": "train",
                    "attempt": 1,
                    "out_ids": {"workflow_run": "signed"},
                    "is_current_turn": True,
                    "requires_checkpoint_watch": True,
                    "checkpoint_directory": "/workspace/train",
                }
            ]
        ),
    )
    studio_http.responses.append(
        (200, {"data": {"task_id": "111", "name": "sft", "status": "Pending"}})
    )
    config = {"save_steps": 9, "save_total_limit": 2}
    submit_workflow(
        direct_sdk,
        {
            "name": "sft",
            "nodes": [
                {
                    "id": "params",
                    "data": {"nodeType": "TrainingConfigBuilderNode", "config": config},
                },
                {
                    "id": "train",
                    "data": {
                        "nodeType": "ModelTrainSFTNode",
                        "config": {"output_path": "/workspace/train"},
                    },
                },
            ],
            "edges": [
                {
                    "source": "params",
                    "target": "train",
                    "targetHandle": "training_config",
                }
            ],
        },
        out_id="signed",
    )

    (receipt,) = tmp_path.glob("*.json")
    assert json.loads(receipt.read_bytes()) == {
        "task_id": "111",
        "out_id": "signed",
        "checkpoint_directory": "/workspace/train",
    }
    assert len(studio_http.requests) == 1
    nodes = studio_http.requests[0][1]["workflow"]["nodes"]
    submitted_config = nodes[0]["data"]["config"]
    assert submitted_config == {"save_steps": 9, "save_total_limit": 0}
    assert config["save_total_limit"] == 2


@pytest.mark.parametrize("scheduling_field", ["blocked_by", "waiting_for"])
@pytest.mark.parametrize("kind", ["data_preparation", "workflow_run"])
def test_dataset_studio_saves_its_accepted_project_receipt(
    monkeypatch, tmp_path, direct_sdk, studio_http, scheduling_field, kind
):
    monkeypatch.setenv("PYROMIND_TRAIN_SUBMISSION_DIRECTORY", str(tmp_path))
    monkeypatch.setenv(
        "PYROMIND_PROJECT_EXECUTIONS",
        json.dumps(
            [
                {
                    "project_id": "project",
                    "task_id": "dataset",
                    "attempt": 1,
                    "out_ids": {kind: "signed"},
                    "dataset_preflight": kind == "workflow_run",
                    "is_current_turn": True,
                    scheduling_field: ["prior"],
                }
            ]
        ),
    )
    studio_http.responses.append(
        (200, {"data": {"task_id": "112", "name": "Dataset", "status": "Pending"}})
    )
    submit_workflow(
        direct_sdk,
        {"id": "validated-dataset", "name": "Dataset", "nodes": [], "edges": []},
        out_id="signed",
    )
    (receipt,) = tmp_path.glob("dataset-*.json")
    assert json.loads(receipt.read_bytes()) == {
        "task_id": "112",
        "out_id": "signed",
        "workflow_id": "validated-dataset",
    }
    assert len(studio_http.requests) == 1


def test_project_task_out_id_corrects_train_kind_without_falling_back(monkeypatch):
    args: dict = dict(project_id="project", task_id="train", attempt=1)
    entry = {**args, "out_ids": {"workflow_run": "private-signed-address"}}
    monkeypatch.setenv("PYROMIND_PROJECT_EXECUTIONS", json.dumps([entry]))
    with pytest.raises(ValueError, match="task_kind='workflow_run'") as failure:
        project_task_out_id(**args, task_kind="train_run")
    assert "private-signed-address" not in str(failure.value)
    assert (
        project_task_out_id(**args, task_kind="workflow_run")
        == "private-signed-address"
    )


def test_project_task_out_id_explains_offline_context(monkeypatch):
    monkeypatch.delenv("PYROMIND_PROJECT_EXECUTIONS", raising=False)
    with pytest.raises(ValueError, match="mode=platform.*sdk_local"):
        project_task_out_id(
            project_id="project", task_id="train", attempt=1, task_kind="workflow_run"
        )


@pytest.mark.parametrize("case", ["current", "project", "task", "attempt"])
def test_project_task_out_id_requires_exact_current_identity(case, monkeypatch):
    entry = {
        "project_id": "project",
        "task_id": "dataset",
        "attempt": 2,
        "out_ids": {"data_preparation": "opaque-signed-project-context"},
    }
    monkeypatch.setenv("PYROMIND_PROJECT_EXECUTIONS", json.dumps([entry]))
    arguments = {
        "project_id": "other" if case == "project" else "project",
        "task_id": "other" if case == "task" else "dataset",
        "attempt": 1 if case == "attempt" else 2,
        "task_kind": "data_preparation",
    }
    if case == "current":
        assert project_task_out_id(**arguments) == entry["out_ids"]["data_preparation"]
    else:
        with pytest.raises(ValueError, match="current Project/task/attempt"):
            project_task_out_id(**arguments)


@pytest.mark.parametrize(
    "case", ["missing", "invalid", "duplicate", "blocked", "pending", "kind"]
)
def test_project_task_out_id_cannot_bypass_unavailable_context(case, monkeypatch):
    entry = {
        "project_id": "project",
        "task_id": "dataset",
        "attempt": 1,
        "out_ids": {"data_preparation": "signed-context"},
    }
    entries = [entry]
    if case == "missing":
        entries = []
    elif case == "duplicate":
        entries.append(entry)
    elif case in {"blocked", "pending"}:
        entry["out_ids"] = {}
        entry["blocked_by" if case == "blocked" else "waiting_for"] = ["prior"]
    elif case == "kind":
        entry["out_ids"] = {"workflow_run": "other-signed-context"}
    value = "sensitive-invalid-json" if case == "invalid" else json.dumps(entries)
    monkeypatch.setenv("PYROMIND_PROJECT_EXECUTIONS", value)
    with pytest.raises(ValueError) as failure:
        project_task_out_id(
            project_id="project",
            task_id="dataset",
            attempt=1,
            task_kind="data_preparation",
        )
    assert "sensitive-invalid-json" not in str(failure.value)


@pytest.mark.parametrize(
    "case",
    [
        "ordinary",
        "empty",
        "current",
        "chat",
        "generic",
        "other",
        "stale",
        "blocked",
        "waiting",
        "missing",
        "invalid",
    ],
)
def test_submission_preserves_out_id_without_scheduler_gates(
    case, monkeypatch, studio_http, direct_sdk
):
    entry = {
        "project_id": "project",
        "task_id": "train",
        "attempt": 2,
        "is_current_turn": True,
        "out_ids": {"workflow_run": "current-project-out-id"},
    }
    other = {
        **entry,
        "task_id": "other",
        "is_current_turn": False,
        "out_ids": {"workflow_run": "other-project-out-id"},
    }
    if case == "chat":
        entry["is_current_turn"] = False
    entries = [entry, other]
    if case in {"blocked", "waiting"}:
        entry["blocked_by" if case == "blocked" else "waiting_for"] = ["prior"]
    elif case == "missing":
        entry["out_ids"] = {}
    if case == "ordinary":
        monkeypatch.delenv("PYROMIND_PROJECT_EXECUTIONS", raising=False)
    else:
        monkeypatch.setenv(
            "PYROMIND_PROJECT_EXECUTIONS",
            "private-invalid-context"
            if case == "invalid"
            else json.dumps([] if case == "empty" else entries),
        )
    monkeypatch.setenv(
        "PYROMIND_TASK_CONTEXTS",
        "{}" if case == "empty" else json.dumps({"workflow_run": "generic-out-id"}),
    )
    out_id = {
        "ordinary": "generic-out-id",
        "empty": "generic-out-id",
        "generic": "generic-out-id",
        "other": "other-project-out-id",
        "stale": "prior-attempt-out-id",
    }.get(case, "current-project-out-id")
    studio_http.responses.append(
        (200, {"data": {"task_id": "111", "name": "training", "status": "Pending"}})
    )
    assert (
        submit_workflow(direct_sdk, {"name": "training"}, out_id=out_id).task_id
        == "111"
    )
    assert len(studio_http.requests) == 1
    assert studio_http.requests[0][1]["workflow"]["execution_argos"] == [
        {"out_id": out_id}
    ]


def test_replayed_workflow_replaces_only_the_callback_address(direct_sdk, studio_http):
    studio_http.responses.append(
        (200, {"data": {"task_id": "123", "name": "replay", "status": "Pending"}})
    )
    graph = {
        "name": "replay",
        "execution_argos": [
            {"out_id": "original"},
            {"metadata": {"attempt": 1}, "out_id": "stale"},
            None,
        ],
    }
    submit_workflow(direct_sdk, graph, out_id="current")
    assert studio_http.requests[0][1]["workflow"]["execution_argos"] == [
        {"out_id": "current"},
        {"metadata": {"attempt": 1}},
        None,
    ]
    assert graph["execution_argos"][1]["out_id"] == "stale"


@pytest.mark.parametrize("legacy_schema", [False, True])
def test_studio_422_checks_deployed_schema_before_retrying(
    legacy_schema, direct_sdk, studio_http
):
    required = ["name", "workflow"]
    if legacy_schema:
        required.append("out_id")
    studio_http.responses.extend(
        [
            (422, {"detail": "Invalid request parameters"}),
            (
                200,
                {
                    "paths": {
                        "/api/v1/studio/tasks": {
                            "post": {
                                "requestBody": {
                                    "content": {
                                        "application/json": {
                                            "schema": {
                                                "$ref": "#/components/schemas/Create"
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    },
                    "components": {"schemas": {"Create": {"required": required}}},
                },
            ),
        ]
    )
    graph = {"name": "baseline", "execution_argos": [{"execution_mode": "test"}]}
    if legacy_schema:
        studio_http.responses.append(
            (200, {"data": {"task_id": "123", "name": "baseline", "status": "Pending"}})
        )
        task = submit_workflow(direct_sdk, graph, out_id="signed-context")
        assert task.task_id == "123"
        assert studio_http.requests[-1] == (
            "/studio/tasks",
            {"name": "baseline", "workflow": graph, "out_id": "signed-context"},
        )
    else:
        with pytest.raises(PyroMindAPIError) as rejected:
            submit_workflow(direct_sdk, graph, out_id="signed-context")
        assert rejected.value.status_code == 422
    assert studio_http.requests[0][1]["workflow"]["execution_argos"] == [
        {"out_id": "signed-context"},
        {"execution_mode": "test"},
    ]
    assert studio_http.requests[1] == ("/openapi.json", {})
    assert len(studio_http.requests) == (3 if legacy_schema else 2)


@pytest.mark.parametrize(
    "builder", ["WandbConfigBuilderNode", "PyroMindWandbConfigBuilderNode"]
)
def test_submission_requires_platform_wandb_builder(builder, studio_http, direct_sdk):
    api_key = "K" * 40
    graph = {
        "name": "training",
        "nodes": [
            {
                "id": "10",
                "data": {"nodeType": builder, "config": {"wandb_api_key": api_key}},
            }
        ],
        "edges": [],
    }
    if builder == "WandbConfigBuilderNode":
        with pytest.raises(ValueError, match="Use PyroMindWandbConfigBuilderNode"):
            submit_workflow(direct_sdk, graph, out_id="signed-context")
        assert studio_http.requests == []
    else:
        studio_http.responses.append(
            (200, {"data": {"task_id": "111", "name": "training", "status": "Pending"}})
        )
        assert (
            submit_workflow(direct_sdk, graph, out_id="signed-context").task_id == "111"
        )
        assert len(studio_http.requests) == 1
        submitted = studio_http.requests[0][1]["workflow"]
        assert submitted["nodes"][0]["data"]["config"]["wandb_api_key"] == api_key
        assert graph["nodes"][0]["data"]["config"]["wandb_api_key"] == api_key


@pytest.mark.parametrize("api_key", [None, "Auto-fill", "explicit-test-value"])
@pytest.mark.parametrize("node_type", ["ModelTrainSFTNode", "ModelTrainGRPONode"])
def test_training_submission_defaults_only_omitted_wandb_key(
    monkeypatch, studio_http, direct_sdk, api_key, node_type
):
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    config = {"wandb_project": "winogrande-sft", "wandb_name": "wg-train-a1"}
    if api_key is not None:
        config["wandb_api_key"] = api_key
    original = config.copy()
    graph = {
        "name": "training",
        "nodes": [
            {
                "id": "tracking",
                "data": {
                    "nodeType": "PyroMindWandbConfigBuilderNode",
                    "config": config,
                },
            },
            {"id": "train", "data": {"nodeType": node_type, "config": {}}},
        ],
        "edges": [
            {
                "source": "tracking",
                "sourceHandle": "wandb_config",
                "target": "train",
                "targetHandle": "wandb_config",
            }
        ],
    }
    assert validate_sft_tracking(graph) is None
    assert config == original
    checked = []

    def validate(request):
        checked.append(json.loads(request.content)["workflow"])
        return httpx.Response(200, json={"success": True, "data": {"valid": True}})

    with httpx.Client(
        base_url="https://validator.test/", transport=httpx.MockTransport(validate)
    ) as validator:
        assert validate_resources(validator, graph) is None
    assert config == original
    studio_http.responses.append(
        (200, {"data": {"task_id": "111", "name": "training", "status": "Pending"}})
    )

    assert submit_workflow(direct_sdk, graph, out_id="signed-context").task_id == "111"
    submitted = studio_http.requests[0][1]["workflow"]
    assert checked == [{**graph, "nodes": submitted["nodes"]}]
    assert submitted["execution_argos"] == [{"out_id": "signed-context"}]
    assert submitted["nodes"][0]["data"]["config"] == {
        **original,
        "wandb_api_key": api_key or "Auto-fill",
    }
    assert graph["nodes"][0]["data"]["config"] == original


def test_grpo_tracking_does_not_opt_in_or_override_disabled_settings():
    config = {"wandb_project": "explicit"}
    graph = {
        "nodes": [
            {
                "id": "log",
                "data": {
                    "nodeType": "PyroMindWandbConfigBuilderNode",
                    "config": config,
                },
            },
            {"id": "train", "data": {"nodeType": "ModelTrainGRPONode"}},
        ],
        "edges": [],
    }
    assert prepare_sft_tracking(graph) is graph
    assert "wandb_api_key" not in config
    graph["edges"].append(
        {"source": "log", "target": "train", "targetHandle": "wandb_config"}
    )
    config["wandb_api_key"] = ""
    assert prepare_sft_tracking(graph) is graph
    assert config["wandb_api_key"] == ""


def _inference_graph(output="/workspace/datasets/eval/run with spaces"):
    paths = (
        f"{output}/evaluate_inference.py",
        f"{output}/dataset_config.json",
        f"{output}/evaluation_config.json",
        f"{output}/report_spec.json",
    )
    graph = {
        "name": "baseline",
        "nodes": [
            {
                "data": {
                    "nodeType": "CustomCommandCPUNode",
                    "config": {
                        "command": shlex.join(
                            [
                                "python3",
                                paths[0],
                                "--dataset-config",
                                paths[1],
                                "--evaluation-config",
                                paths[2],
                                "--report-spec",
                                paths[3],
                                "--output-dir",
                                output,
                            ]
                        )
                    },
                }
            }
        ],
        "edges": [],
    }
    return graph, paths


@pytest.mark.parametrize(
    "scenario",
    [
        "training_plan",
        "evaluation_only",
        "missing_prompt",
        "blank_prompt",
        "other_context",
        "run_as_address",
        "no_init_address",
        "nested",
        "scoped_runs",
        "custom_staging_root",
        "wrong_run_directory",
        "other_conversation",
        "other_run",
        "prior_score",
        "restart",
        "restart_stale_init",
        "restart_stale_score",
        "restart_same_run",
        "restart_same_task",
        "restart_conflict",
        "write_error",
    ],
)
def test_sdk_saves_only_the_accepted_prepare_init(
    scenario, tmp_path, studio_http, direct_sdk, monkeypatch, caplog
):
    monkeypatch.setattr(sdk_workflows, "WORKSPACE_ROOT", str(tmp_path))
    monkeypatch.setenv("PYROMIND_PREPARATION_CONVERSATION_ID", "conversation")
    monkeypatch.delenv("PYROMIND_ARCHIVED_INIT", raising=False)
    monkeypatch.setenv("PYROMIND_TASK_CONTEXTS", '{"evaluation": "signed-init"}')
    run = "a9b8474f-3279-4d90-8924-ad0283d9fda2"
    owner = "other" if scenario == "other_conversation" else "conversation"
    base = f"/workspace/.pyromind-agent/{owner}/public_data"
    if scenario in {"nested", "other_conversation"}:
        base += "/experiment"
    folder_name = "experiment" if scenario == "scoped_runs" else "init"
    staging = "init_runs" if scenario == "custom_staging_root" else "runs"
    leaf = "other-" + run if scenario == "wrong_run_directory" else run
    output = f"{base}/{folder_name}/{staging}/{leaf}"
    graph, paths = _inference_graph(output)
    prompt = "根据图中尺寸回答问题。"
    scored = scenario in {"evaluation_only", "missing_prompt", "blank_prompt"}
    definition = {
        "run_id": run,
        "input_path": "/samples/init set.jsonl",
        "evaluation_config": (
            {"mode": "agent_rubric"}
            if scored
            else {"mode": "baseline_predictions", "task_prompt": prompt}
        ),
        "inference": {"model_path": "/models/base", "served_model_name": "default"},
    }
    graph["nodes"][0]["data"]["config"]["command"] = render_workflow_template(
        inference_command_template(definition, output),
        values={
            "candidate_model": "/workspace/models/base",
            "graph_run_id": run if scenario != "other_run" else run[::-1],
            "output_uri": output + "/report.json",
        },
    )
    folder = tmp_path / output.removeprefix("/workspace/")
    folder.mkdir(parents=True)
    for path in paths:
        (folder / Path(path).name).touch()
    (folder / "evaluation-definition.json").write_text(json.dumps(definition))
    receipt = tmp_path / "agent-runs/conversation/prepare-init.json"
    old_run = (
        run
        if scenario == "restart_same_run"
        else "5e5bdb90-1936-409c-96be-d3b919e8ed15"
    )
    old_task = 2659 if scenario == "restart_same_task" else 19
    score_run = "f859ec3a-65fa-4661-834a-fdb80c011cda"
    archive = receipt.with_name(f"prepare-init.{old_run}.{score_run}.json")
    previous = {
        "run_id": old_run.replace("-", ""),
        "task_id": old_task,
        "task_prompt": "Original objective",
        "score": {"task_id": 20, "run_id": score_run},
    }
    if scenario == "prior_score" or scenario.startswith("restart"):
        receipt.parent.mkdir(parents=True)
        receipt.write_text(json.dumps(previous))
    if scenario.startswith("restart"):
        expected = {
            "run_id": old_run,
            "task_id": "21" if scenario == "restart_stale_init" else str(old_task),
            "score": {
                "run_id": score_run,
                "task_id": "22" if scenario == "restart_stale_score" else "20",
            },
        }
        monkeypatch.setenv("PYROMIND_ARCHIVED_INIT", json.dumps(expected))
        if scenario == "restart_conflict":
            archive.write_text("{}")
    if scenario == "write_error":
        receipt.parent.parent.touch()
    studio_http.responses.append(
        (200, {"data": {"task_id": "2659", "name": "baseline", "status": "Pending"}})
    )
    if scenario in {"missing_prompt", "blank_prompt"}:
        with pytest.raises(ValueError, match="init_task_prompt"):
            submit_workflow(
                direct_sdk,
                graph,
                out_id="signed-init",
                init_task_prompt=" " if scenario == "blank_prompt" else None,
            )
        assert not studio_http.requests
        assert not receipt.exists()
        return
    if scenario == "no_init_address":
        monkeypatch.setenv("PYROMIND_TASK_CONTEXTS", "{}")
        with pytest.raises(ValueError, match="cannot receive callbacks"):
            submit_workflow(direct_sdk, graph, out_id=run)
        assert not studio_http.requests and not receipt.exists()
        return
    address = "other" if scenario == "other_context" else "signed-init"
    task = submit_workflow(
        direct_sdk,
        graph,
        out_id=run if scenario == "run_as_address" else address,
        init_purpose="evaluation_only" if scored else "training_plan",
        init_task_prompt=prompt if scored else None,
    )
    assert task.task_id == "2659" and len(studio_http.requests) == 1
    if scenario == "run_as_address":
        assert studio_http.requests[0][1]["workflow"]["execution_argos"] == [
            {"out_id": "signed-init"}
        ]
    if scenario == "prior_score" or scenario.startswith("restart_"):
        assert json.loads(receipt.read_bytes()) == previous
        if scenario == "restart_conflict":
            assert archive.read_text() == "{}"
        else:
            assert not archive.exists()
        assert "Do not resubmit" in caplog.text
        return
    if scenario == "restart":
        assert json.loads(archive.read_bytes()) == previous
    if scenario in {
        "other_context",
        "other_run",
        "wrong_run_directory",
        "other_conversation",
        "write_error",
    }:
        assert not receipt.exists()
        if scenario == "write_error":
            assert "accepted Init task 2659" in caplog.text
            assert "Do not resubmit" in caplog.text
        return
    assert json.loads(receipt.read_bytes()) == {
        "task_id": "2659",
        "run_id": run,
        "source_path": "/workspace/samples/init set.jsonl",
        "output_dir": output,
        "task_prompt": prompt,
        "purpose": "evaluation_only" if scored else "training_plan",
    }


@pytest.mark.parametrize("missing_index", [0, 2, None])
def test_sdk_inference_submission_checks_platform_paths(
    missing_index, tmp_path, studio_http, direct_sdk, monkeypatch
):
    graph, paths = _inference_graph()
    workspace = tmp_path / "mounted-storage"
    monkeypatch.setattr(sdk_workflows, "WORKSPACE_ROOT", str(workspace))
    session = tmp_path / "session"
    session.mkdir()
    for index, path in enumerate(paths):
        target = workspace / path.removeprefix("/workspace/")
        target.parent.mkdir(parents=True, exist_ok=True)
        (session / target.name).write_text("local staged file")
        if index != missing_index:
            target.write_text("published file")

    if missing_index is not None:
        with pytest.raises(FileNotFoundError) as exc:
            submit_workflow(direct_sdk, graph, out_id="signed-context")
        assert paths[missing_index] in str(exc.value)
        assert studio_http.requests == []
        return

    studio_http.responses.append(
        (200, {"data": {"task_id": "111", "name": "baseline", "status": "Pending"}})
    )
    assert submit_workflow(direct_sdk, graph, out_id="signed-context").task_id == "111"
    assert len(studio_http.requests) == 1


def test_sdk_inference_submission_can_verify_published_files_without_mount(
    tmp_path, studio_http, direct_sdk, monkeypatch
):
    graph, paths = _inference_graph()
    monkeypatch.setattr(sdk_workflows, "WORKSPACE_ROOT", str(tmp_path / "absent"))
    get_info = MagicMock()
    monkeypatch.setattr(direct_sdk.profile, "get_storage_info", get_info)
    storage = MagicMock()
    file_exists = storage.return_value.__enter__.return_value.file_exists
    file_exists.side_effect = [
        True,
        False,
        True,
        True,
    ]
    monkeypatch.setattr(sdk_workflows, "StorageClient", storage)

    with pytest.raises(FileNotFoundError) as exc:
        submit_workflow(direct_sdk, graph, out_id="signed-context")
    assert paths[1] in str(exc.value)
    assert studio_http.requests == []
    assert [call.args[0] for call in file_exists.call_args_list] == [
        path.removeprefix("/workspace/") for path in paths
    ]


def test_sdk_binds_worker_values_only_in_transport(
    studio_http, direct_sdk, monkeypatch
):
    key = "synthetic-worker-'key;$()"
    monkeypatch.setenv("LLM_AUTH_TOKEN", key)
    declaration = runtime_environment_prefix(("LLM_AUTH_TOKEN",))
    graph = {
        "name": "worker",
        "nodes": [{"data": {"config": {"command": declaration + " python runner.py"}}}],
        "edges": [],
    }
    frozen = json.dumps(graph)
    studio_http.responses.append(
        (200, {"data": {"task_id": "111", "name": "worker", "status": "Pending"}})
    )
    response = submit_workflow(direct_sdk, graph, out_id="signed-context")
    assert response.task_id == "111"
    assert json.dumps(graph) == frozen
    assert key not in frozen
    command = studio_http.requests[0][1]["workflow"]["nodes"][0]["data"]["config"][
        "command"
    ]
    assert "{{pyromind.runtime:" not in command
    assert "export LLM_AUTH_TOKEN=" in command


def test_sdk_submission_error_cannot_echo_worker_key(
    studio_http, direct_sdk, monkeypatch, caplog, capsys
):
    key = "synthetic-secret-returned-without-key-label"
    monkeypatch.setenv("LLM_AUTH_TOKEN", key)
    graph = {
        "name": "worker",
        "nodes": [
            {
                "data": {
                    "config": {
                        "command": runtime_environment_prefix(("LLM_AUTH_TOKEN",))
                        + " python runner.py"
                    }
                }
            }
        ],
    }
    studio_http.responses.append((422, {"detail": key}))
    with caplog.at_level("DEBUG", logger="pyromind_sdk"):
        with pytest.raises(PyroMindAPIError) as failure:
            submit_workflow(direct_sdk, graph, out_id="signed-context")
    assert failure.value.status_code == 422
    assert failure.value.response is None
    assert key not in str(failure.value)
    assert key not in caplog.text
    captured = capsys.readouterr()
    assert key not in captured.out + captured.err
    assert len(studio_http.requests) == 1


def test_worker_environment_preserves_shell_failure_and_quotes_values():
    key = "synthetic-'key;$(printf injected)\nvalue"
    prefix = runtime_environment_prefix(("LLM_AUTH_TOKEN",))

    def command(source):
        graph = {"nodes": [{"data": {"config": {"command": source}}}]}
        prepared = materialize_runtime_environment(graph, {"LLM_AUTH_TOKEN": key})
        return prepared["nodes"][0]["data"]["config"]["command"]

    success = subprocess.run(
        ["/bin/sh", "-c", command(prefix + ' printf %s "$LLM_AUTH_TOKEN"')],
        capture_output=True,
        text=True,
        check=False,
    )
    assert success.returncode == 0
    assert success.stdout == key
    failed = subprocess.run(
        ["/bin/sh", "-c", command("false && " + prefix + " printf ran")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert failed.returncode != 0
    assert failed.stdout == ""


def test_missing_worker_environment_fails_before_sdk_create(
    studio_http, direct_sdk, monkeypatch
):
    monkeypatch.delenv("LLM_AUTH_TOKEN", raising=False)
    graph = {
        "name": "worker",
        "nodes": [
            {
                "data": {
                    "config": {
                        "command": runtime_environment_prefix(("LLM_AUTH_TOKEN",))
                    }
                }
            }
        ],
    }
    with pytest.raises(ValueError, match="worker environment is unavailable"):
        submit_workflow(direct_sdk, graph, out_id="signed-context")
    assert not studio_http.requests


def test_sdk_submits_project_prelabel_before_sft_export(studio_http, direct_sdk):
    out_id = "signed-prelabel"
    graph = {
        "name": "prelabel",
        "nodes": [
            {
                "data": {
                    "nodeType": "CustomCommandCPUNode",
                    "config": {"command": "python prelabel_images.py"},
                }
            }
        ],
        "edges": [],
    }
    studio_http.responses.append(
        (200, {"data": {"task_id": "101", "name": "prelabel", "status": "Pending"}})
    )

    response = submit_workflow(direct_sdk, graph, out_id=out_id)

    assert response.task_id == "101"
    assert studio_http.requests == [
        (
            "/studio/tasks",
            {
                "name": "prelabel",
                "workflow": {**graph, "execution_argos": [{"out_id": out_id}]},
            },
        )
    ]


def test_model_configuration_is_frozen_until_submission(monkeypatch):
    profile = {
        "DF_API_URL": "https://model.invalid/v1/chat/completions",
        "DF_MODEL_NAME": "one",
    }
    monkeypatch.setenv("PYROMIND_DATAFLOW_PROFILES", json.dumps({"text": profile}))
    graph = {
        "nodes": [
            {
                "data": {
                    "config": {
                        "command": runtime_environment_prefix(
                            tuple(profile), profile="text"
                        )
                        + ' printf "%s|%s" "${DF_API_KEY-unset}" "$DF_MODEL_NAME"'
                    }
                }
            }
        ]
    }
    prepared = materialize_runtime_environment(graph)
    executed = subprocess.run(
        ["/bin/sh", "-c", prepared["nodes"][0]["data"]["config"]["command"]],
        env={"DF_API_KEY": "unrelated-worker-key", "DF_MODEL_NAME": "worker-model"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert executed.returncode == 0
    assert executed.stdout == "unset|one"
    profile["DF_MODEL_NAME"] = "two"
    with pytest.raises(ValueError, match="Model configuration changed"):
        materialize_runtime_environment(
            graph, {"PYROMIND_DATAFLOW_PROFILES": json.dumps({"text": profile})}
        )


def test_preparation_and_sdk_use_server_graph_without_product_registration(
    studio_http, direct_sdk
):
    graph = {"name": "server-graph", "nodes": [], "edges": []}
    studio_http.responses.extend(
        [
            (200, {"success": True, "data": {"valid": True, "workflow": graph}}),
            (200, {"success": True, "data": {"valid": True}}),
            (
                200,
                {
                    "success": True,
                    "data": {
                        "task_id": "101",
                        "name": "server-graph",
                        "status": "Pending",
                    },
                },
            ),
        ]
    )
    with httpx.Client(
        base_url=studio_http.url + "/workflows/", trust_env=False
    ) as validator:
        prepared = prepare_workflow(validator, dsl="source = Node(id=1)")
    response = submit_workflow(direct_sdk, prepared, out_id="signed-context")

    assert response.task_id == "101"
    assert [path for path, _ in studio_http.requests] == [
        "/workflows/dsl/validate",
        "/workflows/resources/validate",
        "/studio/tasks",
    ]
    assert studio_http.requests[1][1] == {"workflow": graph}
    assert studio_http.requests[2][1] == {
        "name": "server-graph",
        "workflow": {**graph, "execution_argos": [{"out_id": "signed-context"}]},
    }


@pytest.mark.parametrize("reader", ["Vision", "Text", "Message"])
def test_grpo_checks_reviewed_instruction_in_actual_inputs(
    tmp_path, monkeypatch, reader
):
    monkeypatch.setattr(sdk_workflows, "WORKSPACE_ROOT", str(tmp_path))
    prompt = "Classify the relation. Answer with one label."
    (tmp_path / "task_prompt.md").write_text(prompt)
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "files": {
                    "studio_entry.py": "unused",
                    "task_prompt.md": hashlib.sha256(prompt.encode()).hexdigest(),
                }
            }
        )
    )

    def message(text):
        return {"role": "user", "content": [{"type": "text", "text": text}]}

    def row(text):
        return (
            json.dumps(
                {
                    "question": text,
                    "gt": prompt,
                    "ignored": prompt,
                    "dialog": [message(text), {"role": "assistant", "content": prompt}],
                }
            )
            + "\n"
        )

    def node(name, kind, **config):
        return {"id": name, "data": {"nodeType": kind, "config": config}}

    graph = {
        "name": "training",
        "nodes": [
            node("train", "ModelTrainGRPONode"),
            node(
                "data",
                "DatasetConfigBuilderNode",
                train_data_path="/workspace/train.jsonl",
                val_data_path="/workspace/val.jsonl",
            ),
            node(
                "reader",
                f"DatasetConfigBuilder{reader}Node",
                **(
                    {"messages_field": "dialog"}
                    if reader == "Message"
                    else {
                        "user_prompt_field": "question",
                        "system_prompt_field": "instruction",
                    }
                ),
            ),
            node("reward", "RewardConfigBuilderNode"),
            node(
                "item",
                "RewardItemBuilderCustomNode",
                entry=f"{tmp_path}/studio_entry.py:studio_reward",
            ),
        ],
        "edges": [
            {"source": source, "target": target, "targetHandle": port}
            for source, target, port in [
                ("reader", "data", "dataset_kind_config"),
                ("data", "train", "dataset_config"),
                ("item", "reward", "reward_item_1"),
                ("reward", "train", "reward_config"),
            ]
        ],
    }
    good = row(prompt.replace(". ", ".\n") + "\nSample statement")
    bad = row("Sample statement")
    train, val = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    train.write_text(bad)
    val.write_text(good + bad)
    client = MagicMock()
    client.studio.session.get_adapter.return_value = sdk_workflows.HTTPAdapter(
        max_retries=0
    )
    with pytest.raises(ValueError, match="train_data_path line 1: missing frozen"):
        submit_workflow(client, graph, out_id="train")
    train.write_text(good)
    with pytest.raises(ValueError, match="val_data_path line 2: missing frozen"):
        submit_workflow(client, graph, out_id="train")
    client.studio.create.assert_not_called()
    fixed = json.loads(bad)
    if reader == "Message":
        fixed["dialog"].insert(0, {"role": "system", "content": prompt})
    else:
        fixed["instruction"] = prompt
    val.write_text(json.dumps(fixed))
    sdk_workflows._check_grpo_training_prompts(graph)
    (tmp_path / "task_prompt.md").write_text("changed")
    with pytest.raises(ValueError, match="digest changed"):
        sdk_workflows._check_grpo_training_prompts(graph)


def test_training_validation_failure_identifies_phase_before_create(
    direct_sdk, studio_http, monkeypatch, capsys
):
    def fail_validation(*args):
        raise ValueError("invalid dataset")

    monkeypatch.setattr(sdk_workflows, "_check_sft_training_data", fail_validation)
    with pytest.raises(ValueError, match="invalid dataset"):
        submit_workflow(direct_sdk, {"name": "one", "nodes": []}, out_id="ctx")
    output = capsys.readouterr().err
    assert "training_data_validation failed after" in output
    assert "platform_create" not in output
    assert not studio_http.requests


@pytest.mark.parametrize(("limit", "used"), [(5, 5), (3, 4)])
def test_studio_quota_rejection_reports_usage_after_retries(
    studio_http, direct_sdk, limit, used, caplog, capsys, monkeypatch
):
    waits = []
    monkeypatch.setattr(sdk_workflows, "sleep", waits.append)
    error = {
        "code": "FORBIDDEN",
        "message": (
            f"Instance quota exceeded: studio allows {limit} instances, "
            f"already have {used}"
        ),
    }
    body = {"detail": {"error": error, "metadata": PRIVATE_SUBMISSION_DETAILS}}
    studio_http.responses.extend([(400, body)] * 5)
    with caplog.at_level("DEBUG", logger="pyromind_sdk"):
        with pytest.raises(PyroMindAPIError) as failure:
            submit_workflow(
                direct_sdk, {"name": "one", "nodes": [], "edges": []}, out_id="ctx"
            )
    message = str(failure.value)
    assert "Studio 工作流并发配额已满" in message
    assert f"已占用 {used}/{limit}" in message
    assert "Running" in message and "Pending" in message
    assert "未创建" in message and "重试" in message
    assert failure.value.status_code == 400
    assert failure.value.response is None
    captured = capsys.readouterr()
    assert "fakeKey" not in message + caplog.text + captured.out + captured.err
    assert len(studio_http.requests) == 5
    assert waits == [5, 10, 20, 40]


@pytest.mark.parametrize("status", [403, 503])
def test_create_failure_does_not_retry(studio_http, direct_sdk, status, caplog, capsys):
    studio_http.responses.append((status, {"message": PRIVATE_SUBMISSION_DETAILS}))
    error = PyroMindAPIError if status == 403 else WorkflowSubmissionUncertain
    with caplog.at_level("DEBUG", logger="pyromind_sdk"):
        with pytest.raises(error) as failure:
            submit_workflow(
                direct_sdk, {"name": "one", "nodes": [], "edges": []}, out_id="ctx"
            )
    message = str(failure.value)
    if status == 403:
        assert isinstance(failure.value, PyroMindAPIError)
        assert failure.value.status_code == 403
        assert failure.value.response is None
        assert message == (
            "Platform rejected the submission; inspect validation and permissions"
        )
    else:
        assert "category=unknown" in message
        assert "cause=RetryError" in message
        assert "status_code=unknown" in message
        assert "host=127.0.0.1" in message
    captured = capsys.readouterr()
    assert "training_data_validation completed" in captured.err
    assert "platform_create failed after" in captured.err
    public = message + caplog.text + captured.out + captured.err
    for private in (
        "fakeKey",
        "rawbody",
        "private-cookie",
        "private-user",
        "private-password",
        "private-path",
        "private-query",
    ):
        assert private not in public
    assert len(studio_http.requests) == 1


@pytest.mark.parametrize(
    ("error_type", "prefix", "category", "cause", "status"),
    [
        (PyroMindAPIError, "NameResolutionError", "dns", "NameResolutionError", None),
        (PyroMindAPIError, "ConnectionError", "unknown", "ConnectionError", None),
        (PyroMindAPIError, "", "server", "PyroMindAPIError", 503),
        (ConnectTimeout, "", "connect_timeout", "ConnectTimeout", None),
        (ReadTimeout, "", "read_timeout", "ReadTimeout", None),
        (SSLError, "", "tls", "SSLError", None),
        (HTTPError, "", "http", "HTTPError", 418),
        (ValueError, "", "unknown", "ValueError", None),
    ],
)
def test_uncertain_create_failure_exposes_only_safe_diagnostics(
    studio_http,
    direct_sdk,
    monkeypatch,
    caplog,
    capsys,
    error_type,
    prefix,
    category,
    cause,
    status,
):
    error = error_type(f"{prefix}: {PRIVATE_SUBMISSION_DETAILS}")
    if isinstance(error, PyroMindAPIError):
        error.status_code = status
    if isinstance(error, HTTPError):
        response = Response()
        response.status_code = status
        error.response = response
    if isinstance(error, ConnectTimeout):
        wrapped = PyroMindAPIError(f"NameResolutionError: {PRIVATE_SUBMISSION_DETAILS}")
        wrapped.__cause__ = error
        error = wrapped

    def fail_create(request):
        logging.getLogger("pyromind_sdk").error(PRIVATE_SUBMISSION_DETAILS)
        raise error

    create = MagicMock(side_effect=fail_create)
    monkeypatch.setattr(direct_sdk.studio, "create", create)
    monkeypatch.setattr(
        direct_sdk.studio,
        "base_url",
        "https://private-user:private-password@studio.test/private-path?private-query=fakeKey",
    )

    with caplog.at_level("DEBUG", logger="pyromind_sdk"):
        with pytest.raises(WorkflowSubmissionUncertain) as failure:
            submit_workflow(direct_sdk, {"name": "one"}, out_id="ctx")

    message = str(failure.value)
    assert f"category={category}" in message
    assert f"cause={cause}" in message
    assert f"status_code={status if status is not None else 'unknown'}" in message
    assert "host=studio.test" in message
    captured = capsys.readouterr()
    public = message + caplog.text + captured.out + captured.err
    for private in (
        "fakeKey",
        "rawbody",
        "private-cookie",
        "private-user",
        "private-password",
        "private-path",
        "private-query",
    ):
        assert private not in public
    create.assert_called_once()
    assert studio_http.requests == []


def test_submit_rejects_default_sdk_retry_configuration(studio_http):
    with PyroMindAPIClient(api_key="key", base_url=studio_http.url) as client:
        with pytest.raises(ValueError, match="max_retries=0"):
            submit_workflow(client, {"name": "one"}, out_id="ctx")
    assert not studio_http.requests


def test_quota_retries_only_the_rejected_batch_member(
    studio_http, direct_sdk, monkeypatch
):
    waits = []
    monkeypatch.setattr(sdk_workflows, "sleep", waits.append)

    def accepted(name, task):
        return 200, {
            "success": True,
            "data": {"task_id": task, "name": name, "status": "Pending"},
        }

    studio_http.responses.extend(
        [
            accepted("a", "101"),
            (429, {"message": "busy"}),
            (
                400,
                {"error": {"message": "Instance quota exceeded: studio busy"}},
            ),
            accepted("b", "102"),
        ]
    )
    result = submit_workflow_batch(
        direct_sdk, [{"name": name} for name in "ab"], out_id="ctx"
    )
    assert [task.task_id for task in result] == ["101", "102"]
    assert waits == [5, 10]
    assert len(studio_http.requests) == 4
    assert (
        studio_http.requests[1][1]
        == studio_http.requests[2][1]
        == studio_http.requests[3][1]
    )


@pytest.mark.parametrize(
    "retries,delay", [(0, 30), (1, 60), (2, 120), (11, 120), (12, None)]
)
def test_receipt_backed_studio_submission_never_sleeps(monkeypatch, retries, delay):
    client = MagicMock()
    monkeypatch.setattr(sdk_workflows, "sleep", pytest.fail)
    monkeypatch.setattr(sdk_workflows.time, "time", lambda: 1000)
    error = PyroMindAPIError("private", 429, {"message": "private"})
    client.studio.create.side_effect = error
    request = sdk_workflows.studio_task_request(name="test", workflow={}, out_id="ctx")
    with pytest.raises(sdk_workflows.SubmissionCapacityError) as rejected:
        sdk_workflows.create_studio_task(client, request, deferred_retries=retries)
    assert rejected.value.response is None
    assert "private" not in str(rejected.value)
    if delay is None:
        assert rejected.value.retry is None
    else:
        assert rejected.value.retry == {
            "status_code": 429,
            "reason": "rate_limit",
            "retries": retries + 1,
            "retry_at": 1000 + delay,
        }
    client.studio.create.assert_called_once_with(request)


def test_studio_dsl_stops_on_uncertain_response(monkeypatch):
    client = MagicMock()
    waits = []
    monkeypatch.setattr(sdk_workflows, "sleep", waits.append)
    request = sdk_workflows.studio_task_request(name="a", workflow={}, out_id="ctx")
    client.studio.submit_dsl.side_effect = [
        PyroMindAPIError("busy", 429),
        ReadTimeout(),
    ]
    with pytest.raises(ReadTimeout):
        sdk_workflows.create_studio_task(client, request, dsl="source")
    assert waits == [5]
    first, second = client.studio.submit_dsl.call_args_list
    assert first == second and first.kwargs["out_id"] == "ctx"


@pytest.mark.parametrize(
    "error",
    [
        PyroMindAPIError("invalid", 400, {"error": {"message": "invalid graph"}}),
        PyroMindAPIError("busy", 429, {"data": {"task_id": 1}}),
        PyroMindAPIError("busy", 429, {"data": {"workflow_id": "accepted"}}),
        PyroMindAPIError(
            "busy", 429, {"detail": {"error": {"details": {"task_id": 1}}}}
        ),
    ],
)
def test_studio_other_rejections_never_retry(error, monkeypatch):
    client = MagicMock()
    monkeypatch.setattr(sdk_workflows, "sleep", pytest.fail)
    client.studio.create.side_effect = error
    with pytest.raises(PyroMindAPIError):
        sdk_workflows.create_studio_task(client, MagicMock())
    client.studio.create.assert_called_once()


def test_failed_batch_preserves_accepted_tasks_and_stops(studio_http, direct_sdk):
    studio_http.responses.extend(
        [
            (
                200,
                {
                    "success": True,
                    "data": {"task_id": "101", "name": "a", "status": "Pending"},
                },
            ),
            (503, {"message": "unavailable"}),
        ]
    )
    with pytest.raises(WorkflowBatchSubmissionError) as error:
        submit_workflow_batch(
            direct_sdk, [{"name": name} for name in "abc"], out_id="ctx"
        )
    assert [item.task_id for item in error.value.accepted] == ["101"]
    assert isinstance(error.value.error, WorkflowSubmissionUncertain)
    assert len(studio_http.requests) == 2


def test_resource_rejection_prevents_submission(studio_http):
    graph = {"nodes": [], "edges": []}
    studio_http.responses.extend(
        [
            (200, {"success": True, "data": {"valid": True, "workflow": graph}}),
            (
                200,
                {
                    "success": True,
                    "data": {"valid": False, "errors": [{"code": "NO_CAPACITY"}]},
                },
            ),
        ]
    )
    with httpx.Client(base_url=studio_http.url + "/", trust_env=False) as validator:
        with pytest.raises(WorkflowPreparationError) as error:
            prepare_workflow(validator, dsl="source = Node(id=1)")
    assert error.value.stage == "resources"
    assert error.value.details["errors"] == [{"code": "NO_CAPACITY"}]
    assert len(studio_http.requests) == 2


def test_debug_forces_test_mode_without_mutating_source():
    workflow = {"execution_argos": [{"execution_mode": "prod"}, {"other": "value"}]}
    prepared = prepare_debug_workflow(workflow)
    assert workflow["execution_argos"][0] == {"execution_mode": "prod"}
    assert prepared["execution_argos"] == [
        {"other": "value"},
        {"execution_mode": "test"},
    ]


def test_debug_budget_counts_only_accepted_submissions(
    studio_http, direct_sdk, monkeypatch
):
    waits = []
    monkeypatch.setattr(sdk_workflows, "sleep", waits.append)
    seen = []

    def resource_validation(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"success": True, "data": {"valid": True}})

    studio_http.responses.extend(
        [
            (403, {"message": "rejected"}),
            (429, {"message": "busy"}),
            (
                200,
                {
                    "success": True,
                    "data": {"task_id": "101", "name": "debug", "status": "Pending"},
                },
            ),
        ]
    )
    budget = DebugBudget(maximum=1)
    with httpx.Client(
        base_url="https://validation.test/",
        transport=httpx.MockTransport(resource_validation),
    ) as validator:
        with pytest.raises(PyroMindAPIError):
            submit_debug_workflow(
                direct_sdk,
                {"name": "debug"},
                out_id="ctx",
                budget=budget,
                validator=validator,
            )
        assert budget.accepted == 0
        submit_debug_workflow(
            direct_sdk,
            {"name": "debug"},
            out_id="ctx",
            budget=budget,
            validator=validator,
        )
        assert budget.accepted == 1
        with pytest.raises(ValueError, match="limit reached"):
            submit_debug_workflow(
                direct_sdk,
                {"name": "debug"},
                out_id="ctx",
                budget=budget,
                validator=validator,
            )
    assert len(studio_http.requests) == 3
    assert waits == [5]
    assert len(seen) == 2
    assert all(
        item["workflow"]["execution_argos"] == [{"execution_mode": "test"}]
        for item in seen
    )


def test_debug_budget_reload_preserves_legacy_count_and_other_state(
    tmp_path, studio_http, direct_sdk
):
    path = tmp_path / "business-state.json"
    path.write_text(json.dumps({"pyromind_workflow_attempts": 9, "other": "kept"}))
    reloaded = DebugBudget.load(path)
    studio_http.responses.append(
        (
            200,
            {
                "success": True,
                "data": {"task_id": "101", "name": "debug", "status": "Pending"},
            },
        )
    )
    graph = prepare_debug_workflow({"name": "debug"})
    submit_debug_workflow(
        direct_sdk, graph, out_id="ctx", budget=DebugBudget.load(path), validated=True
    )
    assert json.loads(path.read_text()) == {
        "pyromind_workflow_attempts": 10,
        "other": "kept",
    }
    with pytest.raises(ValueError, match="limit reached"):
        submit_debug_workflow(
            direct_sdk, graph, out_id="ctx", budget=reloaded, validated=True
        )
    assert len(studio_http.requests) == 1


def test_debug_budget_save_failure_keeps_real_accepted_response(
    tmp_path, studio_http, direct_sdk, monkeypatch
):
    studio_http.responses.append(
        (
            200,
            {
                "success": True,
                "data": {"task_id": "101", "name": "debug", "status": "Pending"},
            },
        )
    )
    budget = DebugBudget.load(tmp_path / "business-state.json")

    def fail_save(self):
        raise OSError("disk full")

    monkeypatch.setattr(DebugBudget, "_save", fail_save)
    with pytest.raises(DebugBudgetPersistenceError) as error:
        submit_debug_workflow(
            direct_sdk,
            prepare_debug_workflow({"name": "debug"}),
            out_id="ctx",
            budget=budget,
            validated=True,
        )
    assert error.value.response.task_id == "101"
    assert budget.accepted == 1
    assert len(studio_http.requests) == 1


def test_debug_requires_the_already_validated_test_graph(studio_http, direct_sdk):
    with pytest.raises(ValueError, match="already-validated fixed test graph"):
        submit_debug_workflow(
            direct_sdk,
            {"name": "production"},
            out_id="ctx",
            budget=DebugBudget(),
            validated=True,
        )
    assert not studio_http.requests


@pytest.mark.parametrize("profile_name", ["vision", "text"])
def test_frozen_score_transports_the_declared_profile(
    tmp_path, monkeypatch, profile_name
):
    import hashlib

    from pyromind_common.platform.credentials import matches_bound_profile_command
    from pyromind_common.platform.evaluation import _score_environment
    from pyromind_common.platform.evaluation_core import build_prediction_evaluation_dsl

    profile = {
        "DF_MODEL_NAME": "judge",
        "DF_API_URL": "https://judge.test",
        "DF_API_KEY": "test-only",
    }
    monkeypatch.setenv(
        "PYROMIND_DATAFLOW_PROFILES", json.dumps({profile_name: profile})
    )
    (tmp_path / "calibration.json").write_text(
        json.dumps([{"judge_model": "judge", "judge_profile": profile_name}])
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "judge_kind": "hybrid",
                "requirements": "DF_MODEL_NAME DF_API_KEY DF_API_URL",
            }
        )
    )
    reward = {"manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}
    prefix = _score_environment(reward, manifest)
    assert prefix and "test-only" not in prefix
    dsl = build_prediction_evaluation_dsl(
        {"cpu": 1, "memory": 1, "reward_environment": prefix}, "/out", "run"
    )
    assert prefix in dsl
    command = prefix + " python3 score.py"
    graph = {"nodes": [{"data": {"config": {"command": command}}}]}
    bound = materialize_runtime_environment(graph)["nodes"][0]["data"]["config"][
        "command"
    ]
    assert matches_bound_profile_command(command, bound)
    assert not matches_bound_profile_command(
        command, bound.replace("DF_MODEL_NAME=judge", "DF_MODEL_NAME=other")
    )
    assert not matches_bound_profile_command(command, bound.replace("python3", "echo"))


@pytest.mark.parametrize("missing", ["train", "val", None])
@pytest.mark.parametrize("joined", [False, True])
def test_sft_submission_checks_answer_field_in_both_inputs(
    missing, joined, tmp_path, studio_http, direct_sdk, monkeypatch
):
    monkeypatch.setattr(sdk_workflows, "WORKSPACE_ROOT", str(tmp_path))
    for split in ("train", "val"):
        from PIL import Image

        image = tmp_path / f"{split}.png"
        Image.new("RGB", (2, 2), "red" if split == "train" else "blue").save(image)
        record = {
            "images": [str(image)],
            "user_prompt": "Inspect",
            **({"gt": "A"} if split == missing else {"cot_target": "A"}),
        }
        (tmp_path / f"{split}.jsonl").write_text(json.dumps(record) + "\n")
    graph = {
        "name": "sft",
        "nodes": [
            {
                "id": "data",
                "data": {
                    "nodeType": "DatasetConfigBuilderNode",
                    "config": {
                        "train_data_path": "/workspace/train.jsonl",
                        "val_data_path": "/workspace/val.jsonl",
                    },
                },
            },
            {
                "id": "reader",
                "data": {
                    "nodeType": "DatasetConfigBuilderVisionNode",
                    "config": {
                        "assistant_response_field": "cot_target",
                        "image_field": "images",
                        "user_prompt_field": "user_prompt",
                    },
                },
            },
            {"id": "train", "data": {"nodeType": "ModelTrainSFTNode"}},
        ],
        "edges": [
            {"source": "data", "target": "train", "targetHandle": "dataset_config"},
            {
                "source": "reader",
                "target": "data",
                "targetHandle": "dataset_kind_config",
            },
        ],
    }
    if joined:
        for split in ("train", "val"):
            del graph["nodes"][0]["data"]["config"][f"{split}_data_path"]
            graph["nodes"].append(
                {
                    "id": f"path_{split}",
                    "data": {
                        "nodeType": "PathJoinNode",
                        "config": {
                            "base_path": "/workspace/",
                            "subpath": f"{split}.jsonl",
                        },
                    },
                }
            )
            graph["edges"].append(
                {
                    "source": f"path_{split}",
                    "target": "data",
                    "targetHandle": f"{split}_data_path",
                }
            )
    if missing:
        with pytest.raises(
            ValueError,
            match=rf"{missing} \({missing}\.jsonl\) row 1: cannot read cot_target",
        ):
            submit_workflow(direct_sdk, graph, out_id="signed-context")
        assert studio_http.requests == []
    else:
        studio_http.responses.append(
            (200, {"data": {"task_id": "111", "name": "sft", "status": "Pending"}})
        )
        assert (
            submit_workflow(direct_sdk, graph, out_id="signed-context").task_id == "111"
        )
        assert len(studio_http.requests) == 1


def test_sft_messages_rejects_mixed_arrow_content_before_submission(
    tmp_path, studio_http, direct_sdk, monkeypatch
):
    monkeypatch.setattr(sdk_workflows, "WORKSPACE_ROOT", str(tmp_path))
    messages = [
        {"role": "user", "content": [{"type": "image", "image": "/workspace/a.jpg"}]},
        {"role": "assistant", "content": "answer"},
    ]
    path = tmp_path / "train.jsonl"
    path.write_text(json.dumps({"messages": messages}) + "\n")
    graph = {
        "name": "sft",
        "nodes": [
            {
                "id": "data",
                "data": {
                    "nodeType": "DatasetConfigBuilderNode",
                    "config": {"train_data_path": "/workspace/train.jsonl"},
                },
            },
            {"id": "reader", "data": {"nodeType": "DatasetConfigBuilderMessageNode"}},
            {"id": "train", "data": {"nodeType": "ModelTrainSFTNode"}},
        ],
        "edges": [
            {"source": "data", "target": "train", "targetHandle": "dataset_config"},
            {
                "source": "reader",
                "target": "data",
                "targetHandle": "dataset_kind_config",
            },
        ],
    }
    with pytest.raises(
        ValueError, match="messages.content cannot mix strings and lists"
    ):
        submit_workflow(direct_sdk, graph, out_id="signed-context")
    assert studio_http.requests == []

    messages[1]["content"] = [{"type": "text", "text": "answer"}]
    flat_messages = [
        {"role": "user", "content": [{"type": "text", "text": "<image>Inspect"}]},
        messages[1],
    ]
    path.write_text(
        json.dumps({"messages": flat_messages, "images": ["/workspace/a.jpg"]}) + "\n"
    )
    with pytest.raises(ValueError, match="requires inline image blocks"):
        submit_workflow(direct_sdk, graph, out_id="signed-context")
    assert studio_http.requests == []

    unsupported = [
        {"role": "user", "content": [{"type": "image", "value": "/workspace/a.jpg"}]},
        messages[1],
    ]
    path.write_text(json.dumps({"messages": unsupported}) + "\n")
    with pytest.raises(ValueError, match="populated image or image_url fields"):
        submit_workflow(direct_sdk, graph, out_id="signed-context")
    assert studio_http.requests == []

    from PIL import Image

    Image.new("RGB", (2, 2)).save(tmp_path / "a.jpg")
    messages[0]["content"].append({"type": "text", "text": "Inspect"})
    path.write_text(json.dumps({"messages": messages}) + "\n")
    studio_http.responses.append(
        (200, {"data": {"task_id": "111", "name": "sft", "status": "Pending"}})
    )
    assert submit_workflow(direct_sdk, graph, out_id="signed-context").task_id == "111"


@pytest.mark.parametrize("variadic", [False, True])
def test_submit_adapts_legacy_frozen_grpo_reward(
    tmp_path, direct_sdk, studio_http, variadic
):
    content = tmp_path / "content"
    content.mkdir()
    script = content / "studio_entry.py"
    script.write_text(
        f"def _SCORE(completions, *, cases{', **kwargs' if variadic else ''}):\n"
        "    return [float(c == row['sample']['gt'])\n"
        "            for c, row in zip(completions, cases)]\n"
        "def studio_reward(completions, *args, **kwargs):\n"
        "    scores = _SCORE(completions, *args, **kwargs)\n"
        "    if len(scores) != len(completions): raise ValueError('wrong size')\n"
        "    return scores\n"
    )
    (content / "manifest.json").write_text(
        json.dumps(
            {
                "judge_kind": "code",
                "files": {script.name: hashlib.sha256(script.read_bytes()).hexdigest()},
            }
        )
    )
    entry = f"{script}:studio_reward"
    graph = {
        "name": "frozen-code-training",
        "extra": {
            "pyromind_replay": {
                "output_node_id": "train",
                "original_inputs": {"output_uri": "/workspace/train"},
                "output_uri": "/workspace/runtime/{stage_run_id}/train",
            }
        },
        "nodes": [
            {
                "id": "reward",
                "data": {
                    "nodeType": "RewardItemBuilderCustomNode",
                    "config": {"entry": entry, "weight": 1.0},
                },
            },
            {
                "id": "train",
                "data": {
                    "nodeType": "ModelTrainGRPONode",
                    "config": {"output_path": "/workspace/train"},
                },
            },
        ],
        "edges": [],
    }
    studio_http.responses.append(
        (200, {"data": {"task_id": "2141", "name": graph["name"], "status": "Pending"}})
    )
    submit_workflow(direct_sdk, graph, out_id="signed")
    [(_, request)] = studio_http.requests
    bound = request["workflow"]["nodes"][0]["data"]["config"]
    assert graph["nodes"][0]["data"]["config"]["entry"] == entry
    assert json.loads(bound["kwargs"]) == {"entry": entry, "environment": {}}
    path, name = bound["entry"].rsplit(":", 1)
    assets = request["workflow"]["extra"]["pyromind_replay"]["assets"]
    assert set(assets) == {str(content / "manifest.json"), path}
    assert "assets" not in graph["extra"]["pyromind_replay"]
    reward = runpy.run_path(path)[name](**json.loads(bound["kwargs"]))
    batch = [[{"role": "assistant", "content": "A"}], "B"]
    metadata = {"completion_ids": [[1], [2]], "trainer_state": object()}
    assert reward(completions=batch, ground_truth=["A", "A"], **metadata) == [1, 0]
    assert reward(batch, gt=["B", "B"], **metadata) == [0, 1]
    cases = [{"sample": {"gt": "A"}}, {"sample": {"gt": "B"}}]
    assert reward(batch, cases=cases, gt=["B", "A"], **metadata) == [1, 1]
    with pytest.raises(ValueError, match="one .* per completion"):
        reward(batch, gt=["A"], **metadata)
    with pytest.raises(ValueError, match="one case per completion"):
        reward(batch, cases=cases[:1], **metadata)
    with pytest.raises(TypeError, match="cases"):
        reward(batch, **metadata)

    script.write_text("raise RuntimeError('must not execute during submission')")
    with pytest.raises(ValueError, match="digest"):
        submit_workflow(direct_sdk, graph, out_id="signed")
    assert len(studio_http.requests) == 1


@pytest.mark.parametrize("legacy_kwargs", [None, ""])
def test_submit_binds_frozen_judge_without_explicit_factory_preparation(
    tmp_path, monkeypatch, direct_sdk, studio_http, legacy_kwargs
):
    content = tmp_path / "content"
    content.mkdir()
    script = content / "studio_entry.py"
    script.write_text(
        "import os\n"
        "def studio_reward(completions, *, images=None, cases=None):\n"
        "    assert os.environ['DF_MODEL_NAME'] == 'reviewed-judge'\n"
        "    assert os.environ['DF_API_URL'] == 'https://judge.test/v1'\n"
        "    assert os.environ['DF_API_KEY'] == 'test-only-judge-key'\n"
        "    records = cases or [{'images': group} for group in (images or [])]\n"
        "    for record in records:\n"
        "        refs = record['images']\n"
        "        refs = [refs] if isinstance(refs, str) else refs\n"
        "        assert all(ref.startswith('data:image/') for ref in refs)\n"
        "    return [1.0] * len(completions)\n"
    )
    (content / "manifest.json").write_text(
        json.dumps(
            {
                "judge_kind": "llm",
                "files": {script.name: hashlib.sha256(script.read_bytes()).hexdigest()},
            }
        )
    )
    (content / "calibration.json").write_text(
        json.dumps([{"judge_model": "reviewed-judge", "judge_profile": "vision"}])
    )
    profile = {
        "DF_MODEL_NAME": "reviewed-judge",
        "DF_API_URL": "https://judge.test/v1",
        "DF_API_KEY": "test-only-judge-key",
    }
    monkeypatch.setenv("PYROMIND_DATAFLOW_PROFILES", json.dumps({"vision": profile}))
    config = {"entry": f"{script}:studio_reward", "name": "rubric", "weight": 1.0}
    if legacy_kwargs is not None:
        config["kwargs"] = legacy_kwargs
    graph = {
        "name": "frozen-training",
        "nodes": [
            {
                "id": "reward",
                "data": {"nodeType": "RewardItemBuilderCustomNode", "config": config},
            },
            {"id": "train", "data": {"nodeType": "ModelTrainGRPONode", "config": {}}},
        ],
        "edges": [],
    }
    studio_http.responses.append(
        (200, {"data": {"task_id": "2140", "name": graph["name"], "status": "Pending"}})
    )
    submit_workflow(direct_sdk, graph, out_id="signed")
    [(_, request)] = studio_http.requests
    bound = request["workflow"]["nodes"][0]["data"]["config"]
    assert bound["entry"].endswith("/pyromind_reward_worker.py:build_reward")
    assert config["entry"] == f"{script}:studio_reward"
    assert config.get("kwargs") == legacy_kwargs
    parameters = json.loads(bound["kwargs"])
    assert parameters["environment"]["DF_API_KEY"] == profile["DF_API_KEY"]
    monkeypatch.delenv("PYROMIND_DATAFLOW_PROFILES")
    for name in profile:
        monkeypatch.delenv(name, raising=False)
    factory_file, factory_name = bound["entry"].rsplit(":", 1)
    reward = runpy.run_path(factory_file)[factory_name](**parameters)
    assert reward(["sample"]) == [1.0]
    decoded = Image.new("RGB", (2, 2), (255, 0, 0))
    assert reward(["sample"], images=[[decoded]]) == [1.0]
    case = {"images": [decoded], "sample_id": "original"}
    assert reward(["sample"], cases=[case]) == [1.0]
    assert case["images"][0] is decoded
    Path(factory_file).write_text("raise RuntimeError('outdated worker')\n")
    bind_training_rewards(request["workflow"])
    refreshed = runpy.run_path(factory_file)[factory_name](**parameters)
    assert refreshed(["sample"], images=[[decoded]]) == [1.0]


@pytest.mark.parametrize(
    "problem",
    [
        None,
        "missing_image",
        "corrupt_image",
        "duplicate",
        "changed_data",
        "changed_reader",
        "modified_answer",
        "modified_image",
        "media_isolation",
        "group_overlap",
        "test_overlap",
    ],
)
def test_project_sft_revalidates_actual_training_inputs_before_create(
    tmp_path, studio_http, direct_sdk, monkeypatch, problem
):
    from PIL import Image

    monkeypatch.setattr(sdk_workflows, "WORKSPACE_ROOT", str(tmp_path))
    image = tmp_path / "shared.png"
    Image.new("RGB", (2, 2), "red").save(image)
    fields = {
        "image_field": "images",
        "user_prompt_field": "question",
        "assistant_response_field": "answer",
    }
    for split in ("train", "val"):
        question = (
            "Is it red?"
            if split == "train" or problem == "duplicate"
            else "Is it round?"
        )
        (tmp_path / f"{split}.jsonl").write_text(
            json.dumps(
                {
                    "id": split,
                    "document": "same-document",
                    "images": ["shared.png"],
                    "question": question,
                    "answer": "True",
                }
            )
            + "\n"
        )
    splits = {split: f"/workspace/{split}.jsonl" for split in ("train", "val")}
    reviewed_splits = splits.copy()
    checks = {}
    if problem in (None, "modified_answer", "modified_image"):
        evidence = sdk_workflows.verify_training_data(
            sdk_workflows.TrainingDataSpec(splits=splits, train_fields=fields),
            str(tmp_path),
        )
        checks = {k: row["sha256"] for k, row in evidence["splits"].items()}
        checks["media"] = evidence["media_sha256"]
    if problem == "test_overlap":
        reviewed_splits["test"] = "/workspace/test.jsonl"
        (tmp_path / "test.jsonl").write_bytes((tmp_path / "train.jsonl").read_bytes())
    monkeypatch.setenv(
        "PYROMIND_PROJECT_EXECUTIONS",
        json.dumps(
            [
                {
                    "project_id": "project",
                    "task_id": "sft",
                    "attempt": 1,
                    "out_ids": {"train_lora": "signed-context"},
                    "is_current_turn": True,
                    "training_digests": checks,
                    "training_data": {
                        "splits": reviewed_splits,
                        "train_fields": fields,
                        "group_fields": ["document"]
                        if problem == "group_overlap"
                        else [],
                        **(
                            {"split_unit": "media"}
                            if problem == "media_isolation"
                            else {}
                        ),
                    },
                }
            ]
        ),
    )
    graph = {
        "name": "sft",
        "nodes": [
            {
                "id": "reader",
                "data": {
                    "nodeType": "DatasetConfigBuilderVisionNode",
                    "config": dict(fields),
                },
            },
            {
                "id": "data",
                "data": {
                    "nodeType": "DatasetConfigBuilderNode",
                    "config": {
                        f"{split}_data_path": path for split, path in splits.items()
                    },
                },
            },
            {"id": "train", "data": {"nodeType": "ModelTrainSFTNode"}},
        ],
        "edges": [
            {
                "source": "reader",
                "target": "data",
                "targetHandle": "dataset_kind_config",
            },
            {"source": "data", "target": "train", "targetHandle": "dataset_config"},
        ],
    }
    if problem == "missing_image":
        image.unlink()
    elif problem == "corrupt_image":
        image.write_bytes(b"not an image")
    elif problem == "changed_data":
        (tmp_path / "other.jsonl").write_bytes((tmp_path / "train.jsonl").read_bytes())
        graph["nodes"][1]["data"]["config"]["train_data_path"] = (
            "/workspace/other.jsonl"
        )
    elif problem == "changed_reader":
        graph["nodes"][0]["data"]["config"]["system_prompt_field"] = "system"
    elif problem == "modified_answer":
        changed = tmp_path / "train.jsonl"
        changed.write_text(changed.read_text().replace("True", "False"))
    elif problem == "modified_image":
        Image.new("RGB", (2, 2), "blue").save(image)
    if problem is None:
        sdk_workflows._check_sft_training_data(graph)
    if problem:
        mismatch = {"modified_answer": "train", "modified_image": "media"}.get(problem)
        expected = f"SFT {mismatch} changed after review" if mismatch else None
        with pytest.raises(ValueError, match=expected):
            submit_workflow(direct_sdk, graph, out_id="signed-context")
        assert studio_http.requests == []
    else:
        studio_http.responses.append(
            (200, {"data": {"task_id": "111", "name": "sft", "status": "Pending"}})
        )
        assert (
            submit_workflow(direct_sdk, graph, out_id="signed-context").task_id == "111"
        )
        assert len(studio_http.requests) == 1


@pytest.mark.parametrize("method", ["SFT", "GRPO"])
@pytest.mark.parametrize(
    "reader", ["alias", "messages", "question", "label", "suggestion", "overlap"]
)
def test_train_checks_effective_reader_against_reviewed_examples(
    tmp_path, monkeypatch, method, reader
):
    monkeypatch.setattr(sdk_workflows, "WORKSPACE_ROOT", str(tmp_path))
    budget = MagicMock()
    monkeypatch.setattr(sdk_workflows, "check_token_budget", budget)
    rows = []
    for index in range(2):
        question = f"question {index}"
        rows.append(
            {
                "question": question,
                "answer": "A",
                "prompt": "different" if index and reader == "question" else question,
                "label": "B" if index and reader == "label" else "A",
                "dialog": [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": "A"},
                ],
            }
        )
    path = tmp_path / "train.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)))
    splits = {"train": "/workspace/train.jsonl"}
    if reader == "overlap":
        splits["test"] = "/workspace/test.jsonl"
        (tmp_path / "test.jsonl").write_text(json.dumps(rows[1]))
    reviewed = reader not in {"suggestion", "overlap"}
    planned_field = "question" if reviewed else "suggested_column"
    spec = sdk_workflows.TrainingDataSpec(
        splits=splits,
        train_fields={
            "user_prompt_field": planned_field,
            "assistant_response_field": "answer",
        },
    )
    kind = (
        'DatasetConfigBuilderMessageNode(messages_field="dialog")'
        if reader == "messages"
        else (
            'DatasetConfigBuilderTextNode(user_prompt_field="prompt", '
            'assistant_response_field="label")'
        )
    )
    graph = DslConverter().from_python(
        f"""kind = {kind}
data = DatasetConfigBuilderNode(
    train_data_path="/workspace/train.jsonl",
    dataset_kind_config=kind.dataset_kind_config,
)
train = ModelTrain{method}Node(dataset_config=data.dataset_config)"""
    )

    def check():
        sdk_workflows._check_training_data(
            graph,
            spec,
            grpo=method == "GRPO",
            digests={"train": hashlib.sha256(path.read_bytes()).hexdigest()}
            if reviewed
            else {},
        )

    if reader in {"question", "label", "overlap"}:
        reason = "duplicated" if reader == "overlap" else "row 2: .*reviewed"
        with pytest.raises(ValueError, match=reason):
            check()
        budget.assert_not_called()
    else:
        check()
        assert budget.call_args.kwargs["fields"] == graph["nodes"][0]["data"]["config"]
        assert spec.train_fields["user_prompt_field"] == planned_field


@pytest.mark.parametrize(
    "reader", ["vision_no_prompt", "custom_messages", "changed_collator"]
)
def test_sft_optional_prompts_and_declared_custom_collator_submit_safely(
    tmp_path, studio_http, direct_sdk, monkeypatch, reader
):
    from PIL import Image

    monkeypatch.setattr(sdk_workflows, "WORKSPACE_ROOT", str(tmp_path))
    Image.new("RGB", (2, 2)).save(tmp_path / "image.png")
    if reader == "vision_no_prompt":
        fields = {"image_field": "media", "assistant_response_field": "answer"}
        row = {"media": ["image.png"], "answer": "defect"}
        kind = "DatasetConfigBuilderVisionNode"
        spec_extra = {}
        collator = None
    else:
        fields = {"messages_field": "dialogue", "image_field": "media"}
        row = {
            "media": ["image.png"],
            "dialogue": [
                {"role": "user", "content": "<image>Inspect"},
                {"role": "assistant", "content": "defect"},
            ],
        }
        kind = "DatasetConfigBuilderMessageNode"
        spec_extra = {
            "message_media": "top_level",
            "collator_entry": "project.collator:create",
        }
        collator = (
            "project.other:create"
            if reader == "changed_collator"
            else "project.collator:create"
        )
    (tmp_path / "train.jsonl").write_text(json.dumps(row))
    spec = {
        "splits": {"train": "/workspace/train.jsonl"},
        "train_fields": fields,
        "split_unit": "record",
        **spec_extra,
    }
    monkeypatch.setenv(
        "PYROMIND_PROJECT_EXECUTIONS",
        json.dumps(
            [
                {
                    "project_id": "project",
                    "task_id": "sft",
                    "attempt": 1,
                    "out_ids": {"workflow_run": "signed-context"},
                    "is_current_turn": True,
                    "training_data": spec,
                }
            ]
        ),
    )
    graph = {
        "name": "sft",
        "nodes": [
            {
                "id": "reader",
                "data": {
                    "nodeType": kind,
                    "config": {
                        k: v
                        for k, v in fields.items()
                        if reader == "vision_no_prompt" or k == "messages_field"
                    },
                },
            },
            {
                "id": "data",
                "data": {
                    "nodeType": "DatasetConfigBuilderNode",
                    "config": {"train_data_path": "/workspace/train.jsonl"},
                },
            },
            {"id": "train", "data": {"nodeType": "ModelTrainSFTNode"}},
        ],
        "edges": [
            {
                "source": "reader",
                "target": "data",
                "targetHandle": "dataset_kind_config",
            },
            {"source": "data", "target": "train", "targetHandle": "dataset_config"},
        ],
    }
    if collator:
        graph["nodes"].append(
            {
                "id": "extra",
                "data": {
                    "nodeType": "DatasetExtraConfigBuilderNode",
                    "config": {"sft_collator_entry": collator},
                },
            }
        )
        graph["edges"].append(
            {
                "source": "extra",
                "target": "data",
                "targetHandle": "dataset_extra_config",
            }
        )
    if reader == "changed_collator":
        with pytest.raises(ValueError, match="collator differs"):
            submit_workflow(direct_sdk, graph, out_id="signed-context")
        assert studio_http.requests == []
    else:
        studio_http.responses.append(
            (200, {"data": {"task_id": "111", "name": "sft", "status": "Pending"}})
        )
        assert (
            submit_workflow(direct_sdk, graph, out_id="signed-context").task_id == "111"
        )


@pytest.mark.parametrize(
    "supplied_name", [None, "Business baseline", "Renamed baseline"]
)
def test_replay_workflow_name_is_preserved_before_submission(
    direct_sdk, studio_http, supplied_name
):
    from pyromind_common.platform.workflow_replay import attach_replay_declaration

    workflow = attach_replay_declaration(
        {
            "name": "Business baseline",
            "nodes": [
                {
                    "id": "1",
                    "data": {
                        "nodeType": "CustomCommandCPUNode",
                        "config": {"output_path": "/workspace/run/result.json"},
                    },
                }
            ],
            "edges": [],
        },
        {
            "original_inputs": {"output_uri": "/workspace/run/result.json"},
            "output_uri": "/workspace/runs/{graph_run_id}/result.json",
            "workflow_bindings": {"nodes[0].data.config.output_path": "output_uri"},
        },
    )
    if supplied_name == "Renamed baseline":
        with pytest.raises(ValueError, match="Do not override"):
            submit_workflow(direct_sdk, workflow, out_id="ctx", name=supplied_name)
        assert studio_http.requests == []
    else:
        studio_http.responses.append(
            (
                200,
                {
                    "data": {
                        "task_id": "991",
                        "name": "Business baseline",
                        "status": "Pending",
                    }
                },
            )
        )
        task = submit_workflow(direct_sdk, workflow, out_id="ctx", name=supplied_name)
        assert str(task.task_id) == "991"


@pytest.mark.parametrize("grpo", [True, False])
def test_flat_reader_default_is_checked_in_plan_and_submission(
    tmp_path, monkeypatch, grpo
):
    monkeypatch.setattr(sdk_workflows, "WORKSPACE_ROOT", str(tmp_path))
    fields = {"user_prompt_field": "prompt"}
    spec = sdk_workflows.TrainingDataSpec(
        splits={"train": "/workspace/train.jsonl"}, train_fields=fields
    )
    assert spec.train_fields == {**fields, "assistant_response_field": "gt"}
    trainer = "ModelTrainGRPONode" if grpo else "ModelTrainSFTNode"
    graph = {
        "nodes": [
            {"id": "t", "data": {"nodeType": trainer}},
            {
                "id": "r",
                "data": {"nodeType": "DatasetConfigBuilderTextNode", "config": fields},
            },
            {
                "id": "d",
                "data": {
                    "nodeType": "DatasetConfigBuilderNode",
                    "config": {"train_data_path": spec.splits["train"]},
                },
            },
        ],
        "edges": [
            {"source": "r", "target": "d", "targetHandle": "dataset_kind_config"},
            {"source": "d", "target": "t", "targetHandle": "dataset_config"},
        ],
    }
    path = tmp_path / "train.jsonl"
    path.write_text('{"prompt":"question","gt":"A"}\n')
    sdk_workflows.verify_training_data(spec, str(tmp_path))
    sdk_workflows._check_training_data(graph, spec, grpo=grpo, digests={})
    path.write_text('{"prompt":"question"}\n')
    with pytest.raises(ValueError, match="cannot read gt"):
        sdk_workflows._check_training_data(graph, spec, grpo=grpo, digests={})


@pytest.mark.parametrize(
    "bad",
    [
        "only_prompt",
        "uniform_vision",
        "uniform_no_image",
        "double",
        "missing_image",
        "no_label",
        "leak",
        "wrong_file",
        "changed",
        "valid",
    ],
)
def test_grpo_reviewed_splits_before_submit(tmp_path, monkeypatch, bad):
    from pyromind_common.platform.training_data import TrainingDataSpec

    monkeypatch.setattr(sdk_workflows, "WORKSPACE_ROOT", str(tmp_path))
    prompt = "Return one label."
    monkeypatch.setattr(sdk_workflows, "frozen_task_prompt", lambda *_: prompt)
    fields = {
        "image_field": "media",
        "user_prompt_field": "question",
        "assistant_response_field": "gt",
    }
    Image.new("RGB", (2, 2)).save(tmp_path / "image.png")
    splits = {"train": "/workspace/a.jsonl", "val": "/workspace/b.jsonl"}
    for split, path in splits.items():
        row = {
            "question": prompt + " " + split,
            "media": ["/workspace/image.png"],
            "gt": "yes",
        }
        if bad in ("uniform_vision", "uniform_no_image"):
            row["question"] = prompt
            Image.new("RGB", (2, 2), "white").save(tmp_path / "other.png")
            if split == "val":
                row["media"] = (
                    ["/workspace/other.png"] if bad == "uniform_vision" else []
                )
        if split == "val":
            if bad == "only_prompt":
                row["question"] = prompt
            if bad == "double":
                row["question"] = prompt + " " + row["question"]
            if bad == "missing_image":
                row["media"] = []
            if bad == "no_label":
                row.pop("gt")
            if bad == "leak":
                row["question"] = prompt + " train"
        (tmp_path / Path(path).name).write_text(json.dumps(row) + "\n")
    graph = {
        "nodes": [
            {"id": "t", "data": {"nodeType": "ModelTrainGRPONode"}},
            {"id": "r", "data": {"nodeType": "RewardConfigBuilderNode"}},
            {"id": "i", "data": {"nodeType": "RewardItemBuilderCustomNode"}},
            {
                "id": "b",
                "data": {
                    "nodeType": "DatasetConfigBuilderNode",
                    "config": {
                        "train_data_path": splits["train"],
                        "val_data_path": splits["val"],
                    },
                },
            },
            {
                "id": "v",
                "data": {
                    "nodeType": "DatasetConfigBuilderVisionNode",
                    "config": fields,
                },
            },
        ],
        "edges": [
            {"source": a, "target": b, "targetHandle": c}
            for a, b, c in [
                ("r", "t", "reward_config"),
                ("i", "r", "reward_item_1"),
                ("b", "t", "dataset_config"),
                ("v", "b", "dataset_kind_config"),
            ]
        ],
    }
    if bad == "wrong_file":
        splits["val"] = "/workspace/other.jsonl"
    spec = TrainingDataSpec(train_fields=fields, splits=splits, split_unit="record")

    def check():
        sdk_workflows._check_grpo_training_prompts(graph)
        sdk_workflows._check_training_data(
            graph,
            spec,
            grpo=True,
            digests={"val": "0" * 64} if bad == "changed" else {},
        )

    if bad in ("valid", "uniform_vision"):
        check()
    else:
        with pytest.raises(ValueError):
            check()


def test_monitored_grpo_uses_optimizer_steps_and_keeps_legacy_factory_unchanged(
    tmp_path,
):
    from types import SimpleNamespace

    from pyromind_common.platform.reward_worker import REWARD_FACTORY_SOURCE

    content = tmp_path / "content"
    content.mkdir()
    script = content / "reward.py"
    script.write_text(
        "def studio_reward(completions, **kwargs): return [1.0] * len(completions)"
    )
    (content / "manifest.json").write_text(
        json.dumps(
            {
                "judge_kind": "code",
                "files": {"reward.py": hashlib.sha256(script.read_bytes()).hexdigest()},
            }
        )
    )

    def make(steps):
        cfg = {"entry": str(script) + ":studio_reward"}
        graph = {
            "nodes": [
                {"data": {"nodeType": "RewardItemBuilderCustomNode", "config": cfg}}
            ]
        }
        bind_training_rewards(graph, zero_signal_steps=steps)
        path, name = cfg["entry"].rsplit(":", 1)
        return Path(path), runpy.run_path(path)[name](**json.loads(cfg["kwargs"]))

    old, legacy = make(None)
    path, check = make(5)
    assert path != old and old.read_text() == REWARD_FACTORY_SOURCE
    assert legacy(["x"]) == [1.0]
    state = SimpleNamespace(global_step=0, log_history=[])

    def invoke():
        return check(["x"], trainer_state=state)

    for i in range(5):
        state.global_step = i
        for _ in range(4):
            assert invoke() == [1.0]
        state.log_history.append(
            {"step": i + 1, "reward": 0.0, "reward_std": 0, "grad_norm": 0}
        )
    state.global_step = 5
    with pytest.raises(RuntimeError, match="zero signal"):
        invoke()
    state.log_history[2]["grad_norm"] = 1.0
    assert invoke() == [1.0]
    state.log_history[3]["reward"] = float("nan")
    with pytest.raises(RuntimeError, match="non-finite"):
        invoke()
    state.log_history[3].pop("reward")
    with pytest.raises(RuntimeError, match="missing"):
        invoke()
    with pytest.raises(RuntimeError, match="trainer_state"):
        check(["x"])


@pytest.mark.parametrize(
    "case,error",
    [
        ("pending", "confirmed Train"),
        ("wrong_context", "confirmed Train"),
        ("invalid", "Invalid Project context"),
        ("modified", "workflow changed"),
        ("original", "frozen Reward"),
    ],
)
def test_grpo_rechecks_approval_before_studio(
    monkeypatch, direct_sdk, studio_http, case, error
):
    graph = {
        "name": "已确认的训练",
        "nodes": [{"id": "t", "data": {"nodeType": "ModelTrainGRPONode"}}],
        "edges": [],
    }
    digest = hashlib.sha256(
        json.dumps(
            graph, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()
    execution = {
        "project_id": "project",
        "task_id": "train",
        "attempt": 1,
        "out_ids": {"workflow_run": "current"},
        "reward_manifest_sha256": "a" * 64,
        "validated_workflow_sha256": digest,
        "training_review_pending": case == "pending",
    }
    monkeypatch.setenv(
        "PYROMIND_PROJECT_EXECUTIONS",
        "invalid" if case == "invalid" else json.dumps([execution]),
    )
    if case == "modified":
        graph["nodes"][0]["data"]["config"] = {"output_path": "/workspace/old"}
    with pytest.raises(ValueError, match=error):
        submit_workflow(
            direct_sdk, graph, out_id="wrong" if case == "wrong_context" else "current"
        )
    assert not studio_http.requests


@pytest.fixture
def validated_dsl(tmp_path):
    source = tmp_path / "workflow.py"
    source.write_text('run = CustomCommandCPUNode(id="echo", command="echo hi")')
    workflow = DslConverter().from_python(source.read_text(), name="demo")
    document = json.dumps(workflow).encode()
    receipt = tmp_path / f"{hashlib.sha256(document).hexdigest()}.json"
    receipt.write_bytes(document)
    return receipt, source


@pytest.mark.parametrize("status", [200, 400, 503])
def test_validated_dsl_submission_is_single_shot(
    studio_http, direct_sdk, validated_dsl, status
):
    receipt, source = validated_dsl
    error = {
        "code": "WORKFLOW_VALIDATION_FAILED",
        "details": {
            "task_id": "1679",
            "validation_result": {
                "errors": [{"node_id": "echo", "message": "Invalid input"}]
            },
        },
    }
    studio_http.responses.append(
        (
            status,
            {"data": {"task_id": "42", "name": "demo", "status": "Pending"}}
            if status == 200
            else {"error": error},
        )
    )

    def submit():
        return submit_validated_workflow(
            direct_sdk, receipt, dsl_path=source, out_id="signed"
        )

    if status == 200:
        assert submit().task_id == "42"
    elif status == 400:
        with pytest.raises(DslSubmissionValidationError) as validation:
            submit()
        report = validation.value.report
        assert report.task_id == "1679"
        assert report.errors[0].dsl_variable == "run"
        assert report.errors[0].dsl_line == 1
    else:
        with pytest.raises(WorkflowSubmissionUncertain) as uncertain:
            submit()
        assert uncertain.value.out_id == "signed"
    [(path, request)] = studio_http.requests
    assert path == "/studio/tasks"
    assert request["workflow"]["id"]
    assert request["workflow"]["execution_argos"] == [{"out_id": "signed"}]


def test_server_adjustments_survive_source_submission(
    studio_http, direct_sdk, validated_dsl, monkeypatch
):
    monkeypatch.setenv("PYROMIND_TASK_CONTEXTS", '{"workflow_run":"signed"}')
    receipt, source = validated_dsl
    workflow = json.loads(receipt.read_bytes())
    workflow["id"] = "server-id"
    workflow["nodes"][0]["data"]["config"]["cpu"] = 4
    document = json.dumps(workflow).encode()
    adjusted = receipt.with_name(f"{hashlib.sha256(document).hexdigest()}.json")
    adjusted.write_bytes(document)
    studio_http.responses.append(
        (200, {"data": {"task_id": "42", "name": "demo", "status": "Pending"}})
    )

    submit_validated_workflow(direct_sdk, adjusted, dsl_path=source, out_id="signed")
    [(_, request)] = studio_http.requests
    assert request["workflow"] == {
        **workflow,
        "execution_argos": [{"out_id": "signed"}],
    }


def test_sdk_local_dsl_rejection_never_submits_the_receipt(
    studio_http, direct_sdk, validated_dsl
):
    receipt, source = validated_dsl
    source.write_text("import os\n" + source.read_text())
    with pytest.raises(DslSubmissionValidationError) as rejected:
        submit_validated_workflow(direct_sdk, receipt, dsl_path=source, out_id="signed")
    assert rejected.value.report.stage == "dsl_validation"
    assert rejected.value.report.errors[0].dsl_line == 1
    assert not studio_http.requests


@pytest.mark.parametrize("directory", [None, "/workspace/train"])
def test_grpo_reader_probe_never_claims_train(
    studio_http, direct_sdk, monkeypatch, tmp_path, directory
):
    entry = {
        "project_id": "p",
        "task_id": "train",
        "attempt": 1,
        "out_ids": {"workflow_run": "train", "workflow_debug": "bound"},
        "requires_checkpoint_watch": True,
        "checkpoint_directory": directory,
    }
    monkeypatch.setenv("PYROMIND_PROJECT_EXECUTIONS", json.dumps([entry]))
    monkeypatch.setenv("PYROMIND_TASK_CONTEXTS", '{"workflow_debug":"debug"}')
    monkeypatch.setenv("PYROMIND_EVAL_SUBAGENT_ONLY", "1")
    workflow = {
        "name": "check",
        "id": "probe",
        "nodes": [
            {
                "id": "v",
                "data": {"nodeType": "ModelValidateGRPODataloaderNode", "config": {}},
            }
        ],
        "edges": [],
    }
    with pytest.raises(ValueError, match="workflow_debug"):
        submit_workflow(direct_sdk, workflow, out_id="train")
    document = json.dumps(prepare_debug_workflow(workflow)).encode()
    path = tmp_path / f"{hashlib.sha256(document).hexdigest()}.json"
    path.write_bytes(document)
    budget = DebugBudget()
    with pytest.raises(ValueError, match="cannot use Train"):
        submit_validated_workflow(direct_sdk, path, out_id="bound", budget=budget)
    assert not studio_http.requests and not budget.accepted
    studio_http.responses.append(
        (200, {"data": {"task_id": "42", "name": "check", "status": "Pending"}})
    )
    submit_validated_workflow(direct_sdk, path, out_id="debug", budget=budget)
    assert budget.accepted == 1 and len(studio_http.requests) == 1
    assert studio_http.requests[0][1]["workflow"]["execution_argos"] == [
        {"out_id": "debug"},
        {"execution_mode": "test"},
    ]


@pytest.mark.parametrize("reviewed", [None, "project.custom:collate"])
def test_grpo_reader_real_sample_uses_session_and_reviewed_collator(
    studio_http, direct_sdk, monkeypatch, tmp_path, reviewed
):
    sft_check = MagicMock(wraps=sdk_workflows._check_sft_training_data)
    monkeypatch.setattr(sdk_workflows, "_check_sft_training_data", sft_check)
    path = "/workspace/train.jsonl"
    entry = {
        "project_id": "p",
        "task_id": "train",
        "attempt": 1,
        "is_current_turn": True,
        "out_ids": {"workflow_run": "train"},
        "requires_checkpoint_watch": True,
        "reward_manifest_sha256": "a" * 64,
        "training_data": {
            "splits": {"train": path},
            "train_fields": {"image_field": "images", "assistant_response_field": "gt"},
            "collator_entry": reviewed,
        },
    }
    monkeypatch.setenv("PYROMIND_PROJECT_EXECUTIONS", json.dumps([entry]))
    monkeypatch.setenv(
        "PYROMIND_TASK_CONTEXTS", '{"workflow_debug":"debug","workflow_run":"run"}'
    )
    monkeypatch.setenv("PYROMIND_EVAL_SUBAGENT_ONLY", "1")

    def node(identity, kind, **config):
        return {"id": identity, "data": {"nodeType": kind, "config": config}}

    extra = node("extra", "DatasetExtraConfigBuilderNode")
    graph = {
        "name": "reader-check",
        "id": "probe",
        "nodes": [
            node("vision", "DatasetConfigBuilderVisionNode"),
            extra,
            node("data", "DatasetConfigBuilderNode", train_data_path=path),
            node("probe", "ModelValidateGRPODataloaderNode", limit=2, rollout_size=4),
        ],
        "edges": [
            {"source": source, "target": target, "targetHandle": port}
            for source, target, port in [
                ("vision", "data", "dataset_kind_config"),
                ("extra", "data", "dataset_extra_config"),
                ("data", "probe", "dataset_config"),
            ]
        ],
    }
    with pytest.raises(ValueError, match="session workflow_run"):
        submit_workflow(direct_sdk, graph, out_id="unknown")
    with pytest.raises(ValueError, match="cannot use Train"):
        submit_workflow(direct_sdk, graph, out_id="train")
    mixed = {**graph, "nodes": [*graph["nodes"], node("train", "ModelTrainGRPONode")]}
    with pytest.raises(ValueError, match="current Train task"):
        submit_workflow(direct_sdk, mixed, out_id="run")
    if not reviewed:
        extra["data"]["config"]["grpo_collator_entry"] = (
            "train.data.default_vision_grpo_collate:create_grpo_collate_fn"
        )
    with pytest.raises(ValueError, match="collator differs"):
        submit_workflow(direct_sdk, graph, out_id="run")
    assert not studio_http.requests
    extra["data"]["config"] = {"grpo_collator_entry": reviewed} if reviewed else {}
    document = json.dumps(graph).encode()
    receipt = tmp_path / f"{hashlib.sha256(document).hexdigest()}.json"
    receipt.write_bytes(document)
    studio_http.responses.append(
        (200, {"data": {"task_id": "42", "name": "check", "status": "Pending"}})
    )
    submit_validated_workflow(direct_sdk, receipt, out_id="run")
    sft_check.assert_not_called()
    [(_, request)] = studio_http.requests
    assert request["workflow"]["execution_argos"] == [{"out_id": "run"}]
    assert request["workflow"]["nodes"] == graph["nodes"]


def test_receipt_integrity_and_debug_are_checked_before_create(
    studio_http, direct_sdk, validated_dsl, monkeypatch
):
    monkeypatch.setenv("PYROMIND_TASK_CONTEXTS", '{"workflow_debug":"test"}')
    receipt, _ = validated_dsl
    budget = DebugBudget()
    with pytest.raises(ValueError, match="test_mode"):
        submit_validated_workflow(direct_sdk, receipt, out_id="test", budget=budget)
    document = json.dumps(
        prepare_debug_workflow(json.loads(receipt.read_bytes()))
    ).encode()
    debug = receipt.with_name(f"{hashlib.sha256(document).hexdigest()}.json")
    debug.write_bytes(document)
    with pytest.raises(ValueError, match="budget"):
        submit_validated_workflow(direct_sdk, debug, out_id="test")
    with pytest.raises(ValueError, match="workflow_debug"):
        submit_validated_workflow(direct_sdk, receipt, out_id="test")
    with pytest.raises(ValueError, match="workflow_debug"):
        submit_validated_workflow(direct_sdk, debug, out_id="run", budget=budget)
    receipt.write_bytes(document)
    with pytest.raises(ValueError, match="receipt changed"):
        submit_validated_workflow(direct_sdk, receipt, out_id="test", budget=budget)
    assert not studio_http.requests
    studio_http.responses.append(
        (200, {"data": {"task_id": "42", "name": "demo", "status": "Pending"}})
    )
    submit_validated_workflow(direct_sdk, debug, out_id="test", budget=budget)
    assert budget.accepted == 1
    assert studio_http.requests[0][1]["workflow"]["execution_argos"] == [
        {"out_id": "test"},
        {"execution_mode": "test"},
    ]


def test_receipt_batch_stops_before_invalid_receipt(
    studio_http, direct_sdk, validated_dsl
):
    receipt, source = validated_dsl
    studio_http.responses.append(
        (200, {"data": {"task_id": "42", "name": "demo", "status": "Pending"}})
    )
    with pytest.raises(WorkflowBatchSubmissionError) as failure:
        submit_validated_workflows(direct_sdk, [receipt, source, receipt], out_id="ctx")
    assert [task.task_id for task in failure.value.accepted] == ["42"]
    assert len(studio_http.requests) == 1
