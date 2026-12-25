import hashlib
import json
from dataclasses import replace
from typing import Any
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from pyromind_common.platform.evaluation_jobs import sample_ids_digest
from pyromind_runtime.application.conversation_runtime import ConversationRuntime
from pyromind_runtime.application.preparation import Preparations
from pyromind_runtime.application.reward_reviews import (
    case_review_card,
    checkpoint_review_baseline,
    read_case_html,
)
from pyromind_runtime.application.user_input_coordinator import (
    UserInputValidationError,
    validate_answers,
)
from pyromind_runtime.application.versions import Versions
from pyromind_runtime.domain.commands import InputResponseCommand
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.errors import ProductRuntimeError
from pyromind_runtime.domain.events import ProductEvent
from pyromind_runtime.domain.experiment_plans import PlanConflictError
from pyromind_runtime.domain.preparation import (
    BaselineInputs,
    BaselineScore,
    PreparationBaseline,
    SetIterationPlan,
)
from pyromind_runtime.domain.user_input import InputHtmlArtifact, PendingUserInput
from pyromind_runtime.infrastructure.file_artifact_snapshots import (
    FileArtifactSnapshots,
)
from pyromind_runtime.infrastructure.sqlite_version_store import SQLiteVersionStore
from pyromind_runtime.ports.harness import DelegatedRole, SessionSpec

from .fake_adapter import FakeAdapter
from .test_preparation import (
    preparation_setup as preparation_setup,
    ready_request as ready_request,
)


@pytest.fixture
def scored_batch():
    ids = ["a", "b", "c", "d"]
    baseline = PreparationBaseline(
        predictions_sha256="1" * 64,
        run_id="init",
        sample_ids=tuple(ids),
        cluster="test",
        output_dir="/out",
        request=BaselineInputs(
            source_path="/source",
            dataset_path="/test.jsonl",
            dataset_sha256="a" * 64,
            model_path="base",
            task_prompt="read",
            dataset_mapping={},
        ),
    )
    data = dict(
        baseline_run_id="init",
        predictions_sha256="1" * 64,
        judge_model="visual-judge",
        sample_sha256="a" * 64,
        cases=[
            dict(
                case_id=i,
                overall_score=1,
                html_artifact=dict(path=f"public_data/{i}.html", sha256="2" * 64),
                criteria=[
                    dict(
                        id="value",
                        label="数值",
                        levels=["0", "1"],
                        machine_level="1",
                        reason="数值匹配",
                    )
                ],
            )
            for i in ids
        ],
    )
    return baseline, data


def test_review_reports_invalid_cases_and_prediction_digest_together(scored_batch):
    baseline, data = scored_batch
    data["predictions_sha256"] = "1" * 66
    for case in data["cases"]:
        case["prediction_summary"] = {"source_id": "private sample"}
    raw = json.dumps(data)
    with pytest.raises(ValueError) as error:
        case_review_card(raw, hashlib.sha256(raw.encode()).hexdigest(), baseline)
    message = str(error.value)
    assert message.count("prediction_summary") == 1
    assert "private sample" not in message
    assert "predictions_sha256" in message
    assert "/workspace/out/predictions.jsonl" in message


@pytest.mark.parametrize(
    ("field", "value"),
    [("baseline_run_id", "other"), ("predictions_sha256", "2" * 64)],
)
def test_review_rejects_other_baselines(scored_batch, field, value):
    baseline, data = scored_batch
    raw = json.dumps({**data, field: value})
    with pytest.raises(ValueError, match=field):
        case_review_card(raw, hashlib.sha256(raw.encode()).hexdigest(), baseline)


def test_four_independent_visual_judgments(scored_batch):
    baseline, data = scored_batch
    ids = baseline.sample_ids
    raw = json.dumps(data)
    digest = hashlib.sha256(raw.encode()).hexdigest()
    card = case_review_card(raw, digest, baseline).request
    assert card is not None
    pending = PendingUserInput(request_id="review", **card.model_dump())
    answers: list[dict[str, Any]] = [
        dict(question_id=i, option_id="correct") for i in ids
    ]
    answers[1]["option_id"] = "incorrect"

    def command():
        return InputResponseCommand.model_validate(
            dict(
                request_id="review",
                command_id="response",
                status="answered",
                answers=answers,
            )
        )

    with pytest.raises(UserInputValidationError):
        validate_answers(pending, command())
    answers[1]["corrections"] = [
        dict(field_id="value", expected_level="0", feedback="漏了直径符号")
    ]
    validate_answers(pending, command())
    assert (
        command().model_dump()["answers"][1]["corrections"][0]["feedback"]
        == "漏了直径符号"
    )
    with pytest.raises(ValueError, match="changed"):
        case_review_card(raw + " ", digest, baseline)

    answers[:] = [dict(question_id="rubric", text="允许轻微偏移，漏检应扣分")]
    with pytest.raises(UserInputValidationError):
        validate_answers(pending, command())
    combined = PendingUserInput.model_validate(
        {
            "request_id": "review",
            "questions": [
                *(q.model_dump() for q in pending.questions),
                {
                    "id": "rubric",
                    "prompt": "确认评分规则？",
                    "submit_if_all": "correct",
                    "options": [
                        {"id": "approve", "label": "冻结"},
                        {"id": "revise", "label": "反馈"},
                    ],
                },
            ],
        }
    )
    validate_answers(combined, command())
    answers[:] = [dict(question_id="rubric", option_id="approve")]
    with pytest.raises(UserInputValidationError):
        validate_answers(combined, command())


@pytest.mark.parametrize("use_snapshots", [True, False])
@pytest.mark.parametrize("judge_kind", ["code", "llm"])
@pytest.mark.parametrize(
    ("active_project", "iteration"),
    [
        (True, False),
        (False, False),
        (False, True),
        (False, "new_init"),
        (False, "predictions"),
    ],
)
async def test_only_reviewed_candidate_can_be_frozen(
    preparation_setup,
    tmp_path,
    use_snapshots,
    judge_kind,
    ready_request,
    active_project,
    monkeypatch,
    iteration,
):
    store, owner, policy = preparation_setup
    review_tool = (
        "review_iteration_reward_cases" if iteration else "review_reward_cases"
    )
    if iteration:
        policy = policy.model_copy(
            update={
                "allowed_roles": (),
                "workflow_nodes": tuple(
                    n.model_copy(update={"roles": ()}) for n in policy.workflow_nodes
                ),
            }
        )
    source = b'{"id":"a","prediction":"A"}'
    digest = hashlib.sha256(source).hexdigest()
    storage = Mock()
    platform = AsyncMock()
    platform.query.return_value = {"status": "succeeded"}
    context = RequestContext(
        user_id=owner.user_id, profile_id=owner.profile_id, x_cluster="test"
    )
    scope = owner.conversation_id
    root = tmp_path / "conversations"
    adapter = FakeAdapter()
    adapter.capabilities = adapter.capabilities.model_copy(
        update={"user_input_reply": True}
    )
    snapshots = FileArtifactSnapshots(tmp_path / "artifacts")
    runtime = ConversationRuntime(
        root,
        adapter,
        preparation_store=store,
        external_task_query=platform,
        evaluation_storage_factory=lambda ctx: storage,
        versions=Versions(
            SQLiteVersionStore(tmp_path / "versions.db"),
            snapshots,
        ),
    )
    try:
        await runtime.create_conversation(
            SessionSpec(
                conversation_id=scope,
                user_id=owner.user_id,
                profile_id=owner.profile_id,
                workspace_root=str(root / scope),
                preparation_policy=policy,
                user_input_enabled=True,
                delegated_roles=() if iteration else (DelegatedRole(name="eval"),),
                tool_allowlist=(
                    review_tool,
                    "terminal",
                    "sdk_query",
                    "set_iteration_plan",
                    "run_checkpoint_eval",
                )
                if iteration
                else (review_tool,),
            ),
            context,
        )
        await runtime._ensure_active(scope, context)
        baseline = PreparationBaseline(
            predictions_sha256=digest,
            run_id="init",
            sample_ids=("a",),
            status="completed",
            cluster="test",
            output_dir="/out",
            request=BaselineInputs(
                source_path="/source",
                dataset_path="/test.jsonl",
                dataset_sha256="a" * 64,
                model_path="base",
                task_prompt="read",
                dataset_mapping={},
            ),
        )
        current = store.get(owner)
        store.save(
            owner, current.model_copy(update={"baseline": baseline}), current.revision
        )
        original = None
        active_state = None
        if active_project:
            current = store.get(owner)
            ready = Preparations(store).set_plan(
                owner, ready_request, policy, current.revision
            )
            original = store.activate(
                owner, ready.revision, "first-project", cluster="test"
            )
            active_state = store.get(owner)
            predictions = json.dumps({"id": "a", "prediction": "answer"})
            dataset = json.dumps({"id": "a", "response": "answer"})
            row = {
                "kind": "checkpoint",
                "status": "completed",
                "checkpoint": "step-1",
                "config": {
                    "model_path": "selected",
                    "rubric": "read",
                    "sample_data": "/workspace/datasets/dev.jsonl",
                },
                "receipt": {
                    "phase": "report_ready",
                    "run_id": "selected-validation",
                    "predictions_path": (
                        "/workspace/evaluations/selected/predictions.jsonl"
                    ),
                    "verified_sample_ids_sha256": sample_ids_digest([{"id": "a"}]),
                    "verified_execution": {
                        "run_id": "selected-validation",
                        "model_path": "selected",
                        "checkpoint": "step-1",
                    },
                },
            }
            ledger = Mock()
            ledger.attempts.return_value = [row]
            runtime.checkpoint_evaluations = ledger
            storage = Mock()
            contents = {
                "/datasets/dev.jsonl": dataset.encode(),
                "/evaluations/selected/predictions.jsonl": predictions.encode(),
            }
            storage.read.side_effect = contents.__getitem__
            runtime._evaluation_storage_factory = lambda _: storage
            baseline = checkpoint_review_baseline(row, baseline, predictions, dataset)
            workspace_read = runtime.read_workspace_text

            async def relative_read(conversation_id, path, context, **kwargs):
                assert not path.startswith("/")
                return await workspace_read(conversation_id, path, context, **kwargs)

            monkeypatch.setattr(runtime, "read_workspace_text", relative_read)

        def review_state():
            state = store.get(owner)
            pending = state.iteration_reward_review
            if not active_project or pending is None:
                return state
            return state.model_copy(
                update={
                    "case_review": pending.case_review,
                    "reward_review": pending.reward_review,
                    "approved_reward": pending.approved_reward,
                    "reward_approval_id": pending.approved_reward.approval_id
                    if pending.approved_reward
                    else None,
                }
            )

        before = None
        if iteration:
            ready = Preparations(store).set_plan(
                owner,
                ready_request.model_copy(update={"training_method": "sft"}),
                policy,
                store.get(owner).revision,
            )
            original = store.activate(owner, ready.revision, "activate", cluster="test")
            before = store.get(owner)
            assert (
                "PYROMIND_ITERATION_BASELINE"
                not in await runtime.platform_sdk_context(scope, context)
            )
            metadata = await runtime.platform_sdk_read_scope(
                scope, context, "sdk_query", "iteration_baseline", None
            )
            assert metadata == {"approved": False, "task_prompt": "read"}
            assert store.get(owner) == before
            if iteration == "predictions":
                data = ready_request.model_dump(mode="json")
                data["plan"]["tasks"][0]["id"] = "next"
                data.update(entry_task_id="next", training_method="sft")
                await _check_new_init(
                    runtime,
                    runtime._store(scope),
                    owner,
                    original,
                    before,
                    context,
                    None,
                    data,
                    storage,
                    platform,
                    store,
                    policy,
                )
                return
        prefix = "public_data/rubric_work"
        directory = root / scope / prefix / "candidate"
        directory.mkdir(parents=True)
        files = {
            "task_prompt.md": "read",
            "reward.py": (
                "def studio_reward(completions, **kwargs): return []\n"
                "def parse_record(row): return row\n"
                "def score_case(case,response): return 1.0"
            ),
            "rubric.json": json.dumps(
                {
                    "items": [{"criterion": "value", "evaluator": judge_kind}],
                    "levels": {"pass": 1, "fail": 0},
                    "aggregation": "mean",
                }
            ),
            "calibration_review.json": json.dumps(
                [
                    {
                        "case_id": "a",
                        "predictions_sha256": baseline.predictions_sha256,
                        "score": 0.389,
                        "summary": "数值",
                    }
                ]
            ),
        }
        if judge_kind == "llm":
            files["calibration.json"] = "[]"
            files["task_prompt.md"] = "read\n"
        for name, content in files.items():
            (directory / name).write_text(content)
        html = "<!doctype html><p>原始证据</p>"
        if use_snapshots:
            html += "<!--" + "x" * (2 * 1024 * 1024) + "-->"
        (directory.parent / "a.html").write_text(html)
        case = {
            "case_id": "a",
            "overall_score": 0.3889,
            "criteria": [
                dict(
                    id="value",
                    label="数值",
                    levels=["0", "1"],
                    machine_level="1",
                    reason="匹配",
                )
            ],
            "html_artifact": {
                "path": prefix + "/a.html",
                "sha256": hashlib.sha256(html.encode()).hexdigest(),
            },
        }

        def batch():
            raw = json.dumps(
                dict(
                    baseline_run_id=baseline.run_id,
                    predictions_sha256=baseline.predictions_sha256,
                    cases=[case],
                )
            )
            (directory.parent / "batch.json").write_text(raw)
            return dict(
                batch_path=prefix + "/batch.json",
                batch_sha256=hashlib.sha256(raw.encode()).hexdigest(),
                candidate_directory="candidate",
                judge_kind=judge_kind,
            )

        async def review(tool, args, request_id):
            return await runtime.preparation_review(
                scope, tool, args, request_id, context
            )

        with pytest.raises(PermissionError, match="not enabled"):
            await review("request_reward_bundle_review", batch(), "freeze")
        calibration_path = directory / "calibration_review.json"
        required = "calibration.json" if judge_kind == "llm" else "reward.py"
        (directory / required).unlink()
        initial = await review(review_tool, batch(), "initial")
        assert initial.request and initial.request.presentation
        assert [q.id for q in initial.request.questions] == ["a"]
        assert initial.request.questions[0].evidence
        assert not initial.accepted_result
        assert review_state().reward_review is None
        (directory / required).write_text(files[required])
        if judge_kind == "llm":
            calibration_path.write_text("")
            with pytest.raises(json.JSONDecodeError):
                await review(review_tool, batch(), "empty")
            calibration_path.unlink()
            for prompt in ("read something else", "read ", "read\n\n"):
                (directory / "task_prompt.md").write_text(prompt)
                with pytest.raises(ValueError, match="task prompt differs"):
                    await review(review_tool, batch(), "changed")
            (directory / "task_prompt.md").write_text(files["task_prompt.md"])
        product = runtime._store(scope)
        for request_id, verdict in (("r1", "incorrect"), ("r2", "correct")):
            card = await review(review_tool, batch(), request_id)
            assert card.request is not None
            assert review_state().approved_reward is None
            if request_id == "r2":
                assert card.request.questions[0].previous_score == 0.3889
                assert card.request.questions[0].review_fields[0].previous_level == "1"
            product.append(
                ProductEvent(
                    event_id=request_id,
                    conversation_id=scope,
                    type="input.requested",
                    payload={
                        "request_id": request_id,
                        **card.request.model_dump(
                            mode="json",
                            exclude=(
                                {}
                                if use_snapshots
                                else {"questions": {"__all__": {"evidence_snapshot"}}}
                            ),
                        ),
                    },
                )
            )
            if use_snapshots:
                (directory.parent / "a.html").unlink()
                retry = await review(review_tool, batch(), request_id)
                assert retry.request is not None
                assert (
                    retry.request.questions[0].evidence_snapshot
                    == card.request.questions[0].evidence_snapshot
                )
            assert (
                await runtime.read_input_html(scope, request_id, context, "a") == html
            )
            if use_snapshots and request_id == "r1":
                event = next(
                    event
                    for event in product.replay()
                    if event.type == "input.requested"
                    and event.payload.get("request_id") == request_id
                )
                persisted = PendingUserInput.model_validate(event.payload)
                snapshot = persisted.questions[0].evidence_snapshot
                assert snapshot is not None
                restored = FileArtifactSnapshots(tmp_path / "artifacts")
                assert (
                    restored.read_text(snapshot, context, max_bytes=4 * 1024 * 1024)
                    == html
                )
                snapshot_path = snapshots.path(snapshot.storage_ref, context)
                snapshot_path.write_text("<p>tampered</p>")
                with pytest.raises(ValueError, match="digest changed"):
                    await runtime.read_input_html(scope, request_id, context, "a")
                snapshot_path.write_text(html)
            with pytest.raises(PermissionError):
                await runtime.read_input_html(
                    scope, request_id, replace(context, profile_id="foreign"), "a"
                )
            with pytest.raises(FileNotFoundError):
                await runtime.read_input_html(scope, request_id, context, "other")
            (directory.parent / "a.html").write_text(html)
            answers: list[dict[str, Any]] = [dict(question_id="a", option_id=verdict)]
            if verdict == "incorrect":
                answers[0]["corrections"] = [
                    dict(field_id="value", expected_level="0", feedback="漏读 Ø")
                ]
            action = card.request.questions[-1]
            assert action.submit_if_all == "correct"
            answers.append(
                dict(
                    question_id=action.id,
                    option_id="approve" if verdict == "correct" else "revise",
                )
            )
            if verdict == "incorrect":
                with pytest.raises(UserInputValidationError):
                    await runtime.submit_command(
                        scope,
                        InputResponseCommand.model_validate(
                            dict(
                                request_id=request_id,
                                command_id="mixed-approve",
                                status="answered",
                                answers=[
                                    answers[0],
                                    dict(question_id=action.id, option_id="approve"),
                                ],
                            )
                        ),
                        context,
                    )
            if verdict == "correct":
                (directory / "reward.py").write_text(files["reward.py"] + "\n# revised")
                with pytest.raises(ValueError, match="different scored batch"):
                    await review(review_tool, batch(), request_id)
            await runtime.submit_command(
                scope,
                InputResponseCommand.model_validate(
                    dict(
                        request_id=request_id,
                        command_id=request_id + "-answer",
                        status="answered",
                        answers=answers,
                    )
                ),
                context,
            )
            if verdict == "incorrect":
                assert review_state().approved_reward is None
                case["criteria"][0].update(machine_level="0", reason="漏读 Ø")
                case["overall_score"] = 0
                record = json.loads(files["calibration_review.json"])
                for field, value, error in (
                    ("case_id", "foreign", "Calibration cases differ"),
                    ("predictions_sha256", "2" * 64, "Calibration predictions differ"),
                ):
                    calibration_path.write_text(
                        json.dumps([{**record[0], field: value}])
                    )
                    with pytest.raises(ValueError, match=error):
                        await review(review_tool, batch(), "mismatched")
                if judge_kind == "llm":
                    calibration_path.unlink()
                else:
                    calibration_path.write_text(files["calibration_review.json"])
        if iteration:
            assert original and before
            state = store.get(owner)
            assert store.project(owner) == original
            assert state.training_method == "sft" and state.approved_reward is None
            assert state.iteration_reward
            assert state.iteration_reward.case_review.previous_request_ids == (
                "initial",
                "r1",
            )
            with pytest.raises(PlanConflictError):
                store.save_iteration_review(owner, before, state.iteration_reward)
            approved = state.iteration_reward.approved_bundle()
            assert approved and approved.approval_result() == card.accepted_result
            with monkeypatch.context() as guard:
                guard.setattr(
                    runtime,
                    "_capture_plan_progress",
                    AsyncMock(side_effect=AssertionError),
                )
                guard.setattr(
                    type(product), "issue_task_out_id", Mock(side_effect=AssertionError)
                )
                metadata = await runtime.platform_sdk_read_scope(
                    scope, context, "sdk_query", "iteration_baseline", None
                )
                assert metadata == {
                    "approved": True,
                    **approved.approval_result(),
                    "predictions_path": "/out/predictions.jsonl",
                    "predictions_sha256": digest,
                }
            env = await runtime.platform_sdk_context(scope, context)
            assert env["PYROMIND_EVAL_SUBAGENT_ONLY"] == "1"
            binding = json.loads(env["PYROMIND_ITERATION_BASELINE"])
            assert binding["predictions_sha256"] == digest
            assert binding["validation"] == {"path": "/test.jsonl", "sha256": "a" * 64}
            assert (
                binding["frozen_reward"] == approved.approval_result()["frozen_reward"]
            )
            data = ready_request.model_dump(mode="json")
            data["plan"]["tasks"][0]["id"] = "next"
            data.update(entry_task_id="next", training_method="rubric_rl")
            request = SetIterationPlan.model_validate(data)
            with pytest.raises(ValueError, match="reward_approval_id"):
                state.iteration_bundle(request)
            data.update(reward_approval_id=approved.approval_id)
            with pytest.raises(ValueError, match="baseline_score"):
                await runtime._iteration_reward_score(
                    owner,
                    original,
                    state,
                    SetIterationPlan.model_validate(data),
                    product.load_snapshot(),
                    context,
                )
            if iteration == "new_init":
                await _check_new_init(
                    runtime,
                    product,
                    owner,
                    original,
                    state,
                    context,
                    approved,
                    data,
                    storage,
                    platform,
                    store,
                    policy,
                )
                return
            out = f"/agent-runs/{scope}/score"
            run = str(uuid4())
            data.update(baseline_score=dict(run_id=run, task_id="123", output_dir=out))
            request = SetIterationPlan.model_validate(data)

            async def verify():
                return await runtime._iteration_reward_score(
                    owner, original, state, request, product.load_snapshot(), context
                )

            with pytest.raises(ValueError, match="verified Studio receipt"):
                await verify()
            correlation = product.resolve_task_correlation(binding["out_id"])
            runtime.register_external_task(
                scope,
                {
                    "task_id": "123",
                    "kind": "workflow_run",
                    "status": "succeeded",
                    "correlation": correlation.model_dump(mode="json"),
                },
            )

            async def read_status():
                return await runtime.platform_sdk_read_scope(
                    scope, context, "sdk_query", "get_task", None
                )

            with monkeypatch.context() as guard:
                initial = product.load_snapshot()
                guard.setattr(runtime, "_capture_plan_progress", AsyncMock())
                guard.setattr(type(product), "load_snapshot", lambda self: initial)
                assert "evaluation_callback" not in await read_status()
                initial = initial.model_copy(
                    update={"active_run_id": "callback:123:succeeded:notice"}
                )
                assert (await read_status())["evaluation_callback"] == {
                    "task_id": "123",
                    "status": "succeeded",
                }

                async def inspect():
                    return await runtime.platform_sdk_read_scope(
                        scope, context, "sdk_query", "inspect_workflow_task", None
                    )

                assert "workflow_callback" not in await inspect()
                score_snapshot = initial
                task = initial.external_tasks[-1]
                assert task.task_id == "123"
                for kind in ("workflow_run", "workflow_debug"):
                    signed = product.resolve_task_correlation(
                        product.issue_task_out_id(
                            correlation.model_copy(
                                update={
                                    "task_kind": kind,
                                    "origin_run_id": "probe",
                                    "signature": None,
                                }
                            )
                        )
                    )
                    probe = task.model_copy(
                        update={
                            "kind": kind,
                            "run_id": "probe",
                            "correlation": signed,
                            "x_cluster": signed.cluster,
                        }
                    )
                    initial = score_snapshot.model_copy(
                        update={"external_tasks": (probe,)}
                    )
                    expected = {"task_id": "123", "status": "succeeded"}
                    assert (await inspect())["workflow_callback"] == expected
                    assert (await read_status())["workflow_callback"] == expected
                    for changes in (
                        {"run_id": "other"},
                        {"x_cluster": "other"},
                        {"kind": "data_preparation"},
                    ):
                        initial = score_snapshot.model_copy(
                            update={
                                "external_tasks": (probe.model_copy(update=changes),)
                            }
                        )
                        assert "workflow_callback" not in await inspect()
                initial = score_snapshot
                guard.setattr(
                    type(product), "verify_task_correlation", lambda *_: False
                )
                assert "evaluation_callback" not in await read_status()
            manifest = approved.snapshot.storage_ref + "/manifest.json"
            rows = out + "/steps/0/predictions.jsonl"
            outputs = {
                manifest: snapshots.path(manifest, context).read_bytes(),
                "/out/predictions.jsonl": source,
                out + "/batch_result.json": json.dumps(
                    dict(
                        run_id=run,
                        reward_manifest_sha256=approved.manifest_digest,
                        steps=[
                            dict(
                                role="baseline",
                                metrics=dict(
                                    source_sha256=digest,
                                    request_count=0,
                                    completed_scores=1,
                                ),
                            )
                        ],
                    )
                ).encode(),
                rows: b'{"id":"a","prediction":"B","overall_score":0}',
            }
            storage.read.side_effect = outputs.__getitem__
            with pytest.raises(ValueError, match="prediction contents"):
                await verify()
            assert store.project(owner) == original
            outputs[rows] = b'{"id":"a","prediction":"A","overall_score":0}'
            score = await verify()
            assert score and score.status == "completed"
            saved = Preparations(store).set_iteration_plan(
                owner, request, policy, state.revision, verified_score=score
            )
            assert saved.revision == state.revision + 1
            assert saved.plan_history[-1].plan == original.plan
            assert saved.iteration_reward is None
            assert saved.phase == "ready" and store.project(owner) == original
            store.activate(
                owner, saved.revision, "confirm-iteration", cluster=original.cluster
            )
            assert saved.baseline and saved.baseline.scoring == score
            assert await runtime.project_reward(scope, context) == approved
            assert await runtime.evaluation_reward(scope, context)
            assert (
                "PYROMIND_ITERATION_BASELINE"
                not in await runtime.platform_sdk_context(scope, context)
            )
            return
        assert review_state().case_review.previous_request_ids == ("initial", "r1")
        approved = review_state().approved_reward
        assert approved and approved.approval_result() == card.accepted_result
        frozen_dir = approved.snapshot.storage_ref
        manifest = json.loads(
            snapshots.path(f"{frozen_dir}/manifest.json", context).read_text()
        )
        assert manifest["calibration"] == [
            {
                "case_id": "a",
                "predictions_sha256": baseline.predictions_sha256,
                "score": case["overall_score"],
                "summary": "机器评分 · 数值（0）" if judge_kind == "llm" else "数值",
            }
        ]
        assert calibration_path.exists() == (judge_kind == "code")
        prompt_path = snapshots.path(f"{frozen_dir}/task_prompt.md", context)
        assert prompt_path.read_text() == baseline.request.task_prompt
        assert (directory / "task_prompt.md").read_text() == files["task_prompt.md"]
        rubric = json.loads(
            snapshots.path(f"{frozen_dir}/rubric.json", context).read_text()
        )
        assert rubric["levels"] == {"pass": 1, "fail": 0}
        assert rubric["items"][0]["evaluator"] == judge_kind
        assert rubric["items"][0]["id"]
        # A frozen bundle can be bound before a separate Studio scoring job.
        state = review_state()
        assert state.reward_approval_id == approved.approval_id
        request = ready_request.model_copy(update={"training_method": "rubric_rl"})
        training_policy = policy.model_copy(
            update={"baseline_required_for": ("measure",)}
        )
        if active_project:
            assert store.project(owner) == original
            assert active_state is not None
            assert store.get(owner).revision == active_state.revision
            assert store.get(owner).plan == active_state.plan
            assert store.get(owner).training_method == active_state.training_method
            assert store.get(owner).approved_reward == active_state.approved_reward
            body = request.model_dump(mode="json")
            body["plan"]["tasks"][0]["id"] = "next-evaluation"
            body["entry_task_id"] = "next-evaluation"
            ready = Preparations(store).set_iteration_plan(
                owner,
                SetIterationPlan.model_validate(body),
                training_policy,
                state.revision,
            )
            assert ready.reward_for_plan() == approved
            assert store.project(owner) == original
            assert ready.iteration_reward_review is None
            return
        ready = Preparations(store).set_plan(
            owner, request, training_policy, state.revision
        )
        assert ready.reward_for_plan() == approved
        assert ready.baseline is not None
        assert ready.baseline.scoring is None

        # Feedback on these results does not replace the approved artifact.
        score = BaselineScore(
            run_id="score",
            task_id="verified-score",
            status="completed",
            output_dir="/scores",
            reward_directory=approved.snapshot.storage_ref,
            reward_manifest_sha256=approved.manifest_digest,
        )
        store.save(
            owner,
            ready.model_copy(
                update={"baseline": baseline.model_copy(update={"scoring": score})}
            ),
            ready.revision,
        )
        feedback = batch()
        del feedback["candidate_directory"]
        await review("review_reward_cases", feedback, "feedback")
        persisted = review_state()
        assert persisted.case_review.request_id == "feedback"
        assert persisted.reward_for_plan() == approved
        assert persisted.baseline.scoring == score
        assert product.load_snapshot().pending_inputs == ()
    finally:
        await runtime.close()


def test_review_evidence_accepts_task_specific_html_and_rejects_changed_content():
    from pyromind_runtime.application.reward_reviews import verify_case_html
    from pyromind_runtime.domain.user_input import InputHtmlArtifact

    def artifact(html):
        return InputHtmlArtifact(
            path="public_data/case.html",
            sha256=hashlib.sha256(html.encode()).hexdigest(),
        )

    text = "<table><tr><td>输入文本</td><td>预测结果</td></tr></table>"
    verify_case_html(text, artifact(text), "case")
    image = (
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lE"
        "QVR42mP8/x8AAwMCAO+jGQAAAABJRU5ErkJggg=="
    )
    html = f'<img src="data:image/png;base64,{image}">'
    verify_case_html(html, artifact(html), "case")
    for content, error in ((None, "missing"), ("", "empty"), (html + " ", "changed")):
        with pytest.raises(ValueError, match=error) as caught:
            verify_case_html(content, artifact(html), "case")
        assert artifact(html).path in str(caught.value)
    assert artifact(html).sha256 in str(caught.value)
    assert hashlib.sha256((html + " ").encode()).hexdigest() in str(caught.value)


@pytest.mark.parametrize("failure", ["missing", "stale", "unavailable", "storage"])
async def test_case_evidence_retries_reads_without_rescoring(failure):
    html = "<p>证据</p>"
    artifact = InputHtmlArtifact(
        path="public_data/case.html", sha256=hashlib.sha256(html.encode()).hexdigest()
    )
    attempts = 0

    async def read(path):
        nonlocal attempts
        assert path == artifact.path
        attempts += 1
        if attempts == 1:
            if failure == "missing":
                return None
            if failure == "stale":
                return "<p>上一版</p>"
            if failure == "storage":
                raise OSError("temporary storage failure")
            raise ProductRuntimeError("harness_operation_failed", "temporarily offline")
        return html

    assert await read_case_html(read, artifact, "a") == html
    assert attempts == 2


async def test_case_evidence_stops_retrying_and_preserves_permission_errors():
    artifact = InputHtmlArtifact(path="public_data/case.html", sha256="a" * 64)
    attempts = 0

    async def read(path):
        nonlocal attempts
        attempts += 1
        raise OSError("storage offline")

    with pytest.raises(
        ProductRuntimeError, match="Case evidence unavailable"
    ) as caught:
        await read_case_html(read, artifact, "a")
    assert caught.value.code == "reward_review_unavailable"
    assert attempts == 3

    async def forbidden(path):
        raise PermissionError("foreign conversation")

    with pytest.raises(PermissionError):
        await read_case_html(forbidden, artifact, "a")

    async def malformed(path):
        raise ValueError("invalid snapshot manifest")

    with pytest.raises(ValueError, match="invalid snapshot manifest"):
        await read_case_html(malformed, artifact, "a")


@pytest.mark.parametrize(
    "invalid", [None, "test", "model", "checkpoint", "run", "samples", "prompt"]
)
def test_iteration_reward_uses_verified_validation_predictions(invalid):
    predictions = json.dumps({"id": "a", "prediction": "True"}) + "\n"
    dataset = json.dumps({"id": "a", "response": "True"}) + "\n"
    baseline = PreparationBaseline(
        cluster="test",
        run_id="init",
        output_dir="/init",
        request=BaselineInputs(
            source_path="/source",
            dataset_path="/init.jsonl",
            dataset_sha256="a" * 64,
            model_path="base",
            task_prompt="read",
            dataset_mapping={},
        ),
    )
    receipt = {
        "phase": "report_ready",
        "run_id": 355,
        "predictions_path": "/workspace/output/355/predictions.jsonl",
        "verified_sample_ids_sha256": sample_ids_digest([{"id": "a"}]),
        "verified_execution": {
            "run_id": 355,
            "model_path": "/workspace/models/selected",
            "checkpoint": "/workspace/train/checkpoint-120",
        },
    }
    row = {
        "kind": "checkpoint",
        "status": "completed",
        "checkpoint": "/workspace/train/checkpoint-120",
        "receipt": receipt,
        "config": {
            "model_path": "/workspace/models/selected",
            "sample_data": "/workspace/dev.jsonl",
            "rubric": "read and score",
        },
    }
    if invalid == "test":
        row["kind"] = "test"
    elif invalid in {"model", "checkpoint", "run"}:
        receipt["verified_execution"][
            {"model": "model_path", "checkpoint": "checkpoint", "run": "run_id"}[
                invalid
            ]
        ] = "wrong"
    elif invalid == "samples":
        dataset = json.dumps({"id": "b"})
    elif invalid == "prompt":
        row["config"]["rubric"] = "different task"
    if invalid:
        with pytest.raises(ValueError, match="verified validation inference"):
            checkpoint_review_baseline(row, baseline, predictions, dataset)
        return
    result = checkpoint_review_baseline(row, baseline, predictions, dataset)
    assert result.run_id == "355"
    assert result.request.model_path == "/workspace/models/selected"
    assert result.request.dataset_path == "/workspace/dev.jsonl"
    assert result.sample_ids == ("a",)
    assert result.predictions_sha256 == hashlib.sha256(predictions.encode()).hexdigest()
    assert baseline.run_id == "init"


async def _check_new_init(
    runtime,
    product,
    owner,
    original,
    state,
    context,
    approved,
    data,
    storage,
    platform,
    store,
    policy,
):
    from pyromind_runtime.application.checkpoint_summary import load_checkpoint_baseline
    from pyromind_runtime.application.preparation_baseline import load_baseline_ids
    from pyromind_runtime.domain.snapshot import TimelineOperation

    run = str(uuid4())
    out = f"/agent-runs/{owner.conversation_id}/baseline/{run}"
    path = "/workspace" + out
    command = (
        f'python3 {path}/evaluate_inference.py --run-id {run} --endpoint "$param" '
        f"--model-reference /model --dataset-path /workspace/val.jsonl "
        f"--dataset-config {path}/dataset_config.json "
        f"--evaluation-config {path}/evaluation_config.json "
        f"--output-dir {path} --frozen-reward {path}/frozen_reward.json"
    )
    if not approved:
        command = command.split(" --frozen-reward")[0]
    graph: dict[str, Any] = dict(
        id="graph",
        name="init",
        nodes=[
            dict(
                id="1",
                data=dict(
                    nodeType="VLLMInference", config=dict(model_path="/workspace/model")
                ),
            ),
            dict(
                id="2",
                data=dict(
                    nodeType="CustomCommandCPUNode", config=dict(command=command)
                ),
            ),
        ],
        edges=[
            dict(source="1", target="2", sourceHandle="endpoint", targetHandle="param")
        ],
    )
    event = TimelineOperation(
        item_id="check",
        started_seq=1,
        name="validate_workflow_dsl",
        status="completed",
        details={
            "valid": True,
            "workflow_id": "graph",
            "raw_response": {"data": {"workflow": graph}},
        },
    )
    snapshot = product.load_snapshot().model_copy(update={"timeline": (event,)})
    if not approved:
        from unittest.mock import patch

        from pyromind_common.platform.workflows import workflow_sha256

        with patch.object(type(product), "load_snapshot", return_value=snapshot):
            env = await runtime.platform_sdk_context(owner.conversation_id, context)
        binding = json.loads(env["PYROMIND_ITERATION_BASELINE"])
        assert "frozen_reward" not in binding and "out_id" not in binding
        assert binding["new_init"]["prediction_graphs"] == [workflow_sha256(graph)]
        addresses = json.loads(env["PYROMIND_TASK_CONTEXTS"])
        assert "baseline_score" not in addresses
        assert addresses["iteration_init"] == binding["new_init"]["out_id"]
    runtime._accepted_workflow_reader = AsyncMock(return_value=graph)
    platform.query.return_value = {"status": "running", "name": "init"}
    data.update(
        new_init=dict(run_id=run, task_id="321", output_dir=path), baseline_run_id=run
    )
    request = SetIterationPlan.model_validate(data)
    with pytest.raises(ValueError, match="without baseline_score"):
        SetIterationPlan.model_validate({**data, "baseline_score": data["new_init"]})

    async def verify():
        return await runtime._verified_iteration_init(
            owner, original, state, request, snapshot, context
        )

    with pytest.raises(ValueError, match="Wait for successful"):
        await verify()
    platform.query.return_value = {"status": "succeeded", "name": "init"}
    frozen = approved.approval_result()["frozen_reward"] if approved else None
    config = dict(mode="agent_rubric", generation=dict(max_tokens=16, limit=0))
    raw = b'{"id":"b"}\n{"id":"c"}'
    digest = hashlib.sha256(raw).hexdigest()
    if not approved:
        config.update(
            mode="baseline_predictions",
            task_prompt="read",
            baseline_dataset_sha256=digest,
        )
        with pytest.raises(ValueError, match="matching approval"):
            SetIterationPlan.model_validate({**data, "training_method": "rubric_rl"})
    definition = dict(
        run_id=run,
        inference=dict(model_path="/model"),
        dataset_config={},
        evaluation_config=config,
        input_path="/val.jsonl",
        frozen_reward=frozen,
    )
    manifest = dict(
        run_id=run,
        model_reference="/model",
        dataset_config={},
        dataset_role="validation",
        evaluation_config=config,
        generation=config["generation"],
        dataset_sha256=digest,
        reward_manifest_sha256=approved.manifest_digest if approved else None,
    )
    if not approved:
        manifest.pop("dataset_role")
        manifest.pop("reward_manifest_sha256")
        definition.pop("frozen_reward")
    outputs = {
        "/val.jsonl": raw,
        out + "/evaluation-definition.json": json.dumps(definition).encode(),
        out + "/run_manifest.json": json.dumps(manifest).encode(),
        out + "/frozen_reward.json": json.dumps(frozen).encode(),
        out + "/metrics.json": json.dumps(
            dict(total=2, evaluated_cases=2, mean_overall_score=0.5, pass_rate=0.5)
        ).encode(),
        out + "/report.json": b'{"status":"succeeded"}',
        out + "/predictions.jsonl": json.dumps(
            dict(id="b", prediction="B", overall_score=1, passed=True)
        ).encode(),
    }
    if approved:
        outputs[approved.snapshot.storage_ref + "/task_prompt.md"] = b"read"
    else:
        del outputs[out + "/metrics.json"], outputs[out + "/frozen_reward.json"]
    storage.read.side_effect = outputs.__getitem__
    with pytest.raises(ValueError, match="full validation"):
        await verify()
    assert store.project(owner) == original
    outputs[out + "/predictions.jsonl"] += (
        b'\n{"id":"c","prediction":"A","overall_score":0,"passed":false}'
    )
    if not approved:
        outputs[out + "/predictions.jsonl"] = (
            b'{"id":"b","prediction":"B"}\n{"id":"c","prediction":"A"}'
        )
        outputs["/val.jsonl"] += b" "
        with pytest.raises(ValueError, match="validation inputs"):
            await verify()
        outputs["/val.jsonl"] = raw
    verified = await verify()
    assert verified.total_samples == 2 and load_baseline_ids(verified, storage) == (
        "b",
        "c",
    )
    with pytest.raises(ValueError, match="Missing verified"):
        Preparations(store).set_iteration_plan(owner, request, policy, state.revision)
    saved = Preparations(store).set_iteration_plan(
        owner, request, policy, state.revision, verified_init=verified
    )
    assert (
        saved.baseline == verified
        and saved.plan_history[-1].baseline == original.baseline
    )
    assert saved.phase == "ready" and store.project(owner) == original
    store.activate(owner, saved.revision, "confirm-iteration", cluster=original.cluster)
    assert store.project(owner).baseline == verified and saved.iteration_reward is None
    if not approved:
        assert verified.scoring is None and store.project(owner).reward_bundle is None
        assert saved.training_method == "sft" and verified.request.task_prompt == "read"
        return
    ref = dict(
        metrics_path=out + "/metrics.json",
        metrics_sha256=verified.scoring.metrics_sha256,
        reward_manifest_sha256=approved.manifest_digest,
        num_samples=2,
        sample_ids_sha256=verified.sample_ids_sha256,
        dataset_sha256=digest,
    )
    reports = [
        dict(
            status="completed",
            verified_sample_ids_sha256=verified.sample_ids_sha256,
            dataset_sha256=digest,
            reward_manifest_sha256=approved.manifest_digest,
        )
    ]
    assert load_checkpoint_baseline(storage, ref, reports)
    outputs[out + "/metrics.json"] += b" "
    assert load_checkpoint_baseline(storage, ref, reports) is None


@pytest.mark.asyncio
async def test_review_snapshots_parallel_order_prior_and_failure(tmp_path):
    import asyncio

    from pyromind_runtime.application.reward_reviews import snapshot_case_evidence
    from pyromind_runtime.domain.user_input import UserInputQuestion, UserInputRequest

    html = {f"public_data/{i}.html": f"<b>{i // 2}</b>" for i in range(8)}
    batch = UserInputRequest(
        questions=tuple(
            UserInputQuestion.model_validate(
                dict(
                    id=str(i),
                    prompt="check",
                    evidence=dict(
                        path=path, sha256=hashlib.sha256(text.encode()).hexdigest()
                    ),
                    review_fields=[
                        dict(
                            id="f",
                            label="result",
                            levels=["0", "1"],
                            machine_level="1",
                            reason="matched",
                        )
                    ],
                )
            )
            for i, (path, text) in enumerate(html.items())
        )
    )
    snapshots = FileArtifactSnapshots(tmp_path)
    ctx = RequestContext(user_id="reviewer")
    active = peak = 0
    ready = asyncio.Event()

    async def read(path):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        if active == 4:
            ready.set()
        try:
            await asyncio.wait_for(ready.wait(), timeout=2)
            return html[path]
        finally:
            active -= 1

    result = await snapshot_case_evidence(batch, "c", ctx, read, snapshots)
    assert peak == 4
    assert [q.id for q in result.questions] == list(map(str, range(8)))
    assert all(q.evidence_snapshot for q in result.questions)
    cached = AsyncMock(side_effect=AssertionError("unexpected workspace read"))
    assert (
        await snapshot_case_evidence(batch, "c", ctx, cached, snapshots, result)
        == result
    )
    forbidden = AsyncMock(side_effect=PermissionError("no access"))
    with pytest.raises(PermissionError, match="no access"):
        await snapshot_case_evidence(batch, "c", ctx, forbidden, snapshots)
    assert forbidden.await_count == 4
