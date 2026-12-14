import hashlib
import json
from dataclasses import replace
from typing import Any

import pytest

from pyromind_runtime.application.conversation_runtime import ConversationRuntime
from pyromind_runtime.application.preparation import Preparations
from pyromind_runtime.application.reward_reviews import case_review_card, read_case_html
from pyromind_runtime.application.user_input_coordinator import (
    UserInputValidationError,
    validate_answers,
)
from pyromind_runtime.application.versions import Versions
from pyromind_runtime.domain.commands import InputResponseCommand
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.errors import ProductRuntimeError
from pyromind_runtime.domain.events import ProductEvent
from pyromind_runtime.domain.preparation import (
    BaselineInputs,
    BaselineScore,
    PreparationBaseline,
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


def test_four_independent_visual_judgments():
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


@pytest.mark.parametrize("use_snapshots", [True, False])
@pytest.mark.parametrize("judge_kind", ["code", "llm"])
async def test_only_reviewed_candidate_can_be_frozen(
    preparation_setup, tmp_path, use_snapshots, judge_kind, ready_request
):
    store, owner, policy = preparation_setup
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
                delegated_roles=(DelegatedRole(name="eval"),),
                tool_allowlist=("review_reward_cases",),
            ),
            context,
        )
        await runtime._ensure_active(scope, context)
        baseline = PreparationBaseline(
            predictions_sha256="1" * 64,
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
                        "predictions_sha256": "1" * 64,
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
                dict(baseline_run_id="init", predictions_sha256="1" * 64, cases=[case])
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
        initial = await review("review_reward_cases", batch(), "initial")
        assert initial.request and initial.request.presentation
        assert [q.id for q in initial.request.questions] == ["a"]
        assert initial.request.questions[0].evidence
        assert not initial.accepted_result
        assert store.get(owner).reward_review is None
        (directory / required).write_text(files[required])
        if judge_kind == "llm":
            calibration_path.write_text("")
            with pytest.raises(json.JSONDecodeError):
                await review("review_reward_cases", batch(), "empty")
            calibration_path.unlink()
            for prompt in ("read something else", "read ", "read\n\n"):
                (directory / "task_prompt.md").write_text(prompt)
                with pytest.raises(ValueError, match="task prompt differs"):
                    await review("review_reward_cases", batch(), "changed")
            (directory / "task_prompt.md").write_text(files["task_prompt.md"])
        product = runtime._store(scope)
        for request_id, verdict in (("r1", "incorrect"), ("r2", "correct")):
            card = await review("review_reward_cases", batch(), request_id)
            assert card.request is not None
            assert store.get(owner).approved_reward is None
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
                retry = await review("review_reward_cases", batch(), request_id)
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
                    await review("review_reward_cases", batch(), request_id)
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
                assert store.get(owner).approved_reward is None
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
                        await review("review_reward_cases", batch(), "mismatched")
                if judge_kind == "llm":
                    calibration_path.unlink()
                else:
                    calibration_path.write_text(files["calibration_review.json"])
        assert store.get(owner).case_review.previous_request_ids == ("initial", "r1")
        approved = store.get(owner).approved_reward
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
        state = store.get(owner)
        assert state.reward_approval_id == approved.approval_id
        request = ready_request.model_copy(update={"training_method": "rubric_rl"})
        training_policy = policy.model_copy(
            update={"baseline_required_for": ("measure",)}
        )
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
        persisted = store.get(owner)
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
