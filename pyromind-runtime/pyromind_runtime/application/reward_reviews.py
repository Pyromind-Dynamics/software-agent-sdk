from __future__ import annotations

import asyncio
import hashlib
import json
import secrets
from collections.abc import Awaitable, Callable
from pathlib import PurePosixPath

from pydantic import ConfigDict, Field, ValidationError

from pyromind_common.platform.evaluation_jobs import sample_ids_digest
from pyromind_runtime.domain.base import ContractModel
from pyromind_runtime.domain.content import TextContent
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.errors import ProductRuntimeError
from pyromind_runtime.domain.preparation import PreparationBaseline
from pyromind_runtime.domain.reward_bundle import (
    APPROVE_REWARD,
    MAX_REWARD_FILE_BYTES,
    REWARD_QUESTION_ID,
    REWARD_WORKDIR,
    RewardBundle,
    RewardCandidate,
    RewardManifest,
    Rubric,
    freeze_reward_files,
)
from pyromind_runtime.domain.storage_paths import from_storage_api_path
from pyromind_runtime.domain.user_input import (
    InputHtmlArtifact,
    PreparedUserInput,
    ReviewField,
    RubricPreview,
    RubricPreviewItem,
    UserInputOption,
    UserInputPresentation,
    UserInputQuestion,
    UserInputRequest,
)
from pyromind_runtime.domain.versions import SnapshotResult, SnapshotSource, fingerprint
from pyromind_runtime.ports.versions import ArtifactSnapshotPort


def case_evidence_target(conversation_id: str, sha256: str) -> str:
    return f"/.pyromind-agent/{conversation_id}/review-evidence/{sha256}"


async def read_case_html(
    read: Callable[[str], Awaitable[str | None]],
    artifact: InputHtmlArtifact,
    case_id: str,
) -> str:
    for attempt in range(3):
        try:
            html = await read(artifact.path)
        except ProductRuntimeError as exc:
            if exc.code != "harness_operation_failed" or attempt == 2:
                raise
        except OSError as exc:
            if isinstance(exc, PermissionError):
                raise
            if attempt == 2:
                raise ProductRuntimeError(
                    "reward_review_unavailable",
                    f"Case evidence unavailable: {case_id} ({artifact.path}). Retry.",
                ) from exc
        else:
            try:
                return verify_case_html(html, artifact, case_id)
            except ValueError:
                if attempt == 2:
                    raise
        await asyncio.sleep(0.1 * (attempt + 1))
    raise AssertionError("unreachable")


async def _review_batch[Item, Result](
    items: tuple[Item, ...], process: Callable[[Item], Awaitable[Result]]
) -> list[Result]:
    # Refill a free slot without waiting on slow cases. On error, drain the
    # current writes before failing the whole card.
    remaining = iter(enumerate(items[4:], start=4))
    results: dict[int, Result] = {}
    failed = False

    async def worker(index: int, item: Item) -> None:
        nonlocal failed
        while True:
            try:
                results[index] = await process(item)
            except BaseException:
                failed = True
                raise
            if failed or (job := next(remaining, None)) is None:
                return
            index, item = job

    workers = await asyncio.gather(
        *(worker(index, item) for index, item in enumerate(items[:4])),
        return_exceptions=True,
    )
    for error in workers:
        if isinstance(error, BaseException):
            raise error
    return [results[index] for index in range(len(items))]


async def snapshot_case_evidence(
    request: UserInputRequest,
    conversation_id: str,
    context: RequestContext,
    read: Callable[[str], Awaitable[str | None]],
    snapshots: ArtifactSnapshotPort,
    prior: UserInputRequest | None = None,
) -> UserInputRequest:
    previous = {q.id: q for q in prior.questions} if prior else {}
    saves: dict[str, asyncio.Task[SnapshotResult]] = {}

    async def prepare(question: UserInputQuestion) -> UserInputQuestion:
        artifact = question.evidence
        assert artifact is not None
        old = previous.get(question.id)
        if old and old.evidence == artifact and old.evidence_snapshot:
            snapshot = old.evidence_snapshot

            async def read_snapshot(_path: str) -> str:
                return await asyncio.to_thread(
                    snapshots.read_text, snapshot, context, max_bytes=4 * 1024 * 1024
                )

            await read_case_html(read_snapshot, artifact, question.id)
        else:
            html = await read_case_html(read, artifact, question.id)
            # Verify each path independently before joining the same save.
            if artifact.sha256 not in saves:
                saves[artifact.sha256] = asyncio.create_task(
                    asyncio.to_thread(
                        snapshots.save,
                        SnapshotSource(text=html, filename="case.html"),
                        case_evidence_target(conversation_id, artifact.sha256),
                        context,
                    )
                )
            snapshot = await saves[artifact.sha256]
        return question.model_copy(update={"evidence_snapshot": snapshot})

    questions = await _review_batch(request.questions, prepare)
    return request.model_copy(update={"questions": tuple(questions)})


def verify_case_html(
    html: str | None, artifact: InputHtmlArtifact, case_id: str
) -> str:
    if html is None:
        raise ValueError(f"Case evidence missing: {case_id} ({artifact.path})")
    content = html.encode()
    if not content:
        raise ValueError(f"Case evidence empty: {case_id} ({artifact.path})")
    actual = hashlib.sha256(content).hexdigest()
    if actual != artifact.sha256:
        raise ValueError(
            f"Case evidence changed: {case_id} ({artifact.path}, {len(content)} B). "
            f"Expected SHA-256 {artifact.sha256}, read {actual}"
        )
    return html


class ScoredCase(ContractModel):
    case_id: str
    html_artifact: InputHtmlArtifact
    overall_score: float = Field(ge=0, le=1, allow_inf_nan=False)
    criteria: tuple[ReviewField, ...] = Field(min_length=1)


class ScoredBatch(ContractModel):
    # Producers may attach provenance such as judge version and sample digest.
    model_config = ConfigDict(extra="ignore")

    baseline_run_id: str
    predictions_sha256: str
    cases: tuple[ScoredCase, ...] = Field(min_length=1, max_length=12)


def _batch_errors(exc: ValidationError) -> list[str]:
    errors = exc.errors(include_input=False, include_url=False)
    invalid_cases = any(
        e["loc"][:1] == ("cases",) and len(e["loc"]) > 1 for e in errors
    )
    messages = []
    for error in errors:
        loc = error["loc"]
        if invalid_cases and loc == ("cases",) and error["type"] == "too_short":
            continue
        if error["type"] == "extra_forbidden" and len(loc) == 3 and loc[0] == "cases":
            messages.append(f"Remove cases[*].{loc[2]}. Keep extra details in HTML.")
        else:
            messages.append(f"{'.'.join(map(str, loc))}: {error['msg']}.")
    return list(dict.fromkeys(messages))


def _validated_batch(raw: str, baseline: PreparationBaseline) -> ScoredBatch:
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("Scored batch must be a JSON object")
    issues = []
    if data.get("baseline_run_id") != baseline.run_id:
        issues.append(f"Expected baseline_run_id={baseline.run_id}.")
    if data.get("predictions_sha256") != baseline.predictions_sha256:
        issues.append(
            "predictions_sha256 mismatch. Compute SHA-256 over the full file "
            "before sampling (64 lowercase hex characters)."
        )
    if issues:
        path = from_storage_api_path(f"{baseline.output_dir}/predictions.jsonl")
        issues.insert(0, "Scored batch must reference this baseline.")
        issues.append(
            f"Rebuild the review from {path}. Do not relabel checkpoint "
            "predictions. Match task_prompt.md to Init."
        )

    try:
        batch = ScoredBatch.model_validate(data)
    except ValidationError as exc:
        issues.extend(_batch_errors(exc))
    else:
        if not issues:
            return batch
    raise ValueError(" ".join(issues))


def case_review_card(
    raw: str,
    digest: str,
    baseline: PreparationBaseline,
    prior: UserInputRequest | None = None,
) -> PreparedUserInput:
    if hashlib.sha256(raw.encode()).hexdigest() != digest:
        raise ValueError("Scored batch changed")
    batch = _validated_batch(raw, baseline)
    questions = []
    previous = {q.id: q for q in prior.questions} if prior else {}
    for case in batch.cases:
        if (
            case.case_id not in baseline.sample_ids
            or len({field.id for field in case.criteria}) != len(case.criteria)
            or any(field.machine_level not in field.levels for field in case.criteria)
        ):
            raise ValueError("Unknown baseline case or invalid criteria")
        old = previous.get(case.case_id)
        levels = (
            {field.id: field.machine_level for field in old.review_fields}
            if old
            else {}
        )
        fields = tuple(
            f.model_copy(update={"previous_level": levels.get(f.id)})
            for f in case.criteria
        )
        questions.append(
            UserInputQuestion(
                id=case.case_id,
                prompt=f"{case.case_id} · 这条样本的 Reward 评分判得对吗？",
                evidence=case.html_artifact,
                overall_score=case.overall_score,
                review_fields=fields,
                previous_score=old.overall_score if old else None,
                review_revision=digest,
                options=(
                    UserInputOption(id="correct", label="正确"),
                    UserInputOption(id="incorrect", label="错误"),
                    UserInputOption(id="needs_evidence", label="证据不足，待补"),
                ),
            )
        )
    return PreparedUserInput(request=UserInputRequest(questions=tuple(questions)))


async def load_reward_candidate(
    request: RewardCandidate,
    read: Callable[[str], Awaitable[str | None]],
) -> dict[str, str]:
    directory = PurePosixPath(request.candidate_directory)
    if (
        directory.is_absolute()
        or ".." in directory.parts
        or "\\" in request.candidate_directory
        or len(request.candidate_directory) > 256
        or "\x00" in request.candidate_directory
    ):
        raise ValueError("candidate must be a directory inside the rubric workspace")
    names = ["task_prompt.md", "rubric.json", "reward.py"]
    if request.judge_kind != "code":
        names.append("calibration.json")

    async def load(name: str) -> str | None:
        return await read(str(PurePosixPath(REWARD_WORKDIR) / directory / name))

    files = {}
    names.append("calibration_review.json")
    contents = await _review_batch(tuple(names), load)
    for name, text in zip(names, contents, strict=True):
        if text is None:
            if name == "calibration_review.json":
                continue
            return {}
        if len(text.encode("utf-8")) > MAX_REWARD_FILE_BYTES:
            raise ValueError(f"Reward candidate file exceeds 64 KiB: {name}")
        files[name] = text
    return files


def _machine_summary(question: UserInputQuestion) -> str:
    details = "；".join(
        f"{field.label}（{field.machine_level}）" for field in question.review_fields
    )
    summary = f"机器评分 · {details}"
    return summary if len(summary) <= 600 else summary[:599] + "…"


def prepare_reviewed_candidate(
    files: dict[str, str], cases: UserInputRequest, baseline: PreparationBaseline
) -> dict[str, str]:
    prompt = baseline.request.task_prompt
    if files["task_prompt.md"] not in (prompt, prompt + "\n", prompt + "\r\n"):
        raise ValueError(
            "Candidate task prompt differs from the reviewed baseline. "
            "Copy the exact Init task_prompt to task_prompt.md. In an active "
            "RL iteration use sdk_query(operation='iteration_baseline') if available."
        )

    if "calibration_review.json" in files:
        calibration = json.loads(files["calibration_review.json"])
    else:
        calibration = [
            {
                "case_id": q.id,
                "predictions_sha256": baseline.predictions_sha256,
                "summary": _machine_summary(q),
            }
            for q in cases.questions
        ]
    scores = {q.id: q.overall_score for q in cases.questions}
    if not isinstance(calibration, list) or not all(
        isinstance(row, dict) and isinstance(row.get("case_id"), str)
        for row in calibration
    ):
        raise ValueError("calibration_review.json requires rows with case_id")
    if (
        len(calibration) != len(scores)
        or {row["case_id"] for row in calibration} != scores.keys()
    ):
        raise ValueError("Calibration cases differ from the reviewed batch")
    for row in calibration:
        if row.get("predictions_sha256") != baseline.predictions_sha256:
            raise ValueError(
                f"Calibration predictions differ for case {row['case_id']}"
            )
        row["score"] = scores[row["case_id"]]
    return {
        **files,
        "task_prompt.md": prompt,
        "calibration_review.json": json.dumps(calibration, ensure_ascii=False),
    }


def _rubric_preview(rubric: Rubric) -> RubricPreview:
    items = []
    for item in rubric.items:
        label = (item.model_extra or {}).get("label")
        items.append(
            RubricPreviewItem(
                id=item.stable_id,
                label=label.strip() or None if isinstance(label, str) else None,
                criterion=item.criterion,
                weight=item.weight,
                hard_constraint=item.hard_constraint,
            )
        )
    return RubricPreview(
        expected_output=rubric.expected_output,
        rationale=rubric.rationale,
        aggregation=rubric.aggregation,
        items=tuple(items),
    )


def reward_confirmation(
    manifest: RewardManifest, rubric: Rubric, task_prompt: str, manifest_digest: str
) -> UserInputRequest:
    task = f"### 任务指令\n\n{task_prompt}"
    if rubric.expected_output:
        task += f"\n\n**预期输出**\n\n{rubric.expected_output}"
    items = "\n".join(
        f"- **权重 {item.weight:g}{' · 硬约束' if item.hard_constraint else ''}**"
        f"　{item.criterion}"
        for item in rubric.items
    )
    scoring = f"### 评分标准\n\n{items}\n\n**总分计算**\n\n{rubric.aggregation}"
    if rubric.rationale:
        scoring += f"\n\n**设计依据**\n\n{rubric.rationale}"
    judge = {
        "code": "代码规则",
        "llm": "模型判分",
        "hybrid": "代码与模型联合判分",
    }[manifest.judge_kind]
    return UserInputRequest(
        presentation=UserInputPresentation(
            title="确认评分标准",
            rubric_preview=_rubric_preview(rubric),
            content=(
                TextContent(text=task),
                TextContent(text=scoring),
                TextContent(
                    text=f"**判分方式**　{judge}\n\n"
                    f"运行要求 {manifest.requirements}\n\n"
                    f"版本 `{manifest_digest}`"
                ),
            ),
        ),
        questions=(
            UserInputQuestion(
                id=REWARD_QUESTION_ID,
                review_revision=manifest_digest,
                prompt="确认冻结这版评分标准，供后续确认的训练计划和评测使用吗？",
                options=(
                    UserInputOption(id=APPROVE_REWARD, label="确认并冻结"),
                    UserInputOption(id="revise", label="继续修改"),
                ),
            ),
        ),
    )


def combined_reward_review(
    cases: UserInputRequest, confirmation: UserInputRequest
) -> UserInputRequest:
    action = confirmation.questions[0]
    ids = {q.id for q in cases.questions}
    action_id = action.id
    while action_id in ids:
        action_id += "_"
    action = action.model_copy(
        update={
            "id": action_id,
            "submit_if_all": "correct",
            "options": (
                UserInputOption(id=APPROVE_REWARD, label="确认并冻结此版 Reward"),
                UserInputOption(id="revise", label="提交反馈"),
            ),
        }
    )
    assert confirmation.presentation
    presentation = confirmation.presentation.model_copy(
        update={"title": "确认评分标准与样本判分"}
    )
    if preview := presentation.rubric_preview:
        labels: dict[str, set[str]] = {}
        for question in cases.questions:
            for field in question.review_fields:
                if label := field.label.strip():
                    labels.setdefault(field.id, set()).add(label)
        items = tuple(
            item.model_copy(update={"label": next(iter(labels[item.id]))})
            if item.label is None and len(labels.get(item.id, ())) == 1
            else item
            for item in preview.items
        )
        presentation = presentation.model_copy(
            update={"rubric_preview": preview.model_copy(update={"items": items})}
        )
    return UserInputRequest(
        questions=(*cases.questions, action), presentation=presentation
    )


def prepare_reward_snapshot(
    request: RewardCandidate, files: dict[str, str]
) -> tuple[SnapshotSource, str, UserInputRequest]:
    frozen, manifest, rubric, prompt = freeze_reward_files(request, files)
    digest = hashlib.sha256(frozen["manifest.json"].encode("utf-8")).hexdigest()
    return (
        SnapshotSource(files=frozen),
        digest,
        reward_confirmation(manifest, rubric, prompt, digest),
    )


def reward_target(conversation_id: str, cluster: str, digest: str) -> str:
    return (
        f"/.pyromind-agent/{conversation_id}/prepared/{fingerprint([cluster, digest])}"
    )


def new_approval_id() -> str:
    return "reward-" + secrets.token_hex(16)


def same_reward(bundle: RewardBundle | None, cluster: str, digest: str) -> bool:
    return (
        bundle is not None
        and bundle.cluster == cluster
        and bundle.manifest_digest == digest
    )


def checkpoint_review_baseline(
    row: dict, baseline: PreparationBaseline, predictions: str, dataset: str
) -> PreparationBaseline:
    receipt, config = row["receipt"], row["config"]
    identity = receipt.get("verified_execution") or {}
    rows = [json.loads(line) for line in predictions.splitlines() if line.strip()]
    source = [json.loads(line) for line in dataset.splitlines() if line.strip()]
    expected = receipt.get("verified_sample_ids_sha256")
    prompt = baseline.request.task_prompt
    if (
        row["kind"] != "checkpoint"
        or row["status"] != "completed"
        or receipt.get("phase") != "report_ready"
        or not identity.get("run_id")
        or not config.get("model_path")
        or not row.get("checkpoint")
        or identity.get("run_id") != receipt.get("run_id")
        or identity.get("model_path") != config.get("model_path")
        or identity.get("checkpoint") != row.get("checkpoint")
        or not expected
        or sample_ids_digest(rows) != expected
        or sample_ids_digest(source) != expected
        or not rows
        or any(not isinstance(r.get("prediction"), str) for r in rows)
        or not prompt
        or prompt not in str(config.get("rubric", ""))
    ):
        raise ValueError(
            "Reward calibration requires verified validation inference "
            "and matching inputs"
        )
    return baseline.model_copy(
        update={
            "run_id": str(receipt["run_id"]),
            "task_id": str(receipt.get("task_id") or ""),
            "output_dir": str(PurePosixPath(receipt["predictions_path"]).parent),
            "predictions_sha256": hashlib.sha256(predictions.encode()).hexdigest(),
            "sample_ids": tuple(r.get("id", r.get("sample_id")) for r in rows),
            "scoring": None,
            "request": baseline.request.model_copy(
                update={
                    "model_path": config["model_path"],
                    "source_path": config["sample_data"],
                    "dataset_path": config["sample_data"],
                    "dataset_sha256": hashlib.sha256(dataset.encode()).hexdigest(),
                }
            ),
        }
    )
