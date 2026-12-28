"""Project-bound Init views, rebuilt from verified predictions without generation."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from pathlib import PurePosixPath
from weakref import WeakValueDictionary

from PIL import Image, ImageOps

from pyromind_common.platform.baseline_report import (
    BASELINE_MEDIA_LIMIT,
    baseline_layout,
    render_baseline_report,
)
from pyromind_common.platform.evaluation_html import (
    EvaluationHtml,
    InvalidEvaluationHtml,
    stored_report_inputs,
    validate_report_fragment,
)
from pyromind_common.platform.evaluation_jobs import _report_rubric
from pyromind_runtime.application.preparation_baseline import verify_baseline_score
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.persisted_payload import validate_persisted_payload
from pyromind_runtime.domain.preparation import (
    BaselineReportReceipt,
    PreparationBaseline,
)
from pyromind_runtime.domain.storage_paths import to_storage_api_path
from pyromind_runtime.infrastructure.file_product_store import FileProductStore
from pyromind_runtime.ports.storage import (
    BoundedStorageReader,
    EvaluationStorage,
    EvaluationStorageMissingError,
    EvaluationStorageUnavailableError,
)


logger = logging.getLogger(__name__)
BrowserCheck = Callable[[str, RequestContext, EvaluationHtml, bool], Awaitable[dict]]
_MAX_IMAGE = 16 * 1024 * 1024


def _hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_layout(storage: EvaluationStorage, name: str) -> str:
    raw = (
        storage.read_bounded(name, 49152)
        if isinstance(storage, BoundedStorageReader)
        else storage.read(name)
    )
    layout = validate_report_fragment(raw.decode().strip())
    validate_persisted_payload(layout)
    return layout


def workspace_layout(storage: EvaluationStorage, cid: str) -> str | None:
    name = f"/.pyromind-agent/{cid}/public_data/eval-report-layout.html"
    try:
        return _read_layout(storage, name)
    except EvaluationStorageMissingError:
        return None
    except (ValueError, EvaluationStorageUnavailableError) as exc:
        logger.warning("Skipping Eval layout for %s (%s)", cid, type(exc).__name__)
        return None


def report_layout(baseline: PreparationBaseline, store: FileProductStore) -> str:
    revisions = store.report_layouts(baseline.cluster).revisions
    if revisions:
        return validate_report_fragment(revisions[-1])
    return _init_layout(baseline)


def _init_layout(baseline: PreparationBaseline) -> str:
    if baseline.report_html:
        return validate_report_fragment(baseline.report_html)
    return baseline_layout(baseline.request.dataset_mapping)


class LayoutConflict(ValueError):
    pass


def _draft_layout(storage: EvaluationStorage, cid: str, run_id: str) -> str:
    if not run_id.replace("-", "").isalnum():
        raise ValueError("Invalid Init run")
    name = f"/.pyromind-agent/{cid}/public_data/eval-report-layout/{run_id}.html"
    try:
        return _read_layout(storage, name)
    except EvaluationStorageMissingError as error:
        raise LayoutConflict(
            "还没有调整草稿，请先在 Main Agent 对话里说明希望如何调整基模评测报告。"
        ) from error
    except ValueError as error:
        raise LayoutConflict(
            "展示草稿未通过校验，请让 Main Agent 按 Eval 展示约定修订。"
        ) from error


def _image_url(
    storage: EvaluationStorage, baseline: PreparationBaseline, value: str, cid: str
) -> str:
    path = PurePosixPath(value)
    if not value or ":" in value or ".." in path.parts or "\\" in value:
        return ""
    if not path.is_absolute():
        mapping = baseline.request.dataset_mapping
        root = mapping.get("media_base_dir") or mapping.get("image_root") or ""
        if not isinstance(root, str) or ".." in PurePosixPath(root).parts:
            return ""
        path = PurePosixPath(baseline.request.dataset_path).parent / root / path
    elif not path.is_relative_to("/workspace"):
        return ""
    name = to_storage_api_path(str(path))
    if name.startswith("/.pyromind-agent/") and not name.startswith(
        f"/.pyromind-agent/{cid}/"
    ):
        return ""
    if name.startswith("/agent-runs/") and not name.startswith(f"/agent-runs/{cid}/"):
        return ""
    raw = (
        storage.read_bounded(name, _MAX_IMAGE)
        if isinstance(storage, BoundedStorageReader)
        else storage.read(name)
    )
    if len(raw) > _MAX_IMAGE:
        return ""
    with Image.open(
        io.BytesIO(raw), formats=("JPEG", "PNG", "BMP", "WEBP", "GIF")
    ) as img:
        if img.width * img.height > 32_000_000:
            return ""
        img.thumbnail((1280, 1280))
        result = io.BytesIO()
        ImageOps.exif_transpose(img).convert("RGB").save(result, "JPEG", quality=88)
        return "data:image/jpeg;base64," + base64.b64encode(result.getvalue()).decode()


def _preview_media(
    storage: EvaluationStorage,
    baseline: PreparationBaseline,
    rows: list[dict],
    cid: str,
) -> dict[str, str]:
    urls: dict[str, str] = {}
    remaining = BASELINE_MEDIA_LIMIT
    for row in rows:
        for key in row.get("media") or ():
            if not isinstance(key, str) or key in urls:
                continue
            if remaining <= 0 or len(urls) >= 100:
                return urls
            try:
                url = _image_url(storage, baseline, key, cid)
            except (
                OSError,
                ValueError,
                Image.DecompressionBombError,
                EvaluationStorageMissingError,
                EvaluationStorageUnavailableError,
            ):
                url = ""
            urls[key] = url if len(url) <= remaining else ""
            remaining -= len(urls[key])
    return urls


def _preview_rows(rows: list[dict]) -> list[dict]:
    if len(rows) <= 50:
        return rows
    # Preserve both outcomes even when errors or passes cluster in the input.
    preview = []
    seen = set()
    for row in rows:
        key = (bool(row.get("error")), row.get("passed"))
        if key not in seen:
            seen.add(key)
            preview.append(row)
    picked = {r["id"] for r in preview}
    for row in rows:
        if len(preview) == 50:
            break
        if row["id"] not in picked:
            preview.append(row)
    return preview


class _Evidence:
    """Verify and display the same bytes, including when a score file is replaced."""

    def __init__(self, storage: EvaluationStorage):
        self.storage = storage
        self.files: dict[str, bytes] = {}

    def read(self, path: str) -> bytes:
        if path not in self.files:
            self.files[path] = self.storage.read(path)
        return self.files[path]


@dataclass(frozen=True)
class BaselineDocument:
    html: str
    scored: bool
    layout_id: str = ""
    layout_revision: int = 0


def _legacy_preview(
    baseline: PreparationBaseline, rows: list[dict], source: _Evidence
) -> None:
    try:
        raw = source.read(baseline.request.dataset_path)
    except EvaluationStorageMissingError:
        return
    if _hash(raw) != baseline.request.dataset_sha256:
        return
    try:
        data = json.loads(raw)
    except ValueError:
        data = [json.loads(line) for line in raw.splitlines() if line.strip()]
    samples = data.get("samples", [data]) if isinstance(data, dict) else data
    selected = {row["id"]: row for row in rows}
    for sample in samples:
        row = selected.get(str(sample.get("id", sample.get("sample_id", ""))))
        if row is None:
            continue
        row["sample"] = sample
        media = sample.get("images", sample.get("image"))
        if isinstance(media, str):
            media = [media]
        if isinstance(media, list) and all(isinstance(name, str) for name in media):
            row["media"] = media


def build_baseline_document(
    cid: str, baseline: PreparationBaseline, storage: EvaluationStorage, layout: str
) -> BaselineDocument:
    root = baseline.output_dir
    source = _Evidence(storage)
    raw = source.read(f"{root}/predictions.jsonl")
    if _hash(raw) != baseline.predictions_sha256:
        raise ValueError("Baseline predictions changed after verification")
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if len(rows) != baseline.total_samples:
        raise ValueError("Prediction count differs from the verified Init")
    score = baseline.scoring
    metrics = {}
    legacy = root == f"/evaluations/reports/run-{baseline.run_id}"
    if legacy:
        for row in rows:
            value = row.get("metrics", {}).get("weighted_score")
            if type(value) in (int, float) and 0 <= value <= 1:
                row["overall_score"] = value
    if score and score.status == "completed":
        if score.run_id != baseline.run_id:
            verify_baseline_score(baseline, score, source)
            step = score.output_dir + "/steps/0"
            scored = {
                r["id"]: r
                for r in map(
                    json.loads, source.read(step + "/predictions.jsonl").splitlines()
                )
            }
            for row in rows:
                match = scored.get(row["id"])
                if match is not None:
                    for key in (
                        "overall_score",
                        "passed",
                        "metrics",
                        "details",
                        "rubric_results",
                        "reference",
                        "components",
                    ):
                        if match.get(key) is not None:
                            row[key] = match[key]
            metrics.update(
                json.loads(source.read(score.output_dir + "/batch_result.json"))[
                    "steps"
                ][0]["metrics"]
            )
        elif score.metrics_sha256:
            data = source.read(root + "/metrics.json")
            if _hash(data) != score.metrics_sha256:
                raise ValueError("Init metrics changed after verification")
            metrics.update(json.loads(data))
        metrics.update(
            _report_rubric(
                storage,
                {
                    "directory": score.reward_directory,
                    "manifest_sha256": score.reward_manifest_sha256,
                },
            )
        )
    metrics["total"] = len(rows)
    metrics.setdefault("successful_predictions", len(rows) - baseline.failed_samples)
    metrics.setdefault("failed_predictions", baseline.failed_samples)
    values = [
        r["overall_score"]
        for r in rows
        if type(r.get("overall_score")) in (int, float) and not r.get("error")
    ]
    passed = [r["passed"] for r in rows if type(r.get("passed")) is bool]
    if values:
        metrics.setdefault("mean_overall_score", sum(values) / len(values))
    if values and passed:
        metrics.setdefault("pass_rate", sum(passed) / len(passed))
    preview = _preview_rows(rows)
    if legacy:
        _legacy_preview(baseline, preview, source)
    mapping = dict(baseline.request.dataset_mapping)
    mapping["reference_field"] = (
        baseline.report_reference_field or mapping.get("reference_field") or "gt"
    )
    html, _ = render_baseline_report(
        preview,
        metrics,
        report_html=layout,
        dataset_config=mapping,
        media_urls=_preview_media(storage, baseline, preview, cid),
    )
    return BaselineDocument(html, bool(values))


def _binding(baseline: PreparationBaseline, layout: str) -> str:
    score = baseline.scoring
    return _hash(
        json.dumps(
            [
                baseline.cluster,
                baseline.run_id,
                baseline.predictions_sha256,
                baseline.report_reference_field,
                score.run_id if score and score.status == "completed" else None,
                score.reward_manifest_sha256
                if score and score.status == "completed"
                else None,
                layout,
            ]
        ).encode()
    )


def _publish_html(
    storage: EvaluationStorage, baseline: PreparationBaseline, payload: bytes
) -> None:
    root = baseline.output_dir
    name = "evaluation_report.html"
    path = f"{root}/{name}"
    summary_path = f"{root}/report.json"
    summary = json.loads(storage.read(summary_path))
    if (
        summary.get("status") != "succeeded"
        or summary.get("run_id", baseline.run_id) != baseline.run_id
        or summary.get("predictions_sha256", baseline.predictions_sha256)
        != baseline.predictions_sha256
    ):
        raise ValueError("Init report does not match the verified run")
    storage.write(path, payload)
    if (
        summary.get("scoring_status") == "unscored"
        and summary.get("artifacts", {}).get(name) != path
    ):
        summary.setdefault("artifacts", {})[name] = path
        storage.write(summary_path, json.dumps(summary, ensure_ascii=False).encode())


class BaselineReports:
    def __init__(self, validate: BrowserCheck | None):
        self.validate = validate
        self.tasks: set[asyncio.Task[None]] = set()
        self.locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()

    async def close(self) -> None:
        jobs = tuple(self.tasks)
        for task in jobs:
            task.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)

    def schedule(
        self,
        cid: str,
        store: FileProductStore,
        context: RequestContext,
        baseline: PreparationBaseline,
        storage: EvaluationStorage,
    ) -> None:
        if (
            not self.validate
            or baseline.status != "completed"
            or baseline.cluster != context.x_cluster
        ):
            return

        async def deliver() -> None:
            try:
                await self.document(
                    cid, store, context, baseline, storage, publish=True, manual=False
                )
            except Exception as exc:
                logger.warning(
                    "Init report pending conversation_id=%s error=%s",
                    cid,
                    type(exc).__name__,
                )

        task = asyncio.create_task(deliver(), name=f"baseline-report-{cid}")
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    async def document(
        self,
        cid: str,
        store: FileProductStore,
        context: RequestContext,
        baseline: PreparationBaseline,
        storage: EvaluationStorage,
        *,
        publish: bool,
        manual: bool = True,
        preview: bool = False,
        layout_id: str | None = None,
        historical: bool = False,
    ) -> BaselineDocument:
        if baseline.cluster != context.x_cluster or baseline.status != "completed":
            raise PermissionError("Baseline unavailable")
        if historical and (preview or publish):
            raise PermissionError("Historical reports are read-only")
        if (layout_id and not publish) or (publish and preview and not layout_id):
            raise LayoutConflict("请预览后再确认展示版本。")
        path = f"{baseline.output_dir}/evaluation_report.html"
        async with self.locks.setdefault(cid, asyncio.Lock()):
            state = await asyncio.to_thread(store.report_layouts, baseline.cluster)
            cached = state.reports.get(baseline.run_id)
            current = len(state.revisions)
            revision = (cached.revision if cached else 0) if historical else current
            active = (
                state.revisions[revision - 1] if revision else _init_layout(baseline)
            )
            layout = active
            if preview:
                layout = await asyncio.to_thread(
                    _draft_layout, storage, cid, baseline.run_id
                )
                if layout == active:
                    raise LayoutConflict("展示草稿与当前版本相同。")
            elif not historical:
                layout = (
                    await asyncio.to_thread(workspace_layout, storage, cid) or active
                )
            # The viewer is embedded in the HTML. Keep archived documents intact
            # while invalidating live reports built with the old annotation viewer.
            source = _binding(baseline, layout)
            binding = _hash(f"viewer-v2:{source}".encode())
            if historical and cached and cached.binding == source:
                binding = source
            token = _hash(f"{cid}:{revision}:{binding}".encode())
            if layout_id and layout_id != token:
                raise LayoutConflict("预览内容或版本已变化，请重新预览后再确认。")
            if not publish or not manual:
                if cached and cached.binding == binding:
                    try:
                        raw = await asyncio.to_thread(storage.read, path)
                        if _hash(raw) == cached.sha256:
                            return BaselineDocument(
                                raw.decode(), cached.scored, token, revision
                            )
                    except EvaluationStorageMissingError:
                        pass
            result = await asyncio.to_thread(
                build_baseline_document, cid, baseline, storage, layout
            )
            if not publish:
                return replace(result, layout_id=token, layout_revision=revision)
            if not self.validate:
                raise InvalidEvaluationHtml("Browser validation unavailable")
            records = stored_report_inputs(result.html)[1]
            candidate = EvaluationHtml(
                hosted=result.html, records=records, standalone=True
            )
            proof = await self.validate(cid, context, candidate, manual)
            payload = result.html.encode()
            digest = _hash(payload)
            if (
                proof.get("engine") != "chromium"
                or proof.get("sha256") != {"hosted": digest}
                or proof.get("sample_count") != len(records)
            ):
                raise InvalidEvaluationHtml("Invalid Init browser receipt")
            new_layout = (
                layout if layout != active or (layout_id and not revision) else None
            )
            if new_layout:
                validate_persisted_payload(new_layout)
                revision += 1
            receipt = BaselineReportReceipt(
                binding=binding, sha256=digest, scored=result.scored, revision=revision
            )
            await asyncio.to_thread(_publish_html, storage, baseline, payload)
            await asyncio.to_thread(
                store.record_baseline_report,
                baseline.cluster,
                baseline.run_id,
                receipt,
                current,
                new_layout,
            )
            return replace(
                result,
                layout_id=_hash(f"{cid}:{revision}:{binding}".encode()),
                layout_revision=revision,
            )
