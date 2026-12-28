import hashlib
import io
import json
from unittest.mock import Mock

import pytest
from PIL import Image

from pyromind_common.platform.evaluation_html import (
    InvalidEvaluationHtml,
    stored_report_inputs,
)
from pyromind_runtime.application.baseline_reports import (
    BaselineReports,
    LayoutConflict,
    _binding,
    report_layout,
)
from pyromind_runtime.domain.context import RequestContext
from pyromind_runtime.domain.preparation import (
    BaselineInputs,
    BaselineReportReceipt,
    PreparationBaseline,
)
from pyromind_runtime.infrastructure.file_product_store import FileProductStore
from pyromind_runtime.ports.storage import (
    EvaluationStorage,
    EvaluationStorageMissingError,
)


DRAFT = "/.pyromind-agent/c/public_data/eval-report-layout/initial.html"
REPORT = "/init/evaluation_report.html"


@pytest.fixture
def baseline_files(tmp_path):
    image = io.BytesIO()
    Image.new("RGB", (20, 10), "blue").save(image, format="PNG")
    rows = [
        {
            "id": "a",
            "sample": {"prompt": "inspect", "gold": "bound answer"},
            "prediction": "blue",
            "media": ["image.png", "/workspace/.pyromind-agent/other/private.png"],
        },
        {"id": "b", "prediction": None, "passed": False, "error": "timeout"},
    ]
    raw = b"\n".join(json.dumps(row).encode() for row in rows)
    baseline = PreparationBaseline(
        run_id="initial",
        output_dir="/init",
        cluster="test",
        status="completed",
        sample_ids=("a", "b"),
        failed_samples=1,
        predictions_sha256=hashlib.sha256(raw).hexdigest(),
        report_reference_field="gold",
        request=BaselineInputs(
            source_path="/data/val.jsonl",
            dataset_path="/data/val.jsonl",
            dataset_sha256="a" * 64,
            model_path="/model",
            task_prompt="inspect",
            dataset_mapping={"media_field": "images"},
        ),
    )
    files = {
        "/init/predictions.jsonl": raw,
        "/data/image.png": image.getvalue(),
        "/init/report.json": json.dumps(
            dict(run_id="initial", status="succeeded", scoring_status="unscored")
        ).encode(),
    }

    def read(path):
        if path not in files:
            raise EvaluationStorageMissingError(path)
        return files[path]

    storage = Mock(spec=EvaluationStorage)
    storage.read.side_effect = read
    storage.write.side_effect = files.__setitem__
    store = FileProductStore(tmp_path)
    store.directory.mkdir()
    context = RequestContext(user_id="owner", profile_id="echomind", x_cluster="test")
    return ("c", store, context, baseline, storage), files


async def browser_receipt(cid, context, candidate, manual):
    assert candidate.standalone
    return {
        "engine": "chromium",
        "sample_count": len(candidate.records),
        "sha256": {"hosted": hashlib.sha256(candidate.hosted.encode()).hexdigest()},
    }


async def test_old_viewer_refreshes_only_the_live_report(baseline_files):
    args, files = baseline_files
    _, store, _, baseline, _ = args
    old = files[REPORT] = b"old annotation viewer"
    store.record_baseline_report(
        baseline.cluster,
        baseline.run_id,
        BaselineReportReceipt(
            binding=_binding(baseline, report_layout(baseline, store)),
            sha256=hashlib.sha256(old).hexdigest(),
            revision=0,
            scored=False,
        ),
        0,
        None,
    )
    service = BaselineReports(browser_receipt)
    current = await service.document(*args, publish=False)
    assert "bound answer" in current.html
    archived = await service.document(*args, publish=False, historical=True)
    assert archived.html.encode() == files[REPORT] == old


async def test_workspace_layout_applies_on_read_without_publishing(baseline_files):
    args, files = baseline_files
    service = BaselineReports(browser_receipt)
    original = await service.document(*args, publish=True, manual=False)
    asset = "/.pyromind-agent/c/public_data/eval-report-layout.html"
    files[asset] = b'<h2>Side by side</h2><div data-eval="comparison"></div>'
    current = await service.document(*args, publish=False)
    assert "Side by side" in current.html and "bound answer" in current.html
    assert files[REPORT] == original.html.encode()
    assert await service.document(*args, publish=False, historical=True) == original
    files[asset] = b"<script>unsafe()</script>"
    assert await service.document(*args, publish=False) == original


async def test_layout_preview_confirmation_and_reuse(baseline_files):
    args, files = baseline_files
    _, store, _, baseline, storage = args
    service = BaselineReports(browser_receipt)
    first = await service.document(*args, publish=False)
    assert REPORT not in files and not first.scored
    assert "bound answer" in first.html
    assert '"pass_rate":' not in first.html
    _, records = stored_report_inputs(first.html)
    media = records[0]["atif"]["steps"][0]["content"]
    assert [part["type"] for part in media] == ["text", "image", "missing_image"]
    assert not any(
        "other/private" in call.args[0] for call in storage.read.call_args_list
    )
    initial = await service.document(*args, publish=True, layout_id=first.layout_id)
    assert initial.layout_revision == 1
    assert (
        json.loads(files["/init/report.json"])["artifacts"]["evaluation_report.html"]
        == REPORT
    )
    files[DRAFT] = b'<h2>Sample review</h2><div data-eval="prediction"></div>'
    proposed = await service.document(*args, publish=False, preview=True)
    assert "Sample review" in proposed.html
    assert files[REPORT] == first.html.encode()
    assert report_layout(baseline, store) != files[DRAFT].decode()
    original = files[DRAFT]
    files[DRAFT] = original.replace(b"review", b"replaced")
    with pytest.raises(LayoutConflict):
        await service.document(
            *args, publish=True, preview=True, layout_id=proposed.layout_id
        )
    files[DRAFT] = original
    adopted = await service.document(
        *args, publish=True, preview=True, layout_id=proposed.layout_id
    )
    assert adopted.layout_revision == 2
    other = baseline.model_copy(update={"run_id": "next"})
    assert (
        report_layout(other, FileProductStore(store.conversation_dir))
        == original.decode()
    )
    assert (
        report_layout(other.model_copy(update={"cluster": "other"}), store)
        != original.decode()
    )
    assert await service.document(*args, publish=False) == adopted
    with pytest.raises(PermissionError):
        await service.document(*args, publish=True, historical=True)


async def test_failed_browser_or_changed_predictions_preserve_previous_report(
    baseline_files,
):
    args, files = baseline_files
    files[REPORT] = b"old version"

    async def invalid(*args):
        return {"engine": "chromium", "sha256": {}}

    service = BaselineReports(invalid)
    with pytest.raises(InvalidEvaluationHtml):
        await service.document(*args, publish=True)
    files[DRAFT] = b"<script>bad()</script>"
    with pytest.raises(LayoutConflict):
        await service.document(*args, publish=False, preview=True)
    files["/init/predictions.jsonl"] += b"\n"
    with pytest.raises(ValueError, match="predictions changed"):
        await service.document(*args, publish=True)
    assert files[REPORT] == b"old version"
    assert not args[1].report_layouts("test").revisions
