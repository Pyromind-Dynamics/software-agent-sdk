"""Create local review drafts from original Init and registered selection evidence."""

import base64
import hashlib
import html
import io
import json
import math
import re
from copy import deepcopy
from pathlib import Path


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _text(value):
    return html.escape(
        value
        if isinstance(value, str)
        else json.dumps(value, ensure_ascii=False, allow_nan=False)
    )


def _predictions(path):
    raw = path.read_bytes()
    rows = {}
    for line in raw.splitlines():
        if line.strip():
            row = json.loads(line)
            key = row["id"]
            if not isinstance(key, str) or not key or key in rows:
                raise ValueError("Invalid or duplicate prediction id")
            rows[key] = row
    return rows, _sha(raw)


def verify_iteration_score(
    init_dir,
    score_dir,
    validation_path,
    *,
    run_id,
    predictions_sha256,
    reward_manifest_sha256,
    mount="/workspace",
):
    """Check a complete one-step saved-prediction batch against approved inputs."""
    init, output = Path(init_dir), Path(score_dir)
    source = json.loads((output / "source_manifest.json").read_bytes())
    batch = json.loads((output / "batch_result.json").read_bytes())
    # Older staging wrote pretty/spaced JSON. The worker hashes canonical JSON,
    # while JSONL evidence is always hashed byte for byte.
    canonical = json.dumps(
        source,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()
    if (
        not run_id
        or batch["run_id"] != run_id
        or not reward_manifest_sha256
        or batch["reward_manifest_sha256"] != reward_manifest_sha256
        or batch["source_manifest_sha256"] != _sha(canonical)
    ):
        raise ValueError("Check the score run, frozen Reward and source manifest")

    (entry,) = source["evaluations"]
    (step,) = batch["steps"]
    metrics = step["metrics"]
    if (
        any(row["role"] != "baseline" or row["step"] != 0 for row in (entry, step))
        or entry["dataset_role"] != "validation"
        or step["eligible"] is not True
        or step["issues"]
        or metrics["request_count"] != 0
        or metrics["integrity_issues"]
    ):
        raise ValueError(
            "Expected one eligible baseline without new requests or errors"
        )

    report = json.loads((init / "report.json").read_bytes())
    manifest = json.loads((init / "run_manifest.json").read_bytes())
    dataset = source["datasets"]["validation"]
    original = init / "predictions.jsonl"

    def storage(path):
        return (
            "/"
            + Path(path)
            .resolve(strict=True)
            .relative_to(Path(mount).resolve())
            .as_posix()
        )

    if (
        report["run_id"] != manifest["run_id"]
        or entry["path"] != storage(original)
        or dataset["path"] != storage(validation_path)
    ):
        raise ValueError("Check original Init and validation paths")

    predictions, digest = _predictions(original)
    validation, file_digest = _predictions(Path(validation_path))
    scores, _ = _predictions(output / "steps/0/predictions.jsonl")
    if not (
        file_digest == dataset["sha256"] == manifest["dataset_sha256"]
        and digest
        == predictions_sha256
        == entry["sha256"]
        == report["predictions_sha256"]
        == metrics["source_sha256"]
    ):
        raise ValueError("Validation data or original predictions changed")
    if not (
        scores
        and predictions.keys() == scores.keys() == validation.keys()
        and len(scores) == metrics["completed_scores"] == metrics["reused_predictions"]
    ):
        raise ValueError("Incomplete or unexpected sample IDs")
    values = []
    for key, row in scores.items():
        old = predictions[key]
        value = row["overall_score"]
        if (
            row.get("error")
            or old.get("error")
            or old["prediction"] is None
            or row["prediction"] != old["prediction"]
            or row["sample"] != validation[key]
            or old["sample"] != validation[key]
            or type(value) not in (int, float)
            or not 0 <= value <= 1
        ):
            raise ValueError("Invalid prediction, sample or score")
        values.append(value)
    mean = math.fsum(values) / len(values)
    if not math.isclose(mean, metrics["mean_overall_score"], abs_tol=1e-6):
        raise ValueError("Mean score differs from verified rows")
    return {
        "reused_predictions": len(values),
        "request_count": 0,
        "mean_overall_score": mean,
    }


def image_sheet(
    panels, *, font="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
):
    """Render ordered (caption, PIL image, [(label, pixel xyxy), ...]) panels."""
    from PIL import Image, ImageDraw, ImageFont

    heading = ImageFont.truetype(font, 21)
    label_font = ImageFont.truetype(font, 15)
    panels = list(panels)
    if not panels:
        raise ValueError("At least one panel is required")
    columns = min(len(panels), 2)
    canvas = Image.new(
        "RGB", (columns * 652, ((len(panels) + 1) // 2) * 684), "#142133"
    )
    draw = ImageDraw.Draw(canvas)
    for index, (title, image, boxes) in enumerate(panels):
        x, y = 6 + 652 * (index % 2), 684 * (index // 2)
        if not title or draw.textlength(title, font=heading) > 640:
            raise ValueError("Provide a short title for each image")
        draw.text((x, y + 4), title, font=heading, fill="white")
        tile = image.convert("RGB")
        tile.thumbnail((640, 640), Image.Resampling.LANCZOS)
        canvas.paste(tile, (x, y + 35))
        sx, sy = tile.width / image.width, tile.height / image.height
        for label, (left, top, right, bottom) in boxes:
            if not (
                0 <= left < right <= image.width and 0 <= top < bottom <= image.height
            ):
                raise ValueError("Box must use original pixel coordinates")
            bounds = (
                x + math.floor(left * sx),
                y + 35 + math.floor(top * sy),
                x + math.ceil(right * sx) - 1,
                y + 34 + math.ceil(bottom * sy),
            )
            width = draw.textlength(label, font=label_font)
            if not label or width > tile.width:
                raise ValueError("Provide a short class label")
            draw.rectangle(bounds, outline="#ffda4d", width=2)
            draw.text(
                (min(bounds[0], x + tile.width - width), max(y + 35, bounds[1] - 21)),
                label,
                font=label_font,
                fill="#ffda4d",
                stroke_width=2,
                stroke_fill="black",
            )
    stream = io.BytesIO()
    canvas.save(stream, format="JPEG", quality=90)
    return stream.getvalue()


def _score(result):
    score = result["overall_score"]
    if type(score) not in (int, float) or not 0 <= score <= 1 or not result["criteria"]:
        raise ValueError("Score and per-criterion evidence are required")
    fields = result["criteria"]
    if len({item["id"] for item in fields}) != len(fields) or any(
        item["machine_level"] not in item["levels"]
        or not item["reason"]
        or set(item) != {"id", "label", "levels", "machine_level", "reason"}
        for item in fields
    ):
        raise ValueError("Provide distinct criteria with suggested levels and reasons")
    items = "".join(
        f"<li>{_text(field['label'])} · {_text(field['machine_level'])} · "
        f"{_text(field['reason'])}</li>"
        for field in result["criteria"]
    )
    return f"<ul>{items}</ul><b>总分 {score}/1</b>"


class ReviewCards:
    """Pair the two approved sets by id. Only Init scores populate editable fields."""

    def __init__(self, init_dir, comparison, predictions_path):
        root = Path(init_dir)
        manifest = json.loads((root / "run_manifest.json").read_bytes())
        report = json.loads((root / "report.json").read_bytes())
        baseline = comparison["baseline"]
        step = comparison["selected_step"]
        winners = [row for row in comparison["reports"] if row["step"] == step]
        if len(winners) != 1:
            raise ValueError("Expected exactly one registered winner")
        winner = winners[0]
        identity = winner["verified_execution"]
        if (
            type(step) is not int
            or step <= 0
            or comparison.get("error")
            or comparison["failed_steps"]
            or type(identity["run_id"]) is not int
            or identity["run_id"] <= 0
            or not identity["model_path"]
            or not identity["checkpoint"]
            or not manifest["dataset_sha256"]
            or winner["status"] != "completed"
            or winner["attempt_id"] not in comparison["attempt_ids"]
            or winner["predictions_path"] != str(predictions_path)
            or identity["training_run"] != comparison["training_run"]
            or identity["step"] != step
            or Path(predictions_path).parts[-2:]
            != (str(identity["run_id"]), "predictions.jsonl")
            or identity["model_path"] != winner["model_path"]
            or identity["model_path"] != comparison["selected_model"]
            or identity["checkpoint"] != winner["checkpoint"]
            or identity["checkpoint"] != comparison["selected_checkpoint"]
            or manifest["dataset_sha256"] != winner["dataset_sha256"]
            or manifest["dataset_sha256"] != baseline["dataset_sha256"]
            or manifest["run_id"] != report["run_id"]
        ):
            raise ValueError(
                "Check the registered winner, paths and Init validation binding"
            )
        self.task_prompt = manifest["evaluation_config"]["task_prompt"]
        self._base, digest = _predictions(root / "predictions.jsonl")
        self._win, other = _predictions(Path(predictions_path))
        ids = _sha(json.dumps(sorted(self._base), ensure_ascii=False).encode())
        if (
            digest != report["predictions_sha256"]
            or digest != baseline["predictions_sha256"]
            or ids != winner["verified_sample_ids_sha256"]
            or ids != baseline["sample_ids_sha256"]
            or self._base.keys() != self._win.keys()
            or len(self._base) != baseline["num_samples"]
        ):
            raise ValueError("Init digest or validation sample ids differ")
        self._source = {
            "baseline_run_id": manifest["run_id"],
            "predictions_sha256": digest,
            "calibration": {
                **{
                    key: identity[key]
                    for key in ("run_id", "step", "model_path", "checkpoint")
                },
                "predictions_sha256": other,
                "sample_ids_sha256": ids,
            },
        }
        self._validation_digest = baseline["dataset_sha256"]
        self._documents = {}

    def pairs(self):
        for key, row in self._base.items():
            win = self._win[key]
            if not row.get("error") and not win.get("error"):
                yield (
                    key,
                    deepcopy(row["sample"]),
                    deepcopy(row["prediction"]),
                    deepcopy(win["prediction"]),
                )

    def calibrate_pairs(
        self, train_path, validation_path, *, parse_record, score_case, studio_reward
    ):
        """Check both outputs and the bound splits with a deterministic scorer."""
        validation, digest = _predictions(Path(validation_path))
        if digest != self._validation_digest or validation.keys() != self._base.keys():
            raise ValueError("Use the registered validation split without edits")
        seen = set()
        with Path(train_path).open("rb") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                key = row["id"]
                if (
                    not isinstance(key, str)
                    or not key
                    or key in seen
                    or key in validation
                ):
                    raise ValueError(
                        "Training ids must be distinct from each other and validation"
                    )
                seen.add(key)
                parse_record(row)
        if not seen:
            raise ValueError("Expected nonempty training data")
        scores = {}
        probes = []
        for key, sample, original, selected in self.pairs():
            if validation[key] != sample:
                raise ValueError("Init sample differs from the validation record")
            results = []
            for text in (original, selected):
                result = score_case(parse_record(deepcopy(sample)), deepcopy(text))
                _score(result)
                results.append(result)
                if len(probes) < 6:
                    probes.append((sample, text, result["overall_score"]))
            scores[key] = tuple(results)
        if not scores or len(scores) != len(validation):
            raise ValueError("Check incomplete predictions before batch calibration")
        cases = [parse_record(deepcopy(item[0])) for item in probes]
        values = studio_reward([deepcopy(item[1]) for item in probes], cases=cases)
        if len(values) != len(probes) or any(
            type(actual) not in (float, int)
            or not math.isclose(actual, expected, abs_tol=1e-8)
            for actual, (_, _, expected) in zip(values, probes, strict=True)
        ):
            raise ValueError("Batch rewards differ from the individual scores")
        return scores

    def add_detection(self, key, *, title, scores, reference_boxes, predicted_boxes):
        """Render pixel boxes on the first image of an inspected/reference pair."""
        from PIL import Image

        sample = self._base[key]["sample"]
        paths = sample["images"]
        if not isinstance(paths, list) or len(paths) != 2:
            raise ValueError("Expected inspected and reference images in that order")
        local = [Path(path).resolve(strict=True) for path in paths]
        if not all(
            path.is_relative_to("/workspace") or path.is_relative_to(Path.cwd())
            for path in local
        ):
            raise ValueError("Expected mounted workspace images")
        with Image.open(local[0]) as target, Image.open(local[1]) as template:
            image = image_sheet(
                [
                    ("原图 1 · 待检图", target, []),
                    ("原图 2 · 模板", template, []),
                    ("参考标注", target, reference_boxes(sample)),
                    (
                        "原始 Init 输出",
                        target,
                        predicted_boxes(self._base[key]["prediction"]),
                    ),
                    (
                        "入选模型输出",
                        target,
                        predicted_boxes(self._win[key]["prediction"]),
                    ),
                ]
            )
        original, winner = scores[key]
        self.add(
            key,
            title=title,
            prompt={"system": sample["system_prompt"], "user": sample["prompt"]},
            reference=sample["answer"],
            init=original,
            selected=winner,
            image=image,
        )

    def add(self, key, *, title, prompt, reference, init, selected, image=None):
        if (
            key not in self._base
            or len(key) > 128
            or key in self._documents
            or len(self._documents) >= 12
            or self._base[key].get("error")
            or self._win[key].get("error")
        ):
            raise ValueError("Use 1–12 distinct successful prediction pairs")
        picture = ""
        if image is not None:
            data = base64.b64encode(image).decode("ascii")
            picture = f'<img alt="图像对照" src="data:image/jpeg;base64,{data}">'
        source = self._source["calibration"]
        document = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy"
      content="default-src 'none'; img-src data:; style-src 'unsafe-inline'">
<title>{_text(title)}</title><style>
body{{font:16px/1.6 sans-serif;max-width:1100px;margin:auto}}
img{{max-width:100%}}pre{{white-space:pre-wrap;overflow-wrap:anywhere}}</style>
<body><h1>{_text(title)}</h1><p>样本 {_text(key)}</p>
<h2>原始输入</h2><pre>{_text(prompt)}</pre>{picture}
<h2>参考答案或标注</h2><pre>{_text(reference)}</pre>
<h2>本卡复核对象 · 原始 Init</h2>
<pre>{_text(self._base[key]["prediction"])}</pre>{_score(init)}
<h2>补充校准 · 第 {source["step"]} 步 · Run {source["run_id"]}</h2>
<p>以下评分不计入本卡总分。</p>
<pre>{_text(self._win[key]["prediction"])}</pre>{_score(selected)}</body></html>"""
        raw = document.encode()
        if len(raw) > 4 * 1024 * 1024:
            raise ValueError("Case evidence exceeds 4 MiB")
        self._documents[key] = (raw, init["overall_score"], deepcopy(init["criteria"]))

    def save(self, name):
        if not self._documents or not re.fullmatch("[A-Za-z0-9_-]{1,128}", name):
            raise ValueError(
                "A fresh directory name and at least one case are required"
            )
        root = Path("public_data/rubric_work") / name
        if root.resolve() != Path.cwd() / root:
            raise ValueError("Review output must stay inside the conversation")
        cases = []
        files = {}
        for i, (key, (raw, score, criteria)) in enumerate(self._documents.items(), 1):
            path = root / f"case_{i}.html"
            files[path] = raw
            cases.append(
                {
                    "case_id": key,
                    "overall_score": score,
                    "criteria": criteria,
                    "html_artifact": {"path": str(path), "sha256": _sha(raw)},
                }
            )
        batch = root / "batch.json"
        files[batch] = json.dumps(
            {**self._source, "cases": cases}, ensure_ascii=False, allow_nan=False
        ).encode()
        root.mkdir(parents=True)
        for path, raw in files.items():
            with path.open("xb") as stream:
                stream.write(raw)
        return {"batch_path": str(batch), "batch_sha256": _sha(files[batch])}
