import hashlib
import io
import json
import runpy
from pathlib import Path

import pytest
from PIL import Image, ImageFont

from pyromind_common.platform.evaluation_jobs import sample_ids_digest
from pyromind_runtime.application.reward_reviews import (
    case_review_card,
    verify_case_html,
)
from pyromind_runtime.domain.preparation import BaselineInputs, PreparationBaseline


MODULE = runpy.run_path(
    str(
        Path(__file__).resolve().parents[2]
        / ".agents/skills/model-evaluation-preparation/scripts/review_cards.py"
    )
)
ReviewCards = MODULE["ReviewCards"]
image_sheet = MODULE["image_sheet"]


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = Path("init")
    root.mkdir()
    base = root / "predictions.jsonl"
    base.write_bytes(
        b'{"id":"a","sample":{"input":"<input>"},"prediction":"<script>bad</script>"}\r\n'
        b'{"id":"b","error":"failed"}\r\n'
    )
    win = Path("runs/12/predictions.jsonl")
    win.parent.mkdir(parents=True)
    win.write_bytes(
        b'{"id":"b","prediction":"ignore"}\n{"id":"a","prediction":"winner"}\n'
    )
    digest = hashlib.sha256(base.read_bytes()).hexdigest()
    ids = sample_ids_digest([{"id": "a"}, {"id": "b"}])
    baseline = dict(
        predictions_sha256=digest,
        sample_ids_sha256=ids,
        num_samples=2,
        dataset_sha256="a" * 64,
    )
    (root / "report.json").write_text(
        json.dumps(dict(run_id="init", predictions_sha256=digest))
    )
    (root / "run_manifest.json").write_text(
        json.dumps(
            dict(
                run_id="init",
                dataset_sha256="a" * 64,
                evaluation_config={"task_prompt": "read"},
            )
        )
    )
    identity = dict(training_run="t", run_id=12, step=2, checkpoint="c", model_path="m")
    report = dict(
        **identity,
        attempt_id="id",
        status="completed",
        verified_execution=identity,
        verified_sample_ids_sha256=ids,
        dataset_sha256="a" * 64,
        predictions_path=str(win),
    )
    comparison = dict(
        training_run="t",
        baseline=baseline,
        attempt_ids=["id"],
        selected_step=2,
        failed_steps=[],
        selected_model="m",
        selected_checkpoint="c",
        reports=[report],
    )
    return root, comparison, win


def score(level):
    return dict(
        overall_score=int(level),
        criteria=[
            dict(
                id="value",
                label="value",
                levels=["0", "1"],
                machine_level=level,
                reason="real <score> " + level,
            )
        ],
    )


def test_real_review_api_preserves_init_and_separates_supplement(evidence):
    root, comparison, win = evidence
    review = ReviewCards(*evidence)
    [(key, sample, old, new)] = review.pairs()
    assert key == "a" and new == "winner" and old == "<script>bad</script>"
    args = dict(
        title="<title>",
        prompt=sample,
        reference="ref",
        init=score("0"),
        selected=score("1"),
    )
    review.add(key, **args)
    with pytest.raises(ValueError):
        review.add(key, **args)
    with pytest.raises(ValueError):
        review.add("b", **args)
    with pytest.raises(ValueError):
        review.save("../unsafe")
    output = review.save("round_1")
    with pytest.raises(FileExistsError):
        review.save("round_1")
    raw = Path(output["batch_path"]).read_text()
    batch = json.loads(raw)
    assert (
        batch["calibration"]["predictions_sha256"]
        == hashlib.sha256(win.read_bytes()).hexdigest()
    )
    baseline = PreparationBaseline(
        run_id="init",
        sample_ids=("a", "b"),
        cluster="test",
        output_dir="/out",
        predictions_sha256=comparison["baseline"]["predictions_sha256"],
        request=BaselineInputs(
            source_path="/src",
            dataset_path="/val",
            dataset_sha256="a" * 64,
            model_path="base",
            task_prompt="read",
            dataset_mapping={},
        ),
    )
    request = case_review_card(raw, output["batch_sha256"], baseline).request
    assert request is not None
    (question,) = request.questions
    assert (
        question.id == "a"
        and question.overall_score == 0
        and question.review_fields[0].machine_level == "0"
    )
    assert {o.id for o in question.options} == {
        "correct",
        "incorrect",
        "needs_evidence",
    }
    assert question.evidence is not None
    html = Path(question.evidence.path).read_text()
    assert verify_case_html(html, question.evidence, key) == html
    assert "<script>" not in html and "&lt;script&gt;" in html and "winner" in html
    with pytest.raises(ValueError, match="changed"):
        verify_case_html(html + " ", question.evidence, key)


@pytest.mark.parametrize(
    "change",
    ["digest", "winner", "dataset", "step", "run", "model", "path", "id", "duplicate"],
)
def test_reject_unbound_inputs(evidence, change):
    root, comparison, win = evidence
    row = comparison["reports"][0]
    if change == "digest":
        source = root / "predictions.jsonl"
        source.write_bytes(source.read_bytes().replace(b"\r\n", b"\n"))
    elif change == "winner":
        row["status"] = "failed"
    elif change == "dataset":
        row["dataset_sha256"] = "b" * 64
    elif change == "step":
        comparison["selected_step"] = 3
    elif change == "run":
        row["verified_execution"]["run_id"] = 99
    elif change == "model":
        comparison["selected_model"] = "other"
    elif change == "path":
        row["predictions_path"] = "other"
    else:
        win.write_bytes(
            win.read_bytes().replace(
                b'"a"', b'"b"' if change == "duplicate" else b'"x"'
            )
        )
    with pytest.raises(ValueError):
        ReviewCards(*evidence)


def test_generic_local_image_panels(evidence, monkeypatch):
    font = ImageFont.load_default()
    monkeypatch.setattr(ImageFont, "truetype", lambda *a: font)
    image = Image.new("RGB", (1000, 450), "red")
    data = image_sheet(
        [("original", image, []), ("prediction", image, [("a", (0, 2, 1, 4))])]
    )
    assert Image.open(io.BytesIO(data)).size == (1304, 684)
    review = ReviewCards(*evidence)
    review.add(
        "a",
        title="image",
        prompt="look",
        reference="box",
        init=score("0"),
        selected=score("1"),
        image=data,
    )
    output = review.save("visual")
    html = (Path(output["batch_path"]).parent / "case_1.html").read_text()
    assert "data:image/jpeg;base64," in html and "http://" not in html
    with pytest.raises(ValueError, match="pixel"):
        image_sheet([("bad", image, [("a", (-1, 2, 3, 4))])])


def test_invalid_machine_recommendations_never_create_a_batch(evidence):
    review = ReviewCards(*evidence)
    choice = score("0")
    assert isinstance(choice["criteria"], list)
    invalid = [
        {**choice, "overall_score": float("nan")},
        {**choice, "criteria": choice["criteria"] * 2},
        {**choice, "criteria": [{**choice["criteria"][0], "machine_level": "unknown"}]},
    ]
    for result in invalid:
        with pytest.raises(ValueError):
            review.add(
                "a",
                title="test",
                prompt="in",
                reference="ref",
                init=result,
                selected=choice,
            )
    with pytest.raises(ValueError):
        review.save("new")
    assert not Path("public_data").exists()


def test_calibrate_real_pairs_checks_ids_hash_and_batch_order(evidence, monkeypatch):
    root, comparison, win = evidence
    font = ImageFont.load_default()
    monkeypatch.setattr(ImageFont, "truetype", lambda *a: font)
    Image.new("RGB", (96, 96), "blue").save("board.png")
    records = [
        dict(
            id=key,
            images=["board.png", "board.png"],
            system_prompt="read",
            prompt="look",
            answer="box",
        )
        for key in "ab"
    ]
    validation = Path("val.jsonl")
    validation.write_bytes(b"".join(json.dumps(r).encode() + b"\n" for r in records))
    train = Path("train.jsonl")
    train.write_text('{"id":"c","answer":"box"}')
    base = root / "predictions.jsonl"
    base.write_bytes(
        b"".join(
            json.dumps(dict(id=r["id"], sample=r, prediction="original")).encode()
            + b"\n"
            for r in records
        )
    )

    def bind():
        digest = hashlib.sha256(validation.read_bytes()).hexdigest()
        predictions = hashlib.sha256(base.read_bytes()).hexdigest()
        comparison["baseline"].update(
            dataset_sha256=digest, predictions_sha256=predictions
        )
        comparison["reports"][0].update(dataset_sha256=digest)
        for key, field, value in [
            ("report.json", "predictions_sha256", predictions),
            ("run_manifest.json", "dataset_sha256", digest),
        ]:
            path = root / key
            path.write_text(json.dumps({**json.loads(path.read_bytes()), field: value}))
        return ReviewCards(root, comparison, win)

    cards = bind()

    def check(batch):
        return cards.calibrate_pairs(
            train,
            validation,
            parse_record=lambda r: r["answer"],
            score_case=lambda case, text: score("0" if text == "original" else "1"),
            studio_reward=batch,
        )

    def batch(texts, cases):
        assert (
            texts == ["original", "winner", "original", "ignore"]
            and cases == ["box"] * 4
        )
        return [0, 1, 0, 1]

    scores = check(batch)
    cards.add_detection(
        "a",
        title="Example",
        scores=scores,
        reference_boxes=lambda sample: [("a", (1, 2, 5, 7))],
        predicted_boxes=lambda text: [],
    )
    draft = cards.save("dual")
    row = json.loads(Path(draft["batch_path"]).read_bytes())["cases"][0]
    assert row["overall_score"] == 0 and row["case_id"] == "a"
    with pytest.raises(ValueError, match="Batch"):
        check(lambda texts, cases: [1, 0, 1, 0])
    train.write_text('{"id":"a","answer":"box"}')
    with pytest.raises(ValueError, match="distinct"):
        check(batch)
    train.write_text('{"id":"c","answer":"box"}')
    validation.write_bytes(validation.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="registered"):
        check(batch)
    win.write_text('{"id":"a","error":"failed"}\n{"id":"b","prediction":"ignore"}')
    cards = bind()
    with pytest.raises(ValueError, match="incomplete"):
        check(batch)


def test_iteration_score_verifies_original_rows_and_canonical_manifest(tmp_path):
    from pyromind_runtime.application.training_evaluations import digest

    original = tmp_path / "init"
    original.mkdir()
    output = tmp_path / "score"
    folder = output / "steps/0"
    folder.mkdir(parents=True)

    def write(path, obj):
        raw = json.dumps(obj, indent=2 if path.suffix == ".json" else None).encode()
        path.write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()

    sample = {"id": "a", "answer": "铜"}
    row = {"id": "a", "sample": sample, "prediction": "p"}
    validation = tmp_path / "验证.jsonl"
    data_sha = write(validation, sample)
    pred_sha = write(original / "predictions.jsonl", row)
    write(original / "run_manifest.json", dict(run_id="init", dataset_sha256=data_sha))
    write(original / "report.json", dict(run_id="init", predictions_sha256=pred_sha))
    source = {
        "datasets": {"validation": {"path": "/验证.jsonl", "sha256": data_sha}},
        "evaluations": [
            dict(
                step=0,
                role="baseline",
                dataset_role="validation",
                path="/init/predictions.jsonl",
                sha256=pred_sha,
            )
        ],
    }
    raw_sha = write(output / "source_manifest.json", source)
    metrics = dict(
        completed_scores=1,
        reused_predictions=1,
        request_count=0,
        source_sha256=pred_sha,
        integrity_issues=[],
        mean_overall_score=0.333333,
    )
    batch = dict(
        run_id="score",
        reward_manifest_sha256="a" * 64,
        source_manifest_sha256=digest(source),
        steps=[
            dict(step=0, role="baseline", eligible=True, issues=[], metrics=metrics)
        ],
    )
    scored = folder / "predictions.jsonl"
    write(scored, dict(row, overall_score=1 / 3))

    def check(**changes):
        write(output / "batch_result.json", dict(batch, **changes))
        return MODULE["verify_iteration_score"](
            original,
            output,
            validation,
            run_id="score",
            predictions_sha256=pred_sha,
            reward_manifest_sha256="a" * 64,
            mount=tmp_path,
        )

    assert check() == dict(
        reused_predictions=1, request_count=0, mean_overall_score=1 / 3
    )
    assert raw_sha != digest(source)
    for changes in (
        dict(source_manifest_sha256=raw_sha),
        dict(run_id="wrong"),
        dict(reward_manifest_sha256="b" * 64),
        dict(steps=batch["steps"] * 2),
    ):
        with pytest.raises(ValueError):
            check(**changes)
    for key, value in [
        ("request_count", 1),
        ("reused_predictions", 0),
        ("integrity_issues", ["bad"]),
        ("mean_overall_score", 0.5),
    ]:
        previous = metrics[key]
        metrics[key] = value
        with pytest.raises(ValueError):
            check()
        metrics[key] = previous
    raw = scored.read_bytes()
    scored.write_bytes(raw + b"\n" + raw)
    with pytest.raises(ValueError, match="duplicate"):
        check()
    for change in (
        dict(prediction="other"),
        dict(id="other"),
        dict(sample={}),
        dict(overall_score=float("nan")),
        dict(overall_score=True),
    ):
        write(scored, {**row, "overall_score": 1 / 3, **change})
        with pytest.raises(ValueError):
            check()
    scored.write_bytes(raw)
    validation.write_bytes(validation.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="changed"):
        check()
