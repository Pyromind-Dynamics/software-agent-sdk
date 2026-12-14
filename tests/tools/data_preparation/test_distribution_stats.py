import json
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.fixture
def audit(processing_scripts, tmp_path):
    def run(rows, *args, annotations=None):
        source = tmp_path / "rows.jsonl"
        write_rows(source, rows)
        output = tmp_path / "result"
        command = [
            sys.executable,
            str(processing_scripts / "preparation/distribution_stats.py"),
            str(source),
            "--output-dir",
            str(output),
            *args,
        ]
        if annotations is not None:
            labels = tmp_path / "labels.jsonl"
            write_rows(labels, annotations)
            command.extend(["--annotations", str(labels)])
        subprocess.run(command, check=True, capture_output=True, text=True)
        return (
            json.loads((output / "distribution_report.json").read_text()),
            [
                json.loads(line)
                for line in (output / "label_requests.jsonl").read_text().splitlines()
            ],
        )

    return run


def write_rows(path: Path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_full_statistics_count_documents_and_deduplicate_multilabels(audit):
    rows = [
        {"id": "1", "text": "A phrase a phrase", "labels": {"topic": ["a", "b", "a"]}},
        {"id": "2", "text": "a phrase here", "labels": {"topic": "b"}},
        {"id": "3", "text": "different", "labels": {"topic": "a"}},
    ]
    report, requests = audit(rows, "--ngram", "2", "--infer", "topic")
    assert not requests
    topic = report["dimensions"]["topic"]
    assert topic["mode"] == "exact"
    assert topic["labels"]["a"]["count"] == topic["labels"]["b"]["count"] == 2
    assert (
        report["text"]["phrases"]
        == report["text"]["prefixes"]
        == [{"phrase": "a phrase", "count": 2, "ratio": 2 / 3}]
    )


def test_full_missing_label_roundtrip_and_failures(audit):
    rows = [
        {"id": str(i), "labels": {"topic": "x" if i == 0 else None}}
        for i in range(1002)
    ]
    args = ("--infer", "topic")
    report, requests = audit(rows, *args)
    assert len(requests) == 1001
    assert all(r["id"] != "0" and r["dimensions"] == ["topic"] for r in requests)
    assert report["dimensions"]["topic"]["mode"] == "incomplete"
    labels = [dict(r, labels={"topic": "y"}) for r in requests]
    partial, pending = audit(
        rows,
        *args,
        annotations=[*labels[:-1], dict(labels[-1], labels={"topic": "unknown"})],
    )
    assert pending == requests[-1:]
    assert "ratio" not in partial["dimensions"]["topic"]["labels"]["y"]
    result, pending = audit(rows, *args, annotations=labels)
    assert not pending
    topic = result["dimensions"]["topic"]
    assert topic["mode"] == "exact"
    assert topic["labels"]["y"]["ratio"] == 1001 / 1002
    with pytest.raises(subprocess.CalledProcessError, match="non-zero"):
        audit(rows, *args, annotations=[dict(labels[0], id="0")])
    with pytest.raises(subprocess.CalledProcessError, match="non-zero"):
        audit(rows + [{"id": "new"}], *args, annotations=labels)


def test_sample_estimates_only_missing_labels(audit):
    rows = [
        {"id": str(i), "labels": {"level": "a" if i < 4 else None}} for i in range(10)
    ]
    args = ("--infer", "level", "--sample-size", "2", "--seed", "77")
    _, chosen = audit(rows, *args)
    _, other = audit(rows[::-1], *args)
    assert [r["id"] for r in chosen] == [r["id"] for r in other]
    assert len(chosen) == 2
    result, pending = audit(
        rows,
        *args,
        annotations=[
            dict(chosen[0], labels={"level": "a"}),
            dict(chosen[1], labels={"level": "b"}),
        ],
    )
    assert not pending
    level = result["dimensions"]["level"]
    assert level["mode"] == "sampled_estimate" and level["coverage"] == 0.6
    a = level["labels"]["a"]
    assert (a["count"], a["sample_count"], a["estimated_total_count"]) == (5, 1, 7)
    assert 0.4 < a["ratio_ci95"][0] < 0.7 < a["ratio_ci95"][1] < 1


@pytest.mark.parametrize("row", [{"id": "one"}, {"id": "two", "split": "validation"}])
def test_mixed_split_and_duplicate_id_fail(audit, row):
    with pytest.raises(subprocess.CalledProcessError, match="non-zero"):
        audit([{"id": "one"}, row])
