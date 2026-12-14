"""Aggregate train-only JSONL and select missing labels for a separate pipeline."""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


def read_rows(path: Path, digest=None):
    seen = set()
    with path.open("rb") as stream:
        for line in stream:
            if digest is not None:
                digest.update(line)
            row = json.loads(line)
            key = row["id"]
            if not isinstance(key, str) or not key.strip() or key in seen:
                raise ValueError(f"Missing or duplicate sample ID in {path}")
            seen.add(key)
            if row.get("split", "train") != "train":
                raise ValueError("Expected an isolated training split")
            if not isinstance(row.get("labels", {}), dict):
                raise ValueError("Expected a labels object")
            yield key, row


def values(value: object) -> set[str]:
    if value is None or value == "unknown":
        return set()
    items = value if isinstance(value, list) else [value]
    if not all(isinstance(v, str) and v.strip() for v in items):
        raise ValueError("Use label IDs, a list of label IDs or null")
    labels = {v.strip() for v in items}
    return set() if "unknown" in labels else labels


def wilson(hits: int, n: int) -> tuple[float, float]:
    z = 1.96
    p = hits / n
    center = p + z**2 / (2 * n)
    width = z * math.sqrt((p * (1 - p) + z**2 / (4 * n)) / n)
    scale = 1 + z**2 / n
    return max(0.0, (center - width) / scale), min(1.0, (center + width) / scale)


def distribution(population: int, known: dict, selected: set, inferred: dict) -> dict:
    existing = Counter(label for group in known.values() for label in group)
    new = Counter(label for group in inferred.values() for label in group)
    missing = population - len(known)
    complete = len(inferred) == missing
    estimate = bool(selected) and len(inferred) == len(selected) < missing
    mode = "exact" if complete else "sampled_estimate" if estimate else "incomplete"
    counts = {}
    for label in sorted(existing.keys() | new.keys()):
        base, hits = existing[label], new[label]
        item = {"count": base + hits, "existing_count": base}
        if complete:
            item["ratio"] = (base + hits) / population
        elif estimate:
            # Only the previously unlabelled stratum was sampled.
            ratio = hits / len(selected)
            item.update(
                sample_count=hits,
                sample_ratio=ratio,
                estimated_total_count=base + missing * ratio,
                estimated_ratio=(base + missing * ratio) / population,
                ratio_ci95=[
                    (base + missing * bound) / population
                    for bound in wilson(hits, len(selected))
                ],
            )
        counts[label] = item
    return {
        "mode": mode,
        "existing": len(known),
        "requested": len(selected),
        "inferred": len(inferred),
        "unresolved_requests": len(selected) - len(inferred),
        "unlabelled": missing - len(inferred),
        "coverage": (len(known) + len(inferred)) / population,
        "labels": counts,
    }


def analyze(
    path: Path,
    infer: list[str],
    sample_size: int | None,
    seed: str,
    annotations: Path | None,
    ngram: int,
    top: int,
):
    if min(ngram, top, sample_size if sample_size is not None else 1) < 1:
        raise ValueError("Sample size, ngram and top must be positive")
    digest = hashlib.sha256()
    known: dict[str, dict[str, set[str]]] = {name: {} for name in infer}
    ids: set[str] = set()
    starts: Counter[str] = Counter()
    phrases: Counter[str] = Counter()
    documents = 0
    for key, row in read_rows(path, digest):
        ids.add(key)
        for name, value in row.get("labels", {}).items():
            group = known.setdefault(name, {})
            if labels := values(value):
                group[key] = labels
        if text := row.get("text"):
            normalized = unicodedata.normalize("NFKC", text).casefold()
            words = re.findall(r"[\u3400-\u9fff]|[^\W_\u3400-\u9fff]+", normalized)
            if len(words) >= ngram:
                documents += 1
                starts[" ".join(words[:ngram])] += 1
                phrases.update(
                    {
                        " ".join(words[i : i + ngram])
                        for i in range(len(words) - ngram + 1)
                    }
                )
    if not ids:
        raise ValueError("Empty training split")
    fingerprint = digest.hexdigest()

    def rank(key: str) -> bytes:
        return hashlib.sha256(f"{seed}\0{key}".encode()).digest()

    selected: dict[str, set[str]] = {}
    requests: dict[str, list[str]] = defaultdict(list)
    for name in sorted(set(infer)):
        missing = ids - known[name].keys()
        batch = sorted(missing, key=rank)[:sample_size]
        selected[name] = set(batch)
        for key in batch:
            requests[key].append(name)

    inferred: dict[str, dict[str, set[str]]] = defaultdict(dict)
    if annotations:
        for key, row in read_rows(annotations):
            if row.get("source_fingerprint") != fingerprint or key not in requests:
                raise ValueError("Annotation source or sample ID mismatch")
            for name, value in row["labels"].items():
                if name not in requests[key]:
                    raise ValueError("Unexpected annotation or existing label")
                if labels := values(value):
                    inferred[name][key] = labels
    pending = [
        {"id": key, "dimensions": todo, "source_fingerprint": fingerprint}
        for key, names in requests.items()
        if (todo := [name for name in names if key not in inferred[name]])
    ]

    def frequent(counter: Counter[str]):
        return [
            {"phrase": phrase, "count": count, "ratio": count / len(ids)}
            for phrase, count in heapq.nsmallest(
                top, counter.items(), key=lambda x: (-x[1], x[0])
            )
            if count > 1
        ]

    return {
        "source_fingerprint": fingerprint,
        "population": len(ids),
        "sample_size_per_dimension": sample_size,
        "seed": seed,
        "dimensions": {
            name: distribution(
                len(ids), labels, selected.get(name, set()), inferred[name]
            )
            for name, labels in known.items()
        },
        "text": {
            "ngram": ngram,
            "eligible_rows": documents,
            "prefixes": frequent(starts),
            "phrases": frequent(phrases),
        },
    }, pending


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--infer", action="append", default=[], metavar="DIMENSION")
    parser.add_argument("--sample-size", type=int)
    parser.add_argument("--seed", default="42")
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--ngram", type=int, default=4)
    parser.add_argument("--top", type=int, default=10)
    args = parser.parse_args()
    report, pending = analyze(
        args.input,
        args.infer,
        args.sample_size,
        args.seed,
        args.annotations,
        args.ngram,
        args.top,
    )
    requests = args.output_dir / "label_requests.jsonl"
    stats = args.output_dir / "distribution_report.json"
    if any(
        path and path.resolve() in {requests.resolve(), stats.resolve()}
        for path in (args.input, args.annotations)
    ):
        parser.error("Use an output location separate from inputs")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with requests.open("w", encoding="utf-8") as f:
        for row in pending:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    stats.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
