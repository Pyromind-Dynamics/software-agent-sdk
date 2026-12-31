"""Check deterministic rule reward batching against its per-case scorer."""

from __future__ import annotations

from math import isclose, isfinite
from typing import Any


def _score(value: Any) -> float:
    if isinstance(value, dict):
        value = value["overall_score"]
    if (
        not isinstance(value, (float, int))
        or not isfinite(value)
        or not 0 <= value <= 1
    ):
        raise ValueError(f"Expected a finite reward in [0,1], got {value!r}")
    return float(value)


def check_rule_reward(reward: Any, texts: list[str], cases: list[dict]) -> None:
    """Verify only deterministic callbacks. No model calls or dataset changes."""
    if len(texts) < 2 or len(texts) != len(cases):
        raise ValueError("Provide at least two aligned responses and cases")
    if not all(isinstance(text, str) for text in texts):
        raise ValueError("Provide response strings, preserving malformed outputs")

    def verify(label, completions, labels, expected):
        actual = reward.studio_reward(completions, labels)
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError(f"{label}: expected {len(expected)} rewards")
        for i, (value, target) in enumerate(zip(actual, expected, strict=True)):
            if isinstance(value, dict) or not isclose(
                _score(value), target, abs_tol=1e-9
            ):
                raise ValueError(f"{label} row {i}: expected {target}, got {value!r}")

    expected = [
        _score(reward.score_case(c, t)) for c, t in zip(cases, texts, strict=True)
    ]
    verify("text", texts, cases, expected)
    verify("reverse pairs", texts[::-1], cases[::-1], expected[::-1])
    shifted = cases[1:] + cases[:1]
    paired = [
        _score(reward.score_case(c, t)) for c, t in zip(shifted, texts, strict=True)
    ]
    verify("shift labels", texts, shifted, paired)
    messages = [[{"role": "assistant", "content": t}] for t in texts]
    blocks = [
        [{"role": "assistant", "content": [{"type": "text", "text": t}]}] for t in texts
    ]
    verify("assistant", messages, cases, expected)
    verify("text block", blocks, cases, expected)
    if len(set(expected)) == 1 or expected == paired:
        raise ValueError(
            "Use a diagnostic fixture with distinct labels, a match and a mismatch "
            "whose scores change after shifting labels. Keep real rewards unchanged."
        )
