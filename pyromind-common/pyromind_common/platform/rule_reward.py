"""Check deterministic rule reward batching against its per-case scorer."""

from __future__ import annotations

from collections.abc import Callable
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


def _response_text(response: Any) -> str:
    if isinstance(response, str):
        return response
    if isinstance(response, list) and len(response) == 1:
        message = response[0]
        if isinstance(message, dict) and message.get("role") == "assistant":
            content = message.get("content")
            if isinstance(content, str):
                return content
            if isinstance(content, list) and len(content) == 1:
                block = content[0]
                if (
                    isinstance(block, dict)
                    and block.get("type") == "text"
                    and isinstance(text := block.get("text"), str)
                ):
                    return text
    raise ValueError("Provide strings or one assistant message with one text block")


def check_rule_reward(
    reward: Any,
    texts: list[Any],
    cases: list[dict],
    *,
    score_case: Callable[[dict, str], Any] | None = None,
) -> None:
    """Check a reward module, or a ground_truth batch function with an oracle."""
    if score_case is None:
        oracle = getattr(reward, "score_case", None)
        studio = getattr(reward, "studio_reward", None)
        if not callable(oracle) or not callable(studio):
            raise ValueError(
                "Pass a module with score_case and studio_reward. For a standalone "
                "batch function accepting ground_truth, also pass "
                "score_case=your_per_case_scorer (case, text)."
            )
        batch = studio
    else:
        if (
            not callable(reward)
            or not callable(score_case)
            or any(not isinstance(case, dict) or "gt" not in case for case in cases)
        ):
            raise ValueError("Expected a batch function, a scorer and cases with gt")
        oracle = score_case

        def batch(completions, labels):
            return reward(completions, ground_truth=[case["gt"] for case in labels])

    if len(texts) < 2 or len(texts) != len(cases):
        raise ValueError("Provide at least two aligned responses and cases")
    original = texts
    texts = [_response_text(item) for item in original]

    def verify(label, completions, labels, expected):
        actual = batch(completions, labels)
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError(f"{label}: expected {len(expected)} rewards")
        for i, (value, target) in enumerate(zip(actual, expected, strict=True)):
            if isinstance(value, dict) or not isclose(
                _score(value), target, abs_tol=1e-9
            ):
                raise ValueError(f"{label} row {i}: expected {target}, got {value!r}")

    expected = [_score(oracle(c, t)) for c, t in zip(cases, texts, strict=True)]
    if original != texts:
        verify("supplied batch", original, cases, expected)
    verify("text", texts, cases, expected)
    verify("reverse pairs", texts[::-1], cases[::-1], expected[::-1])
    # Repeated labels are common after generation expansion. A single shift
    # can leave every informative response paired with an equivalent label.
    paired = expected
    for shift in dict.fromkeys((1, len(cases) // 2, len(cases) - 1)):
        shifted = cases[shift:] + cases[:shift]
        paired = [_score(oracle(c, t)) for c, t in zip(shifted, texts, strict=True)]
        verify("shift labels", texts, shifted, paired)
        if expected != paired:
            break
    messages = [[{"role": "assistant", "content": t}] for t in texts]
    blocks = [
        [{"role": "assistant", "content": [{"type": "text", "text": t}]}] for t in texts
    ]
    verify("assistant", messages, cases, expected)
    verify("text block", blocks, cases, expected)
    if len(set(expected)) == 1 or expected == paired:
        raise ValueError(
            "Inconclusive label check. Use texts=[a,a] and cases=[{'gt':a},{'gt':b}] "
            "where the same answer a scores differently for labels a and b. "
            "Keep real rewards unchanged."
        )
