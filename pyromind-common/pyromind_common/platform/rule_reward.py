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


def _greedy_counts(targets, predictions, threshold):
    """Descending IoU with stable target, prediction order at ties."""
    from fractions import Fraction

    cutoff = Fraction(str(threshold))
    pairs = []
    for i, (label, x1, y1, x2, y2) in enumerate(targets):
        for j, (other, u1, v1, u2, v2) in enumerate(predictions):
            if label != other:
                continue
            width = min(x2, u2) - max(x1, u1)
            height = min(y2, v2) - max(y1, v1)
            if width <= 0 or height <= 0:
                continue
            area = width * height
            union = (x2 - x1) * (y2 - y1) + (u2 - u1) * (v2 - v1) - area
            iou = Fraction(area, union)
            if iou >= cutoff:
                pairs.append((-iou, i, j))
    matched, used = set(), set()
    for _, i, j in sorted(pairs):
        if i not in matched and j not in used:
            matched.add(i)
            used.add(j)
    return len(matched), len(predictions) - len(used), len(targets) - len(matched)


def numbered_xyxy_reward_source(
    classes: list[str], *, no_defect: str, iou_threshold: float
) -> str:
    """Standalone greedy F1 callbacks for the approved numbered whole-pixel format."""
    from inspect import getsource

    from pyromind_common.platform.evaluation_dataset_loader import (
        echomind_parse_numbered_xyxy,
    )

    if (
        type(classes) is not list
        or not classes
        or not all(type(c) is str and c.strip() for c in classes)
        or len(set(classes)) != len(classes)
        or type(no_defect) is not str
        or not no_defect.strip()
        or type(iou_threshold) not in (int, float)
        or not 0 < iou_threshold <= 1
    ):
        raise ValueError("Specify unique classes, a no-defect answer and 0 < IoU <= 1")
    return "\n\n".join(
        (
            "from typing import Any",
            f"CLASSES = {classes!r}\nNO_DEFECT = {no_defect!r}\n"
            f"IOU = {iou_threshold!r}",
            getsource(echomind_parse_numbered_xyxy),
            getsource(_greedy_counts),
            getsource(_response_text),
            _XYXY_ENTRY,
        )
    )


_XYXY_ENTRY = """
def score_case(case, response):
    targets, _, invalid = echomind_parse_numbered_xyxy(case["gt"], CLASSES, NO_DEFECT)
    if invalid:
        raise ValueError("Invalid reference boxes")
    predictions, _, errors = echomind_parse_numbered_xyxy(
        _response_text(response), CLASSES, NO_DEFECT
    )
    tp, fp, fn = _greedy_counts(targets, predictions, IOU)
    denom = 2 * tp + fp + fn
    return dict(overall_score=2 * tp / denom if denom else 0.0,
                tp=tp, fp=fp, fn=fn, format_error_lines=len(errors),
                format_error_samples=int(bool(errors)))


def studio_reward(completions, cases):
    return [score_case(case, answer)["overall_score"]
            for answer, case in zip(completions, cases, strict=True)]


def business_reward(completions, ground_truth=None, **kwargs):
    gt = kwargs.get("gt")
    if gt is not None and ground_truth is not None and gt != ground_truth:
        raise ValueError("Conflicting ground_truth and gt labels")
    labels = gt if ground_truth is None else ground_truth
    if not isinstance(labels, (list, tuple)) or not all(
        isinstance(x, str) for x in labels
    ):
        raise ValueError("Expected text labels")
    return studio_reward(completions, [{"gt": label} for label in labels])
"""
