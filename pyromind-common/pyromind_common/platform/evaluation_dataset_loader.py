"""Runner helpers embedded in new platform evaluation scripts."""


def echomind_generation_matches(approved, runtime):
    """Only for comparison, treat Init limit=0 as an omitted Eval sample cap."""
    if not isinstance(approved, dict) or not isinstance(runtime, dict):
        return False
    if any(type(options.get("limit", 0)) is not int for options in (approved, runtime)):
        return False
    if "limit" not in runtime and approved.get("limit") == 0:
        approved = {key: value for key, value in approved.items() if key != "limit"}
    return approved == runtime


def echomind_split_generation(generation):
    """Separate model request fields from evaluation runner controls."""
    if not isinstance(generation, dict):
        raise ValueError("Frozen generation options must be an object")
    control_names = {"limit", "max_retries", "timeout_seconds", "workers"}
    request = {
        name: value for name, value in generation.items() if name not in control_names
    }
    controls = {
        name: value for name, value in generation.items() if name in control_names
    }
    return request, controls


def echomind_checkpoint_options(config, sample_count, approved=None):
    """Resolve the full-set scorer's request and local execution settings."""
    if approved is None:
        approved = (config.get("extra_params") or {}).get("echomind_init_generation")
    generation = approved
    for key in ("generation", "generation_config"):
        if key not in config:
            continue
        if generation is not None and not echomind_generation_matches(
            generation, config[key]
        ):
            actual = config[key]
            if not isinstance(actual, dict) or not isinstance(generation, dict):
                raise ValueError(
                    "Checkpoint generation differs from the approved protocol: "
                    "expected an object"
                )
            missing = sorted(set(generation) - set(actual))
            extra = sorted(set(actual) - set(generation))
            changed = sorted(
                k
                for k in actual.keys() & generation.keys()
                if actual[k] != generation[k]
            )
            raise ValueError(
                "Checkpoint generation differs from the approved protocol: "
                f"missing={missing}, extra={extra}, changed={changed}. "
                "Use Init generation unchanged, including runner controls."
            )
        generation = config[key]
    request, controls = echomind_split_generation(generation)
    request.pop("require_reasoning", None)
    request.pop("response_parser", None)
    workers = controls.get("workers", 4)
    timeout = controls.get("timeout_seconds", 240)
    retries = controls.get("max_retries", 3)
    limit = controls.get("limit", 0)
    if (
        any(type(value) is not int for value in (workers, timeout, retries, limit))
        or not 1 <= workers <= 64
        or timeout < 1
        or not 0 <= retries <= 10
        or limit < 0
    ):
        raise ValueError("Invalid workers, timeout_seconds, max_retries or limit")
    if 0 < limit < sample_count:
        raise ValueError("Checkpoint limit would truncate the bound evaluation set")
    return request, workers, timeout, retries


def echomind_read_runner_config(path):
    import json
    from pathlib import Path

    config = json.loads(Path(path).read_text(encoding="utf-8"))
    sample_data = config["sample_data"]
    if isinstance(sample_data, str):
        text = sample_data.strip()
        if text and not text.startswith(("[", "{")):
            sample_data = {"dataset": {"path": text}}
        else:
            try:
                sample_data = json.loads(text)
            except json.JSONDecodeError:
                sample_data = echomind_load_samples(text)
    if isinstance(sample_data, list):
        sample_data = {"samples": sample_data}
    if not isinstance(sample_data, dict):
        raise ValueError("The platform Eval config requires evaluation samples")
    # The platform can upload the descriptor itself and pass its filename.
    # Expose the same mapping to custom scorers as for an inline descriptor.
    config.pop("_uploaded_sample_data", None)
    source = evaluation_sample_source(sample_data)
    if isinstance(source, str) and source.lower().endswith(".json"):
        descriptor = Path(source)
        if not descriptor.is_absolute():
            descriptor = next(
                (
                    base / descriptor
                    for base in (Path(path).parent, Path.cwd(), Path("/workspace"))
                    if (base / descriptor).is_file()
                ),
                descriptor,
            )
        if descriptor.is_file() and descriptor.stat().st_size <= 1_000_000:
            try:
                wrapped = json.loads(descriptor.read_text(encoding="utf-8-sig"))
            except (UnicodeError, json.JSONDecodeError):
                wrapped = None
            if (
                isinstance(wrapped, dict)
                and (
                    "dataset_path" in wrapped
                    or isinstance(wrapped.get("dataset"), dict)
                )
                and evaluation_sample_source(wrapped)
            ):
                config["_uploaded_sample_data"] = sample_data
                sample_data = {
                    **wrapped,
                    **{
                        k: v
                        for k, v in sample_data.items()
                        if k not in {"path", "dataset", "sample_path", "dataset_path"}
                    },
                }
    config["sample_data"] = sample_data
    options = config.get("extra_params")
    if isinstance(options, dict):
        for field in (
            "inference_mode",
            "model",
            "checkpoint_step",
            "checkpoint_path",
            "model_path",
        ):
            if field not in config and field in options:
                config[field] = options[field]
        # Preserve both runner aliases, including explicitly empty values.
        if "generation" not in config and "generation_config" not in config:
            for key in ("generation", "generation_config"):
                if key in options:
                    config[key] = options[key]
            if (
                "generation" not in config
                and "generation_config" not in config
                and isinstance(options.get("echomind_init_generation"), dict)
            ):
                config["generation"] = options["echomind_init_generation"]
    return config


def echomind_extract_json_object(text):
    import json
    import re

    if not isinstance(text, str):
        return None
    text = text.lstrip()
    while text.lower().startswith("<think>"):
        reasoning = re.match(r"<think>.*?</think>", text, re.IGNORECASE | re.DOTALL)
        if reasoning is None:
            return None
        text = text[reasoning.end() :].lstrip()
    decoder = json.JSONDecoder()
    last, last_end = None, -1
    for match in re.finditer(r"\{", text):
        try:
            value, end = decoder.raw_decode(text, match.start())
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and end > last_end:
            last, last_end = value, end
    return last


def echomind_openai_endpoint(config):
    from urllib.parse import urlsplit

    endpoint = config.get("openai_endpoint")
    if isinstance(endpoint, dict):
        endpoint = (
            endpoint.get("base_url") or endpoint.get("url") or endpoint.get("endpoint")
        )
    if not isinstance(endpoint, str):
        raise ValueError("The platform Eval config is missing its OpenAI endpoint")
    endpoint = endpoint.strip().rstrip("/")
    url = urlsplit(endpoint)
    if url.scheme not in {"http", "https"} or not url.hostname:
        raise ValueError("The platform Eval config contains an invalid OpenAI endpoint")
    return endpoint


def evaluation_sample_source(value):
    if not isinstance(value, dict):
        return value if isinstance(value, str) else None
    dataset = value.get("dataset")
    if isinstance(dataset, dict) and isinstance(dataset.get("path"), str):
        return dataset["path"]
    for key in ("dataset_path", "sample_path", "path"):
        if isinstance(value.get(key), str):
            return value[key]
    return None


def echomind_load_samples(value, base_dirs=()):
    import json
    from pathlib import Path
    from urllib.parse import unquote, urlsplit

    if isinstance(value, list):
        return value
    if isinstance(value, dict):
        source = evaluation_sample_source(value)
        if source is not None:
            return echomind_load_samples(source, base_dirs)
        for key in ("samples", "data", "records", "items", "examples"):
            if isinstance(value.get(key), list):
                return value[key]
        return [value]
    if not isinstance(value, str) or not value.strip():
        raise ValueError("sample_data must be JSON, JSONL, or a dataset file path")

    text = value.strip()
    json_lines = False
    source = "inline sample_data"
    if not text.startswith(("[", "{")):
        url = urlsplit(text)
        path = Path(unquote(url.path) if url.scheme == "file" else text).expanduser()
        if not path.is_absolute():
            path = next(
                (
                    Path(root) / path
                    for root in base_dirs
                    if (Path(root) / path).is_file()
                ),
                path,
            )
        text = path.read_text(encoding="utf-8-sig")
        source = str(path)
        json_lines = path.suffix.lower() in (".jsonl", ".ndjson")

    if not json_lines:
        try:
            decoded = json.loads(text)
        except json.JSONDecodeError:
            pass
        else:
            if not isinstance(decoded, (list, dict)):
                raise ValueError("Evaluation datasets must contain objects")
            return echomind_load_samples(decoded, base_dirs)

    rows = []
    for line_number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"Invalid JSONL in {source} at line {line_number}"
            ) from error
        if not isinstance(row, dict):
            raise ValueError(
                f"Expected a sample object in {source} at line {line_number}"
            )
        rows.append(row)
    return rows


def echomind_parse_numbered_xyxy(text, classes, no_defect, *, first_index=None):
    """Parse whole pixels. Infer 0/1 for a full answer or check a supplied offset."""
    import re

    if first_index is not None and (type(first_index) is not int or first_index < 0):
        raise ValueError("first_index must be a non-negative integer or None")
    text = text.removesuffix("\n").removesuffix("\r")
    if text == no_defect:
        return [], True, []
    if not text:
        return [], False, [{"line": 1, "reason": "empty_answer"}]

    pixel = r"[ \t]*([0-9]+)(?:\.0+)?[ \t]*"
    pattern = re.compile(
        r"(0|[1-9][0-9]*)\.[ \t]+(.+?)[ \t]+xyxy=\[" + ",".join([pixel] * 4) + r"\]"
    )
    if first_index is None:
        first_index = 0 if text.startswith("0.") else 1
    boxes = []
    errors = []
    for index, line in enumerate(text.replace("\r\n", "\n").split("\n")):
        match = pattern.fullmatch(line)
        if not match or match[2] not in classes:
            errors.append({"line": index + 1, "reason": "invalid_line"})
            continue
        if match[1] != str(first_index + index):
            errors.append({"line": index + 1, "reason": "incorrect_sequence_number"})
        try:
            x1, y1, x2, y2 = map(int, match.groups()[2:])
        except ValueError:
            errors.append({"line": index + 1, "reason": "invalid_coordinates"})
            continue
        if x2 <= x1 or y2 <= y1:
            errors.append({"line": index + 1, "reason": "non_positive_box"})
            continue
        boxes.append((match[2], x1, y1, x2, y2))
    return boxes, False, errors


def echomind_match_xyxy(predictions, targets, *, iou_threshold):
    """Maximum one-to-one class/IoU matching, returning (prediction, GT) indices."""
    from fractions import Fraction

    if type(iou_threshold) not in (int, float) or not 0 < iou_threshold <= 1:
        raise ValueError("Expected 0 < iou_threshold <= 1")
    # Keep the inclusive boundary exact for whole-pixel coordinates.
    threshold = Fraction(str(iou_threshold))

    def valid(box):
        return (
            isinstance(box, (list, tuple))
            and len(box) == 5
            and isinstance(box[0], str)
            and bool(box[0])
            and all(type(n) is int for n in box[1:])
            and 0 <= box[1] < box[3]
            and 0 <= box[2] < box[4]
        )

    def eligible(a, b):
        if a[0] != b[0]:
            return False
        w = min(a[3], b[3]) - max(a[1], b[1])
        h = min(a[4], b[4]) - max(a[2], b[2])
        if w <= 0 or h <= 0:
            return False
        intersection = w * h
        union = (
            (a[3] - a[1]) * (a[4] - a[2]) + (b[3] - b[1]) * (b[4] - b[2]) - intersection
        )
        return intersection * threshold.denominator >= union * threshold.numerator

    predictions, targets = list(predictions), list(targets)
    if not all(map(valid, predictions)) or not all(map(valid, targets)):
        raise ValueError("Expected (class_name, x1, y1, x2, y2) in whole pixels")
    # Find augmenting paths iteratively so crowded images cannot exhaust the
    # recursion limit. The result maximizes count, not the sum of IoUs.
    matched, prior = {}, {}
    for start in range(len(predictions)):
        queue = [start]
        parent = {}
        for pred in queue:
            for gt, box in enumerate(targets):
                if gt in parent or not eligible(predictions[pred], box):
                    continue
                parent[gt] = pred
                if gt in matched:
                    queue.append(matched[gt])
                    continue
                while True:
                    pred = parent[gt]
                    previous = prior.get(pred)
                    matched[gt], prior[pred] = pred, gt
                    if previous is None:
                        break
                    gt = previous
                break
            else:
                continue
            break
    return sorted(prior.items())


def echomind_score_xyxy(cases, classes, *, iou_threshold):
    """Score same-class whole-pixel boxes. The caller owns parsing and policy.

    cases maps each original ID to (predictions, targets, extra_fp_labels).
    A label in extra_fp_labels represents one additional false positive under
    the rubric, with None for an unassignable class. Never count a box twice.
    Undefined ratios are zero. Return metrics, per-sample scores and pair indices.
    """
    if not isinstance(cases, dict) or not cases:
        raise ValueError("Expected cases keyed by original sample ID")
    if (
        not isinstance(classes, (list, tuple))
        or not classes
        or not all(isinstance(c, str) and c for c in classes)
        or len(set(classes)) != len(classes)
    ):
        raise ValueError("Expected distinct class names")

    def scores(tp, fp, fn, *, prefix=""):
        return {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            prefix + "precision": tp / (tp + fp) if tp + fp else 0.0,
            prefix + "recall": tp / (tp + fn) if tp + fn else 0.0,
            prefix + "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
        }

    by_class = {name: [0, 0, 0] for name in classes}
    unclassified_fp = 0
    details, matches = {}, {}
    for key, (predictions, targets, extra_fp_labels) in cases.items():
        if not isinstance(key, str) or not isinstance(extra_fp_labels, (list, tuple)):
            raise ValueError("Expected a string ID and a list of extra FP labels")
        predictions, targets = list(predictions), list(targets)
        pairs = echomind_match_xyxy(predictions, targets, iou_threshold=iou_threshold)
        if any(
            box[0] not in by_class for boxes in (predictions, targets) for box in boxes
        ):
            raise ValueError("Box class outside approved classes")
        matched_predictions = {i for i, _ in pairs}
        matched_targets = {j for _, j in pairs}
        for i, box in enumerate(predictions):
            by_class[box[0]][0 if i in matched_predictions else 1] += 1
        for j, box in enumerate(targets):
            if j not in matched_targets:
                by_class[box[0]][2] += 1
        for label in extra_fp_labels:
            if label is None:
                unclassified_fp += 1
            elif isinstance(label, str) and label in by_class:
                by_class[label][1] += 1
            else:
                raise ValueError("Expected an approved extra FP label or None")
        tp = len(pairs)
        details[key] = scores(
            tp, len(predictions) - tp + len(extra_fp_labels), len(targets) - tp
        )
        matches[key] = pairs
    total = scores(
        *(sum(row[k] for row in details.values()) for k in ("tp", "fp", "fn")),
        prefix="micro_",
    )
    total["per_class"] = {key: scores(*counts) for key, counts in by_class.items()}
    total["unclassified_fp"] = unclassified_fp
    return total, details, matches
