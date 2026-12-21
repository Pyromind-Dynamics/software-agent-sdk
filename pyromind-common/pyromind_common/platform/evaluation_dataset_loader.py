"""Runner helpers embedded in new platform evaluation scripts."""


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
