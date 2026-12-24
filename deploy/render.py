"""Print one deployment manifest without reading Kubernetes Secret values."""

import argparse
import json
import os
import re
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("environment", choices=("pre2", "prod"))
    args = parser.parse_args()
    path = Path(__file__).with_name(f"sts-{args.environment}.yaml")
    template = path.read_text(encoding="utf-8")
    patterns = {"IMAGE_TAG": r"[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,127}"}
    if args.environment == "prod":
        patterns.update(
            PROD_SANDBOX_IMAGE=r"[a-zA-Z0-9][a-zA-Z0-9_./:@-]*",
            PROD_IMAGE_PULL_SECRET=r"[a-z0-9][a-z0-9.-]*",
        )
    for name, pattern in patterns.items():
        value = os.environ.get(name, "")
        if not re.fullmatch(pattern, value):
            parser.error(f"Missing or invalid {name}")
        # A standalone name like "on" must remain a YAML string.
        if name != "IMAGE_TAG":
            value = json.dumps(value)
        template = template.replace("${" + name + "}", value)
    # Leave $(DATABASE_PASSWORD) and $(DF_API_BASE_URL) for the kubelet.
    if "${" in template:
        parser.error("Unresolved release parameter")
    print(template, end="")


if __name__ == "__main__":
    main()
