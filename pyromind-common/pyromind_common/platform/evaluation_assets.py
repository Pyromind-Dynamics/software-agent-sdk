COPY_EVALUATION_ASSETS = """
import filecmp
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

root = Path(sys.argv[1]).resolve()
copied = []
for name, target in json.loads(sys.argv[2]).items():
    source = (root / name.lstrip("/")).resolve()
    destination = root / target.lstrip("/")
    if (source != root / name.lstrip("/") or not source.is_relative_to(root)
            or not source.is_file()
            or not destination.is_relative_to(root / "evaluations" / "reports")
            or destination.resolve() != destination):
        continue
    temporary = None
    try:
        if destination.is_file() and filecmp.cmp(source, destination, shallow=False):
            copied.append(name)
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=destination.parent, delete=False
        ) as staged:
            temporary = Path(staged.name)
        shutil.copyfile(source, temporary)
        shutil.copymode(source, temporary)
        os.replace(temporary, destination)
        copied.append(name)
    except OSError:
        pass
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
print(json.dumps(copied))
"""
