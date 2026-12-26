COPY_EVALUATION_ASSETS = """
import filecmp
import json
import os
import shutil
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

root = Path(sys.argv[1]).resolve()
files = json.loads(sys.argv[2])

def copy_one(item):
    name, target = item
    source = (root / name.lstrip("/")).resolve()
    destination = root / target.lstrip("/")
    if (source != root / name.lstrip("/") or not source.is_relative_to(root)
            or not source.is_file()
            or not destination.is_relative_to(root / "evaluations" / "reports")
            or destination.resolve() != destination):
        return None
    temporary = None
    try:
        if destination.is_file() and filecmp.cmp(source, destination, shallow=False):
            return name
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=destination.parent, delete=False
        ) as staged:
            temporary = Path(staged.name)
        shutil.copyfile(source, temporary)
        shutil.copymode(source, temporary)
        os.replace(temporary, destination)
        return name
    except OSError:
        return None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
# Preserve sequential overwrite semantics for dependent or colliding paths.
sources = {Path(path.lstrip("/")) for path in files}
targets = {Path(path.lstrip("/")) for path in files.values()}
if len(files) < 2 or len(targets) != len(files) or sources & targets:
    copied = list(map(copy_one, files.items()))
else:
    with ThreadPoolExecutor(max_workers=4) as workers:
        copied = list(workers.map(copy_one, files.items()))
print(json.dumps([name for name in copied if name is not None]))
"""
