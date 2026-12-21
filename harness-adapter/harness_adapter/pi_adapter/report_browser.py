"""Pass exact report candidates to a browser inside the owning project sandbox."""

import json
import os
import shlex
import tempfile
from pathlib import Path, PurePosixPath
from uuid import uuid4

import httpx

from harness_adapter.pi_adapter.actor_workspace import ActorStartupUnconfirmed
from harness_adapter.pi_adapter.sandbox_workspace import RemoteSandboxWorkspace
from pyromind_common.platform.evaluation_assets import (
    COPY_EVALUATION_ASSETS as _COPY_ASSETS,
)
from pyromind_common.platform.evaluation_html import (
    EvaluationHtml,
    InvalidEvaluationHtml,
)
from pyromind_common.platform.evaluation_jobs import digest


def copy_report_assets(
    workspace: RemoteSandboxWorkspace, files: dict[str, str]
) -> set[str]:
    copied: set[str] = set()
    entries = list(files.items())
    for start in range(0, len(entries), 100):
        batch = dict(entries[start : start + 100])
        command = shlex.join(
            ["python3", "-c", _COPY_ASSETS, workspace.storage_path, json.dumps(batch)]
        )
        try:
            result = workspace.execute_command(command, timeout=25)
            if result.exit_code == 0 and not result.timeout_occurred:
                names = json.loads(result.stdout)
                if isinstance(names, list):
                    copied.update(name for name in names if isinstance(name, str))
        except (ActorStartupUnconfirmed, httpx.HTTPError, OSError, ValueError):
            # A later batch failure must not discard successfully staged assets.
            continue
    return copied.intersection(files)


def validate_report_in_sandbox(
    workspace: RemoteSandboxWorkspace, candidate: EvaluationHtml
) -> dict:
    root = PurePosixPath(workspace.working_dir) / ".eval-browser" / uuid4().hex
    path = shlex.quote(str(root))
    cache = "/tmp/echomind-report-browser-1.65.2"
    interpreter = os.environ.get(
        "PYROMIND_REPORT_BROWSER_PYTHON", cache + "/python/bin/python"
    )
    browser_cache = os.environ.get("PYROMIND_REPORT_BROWSER_PATH")
    chromium = os.environ.get("PYROMIND_REPORT_CHROMIUM")
    documents = {"hosted": candidate.hosted}
    if candidate.local is not None:
        documents["local"] = candidate.local
    checksums = {kind: digest(html) for kind, html in documents.items()}
    spec = {
        "sha256": checksums,
        "records": candidate.records,
        "storage_root": (
            str(
                PurePosixPath(workspace.storage_path)
                / candidate.storage_root.lstrip("/")
            )
            if candidate.storage_root
            else None
        ),
        "storage_assets": candidate.storage_assets,
        "hosted_asset_paths": candidate.hosted_asset_paths,
    }
    try:
        created = workspace.execute_command(f"mkdir -m 700 -p -- {path}", timeout=15)
        if created.exit_code != 0:
            raise InvalidEvaluationHtml("Could not stage the HTML in the Eval sandbox")
        with tempfile.TemporaryDirectory(prefix="eval-browser-") as temporary:
            staging = Path(temporary)
            (staging / "input.json").write_text(json.dumps(spec, ensure_ascii=False))
            for kind, html in documents.items():
                (staging / f"{kind}.html").write_bytes(html.encode())
            script = Path(__file__).with_name("report_browser_runner.py")
            for file in (*staging.iterdir(), script):
                workspace.checked_file_upload(file, str(root / file.name))
        python = shlex.quote(interpreter)
        browser_environment = ""
        if browser_cache is not None:
            browser_environment += (
                f"PLAYWRIGHT_BROWSERS_PATH={shlex.quote(browser_cache)} "
            )
        if chromium is not None:
            browser_environment += f"PYROMIND_REPORT_CHROMIUM={shlex.quote(chromium)} "
        fallback = ""
        if "PYROMIND_REPORT_BROWSER_PYTHON" not in os.environ:
            fallback = (
                'if [ ! -x "$browser_python" ]; then '
                "browser_python=python3; "
                "if [ -x /opt/pyromind/dataflow-venv/bin/python ] && "
                "/opt/pyromind/dataflow-venv/bin/python -c "
                '"import playwright.sync_api" 2>/dev/null; '
                "then browser_python=/opt/pyromind/dataflow-venv/bin/python; fi; fi; "
            )
        command = (
            f"browser_python={python}; {fallback}"
            f"{browser_environment}"
            f'DEBUG=pw:browser "$browser_python" '
            f"{shlex.quote(str(root / script.name))} {path}"
        )
        result = workspace.execute_command(command, timeout=150)
        if result.timeout_occurred:
            raise InvalidEvaluationHtml("Eval sandbox browser validation timed out")
        if result.exit_code != 0:
            detail = result.stderr or result.stdout
            if "No module named 'playwright'" in detail:
                raise InvalidEvaluationHtml(
                    "Playwright is unavailable in the Eval sandbox"
                )
            if (
                "Executable doesn't exist" in detail
                or "Host system is missing" in detail
            ):
                raise InvalidEvaluationHtml(
                    "Chromium is unavailable in the Eval sandbox"
                )
            if "chrome_crashpad_handler: --database is required" in detail:
                raise InvalidEvaluationHtml(
                    "Chromium could not initialize its writable configuration directory"
                )
            if (
                "SkFontMgr_FontConfigInterface" in detail
                or "Fontconfig error" in detail
            ):
                raise InvalidEvaluationHtml(
                    "Chromium could not load the Eval sandbox fonts"
                )
            if result.stdout.strip().startswith("BROWSER_VALIDATION: "):
                raise InvalidEvaluationHtml(
                    result.stdout.strip().removeprefix("BROWSER_VALIDATION: ")[:160]
                )
            raise InvalidEvaluationHtml(
                "The Eval sandbox browser could not open the report"
            )
        receipt = json.loads(result.stdout)
        if (
            not isinstance(receipt, dict)
            or receipt.get("engine") != "chromium"
            or receipt.get("sha256") != checksums
            or receipt.get("sample_count") != len(candidate.records)
        ):
            raise InvalidEvaluationHtml("Invalid browser receipt from the Eval sandbox")
        return receipt
    except InvalidEvaluationHtml:
        raise
    except Exception as error:
        raise InvalidEvaluationHtml(
            f"Eval sandbox browser validation failed ({type(error).__name__})"
        ) from error
    finally:
        try:
            workspace.execute_command(f"rm -rf -- {path}", timeout=15)
        except Exception:
            pass
