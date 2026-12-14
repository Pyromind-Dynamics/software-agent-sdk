import os
import shutil
import subprocess
from unittest.mock import Mock

import pytest

from harness_adapter.pi_adapter.report_browser import validate_report_in_sandbox
from harness_adapter.pi_adapter.sandbox_workspace import RemoteSandboxWorkspace
from pyromind_common.platform.evaluation_html import VIEWER, EvaluationHtml
from pyromind_common.sdk.workspace.models import CommandResult


def test_trajectory_viewer_keeps_extensionless_input_images():
    subprocess.run(
        ["node", "-"],
        cwd=VIEWER,
        text=True,
        check=True,
        timeout=10,
        input="""
const assert = require("node:assert/strict");
global.window = global;
require("./js/schema.js");
require("./js/normalize.js");
require("./js/adapters/to_atif.js");
require("./js/adapters/atif.js");
const message = [
  {type: "input_image", src: "media/hash"},
  {type: "input_image", source: {path: "media/other"}},
];
const episode = TrajAdapters.atif({
  schema_version: "ATIF-v1.7", steps: [{source: "user", message}],
});
assert.deepEqual(episode.messages[0].parts.map(p => [p.type, p.url]), [
  ["media", "media/hash"], ["media", "media/other"],
]);
""",
    )


@pytest.mark.parametrize("override", [False, True])
def test_report_browser_preserves_sandbox_paths_unless_explicitly_configured(
    tmp_path, monkeypatch, override
):
    interpreter = tmp_path / "browser-python"
    interpreter.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "spec = json.loads((Path(sys.argv[2]) / 'input.json').read_text())\n"
        "print(json.dumps({'engine': 'chromium', 'sha256': spec['sha256'], "
        "'sample_count': len(spec['records']), "
        "'browser_path': os.environ.get('PLAYWRIGHT_BROWSERS_PATH'), "
        "'chromium': os.environ.get('PYROMIND_REPORT_CHROMIUM')}))\n"
    )
    interpreter.chmod(0o700)
    monkeypatch.setenv("PYROMIND_REPORT_BROWSER_PYTHON", str(interpreter))
    monkeypatch.delenv("PYROMIND_REPORT_BROWSER_PATH", raising=False)
    monkeypatch.delenv("PYROMIND_REPORT_CHROMIUM", raising=False)
    sandbox_environment = {
        **os.environ,
        "PLAYWRIGHT_BROWSERS_PATH": "/opt/image browsers",
        "PYROMIND_REPORT_CHROMIUM": "/opt/image chromium",
    }
    if override:
        monkeypatch.setenv("PYROMIND_REPORT_BROWSER_PATH", "/opt/custom browsers")
        monkeypatch.setenv("PYROMIND_REPORT_CHROMIUM", "/opt/custom chromium")

    def execute(command, timeout):
        result = subprocess.run(
            ["/bin/sh", "-c", command],
            env=sandbox_environment,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return CommandResult(
            command=command,
            exit_code=result.returncode,
            stdout=result.stdout,
            stderr=result.stderr,
            timeout_occurred=False,
        )

    workspace = Mock(spec=RemoteSandboxWorkspace)
    workspace.working_dir = str(tmp_path)
    workspace.storage_path = str(tmp_path)
    workspace.checked_file_upload.side_effect = shutil.copyfile
    workspace.execute_command.side_effect = execute
    receipt = validate_report_in_sandbox(workspace, EvaluationHtml(hosted="<html/>"))
    expected = "custom" if override else "image"
    assert receipt["browser_path"] == f"/opt/{expected} browsers"
    assert receipt["chromium"] == f"/opt/{expected} chromium"
    assert not list(tmp_path.glob(".eval-browser/*"))
