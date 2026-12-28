import os
import shutil
import subprocess
import zipfile
from typing import get_args
from unittest.mock import Mock

import pytest

from harness_adapter.pi_adapter import report_browser
from harness_adapter.pi_adapter.report_browser import validate_report_in_sandbox
from harness_adapter.pi_adapter.sandbox_workspace import RemoteSandboxWorkspace
from pyromind_common.platform.evaluation_html import (
    VIEWER,
    EvaluationHtml,
    Layout,
    render_evaluation,
)
from pyromind_common.sdk.workspace.models import CommandResult


@pytest.mark.parametrize("layout", get_args(Layout))
def test_placeholder_keeps_host_bridge_without_bundling_the_full_scene(layout):
    pending = render_evaluation(layout, [], hosted=True, placeholder=True)
    published = render_evaluation(layout, [], hosted=True)
    scene = (VIEWER / "examples" / layout / "scene.js").read_text()
    assert len(pending.encode()) < len(published.encode()) / 10
    assert scene not in pending and scene in published
    assert "pyromind-asset-request" in pending
    assert "等待评测结果" in pending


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


def test_redraw_refreshes_only_current_media_without_an_image_error_event():
    subprocess.run(
        ["node", "-"],
        cwd=VIEWER,
        text=True,
        check=True,
        timeout=10,
        input="""
const assert = require("node:assert/strict");
global.window = global;
global.addEventListener = () => {};
global.Option = class {};
const select = {selectedIndex: 0, add() {}};
const view = {dataset: {}, addEventListener() {},
  querySelectorAll() { return this.images; }};
const reports = ["one", "two"].map(name => ({atif: {steps: [{image: name}]}}));
const elements = {
  "#view": view, "#eval-sample": select,
  "#config": {textContent: JSON.stringify({hosted:true,storageAssets:{},evidence:{}})},
  "#records": {textContent: JSON.stringify(reports)},
};
global.document = {querySelector: name => elements[name] ?? {}};
const requests = [];
global.pyromindAsset = async path => "blob:" + requests.push(path);
global.TrajPresentation = {start() {}, draw(node, data) {
  const url = data.steps[0].image;
  node.images = [{getAttribute: () => url}];
}};
require("./render.js");
setImmediate(async () => {
  for (const index of [1, 0, 0, 1]) {
    select.selectedIndex = index;
    await select.onchange();
  }
  assert.deepEqual(requests, ["one", "two", "one"]);
});
""",
    )


@pytest.mark.parametrize("bundle", [False, True])
@pytest.mark.parametrize("override", [False, True])
def test_report_browser_preserves_sandbox_paths_unless_explicitly_configured(
    tmp_path, monkeypatch, override, bundle
):
    interpreter = tmp_path / "browser-python"
    interpreter.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys, zipfile\n"
        "from pathlib import Path\n"
        "p = Path(sys.argv[1])\n"
        "files = zipfile.Path(p) if p.suffix == '.pyz' else Path(sys.argv[2])\n"
        "spec = json.loads((files / 'input.json').read_bytes())\n"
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
    if not bundle:
        monkeypatch.setattr(report_browser, "_MAX_BUNDLE_BYTES", 1)

    def upload(src, dst):
        if bundle:
            with zipfile.ZipFile(src) as archive:
                assert set(archive.namelist()) == {
                    "__main__.py",
                    "input.json",
                    "hosted.html",
                    "local.html",
                }
                assert archive.read("local.html") == "本地".encode()
                assert archive.read("hosted.html") == b"<html/>"
        shutil.copyfile(src, dst)

    workspace.checked_file_upload.side_effect = upload
    workspace.execute_command.side_effect = execute
    receipt = validate_report_in_sandbox(
        workspace, EvaluationHtml(hosted="<html/>", local="本地")
    )
    assert (
        receipt["upload_count"]
        == workspace.checked_file_upload.call_count
        == (1 if bundle else 4)
    )
    assert receipt["staging_ms"] >= 0 and receipt["browser_run_ms"] >= 0
    expected = "custom" if override else "image"
    assert receipt["browser_path"] == f"/opt/{expected} browsers"
    assert receipt["chromium"] == f"/opt/{expected} chromium"
    assert not list(tmp_path.glob(".eval-browser/*"))


def test_browser_retries_only_the_failing_row_and_keeps_image_checks(monkeypatch):
    import runpy
    import sys
    from pathlib import Path

    # The Playwright package lives in the separate report sandbox. Exercise
    # exactly the JS passed to frame.evaluate, including sample zero.
    monkeypatch.setitem(sys.modules, "playwright.sync_api", Mock())
    runner = Path(report_browser.__file__).with_name("report_browser_runner.py")
    check = runpy.run_path(str(runner))["CHECK_SAMPLES"]
    subprocess.run(
        ["node", "-"],
        text=True,
        check=True,
        timeout=10,
        input="const verify = "
        + check
        + """ ;
const assert = require("node:assert/strict");
const select = {
    selectedIndex: 0, changes: [],
    dispatchEvent(event) {
        assert.equal(event.type, "change");
        this.changes.push(this.selectedIndex);
        view.dataset.renderedSample = String(this.selectedIndex);
    }
};
global.document = {querySelector: () => select};
global.getComputedStyle = () => ({visibility: "visible"});
const rect = () => ({width: 10, height: 10});
const img = {naturalWidth: 20, getBoundingClientRect: rect};
const view = {
    dataset: {renderedSample: "0"},
    firstElementChild: {getBoundingClientRect: rect},
    querySelector: () => null,
    querySelectorAll: () => [img],
};
const rows = [0, 1, 2].map(index => ({index, images: 1, reply: false}));
(async () => {
    let attempts = 0;
    img.decode = async () => { if (!attempts++) throw Error("transient"); };
    assert.deepEqual(await verify(view, rows), {retries: 1});
    assert.deepEqual(select.changes, [0,1,2]);
    assert.equal(attempts, 4);
    select.changes = [];
    select.selectedIndex = 0;
    view.dataset.renderedSample = "0";
    img.decode = async () => {
        if (select.selectedIndex === 1) throw Error("corrupt");
    };
    assert.deepEqual(await verify(view, rows),
        {error:"A visible image could not be opened for sample 2"});
    assert.deepEqual(select.changes, [1, 1, 1]);
    select.changes = [];
    select.selectedIndex = 0;
    view.dataset.renderedSample = "0";
    attempts = 0;
    img.decode = async () => {
        if (select.selectedIndex === 1 && attempts++ < 2) throw Error("slow mount");
    };
    assert.deepEqual(await verify(view, rows), {retries: 2});
    assert.deepEqual(select.changes, [1, 1, 1, 2]);
    view.dataset.renderedSample = "0";
    view.dataset.renderError = "true";
    select.changes = [];
    assert.deepEqual(await verify(view, rows),
        {error: "Report did not render for sample 1"});
    assert.deepEqual(select.changes, []);
})().catch(error => { console.error(error); process.exitCode = 1; });
""",
    )


def test_browser_telemetry_keeps_only_media_counts_and_position():
    from harness_adapter.pi_adapter.checkpoint_observations import (
        record_browser_issue,
        record_browser_result,
    )
    from pyromind_runtime.ports.observability import CheckpointObservation

    observation = CheckpointObservation({})
    record_browser_issue(
        observation, "Missing message image for sample 3 in hosted /private.png"
    )
    assert not observation.outputs
    record_browser_issue(observation, "Missing message image for sample 3 in hosted")
    assert observation.outputs == {
        "media_issue": "missing",
        "failed_view": "hosted",
        "preview_position": 3,
    }
    observation = CheckpointObservation({})
    record_browser_result(
        observation, {"media_retries": {"hosted": 1, "local": -1, "path": "private"}}
    )
    assert observation.outputs == {"passed": True, "media_retries": {"hosted": 1}}
