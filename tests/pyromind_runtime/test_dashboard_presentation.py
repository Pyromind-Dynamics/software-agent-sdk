from pathlib import Path

import pytest

from pyromind_runtime.application.dashboards import (
    dashboard_catalog,
    dashboard_presentation_issues,
    validated_template,
)
from pyromind_runtime.domain.dashboards import (
    DashboardContext,
    DashboardQuery,
    DashboardRegistration,
    DashboardRegistrationResult,
)
from pyromind_runtime.domain.versions import VersionToolRequest

from .test_dashboards import dashboard_runtime as dashboard_runtime


@pytest.fixture
def presentation_scope():
    return DashboardContext(
        project_id="p",
        conversation_id="c",
        project_node_id="train",
        stage_type="train",
        config_version="one",
        execution_status="waiting",
    )


async def test_legacy_json_dashboard_still_registers_and_gets_repair_feedback(
    dashboard_runtime,
):
    runtime, context, source, snapshot = dashboard_runtime
    html = (
        '<html><head></head><body><pre id="raw"></pre><script>'
        'pyromind.getTask().then(task => document.getElementById("raw")'
        ".textContent = JSON.stringify(task));</script></body></html>"
    )
    result = await runtime.register_project_dashboard(
        "c", "p", DashboardRegistration(project_node_id="train", html=html), context
    )
    assert result.validation.status == "static_passed"
    issues = result.validation.presentation_issues
    assert {issue.split(":", 1)[0] for issue in issues} == {
        "data_section_not_detected",
        "report_section_not_detected",
        "train_metrics_reader_not_detected",
        "raw_json_primary_suspected",
    }
    assert result.template.html == html
    view = await runtime.get_project_dashboard(
        "c", "p", DashboardQuery(project_node_id="train"), context
    )
    presentation = view.catalog["presentation"]
    assert isinstance(presentation, dict)
    current = presentation["current_template"]
    assert isinstance(current, dict)
    assert current["presentation_issues"] == list(issues)
    receipt = await runtime.version_call(
        "c",
        VersionToolRequest(
            action="register_dashboard",
            arguments={"project_node_id": "train", "html": html},
        ),
        "register-display",
        context,
    )
    assert receipt["validation"]["presentation_issues"] == list(issues)
    assert "html" not in receipt["template"]
    legacy = result.model_dump(mode="json")
    legacy["validation"].pop("presentation_issues")
    assert not DashboardRegistrationResult.model_validate(
        legacy
    ).validation.presentation_issues
    assert await runtime.get_snapshot("c", context) == snapshot
    source.read.assert_not_called()


@pytest.mark.parametrize("capabilities", [(), ("getMetrics",)])
def test_train_without_reader_gets_hint_even_while_waiting(
    presentation_scope, capabilities
):
    scope = presentation_scope.model_copy(update={"capabilities": capabilities})
    html = (
        '<section data-rsi-section="data">Waiting</section>'
        '<section data-rsi-section="report">Report not ready</section>'
        "<script>pyromind.getContext()</script>"
    )
    (issue,) = dashboard_presentation_issues(scope, html)
    assert issue.startswith("train_metrics_reader_not_detected:")
    assert "without calling it" in issue
    assert "does not mean data is missing" in issue


def test_guarded_reader_and_collapsed_debug_have_no_static_issues(presentation_scope):
    html = (
        '<section data-rsi-section="data"><table id="metrics"></table></section>'
        '<section data-rsi-section="report"><p>Report details</p></section>'
        '<details><summary>Debug</summary><pre id="raw"></pre></details>'
        "<script>async function refresh() {"
        "const context = await pyromind.getContext();"
        'if (context.capabilities.includes("getMetrics")) {'
        "const page = await window.pyromind.getMetrics({limit: 100});"
        'document.getElementById("raw").textContent = JSON.stringify(page);'
        "}}</script>"
    )
    assert dashboard_presentation_issues(presentation_scope, html) == ()


@pytest.mark.parametrize("opened", [False, True])
def test_raw_json_hint_does_not_flag_collapsed_debug(presentation_scope, opened):
    scope = presentation_scope.model_copy(update={"stage_type": "eval"})
    html = "<details" + (" open" if opened else "") + "><pre>{}</pre></details>"
    issues = dashboard_presentation_issues(scope, html)
    assert any(issue.startswith("raw_json_primary_suspected:") for issue in issues) == (
        opened
    )
    assert not any("metrics_reader" in issue for issue in issues)


def test_source_mentions_do_not_substitute_for_markup_and_reader(presentation_scope):
    html = (
        "<script>const markup = '<section data-rsi-section=\"data\">';"
        "const report = '<section data-rsi-section=\"report\">';"
        'const method = "pyromind.getMetrics";</script>'
    )
    issues = dashboard_presentation_issues(presentation_scope, html)
    assert len(issues) == 3


@pytest.mark.parametrize(
    "stage_type,reference", [("train", "train"), ("eval", "report")]
)
def test_catalog_exposes_presentation_standard_and_static_limits(
    presentation_scope, stage_type, reference
):
    scope = presentation_scope.model_copy(update={"stage_type": stage_type})
    catalog = dashboard_catalog(scope)
    assert catalog["sdk_version"] == "rsi-html-v1"
    presentation = catalog["presentation"]
    assert isinstance(presentation, dict)
    assert presentation["version"] == 2
    assert presentation["current_template"] is None
    assert presentation["stage_reference"] == (
        f".agents/skills/stage-dashboard/references/{reference}.html"
    )
    assert presentation["examples"] == {
        "train": ".agents/skills/stage-dashboard/references/train.html",
        "report": ".agents/skills/stage-dashboard/references/report.html",
    }
    assert "cannot prove" in str(presentation["evidence"])
    assert "3-attempt" in str(presentation["instructions"])


@pytest.mark.parametrize("stage,reference", [("train", "train"), ("dataset", "report")])
def test_reference_pages_satisfy_registration_and_presentation(
    presentation_scope, stage, reference
):
    root = Path(__file__).resolve().parents[2]
    html = (
        root / ".agents/skills/stage-dashboard/references" / f"{reference}.html"
    ).read_text()
    scope = presentation_scope.model_copy(update={"stage_type": stage})
    request = DashboardRegistration(project_node_id=scope.project_node_id, html=html)
    assert validated_template(scope, request).html == html
    assert dashboard_presentation_issues(scope, html) == ()
