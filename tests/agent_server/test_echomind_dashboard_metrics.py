from uuid import uuid4

from pyromind_agent_server.echomind_dashboard_metrics import (
    dashboard_metrics_for_release,
)
from pyromind_agent_server.echomind_projects import ProjectStore
from pyromind_agent_server.echomind_publication import (
    PromotionPolicy,
    PublicationStore,
    PublishedGraph,
    RuntimeRequirements,
)
from pyromind_agent_server.echomind_release_versions import (
    ReleaseVersion,
    ReleaseVersions,
)
from pyromind_agent_server.echomind_storage import canonical_sha256
from pyromind_runtime.infrastructure.sqlite_checkpoint_evaluations import (
    CheckpointEvaluations,
)

from .test_echomind_platform_evaluator_runtime import (
    native_evaluator as native_evaluator,
)


def _release(case, *, order=(), policy=None):
    node = case.context.node.model_copy(deep=True)
    if order:
        node.config["evaluator_runtime"]["native_evaluation"]["ranking_order"] = order
    return PublishedGraph.build(
        release_id=str(uuid4()),
        project_id=case.context.project_id,
        source_graph_id="source",
        source_graph_digest=canonical_sha256(node.model_dump(mode="json")),
        runtime_requirements=RuntimeRequirements(),
        promotion_policy=policy or PromotionPolicy(metric="accuracy"),
        publication_mode="production",
        nodes=[node],
        edges=[],
        published_by="42",
    )


def test_freezes_only_selected_eval_metrics_without_changing_release(native_evaluator):
    case = native_evaluator
    store = ProjectStore(case.root)
    frozen = case.frozen
    project = store.load(frozen.project_id, owner_user_id="42")
    project = project.model_copy(
        update={
            "project": project.project.model_copy(
                update={"project_id": frozen.project_id.replace("-", "")}
            ),
            "graph": project.graph.model_copy(
                update={"project_id": frozen.project_id.replace("-", "")}
            ),
        }
    )
    graph = _release(case, order=["mean_overall_score", "pass_rate"])
    versions = ReleaseVersions(case.root, frozen.project_id)
    publications = PublicationStore(case.root)
    store.conversations_dir.mkdir(exist_ok=True)
    ledger = CheckpointEvaluations(store.conversations_dir)
    watch = {
        "owner": frozen.owner_user_id,
        "conversation": frozen.conversation_id,
        "project": frozen.project_id,
        "route": frozen.cluster,
        "training_run": frozen.config.training_run,
        "config": {"node_id": frozen.config.node_id},
    }
    row = {
        "status": "completed",
        "script_sha256": frozen.script_sha256,
        "step": frozen.config.step,
        "verified_execution": {
            "run_id": frozen.run_id,
            "training_run": frozen.config.training_run,
            "model_path": frozen.model_uri,
            "checkpoint": frozen.config.checkpoint,
            "step": frozen.config.step,
        },
        "metrics": {
            "num_samples": 8,
            "pass_rate": 0.6,
            "mean_overall_score": 0.8,
            "mean_strict_dimension_f1": 0.0,
            "api_key": 1,
            "eligible": True,
        },
    }
    ledger.record_summary(
        watch,
        {
            "selected_step": frozen.config.step,
            "selected_model": frozen.model_uri,
            "reports": [
                {**row, "verified_execution": {}, "metrics": {"stale": 1}},
                row,
            ],
        },
    )
    publications.publish_project(
        graph,
        store,
        project,
        working=project,
        published_by="42",
        summary="Evaluation",
        dashboard_ids={},
    )
    ledger.record_summary(watch, {})
    version = versions.history().version(1)
    assert version.dashboard_metrics
    assert [(m.key, m.primary) for m in version.dashboard_metrics] == [
        ("mean_overall_score", True),
        ("pass_rate", False),
        ("mean_strict_dimension_f1", False),
    ]
    assert all(
        m.unit == "ratio" and m.direction == "maximize"
        for m in version.dashboard_metrics
    )
    assert publications.load_active(graph.project_id) == graph
    assert (
        dashboard_metrics_for_release(graph, version, observed_keys=["unrelated"])
        == version.dashboard_metrics
    )
    legacy = ReleaseVersion.model_validate(
        version.model_dump(exclude={"dashboard_metrics"})
    )
    assert "dashboard_metrics" not in legacy.model_dump()
    assert dashboard_metrics_for_release(graph, legacy) == version.dashboard_metrics[:2]


def test_metric_evidence_preserves_direction_and_skips_synthetic_defaults(
    native_evaluator,
):
    assert dashboard_metrics_for_release(_release(native_evaluator)) == ()
    graph = _release(
        native_evaluator, order=["-loss", "accuracy", "earlier_step", "loss"]
    )
    definitions = dashboard_metrics_for_release(graph, observed_keys=["custom"])
    assert [(m.key, m.direction, m.primary) for m in definitions] == [
        ("loss", "minimize", True),
        ("accuracy", "maximize", False),
        ("custom", None, False),
    ]
    custom = _release(
        native_evaluator,
        policy=PromotionPolicy(metric="business.cost", direction="minimize"),
    )
    (metric,) = dashboard_metrics_for_release(custom)
    assert metric.key == "business.cost" and metric.primary
    assert metric.direction == "minimize" and metric.unit == "number"
