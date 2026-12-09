from datetime import UTC, datetime
from hashlib import sha256

from pyromind_agent_server.echomind_publication import ProjectPublicationService
from pyromind_runtime.domain.dashboards import DashboardContext, DashboardTemplate
from pyromind_runtime.infrastructure.file_dashboard_store import FileDashboardStore

from .test_echomind_publication_preflight import _publishable_project


def test_publication_freezes_presentations_without_changing_graph_contract(tmp_path):
    projects, project = _publishable_project(tmp_path)
    pid, cid = project.project.project_id, project.project.conversation_id
    templates = FileDashboardStore(projects.conversations_dir)
    context = DashboardContext(
        project_id=pid,
        conversation_id=cid,
        project_node_id="train",
        stage_type="train",
        config_version="config-v1",
        execution_status="running",
        plan_sequence=1,
    )

    def save(identity: str, title: str) -> DashboardTemplate:
        html = f"<!doctype html><html><body>{title}</body></html>"
        return templates.register(
            cid,
            context,
            DashboardTemplate(
                id=identity,
                project_id=pid,
                project_node_id="train",
                html=html,
                sha256=sha256(html.encode()).hexdigest(),
                created_at=datetime.now(UTC).isoformat(),
            ),
        )

    original = save("template-one", "First presentation")
    publisher = ProjectPublicationService(projects.root, project_store=projects)
    release = publisher.publish(project=project, published_by="42")
    assert templates.release_templates(cid, pid, release.release_id) == {
        "train": original.id
    }
    save("template-two", "New research presentation")
    assert templates.release_templates(cid, pid, release.release_id) == {
        "train": original.id
    }
    assert templates.freeze_release(cid, pid, release.release_id) == {
        "train": original.id
    }
    assert release.content_sha256 == release.compute_content_sha256()
    assert templates.release_templates(cid, pid, "legacy-release") == {}
