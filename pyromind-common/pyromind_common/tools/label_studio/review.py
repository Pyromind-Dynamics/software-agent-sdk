"""Project Label Studio submissions without media, predictions or user profiles."""

from typing import Any

from pyromind_common.tools.label_studio.models import ProjectState


_RESULT_FIELDS = (
    "id",
    "parentID",
    "from_name",
    "to_name",
    "type",
    "origin",
    "original_width",
    "original_height",
    "image_rotation",
    "value",
)


def _reference_id(value: object) -> int | None:
    if isinstance(value, dict):
        value = value.get("id")
    return value if type(value) is int else None


def _submission(annotation: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": annotation.get("id"),
        "completed_by": _reference_id(annotation.get("completed_by")),
        "parent_prediction": _reference_id(annotation.get("parent_prediction")),
        "was_cancelled": annotation.get("was_cancelled"),
        "ground_truth": annotation.get("ground_truth"),
        "updated_at": annotation.get("updated_at"),
        "result": [
            {key: item[key] for key in _RESULT_FIELDS if key in item}
            for item in annotation.get("result") or []
        ],
    }


def review_evidence(state: ProjectState, tasks: list[dict[str, Any]]) -> dict[str, Any]:
    """Keep every submitted answer for comparison with the source manifest."""
    return {
        "project_ref": state.project_ref,
        "project_id": state.project_id,
        "config_version": state.config_version,
        "total_tasks": state.total_tasks,
        "tasks": [
            {
                "task_id": task.get("id"),
                "sample_id": task.get("data", {}).get("sample_id"),
                "annotations": [
                    _submission(annotation)
                    for annotation in task.get("annotations") or []
                ],
            }
            for task in tasks
        ],
    }
