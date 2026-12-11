"""Skill scripts shipped to platform nodes must support Python 3.10."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest


_SKILLS = Path(__file__).resolve().parents[3] / ".agents" / "skills"
_SCRIPT_DIRECTORIES = (
    _SKILLS / "data-processing" / "scripts" / "edp",
    _SKILLS / "inference-evaluation" / "scripts",
)

# Modules/symbols that only exist on Python 3.11+ / 3.12+.
_FORBIDDEN_IMPORTS = {
    "datetime": {"UTC"},
    "typing": {"Self"},
    "tomllib": {None},
    "itertools": {"batched"},
}


def _node_scripts() -> list[Path]:
    scripts = []
    for directory in _SCRIPT_DIRECTORIES:
        found = sorted(directory.glob("*.py"))
        assert found, f"no skill scripts found under {directory}"
        scripts.extend(found)
    return scripts


@pytest.mark.parametrize("script", _node_scripts(), ids=lambda p: p.name)
def test_skill_script_is_py310_compatible(script: Path) -> None:
    tree = ast.parse(script.read_text(encoding="utf-8"), feature_version=(3, 10))

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in _FORBIDDEN_IMPORTS:
            names = {alias.name for alias in node.names}
            forbidden = _FORBIDDEN_IMPORTS[node.module] & names
            if forbidden:
                bad = sorted(forbidden)[0]
                pytest.fail(
                    f"{script.name}: `from {node.module} import {bad}` "
                    "requires Python 3.11+; nodes run 3.10 "
                    "(use datetime.timezone.utc etc.)"
                )
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in _FORBIDDEN_IMPORTS:
                    pytest.fail(
                        f"{script.name}: `import {alias.name}` requires "
                        "Python 3.11+; nodes run 3.10"
                    )
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and (node.value.id, node.attr)
            in {("datetime", "UTC"), ("hashlib", "file_digest")}
        ):
            pytest.fail(
                f"{script.name}: `{node.value.id}.{node.attr}` "
                "requires Python 3.11+; nodes run 3.10"
            )
