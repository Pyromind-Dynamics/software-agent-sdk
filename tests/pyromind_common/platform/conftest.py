import hashlib
import json

import pytest


@pytest.fixture
def evaluation_reward_bundle(tmp_path):
    directory = tmp_path / "reward-bundle"
    directory.mkdir()
    members = {
        "reward.py": (
            "def parse_record(raw): return raw\n"
            "def score_case(case, response): return 0.75 if response == 'ok' else 0.0\n"
        ),
        "rubric.json": json.dumps({"aggregation": "Confirmed scoring rule"}),
        "task_prompt.md": "Use the frozen task prompt.",
    }
    manifest = {
        "schema_version": 1,
        "judge_kind": "code",
        "files": {
            name: hashlib.sha256(content.encode()).hexdigest()
            for name, content in members.items()
        },
    }
    manifest_bytes = json.dumps(manifest).encode()
    (directory / "manifest.json").write_bytes(manifest_bytes)
    for name, content in members.items():
        (directory / name).write_text(content)
    return {
        "approval_id": "reviewed-reward",
        "snapshot": {"storage_ref": "/reward-bundle"},
        "manifest_digest": hashlib.sha256(manifest_bytes).hexdigest(),
        "verified_studio_entry": True,
    }
