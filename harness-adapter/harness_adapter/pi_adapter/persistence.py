from pathlib import Path

from harness_adapter.session_files import (
    SavedToolOutput as SavedToolOutput,
    SessionFiles,
    _atomic_json as _atomic_json,
    _load_object as _load_object,
)


class PiSessionFiles(SessionFiles):
    def __init__(self, conversation_dir: Path) -> None:
        super().__init__(conversation_dir, namespace="pi")
