from typing import Protocol


class CheckpointEvaluationStore(Protocol):
    def register(
        self,
        *,
        owner: str,
        conversation: str,
        project: str,
        route: str,
        training_run: str,
        node: str,
        checkpoint: str,
        step: int | None,
        kind: str,
        attempt: int,
        config: dict,
    ) -> tuple[str, str]: ...

    def terminal_receipt(self, key: str) -> dict | None: ...
    def record(self, key: str, receipt: dict) -> None: ...

    def attempts(
        self, owner: str, conversation: str, project: str, route: str
    ) -> list[dict]: ...

    def has_active_attempts(
        self, owner: str, conversation: str, route: str
    ) -> bool: ...

    def watch(
        self,
        owner: str,
        conversation: str,
        project: str,
        route: str,
        training_run: str,
        training_node: str,
        directory: str,
        config: dict,
    ) -> None: ...

    def watches(
        self, owner: str, route: str, *, conversation: str | None = None
    ) -> list[dict]: ...
    def remember_watch_steps(self, watch: dict, steps: set[int]) -> set[int]: ...
    def summary(self, watch: dict) -> dict | None: ...
    def record_summary(self, watch: dict, result: dict) -> None: ...
