from contextvars import ContextVar
from dataclasses import dataclass
from typing import Literal, Protocol


@dataclass(frozen=True, slots=True)
class CheckpointPreparationFailure:
    category: Literal["checkpoint_save", "model_preparation"]
    error: str


@dataclass(frozen=True, slots=True)
class CheckpointSummaryClaim:
    input_key: str
    generation: str
    budget_until: float
    draft_reserved: bool = False


def legacy_summary_parse_failure(summary: dict) -> bool:
    """Only pre-fence-parser failures with a known input can be replayed."""
    return (
        summary.get("error") == "invalid_response"
        and "summary_parser" not in summary
        and bool(summary.get("summary_input_key"))
        and bool(summary.get("attempt_ids"))
    )


# asyncio.to_thread propagates this generation to receipt callbacks.
current_eval_claim: ContextVar[tuple[str, str] | None] = ContextVar(
    "current_eval_claim", default=None
)


class CheckpointEvaluationStore(Protocol):
    def claim_attempt(self, key: str, receipt: dict | None) -> str | None: ...
    def release_attempt(self, key: str, generation: str) -> None: ...

    def mark_progress(
        self,
        watch: dict,
        phase: str,
        step: int | None,
        *,
        status: str,
        reason: str | None = None,
        attempt: int = 1,
    ) -> bool: ...

    def progress(
        self, owner: str, conversation: str, project: str, route: str
    ) -> list[dict]: ...

    def register(
        self,
        preparation_failure: CheckpointPreparationFailure | None = None,
        /,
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
        recovered_model: str | None = None,
        terminal_observation: dict | None = None,
    ) -> tuple[str, str]: ...

    def trainer_observation(
        self, owner: str, conversation: str, project: str, route: str, training_run: str
    ) -> dict | None: ...

    def terminal_receipt(self, key: str) -> dict | None: ...
    def has_managed_success_event(self, key: str) -> bool: ...
    def record(self, key: str, receipt: dict) -> None: ...

    def attempts(
        self, owner: str, conversation: str, project: str, route: str
    ) -> list[dict]: ...

    def checkpoint_overview(
        self, owner: str, conversation: str, project: str, route: str
    ) -> tuple[int, list[dict]]: ...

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

    def inherit_watch_samples(
        self, watch: dict, sample_data: str, layout: str
    ) -> bool: ...

    def watches(
        self, owner: str, route: str, *, conversation: str | None = None
    ) -> list[dict]: ...
    def remember_watch_steps(self, watch: dict, steps: set[int]) -> set[int]: ...
    def summary(self, watch: dict) -> dict | None: ...
    def record_summary(self, watch: dict, result: dict) -> None: ...

    def reserve_summary_draft(self, watch: dict, input_key: str) -> bool: ...

    def cancel_unstarted_draft(self, watch: dict, input_key: str) -> None: ...

    def defer_summary_draft(
        self, watch: dict, input_key: str, not_before: float
    ) -> None: ...

    def claim_summary(
        self, watch: dict, input_key: str, observed_at_ns: int
    ) -> CheckpointSummaryClaim | None: ...

    def reserve_summary_attempt(
        self, watch: dict, claim: CheckpointSummaryClaim, model_deadline_ms: int
    ) -> int | None: ...

    def defer_summary_retry(
        self, watch: dict, claim: CheckpointSummaryClaim, not_before: float
    ) -> bool: ...

    def finish_summary(
        self, watch: dict, claim: CheckpointSummaryClaim, result: dict
    ) -> bool: ...
