import json
from collections.abc import Callable
from dataclasses import dataclass

from pyromind_common.platform.checkpoint_graph import CheckpointProducer
from pyromind_common.platform.evaluation_jobs import CheckpointEvalRequest
from pyromind_common.platform.paths import to_storage_api_path
from pyromind_runtime.application.checkpoint_ready import (
    CheckpointMergeFailed,
    CheckpointReady,
    checkpoint_steps,
    complete_model,
    refresh_watch,
)
from pyromind_runtime.ports.checkpoint_evaluations import CheckpointEvaluationStore
from pyromind_runtime.ports.storage import (
    EvaluationStorage,
    EvaluationStorageMissingError,
)


@dataclass(frozen=True)
class CheckpointEvaluationProgress:
    rows: list[dict]
    steps: set[int]
    training_terminal: bool
    pending_steps: set[int]

    @property
    def settled(self) -> bool:
        return (
            self.training_terminal
            and not self.pending_steps
            and bool(self.steps)
            and {row["step"] for row in self.rows} == self.steps
            and all(row["status"] in {"completed", "failed"} for row in self.rows)
        )


class CheckpointEvaluationCoordinator:
    def __init__(
        self,
        ledger: CheckpointEvaluationStore,
        watch: dict,
        storage: EvaluationStorage,
    ) -> None:
        self.ledger = ledger
        self.watch = watch
        self.storage = storage

    def rows(self) -> list[dict]:
        latest = {}
        for row in self.ledger.attempts(
            self.watch["owner"],
            self.watch["conversation"],
            self.watch["project"],
            self.watch["route"],
        ):
            if (
                row["training_run"] != self.watch["training_run"]
                or row["node"] != self.watch["config"]["node_id"]
                or row["kind"] != "checkpoint"
            ):
                continue
            previous = latest.get(row["step"])
            if previous is None or previous["attempt"] < row["attempt"]:
                latest[row["step"]] = row
        return [latest[step] for step in sorted(latest)]

    def advance(
        self,
        *,
        producer: CheckpointProducer,
        training_terminal: bool,
        attempts: dict[str, str],
        save_attempts: Callable[[dict[str, str]], None],
        evaluate: Callable[[dict], dict],
        prepare_adapter: Callable[[str, int, int], str | None] | None = None,
        steps: set[int] | None = None,
    ) -> CheckpointEvaluationProgress:
        retryable = {row["id"] for row in self.rows() if row["status"] == "failed"}
        pending: set[int] = set()
        if steps is None:
            try:
                steps = checkpoint_steps(self.storage, self.watch["directory"])
            except EvaluationStorageMissingError:
                steps = set()
        seen = self.ledger.remember_watch_steps(self.watch, steps)
        existing = {row["step"] for row in self.rows()}
        merging: set[int] = set()

        def prepare(checkpoint: str, step: int) -> str | None:
            assert prepare_adapter is not None
            model = prepare_adapter(checkpoint, step, 1)
            if model is None:
                merging.add(step)
            return model

        invalid = refresh_watch(
            self.ledger,
            self.watch,
            self.storage,
            producer=producer,
            prepare_adapter=prepare if prepare_adapter else None,
            steps=steps - existing,
        )
        if training_terminal:
            registered = {row["step"] for row in self.rows()}
            for step in sorted(seen - registered - merging):
                row = self._register(step, attempt=1)
                self.ledger.record(
                    row["id"],
                    {
                        "phase": "failed",
                        "failure_category": "checkpoint_save",
                        "error": "Saved checkpoint disappeared before Eval"
                        if step not in steps
                        else "Invalid checkpoint save evidence"
                        if f"checkpoint-{step}" in invalid
                        else "Train finished before checkpoint save was complete",
                    },
                )
        for row in self.rows():
            step = str(row["step"])
            if step not in attempts:
                if row["id"] in retryable:
                    model = row["config"]["model_path"]
                    failure_category = row["receipt"].get(
                        "failure_category", "model_preparation"
                    )
                    error = None
                    if row["receipt"].get("failure_category") == "checkpoint_save":
                        try:
                            directory = to_storage_api_path(row["checkpoint"])
                            state = json.loads(
                                self.storage.read(f"{directory}/trainer_state.json")
                            )
                            if (
                                not isinstance(state, dict)
                                or type(state.get("global_step")) is not int
                                or state["global_step"] != row["step"]
                                or producer.kind == "full"
                                and not complete_model(self.storage, directory)
                            ):
                                raise ValueError("Checkpoint save is still incomplete")
                            if "checkpoint-ready.json" in self.storage.list(directory):
                                ready = CheckpointReady.model_validate_json(
                                    self.storage.read(
                                        f"{directory}/checkpoint-ready.json"
                                    )
                                )
                                if (
                                    ready.training_run,
                                    ready.training_node,
                                    ready.step,
                                    ready.checkpoint,
                                ) != (
                                    self.watch["training_run"],
                                    self.watch["training_node"],
                                    row["step"],
                                    row["checkpoint"],
                                ) or (
                                    producer.kind == "full"
                                    and ready.model_path != ready.checkpoint
                                    or producer.kind == "lora"
                                    and ready.base_model != producer.base_model
                                ):
                                    raise ValueError("Checkpoint save identity differs")
                        except (ValueError, EvaluationStorageMissingError) as exc:
                            error = str(exc)
                    if (
                        not error
                        and producer.kind == "lora"
                        and model == row["checkpoint"]
                    ):
                        if prepare_adapter is None:
                            pending.add(row["step"])
                            continue
                        try:
                            model = prepare_adapter(
                                row["checkpoint"], row["step"], row["attempt"] + 1
                            )
                        except CheckpointMergeFailed as exc:
                            model, error = row["checkpoint"], str(exc)
                        if model is None:
                            pending.add(row["step"])
                            continue
                    row = self._register(
                        row["step"], attempt=row["attempt"] + 1, model=model
                    )
                    if error:
                        self.ledger.record(
                            row["id"],
                            {
                                "phase": "failed",
                                "error": error,
                                "failure_category": failure_category,
                            },
                        )
                        row = next(
                            item for item in self.rows() if item["id"] == row["id"]
                        )
                attempts[step] = row["id"]
                save_attempts(dict(attempts))
            if row["status"] not in {"completed", "failed"}:
                self.ledger.record(row["id"], evaluate(row))
        return CheckpointEvaluationProgress(
            self.rows(), seen, training_terminal, pending
        )

    def _register(self, step: int, *, attempt: int, model: str | None = None) -> dict:
        checkpoint = f"{self.watch['directory'].rstrip('/')}/checkpoint-{step}"
        config = CheckpointEvalRequest.model_validate(
            {
                **{k: v for k, v in self.watch["config"].items() if k != "managed"},
                "checkpoint": checkpoint,
                "model_path": model or checkpoint,
                "step": step,
                "kind": "checkpoint",
                "attempt": attempt,
            }
        )
        identity, _ = self.ledger.register(
            owner=self.watch["owner"],
            conversation=self.watch["conversation"],
            project=self.watch["project"],
            route=self.watch["route"],
            training_run=self.watch["training_run"],
            node=config.node_id,
            checkpoint=checkpoint,
            step=step,
            kind="checkpoint",
            attempt=attempt,
            config=config.model_dump(exclude={"operation", "expected_cluster"}),
        )
        return next(row for row in self.rows() if row["id"] == identity)

    def cancel(self, stop: Callable[[dict], bool]) -> bool:
        confirmed = True
        for row in self.rows():
            if row["status"] in {"completed", "failed"}:
                continue
            if not stop(row):
                confirmed = False
                continue
            self.ledger.record(
                row["id"],
                {
                    **row["receipt"],
                    "phase": "failed",
                    "canceled": True,
                    "error": "Checkpoint evaluation was canceled.",
                },
            )
        return confirmed
