"""Resolve a one-pass acceptance run from the connected Studio trainer."""

import math
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from pyromind_common.platform.checkpoint_graph import CHECKPOINT_TRAINER_TYPES


TrainingStrategy = Literal["published", "quick"]


class TrainingPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    training_strategy: TrainingStrategy
    algorithm: str
    sample_count: int = Field(gt=0)
    steps: int | None = Field(gt=0)
    save_steps: int | None = Field(gt=0)
    checkpoints: int | None = Field(gt=0)
    filtered: bool = False


def _positive(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"无法确认 {name}，请检查训练配置或选择完整复现。")
    return value


@dataclass(frozen=True)
class TrainingRecipe:
    algorithm: str
    training: dict[str, Any]
    grpo: dict[str, Any] | None
    samples_per_step: int
    sample_limit: int

    @classmethod
    def from_workflow(cls, workflow: dict[str, Any]) -> "TrainingRecipe":
        nodes = {str(n["id"]): n["data"] for n in workflow.get("nodes", [])}
        trainers = [
            k for k, v in nodes.items() if v.get("nodeType") in CHECKPOINT_TRAINER_TYPES
        ]
        if len(trainers) != 1:
            raise ValueError("快速验收需要唯一的标准训练节点，请选择完整复现。")
        trainer = trainers[0]
        edges = workflow.get("edges", [])

        def builder(target: str, port: str, kind: str) -> str:
            sources = [
                str(e["source"])
                for e in edges
                if str(e["target"]) == target and e["targetHandle"] == port
            ]
            if len(sources) != 1 or nodes.get(sources[0], {}).get("nodeType") != kind:
                raise ValueError(f"无法确认 {port} 连接，请选择完整复现。")
            return sources[0]

        def config(key: str, *fields: str) -> dict[str, Any]:
            if any(
                str(e["target"]) == key and e["targetHandle"] in fields for e in edges
            ):
                raise ValueError("训练参数由上游动态提供，请选择完整复现。")
            values = nodes[key].get("config")
            if not isinstance(values, dict):
                raise ValueError("缺少训练配置，请选择完整复现。")
            return values

        algorithm = (
            nodes[trainer]["nodeType"].removeprefix("ModelTrain").removesuffix("Node")
        )
        training = config(
            builder(trainer, "training_config", "TrainingConfigBuilderNode"),
            "batch_size",
            "grad_accum",
            "num_epochs",
            "save_steps",
        )
        batch = (
            _positive(config(trainer, "gpu_count").get("gpu_count"), "gpu_count")
            * _positive(training.get("batch_size"), "batch_size")
            * _positive(training.get("grad_accum"), "grad_accum")
        )
        grpo = None
        if algorithm == "GRPO":
            grpo = config(
                builder(
                    trainer, "grpo_extra_config", "GRPOTrainingExtraConfigBuilderNode"
                ),
                "num_generations",
                "max_steps",
            )
            if any(
                grpo.get(k) is not None
                for k in (
                    "generation_batch_size",
                    "steps_per_generation",
                    "num_iterations",
                )
            ):
                raise ValueError("自定义 GRPO 采样周期需要完整复现。")
            generations = _positive(grpo.get("num_generations", 8), "num_generations")
            if batch % generations:
                raise ValueError("GRPO 生成批量必须能被 num_generations 整除。")
            batch //= generations
        dataset = builder(trainer, "dataset_config", "DatasetConfigBuilderNode")
        limit = 0
        if any(
            str(e["target"]) == dataset and e["targetHandle"] == "dataset_extra_config"
            for e in edges
        ):
            extra = builder(
                dataset, "dataset_extra_config", "DatasetExtraConfigBuilderNode"
            )
            limit = config(extra, "train_max_samples").get("train_max_samples", 0)
            if limit:
                limit = _positive(limit, "train_max_samples")
        return cls(algorithm, training, grpo, batch, limit)

    def plan(
        self, count: int, strategy: TrainingStrategy, *, filtered: bool
    ) -> TrainingPlan:
        count = _positive(count, "训练记录数")
        if self.sample_limit:
            count = min(count, self.sample_limit)
        steps = math.ceil(count / self.samples_per_step)
        if self.grpo is not None:
            maximum = self.grpo.get("max_steps", 200)
            if maximum not in (0, -1):
                maximum = _positive(maximum, "max_steps")
                steps = min(steps, maximum) if strategy == "quick" else maximum
        elif strategy == "published":
            steps = math.ceil(steps * self.training.get("num_epochs", 1))
        save = steps if strategy == "quick" else self.training.get("save_steps")
        return TrainingPlan(
            training_strategy=strategy,
            algorithm=self.algorithm,
            sample_count=count,
            steps=steps,
            save_steps=save,
            checkpoints=math.ceil(steps / save) if save else None,
            filtered=filtered,
        )

    def apply(self, plan: TrainingPlan) -> None:
        if (
            plan.training_strategy != "quick"
            or self.plan(plan.sample_count, "quick", filtered=plan.filtered) != plan
        ):
            raise ValueError("快速验收训练参数与本轮快照不一致。")
        self.training.update(num_epochs=1.0, save_steps=plan.save_steps)
        if self.grpo is not None:
            self.grpo["max_steps"] = plan.steps
