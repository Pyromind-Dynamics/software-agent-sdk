---
name: frozen-reward-evaluation
description: 已激活的 rubric-RL Project 使用冻结 Reward 执行 Init 基线、逐 checkpoint Studio 推理评测与独立测试。
---

通过 `get_project_reward` 核对冻结版本；Studio 评分使用该版本的唯一 Reward 条目，权重为 1。按 [inference-evaluation](../inference-evaluation/SKILL.md)
保留预测、评分、报告与冻结版本的准备契约。
已授权执行时，`options` 使用本次已校验的 `EvaluationOptions`。
`reward_lookup` 是 `get_project_reward` 返回内容解析后的 JSON，可直接传入 `frozen_reward`，
也可传其中的 `reward_bundle`。SDK 统一转换冻结目录和 manifest 摘要；Agent 不需要手工拼接
`directory`、`manifest_sha256`。已有平面绑定继续兼容，独立测试的 `selection.frozen_reward`
使用同一份返回结果。
`root` 为当前会话终端的起始目录（`Path.cwd()`），`staging`、`run_id` 为本次运行目录和 UUID。独立测试用下文的 `selection`，
其余场景取 `None`。

```python
from pyromind_common.platform.evaluation import stage_evaluation
from pyromind_common.platform.preparation import LocalFiles

staged = stage_evaluation(
    options, files=LocalFiles(root), staging=staging, run_id=run_id,
    runtime_dir=root / ".agents/skills/inference-evaluation/scripts",
    frozen_reward=reward_lookup, selection=selection,
)
print(staged.name, staged.workflow_path.relative_to(root), run_id, staging.storage)
print(staged.replay_declaration_path)
```

将 `staged.workflow_path.relative_to(root)` 和 `staged.name` 传给 `validate_workflow_dsl`。
出现 `artifact_unavailable` 时核对冻结资产与实际图，修复并重新校验；仍不可用时说明具体缺口。
使用校验返回的 `validated_workflow_path`，`workflow_name` 取 `staged.name`。
从 `PYROMIND_PROJECT_EXECUTIONS` 选择当前任务和尝试提供的 `out_ids["evaluation"]` 作为 `out_id`。
记录打印的声明文件路径为 `replay_declaration_path`，后续 terminal 沿用该文件，
先为实际校验图附加绑定再提交，不重新 staging。

```python
import json
from pathlib import Path
from pyromind_sdk import PyroMindAPIClient
from pyromind_common.platform.evaluation import bind_evaluation_replay
from pyromind_common.platform.workflows import submit_workflow

workflow = json.loads(Path(validated_workflow_path).read_text(encoding="utf-8"))
workflow = bind_evaluation_replay(workflow, Path(replay_declaration_path))
with PyroMindAPIClient(max_retries=0) as client:
    task = submit_workflow(client, workflow, out_id=out_id, name=workflow_name)
print(task.task_id, task.status)
```

worker 校验包摘要后调用 `reward.py`。

- Project 绑定了 Prepare 基线且已完成冻结重评时，直接读取 baseline.scoring.output_dir 下的 batch_result.json 和 steps/0/predictions.jsonl。核对逐条样本 ID、预测文件摘要、reward_manifest_sha256 和零新增生成请求，再执行计划中的入口任务。旧 Project 计划内的 Init 基线用 `operation="inference"`。评测配置写 `mode: "agent_rubric"`、模型来源和生成设置，省略 `rubrics`。Dataset Mapping 对应真实的输入和稳定 case ID，可以省略 `reference_field`。推理使用冻结任务提示和输入消息。
- 绑定 Frozen Reward 的项目不使用原生 `run_checkpoint_eval` Watch。按计划保留所有 checkpoint，用 [training-analysis](../training-analysis/SKILL.md) 核验本轮保存的 step 和产物。
- 每个 checkpoint 单独提交一次 Studio `operation="inference"`，即使只保存了一个也要执行。每次用独立的 `run_id` 和 staging，`model_path` 指向该 step，`model_source.type="checkpoint"`，`kind` 取 `full` 或 `lora`。LoRA 同时指定本轮 `base_model`。所有候选使用同一验证集、生成配置和冻结 Reward。
- Train 成功后按 step 核对 Studio 回执、验证集样本和 Reward 摘要，结果收齐后才按验证集指标选模。缺少绑定或结果时修正对应任务，禁止用训练预测、`operation="score"` 或终端算分代替候选评测。已有预测重评分仅用于基线或独立校准。
- 独立测试用 `operation="inference"`，传 `selection_run_id`。从已授权 Project 的版本、
  训练产物和选模报告取得证据，构造 `evaluation_core.ValidationSelection` 作为准备函数的
  `selection`；其 train/validation/test 为 `FrozenDataset(path=..., sha256=...)`，
  model 取选模记录中的实际产物路径，使用 `ValidationCheckpoint(path=..., kind=..., base_model=...)`，
  LoRA 必须保留验证时的基模。selection 的 `frozen_reward` 与准备函数传入的 Reward 快照一致。
- 准备函数校验选定模型、测试来源、与 train/validation 的路径及摘要差异，最终 test 不设
  `generation.limit`。证据冻结为 validation-selection.json，resume 读取原文件，不重新选模。
  这些一致性检查不证明 Project 归属，不以自报 task_id 替代授权证据。
- 交付逐条分数及其聚合，核对评测产物中的 `reward_manifest_sha256` 与 Project 版本一致。缺文件或摘要不一致时报告执行错误。

SDK 客户端设 `max_retries=0`，提交结果未确认时等回调或核对平台，不重复创建。
保存真实 task_id、run_id 和 staging.storage。
