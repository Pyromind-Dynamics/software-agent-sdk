---
name: frozen-reward-evaluation
description: 已激活的 rubric-RL Project 使用冻结 Reward 对比基模与逐 checkpoint 平台 Eval 结果，保留已批准的历史 Studio 计划。
---

## 托管选模

新计划和新一轮训练按 [EchoMind 平台评测](../inference-evaluation/SKILL.md#echomind-平台评测) 执行。
通过 `get_project_reward` 核对批准版本。Prepare 已完成基线重评时，读取 `baseline.scoring.output_dir` 下的
`batch_result.json` 和 `steps/0/predictions.jsonl`，核对样本 ID、预测摘要、`reward_manifest_sha256` 与原始基模预测，直接复用已验证的分数。

1. 每次提交 Train 前调用 `run_checkpoint_eval(operation="watch")`，确认 `managed=true`。
   选模任务为带 `checkpoint_source` 的 `analysis`，`sample_data` 绑定基模 Init 与 Train 的 `training_validation` 共用的固定数据集。
   Watch 自动绑定批准的 Reward 目录与清单摘要。保留固定的 recipe 和 rubric，不手工传入评分脚本或 `frozen_reward`。
2. Runtime 为每个保存的 checkpoint 独立发起平台推理与评分，所有结果归入同一个选模任务。
   训练成功后按 [training-analysis](../training-analysis/SKILL.md) 核对全部 step、样本和 Reward 版本，收齐有效结果后使用平台选出的模型及报告。
   用户要求重提失败评测时，核对失败回执后调用 `run_checkpoint_eval(operation="retry_failed", training_run="<原训练 Run>")`。限定单步时另传 `step`。沿用原 Watch，不重建输入、不手填 attempt。入队后按返回的 attempt_id 查询实际提交结果。
   缺评或状态不明时先查原回执，禁止改走 SDK 手动提交候选、使用训练预测、CPU 评分或终端选模。
3. 默认到验证集选模与基模对比为止。仅已批准计划明确要求独立测试时，用 `selected_model` 与单独测试集调用
   `run_checkpoint_eval(operation="submit", kind="test")`，测试分数不参与选模。

## 历史 Studio 计划

以下步骤只用于已批准、以 `model_eval` 或 `checkpoint_eval` 直接消费 Train 模型与验证集的历史 Frozen Reward 计划。
保留原任务、尝试和已有 Studio 回执。Studio 评分使用已批准版本的唯一 Reward 条目，权重为 1。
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
出现 `artifact_unavailable` 时核对冻结资产与 DSL，修复并重新校验；仍不可用时说明具体缺口。
使用校验返回的 `validated_workflow_path`。
从 `PYROMIND_PROJECT_EXECUTIONS` 选择当前任务和尝试提供的 `out_ids["evaluation"]` 作为 `out_id`。
记录打印的声明文件路径为 `replay_declaration_path`，后续 terminal 沿用该文件，
交给提交函数自动绑定，无需重新 staging。

```python
from pyromind_sdk import PyroMindAPIClient
from pyromind_common.platform.workflows import submit_validated_workflow

with PyroMindAPIClient(max_retries=0) as client:
    task = submit_validated_workflow(
        client, validated_workflow_path, out_id=out_id,
        replay_declaration_path=replay_declaration_path,
    )
print(task.task_id, task.status)
```

worker 校验包摘要后调用 `reward.py`。

- 已完成冻结重评的 Prepare 基线按上文复用。旧 Project 计划内未完成的 Init 基线用 `operation="inference"`。评测配置写 `mode: "agent_rubric"`、模型来源和生成设置，省略 `rubrics`。Dataset Mapping 对应真实的输入和稳定 case ID，可以省略 `reference_field`。推理使用冻结任务提示和输入消息。
- 训练导出作为评测输入时，映射真实标签列 `reference_field`，核查评分器能解析样例。任务指令只出现一次，标签只进评分。按已确认范围完成验证，未授权独立测试时交付验证报告。
- 按计划保留所有 checkpoint，用 [training-analysis](../training-analysis/SKILL.md) 核验本轮保存的 step 和产物。
- 每个 checkpoint 单独提交一次 Studio `operation="inference"`，即使只保存了一个也要执行。每次用独立的 `run_id` 和 staging，`model_path` 指向该 step，`model_source.type="checkpoint"`，`kind` 取 `full` 或 `lora`。LoRA 同时指定本轮 `base_model`。所有候选使用同一验证集、生成配置和冻结 Reward。
- Train 成功后按 step 核对 Studio 回执、验证集样本和 Reward 摘要，结果收齐后才按验证集指标选模。缺少绑定或结果时修正对应任务，禁止用训练预测、`operation="score"` 或终端算分代替候选评测。已有预测重评分仅用于基线或独立校准。
- 将所有候选的评测绑定到同一选模任务、同一 attempt。收齐结果后更新 `public_data/workflowPLAN.json`，用 `platform_task_id` 指向胜出模型的评测任务，在 `verified_outputs` 里按计划的模型输出名（如 `selected_model`）填写该 checkpoint 路径，`evidence_paths` 列出各候选的指标、预测和选模依据，最后将 `business_status` 设为 `completed`。阶段报告 Agent 负责生成和登记选模报告。Main Agent 不填写报告输出或调用 `product_versions` 登记报告。等待选模报告就绪后再做独立测试。
- 历史计划中已批准的独立测试用 `operation="inference"`，传 `selection_run_id`。从已授权 Project 的版本、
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
