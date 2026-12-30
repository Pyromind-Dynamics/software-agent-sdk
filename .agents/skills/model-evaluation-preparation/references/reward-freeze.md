# Reward 候选文件与计划绑定

## 候选目录

复核工具的 `candidate_directory` 相对于 `public_data/rubric_work/`。例如候选位于 `public_data/rubric_work/v2/` 时传 `v2`。`judge_kind` 取 `code`、`llm` 或 `hybrid`。`requirements` 只写运行依赖和配置项名称，凭据、地址和配置值留在运行环境。

候选单文件上限 64 KiB。平台按下表读取，临时脚本和额外标签文件不会随包发布。

| 文件 | 平台约定 |
| --- | --- |
| `task_prompt.md` | Init 任务指令原文。Prepare 用已核验回执的 `task_prompt`，项目迭代用 `sdk_query(operation="iteration_baseline")` 的 `task_prompt`。保留原始换行 |
| `rubric.json` | `items` 含 1–24 项，每项有 `criterion`、稳定且唯一的 `id`、正数 `weight` 和可选 `hard_constraint`。`aggregation` 描述实际聚合和门槛。卡片可展示 `expected_output`（最多 1000 字）和 `rationale`（最多 2000 字） |
| `reward.py` | 顶层定义 `parse_record`、`score_case` 和 `studio_reward`，见[评分回调](../../inference-evaluation/references/reward-interface.md) |
| `calibration.json` | `llm` 和 `hybrid` 使用的 JSON 数组。视觉模型配置见[视觉 Judge](../../inference-evaluation/references/visual-judge.md) |
| `calibration_review.json` | 可省略。平台从已核验批次生成。自行提供时，数组每项的 `case_id`、`score`、`summary`、`predictions_sha256` 与本批逐条对应 |

[逐例复核](reward-review.md)通过并由用户明确批准冻结后，保留回执中的 `approval_id` 和 `frozen_reward`（`directory`、`manifest_sha256`）。平台生成清单和 Studio 入口。Train 与 Eval 使用绑定版本，草稿目录的后续修改不影响快照。

## 计划字段

- Prepare 的 `set_preparation_plan` 使用 `training_method="rubric_rl"` 时默认绑定本会话已批准版本。首次 SFT 也要用冻结包做选模时，传 `training_method="sft"` 和显式 `reward_approval_id`。先核对同版基线分数。
- 已激活项目沿用当前冻结版本时省略 `baseline_score`。切换新版本时，`set_iteration_plan` 传 `training_method="rubric_rl"`、`reward_approval_id` 和[原 Init 重评分回执](../../inference-evaluation/references/reward-rescoring.md)。明确要求重新推理基线时改用[新 Init 回执](../../inference-evaluation/references/iteration-baseline.md#已激活项目更换-rl-基线)。
- 切换前 `get_project_reward` 显示当前生效版本，待切换版本以本轮批准回执为准。已批准且同版重评分成功时可复用回执。同轮修复计划见[迭代](iteration.md)。冻结批准与计划启动确认分别生效。
