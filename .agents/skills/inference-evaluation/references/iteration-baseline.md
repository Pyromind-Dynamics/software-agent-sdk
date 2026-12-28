## 实验阶段基模复评

在授权范围内核对模型、输入、任务指令和生成参数。只改评分口径且原预测可比时，按 [冻结和计划](../../rubric-elicitation/SKILL.md#冻结和计划) 用新批准的 Reward 重评分。需要新预测时采用全量验证集，保持测试集隔离，保留原 Init。

- 新 Init 按 [Eval 报告展示约定](checkpoint-report.md) 优先复用已有布局。使用 `stage_evaluation`，`generation.limit=0`，独立目录 `public_data/init/runs/<UUID>`，仅用内置 VLLMInference 和 evaluate_inference.py。普通 SFT 或 rule_rl 可用 `stage_prediction_init` 暂存 `mode=baseline_predictions`，填写 task_prompt，由 SDK 计算 baseline_dataset_sha256，交回预测供主 Agent 按约定指标评估。冻结评分使用 `mode=agent_rubric` 和 `sdk_query(operation="iteration_baseline")` 返回的已批准 frozen_reward。
- `validate_workflow_dsl` 后在新的 platform 终端读取 `json.loads(os.environ["PYROMIND_ITERATION_BASELINE"])["new_init"]`。核对工作流摘要在 prediction_graphs（预测）或 validated_graphs（冻结评分）内，调用 `submit_validated_workflow(client, validated_workflow_path, out_id=route["out_id"])`，其中 route 为上述 new_init 对象。检查 iteration-init.json，已受理或状态不明先核对原回执，避免重投。
- 成功后把全量预测、评分依据及差异交主 Agent 分析。提交修订时 `set_iteration_plan` 的 new_init 使用 iteration-init.json 中的 run_id、task_id、output_dir，省略 baseline_score 和旧 baseline_run_id。冻结评分同时提供 reward_approval_id。计划经界面确认后新基线才生效。
