## 实验阶段基模复评

### 已确认的 SFT 计划内重跑 Init

当 `sdk_query(operation="context")` 返回的当前 bench 任务有 `requires_fresh_init=true` 时，按该任务的 attempt 执行。先核对 platform_task_ids 和运行目录的 iteration-init.json。已有平台任务或回执为 unconfirmed 时先核对原任务，避免重投。

1. 按[平台查询和首次 Init](../../model-evaluation-preparation/SKILL.md#平台查询和首次-init)用 stage_prediction_init 为本轮批准的基模暂存全量预测，沿用固定验证集、样本 ID、输入映射和提示词。要求 Thinking 时在约定的生成参数中加入 `"chat_template_kwargs":{"enable_thinking":True},"require_reasoning":True,"limit":0`。每条响应必须有非空 reasoning 或 reasoning_content 和独立最终答案。
2. 用 validate_workflow_dsl 校验内置工作流，在新的 platform 终端调用 `submit_validated_workflow(client, validated_workflow_path, out_id=project_task_out_id(**execution["project_task_out_id_args"]), replay_declaration_path=replay_declaration_path)`。execution 为当前任务，task_kind 必须是 evaluation。本轮已确认，无需再传 new_init。
3. 等待平台回调及全量预测核验后启动训练。托管 checkpoint Eval 沿用 Init 的验证集、输入和生成参数，以同一评分器复核两者的最终答案，推理过程不参与打分。

### 提交下一轮计划前复评

在授权范围内核对模型、输入、任务指令和生成参数。只改评分口径且原预测可比时，按 [冻结和计划](../../rubric-elicitation/SKILL.md#冻结和计划) 用新批准的 Reward 重评分。需要新预测时采用全量验证集，保持测试集隔离，保留原 Init。

- 新 Init 按 [Eval 报告展示约定](checkpoint-report.md) 优先复用已有布局。使用 `stage_evaluation`，`generation.limit=0`，独立目录 `public_data/init/runs/<UUID>`，仅用内置 VLLMInference 和 evaluate_inference.py。普通 SFT 或 rule_rl 可用 `stage_prediction_init` 暂存 `mode=baseline_predictions`，填写 task_prompt，由 SDK 计算 baseline_dataset_sha256，交回预测供主 Agent 按约定指标评估。冻结评分使用 `mode=agent_rubric` 和 `sdk_query(operation="iteration_baseline")` 返回的已批准 frozen_reward。
- `validate_workflow_dsl` 后在新的 platform 终端读取 `json.loads(os.environ["PYROMIND_ITERATION_BASELINE"])["new_init"]`。核对工作流摘要在 prediction_graphs（预测）或 validated_graphs（冻结评分）内，调用 `submit_validated_workflow(client, validated_workflow_path, out_id=route["out_id"])`，其中 route 为上述 new_init 对象。检查 iteration-init.json，已受理或状态不明先核对原回执，避免重投。
- 成功后把全量预测、评分依据及差异交主 Agent 分析。提交修订时 `set_iteration_plan` 的 new_init 使用 iteration-init.json 中的 run_id、task_id、output_dir，省略 baseline_score 和旧 baseline_run_id。冻结评分同时提供 reward_approval_id。计划经界面确认后新基线才生效。
