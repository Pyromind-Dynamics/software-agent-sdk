## 已激活项目更换 RL 基线

仅当用户明确要求新 Init，且本轮 Reward 已审核通过时，走以下流程。原预测重评分仍按 rubric-elicitation 操作。不要用 workflow_run、run_checkpoint_eval 或独立 test 替代新 Init。

1. 先调用 sdk_query(operation="iteration_baseline") 读取已批准的 Reward 和预测文件元数据。工具不可用时，在 platform 终端读取 json.loads(os.environ["PYROMIND_ITERATION_BASELINE"])。核对文件时用 local，离线调用暂存函数用 sdk_local。核对 approval_id、frozen_reward、模型、完整验证集和解码参数。沿用已有合规的暂存定义，或用 stage_evaluation 生成 mode=agent_rubric、generation.limit=0 的完整推理，传入绑定的 frozen_reward。使用已合并的模型，内置 VLLMInference 和 evaluate_inference.py 两个节点。每个新 run 使用 public_data/init/runs/<UUID> 独立目录。不要修改旧 Init、复用旧样本清单或改用测试集。
2. validate_workflow_dsl 校验后，在下一次 platform 终端调用重新读取 PYROMIND_ITERATION_BASELINE 绑定。确认 validated_workflow_path 的文件名摘要位于 binding["new_init"]["validated_graphs"]。使用 submit_validated_workflow(client, validated_workflow_path, out_id=binding["new_init"]["out_id"])。不要附带其他任务或额外节点。遇到旧版 SDK 的路由错误，检查当前 SDK 和绑定，禁止手工改环境绕过。
3. 先查运行目录下 iteration-init.json。已有 task_id 就沿用它。若为 unconfirmed，核对 Studio 任务和回调，禁止重复提交。确认创建前被拒绝且没有已提交记录时才可重试。提交后报告任务 ID，等待成功，核对全量 ID、预测及分数。未完成前保持原计划。
4. 只有已授权启动下一轮时，set_iteration_plan 才能传 training_method="rubric_rl"、reward_approval_id、本次 iteration-init.json 内容作为 new_init（run_id、task_id、output_dir 均为字符串），省略 baseline_score 和旧 baseline_run_id。Eval 绑定新验证集。计划提交成功后才切换基线。
