## 已激活 SFT 项目重新执行 Init

本轮以新的 Init 阶段 bench 为入口且未绑定历史阶段结果时，先查 sdk_query(operation="context") 中该任务的 attempt、platform_task_ids 和 project_task_out_id_args。已有平台任务或运行目录已有 iteration-init.json 时先核对原任务，unconfirmed 也禁止重投。

1. 使用本轮批准的基模和原验证集，固定样本 ID、输入映射和提示词。按[实验准备](../../model-evaluation-preparation/SKILL.md)第 4 步用 stage_prediction_init 新建完整预测。要求 Thinking 时传 `generation={"chat_template_kwargs":{"enable_thinking":True},"require_reasoning":True,"limit":0}`，同时保留其他约定的解码参数。使用内置工作流，不要复用自定义推理脚本。
2. validate_workflow_dsl 校验后，在新的 platform 终端从 pyromind_common.platform.workflows 导入 project_task_out_id 和 submit_validated_workflow。用 `out_id=project_task_out_id(**execution["project_task_out_id_args"])` 提交校验回执和 replay_declaration_path，其中 execution 为上一步查询到的当前任务，task_kind 必须为 evaluation。不要使用首次准备的全局地址或 RL 的 new_init。
3. 等待平台成功回调并核验全量预测。有 `handoff_to_main` 时，先交回基线结果和产物路径供 Main 分析。按 Main 的决定继续已批准的计划，或按[复评与迭代](../../model-evaluation-preparation/references/iteration.md)保存修订计划，等待用户确认。

后续托管 checkpoint Eval 沿用 Init 的验证集、输入和生成参数，用同一份评分器对 Init 与 checkpoint 的最终答案打分，推理过程不参与评分。

要求 Thinking 时，先按[Thinking Init 响应解析与修复](thinking-init.md)核对解析器和响应格式。

## 已激活项目更换 RL 基线

仅当用户明确要求新 Init，且本轮 Reward 已审核通过时，走以下流程。复用已有预测见[原 Init 预测重评分](reward-rescoring.md)。不要用 workflow_run、run_checkpoint_eval 或独立 test 替代新 Init。

1. 先调用 sdk_query(operation="iteration_baseline") 读取已批准的 Reward 和预测文件元数据。工具不可用时，在 platform 终端读取 json.loads(os.environ["PYROMIND_ITERATION_BASELINE"])。核对文件时用 local，离线调用暂存函数用 sdk_local。核对 approval_id、frozen_reward、模型、完整验证集和解码参数。沿用已有合规的暂存定义，或用 stage_evaluation 生成 mode=agent_rubric、generation.limit=0 的完整推理，传入绑定的 frozen_reward。使用已合并的模型，内置 VLLMInference 和 evaluate_inference.py 两个节点。每个新 run 使用 public_data/init/runs/<UUID> 独立目录。不要修改旧 Init、复用旧样本清单或改用测试集。
2. validate_workflow_dsl 校验后，在下一次 platform 终端调用重新读取 PYROMIND_ITERATION_BASELINE 绑定。确认 validated_workflow_path 的文件名摘要位于 binding["new_init"]["validated_graphs"]。使用 submit_validated_workflow(client, validated_workflow_path, out_id=binding["new_init"]["out_id"])。不要附带其他任务或额外节点。遇到旧版 SDK 的路由错误，检查当前 SDK 和绑定，禁止手工改环境绕过。
3. 先查运行目录下 iteration-init.json。已有 task_id 就沿用它。若为 unconfirmed，核对 Studio 任务和回调，禁止重复提交。确认创建前被拒绝且没有已提交记录时才可重试。提交后报告任务 ID，等待成功，核对全量 ID、预测及分数。未完成前保持原计划。有 `handoff_to_main` 时，先交回基线结果和产物路径供 Main 分析，待 Main 确定方案并委托后再保存计划。
4. 按用户授权保存下一轮计划时，set_iteration_plan 传 training_method="rubric_rl"、reward_approval_id、本次 iteration-init.json 内容作为 new_init（run_id、task_id、output_dir 均为字符串），省略 baseline_score 和旧 baseline_run_id。Eval 绑定新验证集。计划提交成功后才切换基线。等待用户在界面确认后再启动。

新训练的 Prepare Init 优先按 [实验准备](../../model-evaluation-preparation/SKILL.md) 的「已有标注的 SFT 首次准备」第 3 至 6 步暂存和提交。查找本文件章节先 grep 标题再用返回行号。不同技能的行号不能通用。
