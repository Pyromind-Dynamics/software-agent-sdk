## 复评后的下一轮

起草下一轮前核对 `sdk_query(context).iteration.next_action`。若为 `wait_for_queue`，回传已核实的输入并结束当前轮，让排队的报告先交付。此时不要轮询或调用 `set_iteration_plan`，交付后再核对能否保存。

续接 `rl_after_sft` 时，用登记的 `selected_step`、`selected_model` 和评测 Run 确认起点，沿用原训练划分和固定验证集。独立测试集保持隔离。
已确认的完整确定性奖励可用 `rule_rl`。使用冻结包时，`get_project_reward` 返回当前生效版本。新建或修订包见[逐例复核](reward-review.md)和[版本切换](reward-freeze.md)。

对已有确定性函数的 `rule_rl`，先核验真实预测、已确认的奖励逻辑和训练接口。若无需新建或切换冻结包，直接保存待审计划，保留平台要求的校验与 UI 确认。不要仅为复用同一函数新建 `rubric_rl` 复核卡。
预测型 Init 的 `reference` 键可能存在且值为 null。按 `sdk_query(context).report_reference_field` 从 `row["sample"]` 取真实标签，或按唯一 ID 对齐验证清单。核实覆盖率和标签非空。图片绝对路径直接用，避免拼出 `/workspace/workspace/`。

在同一 Project 内按实际需求规划下一轮。已验证的带标注 JSONL
可由 Train 直接读取时，使用 Train → Eval，将 source_batch 绑定到训练文件资源，
training_data.splits.train 指向同一文件。固定验证集独立绑定，不能作为训练批次。
需要清洗、转换、标注或筛选时使用 Dataset → Train → Eval，按本轮 reader 与 Reward 约定导出；
Train 绑定选定的模型产物，LoRA 同时保留对应基模；Eval 使用同版 Reward、同一评测集
比较本轮起点和 RL 候选。切换冻结版本时用[原 Init 预测重评分](../../inference-evaluation/references/reward-rescoring.md)绑定同版基线。
新轮次使用新的阶段和任务 ID，保留已有计划、任务状态和产物。
已有 Project 的当前工作结束后，用 `set_iteration_plan(plan, entry_task_id)` 保存下一轮计划，
展示本轮数据和参数变化，结束回合等待用户在 UI 确认。确认前不提交新任务；确认后 Runtime
切换执行上下文，保留旧计划和结果。版本记录中的 new_iteration 不会创建执行任务。
计划记录切换依据、模型来源、奖励版本和本轮停止条件，沿用范围内的训练授权。
SFT 下一轮要求重新跑基线时，新增启用的 init 阶段和 bench 任务，将 entry_task_id 指向它，绑定本轮基模和原验证集，留空该阶段的 stage_executions。确认后按[已激活 SFT 项目重新执行 Init](../../inference-evaluation/references/iteration-baseline.md#已激活-sft-项目重新执行-init)提交。复用旧基线时直接从后续任务开始，或在 stage_executions 中明确绑定原 Init。
本轮范围内的算法、参数和检查按实际证据调整，继续[当前任务](../../workflow-execution/SKILL.md)。`iteration.can_revise` 仅指计划修订资格。
变更授权范围或单独审核的绑定时，按 `sdk_query(context).iteration` 核对修订条件。用 `set_iteration_plan(revise_current_round=true)` 提交剩余完整计划，使用新任务 ID 和已核验资源，等待界面确认。
SFT 提交前发现绑定的训练文件与目标不符时，用 record_plan_task 标为 blocked，next_action 传入含 status=check_failed、reason 和 evidence 的对象，写清实际差异。
当 sdk_query(context).iteration.next_action 为 verify_training_data_revision 时，绑定核验通过的新训练文件，保留原 Init 和验证集，按同轮修订保存待确认计划。查重未通过时先核对原回执。没有平台任务时无需用户取消训练。
核对 GRPO 参数时，优先同轮读取 knowledge/nodes/GRPOTrainingExtraConfigBuilderNode/GRPOTrainingExtraConfigBuilderNode.md 和 knowledge/nodes/ModelTrainGRPONode/ModelTrainGRPONode.md。前者约束 max_steps、num_generations 和生成长度，后者定义训练输入。已有有效节点说明时复用，缺失时用 sdk_query 的 get_node_info 查实际节点名。
GRPO 按 epoch 训练时，先按训练资源规范核对每次更新的 prompt 数与尾批。若尾批非空，不能仅按向上取整设置 max_steps；优先在计划确认前选择能整除训练集的批量，并核实末步保存。
冻结 GRPO 的 Train 在 `training_data.splits` 声明训练 reader 实际读取的文件，并填写实际字段和 collator。
仅 Watch 评测读取验证集时，`splits` 只写 `train`，保留 Train 的 `training_validation` 输入和选模对同一固定验证集的引用。训练 reader 也读取验证集时再加 `val`。
仅在用户要求分组隔离时填写 `group_fields`，只用标量业务字段，不填图片列表。仅验证时报告依赖验证结果，省去独立测试及其依赖。
