## 复评后的下一轮

每轮 Eval 后，根据选定模型的逐项表现、可用监督或奖励、剩余预算和目标重新选择路线。
SFT 冷启动后，模型已能产生有意义的候选且剩余质量差异可评分时，可转入 GRPO；
仍缺基础能力时继续 SFT，达到目标或停止条件时结束。用户要求先 SFT 再 RL 时，保留完整目标。若奖励依赖 SFT 选模结果，首轮可执行任务只列 SFT 和同一 Eval 阶段的选模，后续 RL 写入 plan.next_steps，待选模和奖励审核完成后在同一项目提交下一轮。不要把尚缺输入的 RL 任务放入首轮，也不要在 Train 阶段放选模任务。

进入 RL 时读取 [rubric-elicitation](../../rubric-elicitation/SKILL.md)。复用适用的已确认奖励，
或使用本轮选定模型的真实预测完成定义、逐例复核和冻结。记录来源模型、checkpoint、
评测 run、预测摘要和样本用途；已有合适的校准预测直接复用，缺失部分才补推理。
独立测试集保持测试用途。

奖励就绪后，在同一 Project 内按实际需求规划下一轮。已验证的带标注 JSONL
可由 Train 直接读取时，使用 Train → Eval，将 source_batch 绑定到训练文件资源，
training_data.splits.train 指向同一文件。固定验证集独立绑定，不能作为训练批次。
需要清洗、转换、标注或筛选时使用 Dataset → Train → Eval，按本轮 reader 与 Reward 约定导出；
Train 绑定选定的模型产物，LoRA 同时保留对应基模；Eval 使用同版 Reward、同一评测集
比较本轮起点和 RL 候选。奖励变化时按 [Reward 复核与基模重评](../../rubric-elicitation/SKILL.md#冻结和计划) 绑定新版本和对应基线。
新轮次使用新的阶段和任务 ID，保留已有计划、任务状态和产物；技术修复递增原任务 attempt。
已有 Project 的当前工作结束后，用 `set_iteration_plan(plan, entry_task_id)` 保存下一轮计划，
展示本轮数据和参数变化，结束回合等待用户在 UI 确认。确认前不提交新任务；确认后 Runtime
切换执行上下文，保留旧计划和结果。版本记录中的 new_iteration 不会创建执行任务。
计划记录切换依据、模型来源、奖励版本和本轮停止条件，沿用范围内的训练授权。
同轮更换数据、训练配置或验收范围时，用 `set_iteration_plan(revise_current_round=true)`
提交剩余完整计划，使用新任务 ID 和已核验资源，保留历史并等待界面确认。台账备注不能更改审批。
SFT 提交前发现绑定的训练文件与目标不符时，用 record_plan_task 标为 blocked，next_action 传入含 status=check_failed、reason 和 evidence 的对象，写清实际差异。
当 sdk_query(context).iteration.next_action 为 verify_training_data_revision 时，绑定核验通过的新训练文件，保留原 Init 和验证集，按同轮修订保存待确认计划。查重未通过时先核对原回执。没有平台任务时无需用户取消训练。
冻结 GRPO 的 Train 在 `training_data.splits` 声明训练 reader 实际读取的文件，并填写实际字段和 collator。
仅 Watch 评测读取验证集时，`splits` 只写 `train`，保留 Train 的 `training_validation` 输入和选模对同一固定验证集的引用。训练 reader 也读取验证集时再加 `val`。
需要分组隔离时填写 `group_fields`，只用标量业务字段，不填图片列表。仅验证时报告依赖验证结果，省去独立测试及其依赖。
