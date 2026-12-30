---
name: inference-evaluation
description: 模型效果评测的统一入口，包括 EchoMind 逐 checkpoint 平台 Eval、Studio Init、基模 Benchmark、GT 对比，以及在任意阶段生成、复用或调整评测报告布局。
---

# 模型推理评测

明确要求首次训练且仅需预测的 Init，按 [实验准备](../model-evaluation-preparation/SKILL.md) 开头的第 3 至 6 步准备预测、校验并提交。符合双图像素框条件时，--stage-box-init 已调用 stage_prediction_init，不要重复暂存。无显式生成参数时保留自动配置。已提交则沿用原回执，收到核验结果后再制定训练计划。

新建本地推理配置前，模型、模板、清单、映射、指令和生成参数与 Init 一致时复用长度依据。否则在 sdk_local 先测量再配置。
`from pyromind_common.platform.token_budget import plan_token_budget`
`print(plan_token_budget(stage="Eval", model=model_path, datasets={path: limit}, fields=mapping, instruction=prompt, reserve=output_tokens))`
使用挂载模型目录（LoRA 用基模）、实际映射和指令（没有则传空串）。limit 对齐生成范围（0 为全部），reserve 对齐按任务选择的 generation.max_tokens。按返回值中 `suggested` 的 `max_model_len` 配置 EvaluationOptions 或新建的本地 Watch、独立测试。输入预留约 15%，另外保留输出。缺包时按估算继续并注明。实测放不下时核对模型上限和输入输出需求。保留冻结口径、用户指定值、已登记 Watch 和重试配置。

## 先确定缺少什么结果

按目标选入口，已有预测、报告或脚本时先核对其来源和可用范围。模型只接收推理输入，标签独立保留。
只需解释已有结果时直接读证据。补报告复用预测，补计分复用完整响应。需要新预测时才安排推理。

## EchoMind 平台评测

Prepare 和实验阶段都支持数据分析与基模评测。Prepare 按[基线评测流程](../model-evaluation-preparation/references/baseline-init.md)提交 Studio Init 并登记回执。EchoMind 项目每轮训练保存的**每个 checkpoint 都必须独立走平台 Eval**，只有一个也要评测。新建计划和新一轮计划均按下列步骤登记托管 Watch，所有 step 共用计划中的同一个选模任务。

有 Prepare 基线时，各 checkpoint 使用基模 Init 的固定验证清单、输入映射和任务指令。已绑定 Frozen Reward 时，用 `get_project_reward` 核对版本，Watch 自动绑定已批准的 Reward，不额外传 `frozen_reward`，不自行改写评分器。只有已批准、保留 Studio 选模任务的历史计划依照[原有回执](../frozen-reward-evaluation/SKILL.md#历史-studio-计划)执行。

非 Frozen Reward 且计分依赖标准答案时，登记 Watch 前核对实际答案来源。Init 清单可能只有推理输入。标签独立存放时，核对已批准的验证集、唯一 ID 全量对应关系、提示词及有序媒体内容，在 rubric 写明标签文件、字段和按 ID 关联规则。单独标注表的 prompt 是原始任务说明还是匹配键，要写清楚。若模型输入已按计划改写，固定 Init 的实际输入，仅核对标注侧的 ID、有序媒体和真值。需要用提问区分同图多题或约定文本须相同时，明确指定并逐条核验。保留 Init 清单作为推理输入，禁止按行号猜测、将标签发给模型或用测试集补标签。

引用现有评分程序时，明确区分实际要运行的 CLI 与仅供比对的基线实现。仅作一致性对照的纯函数脚本，每次都在绝对路径前紧贴写 `parity against`。实际运行的 CLI 保留真实参数和调用约定。

1. 每个 Train attempt 提交前先登记一次 `run_checkpoint_eval(operation="watch")`。已完成 Init 冻结判分的项目只需指定 `training_node` 和本次训练的全新 `directory`，平台自动继承验证集、映射、提示词、推理参数及当前轮次。按[报告展示约定](references/checkpoint-report.md#平台-eval-报告展示)检查布局，默认省略 `report_html`。`gpu_product` 与 `gpu_count` 仅在需要调整资源时提供。其他项目沿用完整参数，填写 `training_run=<project_id>:<Train task ID>:<attempt>`、`training_node=<Train task ID>`、`node_id=<Eval stage ID>`，`directory` 使用本次训练工作流独立的 Storage `output_path`。需要选卡且本轮尚未查过时调用 `get_available_gpu` 选卡，默认省略 `expected_cluster`，显式指定时使用项目绑定的完整集群名。Watch 传 `gpu_product`、`recipe`（固定短标识，最多 128 字符）。`rubric` 写明已确认的输入映射、生成参数和计分口径，沿用计划的选模标准。`sample_data` 绑定计划的固定验证清单，有 Init 时沿用其原文件。
   从 `sdk_query(context).executions[].checkpoint_watch` 读取本次目录。已有 `directory` 时沿用已登记路径。新建时优先用 `suggested_directory`，用户明确指定路径时按其要求核验。训练节点的 `output_path` 与成功回执的 `checkpoint_directory` 保持一致。不能从模型搜索结果复制历史训练目录。
2. 确认回执 `managed=true` 再提交 Train。缺少验证集或下游选模任务、Watch 被拒或未托管时，保留实际错误并修正绑定。即使上下文缺少 `requires_checkpoint_watch=true` 也不能跳过，禁止因绑定失败而切换到 Studio 手动提交候选评测。
3. Studio 接收后 Runtime 扫描每个保存的 step，核验全参权重或用本轮基模合并对应 LoRA adapter，登记 `checkpoint-ready.json` 后由首个就绪模型验证评分链路。首评全量评分核验通过后，其余就绪模型并行提交，不必等首份报告。用 `sdk_query(operation="checkpoint_status")` 一次核对各 step、task_id、run_id 和评分状态，信息齐全就停止查询。仅需单条细节且工具可用时，用 `eval_inspect` 传 attempt_id 或 run_id。当返回 related_steps 时，按这次 observed_at 更新同轮进度，不能凭早期快照断言其他步尚未启动。区分 Eval 的 run_id 和 Studio 的 task_id。托管评测的 task_id 不属于训练任务。托管选模节点由各步评分汇总产生，不单独提交 Studio，不能把它的计划 ID 传给 studio_task_status。缺少明细时保留已有回执，等待调度。
4. 托管 GT 评测中，单个 checkpoint 报告可以没有 Init 分数。训练结束且已有已核验报告后，Runtime 可在等待其他报告时复算已保存的 Init 预测。收齐报告后再核对固定数据、样本 ID、评分脚本和预测摘要，只有完全匹配才复用。等待时不要手工运行评分脚本或重复推理。只在选模比较回执提供基线分数时报告增益。计划中 unscored 仅指 Init 刚完成时的状态。比较回执中 scoring_source 为 checkpoint_replay 且 scoring_status 为 scored 时，已使用同一评分脚本复算，零分也是实测值。
5. Train 成功后核对保存的全部 step 和平台有效结果。漏评、等待、失败都要先处理，收齐后才按验证集结果选模。对比基模与各 checkpoint 时核对样本、评分依据及覆盖率。只有计划明确要求独立 test 时，使用已登记的 `selected_model` 和 `operation="submit"` 单独评测，测试结果不参与选模。

`eval_step_n.jsonl`、训练指标仅供诊断。不得用终端算分、CPU `operation="score"`、已有预测或只评最终模型替代上述流程。

- 独立 `model_eval` 用 `kind=test`、对应任务的 `node_id` 和 `training_run=<project_id>:<Eval task ID>:<attempt>`。已有训练产物可沿用已确认的生产者 Run。评具体 checkpoint 时使用实际保存的 step。LoRA 的 checkpoint 保留适配器身份，model_path 指向已验证的合并模型。
- 比较时核对每份回执对应的模型、样本集合、生成参数与冻结的 recipe 和 Rubric。基模与候选的输入、生成、解析或计分口径不一致时列出差异，不据此判断训练收益。说明指标方向、覆盖和并列规则。缺少必要成绩时明确缺口，不能把最后保存的权重当成胜者。

## 按当前任务读取

- 准备期或迭代期要求 Thinking 时，按[Thinking Init 响应解析与修复](references/thinking-init.md)核对配置。仅在校验通过且仍获授权时允许一次格式修复重试。
- 接入冻结 Reward 时，按需查阅 [reward.py 回调](references/reward-interface.md)或[视觉 Judge 模板](references/visual-judge.md)。
- 使用新批准的 Reward 复算基线见[原 Init 预测重评分](references/reward-rescoring.md)。需要重新推理时见[实验阶段基模复评](references/iteration-baseline.md)。
- 配置 Watch、选择或调整 Init / Eval 报告布局、核对漏评、已有预测或补充报告时，读[平台 Eval 报告与评分恢复](references/checkpoint-report.md)。
- 新推理的字段、评分、资源、暂存与平台提交见[推理输入与执行](references/evaluation-submission.md)。先核验已有的任务 ID 和回执，结果不明时禁止重复提交。内置 `agent_rubric` 的[算子字段](references/rubric-authoring.md)可按需查阅。
- 查询进度、停止、恢复、打标或交付前，读[结果验证与恢复](references/evaluation-recovery.md)。区分阶段看板与用户要求的独立附件。平台成功后仍需核对实际产物和评测覆盖。
