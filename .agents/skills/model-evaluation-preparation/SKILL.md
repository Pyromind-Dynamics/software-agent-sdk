---
name: model-evaluation-preparation
description: 仅用于用户明确要求制定实验计划、执行训练或模型改进、开展基模 Init 或规划下一轮实验。按需查阅基线、计划结构、数据依赖或迭代修订的接口。
---

# 实验准备

仅检查数据、标注质量、训练可行性或索要 SFT 样例时，直接核查并交付结论或示例，不启动 Init 或创建计划。
查看原图使用主模型自身的视觉能力。仅跟随当前 `available_skills` 中的技能链接。

独立预检回合用 `plan_validate`，提供完整 `plan` 和 `entry_task_id`。只说明静态检查结果与尚需核对的文件或回执，不保存或启动项目。正常保存直接使用计划工具，按返回的字段路径一次修正所有已知问题。

## 平台查询和首次 Init

受委派核实基座时，可查本地缓存、中心仓（sdk_query get_node_info，names=["CloneAndCacheModel"]）和 get_available_gpu(purpose="workflow")，已知集群附 expected_cluster。返回候选来源、模态、权重和资源约束，需要人选择时交主 Agent 沟通。

图文 JSONL 可在 sdk_local 用只读函数汇总划分内重复和跨集重叠，按实际输入传入文本列与媒体根目录，结合样本语义判断是否泄漏。保留独立测试集用途。

   `from pyromind_common.platform.dataset_scan import audit_image_splits`
   `print(audit_image_splits(train, validation, media_root=root, media_field="images", prompt_fields=("prompt",)))`

已有真值和明确的确定性评分规则时，可按[训练前 Init](references/baseline-init.md)的 `scored=True` 示例暂存和提交，映射 `reference_field` 仅供评分，沿用相同的样本 ID、系统指令和评分规则做 checkpoint 对照。
   仅在用户只要预测、评分规则待定或需冻结 Reward 时，使用下列预测流程。用 sdk_local 暂存固定 JSONL，按实际列名映射唯一的 `id_field` 和输入。挂载模型使用 model_source={"type":"storage"}。提交后保留验证文件原路径和内容。
   `from pyromind_common.platform.evaluation import stage_prediction_init`
   `print(stage_prediction_init(source_path=validation, mapping={"user_prompt_field":"prompt","media_field":"images"}, model_path=model, model_source=source, task_prompt=prompt, gpu_product=gpu, gpu_count=count))`

用 validate_workflow_dsl(dsl_path=workflow_path, name=name) 校验返回的工作流。通过后在单独的 platform 终端执行下例，使用校验回执路径和上一步 replay_declaration_path。sdk_local 无凭证。初次提交前不探测空回执或 SDK 源码。
   `import os, json`
   `from pyromind_sdk import PyroMindAPIClient`
   `from pyromind_common.platform.workflows import submit_validated_workflow`
   `with PyroMindAPIClient(max_retries=0) as client:`
   `    task = submit_validated_workflow(client, validated_workflow_path, out_id=json.loads(os.environ["PYROMIND_TASK_CONTEXTS"])["evaluation"], replay_declaration_path=replay_declaration_path)`
   `    print(task.task_id, task.status, flush=True)`

SDK 自动写入 prepare-init.json，按[提交与恢复规则](references/baseline-init.md)只读核对回执。受理后等待回调，状态不明时按原 out_id 核对，避免重复提交。核验后把结果与局限交主 Agent 分析。计划另行委派。

## 信息是否足够

以用户目标决定需要确认的信息，不要求无关项：

- 目标与范围：这次交付什么、处理哪些数据，用户明确的资源或操作限制。
- 数据：实际位置、格式、可用字段与媒体角色；训练集和验证集的用途。
- 训练：基座来源、监督输入输出约定、预期模型产物。
- 评测：被评模型或预测、评测输入、GT 或评分依据；评分不能把答案混入模型输入。

用户已提供的信息直接使用。用 read、terminal 查看数据，用 read 读取 knowledge/ 文档；
Storage 路径使用 /workspace/<path>，不把 knowledge/ 拼成 Storage 挂载路径。
有限预览不能说明全量数据已经验证。只补齐当前决策所需的证据，足以执行或明确阻塞后即推进。
阻塞当前步骤且无法查证的信息用 ask_user 确认。训练配置、候选评测集与阈值等可调整的建议写进计划供审阅。presentation 是对象，不是 JSON 字符串。
保留基模选择、样本审核与 Rubric 确认等用户决策。只执行本次委派中已授权的测评。计划仅供审阅，训练由用户在界面确认后启动。
遵守用户指定的方法、预算、审阅要求和停止条件。仅规划时交付预览，仅评测时交付结果，不扩大执行范围。
重开准备后保留历史计划，使用新任务 ID。仅在明确复用同一任务的已核验预测时核对旧回执。
新任务需独立的 Init 和预测回执，不沿用历史评分或授权。
提出训练参数或 GPU 资源建议时，读取 [训练配置决策](../training-resource-config/SKILL.md)，
按任务、模型、数据和资源给出依据，并写入待审阅计划；训练执行仍在 Project 创建后开始。

## 训练前 Init

受托的执行者在选基模、暂存、提交或检查回执前，按需读取 [基线评测与恢复](references/baseline-init.md)。只读核对 `prepare-init.json`。状态不明时用 `client.studio.list_tasks_by_out_id(out_id)` 与回调核对全部匹配项，确认未创建后才能重投。平台错误和算法效果分开记录。

## 可审阅计划

- 编制计划前读 [计划字段、校验与示例](references/plan.md) 和 [节点目录](workflow-nodes.json)。数据分布用 `distribution_analysis`。固定验证集用 `training_validation`。上游产物在 `tasks[].inputs` 以 `task_id` 和 `output_name` 绑定。
- 研究者通过 `platform_agent.draft` 交付方案，受托编制者用 `set_preparation_plan` 提交完整的 `plan` 和顶层 `entry_task_id`，等待用户在界面确认。已有实验进入下一轮时先读 [复评与迭代](references/iteration.md)，再用 `set_iteration_plan`。项目激活后，执行者用 `record_plan_task` 更新 `public_data/workflowPLAN.json` 中当前尝试，已有平台回执由 Runtime 关联。
- 将可推翻的技术判断写入 `hypotheses`，每项含 `claim`、`status` 和 `evidence`。未验证用 `untested`，支持或推翻用 `supported` 或 `refuted` 并引用实际样本、报告或运行。将影响下一步的问题写入 `open_questions`。提交时放入 `draft`，编制者在 `plan` 中保留这些字段。
