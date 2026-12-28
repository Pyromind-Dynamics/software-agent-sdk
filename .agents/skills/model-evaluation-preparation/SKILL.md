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

已授权准备训练输入时，先核对两份清单的实际列、配对图片顺序及内容。只读检查不生成文件。以下命令使用当前会话的 sdk_local 环境。
数据目录先用 terminal 的 sdk_local 单条命令 `python -m pyromind_common.platform.dataset_scan ROOT --preview`。ROOT 替换为指定目录。优先并行查模型资源。该命令覆盖根目录和一级子目录常见训练、验证 JSONL，返回相对路径、字段频次、各媒体列的数量分布。若 truncated、partial 或未列出明确指定的文件，再定向列出缺失清单并用 `preview_jsonl_schemas(root, files)` 抽查。不要用递归枚举的前一百项判定不存在其他版本。绝不遍历整个图片目录。**先排除 outside_root_rows 非空的媒体列和缺真值的候选**。这类清单不参与跨集审计、全量哈希或自动重定向。只在用户限定范围内检查带真值的同版验证清单，尤其是与训练图片同目录的配对版本。用户明确指定清单或划分不适用时须确认。少量样本核对任务、图像角色和顺序、标签、真实父路径与输入列。测试集保持隔离。预览仅用于选清单，正式审计会再次验证路径和内容。
   `python -m pyromind_common.platform.dataset_scan TRAIN --validation VAL --media-root ROOT --media-field images --prompt-field prompt`
   对含有明确辅助图记录的任务，如目标是输入两张有序图像进行对比且独立模板行不参与训练和评测，在上条命令附加 `--select-images 2`。此时工具将两侧 id 唯一的目标行写入本会话全新目录并回读验证，无需手写过滤或重复扫图。若训练有且仅有一个非空 system_prompt，验证侧缺此列且任务要求相同指令，同时显式附加 `--copy-train-system`。存在冲突时不能覆盖。
   核对返回的 manifests、排除数量、audit 的重复计数和完整摘要。选择了图像数量后按返回的原路径继续，训练用 train、Init 用 validation，禁止覆盖或再次改写。返回的 mapping 可直接传给 stage_prediction_init。Init 输入可用返回的绝对路径或当前会话的 public_data/ 相对文件路径，无需复制到数据目录。避免临时文件名或占位路径。只做只读审计时省略两个派生选项，两侧确有系统列才再加一次 `--prompt-field system_prompt`。不同媒体字段走以下只读函数。
   `from pyromind_common.platform.dataset_scan import audit_image_splits`
   `print(audit_image_splits(train, validation, media_root=root, media_field="images", prompt_fields=("prompt",)))`
   上例只适用两侧都有 images 路径数组和 prompt 列的情况。验证侧若为 media 对象数组且 url 是本地图片路径，显式加 `validation_media_field="media[].url"`。root 是用户指定的数据目录，先用 Path.resolve 核对两侧实际路径均在目录内，不扩大授权范围。即使是相对路径也要检查软链接终点。只含推理输入的 Init 文件可能没有标注、系统指令或使用旧挂载路径，优先检查同版带标注的验证清单。缺字段或路径越界时检查清单版本，不换根目录盲试。两侧有效文本不一致时先统一输入约定。按最终清单实际存在的输入列传 prompt_fields，只传训练和验证两个位置参数。独立核对 GT、覆盖与 ID，测试集隔离。
   函数按图片内容、顺序和提示词汇总划分内重复、跨集同输入行和各位置共图计数。检查失败时不能宣称无重叠。区分共享辅助图和完整输入重复，先排除不属于目标任务的辅助记录，再核对最终用于训练和验证的清单。

已有真值和明确的确定性评分规则时，可按[训练前 Init](references/baseline-init.md)的 `scored=True` 示例暂存和提交，映射 `reference_field` 仅供评分，沿用相同的样本 ID、系统指令和评分规则做 checkpoint 对照。
   仅在用户只要预测、评分规则待定或需冻结 Reward 时，使用下列预测流程。用 sdk_local 暂存固定 JSONL，按实际列名映射唯一的 `id_field` 和输入。挂载模型使用 model_source={"type":"storage"}。提交后保留验证文件原路径和内容。
   新建预测 Init 首选下列函数。用户未指定生成参数时，省略 generation。函数在原长样本检查中复用真实输入测量，满足下文条件时自动使用 8 路请求。无需单独遍历图片或重复加载 processor。用户已指定的参数原样传入。配置有 system_prompt 列需映射 system_prompt_field，标注不得进入请求。
   Init 采用 [Eval 报告展示约定](../inference-evaluation/references/checkpoint-report.md)，所有任务均根据样本与用户目标选择、调整或生成布局，已有布局适合时直接复用。普通图文展示原图和文字对照，定位任务再使用叠加绘制。有 GT 时另传 report_reference_field="实际标注列名"，只用于展示，禁止将答案拼进推理输入。
   `from pyromind_common.platform.evaluation import stage_prediction_init`
   `print(stage_prediction_init(source_path=validation, mapping={"user_prompt_field":"prompt","media_field":"images"}, model_path=model, model_source=source, task_prompt=prompt, gpu_product=gpu, gpu_count=count))`
   `stage_prediction_init` 返回字典。只需打印一次，按键读取 `result["workflow_path"]`、`result["name"]` 和 `result["replay_declaration_path"]`。若路径已经打印，直接沿用这份工作流，无需重新暂存。

新建预测 Init 时，stage_prediction_init 对单卡 H20、挂载的非量化小型 Qwen3-VL 稠密模型检查输入。显式图片列至少 128 行、系统和用户文本一致、每行图片数量与对应尺寸一致，且实测输入加最大输出不超过 4096 token 时，默认用 8 路请求。其他情况按原配置，默认 4 路。已传 generation 则不自动调整。workers 表示单个模型服务的请求并发，后续 checkpoint 复用 Init 的值。不能为提速降低输出长度、减少样本或改动已冻结的协议。

用 validate_workflow_dsl(dsl_path=workflow_path, name=name) 校验返回的工作流。通过后在单独的 platform 终端执行下例，使用校验回执路径和上一步 replay_declaration_path。sdk_local 无凭证。初次提交前不探测空回执或 SDK 源码。
   `import os, json`
   `from pyromind_sdk import PyroMindAPIClient`
   `from pyromind_common.platform.workflows import submit_validated_workflow`
   `with PyroMindAPIClient(max_retries=0) as client:`
   `    task = submit_validated_workflow(client, validated_workflow_path, out_id=json.loads(os.environ["PYROMIND_TASK_CONTEXTS"])["evaluation"], replay_declaration_path=replay_declaration_path)`
   `    print(task.task_id, task.status, flush=True)`
   `from pathlib import Path`
   `receipt = json.loads((Path("/workspace/agent-runs") / os.environ["PYROMIND_PREPARATION_CONVERSATION_ID"] / "prepare-init.json").read_bytes())`
   `assert str(receipt["task_id"]) == str(task.task_id), "核对已提交的原任务，勿重投"`

在同一条 platform 命令内只读核对回执。SDK 自动写入 prepare-init.json，按[提交与恢复规则](references/baseline-init.md)只读核对回执。受理后等待回调，状态不明时按原 out_id 核对，避免重复提交。核验后把结果与局限交主 Agent 分析。计划另行委派。

## 信息是否足够

以用户目标决定需要确认的信息，不要求无关项：

- 目标与范围：这次交付什么、处理哪些数据，用户明确的资源或操作限制。
- 数据：实际位置、格式、可用字段与媒体角色；训练集和验证集的用途。
- 训练：基座来源、监督输入输出约定、预期模型产物。
- 评测：被评模型或预测、评测输入、GT 或评分依据；评分不能把答案混入模型输入。

用户已提供的信息直接使用。用 read、terminal 查看数据，用 read 读取 knowledge/ 文档；
Storage 路径使用 /workspace/<path>，不把 knowledge/ 拼成 Storage 挂载路径。
有限预览不能说明全量数据已经验证。只补齐当前决策所需的证据，足以执行或明确阻塞后即推进。
阻塞当前步骤且无法查证的信息用 ask_user 确认。训练配置、候选评测集与阈值等可调整的建议写进计划供审阅。纯文字问题和模型选择只传 questions，省略 presentation。展示媒体时传有效的 presentation 对象，避免用空 URL 占位。
保留基模选择、样本审核与 Rubric 确认等用户决策。只执行本次委派中已授权的测评。计划仅供审阅，训练由用户在界面确认后启动。
遵守用户指定的方法、预算、审阅要求和停止条件。仅规划时交付预览，仅评测时交付结果，不扩大执行范围。
重开准备后保留历史计划，使用新任务 ID。仅在明确复用同一任务的已核验预测时核对旧回执。
新任务需独立的 Init 和预测回执，不沿用历史评分或授权。
提出训练参数或 GPU 资源建议时，读取 [训练配置决策](../training-resource-config/SKILL.md)，
按任务、模型、数据和资源给出依据，并写入待审阅计划；训练执行仍在 Project 创建后开始。

## 训练前 Init

受托的执行者在选基模、暂存、提交或检查回执前，按需读取 [基线评测与恢复](references/baseline-init.md)。只读核对 `prepare-init.json`。状态不明时用 `client.studio.list_tasks_by_out_id(out_id)` 与回调核对全部匹配项，确认未创建后才能重投。平台错误和算法效果分开记录。

## 可审阅计划

- 普通 SFT 若要写训练步数或保存间隔，在保存计划前用实际训练行数、每卡微批、梯度累积和数据并行度核算。可在已有的 sdk_local 数据检查中使用 [训练资源配置](../training-resource-config/SKILL.md) 的 estimate_sft_schedule。训练条数、图像数、优化器更新步数分开记录。选模覆盖与算力允许时把保存点均匀分布在训练中，避免只在结束时评测。不要改动用户给定的保存间隔。
- 训练前先确认本会话已核验 Init，并以实际证据决定训练方案。委派编制训练计划时显式保留已审核的 baseline_run_id 和 route_evidence。仅有独立诊断预测时不能启动训练。
- 只有用户明确要求先 SFT 再 RL 时，首次计划在可执行的 SFT 与选模阶段之外，必须在 plan.stages 加入一个无任务的占位 `{"id":"rl_after_sft","kind":"train","name":"RL 奖励校准与训练","enabled":false,"placeholder":true}`。不要把它作为入口，不给它添加任务或资源。选模及报告均成功后，运行时才会通知 Main 规划奖励校准。只提到可能尝试 RL、只要求评估是否适合 RL 或只要求 SFT 时，省略此占位。首次计划明确传 `training_method="sft"`。后续 RL 写入 plan.next_steps，待选点和奖励审批完成后另起迭代。不要把后续 RL 作为当前训练方式。用已核实的标准答案选 SFT checkpoint 时，在本轮计划里明确标签来源、匹配规则、指标和选优方向，登记完整参数的 GT Watch。不得让当前选点依赖选点后才审核的 Reward。若用户明确要求 SFT 也使用冻结奖励，先完成奖励审核和基线重评。
- 编制计划前读 [计划字段、校验与示例](references/plan.md) 和 [节点目录](workflow-nodes.json)。数据分布用 `distribution_analysis`。固定验证集用 `training_validation`。上游产物在 `tasks[].inputs` 以 `task_id` 和 `output_name` 绑定。
- 研究者通过 `platform_agent.draft` 交付方案，受托编制者用 `set_preparation_plan` 提交完整的 `plan` 和顶层 `entry_task_id`，等待用户在界面确认。已有实验进入下一轮时先读 [复评与迭代](references/iteration.md)，再用 `set_iteration_plan`。项目激活后，执行者用 `record_plan_task` 更新 `public_data/workflowPLAN.json` 中当前尝试，已有平台回执由 Runtime 关联。
- 将可推翻的技术判断写入 `hypotheses`，每项含 `claim`、`status` 和 `evidence`。未验证用 `untested`，支持或推翻用 `supported` 或 `refuted` 并引用实际样本、报告或运行。将影响下一步的问题写入 `open_questions`。提交时放入 `draft`，编制者在 `plan` 中保留这些字段。
