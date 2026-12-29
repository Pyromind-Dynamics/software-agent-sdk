---
name: inference-evaluation
description: 模型效果评测的统一入口，包括 EchoMind 逐 checkpoint 平台 Eval、Studio Init、基模 Benchmark、GT 对比，以及在任意阶段生成、复用或调整评测报告布局。
---

# 模型推理评测

明确要求首次训练且仅需预测的 Init，按 [实验准备](../model-evaluation-preparation/SKILL.md) 开头的第 4 至 6 步使用 stage_prediction_init、校验并提交。无显式生成参数时保留自动配置。已提交则沿用原回执，收到核验结果后再制定训练计划。

新建本地推理配置前，模型、模板、清单、映射、指令和生成参数与 Init 一致时复用长度依据。否则在 sdk_local 先测量再配置。
`from pyromind_common.platform.token_budget import plan_token_budget`
`print(plan_token_budget(stage="Eval", model=model_path, datasets={path: limit}, fields=mapping, instruction=prompt, reserve=output_tokens))`
使用挂载模型目录（LoRA 用基模）、实际映射和指令（没有则传空串）。limit 对齐生成范围（0 为全部），reserve 对齐按任务选择的 generation.max_tokens。按返回值中 `suggested` 的 `max_model_len` 配置 EvaluationOptions 或新建的本地 Watch、独立测试。输入预留约 15%，另外保留输出。缺包时按估算继续并注明。实测放不下时核对模型上限和输入输出需求。保留冻结口径、用户指定值、已登记 Watch 和重试配置。

## 已激活 SFT 项目重新执行 Init

本轮以新的 Init 阶段 bench 为入口且未绑定历史阶段结果时，先查 sdk_query(operation="context") 中该任务的 attempt、platform_task_ids 和 project_task_out_id_args。已有平台任务或运行目录已有 iteration-init.json 时先核对原任务，unconfirmed 也禁止重投。

1. 使用本轮批准的基模和原验证集，固定样本 ID、输入映射和提示词。按[实验准备](../model-evaluation-preparation/SKILL.md)第 4 步用 stage_prediction_init 新建完整预测。要求 Thinking 时传 `generation={"chat_template_kwargs":{"enable_thinking":True},"require_reasoning":True,"limit":0}`，同时保留其他约定的解码参数。使用内置工作流，不要复用自定义推理脚本。
2. validate_workflow_dsl 校验后，在新的 platform 终端从 pyromind_common.platform.workflows 导入 project_task_out_id 和 submit_validated_workflow。用 `out_id=project_task_out_id(**execution["project_task_out_id_args"])` 提交校验回执和 replay_declaration_path，其中 execution 为上一步查询到的当前任务，task_kind 必须为 evaluation。不要使用首次准备的全局地址或 RL 的 new_init。
3. 等待平台成功回调及全量预测核验后再启动训练。后续托管 checkpoint Eval 沿用 Init 的验证集、输入和生成参数，用同一份评分器对 Init 与 checkpoint 的最终答案打分，推理过程不参与评分。

Thinking 会先校验首条待推理样本。内置评测优先读取 `reasoning` 或 `reasoning_content`，也能从 `<think>思考</think>答案` 或模板已预填起始标签的 `思考</think>答案` 分离出两部分。每条预测的 reasoning 和最终答案都必须非空。不要把普通答案充当思考。仅在已确认 Studio 启动器支持时向 stage_prediction_init 传入 `reasoning_parser_env`（一组解析器环境变量名和解析器名）。默认省略，启动日志中 parser 为空不影响尝试内置解析。

若旧工作流已终态失败，保留旧回执。先按下节核对本次失败原因。非格式问题应先解决实际故障，避免重复提交。

## Thinking Init 响应格式自修复

仅处理已授权的内置预测 Init。收到失败回调后，核对当前任务和本轮回执中的 `task_id`、`run_id`、平台终态。用户已暂停、任务已过期、已有运行中或待确认的提交时不要重投。准备期核对 `prepare-init.json`，迭代期核对 `iteration-init.json` 和 `sdk_query(operation="context")`。

1. 在 sdk_local 用失败回执的 UUID 调用 `inspect_init_response_repair(run_id=run_id)`。评测程序已在内存中用实际失败响应验证候选规则。只查看校验结果，不要将响应正文、请求或凭据贴入对话。
2. 仅当 `status=ready`，且字段或标签能明确对应思考和最终答案时，沿用返回的 `response_parser` 暂存新任务。不得自行填写答案、交换字段、调整评分器或关闭 Thinking。

```python
from pyromind_common.platform.evaluation import (
    inspect_init_response_repair, stage_init_response_repair,
)
repair = inspect_init_response_repair(run_id=run_id)
if repair["status"] == "ready":
    print(stage_init_response_repair(run_id=run_id, response_parser=repair["response_parser"]))
```

3. 使用返回的新工作流和重放声明，已暂存时沿用该 run。准备期按[实验准备](../model-evaluation-preparation/SKILL.md)第 5、6 步执行。已激活的 SFT 项目先用 record_plan_task 将失败的 Init attempt 加一并置为 in_progress，重新查询 context，确认本次 evaluation 关联和空的任务列表，再按上节第 2、3 步校验、提交。只允许一次格式修复重试。每次新提交都要重新验证首条真实样本和完整验证集。checkpoint Eval 继承核验通过的规则。

4. `blocked`、无证据、校验失败或修复后再次失败时停止自动重试并报告原因。截断时核对输出长度，内容缺失时核对模型模板和推理配置，格式冲突时不要猜测映射。旧任务缺少证据时不改写旧回执。

## 已激活项目更换 RL 基线

仅当用户明确要求新 Init，且本轮 Reward 已审核通过时，走以下流程。原预测重评分仍按 rubric-elicitation 操作。不要用 workflow_run、run_checkpoint_eval 或独立 test 替代新 Init。

1. 先调用 sdk_query(operation="iteration_baseline") 读取已批准的 Reward 和预测文件元数据。工具不可用时，在 platform 终端读取 json.loads(os.environ["PYROMIND_ITERATION_BASELINE"])。核对文件时用 local，离线调用暂存函数用 sdk_local。核对 approval_id、frozen_reward、模型、完整验证集和解码参数。沿用已有合规的暂存定义，或用 stage_evaluation 生成 mode=agent_rubric、generation.limit=0 的完整推理，传入绑定的 frozen_reward。使用已合并的模型，内置 VLLMInference 和 evaluate_inference.py 两个节点。每个新 run 使用 public_data/init/runs/<UUID> 独立目录。不要修改旧 Init、复用旧样本清单或改用测试集。
2. validate_workflow_dsl 校验后，在下一次 platform 终端调用重新读取 PYROMIND_ITERATION_BASELINE 绑定。确认 validated_workflow_path 的文件名摘要位于 binding["new_init"]["validated_graphs"]。使用 submit_validated_workflow(client, validated_workflow_path, out_id=binding["new_init"]["out_id"])。不要附带其他任务或额外节点。遇到旧版 SDK 的路由错误，检查当前 SDK 和绑定，禁止手工改环境绕过。
3. 先查运行目录下 iteration-init.json。已有 task_id 就沿用它。若为 unconfirmed，核对 Studio 任务和回调，禁止重复提交。确认创建前被拒绝且没有已提交记录时才可重试。提交后报告任务 ID，等待成功，核对全量 ID、预测及分数。未完成前保持原计划。
4. 只有已授权启动下一轮时，set_iteration_plan 才能传 training_method="rubric_rl"、reward_approval_id、本次 iteration-init.json 内容作为 new_init（run_id、task_id、output_dir 均为字符串），省略 baseline_score 和旧 baseline_run_id。Eval 绑定新验证集。计划提交成功后才切换基线。

新训练的 Prepare Init 优先按 [实验准备](../model-evaluation-preparation/SKILL.md) 前 45 行直接暂存。查找本文件章节先 grep 标题再用返回行号。不同技能的行号不能通用。

## 先确定缺少什么结果

按目标选入口，已有预测、报告或脚本时先核对其来源和可用范围。模型只接收推理输入，标签独立保留。
只需解释已有结果时直接读证据。补报告复用预测，补计分复用完整响应。需要新预测时才安排推理。

## EchoMind 平台评测

Prepare 和实验阶段都支持数据分析与基模评测。按下文提交 Studio Init 并登记回执。EchoMind 项目每轮训练保存的**每个 checkpoint 都必须独立走平台 Eval**，只有一个也要评测。新建计划和新一轮计划均按下列步骤登记托管 Watch，所有 step 共用计划中的同一个选模任务。

有 Prepare 基线时，各 checkpoint 使用基模 Init 的固定验证清单、输入映射和任务指令。已绑定 Frozen Reward 时，用 `get_project_reward` 核对版本，Watch 自动绑定已批准的 Reward，不额外传 `frozen_reward`，不自行改写评分器。只有已批准、保留 Studio 选模任务的历史计划依照[原有回执](../frozen-reward-evaluation/SKILL.md#历史-studio-计划)执行。

非 Frozen Reward 且计分依赖标准答案时，登记 Watch 前核对实际答案来源。Init 清单可能只有推理输入。标签独立存放时，核对已批准的验证集、唯一 ID 全量对应关系、提示词及有序媒体内容，在 rubric 写明标签文件、字段和按 ID 关联规则。单独标注表的 prompt 是原始任务说明还是匹配键，要写清楚。若模型输入已按计划改写，固定 Init 的实际输入，仅核对标注侧的 ID、有序媒体和真值。需要用提问区分同图多题或约定文本须相同时，明确指定并逐条核验。保留 Init 清单作为推理输入，禁止按行号猜测、将标签发给模型或用测试集补标签。

引用现有评分程序时，明确区分实际要运行的 CLI 与仅供比对的基线实现。仅作一致性对照的纯函数脚本，每次都在绝对路径前紧贴写 `parity against`。实际运行的 CLI 保留真实参数和调用约定。

1. 每个 Train attempt 提交前先登记一次 `run_checkpoint_eval(operation="watch")`。已完成 Init 冻结判分的项目只需指定 `training_node` 和本次训练的全新 `directory`，平台自动继承验证集、映射、提示词、推理参数及当前轮次。按下文检查报告布局，默认省略 `report_html`。`gpu_product` 与 `gpu_count` 仅在需要调整资源时提供。其他项目沿用完整参数，填写 `training_run=<project_id>:<Train task ID>:<attempt>`、`training_node=<Train task ID>`、`node_id=<Eval stage ID>`，`directory` 使用本次训练工作流独立的 Storage `output_path`。需要选卡且本轮尚未查过时调用 `get_available_gpu` 选卡，默认省略 `expected_cluster`，显式指定时使用项目绑定的完整集群名。Watch 传 `gpu_product`、`recipe`（固定短标识，最多 128 字符）。`rubric` 写明已确认的输入映射、生成参数和计分口径，沿用计划的选模标准。`sample_data` 绑定计划的固定验证清单，有 Init 时沿用其原文件。
   从 `sdk_query(context).executions[].checkpoint_watch` 读取本次目录。已有 `directory` 时沿用已登记路径。新建时优先用 `suggested_directory`，用户明确指定路径时按其要求核验。训练节点的 `output_path` 与成功回执的 `checkpoint_directory` 保持一致。不能从模型搜索结果复制历史训练目录。
2. 确认回执 `managed=true` 再提交 Train。缺少验证集或下游选模任务、Watch 被拒或未托管时，保留实际错误并修正绑定。即使上下文缺少 `requires_checkpoint_watch=true` 也不能跳过，禁止因绑定失败而切换到 Studio 手动提交候选评测。
3. Studio 接收后 Runtime 扫描每个保存的 step，核验全参权重或用本轮基模合并对应 LoRA adapter，登记 `checkpoint-ready.json` 后由首个就绪模型验证评分链路。首评全量评分核验通过后，其余就绪模型并行提交，不必等首份报告。用 `sdk_query(operation="checkpoint_status")` 一次核对各 step、task_id、run_id 和评分状态，信息齐全就停止查询。仅需单条细节且工具可用时，用 `eval_inspect` 传 attempt_id 或 run_id。当返回 related_steps 时，按这次 observed_at 更新同轮进度，不能凭早期快照断言其他步尚未启动。区分 Eval 的 run_id 和 Studio 的 task_id。托管评测的 task_id 不属于训练任务。托管选模节点由各步评分汇总产生，不单独提交 Studio，不能把它的计划 ID 传给 studio_task_status。缺少明细时保留已有回执，等待调度。
4. 托管 GT 评测中，单个 checkpoint 报告可以没有 Init 分数。训练结束且已有已核验报告后，Runtime 可在等待其他报告时复算已保存的 Init 预测。收齐报告后再核对固定数据、样本 ID、评分脚本和预测摘要，只有完全匹配才复用。等待时不要手工运行评分脚本或重复推理。只在选模比较回执提供基线分数时报告增益。计划中 unscored 仅指 Init 刚完成时的状态。比较回执中 scoring_source 为 checkpoint_replay 且 scoring_status 为 scored 时，已使用同一评分脚本复算，零分也是实测值。
5. Train 成功后核对保存的全部 step 和平台有效结果。漏评、等待、失败都要先处理，收齐后才按验证集结果选模。对比基模与各 checkpoint 时核对样本、评分依据及覆盖率。只有计划明确要求独立 test 时，使用已登记的 `selected_model` 和 `operation="submit"` 单独评测，测试结果不参与选模。

`eval_step_n.jsonl`、训练指标仅供诊断。不得用终端算分、CPU `operation="score"`、已有预测或只评最终模型替代上述流程。

- 独立 `model_eval` 用 `kind=test`、对应任务的 `node_id` 和 `training_run=<project_id>:<Eval task ID>:<attempt>`。已有训练产物可沿用已确认的生产者 Run。评具体 checkpoint 时使用实际保存的 step。LoRA 的 checkpoint 保留适配器身份，model_path 指向已验证的合并模型。
- 比较时核对每份回执对应的模型、样本集合、生成参数与冻结的 recipe 和 Rubric。基模与候选的输入、生成、解析或计分口径不一致时列出差异，不据此判断训练收益。说明指标方向、覆盖和并列规则。缺少必要成绩时明确缺口，不能把最后保存的权重当成胜者。

### 平台 Eval 报告展示

`/evaluations/runs/{id}/atif` 和 `/evaluations/runs/{id}/atifs` 的预览清单最多包含 **50 个 ATIF 文件**。多样本时，`atif_files`（绝对路径）和 `result_atif_paths`（相对输出目录的路径）必须引用同一批文件，每个文件最多 20 MB，合计最多 50 MB。超过上限时只抽样展示。全量样本仍要推理、评分并保存轨迹和预测，`num_samples` 和指标按全量统计。不要因预览超限重提评测。

Init 和 checkpoint Eval 共用报告布局。每个项目都由 Agent 根据用户目标、真实输入、GT、预期输出和评分项选择、调整或生成布局。首次评测前检查已有布局和内置模板，适合就复用，省略 `report_html`。拿到真实预测后再检查是否便于比较、排查错误。仅预测时分数留空，判分后自动填入。

任务名称不限定布局。图文选择题可将原图、题目和选项放在一起，对照标准答案、模型选择和判分。OCR 可并排查看原文与识别结果，文本问答可突出分项得分。只有定位信息有意义时才展示框、点或线。按样本和用户需要调整上述任意展示。

需要新建或调整布局时，包括用户在任意阶段提出展示要求时，直接用 write 或 edit 更新当前会话的 `public_data/eval-report-layout.html`，只写下述 HTML 片段。重新打开当前 Init 报告和登记新 Watch 时会读取它。沿用同一 Watch 的各 checkpoint、重试和已发布飞轮保留原布局。只改展示不重跑评测、不改评分规则，不要求用户另行确认。RSI 侧栏看板独立维护。

使用不超过 12,288 字符的闭合 HTML 片段。只写标题、说明、分栏和空数据位置。允许 section、div、h2、h3、p、strong、small、span，class 可为 panel、columns 或 stack。不要传入脚本、样式、事件、链接、图片地址、标识符、真实样本或预填分数。每个 data-eval 只用一次，至少有 prediction 或 comparison。

- input、reference、prediction 分别展示本条输入、可核验的 GT 和预测。用 media 安排一张或多张原图的位置，配合 prediction 等槽位展示文字结果。不要仅因有图就启用标注。省略 media 和 comparison 时，样本图片默认放在开头。
- 定位任务使用 comparison 展示原图、叠加及配对，不能与 media 同用。无可绘制数据时自动显示文字对照。显式指定 data-scale 或 data-lines 时保留定位视图，即使某条样本没有目标。核对图片顺序与坐标尺度，data-scale 默认为 1000。JSON 对象数组可提供 label、bbox、point、line、image_index（从 0 开始）。带 ref 和 box 标签的文本可用 data-lines 声明第二个四坐标框表示线段的类别，用逗号分隔。两坐标表示点。
- scores 显示本条总分、通过状态及 components，criteria 显示核验过的冻结标准，metrics 显示判分已有的数值指标。用 score.字段名、aggregate.字段名引用实际存在的单条、全量指标。用文字标明单位及范围。展示不计算评分，指标缺失时不得用估计值补齐。
- 对照标注是“序号. 类别 xyxy=[x1, y1, x2, y2]”且第一张为正方形待检图时，comparison 必须显式指定实际坐标上限。例如坐标为 640 × 640 原图像素，使用 `<div data-eval="comparison" data-scale="640"></div>`。按数据核实，不能用默认 1000 代替原图边长。
- 只允许 class 和 data-eval 属性，comparison 额外支持 data-scale 和 data-lines。每个聚合字段单独写，如 `<span data-eval="aggregate.micro_f1"></span>`。没有 data-metrics 属性。
- 依据样本决定展示顺序与重点。下面仅为文本对比写法，按任务调整。

```html
<h2>逐条对照</h2>
<section class="columns">
  <div class="panel"><h3>参考答案</h3><div data-eval="reference"></div></div>
  <div class="panel"><h3>模型回答</h3><div data-eval="prediction"></div></div>
</section>
<div class="panel" data-eval="scores"></div>
```

可用 `pyromind_common.platform.evaluation_html.validate_report_fragment` 校验片段，失败时修正后再保存。

### 评分与恢复

训练受理后，标准 GT 脚本在 CPU 上预检。脚本首次校验失败即进入自动修复，最多修复 3 次。仍在预检、自动修复或等待环境恢复时，保留 Watch 并等待，不手动提交 checkpoint。

标准 GT 的 checkpoint 确认失败后，先核对原 attempt 的回执。需要修复时按回执的 `retry_request` 调用 `operation="retry"`，只给原 attempt_id 或 run_id。宿主按校验和取回原评分脚本，将失败原因和脚本交给评分 Agent 修复，复用原 Watch 和输入。不要因会话目录没有脚本而停止，也不要重登 Watch。若已有更新尝试，先检查新尝试。

按“序号. 类别 xyxy=[x1, y1, x2, y2]”逐行解析整数像素框时，按实际标签核对起始序号和数字格式。GT 和预测都用宿主的 `echomind_parse_numbered_xyxy`。优先整段传入。需要逐行处理时，`first_index` 传按规则枚举得到的预期序号，错误行也占位，不得直接取行首数字或重排序号。不得把带零小数的整数坐标判为非法，也不得将非整数四舍五入。按既定规则处理错误，不能跳过 GT 样本。

若已批准的规则是同类整数像素框在 IoU 达到阈值时按最大匹配数一对一匹配，且零分母得分为零，可用 `echomind_score_xyxy(cases, classes, iou_threshold=threshold)` 汇总全局、分类和单样本指标。每条 `cases[id]` 包含有效预测框、真值框、额外误检类别列表。仅在规则明确计为误检时加入最后一项，无法归类的误检填 `None`。解析、边界检查、格式错误统计和排名沿用批准的规则。

Frozen Reward 的托管评测沿用已批准快照与平台评分脚本。用户要求重新提交评测时，核对原训练轮次和失败回执，调用 `run_checkpoint_eval(operation="retry_failed", training_run="<原训练 Run>")`。仅重试指定步骤时另传 `step`。工具按步骤复用原模型、sample_data 和冻结 Reward，自动递增 attempt。不要重新登记 Watch 或重写输入。仅最新一次平台运行已确认失败的步骤会入队。queued 仅表示入队，用返回的 attempt_id 查询实际提交结果。无可重试项时核实原回执，禁止循环重试。

以下脚本调整与重计分仅适用于独立评分或其他允许调整评分器的任务。
用 `scoring_script_path` 修复失败的 checkpoint 时提交完整评分脚本，沿用原 Watch 的 rubric 和输入。直接调用宿主提供的 `echomind_read_runner_config`、`echomind_load_samples`、`echomind_openai_endpoint`，不重定义或仅用包装脚本转调原文件。
复用脚本先核对实际入口、参数和输出。区分负责推理的完整程序与只读预测的计分函数或 CLI。
将已确认的调用方式和独立标签来源写入 Rubric。可在隔离环境用小样验证计分，包括无效输出。

回执不明时沿用原尝试查询。确认失败后，检查替代任务、原始响应、样本 ID、模型和评分版本，
明确下一次操作会新增哪些计算。能独立计分就只修计分，保留原失败状态并说明复算来源。
更换评分规则时用同一新版本重算对照。需要重提时先验证修复，再按授权范围决定。

### 已有预测与训练产物

独立评分任务中，已有 eval_step 文件或基线预测时，按[已有预测评分契约](references/saved-predictions.md)
解析与计分。Studio 的 `operation="score"` 在 CPU 评分所需步骤，复用 Solver 预测；
冻结 Reward 含视觉 Judge 时仍会调用 Judge。允许本地 CPU 评分时按该参考的「本地 CPU 评分交付」发布结果。
`iteration_context.json` 汇总目标、数据、step 对比、选模和反馈，供下一轮决策。

同权重兼容副本需要核对完整推理权重文件清单和 SHA-256。分片以索引为准，排除优化器和随机状态。
用 `product_versions` 保存两侧版本时，`summary.weight_files_sha256` 记录相同的文件名到摘要映射，
副本用 `parents` 的 `relation="serving_copy_of"` 指向原版本。回读核验映射和父边。LoRA 合并另保留适配器与基模来源。

### Studio 工作流

下列工作流参数适用于 Studio Init 和常规 SDK 评测。使用
`pyromind_common.platform.evaluation_core.EvaluationOptions` 校验业务参数，
通过 `pyromind_common.platform.evaluation.stage_evaluation` 冻结输入与工作流，
再用 `validate_workflow_dsl` 校验，由 `pyromind_common.platform.workflows.submit_validated_workflow` 提交。
独立 test 需要选模时传 selection_run_id 及已授权的 `ValidationSelection`，核对选中 checkpoint、
测试来源和训练、验证数据的隔离。parse_record 应支持 context.source=test，标识与 dataset_config 一致。

## 输入与评价标准

仅需预测或评分标准待校准时，可用 `mode="baseline_predictions"` 保留真实预测。样本只需稳定 ID、输入和媒体，配置写 `task_prompt` 和样本 JSONL 的 `baseline_dataset_sha256`。评分标准和视觉 Judge 在预测落盘后校准。需要确定性指标且已有 GT 和评分标准时按下列规则随 Init 评分。

用 `read`/`terminal` 直读 `/workspace` 下的测试集 JSONL，确认输入字段、GT、
媒体路径和代表性样本。媒体相对路径基于 JSONL 所在目录；不要重复设置数据集
目录为 `media_base_dir`。
读取 [输入字段与媒体映射](references/input-contract.md) 和
[GT 解析与 Rubric 配置](references/rubric-authoring.md)，
在当前工作区写出 `public_data/inference_dataset_config.json` 和
`public_data/inference_evaluation_config.json`。
写完评价配置后，按 Rubric 文档中所选 evaluator 的字段白名单逐项检查；
不同 evaluator 的字段不得混用，检查通过后再提交。

选择少量互不重复的评价维度，每项包含 name、criterion、weight、required 和 evaluator。
关键业务正确性高于格式要求。核心项可设 required，该项未通过时该样本的质量判定为不通过。
只评价能从数据和输出要求中确定的内容。GT 对照指标使用确定性 evaluator。
分类任务配置类别字段判等；要求结构化输出时检查 JSON；有框 GT 时按同坐标系配置 IoU。
读取 report.json / metrics.json 的 rubric_metrics：字符串类别有混淆矩阵、各类 Precision/Recall/F1
和 Macro-F1，框有总体 Precision/Recall/F1；关注业务关键类别的漏检、错放行和格式率、延迟。
未给出业务验收阈值时报告对照结果与差距，不将默认 rubric 通过阈值宣称为上线标准。

## 执行

只讨论方案或评价标准时，完成配置与说明即可。Studio 需要新预测时使用
`operation="inference"`，提供 `input_path`、`model_path`、
`dataset_config_path`、`evaluation_config_path`，参见
[执行契约](references/command-node-pipeline.md)。

Studio 工作流已选卡或仅用 CPU 时直接调用 `validate_workflow_dsl`，需要同时查看备选型号可传 `include_gpu_products=true`。写 DSL 前确需选卡时用 `get_available_gpu(purpose="workflow")`，跳过 Eval Jobs。平台 Eval Jobs 需要选卡时调用默认的 `get_available_gpu`，已知会话集群时传入完整的 `expected_cluster`。无可用 GPU 时工具会持续重查，资源恢复后从返回的 `gpu` 列表选择 `gpu_product` 并继续当前任务。仅查询即时状态时传 `wait_for_available=false`。返回的 `jobs` 表示平台 Eval Jobs 的访问状态。预检只读，Prepare 的基模评测通过 Studio Init 提交。
独立 SDK 客户端可用 `client.get_gpu_info(available_only=True)` 查询当前集群，返回项的 `display_name` 对应 `gpu_product`。

GPU 按任务实际需求选择：结合模型规模与精度、上下文长度、媒体分辨率和并发估算显存，
优先满足需求的最小卡型、最少卡数，并考虑平台资源可用性和排队情况。
明确填写 gpu_product、gpu_count；卡型须来自当前节点允许值，不沿用文档或旧任务中的型号。
不要默认使用 H200；仅在较小卡无法满足显存或必要性能要求，或用户明确指定时选用，
并简述选卡依据。样本量大不直接等于需要大卡，可通过分批、降低并发控制资源需求。

优先复用已确认的资源配置和本轮校验结果。需要确认卡型可用性时使用上述查询，缺少节点
资源字段时读当前节点定义或依据校验反馈补齐。正常准备只查看用户指定的数据与当前
会话文件，不扫描共享 `public_data` 或其他会话来统计 GPU 用法。
SDK 参数有具体缺口时定向读取对应参考，不先遍历源码或 schema，也不反复探测环境。

需要推荐模型时，合并当前集群 Clone Model 的实时候选与 `/workspace/models/` 已核实的缓存，
按任务、成本和可用资源推荐。复用本轮已核实的结果，文档示例仅供参考。

模型来源只写在 evaluation_config_path 指向的 JSON 的 model_source 中，不是提交参数。
storage 仅用于 Storage 中已有的模型文件，model_path 为其 Storage 绝对路径。
Storage 中没有目标模型文件时，使用 clone（Clone Model）或 download（Download Model）节点准备模型。
clone 时该字段为中心仓模型标识；download 时为外部仓模型名称，
download_source 支持 huggingface（默认）和 modelscope。
用户指定来源时遵从；未指定来源的模型标识先用 clone，由平台实时校验中心仓可用性。
中心仓不支持时说明原因并给出 download 选择，不静默切换来源，不维护固定模型名单。

`stage_evaluation` 冻结运行目录内的 workflow.py、脚本和配置，返回 `StagedEvaluation`。
用返回的 `workflow_path` 和 `name` 校验 DSL。需要同步画布时使用同一份冻结 DSL。
准备函数同时保存 `replay-declaration.json`，记录模型、输出和冻结资产的绑定。
将 `staged.replay_declaration_path` 与校验回执一起传给提交函数，由它绑定声明。
跨 terminal 沿用本轮的路径，不重新 staging，不重写 DSL 或固定评测集。
storage 使用 Inference → CPU；clone/download 在 Inference 前增加对应模型准备节点，
其 model_path 输出绑定 Inference.model_path，再连接 Inference.endpoint → CPU.param。
将已确认的 LoRA 适配器原路径填入 model_path，例如 Train 登记的 final_model，
或验证集选模记录中的实际适配器路径。评测配置的 model_source 写
`{"type":"checkpoint","kind":"lora","base_model":"/workspace/models/实际基模"}`。
已核验的 Train 工作流有明确 loader 时，填合并节点支持的同一 `model_type`。
准备函数将合并节点的输出连到 Inference，评分回执引用 Train 登记的原 adapter 路径。
不要手写评测 workflow.py 或通过另一入口重复提交；使用校验回执只提交一次。
无需在本机运行 GPU 推理；按 staging 契约发布冻结文件，不修改内置脚本，不传 script_path、model_profile、
output_schema 或 convert_format。不另提交工作流调试或正式工作流场景。
验证集选中的完整模型使用 `model_source.type="checkpoint"` 和 `kind="full"` 直接推理，
参见已有预测评分契约。不接受已有外部 endpoint 或自定义节点类型。

### 提交本次评测

提交前按[任务关联与等待约定](../workflow-execution/references/submission-context.md)
选择上下文并准备脚本和配置。Prepare Init 在同一提交命令里核对 SDK 写入的 `prepare-init.json`。受理后简报任务 ID 并结束本轮，等待 Runtime 通知。不要用 SDK、终端或工具反复查询任务、日志和产物。恢复后按通知的 `init_files` 或回执的 `output_dir` 读取实际产物，不自行拼接目录。仅评测时交付报告即结束。
通过 Studio 提交的 Project 评测使用匹配 project/task/attempt 的
`out_ids["evaluation"]` 关联回调和记录；实际工作流就绪后直接提交，调度字段不作为门槛。
保存提交调用返回的任务 ID 和状态并简报进度。Runtime 在终态回调后自动恢复，
核验结果并继续原目标中的剩余工作。仅已启动的 Project 任务需要更新执行账本。

`validated_workflow_path` 是校验工具返回的回执路径，原样传入。
`replay_declaration_path` 为准备阶段保存的声明文件路径。
Prepare Init 使用[实验准备的提交示例](../model-evaluation-preparation/SKILL.md#训练前-init)，传 `init_task_prompt=task_prompt` 并核对回执。
以下示例用于其他评测。Studio Project 评测按上述约定替换 `out_id`。

```python
import json
import os

from pyromind_sdk import PyroMindAPIClient
from pyromind_common.platform.workflows import submit_validated_workflow

out_id = json.loads(os.environ["PYROMIND_TASK_CONTEXTS"])["evaluation"]
with PyroMindAPIClient(max_retries=0) as client:
    task = submit_validated_workflow(
        client, validated_workflow_path, out_id=out_id,
        replay_declaration_path=replay_declaration_path,
    )
print(json.dumps({"task_id": task.task_id, "status": task.status}))
```

## 结果与恢复

平台 SDK 回执提供 task_id；调用方预先确定 run_id 和 staging.storage，并分别保存。
远端从实际 `output_dir` 挂载目录读取进度，按
[挂载进度参考](../data-processing/references/storage-progress.md) 调用 `pyromind_common.platform.progress.read_progress`；
本机没有挂载时，只使用当前清单仍列出的进度入口。
用户要求停止整个工作流时，用 `client.studio.stop(task_id)`。
成功回调后还需核对本次运行的实际产物。

### 读取一次进度

`output_dir` 使用提交时保存的真实挂载目录，按需读取一次，不循环等待。

```python
from pyromind_common.platform.progress import read_progress

snapshot = read_progress(output_dir, tail_lines=5)
print(snapshot.model_dump_json())
```

### 停止本次任务

仅在用户要求停止时，用已记录的 `task_id` 调用；返回状态是停止请求回执。

```python
from pyromind_sdk import PyroMindAPIClient

with PyroMindAPIClient(max_retries=0) as client:
    task = client.studio.stop(task_id)
print(task.task_id, task.status)
```

回调后直读 output_dir 下的 report.json 和 metrics.json，核对样本数、
成功 prediction 数、完成评分数、通过率及执行错误。平台成功且计划要求的执行产物可读时，
记录 Eval 执行完成。报告如实列出质量未达标、模型返回无效、评分覆盖不足
等结果及其影响。指标未达标时保留评测报告。在已授权的模型改进闭环中，结合训练指标、badcase 和数据分布决定下一轮实验并继续执行；需要范围外资源或用户独有业务取舍时再澄清。
实际执行失败或必需的产物缺失、不可读时，记录对应的技术原因。

主报告交接时附上可读取的计分依据、覆盖情况和相关选模证据。区分阶段看板与用户要求的独立附件。
按请求核验附件内容、可用入口和版本关系。交互网页还要核对样本覆盖、搜索与分页。缺失材料如实说明。

评测报告的**首选交付链接**是
产品记录已登记、与当前授权运行匹配的稳定报告入口（浏览器仍需有效 Storage 凭据）。
已有入口可作为 `stable_report_url` 交给 `read_progress`，从 `evaluation_report_url`
原样取得；在最终回答中用 `[查看完整评测报告](稳定链接)` 展示。仅有 UUID、目录名或
HTML 文件不证明报告 API 已登记，不能自行拼接稳定 URL 或承诺页内打标自动保存。
缺少已确认入口时，对读取结果 `artifact_paths` 中实际存在的 HTML 调用 `get_storage_url`，
原样交付其返回 URL，并说明这是只读预览；需要人工标注时使用 `label_studio_project`。
不要把容器路径当成用户可打开的地址，也不要编造任何下载链接。
若两类链接都不可用，交付 Storage 位置及汇总，明确报告暂不可在线打开。
报告入口不要求本服务登录或 JWT 验签；Storage 拒绝访问时应检查当前浏览器的 Storage 凭据。

`operation="resume"` 配合原 `resume_run_id`，input_path 不变，不再传模型或配置参数，复用冻结配置。
独立 test 从原 staging 读取 validation-selection.json；不重新选模或改写冻结选择证据。
已有 prediction 不重复请求，仅补发缺失 prediction；业务不通过不等于需要重新推理。
模型来源、模型引用、数据内容、配置或评测脚本变化必须新建 full 运行。
LoRA 合并失败后用新运行目录重新合并，沿用已登记的 adapter 和基模。
Storage 模型使用不可变版本；clone/download 恢复仍执行同一准备节点，由平台处理缓存，
只保证来源声明和配置一致，不承诺远端同名模型内容不变。
活跃任务需先停止，等待停止成功后再续跑；提交结果不确定时不要盲目重复提交。

## 人工打标与独立报告

已有 badcase 的人工打标交给 [label-studio](../label-studio/SKILL.md)，通过
`label_studio_project` 创建标注项目，保留样本、GT、预测和评分来源。
打标无需启动分布分析、重新评分或远端工作流。

用户明确需要全量分布统计或单独生成报告时，按
[独立产物契约](references/review-tasks.md) 使用 `operation="profile"` 或 `"report"`。
profile 统计数据分布，report 渲染已有结果，均使用 CPU，不调用模型。
评测报告内的独立复核运行仅用于用户明确选择该报告界面的场景，不能替代 Label Studio 打标。
rubric 变化后新建评分版本，保留旧结果和人工标注。

已知训练产物版本时可传 `source_checkpoint_version_id`。

## 研发成果固化

标准 Storage/checkpoint 评测在任务成功后自动归档重放声明；执行方案生成时直接复用已有
`runtime_candidate`。缺少生成声明的工作流按
[可重放绑定](../workflow-execution/references/replay-bindings.md)核对归档情况；
保留固定验证集、完整节点与脚本，不重新设计流程。
