---
name: model-evaluation-preparation
description: 仅用于用户明确要求制定实验计划、执行 Dataset 标注与复核、训练或模型改进、开展基模 Init 或规划下一轮实验。新 SFT 首批读前 50 行，给定数据目录时同批用 sdk_local 执行 python -m pyromind_common.platform.dataset_scan ROOT --preview（ROOT 换成该目录，勿先 ls）。未选基座时同批用 tool_search 查 get_available_gpu。验证 Init 后再读规划细节。
---

# 实验准备

仅检查数据、标注质量、训练可行性或索要 SFT 样例时，直接核查并交付结论或示例，不启动 Init 或创建计划。
查看原图使用主模型自身的视觉能力。仅跟随当前 `available_skills` 中的技能链接。

独立预检回合用 `plan_validate`，提供完整 `plan` 和 `entry_task_id`，本轮含 Train 时带上顶层 `training_method` 和 `route_evidence`。只说明静态检查结果与尚需核对的文件或回执，不保存或启动项目。正常保存直接使用计划工具，按返回的字段路径一次修正所有已知问题。

## 已有标注的 SFT 首次准备

仅限明确要求训练的任务。已有回执或输入不明确时，按后文对应段落处理。保留用户限定的模型、资源、划分和人工审核。仅规划时不提交。选好模型后按第 3 步审计输入，再执行第 4 至 6 步。收到已核验的 Init 回调前，不读规划细节、不提交训练计划。省略 baseline_run_id 只会绑定已有基线，不能启动 Init。
1. terminal 所有模式均执行 Bash。下列 Python 代码放入 `python - <<'PY'` 与独占一行的 `PY` 之间，不能直接以 from 或 import 开头。读技能时根据本文件的 grep 结果定位，不猜其他文件的行号。
   保持终端默认的会话目录，使用绝对输入路径。禁止先执行 `cd /workspace`，避免将清单写入共享目录或找不到报表脚本。数据目录先用 terminal 的 sdk_local 单条命令 `python -m pyromind_common.platform.dataset_scan ROOT --preview`。ROOT 替换为指定目录。首次预览与第 2 步资源查询同批发起，避免先列目录再逐个查资源。该命令覆盖根目录和一级子目录常见训练、验证 JSONL，返回相对路径、字段频次、各媒体列的数量分布。若 truncated、partial 或未列出明确指定的文件，再定向列出缺失清单并用 `preview_jsonl_schemas(root, files)` 抽查。不要用递归枚举的前一百项判定不存在其他版本。绝不遍历整个图片目录。**先排除 outside_root_rows 非空的媒体列和缺真值的候选**。这类清单不参与跨集审计、全量哈希或自动重定向。只在用户限定范围内检查带真值的同版验证清单，尤其是与训练图片同目录的配对版本。用户明确指定清单或划分不适用时须确认。少量样本核对任务、图像角色和顺序、标签、真实父路径与输入列。测试集保持隔离。预览仅用于选清单，正式审计会再次验证路径和内容。
2. 未指定基座时，随预览并行查询中心仓（sdk_query get_node_info，names=["CloneAndCacheModel"]）和 get_available_gpu(purpose="workflow")，已知集群附 expected_cluster。从返回的 model 枚举取适合当前模态和算力的少量候选。用 sdk_local 执行 `python -m pyromind_common.platform.training_data --check-bases 供应商/型号1 供应商/型号2`（替换为真实 ID），一次核验本地缓存的结构和权重。禁止递归扫描共享模型目录。与缓存核验同批抽看候选训练、验证清单每种图片数量各一条的输入、标签、图片顺序和真实父目录。已核对候选来源、模态和权重，且初查足以判断数据类型时立即提问，不要在选基座前分轮统计提示词或读遍图片。用 ask_user 提供少量适用候选、查看更多和自选。先选基座再启动 Init。用户已指定基座时跳过选型和询问，仅核验该模型。纯文字选项只传 questions，省略 presentation。单侧不可用时说明范围。训练参数留到规划阶段。
3. 图文 JSONL 先检查**两份清单各自的真实字段**。同名文件必须按目录区分。使用下面的 sdk_local 单命令优先完成跨集检查。优先选择同一输入版本且保留角色和顺序的训练、验证清单。若有原始、prepared、paired、Init 等多个版本，先交叉核对同一 ID 的图片个数、顺序、真实父目录和提示词。只检查样本 ID 或路径不同不能排除内容重复。模型输入包含系统指令时两侧都要核对。独立的模板单图不作为双图检测任务的负样本。若清单混合了单图模板与有序双图检测行，确认任务后直接对两侧原始 JSONL 使用下方的双图筛选选项。不要只删除重叠行，不要给源数据目录新增文件。
   `python -m pyromind_common.platform.dataset_scan TRAIN --validation VAL --media-root ROOT --media-field images --prompt-field prompt`
   直接使用 --preview 的 report_layout。absent 表示新会话还没有布局，--stage-box-init 会创建它。occupied 表示路径已占用，保留已有布局，按第 4 步准备。旧 SDK 缺此字段时仅用 Python 检查 Path("public_data/eval-report-layout.html").exists() 和 is_symlink()，不要对可选文件执行 ls。无需逐段阅读 dataset_scan 源码。仅当用户明确限定验证数量且未指定其他采样规则时，预览含 validation_selection 的 SDK 支持在 --select-images 命令中追加 --validation-count N。直接传原验证清单，按源文件顺序选前 N 条匹配记录，数量不足会报错。训练行数不受该选项影响。旧版 SDK 或其他采样规则另建本会话验证清单。后续完整审计、基线和各阶段评测始终使用同一份派生验证清单。
   **首次双图像素框预测 Init**。先看预览中各清单的 paired_images。训练侧需 system_prompt 为 uniform_nonempty，双方的 nonempty_text_answers 都应等于各自双图数（标签列为 answer 时）。同目录下训练清单缺指令时，检查数据根目录内是否有同源且带指令的训练清单，核对输入后再配对。--media-root 取两侧图片共同的数据根目录。预览不完整或缺少这些统计时核对原始字段。当已确认第一张为待检图、第二张为参考图、单图仅为辅助记录、输出为待检图原图像素框、共用唯一非空训练系统指令、双方都有文本 GT，且采用单卡挂载模型、默认生成参数和自动上下文长度，无 Thinking 要求或已有报告布局时，用下行**替代**上条审计和第 4 步。仅适用于需要先保存预测再定评分的任务。按当前选择替换路径、列名和 GPU。
   `python -m pyromind_common.platform.dataset_scan TRAIN --validation VAL --media-root ROOT --media-field images --prompt-field prompt --select-images 2 --copy-train-system --stage-box-init /workspace/models/ORG/MODEL --gpu-product GPU --reference-field answer`
   模型参数必须换为已验证的挂载绝对路径，不能只传仓库 ID。此处是 sdk_local 暂存命令，不会提交。沿用完整审计，核对全部图片同一正方形边长，生成原图像素对照布局，系统列保持映射并用同一指令暂存预测，GT 仅作报告对照。成功后核对 manifests、audit、init.context_source，直接用 init.workflow_path 和 init.name 执行第 5 步。无需再查 SDK 源码、量图、写布局或另跑预算。输入冲突先查明原因。自定义配置、其他布局或不满足条件时仍按下文分步准备。
   对含有明确辅助图记录的任务，如目标是输入两张有序图像进行对比且独立模板行不参与训练和评测，在上条命令附加 `--select-images 2`。此时工具将两侧 id 唯一的目标行写入本会话全新目录并回读验证，无需手写过滤或重复扫图。若训练有且仅有一个非空 system_prompt，验证侧缺此列且任务要求相同指令，同时显式附加 `--copy-train-system`。存在冲突时不能覆盖。
   双图顺序核对时直接读取 audit.first_pair 中两侧的行号、真实有序路径和 SHA-256。图片角色依据对应行的任务指令和原始字段判断。不要从样本 ID 猜测原始文件夹或重算已有哈希。
   核对返回的 manifests、排除数量、audit 的重复计数和完整摘要。选择了图像数量后按返回的原路径继续，训练用 train、Init 用 validation，禁止覆盖或再次改写。返回的 mapping 可直接传给 stage_prediction_init。Init 输入可用返回的绝对路径或当前会话的 public_data/ 相对文件路径，无需复制到数据目录。避免临时文件名或占位路径。只做只读审计时省略两个派生选项，两侧确有系统列才再加一次 `--prompt-field system_prompt`。不同媒体字段走以下只读函数。
   `from pyromind_common.platform.dataset_scan import audit_image_splits`
   `print(audit_image_splits(train, validation, media_root=root, media_field="images", prompt_fields=("prompt",)))`
   上例只适用两侧都有 images 路径数组和 prompt 列的情况。验证侧若为 media 对象数组且 url 是本地图片路径，显式加 `validation_media_field="media[].url"`。root 是用户指定的数据目录，先用 Path.resolve 核对两侧实际路径均在目录内，不扩大授权范围。即使是相对路径也要检查软链接终点。只含推理输入的 Init 文件可能没有标注、系统指令或使用旧挂载路径，优先检查同版带标注的验证清单。缺字段或路径越界时检查清单版本，不换根目录盲试。两侧有效文本不一致时先统一输入约定。按最终清单实际存在的输入列传 prompt_fields。Python 函数 `audit_image_splits(train, validation, ...)` 接收两个位置参数。命令行统一写 `TRAIN --validation VAL`。独立核对 GT、覆盖与 ID，测试集隔离。
   函数按图片内容、顺序和提示词汇总划分内重复、跨集同输入行和各位置共图计数。检查失败时不能宣称无重叠。区分共享辅助图和完整输入重复，先排除不属于目标任务的辅助记录，再核对最终用于训练和验证的清单。
4. 新建预测 Init 仅需一次 sdk_local 调用。未指定上下文长度时传 max_model_len="auto"，暂存时同步测量输入、预留输出（默认 1024）和余量。直接使用返回的 max_model_len，context_source=estimated 时说明为估算。不要另跑 plan_token_budget。用户指定长度时传原整数。
   仅直接评分或需要单独核算时运行以下预算示例。
   `from pyromind_common.platform.token_budget import plan_token_budget`
   `print(plan_token_budget(stage="Init", model=model, datasets={validation: limit}, fields=mapping, instruction=prompt, reserve=output_tokens))`
   传挂载模型目录、实际列映射、指令和生成条数限制（0 为全部）。直接评分用 stage="Eval"，无指令传空串。按返回值中 `suggested` 的 `max_model_len` 设置上下文，已为长样本输入预留约 15% 并另加输出。缺包时按估算继续并注明。实测放不下时核对模型上限，调整方案再测。保留用户指定值和已冻结配置。
   先确定评分方式。已有真值和明确的确定性评分规则时，直接按[训练前 Init](references/baseline-init.md#训练前-init)的 `scored=True` 示例暂存和提交，映射 `reference_field` 仅供评分，沿用相同的样本 ID、系统指令和评分规则做 checkpoint 对照。
   仅在用户只要预测、评分规则待定或需冻结 Reward 时，使用下列预测流程。用 sdk_local 暂存固定 JSONL，按实际列名映射唯一的 `id_field` 和输入。挂载模型使用 model_source={"type":"storage"}。提交后保留验证文件原路径和内容。
   新建预测 Init 使用下列函数。要求 Thinking 时先核对[响应解析与修复](../inference-evaluation/references/thinking-init.md)。task_prompt 必须传本轮已确认的非空任务指令，即使已映射 system_prompt_field 也不能留空。若 --copy-train-system 已确认两侧使用同一条任务指令，可直接读取验证清单首行对应的系统文本原样传入，并保留字段映射。多种系统提示时不能拿首行替代任务指令。无 Thinking 或其他生成参数要求且采用默认输出预算时省略 generation，保留自动并发选择。调整输出时传 generation={"max_tokens":output_tokens}。用户已指定的参数原样传入。配置有 system_prompt 列需映射 system_prompt_field，标注不得进入请求。
   Init 采用 [Eval 报告展示约定](../inference-evaluation/references/checkpoint-report.md#平台-eval-报告展示)。所有任务均根据样本与用户目标选择、调整或生成布局，已有布局适合时直接复用。普通图文展示原图和文字对照，定位任务再使用叠加绘制。有 GT 时另传 report_reference_field="实际标注列名"，只用于展示，禁止将答案拼进推理输入。
   `from pyromind_common.platform.evaluation import stage_prediction_init`
   `print(stage_prediction_init(source_path=validation, mapping={"user_prompt_field":"prompt","media_field":"images"}, model_path=model, model_source=source, task_prompt=prompt, gpu_product=gpu, gpu_count=count, max_model_len="auto"))`
   `stage_prediction_init` 返回字典。只需打印一次，按键读取 `result["workflow_path"]`、`result["name"]` 和 `result["replay_declaration_path"]`。若路径已经打印，直接沿用这份工作流，无需重新暂存。
5. 用 validate_workflow_dsl(dsl_path=workflow_path, name=name) 校验返回的工作流。仅本会话首次训练前的纯预测 Init，校验通过后单独用 platform 终端运行以下命令。两个参数依次填校验返回的 validated_workflow_path 和暂存返回的 replay_declaration_path，均用引号包住原路径。sdk_local 无凭证。直接评分或非首次预测按 [基线准备](references/baseline-init.md) 提交。
   `python - <<'PY'`
   `from pyromind_common.platform.workflows import submit_prediction_init`
   `submit_prediction_init(validated_workflow_path, replay_declaration_path)`
   `PY`
6. submit_prediction_init 自动绑定当前会话的 evaluation 回调，收到平台响应后打印任务号并核对 prepare-init.json。同一次提交不再另写 Python 查回执，不再调用 submit_validated_workflow。出现受理结果后立即结束回合，不再调用 read 或 terminal，等待回调。public_data/init/ 下没有这个回执。结果不确定或遇到 .prepare-init.claim 时按原 out_id 核对，不删除标记、不直接重投。收到已核验回调后核对预测和报告。有 `handoff_to_main` 时，先交回关键结果和文件路径供 Main 分析。否则按任务要求交付。技术路线确定后再按「可审阅计划」保存方案。用户明确要求先 SFT 再 RL 时，首轮只执行 SFT 与选模。在 plan.stages 登记禁用的 rl_after_sft 占位，并在 plan.next_steps 写明后续 RL。保存草稿后等待用户确认，不能直接启动。

## Dataset 标注与复核

Prepare 可单独处理无 GT 或缺标数据，无需先启动 Init 或创建训练计划。实验中的补标属于 `dataset` 阶段的 `clean_label`，只处理需要的部分。已有合格数据不要求重新打标。区分待复核的候选和正式训练导出。

- 候选生成用 `data-processing`。用 `sandbox_sample.py` 验证预打标小样，保留稳定 ID、原始媒体及分组清单。独立预打标需要平台全量时使用 `json.loads(os.environ["PYROMIND_TASK_CONTEXTS"])["data_preparation"]`，省略训练导出脚本和 `dataset_sample_dir`。保存真实任务号和输出目录，成功后核对 `processed.jsonl`。正式 Dataset 的 task/attempt 回执留给最终导出。
- 通过 `label-studio` 将 Storage 上的候选 JSONL 和 `source_images` 用字段绑定直接导入。按批次留存来源清单、`project_ref`、配置版本和产物路径。交付 `open_url` 后等待人工反馈。需人审才能继续的计划任务用 `record_plan_task` 记录 `blocked`、`next_action` 和 `evidence_paths`，等待期间不轮询。
- 用户请求同步或已完成复核时，核对原项目并按[导出标注结果](../label-studio/references/operations.md#导出标注结果)获取复核证据。未决样本留在原项目。按约定范围核验、划分并另存可用标注，保持固定验证集隔离。已有合格文件可直接引用。
- 恢复等待中的计划任务时，用 `record_plan_task` 将原 attempt 更新为 `in_progress`，重新读取当前任务上下文。需正式导出时用 `data-processing` 的正式 Dataset 流程校验小样、提交并核验产物，再登记完成。

## 信息是否足够

以用户目标决定需要确认的信息，不要求无关项：

- 目标与范围：这次交付什么、处理哪些数据，用户明确的资源或操作限制。
- 数据：实际位置、格式、可用字段与媒体角色；训练集和验证集的用途。
- 训练：基座来源、监督输入输出约定、预期模型产物。
- 评测：被评模型或预测、评测输入、GT 或评分依据；评分不能把答案混入模型输入。

用户已提供的信息直接使用。用 read、terminal 查看数据，用 read 读取 knowledge/ 文档；
Storage 路径使用 /workspace/<path>，不把 knowledge/ 拼成 Storage 挂载路径。
有限预览不能说明全量数据已经验证。只补齐当前决策所需的证据，足以执行或明确阻塞后即推进。
影响用户决策且无法查证的信息用 ask_user 确认。纯文字问题和模型选择只传 questions，省略 presentation。展示媒体时传有效的 presentation 对象，避免用空 URL 占位。
保留基模选择、样本审核与 Rubric 确认等用户决策。训练请求可进行数据核验和基模 Init。进入研发前，用户必须在界面确认本版计划。
遵守用户指定的方法、预算、审阅要求和停止条件。仅规划时交付预览，仅评测时交付结果，不扩大执行范围。
重开准备后保留历史计划，使用新任务 ID。仅在明确复用同一任务的已核验预测时核对旧回执。
新任务需独立的 Init 和预测回执，不沿用历史评分或授权。
参考[训练配置决策](../training-resource-config/SKILL.md)，将初始参数、阈值和资源估算写作建议，说明依据。仅把用户明确限制和产品要求写入 `plan.constraints`。

## 训练前 Init

选卡、暂存、提交和恢复按需读取 [基线评测与恢复](references/baseline-init.md)。未确定 GPU 型号时，用 get_available_gpu 查询。首次提交 Init 时只读核对 prepare-init.json，受理后等回调。状态不明时用 `client.studio.list_tasks_by_out_id(out_id)` 核对原 out_id 的全部匹配项，确认未创建后才能重投。

## 平台 Reward

已确认的完整确定性奖励可用 `rule_rl`。使用平台冻结包的 `rubric_rl` 可复用适用的已批准版本。新建或修订包时，按需查阅[逐例复核](references/reward-review.md)和[候选文件与计划绑定](references/reward-freeze.md)。

## 可审阅计划

- 编制计划前读 [计划字段、校验与示例](references/plan.md) 和 [节点目录](workflow-nodes.json)。数据分布用 distribution_analysis。上游产物在 tasks[].inputs 用 task_id 和 output_name 绑定。
- 训练前核验本会话 Init。每个 Train 的 training_validation 直接绑定固定的 baseline_dataset_path，选模任务沿用同一资源。只有训练读取器实际读取该验证集时才填 training_data.splits.val，不能再添加一份不同的验证资源作为 val。
- 使用 set_preparation_plan 提交完整 plan 和顶层 entry_task_id。本轮含 Train 时同时提交顶层 training_method 和 route_evidence，逐一核对各 split 与 Train 输入的绑定。仅在工具明确返回 repair_id 时按提示修订。用户在界面确认后才能启动。项目激活后通过 record_plan_task 记录当前尝试。仅旧版不支持结构化更新时保留会话内 `public_data/workflowPLAN.json`。
- 有研究假设时写入 plan.hypotheses，每条用 claim 描述。status 默认 untested，标记为 supported 或 refuted 必须在 evidence 提供实际样本、报告或运行引用。影响下一步的问题写入 plan.open_questions。平台失败本身不能推翻算法假设。
- 实验进入下一轮前读 [复评与迭代](references/iteration.md)，按用户授权使用 set_iteration_plan。保留停止条件和审核要求。
