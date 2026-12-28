### 平台 Eval 报告展示

`/evaluations/runs/{id}/atif` 和 `/evaluations/runs/{id}/atifs` 的预览清单最多包含 **50 个 ATIF 文件**。多样本时，`atif_files`（绝对路径）和 `result_atif_paths`（相对输出目录的路径）必须引用同一批文件，每个文件最多 20 MB，合计最多 50 MB。超过上限时只抽样展示。全量样本仍要推理、评分并保存轨迹和预测，`num_samples` 和指标按全量统计。不要因预览超限重提评测。

Init 和 checkpoint Eval 共用报告布局。每个项目都由 Agent 根据用户目标、真实输入、GT、预期输出和评分项选择、调整或生成布局。首次评测前检查已有布局和内置模板，适合就复用，省略 `report_html`。拿到真实预测后再检查是否便于比较、排查错误。仅预测时分数留空，判分后自动填入。

任务名称不限定布局。图文选择题可将原图、题目和选项放在一起，对照标准答案、模型选择和判分。OCR 可并排查看原文与识别结果，文本问答可突出分项得分。只有定位信息有意义时才展示框、点或线。按样本和用户需要调整上述任意展示。

需要新建或调整布局时，包括用户在任意阶段提出展示要求时，直接用 write 或 edit 更新当前会话的 `public_data/eval-report-layout.html`，只写下述 HTML 片段。重新打开当前 Init 报告和登记新 Watch 时会读取它。沿用同一 Watch 的各 checkpoint、重试和已发布飞轮保留原布局。只改展示不重跑评测、不改评分规则，不要求用户另行确认。RSI 侧栏看板独立维护。

使用不超过 12,288 字符的闭合 HTML 片段。只写标题、说明、分栏和空数据位置。允许 section、div、h2、h3、p、strong、small、span，class 可为 panel、columns 或 stack。不要传入脚本、样式、事件、链接、图片地址、标识符、真实样本或预填分数。每个 data-eval 只用一次，至少有 prediction 或 comparison。

- input、reference、prediction 分别展示本条输入、可核验的 GT 和预测。用 media 安排一张或多张原图的位置，配合 prediction 等槽位展示文字结果。不要仅因有图就启用标注。省略 media 和 comparison 时，样本图片默认放在开头。
- 定位任务使用 comparison 展示原图、叠加及配对，不能与 media 同用。无可绘制数据时自动显示文字对照。显式指定 data-scale 或 data-lines 时保留定位视图，即使某条样本没有目标。核对图片顺序与坐标尺度，data-scale 默认为 1000。JSON 对象数组可提供 label、bbox、point、line、image_index（从 0 开始）。带 ref 和 box 标签的文本可用 data-lines 声明第二个四坐标框表示线段的类别，用逗号分隔。两坐标表示点。
- 对照标注是“序号. 类别 xyxy=[x1, y1, x2, y2]”且第一张为正方形待检图时，comparison 必须显式指定实际坐标上限。例如坐标为 640 × 640 原图像素，使用 `<div data-eval="comparison" data-scale="640"></div>`。按数据核实，不能用默认 1000 代替原图边长。
- 只允许 class 和 data-eval 属性，comparison 额外支持 data-scale 和 data-lines。每个聚合字段单独写，如 `<span data-eval="aggregate.micro_f1"></span>`。没有 data-metrics 属性。
- scores 显示本条总分、通过状态及 components，criteria 显示核验过的冻结标准，metrics 显示判分已有的数值指标。用 score.字段名、aggregate.字段名引用实际存在的单条、全量指标。用文字标明单位及范围。展示不计算评分，指标缺失时不得用估计值补齐。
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

独立评分任务中，已有 eval_step 文件或基线预测时，按[已有预测评分契约](saved-predictions.md)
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
