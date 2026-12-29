---
name: model-evaluation-preparation
description: 仅用于用户明确要求制定实验计划、执行训练或模型改进、开展基模 Init 或规划下一轮实验。新 SFT 请求先读前 45 行，并行浅查数据目录，验证 Init 后再读规划细节。
---

# 实验准备

仅检查数据、标注质量、训练可行性或索要 SFT 样例时，直接核查并交付结论或示例，不启动 Init 或创建计划。
查看原图使用主模型自身的视觉能力。仅跟随当前 `available_skills` 中的技能链接。

独立预检回合用 `plan_validate`，提供完整 `plan` 和 `entry_task_id`。只说明静态检查结果与尚需核对的文件或回执，不保存或启动项目。正常保存直接使用计划工具，按返回的字段路径一次修正所有已知问题。

## 已有标注的 SFT 首次准备

仅限明确要求训练的任务。已有回执或输入不明确时，按后文对应段落处理。保留用户限定的模型、资源、划分和人工审核。仅规划时不提交。选好模型并核对输入后，先执行下文第 4 至 6 步。收到已核验的 Init 回调前，不读规划细节、不提交训练计划。省略 baseline_run_id 只会绑定已有基线，不能启动 Init。
1. terminal 所有模式均执行 Bash。下列 Python 代码放入 `python - <<'PY'` 与独占一行的 `PY` 之间，不能直接以 from 或 import 开头。读技能时根据本文件的 grep 结果定位，不猜其他文件的行号。
   数据目录先用 terminal 的 sdk_local 单条命令 `python -m pyromind_common.platform.dataset_scan ROOT --preview`。ROOT 替换为指定目录。优先并行查模型资源。该命令覆盖根目录和一级子目录常见训练、验证 JSONL，返回相对路径、字段频次、各媒体列的数量分布。若 truncated、partial 或未列出明确指定的文件，再定向列出缺失清单并用 `preview_jsonl_schemas(root, files)` 抽查。不要用递归枚举的前一百项判定不存在其他版本。绝不遍历整个图片目录。**先排除 outside_root_rows 非空的媒体列和缺真值的候选**。这类清单不参与跨集审计、全量哈希或自动重定向。只在用户限定范围内检查带真值的同版验证清单，尤其是与训练图片同目录的配对版本。用户明确指定清单或划分不适用时须确认。少量样本核对任务、图像角色和顺序、标签、真实父路径与输入列。测试集保持隔离。预览仅用于选清单，正式审计会再次验证路径和内容。
2. 未指定基座时，一批并行查询本地缓存（local 模式 find /workspace/models/ -name config.json）、中心仓（sdk_query get_node_info，names=["CloneAndCacheModel"]）和 get_available_gpu(purpose="workflow")，已知集群附 expected_cluster。合并核对候选来源、模态和权重，用 ask_user 提供少量适用候选、查看更多和自选。先选基座再启动 Init。纯文字选项只传 questions，省略 presentation。单侧不可用时说明范围。训练参数留到规划阶段。
3. 图文 JSONL 先检查**两份清单各自的真实字段**。同名文件必须按目录区分。使用下面的 sdk_local 单命令优先完成跨集检查。优先选择同一输入版本且保留角色和顺序的训练、验证清单。若有原始、prepared、paired、Init 等多个版本，先交叉核对同一 ID 的图片个数、顺序、真实父目录和提示词。只检查样本 ID 或路径不同不能排除内容重复。模型输入包含系统指令时两侧都要核对。独立的模板单图不作为双图检测任务的负样本。若清单混合了单图模板与有序双图检测行，确认任务后直接对两侧原始 JSONL 使用下方的双图筛选选项。不要只删除重叠行，不要给源数据目录新增文件。
   `python -m pyromind_common.platform.dataset_scan TRAIN --validation VAL --media-root ROOT --media-field images --prompt-field prompt`
   对含有明确辅助图记录的任务，如目标是输入两张有序图像进行对比且独立模板行不参与训练和评测，在上条命令附加 `--select-images 2`。此时工具将两侧 id 唯一的目标行写入本会话全新目录并回读验证，无需手写过滤或重复扫图。若训练有且仅有一个非空 system_prompt，验证侧缺此列且任务要求相同指令，同时显式附加 `--copy-train-system`。存在冲突时不能覆盖。
   核对返回的 manifests、排除数量、audit 的重复计数和完整摘要。选择了图像数量后按返回的原路径继续，训练用 train、Init 用 validation，禁止覆盖或再次改写。返回的 mapping 可直接传给 stage_prediction_init。Init 输入可用返回的绝对路径或当前会话的 public_data/ 相对文件路径，无需复制到数据目录。避免临时文件名或占位路径。只做只读审计时省略两个派生选项，两侧确有系统列才再加一次 `--prompt-field system_prompt`。不同媒体字段走以下只读函数。
   `from pyromind_common.platform.dataset_scan import audit_image_splits`
   `print(audit_image_splits(train, validation, media_root=root, media_field="images", prompt_fields=("prompt",)))`
   上例只适用两侧都有 images 路径数组和 prompt 列的情况。验证侧若为 media 对象数组且 url 是本地图片路径，显式加 `validation_media_field="media[].url"`。root 是用户指定的数据目录，先用 Path.resolve 核对两侧实际路径均在目录内，不扩大授权范围。即使是相对路径也要检查软链接终点。只含推理输入的 Init 文件可能没有标注、系统指令或使用旧挂载路径，优先检查同版带标注的验证清单。缺字段或路径越界时检查清单版本，不换根目录盲试。两侧有效文本不一致时先统一输入约定。按最终清单实际存在的输入列传 prompt_fields，只传训练和验证两个位置参数。独立核对 GT、覆盖与 ID，测试集隔离。
   函数按图片内容、顺序和提示词汇总划分内重复、跨集同输入行和各位置共图计数。检查失败时不能宣称无重叠。区分共享辅助图和完整输入重复，先排除不属于目标任务的辅助记录，再核对最终用于训练和验证的清单。
4. 新建 Init 先按回答需求选择输出预算（默认 1024），用 sdk_local 测量后再配置工作流。
   `from pyromind_common.platform.token_budget import plan_token_budget`
   `print(plan_token_budget(stage="Init", model=model, datasets={validation: limit}, fields=mapping, instruction=prompt, reserve=output_tokens))`
   传挂载模型目录、实际列映射、指令和生成条数限制（0 为全部）。直接评分用 stage="Eval"，无指令传空串。按返回值中 `suggested` 的 `max_model_len` 设置上下文，已为长样本输入预留约 15% 并另加输出。缺包时按估算继续并注明。实测放不下时核对模型上限，调整方案再测。保留用户指定值和已冻结配置。
   先确定评分方式。已有真值和明确的确定性评分规则时，直接按「训练前 Init」的 `scored=True` 示例暂存和提交，映射 `reference_field` 仅供评分，沿用相同的样本 ID、系统指令和评分规则做 checkpoint 对照。
   仅在用户只要预测、评分规则待定或需冻结 Reward 时，使用下列预测流程。用 sdk_local 暂存固定 JSONL，按实际列名映射唯一的 `id_field` 和输入。挂载模型使用 model_source={"type":"storage"}。提交后保留验证文件原路径和内容。
   新建预测 Init 使用下列函数。采用默认输出预算时省略 generation，保留自动并发选择。调整输出时传 generation={"max_tokens":output_tokens}。用户已指定的参数原样传入。配置有 system_prompt 列需映射 system_prompt_field，标注不得进入请求。
   Init 采用 [Eval 报告展示约定](../inference-evaluation/SKILL.md#平台-eval-报告展示)。所有任务均根据样本与用户目标选择、调整或生成布局，已有布局适合时直接复用。普通图文展示原图和文字对照，定位任务再使用叠加绘制。有 GT 时另传 report_reference_field="实际标注列名"，只用于展示，禁止将答案拼进推理输入。
   `from pyromind_common.platform.evaluation import stage_prediction_init`
   `print(stage_prediction_init(source_path=validation, mapping={"user_prompt_field":"prompt","media_field":"images"}, model_path=model, model_source=source, task_prompt=prompt, gpu_product=gpu, gpu_count=count, max_model_len=max_model_len))`
   `stage_prediction_init` 返回字典。只需打印一次，按键读取 `result["workflow_path"]`、`result["name"]` 和 `result["replay_declaration_path"]`。若路径已经打印，直接沿用这份工作流，无需重新暂存。
5. 用 validate_workflow_dsl(dsl_path=workflow_path, name=name) 校验返回的工作流。通过后在单独的 platform 终端执行下例，使用校验回执路径和上一步 replay_declaration_path。sdk_local 无凭证。初次提交前不探测空回执或 SDK 源码。
   `import os, json`
   `from pyromind_sdk import PyroMindAPIClient`
   `from pyromind_common.platform.workflows import submit_validated_workflow`
   `with PyroMindAPIClient(max_retries=0) as client:`
   `    task = submit_validated_workflow(client, validated_workflow_path, out_id=json.loads(os.environ["PYROMIND_TASK_CONTEXTS"])["evaluation"], replay_declaration_path=replay_declaration_path)`
   `    print(task.task_id, task.status, flush=True)`
   `from pathlib import Path`
   `receipt = json.loads((Path("/workspace/agent-runs") / os.environ["PYROMIND_PREPARATION_CONVERSATION_ID"] / "prepare-init.json").read_bytes())`
   `assert str(receipt["task_id"]) == str(task.task_id), "核对已提交的原任务，勿重投"`
6. 在上面的同一条 platform 命令内核对 SDK 自动写入的回执。出现受理结果后立即结束回合，不再调用 read 或 terminal，等待回调。public_data/init/ 下没有这个回执。结果不确定时按原 out_id 核对，禁止直接重投。收到已核验回调后读本地结果和「可审阅计划」段落。用户明确要求先 SFT 再 RL 时，首轮只执行 SFT 与选模。按下文约定在 plan.stages 登记禁用的 rl_after_sft 占位，并在 plan.next_steps 写明后续 RL，奖励另行审核。保存草稿后等待用户确认，不能直接启动。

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
保留基模选择、样本审核与 Rubric 确认等用户决策。训练请求可进行数据核验和基模 Init。进入研发前，用户必须在界面确认本版计划。
遵守用户指定的方法、预算、审阅要求和停止条件。仅规划时交付预览，仅评测时交付结果，不扩大执行范围。
重开准备后保留历史计划，使用新任务 ID。仅在明确复用同一任务的已核验预测时核对旧回执。
新任务需独立的 Init 和预测回执，不沿用历史评分或授权。
提出训练参数或 GPU 资源建议时，读取 [训练配置决策](../training-resource-config/SKILL.md)，
按任务、模型、数据和资源给出依据，并写入待审阅计划；训练执行仍在 Project 创建后开始。

## 训练前 Init

训练后要比较 checkpoint 时，先选定一份与训练集没有重复模型输入的固定验证集。SFT、规则 RL 和冻结 Reward 的 RL 都遵循此约定。
同图不同问允许跨集，报告共图比例和泄漏风险。仅当用户明确要求在未见图片上评测时，另行核对图片隔离，调整划分前先确认。
从同一份标注数据划分训练集和验证集时，默认用同一套转换逻辑导出，保持字段名和类型一致。训练和评测各自映射所需字段。
基模 Init 和每个 checkpoint 都使用这份完整清单、相同输入映射和任务指令。Init 提交后保持清单原路径和内容不变。训练与评测共用数据时，提前核对两者的读取契约。
基模用于筛选训练错例的预测单独保存，不用训练集或其中的错例替换验证集。
若用户指定的基模评测集文件名为 `test.jsonl`，且用途是比较各轮候选，就按固定验证集使用，
不再对同一文件重复发起独立测试。明确要求留作盲测的数据不能参与选模。

给出数据和训练目标时，先核对任务、标签语义、输入输出和基模。抽取原始样本，区分模型在实际使用时能看到的输入、模型应独立产出的结果、仅供判分的标注。对照用户目标、原始标签和辅助目录。来源冲突或拟改变任务形式时，先用 ask_user 展示一个原始示例和两种可能的输出，请用户选择后再制作题目或提交 Init。例如，直接生成检测结果和在给定答案中选优衡量不同能力。目标清晰时沿用原任务，无须例行追问。不得从 GRPO、偏好数据文件名或示例脚本推断必须改成选择题。

选取有稳定 ID、覆盖典型和边界表现的代表样本，保留来源。按 Init 执行器要求将样本映射到输入清单；当前 inference-evaluation 使用 JSONL。有图像时核对媒体引用和角色。准备数据时一并核实输出挂载点的剩余空间。空间不足时保留现有文件，报告可用容量和受阻步骤。已挂载且可读的媒体优先直接引用绝对路径，仅生成新清单，避免为转换字段逐张复制。通过终端脚本生成 JSONL 时用 `print(json.dumps(row, ensure_ascii=False), file=out)` 逐行写入，避免嵌套命令的换行转义破坏 Python 字符串。出现模板图与待检图等配对素材时，先按样本 ID 对照原始标注、正式输入和两侧数据转换规则，核实模型实际接收单图还是图组，避免把辅助图当作独立待检样本。有独立测试集时保留其用途。图像在独立列表、对话只含 <image> 占位时，映射 user_prompt_field 与 media_field；messages_field 用于已包含实际媒体的结构化消息。只将用户指令和输入媒体送给基模，参考答案留给评分端。

训练计划以本会话已完成的基模 Init 为依据。当前输入、指令、基模足以推理即可提交；待定的评分标准使用 baseline_predictions 留存预测，基于本会话结果再决策。由 Main Agent 按 [inference-evaluation](../inference-evaluation/SKILL.md) 走 `pyromind_common.platform.evaluation.stage_evaluation` → `validate_workflow_dsl` → `pyromind_common.platform.workflows.submit_validated_workflow`，在 Studio 创建 Init 任务并核对 SDK 回执。已提交的历史任务继续核对原回执。AVI 质检另读 [AVI 基线口径](../avi-baseline-evaluation/SKILL.md)。核对基模标识、来源和权重；历史训练、合并模型或 checkpoint 只用于用户明确指定的对照。使用中心仓模型时按标识 clone。

用户未指定基模时，合并本轮集群缓存和中心仓候选。用 local 执行 `find /workspace/models/ -name config.json -print`。
中心仓优先调用 `sdk_query(operation="get_node_info", names=["CloneAndCacheModel"])`，读取 `nodes.CloneAndCacheModel.input.required.model[1].enum`。
仅当工具不可用时，用 terminal 的 platform 模式运行以下查询。sdk_local 只做离线校验与暂存，不提供平台凭证。

```bash
"$PYROMIND_SDK_PYTHON" - <<'PY'
from pyromind_sdk import PyroMindAPIClient
with PyroMindAPIClient(max_retries=0) as client:
    node = client.studio.get_node_info(names="CloneAndCacheModel")["CloneAndCacheModel"]
    print(node["input"]["required"]["model"][1]["enum"])
PY
```

缓存需核对来源、模态和权重完整性，排除历史微调产物。同一模型的同一版本、精度合并来源，优先复用完整缓存。
单侧查询失败时说明覆盖范围，继续使用已核实的候选。
按任务适配性、训练成本和可用资源排序，用 ask_user 推荐少量候选并说明取舍。还有候选时提供“查看更多模型”，
允许自选来源。无合适候选时说明缺口。等用户选定基模后再执行 Init。

已明确型号时直接做 `validate_workflow_dsl` 资源预检。尚未选卡时按 [inference-evaluation](../inference-evaluation/SKILL.md) 调用 `get_available_gpu` 并传 `purpose="workflow"`，已知会话集群时传完整 `expected_cluster`。
仅规划时用 `wait_for_available=false` 查一次快照，暂无可用卡时继续准备。
尚未选卡且确需等卡时用 `wait_for_available=true` 等待可用资源，按结果继续执行。遇到访问或查询错误先排查修复。

普通 GT 对照可用 `agent_rubric` 直接评分。后续要冻结 Reward 并和 checkpoint 对照时，即使有 GT 也优先用 `mode="baseline_predictions"`、`task_prompt` 和 `baseline_dataset_sha256` 保存预测，冻结后复用原预测评分。`agent_rubric` 的 `init_task_prompt` 用于回执，不能代替推理请求中的系统提示。确保正式基线、训练及平台 Eval 使用同一系统提示、媒体处理方式，基线和 Eval 使用相同生成参数。基模生成预测，视觉 Judge 按 rubric 复核原图、逐条问题和预测。保留标签来源，区分机器预测与人工 GT，核对训练、校准与独立测试分组，保持原任务指令和输入图片。

必要输入齐全后直接准备；只有具体验证错误才定向查对应字段，不预先反复导出 schema 或源码。
新建预测 Init 时，stage_prediction_init 对单卡 H20、挂载的非量化小型 Qwen3-VL 稠密模型检查输入。显式图片列至少 128 行、系统和用户文本一致、每行图片数量与对应尺寸一致，且实测输入加最大输出不超过 4096 token 时，默认用 8 路请求。其他情况按原配置，默认 4 路。已传 generation 则不自动调整。workers 表示单个模型服务的请求并发，后续 checkpoint 复用 Init 的值。不能为提速降低输出长度、减少样本或改动已冻结的协议。
评测前按 [Eval 报告展示约定](../inference-evaluation/SKILL.md#平台-eval-报告展示) 选择布局。展示变更沿用已有预测。

下面是首次 Init 的两种配置。已有 GT 和确定性评分标准时设 `scored=True`，先按[评分说明](../inference-evaluation/references/rubric-authoring.md)选择评分器。示例演示区分大小写的文本精确匹配，按实际规则选择真值字段、评分项和大小写设置。仅生成预测时设 `scored=False`。冻结 Reward 沿用原流程。
下例的 `max_model_len` 取自第 4 步选定的上下文长度，调整输出时同步设置 config 中的 generation.max_tokens。先按任务和划分汇总重复输入、媒体交集及示例，区分辅助图和检测输入，避免因一处重复中止并重扫全量图片。
`source_path` 是已核对的代表性 JSONL 绝对路径；`model_path`、`model_source`、
`task_prompt`、`gpu_product`、`gpu_count` 使用本轮已确认值。此例映射 `user_prompt`、
`images`；实际为结构化消息时将数据映射改为 `{"messages_field": "messages"}`。
下例可保存为 `public_data/init/stage.py`，在终端起始目录执行
`"$PYROMIND_SDK_PYTHON" public_data/init/stage.py`。
`Path.cwd()` 是宿主提供的 Conversation root；每次暂存（含重试）都用新 UUID，在 `inputs/` 和 `runs/` 下创建对应子目录。保留旧目录和文件，无需清理。
挂载模型用 `model_source = {"type": "storage"}`，绝对路径只传给 `EvaluationOptions.model_path`。

```python
import hashlib
from pathlib import Path
from uuid import uuid4
from pyromind_common.platform.evaluation import stage_evaluation
from pyromind_common.platform.evaluation_core import (
    DatasetMapping, EvaluationConfig, EvaluationOptions,
)
from pyromind_common.platform.preparation import LocalFiles, StagingDirectory

root = Path.cwd()
run_id = uuid4()
base = root / "public_data" / "init"
inputs = base / "inputs" / str(run_id)
inputs.mkdir(parents=True)
mapping = {"user_prompt_field": "user_prompt", "media_field": "images"}
if scored:
    mapping["reference_field"] = "answer"
    config = {"mode": "agent_rubric", "rubrics": [{
        "name": "answer", "criterion": "答案与真值一致", "weight": 1,
        "evaluator": {"type": "exact_match", "case_sensitive": True},
    }]}
else:
    config = {
        "mode": "baseline_predictions", "task_prompt": task_prompt,
        "baseline_dataset_sha256": hashlib.sha256(Path(source_path).read_bytes()).hexdigest(),
    }
dataset_config = DatasetMapping.model_validate(mapping)
evaluation_config = EvaluationConfig.model_validate({**config, "model_source": model_source})
for name, config in (("dataset_config", dataset_config),
                     ("evaluation_config", evaluation_config)):
    (inputs / f"{name}.json").write_text(config.model_dump_json(), encoding="utf-8")
options = EvaluationOptions.model_validate({
    "operation": "inference", "input_path": source_path, "model_path": model_path,
    "dataset_config_path": str((inputs / "dataset_config.json").relative_to(root)),
    "evaluation_config_path": str((inputs / "evaluation_config.json").relative_to(root)),
    "gpu_product": gpu_product, "gpu_count": gpu_count, "max_model_len": max_model_len,
})
staging = StagingDirectory.mounted(base / "runs" / str(run_id))
staged = stage_evaluation(
    options, files=LocalFiles(root), staging=staging, run_id=run_id,
    report_reference_field=None if scored else "answer",
    runtime_dir=root / ".agents/skills/inference-evaluation/scripts",
)
print(staged.name, staged.workflow_path.relative_to(root), run_id, staging.storage)
print(staged.replay_declaration_path)
```

执行参数只放在 `EvaluationOptions`；字段映射只放在 `dataset_config.json`；
`mode/generation/model_source` 放在 `evaluation_config.json`。仅预测型配置包含 `task_prompt` 和 `baseline_dataset_sha256`。
复用现有 `model_validate` 错误中的字段位置修正对应对象或文件，不混到另一层。

暂存成功后用返回的 `staged.workflow_path.relative_to(root)` 和 `staged.name` 调用 `validate_workflow_dsl`。暂存失败时先修正并重新生成工作流。仅在取得有效的 `validated_workflow_path` 后提交，名称沿用校验结果。`out_id` 来自 `PYROMIND_TASK_CONTEXTS` 映射的 `evaluation`。
Prepare Init 先于计划，没有计划任务 ID。提交和回调只用 `prepare-init.json` 跟踪 Init，激活前不读写 Project 执行账本。
提交时 `out_id=json.loads(os.environ["PYROMIND_TASK_CONTEXTS"])["evaluation"]`。暂存 UUID 仅用于定位目录和核对回执，不用作 out_id。复用原始 `task_prompt` 和 `replay_declaration_path`。
带 GT 的 `agent_rubric` 必须通过 `init_task_prompt` 提供原始指令才能生成回执；预测型 Init 以冻结定义为准。
首次提交前无需探测回执目录。用 terminal 的 platform 模式提交。受理后 SDK 自动写入 `prepare-init.json`，提交脚本只读核对，保留原回执。默认用途为 `training_plan`，用户明确只要评测时另传 `init_purpose="evaluation_only"`。

```python
import json
import os
from pathlib import Path
from pyromind_sdk import PyroMindAPIClient
from pyromind_common.platform.workflows import submit_validated_workflow

out_id = json.loads(os.environ["PYROMIND_TASK_CONTEXTS"])["evaluation"]
cid = os.environ["PYROMIND_PREPARATION_CONVERSATION_ID"]
receipt_path = Path("/workspace/agent-runs") / cid / "prepare-init.json"
with PyroMindAPIClient(max_retries=0) as client:
    task = submit_validated_workflow(
        client, validated_workflow_path, out_id=out_id,
        init_task_prompt=task_prompt,
        replay_declaration_path=replay_declaration_path,
    )
print(task.task_id, task.status, flush=True)
receipt = json.loads(receipt_path.read_bytes()) if receipt_path.exists() else {}
if receipt.get("run_id") != str(run_id) or receipt.get("task_id") != str(task.task_id):
    raise RuntimeError("Studio 已受理，请恢复原任务回执，勿重投")
```

提交状态不确定时，用 `client.studio.list_tasks_by_out_id(out_id)` 和回调核对本次任务。同一 out_id 可对应多个任务，确认未创建后才能重投。
受理并核对成功后立即结束本轮。Pending 或 Running 是正常等待状态，勿调用 studio_task_status、sleep 或用终端轮询状态、日志和进度文件。Runtime 收到终态回调后自动恢复。恢复时按通知的 init_files 或回执的 output_dir 读取 report.json、predictions.jsonl，不重复推理。仅评测请求交付报告即结束。写入失败时，按本会话已校验且被 Studio 接受的真实任务和 evaluation-definition.json 补齐 `{run_id, task_id, output_dir, source_path, task_prompt, purpose}`。输出和输入使用 /workspace 下的绝对路径，保留已有评分记录。Runtime 核验基线后继续原训练目标。

用真实预测对照任务契约和 GT，分开看训练示例与验证样本。标出评分器、参考答案或格式约定造成的误差。按核心能力的逐项表现给出**本轮**推荐路线、样本依据和复评条件；单一总分或少量样本不足以推断全量水平。

- 核心能力尚不稳定且可构造正确示范：选 SFT。按任务准备监督目标；需要推理示范时补齐有依据的 CoT，再训练、按同口径复评。后续可能使用 RL 写成复评后的决策条件。
- 基模已能生成有意义的候选且选择 RL 时，先读取 [rubric-elicitation](../rubric-elicitation/SKILL.md)，包括可用代码评分的任务。已有完整、已确认的确定性奖励可复用为规则 RL；仅有 GT 或仍需设计匹配、阈值、权重、聚合时，先用真实预测定义、校准并冻结 rubric。评分实现按条目选 code、LLM 或混合。
- 关键证据缺失时指出哪项会改变路线，用最小补测或具体选择题解决。达到目标可结束。

用户给的样本足以推进目标时，按现有数据与资源准备并执行计划，注明小样本能验证的内容。基模评测后选择训练路线，再做数据清洗、训练、模型评测，并据 W&B 指标、badcase 和数据成分决定调参或定向合成，持续验证改进。范围内的修复和迭代沿用用户授权。

只有用户明确要求先 SFT 再 RL 时，首次计划在可执行的 SFT 与选模阶段之外，必须在 plan.stages 加入一个无任务的占位 `{"id":"rl_after_sft","kind":"train","name":"RL 奖励校准与训练","enabled":false,"placeholder":true}`。不要把它作为入口，不给它添加任务或资源。选模及报告均成功后，运行时才会通知 Main 规划奖励校准。只提到可能尝试 RL、只要求评估是否适合 RL 或只要求 SFT 时，省略此占位。首次计划明确传 `training_method="sft"`。后续 RL 写入 plan.next_steps，待选点和奖励审批完成后另起迭代。不要把后续 RL 作为当前训练方式。用已核实的标准答案选 SFT checkpoint 时，在本轮计划里明确标签来源、匹配规则、指标和选优方向，登记完整参数的 GT Watch。不得让当前选点依赖选点后才审核的 Reward。若用户明确要求 SFT 也使用冻结奖励，先完成奖励审核和基线重评。
首次训练准备在本会话 Init 核验通过且路线确定后，用 set_preparation_plan 提交 training_method 和 route_evidence。默认省略 baseline_run_id，系统绑定本会话已完成的 Init。显式指定时只复制核验回执或 sdk_query(context) 中的 baseline_run_id，不填占位符或任务编号。规则 RL 复用已确认的完整确定性奖励。本次新定义的代码、LLM 或混合奖励在 rubric 冻结后以 rubric_rl 提交，Runtime 绑定本会话已批准的 Reward 包。明确的仅评测请求在报告处结束。
已有完整基模预测时，提交 rubric_rl 训练计划前核对基线重评分已完成，且 `reward_manifest_sha256` 与批准版本一致。缺少匹配分数时按[冻结和计划](../rubric-elicitation/SKILL.md#冻结和计划)复用原预测重评分，等回执核验通过再提交计划。

## 复评后的下一轮

每轮 Eval 后，根据选定模型的逐项表现、可用监督或奖励、剩余预算和目标重新选择路线。
SFT 冷启动后，模型已能产生有意义的候选且剩余质量差异可评分时，可转入 GRPO；
仍缺基础能力时继续 SFT，达到目标或停止条件时结束。用户要求先 SFT 再 RL 时，保留完整目标。若奖励依赖 SFT 选模结果，首轮可执行任务只列 SFT 和同一 Eval 阶段的选模，用禁用的 rl_after_sft 阶段保留待规划工作并在 plan.next_steps 中说明。选模成功后，在同一项目读取最优候选的真实预测并用 review_iteration_reward 提交校准结果。审核通过后再保存下一轮。不要把尚缺输入的 RL 任务放入首轮，也不要在 Train 阶段放选模任务。

进入 RL 时读取 [rubric-elicitation](../rubric-elicitation/SKILL.md)。复用适用的已确认奖励，
或使用本轮选定模型的真实预测完成定义、逐例复核和冻结。记录来源模型、checkpoint、
评测 run、预测摘要和样本用途；已有合适的校准预测直接复用，缺失部分才补推理。
独立测试集保持测试用途。

奖励就绪后，在同一 Project 内按实际需求规划下一轮。已验证的带标注 JSONL
可由 Train 直接读取时，使用 Train → Eval，将 source_batch 绑定到训练文件资源，
training_data.splits.train 指向同一文件。固定验证集独立绑定，不能作为训练批次。
需要清洗、转换、标注或筛选时使用 Dataset → Train → Eval，按本轮 reader 与 Reward 约定导出；
Train 绑定选定的模型产物，LoRA 同时保留对应基模；Eval 使用同版 Reward、同一评测集
比较本轮起点和 RL 候选。奖励变化时按 [Reward 复核与基模重评](../rubric-elicitation/SKILL.md#冻结和计划) 绑定新版本和对应基线。
新轮次使用新的阶段和任务 ID，保留已有计划、任务状态和产物；技术修复递增原任务 attempt。
已有 Project 的当前工作结束后，用 `set_iteration_plan(plan, entry_task_id)` 保存下一轮计划，
展示本轮数据和参数变化，结束回合等待用户在 UI 确认。确认前不提交新任务；确认后 Runtime
切换执行上下文，保留旧计划和结果。版本记录中的 new_iteration 不会创建执行任务。
计划记录切换依据、模型来源、奖励版本和本轮停止条件，沿用范围内的训练授权。
SFT 下一轮要求重新跑基线时，新增启用的 init 阶段和 bench 任务，将 entry_task_id 指向它，绑定本轮基模和原验证集，留空该阶段的 stage_executions。确认后按[已激活 SFT 项目重新执行 Init](../inference-evaluation/SKILL.md#已激活-sft-项目重新执行-init)提交。复用旧基线时直接从后续任务开始，或在 stage_executions 中明确绑定原 Init。
同轮更换数据、训练配置或验收范围时，用 `set_iteration_plan(revise_current_round=true)`
提交剩余完整计划，使用新任务 ID 和已核验资源，保留历史并等待界面确认。台账备注不能更改审批。
SFT 提交前发现绑定的训练文件与目标不符时，用 record_plan_task 标为 blocked，next_action 传入含 status=check_failed、reason 和 evidence 的对象，写清实际差异。
当 sdk_query(context).iteration.next_action 为 verify_training_data_revision 时，绑定核验通过的新训练文件，保留原 Init 和验证集，按同轮修订保存待确认计划。查重未通过时先核对原回执。没有平台任务时无需用户取消训练。
冻结 GRPO 提交前若仅需调整读取字段、媒体映射或 collator，按 sdk_query(context).iteration.training_reader_revision_requirements 同轮修订，沿用已批准的 Reward、基模和实际交付的数据，确认后重新做小样校验。
冻结 GRPO 的 Train 在 `training_data.splits` 声明训练 reader 实际读取的文件，并填写实际字段和 collator。
仅 Watch 评测读取验证集时，`splits` 只写 `train`，保留 Train 的 `training_validation` 输入和选模对同一固定验证集的引用。训练 reader 也读取验证集时再加 `val`。
仅在用户要求分组隔离时填写 `group_fields`，只用标量业务字段，不填图片列表。仅验证时报告依赖验证结果，省去独立测试及其依赖。

## 可审阅计划

保存计划前比对 Init、SFT 读取器和 checkpoint 的实际输入，核实记录数、媒体数量与顺序。用已核验回调的 baseline_dataset_path 绑定 Init 验证集，缺失时再用 sdk_query(context)。
预测型 Init（baseline_predictions）在未映射系统字段时会把 task_prompt 注入 system 消息。SFT 使用分列数据时，先核对 system_prompt_field。若缺失，另存训练清单，逐行补入同一系统指令并核对其余字段、顺序和总数不变。计划中训练资源和 splits.train 均指向核验后的新文件，train_fields 增加 system_prompt_field。保留原文件与固定验证清单，已有等效系统消息时不重复添加。
普通 SFT 若要写训练步数或保存间隔，在保存计划前用实际训练行数、每卡微批、梯度累积和数据并行度核算。可在已有的 sdk_local 数据检查中使用 [训练资源配置](../training-resource-config/SKILL.md) 的 estimate_sft_schedule。训练条数、图像数、优化器更新步数分开记录。选模覆盖与算力允许时把保存点均匀分布在训练中，避免只在结束时评测。不要改动用户给定的保存间隔。
goal、resources、stages、tasks、edges 和 constraints 放在 plan 对象内，entry_task_id 与 plan 同级。
首次准备信息足够后调用 set_preparation_plan。训练任务先确认本会话已核验 Init，仍有 training_init 提示时按其 next_action 继续。提交计划时先填顶层 `entry_task_id`（第一项可执行任务的 ID），再填 `plan`。无需保存 Checklist、
证据 ID、ready 标记或版本号。只规划用户需要的后续业务阶段。

[节点目录](workflow-nodes.json) 是可选节点、任务类型的唯一来源。用 read 读取 `.agents/skills/model-evaluation-preparation/workflow-nodes.json`。文件顶层是对象，遍历其中的 `workflow_nodes` 数组查看阶段和任务。
stage.kind 选择节点 id，task.kind 选择该节点的任务 id，task.stage_id 引用 stage.id。任务可省略 completion_conditions。填写时每项必须同时给出非空 kind 和 description，例如 `{"kind":"artifact","description":"已登记全部保存的 checkpoint"}`。
Dataset 的格式转换、字段映射、清洗或标注均使用 `clean_label`；Train 使用 `train_run`，Eval 结果汇总使用 `analysis`。任务类型校验失败时按目录能力说明修正后重提，类型名不匹配不代表能力缺失。
从交付物反推每项决定所需的证据。外部资源用 `resource_id`，上游产物在 `tasks[].inputs` 用
`task_id` 和已声明的 `output_name` 引用。`edges` 只连接阶段。每个任务至多声明一份
`kind="report"` 主报告，其他输出按实际类型声明。

在 `tasks[].inputs` 中，原始批次用 `source_batch`，训练基模用 `base_model`，固定验证集用 `training_validation`。
仅用户明确要求独立测试时使用 `eval_data`。记录标签来源、划分策略与验收条件，训练样本与评测数据分开。

正式实验计划需要分析训练集覆盖、合成偏差或适用性时，在 Dataset 安排独立的 `distribution_analysis`。
已有训练集可直接作为入口资源。合成或清洗后分析时，输入引用 `clean_label` 的正式训练导出，小样流程保持不变。
分析任务输出 `distribution_stats`（`kind="annotation"`）。若训练决策依赖分析，Train 同时引用原训练文件和该统计结果，
统计仅供决策，不传给训练器。仅做分析时无需规划转换、训练或模型评测。

训练前 Init 已在 Prepare 留存。训练后的评测和汇总共用一个 `kind: "eval"` 阶段，下游任务用 `tasks[].inputs` 表达依赖。未实现节点不启用。
每轮 Train 必须评测所有保存的 checkpoint，即使只有一个。新建计划和新一轮计划都用同一个托管 Watch 选模流程，包含已经冻结 Reward 的项目。已批准的历史计划沿用原任务与回执。

1. Train 的 `inputs` 用 `training_validation` 引用固定验证集。有 Prepare 基线时，用 `resource_id` 直接绑定基模 Init 实际评测的 `dataset_path`，选模任务引用同一个资源 ID。没有基线的项目也可引用 Dataset 产物的 `task_id` 和 `output_name`。Train 输出声明 `kind: "model"` 的模型产物。
2. 每轮 Train 只规划一个选模任务，绑定 Train 模型产物和同一验证集，输出 `selected_model`（model）和 `selection_report`（report）。可提交 `model_eval`，Runtime 会在审批前将 Frozen Reward 选模规范为带 `checkpoint_source` 的 `analysis`。准备阶段只声明依赖。计划生效后，由执行阶段在每次提交 Train 前登记 Watch。Runtime 为每个 checkpoint 调用平台 Eval，使用同版已批准的 Reward，收齐结果后按验证集选模。不要按 step 拆分计划或手动创建额外的 Studio 推理任务。
3. 仅当用户明确要求独立测试时，另建 `model_eval`，引用选模任务的 `selected_model` 和单独留出的测试集。每个独测任务只绑定一个模型，输出一份 `evaluation`。需要和基模对照时，在同一 Eval 阶段为基模单列一个 `model_eval`，依赖选模报告，使用同一测试集、生成参数和评分器。两份回执齐全后按样本 ID 比较。测试分数不得参与选模。
4. 冻结 Reward 评测的聚合指标为 `mean_overall_score` 和 `pass_rate`。当且仅当逐条 `passed` 定义为答对时，`pass_rate` 对应准确率。在计划中写明业务指标与平台字段的对应关系和选模方向。

以下为选模任务的 `inputs` 示例，对应 Train 输入 `{"name":"training_validation","resource_id":"val_set"}`。引用 `final_model` 用于关联训练任务，每个 step 仍使用自身 checkpoint 推理。

```json
[
  {"name": "checkpoint_source", "evaluation_role": "model", "task_id": "train", "output_name": "final_model"},
  {"name": "eval_dataset", "evaluation_role": "dataset", "resource_id": "val_set"}
]
```

SFT 任务用 `training_data` 声明实际训练输入。下例中 Train 同时读取训练集和验证集，答案列名为 `response`。
Dataset 尚未生成的输入也填写约定的绝对 `/workspace/...` 路径；存在性在依赖完成后核验，不填“由 Dataset 产出”等描述。

```json
{"splits":{"train":"/workspace/datasets/run/train.jsonl","val":"/workspace/datasets/run/val.jsonl"},"train_fields":{"image_field":"images","user_prompt_field":"user_prompt","assistant_response_field":"response"}}
```

`train_fields` 对应实际训练读取字段；消息格式用 `{"messages_field":"messages"}`。
校验脚本统一按实际输入判重，含图片顺序、系统提示和对话历史，忽略 ID 和最终答案。仅按用户明确要求用 `group_fields` 追加业务分组隔离。
提示字段按实际读取器配置，可省略或留空，不补造问题。自定义 collator 使用独立图片列时，声明 `collator_entry` 与 `message_media="top_level"`，并在 Dataset 的 `run_pipeline_locally` / `prepare_pipeline` 中传相同 `message_media`。
该配置核验结构和实际提交入口，不执行任意自定义 collator，也不替代模型 processor 的训练兼容性试跑。
`training_data.splits` 只声明训练实际读取的划分，val/test 可省略。仅 Eval 读取验证集时，Train 仍在 `inputs` 引用 `training_validation`。已有数据由 Runtime 在 Prepare 只读校验；
通过后可直接规划 Train → Eval。需要清洗、转换、标注或重切分时保留 Dataset，
Train 声明处理后的文件，待上游产物就绪后在训练提交前校验。校验失败时依据错误修正数据或读取配置。
无论是否经过 Dataset，提交时都会按实际训练输入重验；旧的校验记录不能替代它。
经用户确认的训练重采样需在 `training_data` 中声明 `allow_train_oversampling=true`；仅允许训练集内重复，val/test 仍须唯一且隔离。Dataset 导出应保持计划约定的读取字段；变更读取格式需重新核对训练配置。

### 比较结果的依赖

假设训练刚结束、还没有成绩，检查哪些结论会被提前发布。若 `analysis` 需要比较两份报告，
在汇总任务的 `inputs` 中引用各自的结果。例如下游需要两份名为 `candidate_report` 的主报告：

```json
[
  {"name": "first_result", "task_id": "eval_first", "output_name": "candidate_report"},
  {"name": "second_result", "task_id": "eval_second", "output_name": "candidate_report"}
]
```

只引用实际需要的结果。选模还需可追溯的候选模型来源，正式评测消费选中的模型，
最终比较引用选模依据与对照结果。动态候选按实际保存清单和托管回执核对，避免预填
未知步骤或重复创建托管任务。把候选范围、比较依据和必要的覆盖要求写进计划。

### 计划与执行

计划写明目标、真实输入、已确认约束、任务目的与交付物；训练读取字段供数据校验使用，其余节点构造器、DSL 参数等实现细节留到执行时决定。
根据当前阶段需要的证据推进。已有路线、评分标准和资源估算时，将剩余接口、容量和环境不确定性列为执行检查，继续提交计划；仅为解决具体错误或会改变路线的问题补查文件，不把完整训练环境实测变成规划前置条件。
entry_task_id 选择首先执行的任务，它必须通过 resource_id 引用有实际位置的资源。
重要信息放入 constraints 或任务 description，不再复制另一份 facts。

资源 ID 由计划命名。中心仓模型用 model_registry_id，Storage 资源用 storage_path。下游通过引用绑定同一资源或上游产物。

最小示例（数据准备）：

```json
{
  "plan": {
    "goal": "整理训练数据并交付校验报告",
    "resources": [{"id": "data", "name": "原始数据", "storage_path": "/workspace/datasets/source.jsonl"}],
    "stages": [{"id": "prepare", "kind": "dataset", "name": "数据准备"}],
    "tasks": [{
      "id": "clean", "kind": "clean_label", "stage_id": "prepare", "name": "整理数据",
      "description": "按已确认约定整理数据，交付 messages JSONL 和统计报告。",
      "inputs": [{"name": "source_batch", "resource_id": "data"}],
      "outputs": [{"name": "train_messages", "description": "训练文件与报告路径"}]
    }]
  },
  "entry_task_id": "clean"
}
```

提交计划后向用户概述方案，等待用户在界面确认。确认后 Runtime 派发 Project 入口并装配执行工具。
Project 激活后使用 `record_plan_task`，按 `plan_sequence`、`task_id` 和 `attempt` 更新单个任务。Runtime 从平台回执关联任务 ID，负责登记训练模型、托管 Eval 结果和报告。仅旧版不支持结构化更新时，保留会话内 `public_data/workflowPLAN.json` 的当前计划头，按任务 ID 更新 `runtime.tasks`。
执行中按任务 ID 记录当前 `attempt` 和实际执行状态。
例如，任务 `clean` 核验执行产物后，记录 `business_status: "completed"`、当前 `attempt` 和 `verified_outputs`。产物按计划声明的名称记录已核验的绝对路径。
例如 `"verified_outputs": {"train_messages": "/workspace/run/train.jsonl"}`，每个值只能是 `/workspace/` 绝对路径字符串，不能嵌套对象。
条数、哈希等元数据另存证据文件，在 `evidence_paths` 中记录文件路径。
执行产物就绪即可推进依赖任务，报告独立登记；继续或重试复用原子会话及已有产物。
平台登录凭据使用当前运行环境，不写入计划、数据或报告。
WORB 默认由 `PyroMindWandbConfigBuilderNode.wandb_api_key="Auto-fill"` 使用执行账号的 Key，
准备阶段不要求用户提供 Key，也不把 Key 作为 Init 或计划创建的前置条件。
用户明确提供其他 W&B/WORB Key 时，可在训练阶段按授权填写 DSL 和节点配置，
不要求另建 Secret、改配环境变量或重复授权。配置遵循
[工作流生成](../generate-workflow-dsl/SKILL.md)，不能把归档脱敏理解为禁止已授权的执行配置。
准备阶段只记录用户指定的使用方式，不将真实 Key 写入计划、数据或报告。
