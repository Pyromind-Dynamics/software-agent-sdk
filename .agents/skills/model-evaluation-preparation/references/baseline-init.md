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

训练计划以本会话已完成的基模 Init 为依据。当前输入、指令、基模足以推理即可提交；待定的评分标准使用 baseline_predictions 留存预测，基于本会话结果再决策。按 [inference-evaluation](../../inference-evaluation/SKILL.md) 走 `pyromind_common.platform.evaluation.stage_evaluation` → `validate_workflow_dsl` → `pyromind_common.platform.workflows.submit_validated_workflow`，在 Studio 创建 Init 任务并核对 SDK 回执。已提交的历史任务继续核对原回执。AVI 质检另读 [AVI 基线口径](../../avi-baseline-evaluation/SKILL.md)。核对基模标识、来源和权重；历史训练、合并模型或 checkpoint 只用于用户明确指定的对照。使用中心仓模型时按标识 clone。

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

已明确型号时直接做 `validate_workflow_dsl` 资源预检。尚未选卡时按 [inference-evaluation](../../inference-evaluation/SKILL.md) 调用 `get_available_gpu` 并传 `purpose="workflow"`，已知会话集群时传完整 `expected_cluster`。
仅规划时用 `wait_for_available=false` 查一次快照，暂无可用卡时继续准备。
尚未选卡且确需等卡时用 `wait_for_available=true` 等待可用资源，按结果继续执行。遇到访问或查询错误先排查修复。

普通 GT 对照可用 `agent_rubric` 直接评分。后续要冻结 Reward 并和 checkpoint 对照时，即使有 GT 也优先用 `mode="baseline_predictions"`、`task_prompt` 和 `baseline_dataset_sha256` 保存预测，冻结后复用原预测评分。`agent_rubric` 的 `init_task_prompt` 用于回执，不能代替推理请求中的系统提示。确保正式基线、训练及平台 Eval 使用同一系统提示、媒体处理方式，基线和 Eval 使用相同生成参数。基模生成预测，视觉 Judge 按 rubric 复核原图、逐条问题和预测。保留标签来源，区分机器预测与人工 GT，核对训练、校准与独立测试分组，保持原任务指令和输入图片。

必要输入齐全后直接准备；只有具体验证错误才定向查对应字段，不预先反复导出 schema 或源码。
新建预测 Init 时，stage_prediction_init 对单卡 H20、挂载的非量化小型 Qwen3-VL 稠密模型检查输入。显式图片列至少 128 行、系统和用户文本一致、每行图片数量与对应尺寸一致，且实测输入加最大输出不超过 4096 token 时，默认用 8 路请求。其他情况按原配置，默认 4 路。已传 generation 则不自动调整。workers 表示单个模型服务的请求并发，后续 checkpoint 复用 Init 的值。不能为提速降低输出长度、减少样本或改动已冻结的协议。
评测前按 [Eval 报告展示约定](../../inference-evaluation/references/checkpoint-report.md#平台-eval-报告展示) 选择布局。展示变更沿用已有预测。

要求 Thinking 的预测 Init，暂存前或收到格式失败回调时按[响应解析与修复](../../inference-evaluation/references/thinking-init.md)核对。

下面是首次 Init 的两种配置。已有 GT 和确定性评分标准时设 `scored=True`，先按[评分说明](../../inference-evaluation/references/rubric-authoring.md)选择评分器。示例演示区分大小写的文本精确匹配，按实际规则选择真值字段、评分项和大小写设置。仅生成预测时设 `scored=False`。冻结 Reward 沿用原流程。
新建纯预测 Init 优先按主文第 4 步用 `stage_prediction_init(max_model_len="auto", ...)`，无需另测预算。下例直接调用 `stage_evaluation`，只传用户指定或单独核算的整数长度，调整输出时同步设置 config 中的 generation.max_tokens。先按任务和划分汇总重复输入、媒体交集及示例，区分辅助图和检测输入，避免因一处重复中止并重扫全量图片。
`source_path` 是已核对的代表性 JSONL 绝对路径；`model_path`、`model_source`、
`task_prompt`、`gpu_product`、`gpu_count` 使用本轮已确认值。纯预测暂存必须提供非空任务指令，已映射系统提示列也保留这项。此例映射 `user_prompt`、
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
受理并核对成功后立即结束本轮。Pending 或 Running 是正常等待状态，勿调用 studio_task_status、sleep 或用终端轮询状态、日志和进度文件。Runtime 收到终态回调后自动恢复。恢复时按通知的 init_files 或回执的 output_dir 读取 report.json、predictions.jsonl，不重复推理。仅评测请求交付报告即结束。有 `handoff_to_main` 时，先将核验后的基线结果与产物路径交回 Main 分析，技术路线确定后再编制训练计划。写入失败时，按本会话已校验且被 Studio 接受的真实任务和 evaluation-definition.json 补齐 `{run_id, task_id, output_dir, source_path, task_prompt, purpose}`。输出和输入使用 /workspace 下的绝对路径，保留已有评分记录。Runtime 核验基线后继续原训练目标。

用真实预测对照任务契约和 GT，分开看训练示例与验证样本。标出评分器、参考答案或格式约定造成的误差。按核心能力的逐项表现给出**本轮**推荐路线、样本依据和复评条件；单一总分或少量样本不足以推断全量水平。

- 核心能力尚不稳定且可构造正确示范：选 SFT。按任务准备监督目标；需要推理示范时补齐有依据的 CoT，再训练、按同口径复评。后续可能使用 RL 写成复评后的决策条件。
- 基模已能生成有意义的候选且选择 RL 时，先读取 [rubric-elicitation](../../rubric-elicitation/SKILL.md)，包括可用代码评分的任务。已有完整、已确认的确定性奖励可复用为规则 RL；仅有 GT 或仍需设计匹配、阈值、权重、聚合时，先用真实预测定义、校准并冻结 rubric。评分实现按条目选 code、LLM 或混合。
- 关键证据缺失时指出哪项会改变路线，用最小补测或具体选择题解决。达到目标可结束。

用户给的样本足以推进目标时，按现有数据与资源准备并执行计划，注明小样本能验证的内容。基模评测后选择训练路线，再做数据清洗、训练、模型评测，并据 W&B 指标、badcase 和数据成分决定调参或定向合成，持续验证改进。范围内的修复和迭代沿用用户授权。

只有用户明确要求先 SFT 再 RL 时，首次计划在可执行的 SFT 与选模阶段之外，必须在 plan.stages 加入一个无任务的占位 `{"id":"rl_after_sft","kind":"train","name":"RL 奖励校准与训练","enabled":false,"placeholder":true}`。不要把它作为入口，不给它添加任务或资源。选模及报告均成功后，运行时才会发出奖励校准的规划通知。只提到可能尝试 RL、只要求评估是否适合 RL 或只要求 SFT 时，省略此占位。首次计划明确传 `training_method="sft"`。后续 RL 写入 plan.next_steps，待选点和奖励审批完成后另起迭代。不要把后续 RL 作为当前训练方式。用已核实的标准答案选 SFT checkpoint 时，在本轮计划里明确标签来源、匹配规则、指标和选优方向，登记完整参数的 GT Watch。不得让当前选点依赖选点后才审核的 Reward。若用户明确要求 SFT 也使用冻结奖励，先完成奖励审核和基线重评。
首次训练准备在本会话 Init 核验通过且路线确定后，用 set_preparation_plan 提交 training_method 和 route_evidence。默认省略 baseline_run_id，系统绑定本会话已完成的 Init。显式指定时只复制核验回执或 sdk_query(context) 中的 baseline_run_id，不填占位符或任务编号。规则 RL 复用已确认的完整确定性奖励。本次新定义的代码、LLM 或混合奖励在 rubric 冻结后以 rubric_rl 提交，Runtime 绑定本会话已批准的 Reward 包。明确的仅评测请求在报告处结束。
已有完整基模预测时，提交 rubric_rl 训练计划前核对基线重评分已完成，且 `reward_manifest_sha256` 与批准版本一致。缺少匹配分数时按[冻结和计划](../../rubric-elicitation/SKILL.md#冻结和计划)复用原预测重评分，等回执核验通过再提交计划。
