---
name: rubric-elicitation
description: 首轮或后续轮次进入 RL 时的奖励标准入口，包含代码、LLM 和混合评分。核对已有奖励契约，或用当前选定模型的真实预测定义、校准 rubric 并冻结 Reward 包。
---

# Rubric 沟通

每轮进入 RL 时读取本 Skill，确定奖励标准和评分实现。SFT 后转 RL 使用选定 SFT checkpoint 的预测作为本轮校准依据。GT 提供参考答案；rubric 定义如何匹配、判定、加权和聚合。确认 GT 可靠，仍不等于已确认奖励标准。

完整监督轨迹通常适合 SFT，尊重用户明确指定的范式。`rule_rl` 用于复用用户已明确指定或此前已确认的完整确定性奖励实现，连同阈值、权重和边界处理；核验其适用于本次任务后沿用。只有 GT，或仍需 Agent 设计奖励标准时，按下文用真实预测定义、校准并冻结 Reward，以 `rubric_rl` 提交。

rubric 的评分实现可以是 code、LLM 或混合。规则可准确判断的条目使用 code；代码评分也通过逐例校准确认其符合业务目标。已有适用的冻结版本直接复用，范围内的训练重试和技术修复不重复请求训练授权。

## 从 SFT 选出的 checkpoint 校准奖励

当用户要求先 SFT 再 RL 时，读取已登记选模报告，按 selected_step 和平台 Run 核对胜出模型。优先用 sdk_query(operation="checkpoint_status") 或 eval_inspect(run_id=...) 返回的 predictions_path 读取胜出 Run 的真实预测。需要时从同一项目正式比较报告中核对 selected_model 及 reports 对应条目。不要猜测目录、遍历其他 Run、从预览 HTML 还原预测或重跑推理。按固定验证集 ID 对齐真值，独立测试集不参与校准。沿用训练集指 RL 的训练输入，除非用户另有要求，校准使用选模 Run 的真实预测和对应验证样本即可，不要求训练集预测或训练集另有 id 列。

对按 ID 绑定的双图像素框检测，先核实待检图、模板顺序及 images、system_prompt、prompt、answer 字段。确定性 scorer 采用下方 [ReviewCards](scripts/review_cards.py) 生成初稿。使用本轮已核验的原始训练和验证 JSONL。一次完成两组全量预测评分、训练行解析和批量接口抽查，无需重写拼图或遍历逻辑。用本轮候选模块提供回调，保留隔离校验、真实训练字段和边界测试。不要读取独立测试集。

```python
from review_cards import ReviewCards

cards = ReviewCards(init_dir, comparison, predictions_path)
if cards.task_prompt != task_prompt:
    raise ValueError("请保留已核验的 Init 指令")
scores = cards.calibrate_pairs(train_path, validation_path, parse_record=parse_record,
    score_case=score_case, studio_reward=studio_reward)
# 根据两侧实际分数、输出格式和错误类型选择代表样例。两个回调返回 [(类别, 原图像素 xyxy), ...]。
for key, title in chosen.items():
    cards.add_detection(key, title=title, scores=scores,
        reference_boxes=reference_boxes, predicted_boxes=predicted_boxes)
print(cards.save(new_revision))
```

仅在 sample 与验证行一致、预测均完整、studio_reward 接收 cases 参数时使用。其他情况按下方通用接口制卡，不丢弃失败预测。保存后按原流程逐条复核、冻结。

## 定义和校准

配置 `agent_rubric` 的 GT 解析、`reference_path` 或确定性 evaluator 时，用 `read` 读取 `.agents/skills/inference-evaluation/references/rubric-authoring.md`。Reward 复核批次按下文的逐例协议生成。

- 先写清模型实际看到的输入、应独立返回的内容和评分端持有的参考信息。若用户的任务与数据含义冲突或需要改写输出形式，在 Init 前用 ask_user 展示差异并确认。不要把业务目标改成更容易打分的代理任务。
- 等本轮真实预测返回后再定稿。对照原始标注、典型预测和边界错误，解释每个维度衡量的能力、允许的差异、漏答与重复如何处理，并检查得分能否区分不同质量的输出。用少量对照例验证排序是否符合预期，对照例不得冒充真实预测。分数全相同需说明原因。能唯一判定对错的任务可以只用一项，避免同一个错误被重复扣分。
- 从业务目标推导维度和容差。目标检测可对目标做一对一匹配，比较类别、区域重叠、漏检和误检，根据标注精度和真实偏差提出容差，不能要求坐标字符串完全相同。其他任务按自身目标设计。
- 按用户预算选取典型、边界及失败 case，标明校准和独立测试用途。使用本轮选定模型的真实预测，记录模型与 checkpoint、run_id、task_id、predictions_sha256 及样本 ID。首轮来自 Prepare Init，后续轮次优先复用该模型的校准或验证预测；仅有独立测试预测时，另取校准样本补推理。生成端只用任务描述和选定图片，case 说明只给评分端。
- 把质量标准拆成可独立判断的条目。规则能准确判断的条目用 code，需要语义判断的条目用 LLM。只调用有宿主授权的模型，记录固定模型版本和判分 schema。LLM 判分时，给每项列出有明确边界的等级，让模型选一个，由评分代码把等级映射到分数。
- 实际运行候选 reward.py，记录每项机器选择、理由、聚合总分。预测能对应原样本且可评分时，直接提交逐例复核。保留空答、截断、重复和格式错误的原始输出，按规则判分；仅在缺少推理证据或用户要求比较生成配置时重新推理。业务口径使用互斥选项澄清。独立测试集保留到最终评测。

### 先展示候选评分标准

先让用户看懂任务目标，再逐行比较候选维度、判断标准和权重，最后说明设计依据及总分规则。用 `rubric.json` 的现有字段组织这张表，维度数量和权重随任务与证据确定。

- `expected_output`（最多 1000 字）用中文完整说明给模型什么输入、需要它完成什么、输出要包含哪些内容，以及用户如何判断任务完成。原始指令保存在 `task_prompt.md`，展示时用业务表述。
- `items` 每项对应一行。`criterion` 写成「维度名：判断标准」，说明看什么证据、怎样得满分、哪些偏差可接受、部分满足和失败如何区分。复核卡的 `label` 只写相同的维度名，沿用该项的稳定 `id`。
- 参与加权的各项用正小数 `weight` 表示相对重要性，合计为 1。单项全权重为 1。纯门槛用 `hard_constraint` 标记，单独说明触发条件和对总分的影响，不计入加权占比。若某项同时计分和设门槛，分别说明两种作用。
- `rationale`（最多 2000 字）引用真实样本及错误后果，说明为什么选这些维度、某项为什么更重要、容差依据是什么，指出当前样本未覆盖的情况和判断局限。
- `aggregation` 用通俗中文讲清分项如何合成总分、门槛何时生效、缺项如何处理。用户看到的规则和依据中不贴原始提示词、公式、代码或依赖清单。`requirements` 仅记录运行依赖及必需配置项名称，不含配置值、地址或业务评分说明。

### 再逐例核对机器推荐分

修订时用高分错答、投机输出和用户反馈验证漏洞，在卡片中展示修正前后的差异。冻结批次绑定原始 Init 的 run、预测摘要与样本 ID，checkpoint 输出作为补充证据。禁止用独立测试集校准。
首次准备使用 `review_reward_cases`。已激活 Project 中途转 RL 时，先用 `get_project_reward` 核对已有版本。已有明确确认的完整确定性实现可走 `rule_rl`，不能把历史准确率口径自行当成奖励批准。新奖励使用 `review_iteration_reward`。该卡片按项目原 Init 的 run_id、predictions_sha256、样本 ID 和 task_prompt 校验，须从原 Init 预测生成逐例证据。选定 checkpoint 的额外校准结果单独记录，不混用预测摘要。缺少原始证据时先恢复本项目 Init 记录。旧草稿来自其他 run 时，保留旧文件，在新目录用 Init 实际样本重建卡片和证据，禁止只改摘要。提交前对原始 Init 预测逐条运行 `score_case(parse_record(row["sample"]), row["prediction"])`（跳过错误行），并单独验证正式训练行。两种来源的标签字段可能不同，例如 Init 的 sample.answer 和训练行的 response。核实字段后在候选的 parse_record 中明确处理，缺失或冲突时报错。

两种审核入口共用以下参数。一张卡对应一条真实预测，生成自包含 HTML，依次展示原始输入、可用的参考答案或标注、模型实际输出、分项推荐分与依据、总分。没有参考标注时明确标注缺失，说明判分依据。偏好题同时展示原问题、每个候选的全文和原始顺序，便于复核字母对应的内容。

图像任务每例的首个 `<img>` 应能独立看懂。在图内标明「原图」「参考标注」「模型输出」等适用分区，附上清晰的类别标签和图例，避免仅靠颜色区分。保留清晰原图，多图保留输入顺序及对应关系。图片用 data URI 内嵌，确认离线可读。

真实案例引用样本 ID。另行构造的对照例明确标为「边界演示」，与真实复核卡分开展示，不计入批次、分布或冻结依据。

按评分表顺序列出分项，`reason` 写「本项实得/上限，具体证据与得分原因」，说清扣分点或满分依据。注明分值口径，让用户能按权重和门槛核对 `overall_score`。`levels` 是用户可以更正的判定等级，`machine_level` 是机器在其中推荐的等级，和实际得分分别展示。确认判分正确表示同意这次打分，零分也可以判得正确。

每个 case 只提交以下四个字段。`case_id` 取原预测行的 `id`，`criteria` 覆盖本轮全部适用维度。`prediction_summary` 等辅助统计放在 HTML 或单独的分析文件里。

```json
{"case_id":"<真实样本ID>","overall_score":0.8,"html_artifact":{"path":"public_data/rubric_work/case_1.html","sha256":"<文件摘要>"},"criteria":[{"id":"coverage","label":"信息完整性","levels":["完整","部分覆盖","未覆盖"],"machine_level":"部分覆盖","reason":"0.8/1，列出五项要求中的四项，遗漏截止日期。"}]}
```

SFT 转 RL 时优先在 local 用[离线助手](scripts/review_cards.py)生成卡片。将本项目已登记的选模报告解析为 comparison，核对胜出 Run 的 predictions_path。init_dir 指向原 Init 运行目录。原 Init 目录、胜出预测和卡片都在本地处理。生成脚本用 `PYTHONPATH=.agents/skills/rubric-elicitation/scripts python -B 脚本路径` 运行，复用下列接口，无需重写图片拼接、HTML 和批次摘要。

```python
from review_cards import ReviewCards, image_sheet

cards = ReviewCards(init_dir, comparison, predictions_path)
if cards.task_prompt != task_prompt:
    raise ValueError("须使用原 Init 任务指令")
scores = {}
for key, sample, original, winner in cards.pairs():
    scores[key] = (score_case(parse_record(sample), original),
                   score_case(parse_record(sample), winner))
# 完成正式训练行、边界和批量入口验证后，按任务证据选例。
for key, title in chosen.items():
    initial, selected = scores[key]
    cards.add(key, title=title, prompt=inputs[key], reference=references[key],
              init=initial, selected=selected, image=image_sheet(panels[key]))
print(cards.save(new_revision))
```

两份逐例结果均需提供 `overall_score` 与上面的 `criteria`。卡片只对原 Init 判分，胜出模型的实际输出和分数单列。文本省略 image。图像 panels 按顺序提供 `(分区标题, 已核验的 PIL 图像, [(类别, 原图像素 xyxy), ...])`，无框用空列表。按任务准备完整输入、参考、两种输出标注和必要图例。new_revision 是未使用的英文、数字、下划线或连字符目录名。保留选例依据和校准记录。证据缺失先核对来源，其他展示形式可按上述契约自建。生成批次后仍须提交原审核工具并等待用户裁决。

首次 Prepare 在 platform 终端用 `"$PYROMIND_SDK_PYTHON"` 读取已核验的 Init 回执。用 `receipt["output_dir"]` 下的完整 `predictions.jsonl` 计算摘要，保留原始换行和错误行，禁止手抄摘要。用该文件中 1–12 条真实预测生成 `cases`。已激活项目使用原 Init 的运行 ID 和预测文件。

```python
import hashlib
import json
import os
from pathlib import Path
from pyromind_common.platform.paths import from_storage_api_path

cid = os.environ["PYROMIND_PREPARATION_CONVERSATION_ID"]
receipt = json.loads((Path("/workspace/agent-runs") / cid / "prepare-init.json").read_bytes())
run = Path(from_storage_api_path(receipt["output_dir"]))
with (run / "predictions.jsonl").open("rb") as stream:
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
report = json.loads((run / "report.json").read_bytes())
if (
    report.get("run_id", receipt["run_id"]) != receipt["run_id"]
    or report.get("predictions_sha256", digest) != digest
):
    raise ValueError("请核对 Init 原始预测文件和报告")
fields = ("case_id", "html_artifact", "overall_score", "criteria")
batch = {
    "baseline_run_id": receipt["run_id"],
    "predictions_sha256": digest,
    "cases": [{key: case[key] for key in fields} for case in cases],
}
batch_path = Path("public_data/rubric_work/round_1.json")
raw = json.dumps(batch, ensure_ascii=False).encode("utf-8")
batch_path.write_bytes(raw)
print({"batch_path": str(batch_path), "batch_sha256": hashlib.sha256(raw).hexdigest()})
```

HTML 修改后先更新 `html_artifact.sha256`，再生成新批次和 `batch_sha256`。

如果聚合或硬约束可纠正，把该判定也列入 criteria。Runtime 会为已提交的复核 HTML 保存快照。有可运行的候选时，从第一轮起就在对应审核工具传相对于 public_data/rubric_work 的 candidate_directory、judge_kind 和 requirements，冻结分数取自该批次的 overall_score。一次提交本轮全部样本（最多12条），用户逐例核对机器评分。根据真实 corrections 区分修规则、修 Judge 或补证据；重评沿用同批预测，新版本文件保留前后差异。无 GT 时用获授权且能接收真实图片的视觉 Judge；缺少视觉能力应报告阻塞。首次校准只需批次和摘要；冻结材料未齐时先展示样本。复核卡打开失败时，修复证据读取并重发同批卡片；逐例结论来自用户看到证据后的选择。普通 ask_user 用于全局口径澄清。

### 视觉 Judge

先在 Prepare 终端用 `"$PYROMIND_SDK_PYTHON"` 读取平台授权的视觉配置。终端的 `DF_*` 可为空，不能据此判定未配置 Judge。只记录模型标识，不输出配置字典、网关或密钥，不混用其他配置的凭据，不默认让待评模型自评。

```python
from pyromind_common.platform.credentials import dataflow_environment

judge_model = dataflow_environment("vision")["DF_MODEL_NAME"]
judge_config = {"judge_profile": "vision", "judge_model": judge_model}
```

将 [视觉 Reward 候选模板](references/visual_reward.py) 复制到候选目录作为 reward.py。把 `judge_config` 放在 calibration.json 数组首项，后续只添加已确认的示例。Prepare 从平台 vision 配置读取完整参数，独立 Studio worker 使用平台注入的同一模型的 `DF_*`。先用一条真实样本验证图片、问题、模型和结构化返回。配置缺失或请求失败时区分配置、权限与返回格式错误，修复后重试；确实没有可用的授权视觉模型再向用户说明阻塞。

每条预测传完整行 `reward.score_case(row, row["prediction"])`，包含 `row["media"]` 原图和 `row["sample"]["prompt"]` 或等价的真实用户问题。按实际字段调整 parse_record，确认没有把参考答案传给 Judge。全局 task_prompt.md 不能代替逐条问题。训练用 `studio_reward(completions, images=images, prompts=prompts)` 或带齐问题和图片的 `cases`，保持样本顺序。只有确认任务本身无逐条问题时才在首项设 `"image_only": true`。如旧脚本遗漏了问题，保留原始预测和原图，用修正的脚本重新判分并生成新的复核卡和摘要，旧分数不得用于冻结。

冻结前做轻量接口小样：复用本批真实预测和输入，按已知回调契约组织少量批次，比较 `studio_reward` 与 `score_case` 的分数、顺序和有限值。按契约构造的批次如实标记，不称为真实 reader 集成验证。文本任务的回调须同时用纯字符串和仅含一条 assistant 文本消息的列表检查，同一内容应同分。传入多条或非文本消息时明确处理异常，不要将消息对象转成字符串评分。
训练数据就绪后，按实际读取方式取少量样本，带齐评分所需的图片、问题和标准答案，验证同一样本在两个评分入口结果一致。不要用基线的参考答案推断训练字段。传入 `ground_truth` 时，文本保持原样，只有评分规则明确要求结构化数据时才在评分脚本中解析 JSON。直接传 `cases` 无法验证训练时的标签转换。
图像任务统一处理图片路径、data URL 和 `PIL.Image.Image`，保留多图对应关系；Pillow 可用时用同一原图验证这些输入形式，依赖写入 requirements。
已有可直接使用的训练 reader 时可复用它；缺少训练运行环境不阻塞奖励校准、冻结和计划。完整训练栈、独立沙箱和 reader 平台校验都不是冻结前置条件。
计划要求提交前检查真实 GRPO reader 时，按[独立读取检查](../workflow-execution/references/submission-context.md#grpo-独立读取检查)核对授权、输入和结果。仅获调试授权时保留 test 模式与调试预算，不能自动改为正式执行。DSL 合法、测试任务成功或读取 0 行都不能证明真实样本通过。
预览未暴露实际回调时，在获准的试跑中验证，禁止猜测广播顺序。不要用本地 SDK 是否安装 train、trl 或 processor 判断平台训练能力。

在 `public_data/rubric_work/` 保存草稿、case 索引、版本和反馈。生成复用键包含输入、任务描述、模型版本和生成配置，评分复用再加输出和评分包摘要。凭据、模型地址和签名 URL 由运行环境提供。

## 冻结和计划

候选子目录内准备：

- `task_prompt.md` 保存基线任务指令原文。已激活项目进入 RL 复核前，用 `sdk_query(operation="iteration_baseline")` 读取 `task_prompt`，按原文写入，不从样本或报告重构指令。`approved=false` 仍需复核。用 `Path.write_text(task_prompt, encoding="utf-8")` 避免额外换行。
- `rubric.json` 按上文写入 `expected_output`、`items`、`rationale` 和 `aggregation`。为条目提供稳定的 `id`，用于跨措辞版本关联同一规则。旧版省略时 Runtime 根据文字生成。评分脚本用到的等级、判分器等扩展字段会随规则一起冻结。
- `reward.py`，提供 `parse_record(record)`、`score_case(case, response)` 和批量入口 `studio_reward`。`studio_reward` 按输入顺序批量调用同一个 `score_case`，卡片上的分项、依据和总分直接取自当前候选 score_case 的返回值。混合评分按同一份 rubric 中的条目标识分派给代码或 Judge；修改条目后，用一条能触发纠正的预测跑两个入口，检查修正项由预期判分器执行。输出不合规可记低分，缺输入、配置或运行失败应抛错。`parse_record` 返回字典，推理输入可没有 `response`。`score_case` 返回 0～1 的数值，或含 `overall_score` 和可选 `passed` 的字典。`studio_reward` 必须按顺序返回与 completions 等长的有限数值列表，每项在 [0, 1] 内。单例结果为字典时只取 `overall_score`。使用 GT 的代码奖励可定义 `studio_reward(completions, cases)`，由平台把 `ground_truth` 或 `gt` 转成 cases。若自行接收 `**kwargs` 且 cases 可选，须自行处理这两种标签字段。用同批预测核对逐条和批量得分，输入长度不一致时抛错。候选单文件上限 64 KiB。冻结包不收录 references.json 等临时附件。评分依赖只能来自已核验的样本字段或冻结成员。送审前在仅含候选冻结成员的独立目录验证，不要从草稿目录读取标签。预览通过直接读取和执行源码运行，避免在冻结目录生成缓存。
- 逐例复核的 `calibration_review.json` 可省略，平台会用已核验批次的机器等级和分数生成校准摘要。如提供，使用数组 `[{"case_id":"…","score":0.8,"summary":"机器判分依据","predictions_sha256":"…"}]`，逐条对应本批预测。用户反馈和冻结批准仅来自真实复核操作。
- LLM 或混合判分需要 `calibration.json`，保存经确认的判分示例，特别是用户纠正过的边界例和理由。模型与密钥通过环境配置，按固定 schema 验证响应，失败应明确报错。

候选随逐例复核卡一起提交。首次提交和收到整体修改意见后都应使用当前阶段的复核工具提交平台复核卡。独立 HTML 或下载链接可以补充说明，不能替代可直接查看样例和改分的复核卡。只有收到用户明确要求暂不提交复核时才保留草案。有纠正或待补证据时，读取本轮反馈并修订。先展示规则及汇总。用户可以直接用自然语言修改整体标准，收到整体反馈后修订候选并用原预测重评，不能把反馈当作批准。逐例认可后还需用户明确确认冻结。任务输入或输出语义变化时必须重新生成预测。

同一任务中已有适用且仍生效的冻结 Reward 可直接复用。用户选择重新设计 Rubric 后，旧版本仅供参考，须复核新版本。
从 SFT 转入 RL 时，奖励就绪后接续同一 Project 的下一轮 Dataset → Train → Eval 规划，
训练起点绑定本轮选定 checkpoint，起点与 RL 候选使用同版 Reward 和同一评测集比较。
用户批准后，Train 和 Eval 共用这个冻结版本。Prepare 已有完整基模预测时，先核对基线重评分是否已完成且 `reward_manifest_sha256` 与本次批准版本一致。符合条件就直接复用并提交计划。否则在提交训练计划前按下文用批准的快照重评原始 Init 预测，不重复基模推理。

用户明确要求对新模型或完整验证集重新推理生成 RL Init 时，改用 inference-evaluation 的「已激活项目更换 RL 基线」。

已激活项目重评原 Init 时，直接在 platform 终端执行以下代码，approval_id 用本轮复核工具返回的值。SDK 核验批准版本与原预测摘要，在当前会话目录写出 CPU 评分工作流。无需手写清单、查 SDK 源码或重新暂存。返回的 workflow_path 和 name 交给 validate_workflow_dsl，保留 run_id、output_dir 和 replay_declaration_path 供下文提交和回调使用。已提交或状态不明时先查原回执。训练 checkpoint 仍由托管 Watch 逐个评测。

```python
from pyromind_common.platform.evaluation import stage_iteration_score
print(stage_iteration_score(approval_id=approval_id))
```

以下暂存示例仅供首次 Prepare 使用。options 设置 operation=score，source_manifest_path 用当前会话下的本地相对路径。用原预测和验证集摘要生成清单，evaluations 只放一条 role=baseline、step=0、record_format=inference_prediction、path 和 sha256 对应原预测的记录。frozen_reward 取本次批准的快照。`root` 为当前会话终端的起始目录（`Path.cwd()`），`staging`、`run_id` 为本次 CPU 评分的运行目录和 UUID。

```python
from pyromind_common.platform.evaluation import stage_evaluation
from pyromind_common.platform.preparation import LocalFiles
staged = stage_evaluation(
    options, files=LocalFiles(root), staging=staging, run_id=run_id,
    runtime_dir=root / ".agents/skills/inference-evaluation/scripts",
    frozen_reward=frozen_reward,
)
print(staged.name, staged.workflow_path.relative_to(root), run_id, staging.storage)
print(staged.replay_declaration_path)
```

将 `staged.workflow_path.relative_to(root)` 和 `staged.name` 传给 `validate_workflow_dsl`。仅在取得有效的 `validated_workflow_path` 后提交，`out_id` 来自 `PYROMIND_TASK_CONTEXTS` 映射，首次准备用 `evaluation`，已激活 Project 重评用 `baseline_score`。
记录打印的声明文件路径为 `replay_declaration_path`，后续 terminal 沿用该文件，
交给提交函数自动绑定，无需重新 staging。

```python
from pyromind_sdk import PyroMindAPIClient
from pyromind_common.platform.workflows import submit_validated_workflow

with PyroMindAPIClient(max_retries=0) as client:
    task = submit_validated_workflow(
        client, validated_workflow_path, out_id=out_id,
        replay_declaration_path=replay_declaration_path,
    )
print(task.task_id, task.status)
```

提交前保存暂存结果，提交成功即等待回调，不要另调 write 补回执。任务成功后，在一次 local 调用内核验本轮回执目录和原 Init。只打印计数、核验结果和异常原因，避免输出完整清单或逐条预测。

对于已激活项目、原 Init 完整成功且 sample 为原验证行的任务，直接用下方函数完成核验，成功后进入计划。传入已核对的本地目录和验证文件路径、暂存返回的 run_id、原 Init 绑定的预测摘要及批准的 Reward 摘要。检查报错时核对原始证据，不重投。local 命令用 `PYTHONPATH=.agents/skills/rubric-elicitation/scripts python -` 读取下方代码。

```python
from review_cards import verify_iteration_score
print(verify_iteration_score(init_dir, score_dir, validation_path, run_id=run_id,
    predictions_sha256=predictions_sha256, reward_manifest_sha256=reward_manifest_sha256))
```

其他数据布局按下面两项核验。source_manifest_sha256 按解析后 JSON 的 sort_keys=True、ensure_ascii=False、separators=(",", ":") 序列化计算，不能直接比对旧清单文件字节。预测及验证 JSONL 则按原始字节核验。set_iteration_plan 始终由后端独立核验。

- 对比 batch_result.json 顶层的 run_id、reward_manifest_sha256 与本次重评回执和冻结版本。唯一的 steps[0] 应为 role=baseline。读取 steps[0].metrics 的 completed_scores、source_sha256、request_count 和 integrity_issues。完成数应与原 Init 有效预测数一致，无新推理、无完整性异常。
- 复算原 predictions.jsonl 摘要，比对原 Init、批准绑定和 source_sha256。逐项核对 steps/0/predictions.jsonl 的 ID、预测、错误和有限的 0–1 分数，拒绝重复 ID。对照 source_manifest.json 的 datasets.validation、原 Init 的 run_manifest.json 和实际验证文件摘要。任何差异均先查明。set_iteration_plan 仍由后端独立核验。

复用 SFT 训练集时，先核对已登记的读入字段。分列样本的 training_data.train_fields 必须保留 assistant_response_field，指向实际答案列，同时保留原有提示词、图像和系统指令映射。消息格式样本沿用 messages_field。不要把答案列并入模型输入。

后续轮次用审核通过回执中的 `frozen_reward` 重评，保留原 Init 回执。成功后用 `set_iteration_plan` 提交 `training_method="rubric_rl"`、`reward_approval_id`（本轮审核返回的 approval_id）和 `baseline_score`（本次重评分的 run_id、字符串 task_id、output_dir）。沿用当前已绑定的奖励时省略 baseline_score。计划切换前 `get_project_reward` 仍表示当前生效版本。
同轮训练提交前修复 Reward 入口时，先核对当前生效版本和 `PYROMIND_ITERATION_BASELINE` 中已批准待切换的版本，区分审批与入口绑定错误。已有同版重评分成功回执时直接复用，不重跑 Init、不重复复核。原训练处于 `needs_input` 且尚未提交时，用 `revise_current_round=true` 提交剩余训练和选模计划，复用已验收的数据与原验证集。确认后按新训练任务绑定 Watch，保留历史 Watch。

首次准备时将 `score: {run_id, task_id, output_dir}` 加入原 prepare-init.json，产物目录为 `staging.storage`。等待回调后核对版本和逐项分差，将对训练的影响记录到路线依据。规则实现有误时修订候选，用原预测验证。
首次准备用 `set_preparation_plan` 提交 `training_method="rubric_rl"` 和路线依据；Runtime 会绑定本会话已批准的 Reward 包。后续轮次在计划中保留来源模型、预测证据和对应奖励版本。

- 需要重新选择起点时，先在新版下安排历史 checkpoint 的独立平台 Eval，按同一验证集比较基模和候选，再决定从哪个模型训练。不同版本的分数不直接比较。
