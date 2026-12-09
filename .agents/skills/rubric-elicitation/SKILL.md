---
name: rubric-elicitation
description: 首轮或后续轮次进入 RL 时的奖励标准入口，包含代码、LLM 和混合评分。核对已有奖励契约，或用当前选定模型的真实预测定义、校准 rubric 并冻结 Reward 包。
---

# Rubric 沟通

每轮进入 RL 时读取本 Skill，确定奖励标准和评分实现。SFT 后转 RL 使用选定 SFT checkpoint 的预测作为本轮校准依据。GT 提供参考答案；rubric 定义如何匹配、判定、加权和聚合。确认 GT 可靠，仍不等于已确认奖励标准。

完整监督轨迹通常适合 SFT，尊重用户明确指定的范式。`rule_rl` 用于复用用户已明确指定或此前已确认的完整确定性奖励实现，连同阈值、权重和边界处理；核验其适用于本次任务后沿用。只有 GT，或仍需 Agent 设计奖励标准时，按下文用真实预测定义、校准并冻结 Reward，以 `rubric_rl` 提交。

rubric 的评分实现可以是 code、LLM 或混合。规则可准确判断的条目使用 code；代码评分也通过逐例校准确认其符合业务目标。已有适用的冻结版本直接复用，范围内的训练重试和技术修复不重复请求训练授权。

## 定义和校准

- 确认任务描述、输入输出、好坏示例、不可接受的错误、关键术语、基座和目标数据集。
- 按用户预算选取典型、边界及失败 case，标明校准和独立测试用途。使用本轮选定模型的真实预测，记录模型与 checkpoint、run_id、task_id、predictions_sha256 及样本 ID。首轮来自 Prepare Init，后续轮次优先复用该模型的校准或验证预测；仅有独立测试预测时，另取校准样本补推理。生成端只用任务描述和选定图片，case 说明只给评分端。
- 用 checklist 把质量标准写成可独立判断的条目，确认默认等权、例外权重、硬约束和总分规则。规则能准确判断的条目用 code，需要语义判断的条目用 LLM。只调用有宿主授权的模型，记录固定模型版本和判分 schema。LLM 判分时，给每项列出有明确边界的等级，让模型选一个；由评分代码把等级映射到分数。
- 实际运行候选 reward.py，记录每项机器选择、理由、聚合总分。预测能对应原样本且可评分时，直接提交逐例复核。保留空答、截断、重复和格式错误的原始输出，按规则判分；仅在缺少推理证据或用户要求比较生成配置时重新推理。业务口径使用互斥选项澄清。独立测试集保留到最终评测。

逐例校准使用 review_reward_cases。为每条样本生成供人复核的自包含 HTML，根据样本内容选择直观的呈现方式，让复核人容易对照原始输入、模型预测和逐项评分理由。图像嵌入 data URI，有 GT 才展示参考标注。冻结本轮评分批次 public_data/rubric_work/round_1.json，传 batch_path 和文件字节 batch_sha256。批次示例：
```json
{"baseline_run_id":"<本次运行>","predictions_sha256":"<真实摘要>","cases":[{"case_id":"<真实样本ID>","overall_score":1.0,"html_artifact":{"path":"public_data/rubric_work/case_1.html","sha256":"<文件摘要>"},"criteria":[{"id":"value","label":"数值正确性","levels":["0","1"],"machine_level":"1","reason":"模型判断依据"}]}]}
```
如果聚合或硬约束可纠正，把该判定也列入 criteria。Runtime 会为已提交的复核 HTML 保存快照。有可运行的候选时，从第一轮起就在 review_reward_cases 传相对于 public_data/rubric_work 的 candidate_directory、judge_kind 和 requirements，冻结分数取自该批次的 overall_score。一次提交本轮全部样本（最多12条），用户逐例核对机器评分。根据真实 corrections 区分修规则、修 Judge 或补证据；重评沿用同批预测，新版本文件保留前后差异。无 GT 时用获授权且能接收真实图片的视觉 Judge；缺少视觉能力应报告阻塞。首次校准只需批次和摘要；冻结材料未齐时先展示样本。复核卡打开失败时，修复证据读取并重发同批卡片；逐例结论来自用户看到证据后的选择。普通 ask_user 用于全局口径澄清。

需要视觉语义时可复制 [视觉 Reward 候选模板](references/visual_reward.py) 到候选目录作为 reward.py。模板的 calibration.json 首项为 {"judge_model":"本轮已核验的精确模型标识"}，若同一模型有多个网关，可同时指定 judge_profile 为 text 或 vision，后续项是经复核的示例。模板读取原图、预测、任务指令、同版规则及确认示例，逐项选择 fail／partial／pass；按任务约定调整离散等级、权重、聚合和实际数据映射。分别验证 Prepare、Studio 训练和评测 worker 能读取原图和同一授权 Judge 配置，记录非空 scored_batch 和冻结摘要。

冻结前做轻量接口小样：复用本批真实预测和输入，按已知回调契约组织少量批次，比较 `studio_reward` 与 `score_case` 的分数、顺序和有限值。按契约构造的批次如实标记，不称为真实 reader 集成验证。
图像任务统一处理图片路径、data URL 和 `PIL.Image.Image`，保留多图对应关系；Pillow 可用时用同一原图验证这些输入形式，依赖写入 requirements。
已有可直接使用的训练 reader 时可复用它；缺少训练运行环境不阻塞奖励校准、冻结和计划。完整训练栈、独立沙箱和 reader 平台校验都不是冻结前置条件。
真实 reader 的集成检查放在训练准备或首轮试跑，发现具体接口错误后定向修复。

在 `public_data/rubric_work/` 保存草稿、case 索引、版本和反馈。生成复用键包含输入、任务描述、模型版本和生成配置，评分复用再加输出和评分包摘要。凭据、模型地址和签名 URL 由运行环境提供。

## 冻结和计划

候选子目录内准备：

- `task_prompt.md`。
- `rubric.json`，形如 `{"items":[{"criterion":"…","weight":1,"hard_constraint":false}],"aggregation":"…"}`。可为条目提供稳定的 id，用于跨措辞版本关联同一规则。省略时 Runtime 根据文字生成。评分脚本用到的等级、判分器等扩展字段会随规则一起冻结。
- `reward.py`，提供 `parse_record(record)`、`score_case(case, response)` 和批量入口 `studio_reward`。`studio_reward` 按输入顺序批量调用同一个 `score_case`，卡片上的分项、依据和总分直接取自当前候选 score_case 的返回值。混合评分按同一份 rubric 中的条目标识分派给代码或 Judge；修改条目后，用一条能触发纠正的预测跑两个入口，检查修正项由预期判分器执行。输出不合规可记低分，缺输入、配置或运行失败应抛错。`parse_record` 返回字典，推理输入可没有 `response`。评分返回 0～1 的数值，或含 `overall_score` 和可选 `passed` 的字典。附件依赖仅使用包内文件。预览通过直接读取和执行源码运行，避免在冻结目录生成缓存。
- `calibration_review.json`，数组元素 `{"case_id":"…","score":0.8,"summary":"结果与用户反馈"}`。有 Prepare 基线时，每条还须带 predictions_sha256，case_id 必须来自这批真实预测。task_prompt.md 字节与生成指令保持一致。
- LLM 或混合判分需要 `calibration.json`，保存经确认的判分示例，特别是用户纠正过的边界例和理由。模型与密钥通过环境配置，按固定 schema 验证响应，失败应明确报错。

候选随逐例复核卡一起提交。有纠正或待补证据时，读取本轮反馈并修订。全部认可后，用户可在卡片末尾查看规则、权重并确认冻结。

已有适用的冻结 Reward 可直接复用；规则、权重或聚合需要改变时，保留旧版本并复核新版本。
从 SFT 转入 RL 时，奖励就绪后接续同一 Project 的下一轮 Dataset → Train → Eval 规划，
训练起点绑定本轮选定 checkpoint，起点与 RL 候选使用同版 Reward 和同一评测集比较。
用户批准后即可提交计划，Train 和 Eval 共用这个冻结版本。若需要对照冻结前后的评分，`frozen_reward` 取批准的快照。`options` 用已有预测契约构造（`operation="score"`），绑定基线 source_manifest.json 和原预测。已有评分的普通 Init 可用原预测和验证集摘要生成清单。`root` 为当前会话终端的起始目录（`Path.cwd()`），`staging`、`run_id` 为本次 CPU 评分的运行目录和 UUID。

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

将 `staged.workflow_path.relative_to(root)` 和 `staged.name` 传给 `validate_workflow_dsl`。仅在取得有效的 `validated_workflow_path` 后提交，`workflow_name` 为 `staged.name`，`out_id` 来自 `PYROMIND_TASK_CONTEXTS` 映射的 `evaluation`。
记录打印的声明文件路径为 `replay_declaration_path`，后续 terminal 沿用该文件，
先为实际校验图附加绑定再提交，不重新 staging。

```python
import json
from pathlib import Path
from pyromind_sdk import PyroMindAPIClient
from pyromind_common.platform.evaluation import bind_evaluation_replay
from pyromind_common.platform.workflows import submit_workflow
workflow = json.loads(Path(validated_workflow_path).read_text(encoding="utf-8"))
workflow = bind_evaluation_replay(workflow, Path(replay_declaration_path))
with PyroMindAPIClient(max_retries=0) as client:
    task = submit_workflow(client, workflow, out_id=out_id, name=workflow_name)
print(task.task_id, task.status)
```

将 `score: {run_id, task_id, output_dir}` 加入原 prepare-init.json，产物目录为 `staging.storage`。等待回调后核对版本和逐项分差，将对训练的影响记录到路线依据。规则实现有误时修订候选，用原预测验证。
首次准备用 `set_preparation_plan` 提交 `training_method="rubric_rl"` 和路线依据；Runtime 会绑定本会话已批准的 Reward 包。后续轮次在计划中保留来源模型、预测证据和对应奖励版本。
