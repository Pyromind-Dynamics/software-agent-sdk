## 可审阅计划

依据主 Agent 的方案调用 `set_preparation_plan`。默认提交校验，成功仅供界面确认。未完成可用 `action="stage"` 保存。用 `action="read"` 找回最新 `draft_id`，带上该 ID 再读可取源文档。修改传最新 ID 和 `patch`，无需重发全图。按资源、阶段、任务 ID 或输入输出名合并，null 删除，数组整体替换。每次提交仍需本轮依据和授权。

`experiment` 只描述实际需要的工作。资源用 ID 映射到路径或模型注册 ID。自定义 `tasks` 用 ID 映射到 `{kind, description, inputs, outputs}`，输入值为资源 ID 或 `任务ID.输出名`，输出值为产物类型。Runtime 从目录和引用推导阶段、依赖与入口，歧义时指定任务的 `stage` 或顶层 `entry_task_id`。

以下为可选简写示例，字段按实际读取器填写。已有训练文件可用 `training`，默认绑定核验过的 `@baseline` 和 `@validation`。`dataset` 传训练资源 ID。读取器也读验证集时传 `{"train":"fit","val":"@validation"}`。需要指定选模标准时提供 `selection`。独立或组合评测可用 `evaluations`，每组展开模型与数据集的组合，`report` 可选。

```json
{"experiment":{"goal":"对比留出集表现","resources":{"fit":"/workspace/train.jsonl","test":"/workspace/test.jsonl"},"training":{"dataset":"fit","fields":{"user_prompt_field":"prompt","assistant_response_field":"response","image_field":"images"},"selection":"按固定验证集主指标选优"},"evaluations":{"compare":{"models":{"base":"@baseline","candidate":"select.selected_model"},"datasets":{"test":"test"},"report":"比较分组指标与失败样本"}}}}
```

例如修正训练文件只需 `{"draft_id":"…","patch":{"resources":{"fit":"/workspace/verified.jsonl"}}}`。复杂图可直接用 `plan` 和 `entry_task_id`。实验阶段的 `set_iteration_plan` 沿用完整图。

### 完整图和输入约束

entry_task_id 指向第一项可执行任务。
保存计划前比对 Init、SFT 读取器和 checkpoint 的实际输入，核实记录数、媒体数量与顺序。用已核验回调的 baseline_dataset_path 绑定 Init 验证集，缺失时再用 sdk_query(context)。
预测型 Init（baseline_predictions）在未映射系统字段时会把 task_prompt 注入 system 消息。SFT 使用分列数据时，先核对 system_prompt_field。若缺失，另存训练清单，逐行补入同一系统指令并核对其余字段、顺序和总数不变。计划中训练资源和 splits.train 均指向核验后的新文件，train_fields 增加 system_prompt_field。保留原文件与固定验证清单，已有等效系统消息时不重复添加。
goal、resources、stages、tasks、edges 和 constraints 放在 plan 对象内，entry_task_id 与 plan 同级。

[节点目录](../workflow-nodes.json) 是可选节点、任务类型的唯一来源。用 read 读取 `.agents/skills/model-evaluation-preparation/workflow-nodes.json`。
stage.kind 选择节点 id，task.kind 选择该节点的任务 id，task.stage_id 引用 stage.id。
Dataset 的格式转换、字段映射、清洗或标注均使用 `clean_label`；Train 使用 `train_run`，Eval 结果汇总使用 `analysis`。任务类型校验失败时按目录能力说明修正后重提，类型名不匹配不代表能力缺失。
从交付物反推每项决定所需的证据。外部资源用 `resource_id`，上游产物在 `tasks[].inputs` 用
`task_id` 和已声明的 `output_name` 引用。`edges` 只连接阶段。每个任务至多声明一份
`kind="report"` 主报告，其他输出按实际类型声明。

在 `tasks[].inputs` 中，原始批次用 `source_batch`，训练基模用 `base_model`，固定验证集用 `training_validation`。
独立测试使用 `eval_data`。记录标签来源、划分策略与验收条件，训练样本与评测数据分开。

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
校验脚本统一按实际输入判重，含图片顺序、系统提示和对话历史，忽略 ID 和最终答案。可用 `group_fields` 追加业务分组隔离。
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
[工作流生成](../../generate-workflow-dsl/SKILL.md)，不能把归档脱敏理解为禁止已授权的执行配置。
准备阶段只记录用户指定的使用方式，不将真实 Key 写入计划、数据或报告。
