---
name: generate-workflow-dsl
description: >-
  为 Pyromind 生成、修改或校验工作流 Python DSL，包括单节点工作流和模型训练。
  用于修改画布、检查 workflow.py、SFT/DPO/GRPO 或其他平台节点工作流；
  基模 Benchmark、训后效果评测、GT 对比和报告统一使用 inference-evaluation。
  负责读取节点契约、绑定产物并校验 DSL。已授权的执行衔接 workflow-execution，
  测试衔接 debug-workflow；仅生成请求交付 DSL，不执行正式工作流。不在训练生成场景自动清洗数据。
---

# 生成 Pyromind 工作流

从用户目标和已有资产出发，只补足影响当前工作流正确生成的信息缺口。优先复用有效数据与配置，额外准备由实际输入约束或用户要求决定。

本 Skill 生成、修改并校验 DSL。独立模型效果评测交给 `inference-evaluation`；执行训练默认衔接同验证集的基模与训后评测，明确只生成或不评测时遵从。不在这里新建 Metric/Eval 链。
训练生成负责准备最终模型产物，LoRA 评测前需合并；不默认增加试用半成品的独立部署阶段。

## 数据与训练决策

已有数据、字段映射和有效配置足够时，直接生成 DSL。需要了解数据时按信息缺口查看样本、目录或统计，复用仍适用的读取结果。完整数据画像、processor/collator 实测和依赖安装不是生成 DSL 的前置条件；用户要求精确分析或实际兼容性问题需要时再做。

数据形态和 Builder 映射见 `references/workflow-contracts.md`，来源及挂载路径见 `references/data-routing.md`。训练节点支持的原始数据直接映射字段；合并文件或转换格式应有实际输入约束或用户需求作为依据。缺少数据源、必要监督信号或节点契约时指出具体缺口，不用占位数据或猜测补齐。

阶段优先遵从用户指定或已有工作流。未指定时，偏好对选择 DPO，示范答案选择 SFT，仅有 prompt 加 ground truth/reward 时考虑 GRPO。训练模型按当前工作流的输入绑定。

GRPO 提交前对照奖励校准样本核对训练和验证的实际输入。Dataloader 的模拟答案只能验证评分接口；在已授权的试跑或训练初期，用真实生成检查回答格式、组内奖励差异和梯度，持续为零时先排查输入与评分是否一致。
已有校验图时把返回摘要填入 Train 的 `validated_workflow_sha256`。用户要求自动停止时，可在确认草稿中设置 `grpo_zero_signal_steps`，配合逐步日志和全新训练。告知用户此选项依赖训练器传入 trainer_state，缺失时训练会中止；未启用时不承诺自动停止。

参数优先级：**用户明确要求 > 当前工作流有效值 > 用户提供的同任务已用配置 > 数据、模型和资源推理 > 平台默认值**。只调整本次要求或有证据不兼容的部分，区分估算与实测，不为生成工作流强求精确长度或容量结论。需要分析已有训练效果时使用 `training-analysis`。
生成训练工作流或调整 batch、梯度累积和 GPU 资源前，读取
[训练资源配置](../training-resource-config/SKILL.md)，按模型、数据长度和实际资源给出参数依据。
不要直接照搬示例的 batch；核对训练与验证生成各自的批大小映射。

局部修改先读取现有文件，保留变量名、节点 ID、下游连线及未涉及的配置，仅修改相关节点和连线；仅校验时直接调用校验工具。文件不存在时说明缺失。

## DSL 与资料边界

- 文件固定为 `public_data/workflow_canvas/workflow.py`；直接声明节点实例，不写 import，不当普通 Python 在 Agent 本地执行。
- 每个节点实例各占一条顶层赋值。先分别定义 `vision` 和 `extra`，再传 `dataset_kind_config=vision.dataset_kind_config` 和 `dataset_extra_config=extra.dataset_extra_config`。不要在参数内嵌套 `DatasetConfigBuilderVisionNode(...).dataset_kind_config` 等构造表达式。
- 顶层赋值只用于声明节点实例；节点参数使用字面量或上游节点输出。禁止模块级字面量常量，如 `TRAIN_DATA = "..."`；需复用时也将值直接写入各节点参数。
- 数据处理、训练和推理由 Pyromind 平台节点执行；上游数据、模型及训练产物通过输出端口绑定，不写死下游产物路径，不用 Agent 本地运行替代平台节点。
- 节点写入用户 Storage 的持久化输出路径统一使用 `/workspace/...`；不要把 `/models/...`、`/tmp/...` 或其他容器目录当作持久化产物目录。
- 自定义命令需要 LLM 网关时，连接 `LLMConfigBuilderNode.llm_config` → `AnythingToString.anything`，再由 `AnythingToString.string` → `CustomCommandCPUNode.param` 满足平台严格类型校验，不在命令中明文注入 Key。默认显式 `source="TokenPlan", api_key="Auto-fill"`，端点和模型取 `DF_API_BASE_URL`、`DF_MODEL_NAME` 的实际公开值；用户指定时按该端点的授权配置覆盖。转换后仍是 YAML 文本，消费方式和最小 DSL 见 `knowledge/nodes/LLMConfigBuilderNode/LLMConfigBuilderNode.md`。
- SFT 的 `wandb_config` 必填；单独运行 DPO 时该输入可选。新建 Studio GRPO 默认也连接平台 PyroMindWandbConfigBuilderNode.wandb_config。虽然 GRPO 端口在 DSL 中可选，部署的训练器仍可能在第一步启动 W&B，漏接会在模型加载后报 No API key configured。已有可用配置或用户明确关闭追踪时保留原选择。要固化成飞轮时，发布校验要求三种训练节点都配置 `wandb_config`，研发时就连接平台 Builder。SFT/DPO/GRPO 的 `accelerate_config` 均必填。
- 使用 Vision 数据训练 GRPO 时，将 `DatasetConfigBuilderVisionNode.dataset_kind_config` 和 `DatasetExtraConfigBuilderNode.dataset_extra_config` 接入同一个 `DatasetConfigBuilderNode`。后者提供训练必需的 `grpo_collator_entry`，平台默认值为 `train.data.default_vision_grpo_collate:create_grpo_collate_fn`。已审 `training_data` 未声明自定义 collator 时省略该参数，显式写入默认字符串也会被视为覆盖。声明过入口时原样使用。按展开后的图片、提示和回答长度设置 `max_seq_length`。
- 新建 `PyroMindWandbConfigBuilderNode` 默认显式 `wandb_api_key="Auto-fill"`，平台在提交 Argo 前按当前执行用户填入账号的 WORB Key，无需询问 Key 或检查终端 `WANDB_API_KEY`。填写 `wandb_project`，将 `wandb_config` 输出连接到训练节点；固化工作流保留 `Auto-fill`。
- 用户明确指定其他 W&B/WORB Key 时，按授权保留该选择；项目 SDK 仍支持 `"WANDB_API_KEY"` 绑定并在提交前填入获批的终端值。普通 Builder 不解析环境变量名。回复、日志、报告和固化快照不回显真实 Key。
- 内置 Metric/Reward 不满足目标时才读取 `custom-python-assets.md`；脚本校验并上传成功后，使用真实返回的 Storage 路径填写入口，上传失败时根据错误修复并重试，不伪造路径；确实无法上传时说明具体阻塞。
- 目录用 `ls` 查看，文件用 `read`。只按上页提示的 offset 续读，读到末尾后按标题检索。
- 节点契约以 `validate_workflow_dsl` 的实时结果为准。缺少契约时先查下列 reference，再从 `knowledge/index.md` 定向读取节点原文；已有信息足够时直接写入 DSL。

缺少目标节点定义时，在当前会话 terminal 用 `"$PYROMIND_SDK_PYTHON"` 只读查询。
`names` 仅填本次需要的节点，不为生成 DSL 扫描全部定义：

```python
import json
from pyromind_sdk import PyroMindAPIClient

with PyroMindAPIClient(max_retries=0) as client:
    nodes = client.studio.get_node_info(names="ModelTrainSFTNode")
    print(json.dumps(nodes["ModelTrainSFTNode"], ensure_ascii=False))
```

## 资料索引

| reference                            | 用途                              |
| ------------------------------------ | ------------------------------- |
| `references/data-routing.md`         | 数据来源、文件与目录入口、Storage 和训练环境的路径语义 |
| `references/workflow-contracts.md`   | 数据字段映射、模型入口、节点参数、输出端口和平台约束      |
| `references/custom-python-assets.md` | 自定义 Metric/Reward 的接口、上传和入口绑定   |

Reference 路径相对本 `SKILL.md` 所在目录；按 `<available_skills>` 的位置用 `read` 打开。
`knowledge/` 是会话根下的顶层只读知识库，使用 `knowledge/index.md`，不要拼到 Skill 目录下。
按缺失事实读取资料，复用已读内容，不用 terminal `ls/find` 探索 Skill 或知识库。

## 校验与交付

每次写入后调用 `validate_workflow_dsl()`，缺省校验 `public_data/workflow_canvas/workflow.py`，不传 DSL 全文：

1. `valid=true` 表示 DSL 校验通过。按已授权范围交付或衔接调试、执行，最终回复简述 warnings。
2. `valid=false`：按返回的错误码、DSL 变量、行号和参数定位并做最小修复。`DSL_PARSE_FAILED` 未给位置时，先检查并内联模块级字面量常量。平台契约漂移以返回结果为准；生成任务只修改当前 DSL，不编辑 Skill 或知识库。
3. DSL 或参数有误时，修正后重新校验。`retryable` 只表示原请求能否原样重试。传输故障按该标记处理，`retryable=false` 时不原样重发，遇到 401 不探测凭据。
4. 同一错误持续出现时，核对节点契约或用最小 DSL定位原因。可继续修复就继续；需要平台侧处理时，向用户说明阻塞和依据。

生成任务不提交平台任务，也不执行数据清洗。
无配置修改的独立调试请求使用 `debug-workflow`；后续独立运行请求转入 `workflow-execution`，
将 `validated_workflow_path` 作为校验回执原样交给提交函数，无需打开或修改。

最终简述所选节点、关键输入、参数依据和校验结果；说明影响执行的假设及未验证项，不复述完整 DSL。训练效果由独立评测报告判断。

## 研发成果固化

通过 SDK 提交单个标准 LoRA `ModelTrainSFTNode`，且数据和 LoRA 配置来自对应 Builder 时，
SDK 自动登记训练文件和 Train 输出目录的重放声明。标准 LoRA GRPO 使用直接连接的 Model、Dataset、LoRA 和 Reward Builder，冻结 `:studio_reward` 入口保留空 kwargs，基模与可选的验证集使用直接挂载路径。SDK 为该图额外绑定基模和已配置的验证集，保留代码奖励的清单和适配脚本摘要。训练文件支持直接路径或固定
`/workspace` 根、未共享的 `PathJoinNode`；固定验证集、基模和其余配置沿用成功任务。

用户进入执行方案生成时，已有声明直接复用。含 Merge、自定义处理或不明确的路径绑定时，
按[可重放绑定](../workflow-execution/references/replay-bindings.md)核对归档声明，
保留完整节点、连线和脚本，不为适配自动识别而删除 Merge 或重新设计流程。
