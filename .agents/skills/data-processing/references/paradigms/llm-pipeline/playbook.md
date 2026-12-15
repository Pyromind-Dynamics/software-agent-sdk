# 数据准备（llm-pipeline）

- **基底**：沙箱小样（`sandbox_sample.py` 直参优先，用法见 [terminal-cli](../../terminal-cli.md)；
  它在会话沙箱内隔离子进程执行 DataFlow 算子）→
  小样验证后在已授权范围内平台全量（普通准备函数 + SDK）
- **适用**：内容级处理——规则清洗（词数/语言/MinHash 去重/PII/毒性/HTML）、
  LLM 生成与改写、质量评分、格式化；覆盖 SFT、推理、代码、知识问答、
  Agentic RAG、多轮对话、Function Call、质量评估、Text2SQL、化学抽取和
  多模态标注
- **不适用**：纯格式转换/字段映射/简单过滤 → format-conversion；
  需在特定环境执行复杂流程的编排式处理（验证/筛选/执行判定）→ environment-processing

先在沙箱验证最多 3 条 Sample；验证通过后，直接推进用户已授权的 Pyromind 全量任务。
本页字段是 `pyromind_common.platform.scene_options.PipelineOptions` 的业务参数。
`pyromind_common.platform.preparation.prepare_pipeline` 支持 `model_profile="none"`、`"text"`、`"vision"`。
冻结脚本和运行库后，用 `validate_workflow_dsl` 校验，再由
`pyromind_common.platform.workflows.submit_validated_workflow` 提交。

## 强制边界

- 工作区中间文件放在 `public_data/data-preparation/`。
- Storage 挂载为 `/workspace`，直接用 `read`/`terminal` 查看数据和平台产物，
  `sandbox_sample.py` 的输入也直接写 `/workspace/...`。
- `sandbox_sample.py` 只运行沙箱小样；验证通过后继续已授权的全量处理。
- 平台全量输入必须已经存在于 Storage：`input_path` 不接受工作区路径。
  工作区写好的 Manifest 直接写到图片所在的 Storage 目录 `/workspace/<dir>/`
  （见[平台全量输入](#平台全量输入)）。
  EchoMind 完整 Dataset 配方使用计划的原始输入作为 `input_path`，由配方内的
  `prepare_script_path` 在运行目录生成 Manifest。
- Sample 结果不符合预期时自行修正并重跑，迭代过程不向用户展示；只展示符合预期的结果。
- 新链路直接生成规范 JSONL，不以 Parquet 作为正式产物。
- 新链路优先复用 DataFlow Storage 和 Operator 编排；生成、打分、过滤、去重等已有
  算子能覆盖的环节，尽量不要手写重复实现。
- 使用 LLM 的 DataFlow 算子必须由 `LoggingLLMServing` 包装。
- 平台网关配置先连接 `LLMConfigBuilderNode.llm_config` → `AnythingToString.anything`，
  再由 `AnythingToString.string` → `CustomCommandCPUNode.param` 传递，以满足平台严格类型校验。
  转换后仍是 YAML。`prepare_pipeline` 默认显式选择 `TokenPlan` + `Auto-fill`，端点、模型分别取
  当前 profile 的 `DF_API_BASE_URL`、`DF_MODEL_NAME` 实际值。下游解析 YAML 后设置
  DataFlow 环境，Key 不写进命令。节点契约见
  `knowledge/nodes/LLMConfigBuilderNode/LLMConfigBuilderNode.md`。
- 用户指定打标网关时，本地 CLI 使用 `gateway`（密钥只引用 `api_key_env`），平台工作流
  使用同一端点、模型和授权来源。外部网关使用 `source="Custom"` 和该网关的授权 Key，
  不将新端点与 Token Plan Key 混用。沙箱小样继续使用当前进程的完整 profile；
  不把实际 Key 写进小样记录、脚本和报告。
- LLM 批处理必须分批调用（`BATCH_SIZE`，可用 `DF_BATCH_SIZE` 调整）、增量写入
  （append 模式，每批 flush 落盘）、每批更新 `progress.json`（供
  [挂载进度读取](../../storage-progress.md) 观测），并内置断点续跑（启动时统计已处理行数并跳过）；
  否则全量运行无法观测进度、中断后只能从头重跑。

## 指定 LLM 来源、端点和模型

不传 `llm_config` 时默认使用 Token Plan 和当前 DF profile 的端点、模型。
用户在对话中指定公开配置时，通过 `LLMConfigOptions` 覆盖，示例如下：

```python
from pyromind_common.platform.llm_config import LLMConfigOptions
from pyromind_common.platform.scene_options import PipelineOptions

options = PipelineOptions(
    input_path="/workspace/datasets/source.jsonl",
    script_path="public_data/data-preparation/pipeline.py",
    llm_config=LLMConfigOptions(
        source="TokenPlan",
        endpoint="https://gateway.example/v1",
        model="approved-model",
    ),
)
```

示例端点、模型须替换为用户确认值。外部网关将 `source` 设为 `Custom`，
其 Key 从同一 profile 已授权的 `DF_API_KEY` 在提交时绑定，不传给
`LLMConfigOptions`，也不写进 DSL。沙箱小样使用该 profile 的实际 Key，
在进程内构造相同 YAML；Agent 不主动查询或落盘 Token Plan Key。

## 平台全量输入

本地试跑只验证链路是否打通，正式批量和正规化执行在平台侧完成。
`input_path` 统一使用 `/workspace/...`；普通准备函数转换成平台 Pod 的内部挂载路径。
工作区文件不会自动上传。按输入形态二选一：

- **目录输入**：数据都在同一 Storage 目录时可直接传该目录。目录输入按**直接子项**
  划分样本：每个子目录算一个样本（递归收集其中的图片），散落的单张图片各算一个
  样本。同目录多组图对（如 PCB 待检图 + CAM 参考图）两种划分都不对，必须用 Manifest。
- **Manifest 输入**：相对图片引用按 Manifest 所在目录解析，并限制在该目录内。
  清单另存到会话目录时，将图片引用按原清单目录转换为 `/workspace/...` 绝对路径；
  图片必须在当前用户挂载的 Storage 内，平台的 `/target-workspace` 挂载由运行时适配。

工作区写好的 Manifest 直接写到
`/workspace/<图片所在的 Storage 目录>/<name>`，并把同一路径直接作为
`input_path`。源数据本来就在 Storage
时，只需要落一个 Manifest 小文件；不要为此创建 sandbox。
EchoMind 完整 Dataset 配方在同一个执行命令内生成 Manifest，正式 `input_path`
保持计划确认的原始目录或文件。沙箱小样使用
`pyromind_common.platform.preparation.run_pipeline_locally` 执行同一组准备、处理和导出脚本。

## SFT 导出与读取字段

准备全量配方前，在现有计划中确定 Train 读取节点、字段映射和训练中验证划分；无需先提交 Train。
配方交付 `train_messages.jsonl` 和 `val_messages.jsonl`，行结构以实际读取器为准：

| Train 节点 | 小样 `train_fields` 示例 | 导出要求 |
|---|---|---|
| `DatasetConfigBuilderMessageNode` | `{"messages_field":"messages"}` | 图片在消息 `content` 内用 `{"type":"image","image":"/workspace/…"}` 顺序排列。DataFlow 产物中的 `value` 需要在导出时转换；顶层 `images` 对应 Vision。 |
| `DatasetConfigBuilderVisionNode` | `{"image_field":"images","system_prompt_field":"system_prompt","user_prompt_field":"user_prompt","assistant_response_field":"gt"}` | 同行保留消息列和读取器配置的顶层字段；图片保留顺序，路径必须在训练容器可读。 |

小样向 `pyromind_common.platform.preparation.run_pipeline_locally` 传实际 `train_fields`，
固定验证集原样复用；仅绑定训练集时设 `train_uses_validation=False`。
Dataset 成功后核验正式产物，Train 直接读取这些文件，无需从 `processed.jsonl` 再导出。
历史分步任务沿用原证据；Train 读取契约改变时，记录实际导出修订与成功训练的绑定。

## 执行流程

EchoMind 完整 Dataset 小样使用主 Skill 的 `run_pipeline_locally` 示例，一次运行准备、
处理、导出和校验；不再额外运行下面的独立 `sandbox_sample.py` 小样。
正式工作流使用 `prepare_pipeline` 返回的 `workflow_path` 和 `name` 调用校验工具，
将返回的校验回执交给提交函数。完整衔接见主 Skill 的「SDK 最小示例」。

1. 先确认结构：直接查看 `/workspace/<input_path>`（目录先 `ls`，再看 schema 和
   最多 3 条样例），`sandbox_sample.py` 直接以 `/workspace/<input_path>` 作为输入。
   Storage `source_path` 供全量提交与沙箱直读使用，不得复制 Sample
   到另一个文件。**vision 小样例外**：图片按 manifest 的相对路径解析，`/workspace/...`
   的 manifest 与工作区里的 manifest 都在原地解析其图片，工作区里的 manifest 要求
   图片与其同目录，`args[0]` 一律传 manifest 文件本身 —— 传目录会走目录发现，
   丢掉 `image_labels` 等 manifest 字段。同时按
   [terminal-cli.md](../../terminal-cli.md) 的「运行环境」后台启动一次 `--prepare`
   预热（同一沙箱只需一次；小样执行会在同一把锁上等它装完，不重复安装）。
2. 按下表（运行规则）只读取相关场景 case 文档；写 Pipeline 需要导入路径、骨架和模式时
   读 [pipeline-reference.md](pipeline-reference.md)。每个 schema 的输出契约写在对应
   case 文档里。
3. 优先从 case 文档的 DataFlow 算子模板修改 Pipeline；只有图片任务使用
   [图片模板](vision/templates/multimodal_pipeline.py)，PCB 预标注使用
   [场景模板](vision/templates/pcb_inspection_pipeline.py)。case 文档中的算子链负责处理中间
   字段，Pipeline 末尾负责映射正式 Schema。
4. 调用 `sandbox_sample.py`，用 `--model-profile`/`--output-schema` 显式设置模型和输出校验，检查
   `processed.jsonl`、`validation.json` 和 `report.json`。
5. Sample 结果不符合预期（质量、格式、字段映射等问题）时，直接修正 pipeline 并
   重新试跑，直到结果符合预期；迭代过程不向用户展示。
6. 记录符合预期的 Sample 结果；在现有执行授权内继续，缺少业务判断依据或需要扩大范围时再澄清。
7. 确认输入已按[平台全量输入](#平台全量输入)落到 Storage 后，提交
   DataFlow 全量任务，业务参数使用 `mode="full"`；先准备并发布冻结资产，通过保留的
   `validate_workflow_dsl` 取得校验回执，再调用 `pyromind_common.platform.workflows.submit_validated_workflow`。
   保存真实任务 ID 和回执，Runtime 等待 Kafka callback 后自动接续，直接读取
   `/workspace/<output_dir>/report.json`；如失败，再查看同目录的
   `failure.json`、`validation.json` 和必要的
   `llm_calls.jsonl`。
   图片任务若 `report.json.label_reconciliation.corrected > 0`，继续查看
   `label_corrections.jsonl`，并向用户说明修正数量、原/新标签和证据；训练数据中不写
   审计字段。
8. Agent 修复后先在本地重跑失败记录、失败前一条和同类成功记录：
   - 旧结果仍可用：`mode="resume"`，沿用原 `resume_run_id` 和冻结目录；无变更时省略
     脚本复用冻结运行库，有变更时提供覆盖 pipeline/prompt/model/schema/runtime 实际变化的
     `reuse_assessment` 和可选新脚本。修订另存，原资产不覆盖；不得更换原输入。
   - 旧结果不可用：修正后重新验证 Sample，在已授权范围内创建新的 full run。
9. 提交后需要查看进度时，按[挂载进度参考](../../storage-progress.md)，将已保存的实际
   `output_dir` 交给普通 `read_progress`，读取计数、ETA 和最近产出一次，不循环轮询。
   若用户预览后发现不符合预期、要介入调整，先用 `client.studio.stop(task_id)` 停止平台任务。
   确认终态后再修改 pipeline 并重新提交，避免旧任务继续消耗资源或覆盖输出目录。
## 运行规则（范式内 case 路由）

| 需求 | case 文档 | `output_schema` |
|---|---|---|
| 规则清洗、语言/长度过滤、去重 | [文本规则清洗](cases/text-cleaning.md) | 下游 Schema |
| 通用生成、改写、打分、过滤 | [通用 LLM 处理](cases/generic-llm-processing.md) | `text` |
| SFT 合成与筛选 | [SFT 数据](cases/sft-data.md) | `text` |
| DPO 偏好对清洗或生成 | [DPO 数据](cases/dpo-data.md) | `dpo` |
| 推理问题和答案合成 | [Reasoning 数据](cases/reasoning-data.md) | `text` |
| 代码指令和代码生成 | [Code 数据](cases/code-data.md) | `text` |
| 文本/Markdown 清洗并生成 QA | [通用 LLM 处理](cases/generic-llm-processing.md)（暂无专属 case） | `text` |
| Agentic RAG 任务与 QA | [通用 LLM 处理](cases/generic-llm-processing.md)（暂无专属 case） | `text` |
| 多轮对话生成或整理 | [通用 LLM 处理](cases/generic-llm-processing.md)（暂无专属 case） | `multiturn` |
| 工具定义和调用轨迹 | [通用 LLM 处理](cases/generic-llm-processing.md)（暂无专属 case） | `function_call` |
| 样本质量评分、保留、改写或丢弃 | [通用 LLM 处理](cases/generic-llm-processing.md)（暂无专属 case） | `quality_evaluation` |
| 已有 SQLite Text2SQL 数据精炼 | [通用 LLM 处理](cases/generic-llm-processing.md)（暂无专属 case） | `text2sql` |
| 图片 OCR、理解和多图语义标注 | [多模态标注](cases/vision/multimodal-labeling.md) | `vision` |
| PCB AVI/AOI 真点/假点预判、问题分类及区域定位 | [PCB 预打标](cases/vision/pcb-inspection.md) | `structured` |
| 从文本抽取 SMILES | [通用 LLM 处理](cases/generic-llm-processing.md)（暂无专属 case） | `text` |

标注“暂无专属 case”的场景按[通用 LLM 处理](cases/generic-llm-processing.md)
的流程执行，输出格式严格以该 case 文档「输出契约」中对应 schema 为准；专属 case
文档待补充。

PCB 预标注直接输出可读的标注 JSONL，具体结构按任务确定，使用 `output_format="structured"` 与
`output_schema="structured"`；用户指定其他格式时调整响应 Schema。只有准备训练
messages 时选择 `vision`。具体完成标准见 PCB 场景文档。

## 运行与完成条件

- 只读取需求匹配的场景 case 及其模板；例如 DPO 不读取文本清洗等相邻模板。
- 预标注已成功、仅导出或字段校验失败时，先复用该次 `processed.jsonl`，在新的检查目录运行
  修正后的导出脚本并按 Train 契约核验。不要为排查导出错误反复调用标注模型。
  Pipeline、模型或输入发生变化时，才重新验证相应小样。
- 按 `failure_stage` 修复：`input_resolution` 只改用 `/workspace/...` 路径，
  `pipeline_resolution` 只修正工作区相对路径，`pipeline_execution` 根据 stderr/report
  修脚本；仅 `runtime_dependency` 可检查运行环境，且不得浏览 SDK 仓库源码。
- 相同参数得到相同 `error_code` 后不得原样重试；本地输入、输出和报告路径均使用工具
  返回值，不用 terminal 搜索。
- 文本任务使用 `model_profile="text"`；图片任务使用 `model_profile="vision"`。
- 图片 Pipeline 只配置 `ImagePipelineConfig`，不得自行实现 HTTP、Base64、重试或
  Checkpoint。
- 目录形状只是弱信号，不是数据 Schema；混合结构或需要类别/异常/大小/命名模式
  覆盖时，先按实际目录结构确认样本边界，再决定输入形态。
- Text2SQL Sample 使用 Python 3.10 的 `DATAFLOW_PYTHON`；Pyromind 固定
  `open-dataflow==1.0.13`、CPU 执行。
- `processed.jsonl` 必须通过所选 Schema 校验，ID 唯一且不含运行审计字段。
- Report 必须包含输出数、模型调用、失败、Checkpoint、校验、Revision，以及场景
  Pipeline 提供的可选 `scenario_metrics.json`。

## 暂不使用

- PDF/MinerU、PDF-VQA、Speech、FlashRAG/Retriever、GPU/本地模型算子。
- 需要独立 Embedding Serving 的完整 Text2SQL 合成。
- `KBCChunkGenerator`、RDKit SMILES 等价评估、默认 CUDA 的质量过滤器。
- `CodeSandboxSampleEvaluator`；不得执行生成代码。

默认 CPU/API 算子的导入方式见 [pipeline-reference.md](pipeline-reference.md)。

## 图片补充参考

- [image_utils API](vision/image-utils-api.md)
