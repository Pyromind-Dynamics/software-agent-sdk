---
name: data-processing
description: >-
  Pyromind 数据处理统一入口。用于格式转换、DataFlow 内容处理、从源数据分析
  标签分布、分析正式训练集的质量与适用性、图片预打标、按已确认 Gap 合成文本或图片，以及数据自带镜像中的
  环境编排处理。按所选范式执行预览、小样、人工确认、异步全量和报告校验。
license: MIT
---

# 数据处理

数据处理任务统一从本 skill 进入：先按路由表选定处理范式并读取对应 playbook
（范式内按 case 路由表读取场景 case 文档），再按通用 SOP 执行。用户 Storage
已挂载为 `/workspace`，优先用 `read`/`terminal` 直接查看；`sandbox_sample.py` 的
`--input` 直接接受 `/workspace/...`，不需要先物化到会话工作区。参数形态与 `--config`
的使用条件见 `references/terminal-cli.md`。

## 已确认 Project 的 Dataset Studio

为 GRPO 准备训练集和验证集时，对照奖励校准时的真实输入，在模型读取的 system/user 消息中保留冻结的 `task_prompt.md`、逐条问题和媒体顺序。抽查最终消息，确认作答要求可见、参考答案独立。

当前任务有 `requires_dataset_studio=true` 时，先用 `run_pipeline_locally` 执行同一正式流水线的小样，再校验正式 DSL。
使用当前 Dataset task/attempt 的 `data_preparation out_id` 关联平台记录。实际输入和工作流准备好后提交 Dataset Studio，记录任务 ID 并等待成功回调。结合已有回执核对是否需要新任务；调度状态不构成提交门槛。
独立转换和下面的只读复核可用于准备证据，正式 Studio 成功后才登记 Dataset 完成。

## 数据中的文件引用

执行时用 `/workspace/...` 访问 Storage。除下述默认 Vision 训练清单外，持久化的媒体引用不带
`/workspace` 或 `/target-workspace`。数据集内部引用保留 `images/001.jpg` 这样的
相对路径，并明确以数据集目录为基准；跨目录引用使用 `/datasets/...` 这样的
Storage 根路径。不要把脚本读取文件时的容器路径直接写进输出数据。

确定性转换脚本使用 `scripts/cleaning/cleaning_utils.py` 的
`normalize_media_references` 处理显式媒体字段，使用 `write_jsonl` 或
`run_cleaning` 输出时会自动处理。读取 Storage 引用可用
`resolve_storage_reference(value, mount=当前挂载目录, dataset_root=数据集目录)`；
得到的执行路径只用于读文件，不写回数据。默认 Vision collator 直接读取的最终训练清单使用训练挂载路径，见格式转换 playbook 的「平铺 Vision 训练清单」。
只处理确定的文件引用，不全文替换正文、提示词、来源记录或日志，也不改动远程 URL。

格式与字段映射参见 [训练目标格式](references/paradigms/format-conversion/target-formats.md)。
文档路径以本入口的链接为准；查询 SDK 安装位置时，用当前解释器读取模块的 `__file__`，不假定固定虚拟环境目录。

## 复核已有训练导出

已在会话沙箱完成确定性转换且计划只要求复核已有训练导出时，对现有文件执行只读校验。
若计划只包含训练文件和独立 Eval，不在训练中使用验证集，可使用：

```bash
"$PYROMIND_SDK_PYTHON" .agents/skills/data-processing/scripts/preparation/verify_training_splits.py \
  --source-batch "$TRAIN_SOURCE" --output-dir "$DATASET_OUTPUT_DIR" \
  --mount-root /workspace --read-only --train-only \
  --train-fields '{"messages_field":"messages"}'
```

该入口读取输出目录的 `train_messages.jsonl`，核验训练字段、图片解码和来源覆盖。
`--train-fields` 使用获批计划的实际读取字段。单独核对独立 Eval 清单与获批来源的
样本一致性、媒体顺序和标签隔离。将校验结果作为 Dataset 证据记录，按计划交付实际输出。
训练器会读取训练文件中的完整记录。Vision 导出应保留读取器需要的字段，
辅助消息格式和诊断信息可写入独立证据文件。保留的每一列及其嵌套字段须使用一致的 JSON 类型。
`run_pipeline_locally` 用于从源数据执行流水线小样，复核已有文件直接使用上述只读入口。

获批计划要求实测多模态展开长度时，从挂载的基模目录离线加载 processor。
优先使用可用的 `PYROMIND_TRAIN_PROCESSOR_PYTHON`，未设置或缺依赖时可复用
沙箱中已安装所需依赖的默认 Python。仅凭 SDK 环境缺包不能判定无法实测。
使用实际训练映射和媒体顺序核验展开后的
序列长度、图像网格数及图像 token 数，再将测量结果登记为证据。
processor 实测不属于通用 Dataset 结构校验；沙箱缺依赖时记录“未实测”，不据此判定平台无法训练。
确需实测时使用与训练配置一致的可用环境；计划已将其列为硬性要求时，补齐环境或明确调整该要求，不静默跳过。

## 复核已有训练、验证和测试集

先用现有校验脚本一次完成复核。按各 JSONL 所在目录解析相对图片路径，输出样本数和文件摘要。
训练用途传 `--decode-images` 完整解码图片，使用带 Pillow 的解释器；原始数据保持只读。

```bash
"$PYROMIND_SDK_PYTHON" .agents/skills/data-processing/scripts/preparation/verify_training_splits.py \
  existing-splits --train /workspace/datasets/run/train_messages.jsonl \
  --val /workspace/datasets/run/val_messages.jsonl \
  --test /workspace/datasets/run/test_messages.jsonl --decode-images
```

平铺记录默认读取 `user_prompt` 和 `gt`，字段名不同时传 `--prompt-field` 和
`--answer-field`。遇到路径错误，先按报错检查该文件和所属目录，再用修正后的路径调用。

val/test 按实际存在的划分提供，无需补造。用 `--train-fields` 传入实际训练字段映射。
统一按模型实际输入判重。纯文本看输入文本，纯图片看图片内容，图文看有序图片与问题，计入实际读取的系统提示和对话历史。改 ID 或最终答案不能让相同输入跨集。
同图不同问可以跨集。报告 `image_overlap` 中跨集共用图片占全部去重图片的比例及泄漏风险，不自行按图片过滤或重划。
仅在用户明确要求新图或业务分组隔离时追加检查（如 `--group-fields '["document_id"]'`）。保留独立测试集，调整训练和验证划分前先请用户确认。
自定义 collator 确实支持独立图片列时，用 `message_media="top_level"` 贯穿 Dataset 的 SDK 调用与训练契约；只读脚本对应 `--message-media top_level`。默认读取器仍要求内联图片。
按实际读取字段省略可选提示，不为通过校验补造问题。已有数据满足训练读取要求且无需处理时可直接进入 Train；
需要处理时，Dataset 交付的数据也使用同一核心读取校验，另核对来源及保留/过滤数量。

领域参考（如 PCB AVI/AOI）不内联在本文件：由对应 case 文档按需引入，并在那里
给出运行时知识库逻辑路径的读取方式。执行方式遵循对应范式：模型批处理在小样确认后
通过平台任务执行全量；确定性格式转换可以在会话沙箱执行并写回 Storage。

按 playbook 保留脚本冻结、小样与产物约定。平台执行使用
`pyromind_common.platform.workflows.submit_validated_workflow`；
多片任务使用 `pyromind_common.platform.workflows.submit_validated_workflows`。

使用网关 LLM 的平台数据处理工作流由 `prepare_pipeline` 连接
`LLMConfigBuilderNode.llm_config` → `AnythingToString.anything`，再由
`AnythingToString.string` → `CustomCommandCPUNode.param`。平台严格校验要求该显式
字符串转换；转换后的配置仍是 YAML 文本。
默认 `source="TokenPlan", api_key="Auto-fill"`，`endpoint`、`model` 采用当前
profile 的 `DF_API_BASE_URL`、`DF_MODEL_NAME` 实际值；用户可指定其他端点、模型和来源。
命令从 `param` 的 YAML 中读取 `api_key`，不把实际 Key 写进命令、配方或报告。
沙箱小样仍使用当前获授权的 profile，不调用平台 Builder。
节点契约与最小 DSL 见 `knowledge/nodes/LLMConfigBuilderNode/LLMConfigBuilderNode.md`。

## SDK 最小示例

从当前会话目录运行，先初始化路径；再按当前阶段只选一个入口。
`options`、`sample_options`、`replay_options` 为已确认的 `PipelineOptions`；后两者用 full 模式、导出脚本和小样路径。`train_fields`、`train_uses_validation` 使用已确认的 Train 契约。
`training_data.splits` 即使引用 Dataset 尚未生成的输出，也填写约定的绝对 `/workspace/...` 路径，不填描述文字。

确定性转换也需要 `script_path`：prepare 脚本接收源路径和清单路径，处理脚本接收
输入清单与处理结果两个位置参数，export 脚本接收处理结果和输出目录。例如：

```python
from pyromind_common.platform.scene_options import PipelineOptions

options = PipelineOptions(
    input_path="/workspace/datasets/source/train.jsonl",
    prepare_script_path="public_data/dataset/prepare.py",
    script_path="public_data/dataset/process.py",
    sft_export_script_path="public_data/dataset/export.py",
    batch_label_source="collection", model_profile="none", python_only=True,
)
```

源字段与训练导出字段不同时，分别传 `source_fields` 和 `train_fields`。
源图片为对象列表时，`image_field` 指定列表列，`image_path_field` 指定每个对象中的路径键；
如 `source_fields={"image_field":"media","image_path_field":"url","user_prompt_field":"prompt"}`。
平铺路径列表不填 `image_path_field`，对话源使用 `messages_field`；system 提示按实际输入声明。
`source_fields` 未使用时设为 `None`。同一映射贯穿 `run_pipeline_locally`、`prepare_pipeline` 和 `verify_pipeline_locally`，也会冻结到配方中。
只读来源校验对应 `--source-fields`。不声明时沿用已有识别规则。
源是包含多个划分的数据目录时，用 `source_fields.records_path` 指定相对训练清单路径，
如 `splits/train.jsonl`；小样输入文件和正式目录沿用同一映射，不能把整个目录当作纯图片源。
导出在原问题外增加固定任务指令时，在 `source_fields.user_prompt_template` 声明同一个
确定性模板，如 `"任务指令\n{value}"`。模板须完整保留一次原问题；校验不会自行去掉前缀或忽略文本差异。

```python
from pathlib import Path
from uuid import uuid4
from pyromind_common.platform.preparation import LocalFiles, StagingDirectory

root = Path.cwd()
files = LocalFiles(root)
runtime_dir = root / ".agents/skills/data-processing/scripts/preparation"
```

准备工作流时只冻结文件，不执行小样或提交任务。`prepare_pipeline` 和
`prepare_cleaning` 将 Python DSL 保存到当前运行目录的
`workflow.py`。校验时使用本次生成的文件，续跑后重新校验。

```python
import json
from pyromind_common.platform.preparation import prepare_pipeline

run_id = uuid4()
staging = StagingDirectory.mounted(root / "public_data/data-preparation/full" / str(run_id))
staged = prepare_pipeline(
    options, files=files, staging=staging, runtime_dir=runtime_dir,
    run_id=run_id, train_fields=train_fields, source_fields=source_fields,
    train_uses_validation=train_uses_validation,
)
print(json.dumps({"dsl_path": str(staged.workflow_path.relative_to(root)), "name": staged.name}))
```

随后调用工具 `validate_workflow_dsl(dsl_path=上面返回的相对路径, name=上面返回的名称)`。
这不是终端里的 Python 函数；只在校验成功并返回 `validated_workflow_path` 后提交。
打印 DSL 路径、名称和必要的产物摘要即可，不打印完整 DSL 或其中的执行命令。

如果本轮 Dataset 只交付训练文件（验证集仅供 Eval 或由 Train 直接读取），正式工作流和小样均传
`train_uses_validation=False`，不传 `fixed_validation_path`。导出器只需生成
`train_messages.jsonl`。计划要求 Dataset 交付验证文件时，按批准配置导出。
`fixed_validation_path` 绑定训练格式文件时保持原文件不变；绑定原始验证集且需要转换时，
显式声明 `source_fields` 的输入、模板与答案映射。转换后逐条核对图片、上下文、标签、顺序及条数，
保持官方划分与原始文件不变；导出器通过第三个位置参数读取该固定来源，不写死另一个验证集路径。
对于只用 Python 标准库和 Pillow 的确定性转换，在小样和正式工作流的 `PipelineOptions`
中都设置 `model_profile="none", python_only=True`，Studio 会安装运行时固定版本的
Pillow。脚本使用 DataFlow 或其他第三方库时，沿用默认运行环境。

从正式工作流批准的原始输入抽取 1–5 条小样，保持原始字段和输入结构，并使用正式工作流的 prepare、处理和导出脚本。
只在生成独立小样输入文件时限制条数。仅导出训练集时，准备清单须覆盖原始 JSONL 的所有非空行。
已有训练导出只作为核验材料，不能替代原始小样输入。复制 JSONL 到新目录时，将相对媒体路径
在小样输入清单中转换为原始媒体的绝对 `/workspace/` 路径。以平铺 Vision 图片列为例，
先运行 `training_image_paths.py <小样输入> --image-field images --source-root <原始清单所在目录> --output <转换后小样清单>`，
再把转换后的清单传入 `sample_options.input_path`。验证器会读取小样输入清单核对来源，
只在 prepare 或 export 阶段修正图片路径时，输入清单仍会校验失败。
正式工作流继续使用已批准的原始清单。若中间产物保留业务字段，省略
`output_schema`，由 SFT 导出校验实际 Train 读取字段。小样使用本批的
`sample_id` 和新目录 `sample_staging`：

```python
from pyromind_common.platform.preparation import run_pipeline_locally

sample_id = uuid4()
sample_staging = StagingDirectory.mounted(root / "public_data/data-preparation/sample" / str(sample_id))
sample = run_pipeline_locally(
    sample_options, files=files, staging=sample_staging,
    runtime_dir=runtime_dir, run_id=sample_id, train_fields=train_fields, source_fields=source_fields,
    train_uses_validation=train_uses_validation,
)
sample_output_dir = sample["output_dir"]
print(sample_output_dir, sample["train_path"], sample["validation_path"])
```

仅在固化成功研发配方时使用回放入口；`replay_options.replay_of_task_id` 须引用原成功
Dataset 任务，每批用独立输入、`replay_id` 和新目录 `replay_staging`：

```python
from pyromind_common.platform.preparation import verify_pipeline_locally

replay_id = uuid4()
replay_staging = StagingDirectory.mounted(root / "public_data/data-preparation/replay" / str(replay_id))
proof = verify_pipeline_locally(
    replay_options, files=files, staging=replay_staging,
    runtime_dir=runtime_dir, run_id=replay_id, train_fields=train_fields, source_fields=source_fields,
    train_uses_validation=train_uses_validation,
)
print(proof)
```

使用 `"$PYROMIND_SDK_PYTHON"` 前台执行完整小样或回放脚本，终端工具显式传
`timeout=1860`。SDK 为运行时准备和配方执行各预留 900 秒。示例保存为
`public_data/data-preparation/sample.py` 后，调用终端工具 `command` 为
`"$PYROMIND_SDK_PYTHON" public_data/data-preparation/sample.py`，并传入上述 `timeout`。
脚本会输出阶段和本轮日志目录，出错时报告退出码或超时阶段。保留前台输出和真实退出状态，
无需把它重定向到另一个日志或使用 `| tail`。本地小样没有平台终态回调，应在当前回合
读取执行结果并决定下一步，禁止用 `nohup` 或 `&` 脱离回合后等待。
本地完整小样会在现有 CPU 运行时中检查训练和验证 JSONL 的 Arrow 可读性，包括未选中的列。
平铺 Vision 导出不要附加未使用、且内容混用字符串和列表的 `messages` 列；审计信息另存文件。
该检查不修改数据，不调用模型，也不增加业务质量阈值。
structured 小样还会按已记录的响应 Schema，在独立目录检查可选字段缺失和合法 `null`
时能否正常导出。该检查复用打标结果，只运行导出脚本，不再调用模型或提交平台任务；
原始结果和训练、验证文件保持不变。失败时按 `export_contract` 阶段日志修正导出脚本，
不要把可选字段改成必填或补造标签来绕过。
接口信息不足时只查询当前解释器中的目标方法，不扫描 `/tmp` 下的多个 SDK 版本或整份源码。
默认 `python` 或 `python3` 的导入错误不能证明 SDK 环境缺依赖。
`Platform SDK setup failed` 表示终端前置准备失败，不据此修改业务脚本或重装 DataFlow。

获准执行 Project Dataset 后，原样传入校验回执路径，无需读取其内容，并遵循
[任务关联与等待约定](../workflow-execution/references/submission-context.md)。
`project_id`、`plan_task_id`、`attempt` 来自当前授权的 Project 任务上下文；
`plan_task_id` 是计划任务 ID，不是平台任务号，`attempt` 不默认填 1。
关联值用于回调和记录归属；blocked_by 等调度状态仅供参考，由实际输入与工作流决定是否提交。
用独立终端命令提交并获取任务 ID。账本由会话 edit/write 工具另行更新。
如终端在执行前拦截混写命令，先确认是否已有回执，然后拆开两步，继续当前尝试。

```python
from pyromind_sdk import PyroMindAPIClient
from pyromind_common.platform.workflows import project_task_out_id, submit_validated_workflow

out_id = project_task_out_id(
    project_id=project_id, task_id=plan_task_id, attempt=attempt,
    task_kind="data_preparation",
)
with PyroMindAPIClient(max_retries=0) as client:
    task = submit_validated_workflow(
        client, validated_workflow_path, out_id=out_id, dataset_sample_dir=sample_output_dir,
    )
    print(task.task_id, task.status)
```

`sample_output_dir` 使用 `run_pipeline_locally` 成功返回的 `output_dir`。
小样和正式工作流可以使用各自的输入、输出目录，其余流水线配置、脚本及 Train 读取契约一致。
在已挂载 Storage 的沙箱中，对正式工作流使用 `StagingDirectory.mounted(正式输出绝对路径)`，让冻结脚本和运行时文件直接写入平台会读取的位置。`StagingDirectory(local=..., storage=...)` 需要调用方先发布文件，SDK 会在提交前核对正式工作流的冻结脚本。
如果 `workflow.py` 写在会话工作区之外，将这个 DSL 文件原样复制到会话的
`public_data/` 下，并用副本的会话相对路径调用 `validate_workflow_dsl`。
冻结脚本、DSL 中的 Storage 路径和独立输出目录沿用正式任务配置。

## 范式路由（先做这一步）

| 需求特征 | 处理范式 | playbook |
|---|---|---|
| 无 LLM 的逐条格式转换、字段映射、简单过滤，以及输出记录的 SHA-256 精确去重 | format-conversion | references/paradigms/format-conversion/playbook.md |
| 内容级清洗/抽样/生成/评分，用 DataFlow 算子或 LLM | llm-pipeline | references/paradigms/llm-pipeline/playbook.md |
| 图片预打标供人工复核 | llm-pipeline，`model_profile="vision"`，`output_format` 和 `output_schema` 均为 `structured`。按任务定义候选字段，输出保留 `id` 和 `source_images`，可交给 label-studio | [视觉流水线](references/paradigms/llm-pipeline/vision/image-utils-api.md) |
| PCB AVI/AOI 真点/假点预判、问题分类及区域定位 | llm-pipeline（PCB 预打标，默认 structured JSONL） | references/paradigms/llm-pipeline/playbook.md → cases/vision/pcb-inspection.md |
| 分析源数据或正式训练集的分布、质量、合成偏差与训练适用性，按需提出 Gap | distribution-analysis | [分布分析](references/paradigms/distribution-analysis.md) |
| 按已确认 Gap 合成文本或图片数据 | gap-driven-synthesis | references/paradigms/gap-driven-synthesis.md |
| 单条数据要在特定环境（数据自带镜像）执行复杂流程（跑命令/测试/判定），需多阶段编排 | environment-processing | references/paradigms/environment-processing/playbook.md |
| S2/LeRobot 机器人数据的多模态对齐、静止帧清理、批量转换与校验 | environment-processing（embodied case） | references/paradigms/environment-processing/cases/embodied-data-cleaning.md |
| 编排任务无匹配 ProcessingProfile（一次性/探索性） | environment-processing（模式 B） | 同上 |

负向边界：仅创建/管理单个沙箱容器 → sandbox；训练效果/loss 分析 →
training-analysis；模型效果评测 → inference-evaluation；
生成训练工作流 → generate-workflow-dsl；工作流调试 →
debug-workflow。不要为搬运或组装 Pipeline 的 Storage 输入另起独立 sandbox 容器
（Pi 会话自带的执行沙箱不属于此列）。根据用户目标、实际数据与文档选择处理范式，
技术选型可在既有授权内自行验证和调整。

只有缺少无法从现有证据获取的业务事实，或需要扩大任务与资源范围时才向用户澄清。
需要回答才能推进的操作使用 ask_user 记录问题，继续其他不依赖该答案的已授权工作。

## 通用 SOP（所有场景共享的控制面骨架）

1. **探查**：直接用 `read`/`terminal` 查看 `/workspace/...`。目录条目很多时用
   `ls`/`find`/`grep` 在目标目录内定位，不要反复整目录翻页；每个数据集的结构
   确认一次完成（列表 + schema + 样例）。数据集一律 `/workspace/<path>`，skill
   脚本一律 `.agents/skills/<skill>/...`（terminal 每次从工作区根开始）；禁止
   `find /` 或扫描 Storage 挂载——挂载里有很多会话目录，全盘扫描会跑满命令超时。
2. **选型**：按上表读取范式 playbook；范式内按 case 路由表只读取当前场景
   相关 reference；领域参考由 case 文档按需引入。
3. **小样执行**：Agent 按真实 schema 写 Python Pipeline，用 `sandbox_sample.py`
   直接传参（`--pipeline/--input/--output/--model-profile/--output-schema/--timeout`，
   详见 `references/terminal-cli.md`），只有 flags 覆盖不到的字段才用 `--config`。
   两种方式都完整处理传入的输入（可直接传 `/workspace/...`），不负责抽样；
   清洗/合成小样由所选输入和计划控制，精确分布统计可直接统计 `/workspace`
   全量文件。执行发生在会话自己的平台沙箱内：Pipeline、输入和产物都不离开
   沙箱，只有日志尾部与最多 3 条样例记录回到对话。
   图片 Pipeline（`model_profile="vision"`）按相对 manifest 的路径读图：manifest
   与图片放在同一工作区目录或同一 Storage 目录时传 **manifest 文件**，运行环境
   就地读取它引用的图片；传目录会走目录发现，manifest 里的字段（`image_labels`
   等）不会被读取，只适用于无 manifest 的散图。图片确实缺失时，报错会说明缺
   什么、该改传什么。
   普通 Python 脚本直接通过 terminal 执行。需要 DataFlow 环境、模型配置、格式校验和报告时，
   阅读 [terminal-cli.md](references/terminal-cli.md)，通过 terminal 调用运行脚本；
   不要调用旧的专用执行 Tool。模型配置由执行环境注入，不在命令或配置文件中填写密钥。
   直接执行小样入口，由脚本选择解释器并复用或等待后台预热；无需先探查环境。
   需要单独确认时只用 `--check`。`ready=false` 也可以运行小样，脚本会按需安装。
   如果托管安装失败，记录脚本报告的具体原因与已完成的输入准备，等待环境修复后续跑。
   不要使用默认 `python3` 反复测试导入、手动 `pip install`，或另写原生图片解码器来绕过依赖。
   算子导入路径照抄
   `references/paradigms/llm-pipeline/pipeline-reference.md` 的导入路径表，算子名、参数与
   语义以 case 文档为准；不要用 `import dataflow` 加 `getattr` 探测，或翻
   site-packages 反查算子签名。
4. **小样验证**：流水线小样验证通过后，推进已授权范围内的全量处理。训练适用性按需另做[分布分析](references/paradigms/distribution-analysis.md)，使用正式训练数据。
   已有标签的确定性全量统计不设人工门禁，且模型调用必须为零。
5. **全量**：需要平台执行时，按范式准备 DSL并通过 SDK 提交。提交前先按
   llm-pipeline playbook 的「平台全量输入」确认 `input_path` 已指向 Storage 输入，
   工作区文件直接写入 `/workspace/<dir>/` 落位（Storage 已挂载且可写）。
   EchoMind 研发可在会话沙箱分步探索和验证。标有 `requires_dataset_studio=true` 的任务在提交 Studio 前，
   用 `pyromind_common.platform.preparation.prepare_pipeline` 将输入准备、数据处理、SFT 导出和验证放进同一份工作流，一次提交。
   准备全量 Dataset 前，在现有计划中明确 Train 读取节点、字段映射和训练中验证划分。
   复用已确认的读取配置，或根据训练样本形状和节点契约选定读取器。这个步骤只需要确定契约，
   无需先执行训练。Message 读取器消费消息列，Vision 读取器消费配置的顶层图片、提示和答案列。
   用计划确认的原始目录或文件作为 `input_path`。原始输入与处理所需格式不同时，
   必须用 `prepare_script_path` 接入转换脚本（原始输入、输出 Manifest 两个位置参数）。
   必须用 `sft_export_script_path` 接入导出（processed.jsonl、输出目录）。
   按已确认的业务口径传 `batch_label_source`。原始采集由 Dataset 标注选 `dataset`，
   封批数据已经包含可训练标签选 `collection`。口径待定时先确认。
   沙箱小样从批准的原始输入抽取，保留原始字段结构。使用
   `pyromind_common.platform.preparation.run_pipeline_locally`，传同一组
   `PipelineOptions`、独立小样路径和实际读取器映射 `train_fields`，一次执行准备、处理、导出和验证。成功后复用同一组业务脚本，
   由 `pyromind_common.platform.preparation.prepare_pipeline` 将原始全量路径绑定到正式工作流。
   平台的输入文件与输出目录也共用同一个目录，其中已有 DataFlow 的产物。导出只写自己的
   训练、验证和审计文件，保留上游文件。Studio 提交前按 Project Train 的实际字段和划分复核小样导出，
   核对 Train 使用的训练与验证 JSONL。
   小样的字段、图片和样本划分由该入口核对。`probe_sft_train_reader.py` 是编译服务的专用检查，
   研发沙箱不单独执行它，也不为此探测或安装 `datasets`。
   提交时使用通过小样的同一脚本。按计划确认 Dataset 是否交付验证文件。
   Train 直接读取已有固定验证集或仅 Eval 使用验证集时，保留原绑定，不从训练批次重切验证集，
   不复制或重新导出固定验证集。传 `train_uses_validation=False`、`fixed_validation_path=None`。
   Dataset 负责导出验证文件时传 `train_uses_validation=True`。从本批划分时省略 `fixed_validation_path`，
   从指定验证源导出时传该路径，保留原划分。
   收到终态回调后，核对原始输入、实际输出和划分，按当前 Project 任务及尝试登记配方和实际用到的脚本。
   Studio 成功后先核对输出目录中的 `verification.json` 和 `train_messages.jsonl`，按批准的输入、过滤和划分核实覆盖量。
   若确认漏数，暂停下游任务，不登记 `verified_outputs`。用 `record_plan_task` 为当前尝试登记 `business_status=failed`，
   在 `decision` 和 `evidence_paths` 中记录原因和证据。在授权和预算范围内修复配方并重测小样，
   为同一任务登记 `attempt+1` 和 `business_status=in_progress`，登记成功后再用新的 `out_id` 提交。
   将 Train 的动态训练输入绑定到该配方交付的训练文件，沿用计划确定的读取字段。
   仅当计划指定 Dataset 交付验证文件时，才将 Train 的验证输入绑定到该导出。
   已有分步研发任务沿用已登记证据完成。若后续 Train 修复改变了输入文件、读取字段或划分，
   登记最终导出脚本和成功 Train 的输入契约。通用 DataFlow 任务可按所选范式准备工作流。
   「从研发成果生成执行方案」复用成功研发配方，用 `pyromind_common.platform.preparation.verify_pipeline_locally` 在会话沙箱验证两份独立小样。
   `replay_of_task_id` 引用原成功 Dataset 研发任务。每批都检查 Train 实际读取的字段和划分，
   产出 `local-replay.json`。固化验收期间不提交 Studio 任务，平台执行留到 Project 调试。
   EDP 保存每片 task ID、run ID、Manifest 与输出目录，部分成功后不整批重投。
   DataFlow/EDP 平台任务（含具身
   case 的逐 episode 执行）等待终态回调。用户需要查看运行进度时，按
   [挂载进度参考](references/storage-progress.md) 从已知输出目录读取一次；不循环轮询。
   需介入平台任务时先用 `client.studio.stop(task_id)`，确认终态后再修改。
6. **分诊**：回调后先看 report.json / validation / verdicts，按失败分类决定
   resume 还是新 run；终止/失败时核实已有回执，修复可恢复的问题，在授权范围内继续执行。
   report.failures 非空时（failures.jsonl：无响应/截止/解析失败的记录），
   把其中的 input 行重组为子集输入补跑同一 pipeline 并合并产出，单条挂起
   不再阻塞整轮（墙钟截止见 llm-pipeline 的 pipeline-reference.md）。子集保留相对图片路径时，
   文件与原 source 放在同一目录；另存到其他目录时，先将图片引用按原清单目录转换为
   `/workspace/...` 绝对路径。图片必须在当前用户挂载的 Storage 内，禁止 `..` 和符号链接越界。
7. **交付**：展示产物与统计；场景内的产物契约与失败分类学以 playbook 为准。
   生成平铺 Vision 数据准备脚本时，train 和 val 共用同一导出逻辑：写每行 JSON 前，
   按该样本的源图片根将图片列转换为训练容器可读的 `/workspace/...` 绝对路径，
   保留图片顺序和监督字段。复用格式转换 playbook 的 `training_image_record`；统计与审计单独保存。返回实际 Storage 文件路径，
   下游训练直接使用这些文件，不要求再次复制或登记 Dataset Version。
   图片预览用 `get_storage_url` 取完整签名 URL 并以 Markdown 嵌入对话，让用户
   直接看图；保留完整签名 URL，不放进代码块。非图片产物（CSV/JSON/报告等）同样
   原样使用返回的 URL（含完整 `?X-Amz-...` 签名参数），去掉签名会 403，不要缩短
   或改写链接。仅在用户明确只要链接时改用普通链接。

一期边界：分布分析不读取 eval/rubric/badcase；不注册 Dataset Version 或
SQLite 元数据；不处理音视频。图片合成可复用、组合或编写策略；适用条件、
业务规则和验证依据写入合成计划，详见 gap-driven-synthesis，不默认沿用
其他场景的像素或类别规则。
