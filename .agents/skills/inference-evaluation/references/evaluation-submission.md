## 输入与评价标准

仅需预测或评分标准待校准时，可用 `mode="baseline_predictions"` 保留真实预测。样本只需稳定 ID、输入和媒体，配置写 `task_prompt` 和样本 JSONL 的 `baseline_dataset_sha256`。评分标准和视觉 Judge 在预测落盘后校准。需要确定性指标且已有 GT 和评分标准时按下列规则随 Init 评分。

用 `read`/`terminal` 直读 `/workspace` 下的测试集 JSONL，确认输入字段、GT、
媒体路径和代表性样本。媒体相对路径基于 JSONL 所在目录；不要重复设置数据集
目录为 `media_base_dir`。
读取 [输入字段与媒体映射](input-contract.md) 和
[GT 解析与 Rubric 配置](rubric-authoring.md)，
在当前工作区写出 `public_data/inference_dataset_config.json` 和
`public_data/inference_evaluation_config.json`。
写完评价配置后，按 Rubric 文档中所选 evaluator 的字段白名单逐项检查；
不同 evaluator 的字段不得混用，检查通过后再提交。

选择少量互不重复的评价维度，每项包含 name、criterion、weight、required 和 evaluator。
关键业务正确性高于格式要求。核心项可设 required，该项未通过时该样本的质量判定为不通过。
只评价能从数据和输出要求中确定的内容。GT 对照指标使用确定性 evaluator。
分类任务配置类别字段判等；要求结构化输出时检查 JSON；有框 GT 时按同坐标系配置 IoU。
读取 report.json / metrics.json 的 rubric_metrics：字符串类别有混淆矩阵、各类 Precision/Recall/F1
和 Macro-F1，框有总体 Precision/Recall/F1；关注业务关键类别的漏检、错放行和格式率、延迟。
未给出业务验收阈值时报告对照结果与差距，不将默认 rubric 通过阈值宣称为上线标准。

## 执行

只讨论方案或评价标准时，完成配置与说明即可。Studio 需要新预测时使用
`operation="inference"`，提供 `input_path`、`model_path`、
`dataset_config_path`、`evaluation_config_path`，参见
[执行契约](command-node-pipeline.md)。

Studio 工作流已选卡或仅用 CPU 时直接调用 `validate_workflow_dsl`，需要同时查看备选型号可传 `include_gpu_products=true`。写 DSL 前确需选卡时用 `get_available_gpu(purpose="workflow")`，跳过 Eval Jobs。平台 Eval Jobs 需要选卡时调用默认的 `get_available_gpu`，已知会话集群时传入完整的 `expected_cluster`。无可用 GPU 时工具会持续重查，资源恢复后从返回的 `gpu` 列表选择 `gpu_product` 并继续当前任务。仅查询即时状态时传 `wait_for_available=false`。返回的 `jobs` 表示平台 Eval Jobs 的访问状态。预检只读，Prepare 的基模评测通过 Studio Init 提交。
独立 SDK 客户端可用 `client.get_gpu_info(available_only=True)` 查询当前集群，返回项的 `display_name` 对应 `gpu_product`。

GPU 按任务实际需求选择：结合模型规模与精度、上下文长度、媒体分辨率和并发估算显存，
优先满足需求的最小卡型、最少卡数，并考虑平台资源可用性和排队情况。
明确填写 gpu_product、gpu_count；卡型须来自当前节点允许值，不沿用文档或旧任务中的型号。
不要默认使用 H200；仅在较小卡无法满足显存或必要性能要求，或用户明确指定时选用，
并简述选卡依据。样本量大不直接等于需要大卡，可通过分批、降低并发控制资源需求。

优先复用已确认的资源配置和本轮校验结果。需要确认卡型可用性时使用上述查询，缺少节点
资源字段时读当前节点定义或依据校验反馈补齐。正常准备只查看用户指定的数据与当前
会话文件，不扫描共享 `public_data` 或其他会话来统计 GPU 用法。
SDK 参数有具体缺口时定向读取对应参考，不先遍历源码或 schema，也不反复探测环境。

需要推荐模型时，合并当前集群 Clone Model 的实时候选与 `/workspace/models/` 已核实的缓存，
按任务、成本和可用资源推荐。复用本轮已核实的结果，文档示例仅供参考。

模型来源只写在 evaluation_config_path 指向的 JSON 的 model_source 中，不是提交参数。
storage 仅用于 Storage 中已有的模型文件，model_path 为其 Storage 绝对路径。
Storage 中没有目标模型文件时，使用 clone（Clone Model）或 download（Download Model）节点准备模型。
clone 时该字段为中心仓模型标识；download 时为外部仓模型名称，
download_source 支持 huggingface（默认）和 modelscope。
用户指定来源时遵从；未指定来源的模型标识先用 clone，由平台实时校验中心仓可用性。
中心仓不支持时说明原因并给出 download 选择，不静默切换来源，不维护固定模型名单。

`stage_evaluation` 冻结运行目录内的 workflow.py、脚本和配置，返回 `StagedEvaluation`。
用返回的 `workflow_path` 和 `name` 校验 DSL。需要同步画布时使用同一份冻结 DSL。
准备函数同时保存 `replay-declaration.json`，记录模型、输出和冻结资产的绑定。
将 `staged.replay_declaration_path` 与校验回执一起传给提交函数，由它绑定声明。
跨 terminal 沿用本轮的路径，不重新 staging，不重写 DSL 或固定评测集。
storage 使用 Inference → CPU；clone/download 在 Inference 前增加对应模型准备节点，
其 model_path 输出绑定 Inference.model_path，再连接 Inference.endpoint → CPU.param。
将已确认的 LoRA 适配器原路径填入 model_path，例如 Train 登记的 final_model，
或验证集选模记录中的实际适配器路径。评测配置的 model_source 写
`{"type":"checkpoint","kind":"lora","base_model":"/workspace/models/实际基模"}`。
已核验的 Train 工作流有明确 loader 时，填合并节点支持的同一 `model_type`。
准备函数将合并节点的输出连到 Inference，评分回执引用 Train 登记的原 adapter 路径。
不要手写评测 workflow.py 或通过另一入口重复提交；使用校验回执只提交一次。
无需在本机运行 GPU 推理；按 staging 契约发布冻结文件，不修改内置脚本，不传 script_path、model_profile、
output_schema 或 convert_format。不另提交工作流调试或正式工作流场景。
验证集选中的完整模型使用 `model_source.type="checkpoint"` 和 `kind="full"` 直接推理，
参见已有预测评分契约。不接受已有外部 endpoint 或自定义节点类型。

### 提交本次评测

提交前按[任务关联与等待约定](../../workflow-execution/references/submission-context.md)
选择上下文并准备脚本和配置。Prepare Init 在同一提交命令里核对 SDK 写入的 `prepare-init.json`。受理后简报任务 ID 并结束本轮，等待 Runtime 通知。不要用 SDK、终端或工具反复查询任务、日志和产物。恢复后按通知的 `init_files` 或回执的 `output_dir` 读取实际产物，不自行拼接目录。仅评测时交付报告即结束。
通过 Studio 提交的 Project 评测使用匹配 project/task/attempt 的
`out_ids["evaluation"]` 关联回调和记录；实际工作流就绪后直接提交，调度字段不作为门槛。
保存提交调用返回的任务 ID 和状态并简报进度。Runtime 在终态回调后自动恢复，
核验结果并继续原目标中的剩余工作。仅已启动的 Project 任务需要更新执行账本。

`validated_workflow_path` 是校验工具返回的回执路径，原样传入。
`replay_declaration_path` 为准备阶段保存的声明文件路径。
Prepare Init 使用[实验准备的提交示例](../../model-evaluation-preparation/references/baseline-init.md#训练前-init)，传 `init_task_prompt=task_prompt` 并核对回执。
以下示例用于其他评测。Studio Project 评测按上述约定替换 `out_id`。

```python
import json
import os

from pyromind_sdk import PyroMindAPIClient
from pyromind_common.platform.workflows import submit_validated_workflow

out_id = json.loads(os.environ["PYROMIND_TASK_CONTEXTS"])["evaluation"]
with PyroMindAPIClient(max_retries=0) as client:
    task = submit_validated_workflow(
        client, validated_workflow_path, out_id=out_id,
        replay_declaration_path=replay_declaration_path,
    )
print(json.dumps({"task_id": task.task_id, "status": task.status}))
```
