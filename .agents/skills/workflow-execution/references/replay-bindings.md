# 从成功工作流声明可重放绑定

固化只声明替换位置，保留归档成功图的全部节点、连线、固定参数和脚本。
引用固化入口提供的 `references.<stage>.workflow`；不要重新生成训练或评测图。
已有 `runtime_candidate` 时直接复用。

标准 SDK Eval 在研发提交前记录绑定，沿用该次研发的配置、资源和授权上下文：

```python
import json
from pathlib import Path

from pyromind_common.platform.evaluation import bind_evaluation_replay, stage_evaluation
from pyromind_common.platform.workflows import submit_workflow

prepared = stage_evaluation(
    options, files=files, staging=staging, runtime_dir=runtime_dir, run_id=run_id,
)
print(prepared.workflow_path, prepared.replay_declaration_path)
```

用 `validate_workflow_dsl` Tool 校验 `prepared.workflow_path`，从返回的
`validated_workflow_path` 读取实际图。下一次 terminal 使用上一步输出的
`replay_declaration_path`，再附加声明并提交该次研发：

```python
workflow = json.loads(Path(validated_workflow_path).read_text())
workflow = bind_evaluation_replay(workflow, Path(replay_declaration_path))
task = submit_workflow(client, workflow, out_id=out_id)
```

`bind_evaluation_replay` 返回带声明的完整图，不执行评测。成功任务归档后，固化入口
提供的 `runtime_candidate` 已包含对应运行配置，无需 Agent 再反推命令或绑定。

以下示例的节点索引来自该实际图，输入名来自运行阶段端口。固定验证集不变时，
直接保留图内原值，不增加 Dataset 切分或验证文件产出。

```python
from pyromind_common.platform.workflow_replay import (
    prepare_replay_binding,
    replay_runtime_config,
)

binding = prepare_replay_binding(
    workflow,
    workflow_bindings={"nodes[0].data.config.train_data_path": "train_dataset"},
    workflow_templates={"nodes[1].data.config.output_path": "{output_uri}"},
    original_inputs={
        "train_dataset": original_train_path,
        "output_uri": original_output_dir,
    },
    output_uri="/workspace/echomind/{project_id}/{graph_run_id}/{stage_run_id}/train",
    artifact_selection="merged_model",
    assets=asset_sha256_by_path,
)
runtime = replay_runtime_config(workflow, binding)
```

示例仅说明接口：必须按真实图填写参数路径和原始值，模型选择按真实训练产物填写。
模板支持 `{input}`、`{input.parent}`、`{input.name}`；挂载根固定为 `/workspace` 的
PathJoin 可绑定 `{input.storage_relative}`。原值代回必须完整还原归档图。
固定参数不重新推断；脚本/配置以版本路径和 SHA256 固定，不抄写长脚本。

Train 替换训练文件与每轮输出；基模和固定训练验证集沿用原配置。
Eval 替换本轮模型与报告输出，保留固定评测集、评分代码和报告资产；
有动态评测集端口时声明对应位置。不得根据 Eval 结构删改 Train 的合并节点。

自定义 Eval 的模型输入使用 Project 的 `candidate_model` 端口。`output_uri` 指向
本轮 JSON 报告文件；命令中的 `--output-dir` 使用 `{output_uri.parent}`。例如，原图
含合并节点和评测命令时，按真实图替换下列参数路径：

```python
binding = prepare_replay_binding(
    workflow,
    workflow_bindings={"nodes[0].data.config.lora_path": "candidate_model"},
    workflow_templates={
        "nodes[0].data.config.output_path": "{output_uri.parent}/merged-model",
        "nodes[2].data.config.command": evaluation_command_template,
    },
    original_inputs={
        "candidate_model": original_candidate_model,
        "output_uri": original_evaluation_report,
    },
    output_uri=(
        "/workspace/echomind/{project_id}/{graph_run_id}/{stage_run_id}/eval/report.json"
    ),
    artifact_selection="evaluation_report",
    assets=asset_sha256_by_path,
)
runtime = replay_runtime_config(workflow, binding)
```

`evaluation_command_template` 保留原命令的固定参数、评测集和资产路径，仅在明确的
模型参数与输出目录位置使用 `{candidate_model}` 和 `{output_uri.parent}`；按原字段的
路径口径选择 `.storage_relative` 等投影。它是本地模板变量，不得声明成新的
`evaluation_command` 动态输入。静态核验须同时检查原图还原与 Project 实际端口渲染。

将含 `replay_binding` 的 runtime 写入固化入口指定的配方 JSON，交由编译器静态核验。
固化阶段不提交平台任务、不运行模型、不强求两批小样；真实执行在采用后的 Debug 验证。
缺少源脚本、模型类型或业务决定时，明确报告具体缺口，不伪造证据。
