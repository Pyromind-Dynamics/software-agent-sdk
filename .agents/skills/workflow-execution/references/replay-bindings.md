# 从成功工作流复用重放声明

优先复用成功任务归档提供的 `runtime_candidate`。保留本次研发的配置、固定参数、数据和冻结资产。
标准 LoRA SFT 的训练输入和输出由提交函数自动绑定。标准 LoRA GRPO 使用直连的冻结 Reward Builder、挂载基模和可选的固定验证文件时，提交函数同时声明基模和验证文件，并为代码型 Reward 留存清单与训练适配器摘要。标准评测的重放声明由准备函数生成。

## 准备评测

```python
from pyromind_common.platform.evaluation import stage_evaluation

staged = stage_evaluation(
    options, files=files, staging=staging, runtime_dir=runtime_dir, run_id=run_id,
)
print(staged.workflow_path.relative_to(root), staged.name, staged.replay_declaration_path)
```

把相对路径和名称传给 `validate_workflow_dsl`。保存工具返回的 `validated_workflow_path`，
与本轮打印的 `replay_declaration_path` 配对。跨终端沿用原路径，避免重复准备。

## 提交评测

按[任务关联与等待约定](submission-context.md)选取当前评测的 `out_id`。
提交函数会在创建任务前核对校验回执并绑定声明。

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

## 固化核验

- 按本轮成功阶段固化。直接读取已标注 JSONL 的 Train → Eval 不创建 Dataset，
  不提供 Dataset 任务 ID 或配方。Train 的 train_dataset 绑定运行时 source_batch，
  使用本轮采集的训练文件，字段沿用已确认的 training_data.train_fields。
  有 Dataset 时继续使用它的已核验输出。

- Train 保留基模、固定验证集和已验证的训练设置，按本轮输入替换训练文件和输出目录。
- Eval 保留评测集、评分代码和报告资产，核查本轮 `candidate_model` 和报告输出。
- 使用已有声明和归档结果，不手写绑定或根据节点顺序猜测参数。缺少重放声明、源脚本、
  模型类型或业务决定时，指出对应任务和缺失项，不改写已验证的工作流。
- 固化阶段只做静态核验。实际执行在采用方案后的 Debug 验证中进行。
