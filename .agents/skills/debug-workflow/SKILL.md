---
name: debug-workflow
description: >-
  在平台试跑用户已授权调试的 Pyromind 工作流，根据报错修复。模型效果测试用 inference-evaluation。
  请求同时包含配置修改时，先用 generate-workflow-dsl 修改并校验，再继续已授权的调试。
  使用固定 test mode 执行，保留实际调试预算与终态回调。
---

# 测试 / 调试 Pyromind 工作流

处理已授权的工作流测试。请求含配置修改时，先使用 generate-workflow-dsl 完成 DSL 修改
和校验，再继续测试。只要求生成或修改工作流时，交付校验后的 DSL。

GRPO reader 的测试模式可能读取 0 行，不能证明样本映射通过。不要重投相同测试或自行切换模式。另有真实样本运行授权时，参见[独立读取检查](../workflow-execution/references/submission-context.md#grpo-独立读取检查)。

## 入口与准备

确认当前 DSL 已存在后，用 `validate_workflow_dsl(test_mode=True)` 校验，
将返回的 `validated_workflow_path` 原样作为测试校验回执。缺少回执或出现
`artifact_unavailable` 时，修复问题后重新校验。
`dsl_path` 缺省为 `public_data/workflow_canvas/workflow.py`。

不要用本地 bash/Python 执行声明式 `workflow.py`。正式运行使用 workflow-execution，
不能把测试成功当成已正式发布。

## 提交与回调

已获用户调试授权、取得测试校验返回的有效 `validated_workflow_path` 后提交一次：

```python
import json
import os
from pathlib import Path
from pyromind_sdk import PyroMindAPIClient
from pyromind_common.platform.workflows import DebugBudget, submit_validated_workflow

out_id = json.loads(os.environ["PYROMIND_TASK_CONTEXTS"])["workflow_debug"]
budget = DebugBudget.load(Path(os.environ["PYROMIND_DEBUG_STATE_PATH"]))
with PyroMindAPIClient(max_retries=0) as client:
    task = submit_validated_workflow(
        client, validated_workflow_path, out_id=out_id, budget=budget,
    )
print(task.task_id, task.status)
```

该函数固定 `execution_mode=test`，受理后在文件锁内更新并保存预算。
使用当前环境提供的调试关联；不要另建计数器。预算保存失败但带实际任务 ID 时只修预算，不再创建任务。
提交成功返回 `task_id` 和初始状态，保存回执并简报进度。Runtime 等待 Kafka/callback
后自动接续原任务。Pending/Running 时不重复提交，也不在 terminal 轮询等待。

出现 `WorkflowSubmissionUncertain` 时，先按[任务关联与等待约定](../workflow-execution/references/submission-context.md)
核对回调和平台，复用已创建的任务，确认未创建后再修复重试。
已终止的失败调试经修复后属于新尝试，继续消耗本轮预算。

收到对应调试任务的终态后：

| 终态 | 下一步 |
|---|---|
| Succeeded | 核验结果并推进原目标中的剩余工作；仅调试请求在交付结果后完成，复用已通过的测试。 |
| Failed / Error | 读取实际错误和节点文档，局部修复或重生成相关 DSL，校验后按用户已授权的调试范围再测。 |
| Terminated | 说明终止结果，结合错误决定是否需要修复或用户决策。 |

默认调试轮次最多接受 10 次任务，达到后重新分析原因和剩余任务预算。
有已验证的新修复且原授权仍覆盖后续尝试时，可自行开始下一轮，无需重复请求授权。
SDK 使用 `DebugBudget.load(path, maximum=...)` 设置本次上限并保留同一路径的累计 accepted。
用户明确的资源或停止限制仍需遵守。
同一报错连续两轮没有进展时，重新核对相关节点文档，避免机械重复。

正式运行的终态按 workflow-execution 处理。单步测试成功只是长任务中的阶段结果。
反馈只报告实际状态与关键证据，不整段粘贴日志。
