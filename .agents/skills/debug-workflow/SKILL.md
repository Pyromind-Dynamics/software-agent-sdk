---
name: debug-workflow
description: >-
  对当前 Pyromind 工作流进行测试/调试/debug/试跑，在平台上执行并根据报错修复。
  请求同时包含配置修改时，先用 generate-workflow-dsl 修改并校验，再继续已授权的调试。
  使用固定 test mode 执行，保留实际调试预算与终态回调。
  用户可能会用"测试"“test”“调试”“debug”“试跑”等任意说法表达同一个诉求：把工作流提交到平台
  真实跑一次。驱动"触发测试 → Kafka/callback 终态自动续跑会话 → 失败则按报错内容局部修改
  再测；成功则验证结果并继续原任务中尚未完成的工作"。
---

# 测试 / 调试 Pyromind 工作流

处理已授权的工作流测试。请求含配置修改时，先使用 generate-workflow-dsl 完成 DSL 修改
和校验，再继续测试。只要求生成或修改工作流时，交付校验后的 DSL。

## 入口与准备

先用 `validate_workflow_dsl(test_mode=True)` 校验，
再从返回的 `validated_workflow_path` 读取实际测试图；实际图缺失时修复 DSL 或校验产物后重试。
`dsl_path` 缺省为 `public_data/workflow_canvas/workflow.py`。

先确认当前 DSL 已存在；测试提交前先用上述测试模式校验。不要用本地
bash/Python 执行声明式 `workflow.py`。正式运行使用 workflow-execution，
不能把测试成功当成已正式发布。

## 提交与回调

已获用户调试授权、取得测试校验返回的有效 `validated_workflow_path` 后提交一次：

```python
import json
import os
from pathlib import Path
from pyromind_sdk import PyroMindAPIClient
from pyromind_common.platform.workflows import DebugBudget, submit_debug_workflow

workflow = json.loads(Path(validated_workflow_path).read_text(encoding="utf-8"))
out_id = json.loads(os.environ["PYROMIND_TASK_CONTEXTS"])["workflow_debug"]
budget = DebugBudget.load(Path(os.environ["PYROMIND_DEBUG_STATE_PATH"]))
with PyroMindAPIClient(max_retries=0) as client:
    task = submit_debug_workflow(
        client, workflow, out_id=out_id, budget=budget, validated=True,
    )
print(task.task_id, task.status)
```

该函数固定 `execution_mode=test`，受理后在文件锁内更新并保存预算。
使用当前环境提供的调试关联；不要另建计数器。预算保存失败但带实际任务 ID 时只修预算，不再创建任务。
提交成功返回 `task_id` 和初始状态，保存回执并简报进度。Runtime 等待 Kafka/callback
后自动接续原任务。Pending/Running 时不重复提交，也不在 terminal 轮询等待。

超时、断连或未取得任务 ID 时，先核对回调和平台，复用已创建的任务；确认未创建后修复重试。
已终止的失败调试经修复后属于新尝试，继续消耗本轮预算。

收到对应调试任务的终态后：

| 终态 | 下一步 |
|---|---|
| Succeeded | 核验结果并推进原目标中的剩余工作；仅调试请求在交付结果后完成，复用已通过的测试。 |
| Failed / Error | 读取实际错误和节点文档，局部修复或重生成相关 DSL，校验后按用户已授权的调试范围再测。 |
| Terminated | 说明终止结果，结合错误决定是否需要修复或用户决策。 |

默认调试轮次最多接受 10 次任务，达到后重新分析原因和剩余任务预算。
有已验证的新修复且原授权仍覆盖后续尝试时，可自行开始下一轮，无需重复请求授权。
SDK 使用 `DebugBudget.load(path, maximum=...)` 设置本次上限并保留同一路径的累计 accepted；
工具入口使用 `reset_round=true` 并在 note 记录改变的方案。用户明确的资源或停止限制仍需遵守。
同一报错连续两轮没有进展时，重新核对相关节点文档，避免机械重复。

正式运行的终态按 workflow-execution 处理。单步测试成功只是长任务中的阶段结果。
反馈只报告实际状态与关键证据，不整段粘贴日志。
