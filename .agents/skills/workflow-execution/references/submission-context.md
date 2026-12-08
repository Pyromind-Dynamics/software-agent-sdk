# 平台任务提交约定

## 选择关联值

Project 任务使用 `PYROMIND_PROJECT_EXECUTIONS`，按当前批准计划的 project、task、attempt
精确匹配，不按阶段顺序或列表首项猜测。每次恢复执行时读取当前环境，不复用上轮关联值。
`is_current_turn` 仅提示调度器本轮选中的任务。用户在对话中继续已批准的实验时，可以直接提交匹配且已就绪的 attempt。
任务有 `blocked_by` 时核对并推进可完成的前置工作；`waiting_for` 表示等待已提交任务的回调。
缺少本次操作的 `out_ids` 时核对计划和前置回执，由 Runtime 更新调度；不拼造关联值，
不得退回 `PYROMIND_TASK_CONTEXTS` 绕过。上游平台任务成功不等于下游已满足全部执行条件。

以下 `project_id`、`plan_task_id`、`attempt` 来自当前批准计划；`operation_kind` 按本次
提交用途选择，例如训练为 `workflow_run`、评测为 `evaluation`、数据准备为 `data_preparation`。

```python
import json
import os

executions = json.loads(os.environ["PYROMIND_PROJECT_EXECUTIONS"])
matches = [
    entry for entry in executions
    if entry["project_id"] == project_id
    and entry["task_id"] == plan_task_id
    and entry["attempt"] == attempt
]
if len(matches) != 1:
    raise ValueError("Current Project task and attempt are unavailable")
entry = matches[0]
if entry.get("blocked_by") or entry.get("waiting_for"):
    raise ValueError("Project task is not ready for submission")
out_id = entry["out_ids"][operation_kind]
```

将取得的完整字符串原样传给提交接口，不解析字符串内部、不拼造关联值。
只有不属于 Project 的任务（例如准备阶段的独立基线评测）才从
`PYROMIND_TASK_CONTEXTS` 选择对应操作的关联值；不能把 Project 任务改称独立任务规避关联。

## 提交与等待

提交前完成计划、脚本和配置修改，并保存已知的运行标识与产物目录。
提交调用输出真实 `task_id` 和状态后，保存回执并简报进度。Runtime 在任务等待期间挂起执行，
终态回调后自动接续原目标，无需用户再次发消息。正常等待依赖回调，避免轮询或读取未完成产物。
回调恢复后，用已保存的任务 ID 核对结果、更新账本并继续剩余的数据、训练、评测或报告工作。
创建没有返回任务 ID 时，主动用 `client.studio.list()` 按提交名称和时间查找，再按实际工作流或输出目录核实归属。找到已创建的任务就沿用其 ID 继续；确认创建失败后修复重试。结果仍有歧义时说明核对结果。
