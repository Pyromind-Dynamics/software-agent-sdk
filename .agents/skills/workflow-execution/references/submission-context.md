# 平台任务关联与提交

`out_id` 是平台回调、任务记录和 Project task/attempt 的关联值，不是提交许可。
`blocked_by`、`waiting_for`、`is_current_turn` 等字段提供调度信息，由 Agent 结合实际输入、
工作流和已有平台回执判断下一步，不以这些字段决定是否允许提交。

Project 任务从已有上下文选择正确的 project、task、attempt 和操作类型，沿用既有 helper：

```python
from pyromind_common.platform.workflows import project_task_out_id

out_id = project_task_out_id(
    project_id=project_id,
    task_id=plan_task_id,
    attempt=attempt,
    task_kind="data_preparation",
)
```

训练使用 `workflow_run`，Studio 评测使用 `evaluation`；独立任务从 `PYROMIND_TASK_CONTEXTS`
选对应关联值。保留返回的字符串，确保平台任务和回调记录归属正确，不拼造关联值。
EchoMind 每次提交 Train 前先按[平台评测流程](../../inference-evaluation/SKILL.md#echomind-平台评测)登记托管 Watch。调度状态不影响此要求，逐 checkpoint 评测和独立测试走 `run_checkpoint_eval`。绑定 Frozen Reward 的项目按专用 Studio 协议执行。
工作流准备好且属于用户已授权的任务范围时，校验后直接提交；无需等待 Runtime 将任务标为就绪。
已启动的 Project 任务修复后将新 attempt 写入账本，在同一轮继续提交。下一次终端调用会同步最新账本；
不要编写“未调度到当前轮”或“新 attempt 上下文尚未就绪就退出”的判断。

提交前保存脚本、配置和已知产物目录。返回真实 task_id 后保存回执并简报进度，
终态回调后核验结果并继续原目标。Prepare Init 只核验 `prepare-init.json` 和对应产物，只有已启动的 Project 任务更新执行账本。
创建结果不确定时先用 `client.studio.list()` 核对已有任务，找到就复用；确认未创建后修复重试。
正常等待依赖回调，避免轮询或读取未完成产物。
