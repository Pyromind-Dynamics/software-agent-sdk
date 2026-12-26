# 平台任务关联与提交

`out_id` 是平台回调、任务记录和 Project task/attempt 的关联值，不是提交许可。
`blocked_by`、`waiting_for`、`is_current_turn` 等字段提供调度信息，由 Agent 结合实际输入、
工作流和已有平台回执判断下一步，不以这些字段决定是否允许提交。

托管 LoRA 复用已批准的 Init 基模时，从 `sdk_query(context)` 读取 `baseline_model_path`。
只有挂载路径能直接用于合并。将已确认的目录作为 `model_path`，在 `sdk_local` 内检查。

```python
from pyromind_common.platform.training_data import inspect_training_model

print(inspect_training_model(model_path))
```

核对返回的路径、模型类型、架构和权重信息。函数按索引检查每个权重分片，仅读取元数据。
模板可保存在 `chat_template.json`、Jinja 文件或分词器配置中，不能用单个文件名判断可用性。
常规视觉训练提交会用离线处理器渲染实际样本并检查长度，无需手写同一套预检。
如处理器检查报错，先核对模型和处理器环境。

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
EchoMind 每次提交 Train 前先按[平台评测流程](../../inference-evaluation/SKILL.md#echomind-平台评测)登记托管 Watch，确认 `managed=true`。调度状态不影响此要求。
Frozen Reward 同样由 Watch 自动绑定。所有 checkpoint 在同一 Eval 选模任务中使用基模 Init 的固定验证集，禁止重复提交 SDK 推理。
仅当计划明确包含独立测试时，选模完成后再用 `run_checkpoint_eval` 评测选中模型。
仅已批准的历史 Frozen Reward 计划可沿用原有的 [Studio 选模任务](../../frozen-reward-evaluation/SKILL.md)。
工作流准备好且属于用户已授权的任务范围时，校验后直接提交；无需等待 Runtime 将任务标为就绪。
已启动的 Project 任务修复后将新 attempt 写入账本，在同一轮继续提交。下一次终端调用会同步最新账本；
不要编写“未调度到当前轮”或“新 attempt 上下文尚未就绪就退出”的判断。

提交前保存脚本、配置和已知产物目录。返回真实 task_id 后保存回执并简报进度，
终态回调后核验结果并继续原目标。Prepare Init 只核验 `prepare-init.json` 和对应产物，只有已启动的 Project 任务更新执行账本。
遇到 `WorkflowSubmissionUncertain` 时，用 `client.studio.list_tasks_by_out_id(out_id)`
分页核对当前关联下的任务和回调。多个分片或尝试可能共用同一关联值，需核对本次任务与已知 ID。
查到多条或暂未查到时不要选首条或自动重投。确认未创建后再修复重试。
正常等待依赖回调，避免轮询或读取未完成产物。
