## Thinking Init 响应解析

要求 Thinking 时，使用内置预测工作流，向 `stage_prediction_init` 传 `generation={"chat_template_kwargs":{"enable_thinking":True},"require_reasoning":True,"limit":0}`，保留已约定的其余解码参数。

Thinking 会先校验首条待推理样本。内置评测优先读取 `reasoning` 或 `reasoning_content`，也能从 `<think>思考</think>答案` 或模板已预填起始标签的 `思考</think>答案` 分离出两部分。每条预测的 reasoning 和最终答案都必须非空。不要把普通答案充当思考。仅在已确认 Studio 启动器支持时向 stage_prediction_init 传入 `reasoning_parser_env`（一组解析器环境变量名和解析器名）。默认省略，启动日志中 parser 为空不影响尝试内置解析。

若旧工作流已终态失败，保留旧回执。先按下节核对本次失败原因。非格式问题应先解决实际故障，避免重复提交。

## Thinking Init 响应格式自修复

仅处理已授权的内置预测 Init。收到失败回调后，核对当前任务和本轮回执中的 `task_id`、`run_id`、平台终态。用户已暂停、任务已过期、已有运行中或待确认的提交时不要重投。准备期核对 `prepare-init.json`，迭代期核对 `iteration-init.json` 和 `sdk_query(operation="context")`。

1. 在 sdk_local 用失败回执的 UUID 调用 `inspect_init_response_repair(run_id=run_id)`。评测程序已在内存中用实际失败响应验证候选规则。只查看校验结果，不要将响应正文、请求或凭据贴入对话。
2. 仅当 `status=ready`，且字段或标签能明确对应思考和最终答案时，沿用返回的 `response_parser` 暂存新任务。不得自行填写答案、交换字段、调整评分器或关闭 Thinking。

```python
from pyromind_common.platform.evaluation import (
    inspect_init_response_repair, stage_init_response_repair,
)
repair = inspect_init_response_repair(run_id=run_id)
if repair["status"] == "ready":
    print(stage_init_response_repair(run_id=run_id, response_parser=repair["response_parser"]))
```

3. 使用返回的新工作流和重放声明，已暂存时沿用该 run。准备期按[基线评测流程](../../model-evaluation-preparation/references/baseline-init.md#训练前-init)校验、提交并核对新回执，保留原 `init_purpose`。已激活的 SFT 项目先用 record_plan_task 将失败的 Init attempt 加一并置为 in_progress，重新查询 context，确认本次 evaluation 关联和空的任务列表，再按[已激活 SFT 项目重新执行 Init](iteration-baseline.md#已激活-sft-项目重新执行-init)第 2、3 步校验、提交。只允许一次格式修复重试。每次新提交都要重新验证首条真实样本和完整验证集。checkpoint Eval 继承核验通过的规则。

4. `blocked`、无证据、校验失败或修复后再次失败时停止自动重试并报告原因。截断时核对输出长度，内容缺失时核对模型模板和推理配置，格式冲突时不要猜测映射。旧任务缺少证据时不改写旧回执。
