## 结果与恢复

平台 SDK 回执提供 task_id；调用方预先确定 run_id 和 staging.storage，并分别保存。
远端从实际 `output_dir` 挂载目录读取进度，按
[挂载进度参考](../../data-processing/references/storage-progress.md) 调用 `pyromind_common.platform.progress.read_progress`；
本机没有挂载时，只使用当前清单仍列出的进度入口。
用户要求停止整个工作流时，用 `client.studio.stop(task_id)`。
成功回调后还需核对本次运行的实际产物。

### 读取一次进度

`output_dir` 使用提交时保存的真实挂载目录，按需读取一次，不循环等待。

```python
from pyromind_common.platform.progress import read_progress

snapshot = read_progress(output_dir, tail_lines=5)
print(snapshot.model_dump_json())
```

### 停止本次任务

仅在用户要求停止时，用已记录的 `task_id` 调用；返回状态是停止请求回执。

```python
from pyromind_sdk import PyroMindAPIClient

with PyroMindAPIClient(max_retries=0) as client:
    task = client.studio.stop(task_id)
print(task.task_id, task.status)
```

回调后直读 output_dir 下的 report.json 和 metrics.json，核对样本数、
成功 prediction 数、完成评分数、通过率及执行错误。平台成功且计划要求的执行产物可读时，
记录 Eval 执行完成。报告如实列出质量未达标、模型返回无效、评分覆盖不足
等结果及其影响。指标未达标时保留评测报告。在已授权的模型改进闭环中，结合训练指标、badcase 和数据分布决定下一轮实验并继续执行；需要范围外资源或用户独有业务取舍时再澄清。
实际执行失败或必需的产物缺失、不可读时，记录对应的技术原因。

主报告交接时附上可读取的计分依据、覆盖情况和相关选模证据。区分阶段看板与用户要求的独立附件。
按请求核验附件内容、可用入口和版本关系。交互网页还要核对样本覆盖、搜索与分页。缺失材料如实说明。

评测报告的**首选交付链接**是
产品记录已登记、与当前授权运行匹配的稳定报告入口（浏览器仍需有效 Storage 凭据）。
已有入口可作为 `stable_report_url` 交给 `read_progress`，从 `evaluation_report_url`
原样取得；在最终回答中用 `[查看完整评测报告](稳定链接)` 展示。仅有 UUID、目录名或
HTML 文件不证明报告 API 已登记，不能自行拼接稳定 URL 或承诺页内打标自动保存。
缺少已确认入口时，对读取结果 `artifact_paths` 中实际存在的 HTML 调用 `get_storage_url`，
原样交付其返回 URL，并说明这是只读预览；需要人工标注时使用 `label_studio_project`。
不要把容器路径当成用户可打开的地址，也不要编造任何下载链接。
若两类链接都不可用，交付 Storage 位置及汇总，明确报告暂不可在线打开。
报告入口不要求本服务登录或 JWT 验签；Storage 拒绝访问时应检查当前浏览器的 Storage 凭据。

`operation="resume"` 配合原 `resume_run_id`，input_path 不变，不再传模型或配置参数，复用冻结配置。
独立 test 从原 staging 读取 validation-selection.json；不重新选模或改写冻结选择证据。
已有 prediction 不重复请求，仅补发缺失 prediction；业务不通过不等于需要重新推理。
模型来源、模型引用、数据内容、配置或评测脚本变化必须新建 full 运行。
LoRA 合并失败后用新运行目录重新合并，沿用已登记的 adapter 和基模。
Storage 模型使用不可变版本；clone/download 恢复仍执行同一准备节点，由平台处理缓存，
只保证来源声明和配置一致，不承诺远端同名模型内容不变。
活跃任务需先停止，等待停止成功后再续跑；提交结果不确定时不要盲目重复提交。

## 人工打标与独立报告

已有 badcase 的人工打标交给 [label-studio](../../label-studio/SKILL.md)，通过
`label_studio_project` 创建标注项目，保留样本、GT、预测和评分来源。
打标无需启动分布分析、重新评分或远端工作流。

用户明确需要全量分布统计或单独生成报告时，按
[独立产物契约](review-tasks.md) 使用 `operation="profile"` 或 `"report"`。
profile 统计数据分布，report 渲染已有结果，均使用 CPU，不调用模型。
评测报告内的独立复核运行仅用于用户明确选择该报告界面的场景，不能替代 Label Studio 打标。
rubric 变化后新建评分版本，保留旧结果和人工标注。

已知训练产物版本时可传 `source_checkpoint_version_id`。

## 研发成果固化

标准 Storage/checkpoint 评测在任务成功后自动归档重放声明；执行方案生成时直接复用已有
`runtime_candidate`。缺少生成声明的工作流按
[可重放绑定](../../workflow-execution/references/replay-bindings.md)核对归档情况；
保留固定验证集、完整节点与脚本，不重新设计流程。
