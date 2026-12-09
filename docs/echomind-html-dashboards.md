# RSI 阶段 HTML 看板

RSI 的模块导航、状态、任务尝试和历史选择由宿主维护。Dataset、Train、Eval 展开详情可以加载 Agent 生成的 HTML；无模板或加载失败时使用原有详情。看板不参与训练提交、Kafka 回调或业务报告交付。

## Agent 生成和登记

看板随已确认的研发流程自动产出，不要求用户单独发起生成。主 Agent 在阶段准备时读取契约、复用或生成模板；Train 在指标定义确认后、平台任务提交前准备等待态页面，Dataset/Eval 在报告可读后的正常交接中自动补齐。看板失败保留标准详情，不阻塞业务执行。

主 Agent 的 `product_versions` 提供两个动作：

```json
{"action":"inspect_dashboard","command_id":"inspect-train","arguments":{"project_node_id":"train"}}
```

返回当前执行上下文、可用方法和真实报告样例（可用时）。根据返回内容写自包含 HTML，再登记：

```json
{
  "action":"register_dashboard",
  "command_id":"register-train-dashboard",
  "arguments":{
    "project_node_id":"train",
    "sdk_version":"rsi-html-v1",
    "html":"<!doctype html><html><head><title>Training</title></head><body><p id='state'>等待</p><script>pyromind.getTask().then(t=>document.getElementById('state').textContent=t.execution_status)</script></body></html>"
  }
}
```

已有兼容模板直接复用，执行状态变化或新增数据点由壳绑定当前上下文读取。修复、重试或配置变化后，主 Agent 重新核对结构和指标定义，必要时修订模板；同一阶段之前已完成一次报告交接，也不能跳过这次核对。

提交平台任务后继续遵守同步任务号后进入空闲等待回调的规则，不为看板轮询平台。不要把 HTML 放到业务报告的输出字段里；登记失败返回具体错误，按技能预算有限修订，重复失败则继续显示标准详情。

登记通过代表静态格式校验通过，不代表页面语义、业务指标正确或浏览器渲染已验收。宿主监测脚本错误、方法错误和首次实际读取超时，并支持回退、刷新模板及查看源码。

## 注入方法

公开 `__PYROMIND_CONTEXT__` 与 `window.pyromind`，以及 `pyromindAsset` / `pyromindReleaseAsset` 别名。Cookie、集群认证头不进入生成 HTML。

| 方法 | 说明 |
| --- | --- |
| getContext() | 当前 Project、节点、研发/飞轮、尝试、报告、指标描述和可用能力 |
| getTask() | 当前精确执行状态、报告交付状态和就绪情况 |
| getMetrics({keys,cursor,limit}) | 当前 Train 增量时序；保持真实长格式 points |
| getReport() | `{kind: observation 或 evaluation, data: ...}`；依 inspect 样例渲染 |
| getSamples({query,cursor,limit}) | 当前已登记评测来源的样本分页 |
| getAsset(mediaId) | 当前评测报告内媒体的 Blob URL |
| releaseAsset(url) | 释放页面创建的媒体地址 |
| notify({type:'data-updated'}) | 可选展示提醒，不控制工作流 |

方法绑定加载时所选的任务、报告和尝试，不允许 HTML 覆盖 Project、taskId、reportId 或任意请求 URL。当前能力无法唯一定位时明确返回 unavailable。

getReport 的外层 data 保留原 metrics/files/summaries 或模型版本摘要，供旧看板兼容。业务正文从 `data.documents` 读取，每项的 `data` 原样保留 Agent 定义的 JSON 字段。稳定的是查询方法、报告角色和来源绑定，不要求不同 Project 使用同一套报告字段。

研发侧根据已验证交付回执关联的主报告输出读取正文，避免把宿主提取后的回执当原报告；飞轮侧根据发布节点、所选轮次、执行尝试与 checkpoint 的已登记报告引用读取当轮正文。页面按 `role` / `source_role` 选择报告，不固定数组位置、研发版本 ID 或文件路径。发布固定 HTML，执行层产出当轮报告，壳负责授权查询。

正文最多4份、每份48KiB。缺少绑定、鉴权失败、读取失败或超限通过 documents_unavailable 明确说明，不扫描目录猜文件、不返回其他轮次报告，也不把版本汇总当成正文。旧 Dataset/Train 轮次若只登记了 JSONL 或模型、没有报告来源，就保留标准产物详情并说明正文未登记。

## 训练指标

返回沿用 `SeriesPage`：每点含 key/value/source_point_id/log_step/training_step 等；next_cursor 为不透明游标。按 source_point_id 合并，truncated=true 时继续取分页，gap 和 observation_status 分别显示。

真实数据源没有最终归档完成标志。任务终态后允许有预算的补读，保留最后读取时间和手动刷新，不能把空页当最终完整。页面隐藏暂停，切页和卸载取消；宿主25秒预算大于后端12秒读取预算。

登记时可提供该 Train 的 MetricConfig 描述。结构、唯一性和数量受校验；存在真实任务时尝试试读。`declared` 表示仅声明，`observed` 表示已实际读到，不能把未出现的指标补成0。

## 保存和历史

模板以内容摘要生成稳定ID，保存在当前会话 product/dashboards 下，配有完整性校验。展示选择按 Project、节点、计划、执行尝试、任务和报告区分。

发布时固定每个节点当时采用的模板引用，重复发布不会重写。旧 release 没有模板绑定时显示原详情。后续研发修改不会改变已经固定的飞轮历史。模板独立于必需业务报告，不会使已完成任务重新进入报告等待。

## HTTP 和前端

沿用 Project 鉴权，新增 observations 下的：

- GET `/dashboard`：精确查询当前 view、context、模板和方法目录。
- GET `/dashboard-state`：只返回当前context，状态刷新不重复传HTML和方法目录。
- POST `/dashboard-templates`：校验登记展示模板。
- GET `/dashboard-series`：使用此模板指标描述读取真实时序。
- GET `/dashboard-report`：读取此执行和报告的内容。

模板所有权和执行归属由后端校验。飞轮节点解析 PublishedGraph、GraphRun、StageRun 和 TaskRun 后交 Runtime；研发绑定当前计划中的真实执行。样本和媒体复用现有 evaluation-runs / model-reports 的授权接口。

前端 StageDashboardSlot 在尚无模板时低频发现首次生成产物，找到后停止发现查询。HTML 与旧训练组件只挂载一套。模板和执行身份固定，正常状态更新不重载 iframe。RSI 为紧凑布局，复杂图表可以放大查看。

## 在当前工作台使用

研发视图展开 Dataset、Train 或 Eval 后，自动加载随研发登记的 HTML。没有模板或模板出错时继续显示标准详情；模板生成后宿主发现并切换展示，用户无需为正常研发逐个点击。

“重新生成／修订看板”是次要恢复入口，用于人工要求改变展示或修正页面错误。该操作复用主 Agent 的 immediate 消息通道，带节点和执行选择，不进入实验任务队列，也不直接提交工作流或修改业务报告。待用户确认或待授权时，先处理现有请求。

已有会话沿用正常的配置版本升级获得自动生成指引；正在执行的会话等空闲后应用。Agent 先 inspect 当前节点，按宿主提供的能力、指标定义和真实样例生成 HTML，再 register。已有 Project 在后续当前研发事件中应用新指引，不批量补写已结束的历史执行；需要补齐当前展示时也可使用恢复入口。仅格式检查通过不冒称业务渲染正确；用户反馈或浏览器错误仍需修订。

节点状态、业务确认、报告重试和逐checkpoint评测入口由宿主保留，HTML负责数据展示。已发布历史使用固定模板关联，当前研发的修订不会重写历史。

## 验证与兼容

原Project没有HTML时继续显示标准详情；旧报告、指标接口和Serialized事件保持可读。Vite可通过AGENT_API_PROXY_TARGET指定独立测试后端，未配置时保留原8000默认值。

新能力的静态、授权、报告归属、模板版本与发布冻结由测试覆盖。前端验证注入、数据读取、失败回退、显示范围和请求取消。真实云平台和在线模型效果需要用测试Project做集成验收，自动化夹具不等于模型输出质量保证。
