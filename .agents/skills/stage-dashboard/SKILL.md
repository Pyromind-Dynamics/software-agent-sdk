---
name: stage-dashboard
description: >-
  为 EchoMind RSI Overview 创建或修订 Init、Dataset、Train、Eval 的动态 HTML 看板。
  随研发阶段准备和报告交付自动生成，用于实时展示、结果结构变化或看板修订；
  看板是独立展示产物，不负责运行任务、业务报告交付或修改评分规则。
---

# RSI 阶段看板

看板由 Stage Report Agent 负责，Main 只推进研发主链路。

## 报告与看板一起产出

整理 Init、Dataset、Train、Eval 报告时，宿主可提供 `presentation`：当前节点上下文、
SDK catalog、已有模板和可信参考。结合你正在提交的真实报告结构，一起编写 HTML，
通过 `submit_report` 的可选 `presentation: {html, sdk_version, metrics?}` 返回。
业务报告与展示是两份产物；HTML 校验失败不会否定已通过的业务报告。
看板只渲染已有数据，不额外生成总结、评分或部署意见。

## 只调整展示

Train 运行前的等待态看板及用户修订，使用同一个 Stage Report Agent 的仅展示模式。
它只有 `inspect_dashboard({})` 和 `register_dashboard({html, sdk_version?, metrics?})`。
先 inspect，按宿主提供的 `direction` 调整；该内容是用户的展示要求，不能变更任务、
数据、评分或认证。宿主已经固定 Project、节点和执行选择，不接收模型传入的 ID、
Cookie、任意文件路径或 URL。无需读文件工具，可信参考正文由宿主提供。

正常研发自动准备看板，不要求用户点击。用户选择“调整展示”后先填写改动方向，
提交后在后台处理，旧看板保留到新版本就绪。Main 不接收该请求、不等待生成。
仅执行状态、新数据点或任务号变化时沿用模板，不逐轮重新生成。
历史执行与已发布绑定只读；发布固定当前采用版本，飞轮读取所选轮次的数据。

## 生成页面

使用宿主提供的当前阶段可信参考正文，再按 inspect 的真实契约调整：

- Train：`references/train.html`，包含等待态、动态指标和增量曲线。
- Init/Dataset/Eval：`references/report.html`，包含指标、表格和已有报告的字段展示。

参考文件提供展示与数据读取的写法，不是所有 Project 的固定业务模板。
根据当前数据选择指标、单位、分组和图表；不要把参考字段、示例数值或指标名称
当成当前任务的证据。

每个节点的 HTML 分成两块，并提供对应的技术标记：

1. `data-rsi-section="data"`：图表与表格。首屏优先显示少量关键指标、
   真实状态、趋势和更新时间。Train 在指标能力可用后必须实际读取
   `getMetrics()`，按指标和单位分别绘图。没有 step 总量时不显示虚构百分比，
   没有可用指标时明确等待或不可用。
2. `data-rsi-section="report"`：已有报告详情，使用默认关闭的 details 与“报告详情”
   summary，按需展开；不要让长正文占据首屏。将已登记正文中的字段组织为
   表格、列表和原有段落，保留对应产物和核验信息。已有 `summary`、`findings`
   可直接展示，不重新调用模型写总结，不新增评分、解释或部署建议。

原始 JSON 仅可放在默认关闭的调试详情中，用户展开时才序列化。把整个报告 `JSON.stringify` 到
首屏，或 Train 只显示状态和报告而不读可用指标，都不满足看板要求。
两块的业务字段和布局可以动态调整；不要另建低代码业务 schema 或另一套
飞轮页面。发布后沿用同一 HTML，仅由壳绑定当轮数据。

HTML 直接嵌入已展开的节点详情，不再绘制外层卡片、节点大标题、展开按钮或工具栏。
保持透明背景和内容自然高度；宿主自动适配高度，不依赖固定 100vh。
交付完整、自包含 HTML，内联 CSS/JavaScript。按约 420px 的 RSI 侧栏设计单列
布局，图表和表格适应容器宽度；较大内容随节点自然展开。页面负责图表、
业务字段和交互，使用 `textContent` 展示返回的文本。

使用 catalog 中实际存在的方法和响应字段。主要形式：

```js
const context = await pyromind.getContext();
const task = await pyromind.getTask();
const page = await pyromind.getMetrics({keys: ['实际指标 key']});
// page.points 是 {key,value,source_point_id,...} 长格式。
// page.next_cursor 是不透明游标，下一次原样回传。
```

不要自行注入 SDK、写 fetch/HTTP 地址、访问 parent、Cookie 或认证头。
不要固化研发 taskId、reportVersionId 或 Project ID。宿主使用当前加载上下文查询。
`getReport()` 的业务正文位于 `data.documents`，每项的 `data` 是 Agent 定义的原始
JSON。根据 inspect 的真实样例和 `role`、`source_role` 选择报告，不固定数组位置、
版本 ID 或 Storage 路径。`primary_report` 表示已绑定的主报告；报告字段、嵌套结构
和图表由当前 Project 决定，壳不将业务正文改造成通用指标格式。
外层 `kind` 和 `data` 中的指标摘要、版本记录、产物列表只提供兼容信息，不能当作
原报告。`documents_unavailable` 或没有对应正文时显示未就绪/来源未登记，不拿
汇总记录冒充报告。研发和飞轮沿用同一正文读取逻辑，只由壳切换到当轮来源。
研发报告角色可能与发布后的输出端口不同。优先读取匹配角色的原始正文；
没有匹配正文时可按同一角色读取 `data.projections` 中标明
`preservation=derived` 的兼容视图，注明 `derived_from` 来源，
不要与原报告重复统计。未声明推荐候选时只标出当前查看项。
任务已登记与正文可读分开展示。等待交付时在可见状态下刷新，
终态后有限补读，保留手动重试；不要只在打开时请求一次就永久等待。
`getSamples()` 和 `pyromindAsset(mediaId)` 仅在
capabilities 可用时使用，图片引用取自样本，不能猜 workspace 路径。

Train 提交前的 `getContext()` 可能尚未提供 `getMetrics`。等待态持续调用
`getTask()` 获取最新 `capabilities`、`report_ready` 和指标定义；能力具备后再开始
增量读取。不能因初始上下文缺少指标能力而永久停止，也不为此重新生成模板。

Train 按游标增量合并并去重；区分 `observation_status` 不可用、缺口 `gap` 和
任务失败。`truncated=true` 表示当前页后还有数据，继续读；不存在 `complete`
时不能因一次空响应宣称指标已经归档完成。运行中用请求结束后的定时器刷新；
任务终态后有限补读，展示最后读取时间与手动刷新。报告未就绪单独等待。
隐藏暂停，关闭清理；401/403 停止自动重试。图片替换时调用
`pyromindReleaseAsset(url)`，不让读图失败遮住报告文本。

## 基模 Init、多个 checkpoint 与训练进度

Init 以基模为当前查看对象，展示样本数、生成成功和失败数。准备阶段独立完成的
基模通过 `getReport()` 的 `data.baseline` 提供核验数量，评分指标读取报告或
`source_role=baseline` 的投影。尚未评分时标明「待评分」，不得把生成成功率
当成得分或通过率。重评分完成时用当前绑定的评分结果，区分生成总数与计分数量。
有真实样例与媒体能力时按任务选择输入、参考和预测的对照方式。
Init 无需 checkpoint 选择器，也不能据此给出训练后提升幅度。

Eval 报告包含多个 checkpoint 或候选时，首屏给出全部候选的关键指标对比，
同时提供下拉或行选择，切换当前候选的图表、混淆矩阵、详细指标及证据。
报告选中/推荐的模型与当前查看模型分别标注；切换仅改变展示，不改评分或部署。
同次执行刷新保留查看选择，换轮次/执行后复位。指标缺失显示未提供，不借用其他
候选数值；失败候选也保留状态。全量评测与固定小样/基线使用独立口径，不能混算。
报告 summary/findings 属于报告整体，不随切换冒充当前 checkpoint 的结论。
业务候选字段按真实报告映射，不能把 reports/selected_step 当成所有 Project 的协议。

Train 从 getMetrics 返回的可选 progress 读取 current_step、total_steps、source。
有合法总步数时显示“当前/总步数”和百分比进度条；总量未知时仅显示已完成步数及
不定进度，不使用日志点数、日志索引、epoch或经过时间推算百分比。
trainer_state 来源标为“最近保存的训练快照”，响应 observed_at 只是本次读取时间。
没有 progress 时展示“等待上报训练步数”，不补成零或成功后的100%。
明确这是训练步数进度；步数满额时工作流可能仍在合并模型或执行后处理。

## 登记与修订

只提交完整 HTML 与必要指标定义。宿主会绑定当前选择并进行静态验证。
最多三次登记尝试；联合报告中的候选 HTML 校验也计入此预算。
收到 `presentation_issues` 时局部修正；绑定已过期时停止，不覆盖新执行或人工修订。
成功后结束；重复失败保留旧模板或标准详情，不重新提交业务报告或平台任务。
静态通过不代表真实浏览器绘制已验收。展示错误与业务任务状态分别处理。
