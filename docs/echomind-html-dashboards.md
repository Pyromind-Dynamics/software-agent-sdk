# RSI 阶段 HTML 看板

RSI 的模块导航、状态、任务尝试和历史选择由宿主维护。Dataset、Train、Eval 展开详情可以加载 Agent 生成的 HTML；无模板或加载失败时使用原有详情。看板不参与训练提交、Kafka 回调或业务报告交付。

## 图表与已有报告详情

研发和飞轮使用同一套展示：每个节点分成图表/表格数据区与已有报告详情区。
Agent 根据真实查询契约和报告结构选择业务字段，壳只负责授权、执行归属与数据读取。
不新增看板专用的模型总结，也不在页面刷新时调用模型。已有报告中的文字可直接展示。

| 节点 | 数据区 | 报告详情 |
| --- | --- | --- |
| Dataset | 当前数据集的真实数量、划分、分布或核验表 | 已登记报告的原有字段、核验项和产物 |
| Train | 能力就绪后读取实时指标，分别展示关键值及趋势 | 已有训练结果与报告字段；未就绪时明确等待 |
| Eval | 实际评分和维度数据，适合时使用图表或表格 | 已有报告正文、明细和可用样本入口 |

两区使用 `data-rsi-section="data"` / `data-rsi-section="report"` 作为展示检查标记，
不要求各 Project 使用固定业务字段。原始 JSON 放在默认关闭的调试详情里。
只有状态文字与整段 JSON 的 Train 页面不符合展示目标。

参考实现位于 `stage-dashboard/references/train.html` 和 `report.html`。
Agent 先读取对应参考，结合 inspect 的实际字段调整；参考文件不自动替换真实 Project 的模板。

## 生成、报告交付和调整

Stage Report Agent 同时负责业务报告和 HTML；Main 只推进主链路，不为展示生成 HTML、
发送 steer 或等待看板完成。它仍是现有 Stage Report 执行框架，不增加第二套 Runtime。

- 报告交付：宿主提供当前展示契约和可信参考，Agent 可在一次 `submit_report` 中
  返回报告 JSON 和可选的 `presentation: {html, sdk_version, metrics?}`。
  合格 HTML 直接登记，不额外调用模型。HTML 不合格或缺失不影响已成功的业务报告。
- 仅展示模式：Train 提交前的等待态看板、用户调整以及无合格候选时的局部修订，
  复用同一个 Stage Report Agent，只开放 `inspect_dashboard` 和 `register_dashboard`。
  宿主固定项目、节点、执行及权限，模型不能访问终端或提交业务任务。
- 用户调整：点击“调整展示”，填写改动方向后提交。请求直接进入后台展示任务，
  不进入 Main 对话或实验队列；完成后自动替换，过程中保留旧看板。

仅展示任务保存独立状态，允许带新鲜请求凭据恢复；凭据、报告原文不写入任务记录。
最多三次登记尝试，候选校验计入预算。执行与登记前复核选择、配置和原模板，防止
旧任务覆盖修正后的节点；同一执行的人工方向优先于自动维护。
失败保留旧模板/标准详情，业务报告状态不变。发布和历史绑定只读。

看板直接融入节点详情，沿用节点的展开与收起。壳不再显示独立卡片、模板工具栏或
技术页脚；通过隔离消息通道同步内容高度，页面内容变化后自然扩展/收缩。
修订状态按选择保留，折叠再展开仍能继续等待新版；成功、失败与被替代分别结束跟踪。

登记通过代表静态格式校验通过，不能证明真实浏览器呈现。展示检查与参考页面帮助
发现缺失图表、Train 未读取指标、默认展开 JSON 等问题；这些提示不改变业务任务状态。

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

报告详情默认收起，只在需要原始正文或执行证据时展开。模板优先使用带 report
标记的 details；壳对旧模板的 report section 自动加默认收起的容器，不修改保存的
HTML 或报告，现有图表、指标和 checkpoint 选择保持可见。展开/收起会同步内容高度。

## 多 checkpoint 与步数进度

多候选 Eval 报告默认显示全部候选对比，并提供当前查看 checkpoint 切换。
报告选中的交付模型与用户当前查看模型分别标明，切换不改变评分、推荐或部署。
相同执行刷新保留查看选择，换轮次或执行重置；缺失指标不使用其他候选补齐。
全量评测和固定小样/基线分别显示口径，原有 summary/findings 仍属于报告整体。
字段由 Agent 按当前报告映射，查询壳不规定所有 Project 使用 reports/selected_step。

Train 的 SeriesPage 可选返回 progress：current_step、可空 total_steps、source。
合法总步数存在时可显示当前/总步数和比例；未知总量时只显示已完成步数及不定进度。
trainer_state 指最近保存的 checkpoint 快照；task_log 指已识别的训练日志步数。
响应 observed_at 表示读取时间。该比例不代表包含模型合并等后处理的整个工作流进度。
无来源、超时或非法总量不影响原有曲线，也不推算比例。进度缓存按实际任务隔离，
checkpoint 补读复用15秒节流和有界预算，避免每个指标独立扫描目录。

## 保存和历史

模板以内容摘要生成稳定ID，保存在当前会话 product/dashboards 下，配有完整性校验。展示选择按 Project、节点、计划、执行尝试、任务和报告区分。

发布时固定每个节点当时采用的模板引用，重复发布不会重写。旧 release 没有模板绑定时显示原详情。后续研发修改不会改变已经固定的飞轮历史。模板独立于必需业务报告，不会使已完成任务重新进入报告等待。

## HTTP 和前端

沿用 Project 鉴权，新增 observations 下的：

- GET `/dashboard`：精确查询当前 view、context、模板和方法目录。
- GET `/dashboard-state`：只返回当前context，状态刷新不重复传HTML和方法目录。
- POST `/dashboard-templates`：兼容既有客户端的模板登记。
- POST `/dashboard-authoring`：提交含方向与 request_id 的后台生成/修订请求。
- GET `/dashboard-authoring/{job_id}`：读取少量任务状态，不重复返回候选 HTML。
- GET `/dashboard-series`：使用此模板指标描述读取真实时序。
- GET `/dashboard-report`：读取此执行和报告的内容。

模板所有权和执行归属由后端校验。飞轮节点解析 PublishedGraph、GraphRun、StageRun 和 TaskRun 后交 Runtime；研发绑定当前计划中的真实执行。样本和媒体复用现有 evaluation-runs / model-reports 的授权接口。

前端 StageDashboardSlot 在尚无模板时低频发现首次生成产物，首次找到后停止发现查询；用户修订期间跟踪后台 Job 与模板版本，预算内自动替换。HTML 与旧训练组件只挂载一套。模板和执行身份固定，正常状态更新不重载 iframe。RSI 使用紧凑布局，内容高度随图表和报告变化。

## 在当前工作台使用

研发视图展开 Dataset、Train 或 Eval 后，自动加载随研发登记的 HTML。没有模板或模板出错时继续显示标准详情；模板生成后宿主发现并切换展示，用户无需为正常研发逐个点击。

“调整展示”是次要恢复入口，先收集用户改动方向，再调用专用后台接口。Main 的待输入或待授权不阻挡纯展示修订；项目与历史的只读权限仍然生效。

已有会话沿用正常配置升级；展示由 Runtime 的当前研发事件调度。后台 Agent 按宿主契约、指标定义和真实样例生成或修订，不批量重写历史。仅格式检查通过不冒称浏览器已验收。

节点状态、业务确认、报告重试和逐checkpoint评测入口由宿主保留，HTML负责数据展示。已发布历史使用固定模板关联，当前研发的修订不会重写历史。

## 验证与兼容

原Project没有HTML时继续显示标准详情；旧报告、指标接口和Serialized事件保持可读。Vite可通过AGENT_API_PROXY_TARGET指定独立测试后端，未配置时保留原8000默认值。

新能力的静态、授权、报告归属、模板版本与发布冻结由测试覆盖。前端验证注入、数据读取、失败回退、显示范围和请求取消。真实云平台和在线模型效果需要用测试Project做集成验收，自动化夹具不等于模型输出质量保证。

参考页面的行为验证覆盖指标能力后到、增量与重复点、分页和缺口、终态有限尾读、
缺失报告及鉴权失败。相同 HTML 分别绑定研发和飞轮夹具，检查可见数据与已有报告，
不能只凭一次 `getTask()` 成功就宣称图表已就绪。
