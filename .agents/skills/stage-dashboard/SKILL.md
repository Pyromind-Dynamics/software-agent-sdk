---
name: stage-dashboard
description: >-
  为 EchoMind RSI Overview 创建或修订 Dataset、Train、Eval 的动态 HTML 看板。
  随研发阶段准备和报告交付自动生成，用于实时展示、结果结构变化或看板修订；
  看板是独立展示产物，不负责运行任务、业务报告交付或修改评分规则。
---

# RSI 阶段看板

使用现有 `product_versions` 工具的 `inspect_dashboard` 和 `register_dashboard`。
宿主绑定当前 Project 与执行身份，HTML 通过注入的 `pyromind` 方法读数据。

## 随研发自动产出

看板是研发阶段的自动展示产物，不等待用户点击，也不询问是否需要生成。
阶段准备时先 inspect，已有兼容模板直接复用；已知契约足够时生成等待态页面。
Train 在已确认指标定义后、提交平台任务前准备看板。Dataset/Eval 的报告可读后，
在正常结果交接中自动生成或补齐看板，不另建实验任务。

修复、重试或变更数据处理、训练与评测配置后，重新核对当前节点的数据结构和
指标定义；契约变化时修订模板，不能假设此前报告交接会为同阶段再次触发。
仅任务 ID、执行状态或新数据点变化时使用相同模板，由壳绑定当前执行，不重复生成。
自动生成只处理当前已确认节点和执行，不补写无关历史，不覆盖已发布的模板。
发布时由宿主固定当前采用的版本；飞轮轮次复用该版本并读取本轮数据。
手动入口仅用于重新生成、修订和错误恢复，不是流程的必经步骤。

## 读取契约

先调用：

```json
{
  "action": "inspect_dashboard",
  "command_id": "dashboard-inspect-train",
  "arguments": {"project_node_id": "实际节点 ID"}
}
```

读取返回的 `context`、`catalog` 和已有 `template`。节点 ID 来自当前已确认计划，
不要按显示名称猜 ID。有多个训练尝试或报告时，通过 `run_id`、
`report_version_id` 或 `analysis_job_id` 明确选择，并将相同选择带到登记。
这些 action 只管理当前研发 Project，不能传其他 Project、飞轮轮次或凭据。

已有兼容模板时复用；没有模板或数据契约变化时生成。Train 在配置/指标定义已知后
即可生成等待态，不等训练完成。Dataset/Eval 在报告结构或真实样例可读后完善。
缺少真实样例时展示等待或未配置，不发明数据；未开放的方法不调用。

## 生成页面

交付完整、自包含 HTML，内联 CSS/JavaScript。按约 420px 的 RSI 侧栏设计单列
布局，图表和表格适应容器宽度；较大内容可由宿主放大查看。页面负责图表、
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

## 登记与修订

调用 `register_dashboard`，arguments 提供相同 `project_node_id` 和执行选择，
以及 `html`、`sdk_version: "rsi-html-v1"`。只有需要声明经真实数据源确认的指标时
才提供 `metrics`，不要用虚构的 key 通过配置绕过数据可用性。

```json
{
  "action": "register_dashboard",
  "command_id": "dashboard-register-train-1",
  "arguments": {
    "project_node_id": "实际节点 ID",
    "sdk_version": "rsi-html-v1",
    "html": "<!doctype html><html>...</html>"
  }
}
```

按返回字段局部修正失败原因。最多尝试三次；重复同错时停止，保留已有模板或
标准详情，简短说明展示尚未就绪。原请求重试复用 command_id，修改内容后用新 ID。
静态检查通过只代表格式可加载，不能宣称浏览器已实际正确绘制业务数据；用户或
工作台反馈脚本/SDK错误时，用当前 inspect 契约修订。

看板登记不调用 `deliver_plan_outputs`，不填写业务报告回执，不修改任务状态。
也不为验证看板而重新提交训练、轮询平台任务或阻塞进入下一阶段。
