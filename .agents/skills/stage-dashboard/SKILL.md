---
name: stage-dashboard
description: >-
  为 EchoMind RSI Overview 创建或修订 Dataset、Train、Eval 的动态 HTML 看板。
  用于阶段准备、训练任务已绑定后的实时展示、结果结构变化或看板加载错误；
  看板是独立展示产物，不负责运行任务、业务报告交付或修改评分规则。
---

# RSI 阶段看板

使用现有 `product_versions` 工具的 `inspect_dashboard` 和 `register_dashboard`。
宿主绑定当前 Project 与执行身份，HTML 通过注入的 `pyromind` 方法读数据。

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
`getReport()` 返回当前报告，使用其 `kind` 区分报告类型、`data` 读取正文；`getSamples()` 和 `pyromindAsset(mediaId)` 仅在
capabilities 可用时使用，图片引用取自样本，不能猜 workspace 路径。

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
