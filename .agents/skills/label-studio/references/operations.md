# 操作细节

## 校验配置（可选）

技能目录带了与服务端同规则的自检脚本：

```bash
python <技能目录>/scripts/validate_label_config.py <label_config.xml> --adapter <adapter>
```

声明了 field_map 时一并传入：`--field-map <field_map.json>`。

`<技能目录>` 必须是**绝对路径** —— 技能目录在 workspace 之外，相对路径
`.agents/skills/...` 只在 read/write/edit 工具里有效，terminal 里会找不到文件。
技能目录与 workspace 根同址，直接用 `ls "$PWD/.agents/skills/label-studio/scripts/"`
确认即可，不要全盘 `find`。
路径不确定就别折腾：直接跳到 create，它会在转换**之前**做同样的校验并返回可读
错误，结论一致；这一步只省一次全量转换的时间。退出码：0 通过，1 不通过
（打印原因），2 用法错误。

## 修改已有项目

`label_studio_project(operation="get", project_ref=...)` 获取当前配置 → 在 workspace 中修改
XML → 校验 → `label_studio_project(operation="update_config", ...)`，传入 `project_ref`、
`label_config_path` 和 `expected_config_version`。只有实际清单列出了独立入口时，才使用
`label_studio_get_project` 和 `label_studio_update_config` 别名。如果新 XML 删除了已有
标注使用的控件名，工具会拒绝更新。

## 按打标属性过滤

分类控件（`choices` 和各类 `*labels`）的值会被复制进 task data，于是 Data Manager
能按 `data.<控件名>` 这一列过滤。用户打开项目后自己选列、选值即可，不需要预先建
标签页。长文本控件不复制；要屏蔽某个分类控件，给它的绑定加
`"filterable": false`。

## 导出标注结果

使用 `label_studio_project(operation="export", project_ref=...)`；只有实际清单列出了
独立入口时，才使用 `label_studio_export_annotations` 别名。工具自动把标注结果转回
PyroMind 格式并保存到用户 Storage，并按该项目建立时的绑定把控件读回字段。

需要核验人工真值时，导出到独立版本目录，传 `include_review_evidence=True`，从
`review_evidence_path` 读取每个样本的全部提交和完整控件值。`READY` 表示导入完成，
`annotation_count` 是转换出的样本数。默认 `annotations.json` 只取最后一条标注和整图控件的首值。

按 `sample_id` 与输入清单核对覆盖，检查提交来源、取消状态、必填控件和多次提交是否一致。
仅有预测、空提交、来源不明和未解决的分歧留待复核。按任务口径保留明确的无目标判定和多选值。
已确认的预测允许与人工结果相同，不能只凭 `ground_truth` 标记推断是否完成人审。

导出之后要转训练格式时，走 data-processing 的 format-conversion 范式；训练
schema 不在本 skill 内定义。

## 图片链接

任务数据里的图片地址是**导入时写入的**，Label Studio 不会自己改写；但地址指向
的是 Label Studio 插件自己的 media 路由，它**不设到期时间**：每次渲染都用调用
方的平台会话重新向存储换取带签名的对象 URL。只要该账号仍然可用，旧项目里的图
就一直是可以渲染的。

因此**不要**向用户提"图片有效期""多久后失效""需要刷新"这类内容 —— 不存在这件
事。`refresh_media` 仍然保留（原地重签，任务 ID、标注与预测都不受影响，重复
执行也安全），但它是可选的维护动作，不必按期执行。

## 没有删除操作

工具**不提供删除项目**。建错了、或者用户要推倒重来，只能在 Label Studio 界面里
删（把 `open_url` 给用户，让他自己删）。

如果参数校验失败，先按错误提示修正字段，不要用相同参数原样重试。有效请求已提交但
结果未知时，才用相同参数幂等重试（会复用已有项目）。确实需要另一个项目时，传一
个不同的 `idempotency_key`。
