# 冻结 Reward 的评分回调

平台冻结候选包时生成训练入口 `studio_entry.py:studio_reward`，运行时校验清单并加载冻结版本的 `reward.py`。通过 `get_project_reward` 获取当前项目的实际入口。普通 Init 的 `agent_rubric` 配置另见[内置评分算子](rubric-authoring.md)。

## 三个顶层函数

| 函数 | 数据约定 |
| --- | --- |
| `parse_record(record)` | 返回字典。推理样本可以没有 `response`。核对 Init 的 `sample` 和训练行各自的标签字段，参考答案只交给评分端 |
| `score_case(case, response)` | 返回 0 到 1 的有限数值，或包含 `overall_score` 的字典。未提供 `passed` 时，Eval 默认仅满分通过 |
| `studio_reward(completions, cases)` | 逐条使用同一评分逻辑，按输入顺序返回等长的有限数值列表，每项在 [0, 1]。单例返回字典时取 `overall_score` |

`cases` 为必填参数时，平台可将等长的 `ground_truth` 或 `gt` 转成 `{"gt": value, "reference": value, "sample": {"gt": value}}`，并解包单条 assistant 文本消息。若接收 `**kwargs` 且 `cases` 可选或省略，原始参数直接透传，回调自行解析标签及消息。图像输入见[视觉 Judge](visual-judge.md)。

## 接口核验

用候选包的独立副本验证单条和批量得分、顺序、标签对齐以及纯字符串与单条 assistant 消息的一致性。样本缺少必要字段、标签冲突、长度不一致或 Judge 调用失败应抛错。保留模型真实输出，包括空答和格式错误。

构造批次只能验证函数接口。实际 reader 的字段、采样展开和多图顺序可在获准的训练或试跑中核实。单独检查 GRPO reader 的参数见[独立读取检查](../../workflow-execution/references/submission-context.md#grpo-独立读取检查)。
