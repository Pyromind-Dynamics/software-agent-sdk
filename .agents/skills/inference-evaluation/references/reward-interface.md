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

确定性规则奖励可直接用下列自检。单独构造有区分度的小批次，例如两个标签不同的样本配同一条只命中首条的回答。真实预测全零时照实保留。仅当回答和标签一起逆序时，期望分数才跟着逆序。仅改变一侧时，对新的每一对调用 `score_case(case, text)` 重算，不能假设错配全为零。

```python
from pyromind_common.platform.rule_reward import check_rule_reward
# 文本标注可直接作为正确回答时，挑选回答 a 只匹配第一条的两个真实标签。
a, b = first_row["gt"], second_row["gt"]
# reward 是同时定义 score_case 和 studio_reward 的模块或对象。
cases = [{"gt": a}, {"gt": b}]
check_rule_reward(reward, [a, a], cases)
```

如果训练脚本只定义了接收 `ground_truth` 的批量函数，需显式提供独立的逐条评分函数 `score_case(case, text)`。它应使用已核验的评分逻辑，直接比较 `case["gt"]` 和回答，不能调用待测的批量入口。用下面的示例验证实际的批量入口。

```python
from pyromind_common.platform.rule_reward import check_rule_reward

a, b = first_row["gt"], second_row["gt"]
cases = [{"gt": a}, {"gt": b}]
check_rule_reward(business_reward, [a, a], cases, score_case=score_case)
```

此检查覆盖逐条、批次、双侧逆序、单侧错位、assistant 文本和单个 text 块。另验异常输入。仅适用于直接支持这三种回答形式的确定性回调，勿用于模型 Judge。

构造批次只能验证函数接口。实际 reader 的字段、采样展开和多图顺序可在获准的训练或试跑中核实。单独检查 GRPO reader 的参数见[独立读取检查](../../workflow-execution/references/submission-context.md#grpo-独立读取检查)。

## 编号像素框的逐样本 F1

仅当规则为整像素、编号从 0 或 1 开始的 `0. 类别 xyxy=[x1, y1, x2, y2]`，同类框按 IoU 降序贪心一对一、阈值含等号且空分母记零时使用。先核对数据中的类别拼写、无缺陷回答和批准的阈值。此规则和最大匹配数不同。

```python
from pyromind_common.platform.rule_reward import numbered_xyxy_reward_source

source = numbered_xyxy_reward_source(classes, no_defect=no_defect, iou_threshold=threshold)
```

将源码保存到会话目录下的全新文件。在本地导入该模块，用 `check_rule_reward` 验证后选用同文件的 `business_reward` 作为自定义训练入口。模块提供 `studio_reward` 和 `score_case({"gt": label}, prediction)`。在基线和候选评测中按同一规则累计 tp、fp、fn 后计算全局 F1。分别累计 format_error_samples 和 format_error_lines。真值无法解析时先核对格式，不能用预测结果替代真值。
