# 自定义 Metrics 与 Reward

只在平台内置项不能表达业务目标时生成脚本。训练生成场景不生成或提交数据清洗任务。

## 统一资产链路

1. 根据真实样本和业务目标确定可复现的评分规则与函数名。
2. 用 `write` / `edit` 在 `public_data/<name>.py` 创建单个脚本；不得写会话根目录、知识库或 Skill 目录。
3. 检查函数签名、返回类型、空输入和异常样本；能本地导入时做一次最小调用。本地模式用 `python3 -B` 核验普通 Reward 脚本，`$PYROMIND_SDK_PYTHON` 在 local 模式未设置。部分写入后先核对现有文件和摘要，不重复复制。
4. 远端 Storage 已挂载为 `/workspace`，先确认真实目标目录，再将脚本写入或复制到该目录。
   用文件大小和 SHA-256 核对目标文件与已验证脚本一致。保留写入回执中的完整子目录，避免从文件名重新拼接路径。
   例如，自检时导入自定义模块 `reward_module` 后，用 `source = Path(reward_module.__file__).resolve(strict=True)` 和 `payload = source.read_bytes()` 取实际文件，打印 `source, len(payload), hashlib.sha256(payload).hexdigest()`。
5. 只使用实际落位并核对过的 `/workspace/.../<name>.py`，拼成 `<storage_path>:<function_name>`。
6. 文件落位或核对失败立即停止；不得猜测路径或先写 DSL 后补传。

本机没有 Storage 挂载时，用已配置的 `pyromind_sdk.StorageClient` 调用
`storage.upload_file(local_path, object_name)`，核对实际发布的对象路径与内容。
Storage 连接不可用时报告缺口，不把本机路径当作已发布的 Storage 文件。

## Metrics

调用本文件前应已按阶段契约排除内置 Metric；能用系统 `MetricsConfigBuilderNode` 时不要生成脚本。

自定义指标函数契约：

```python
from typing import Any


def business_metric(
    gt_text: str,
    pred_text: str,
    sample: dict[str, Any],
    *,
    metrics_name: str | None = None,
) -> dict[str, float] | None:
    key = metrics_name or "business_metric"
    score = 1.0 if pred_text.strip() == gt_text.strip() else 0.0
    return {key: score}
```

- 分数通常归一化到 0～1；无法评分的样本可返回 `None`。
- 返回 dict 必须含 `MetricsConfigBuilderCustomNode.name` 对应的键。
- `entry` 填已核对的 Storage 文件路径，例如 `/workspace/<实际目录>/metric.py:business_metric`。

## Reward

调用本文件前应已按阶段契约排除内置 Reward；业务自定义项使用
`RewardItemBuilderCustomNode`。

自定义 reward 接收批量模型输出并返回等长分数列表。对于按文本 GT 计分的规则，
直接按以下接口在提交前试调用，无需搜索 SDK 安装目录。优先用训练清单中已核实的
一条标签作正例，保留类别拼写，分别验证纯文本、嵌套消息和无效预测。核对规则与
批准的评分程序一致，包含解析、边界、匹配次序和空样本处理。下面只演示精确匹配。

```python
from typing import Any


def business_reward(
    completions: list[Any],
    ground_truth: list[str] | None = None,
    **kwargs: Any,
) -> list[float]:
    labels = ground_truth if ground_truth is not None else kwargs.get("gt")
    if (not isinstance(labels, (list, tuple)) or len(labels) != len(completions)
            or not all(isinstance(label, str) for label in labels)):
        raise ValueError("Expected one text label per completion")

    def text(value):
        if isinstance(value, list) and len(value) == 1:
            value = value[0]
        if isinstance(value, dict) and value.get("role") == "assistant":
            value = value.get("content")
            if isinstance(value, list) and len(value) == 1:
                block = value[0]
                if isinstance(block, dict) and block.get("type") == "text":
                    value = block.get("text")
        return value.strip() if isinstance(value, str) else None

    return [float(text(c) == label.strip()) for c, label in zip(completions, labels)]
```

**奖励冒烟测试**

用同一条已核验且有正例的真实标注替换 `label`，用实际入口替换 `business_reward`。将预测、对应标签、预期值写在同一行，按行拆出批次。避免在预测中插入异常样本后仍按下标截取另一组标签。仅在完全匹配为满分且空输出为零分的规则下使用这组预期值。

```python
cases = [
    (label, label, 1.0),
    ("", label, 0.0),
    ([{"role": "assistant", "content": label}], label, 1.0),
    ([{"role": "assistant", "content": [{"type": "text", "text": label}]}], label, 1.0),
]
completions, labels, expected = map(list, zip(*cases, strict=True))
assert business_reward(completions, ground_truth=labels) == expected
assert business_reward(completions, gt=labels) == expected
```

- 上面的入口测试检查消息格式。如果另用 [check_rule_reward](../../inference-evaluation/references/reward-interface.md) 检查逐条配对，请使用两种标签使同一回答得到不同分数。单标签批次无法验证标签错位。对独立批量函数使用 `check_rule_reward(business_reward, [a, a], [{"gt": a}, {"gt": b}], score_case=score_case)`，其中 `score_case(case, text)` 按已核验规则独立评分。
- 标签可由第二个位置参数、`ground_truth` 或清单列 `gt` 传入。缺失或数量不符时中止核查，
  避免用空串填充或静默截断。不要强制要求 `ground_truths` 参数。
- 规则评分保持确定性；使用模型 Judge 时沿用已复核的模型、规则和调用配置。
- 返回长度必须与 completions 一致；处理嵌套 completion 前先规范化结构。
- `entry` 使用已落位并核对的 Storage 路径；`kwargs` 非空时代表 factory 参数 YAML。
- 多个 reward 通过 `RewardConfigBuilderNode.reward_item_1...reward_item_5` 组合。
- 冻结 Reward 使用模型 Judge 时，`submit_validated_workflow` 会自动将原冻结入口包装为 factory，
  通过 `kwargs` 传入已复核的 Judge 配置。平台当前把这些参数明文保存到任务配置，
  包括 API key。单独准备或本地复现 factory 时可调用以下 helper，不要打印返回的 `kwargs`。

```python
from pyromind_common.platform.preparation import StagingDirectory
from pyromind_common.platform.reward_worker import prepare_training_reward

worker = prepare_training_reward(
    entry=frozen_studio_entry,
    manifest_sha256=frozen_manifest_sha256,
    staging=StagingDirectory.mounted(training_assets_directory),
)
reward_dsl = (
    'reward = RewardItemBuilderCustomNode(name="rubric", weight=1.0, '
    f'entry={worker["entry"]!r}, kwargs={worker["kwargs"]!r})'
)
```

将 `reward_dsl` 的字面量节点定义写入正式 DSL。factory 规范化训练图片并调用原冻结评分入口。
生成文件应放在训练可读的 Storage 目录。
本地复现时可清除独立进程的 `DF_*` 环境变量，按 `kwargs` 调用 factory，
再用实际图像执行返回的评分函数。将该 reward 接入 `RewardConfigBuilderNode` 和训练节点的 `reward_config`。

## DSL 回填

`entry` 填 `<storage_path>:<function_name>`，节点签名查 `workflow-contracts.md` 的 Reward 与
Metric 节。路径必须与已核对的 Storage 文件一致；不要把 `public_data/...` 等 Agent 工作区
本地文件路径填入节点。
