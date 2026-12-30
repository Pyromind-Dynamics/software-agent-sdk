# Reward 逐例复核

用于平台复核卡。已批准且仍适用的冻结版本可直接复用。

| 场景 | 提交工具 | 批次依据 |
| --- | --- | --- |
| Prepare | `review_reward_cases` | 本会话已核验 Init 的预测和任务指令 |
| 已激活 Project 新建或修订 Reward | `review_iteration_reward` | `sdk_query(operation="iteration_baseline")` 对应的原 Init。`get_project_reward` 返回当前生效版本 |

## 样本与批次

在 `public_data/rubric_work/` 下保存批次和自包含 HTML。`baseline_run_id` 用 Init Run ID，`predictions_sha256` 对完整原始 `predictions.jsonl` 按字节计算，保留换行和错误行。`cases` 放 1–12 条可核验的真实预测，`case_id` 取原始 ID。推理失败和构造示例不作为真实判分证据，空答等真实输出按原样保留。

每条只提交下列四个字段。分项 ID 与 `rubric.json` 对应，`machine_level` 属于 `levels`。HTML 展示输入、可用参考、原始输出、分项证据及总分。图像按输入顺序用 data URI 内嵌。修改 HTML 后先更新其摘要，再计算最终批次文件的 `batch_sha256`。

```json
{
  "case_id": "<原样本 ID>",
  "overall_score": 1,
  "html_artifact": {"path": "public_data/rubric_work/v1/case_1.html", "sha256": "<文件摘要>"},
  "criteria": [{"id": "match", "label": "匹配", "levels": ["匹配", "不匹配"], "machine_level": "匹配", "reason": "预测与参考答案一致，得 1 分。"}]
}
```

Prepare 的 `platform` 终端可从已登记回执定位原预测。下例假定 `cases` 已按上述结构生成，`batch_path` 是本轮新文件的相对路径。

```python
import hashlib
import json
import os
from pathlib import Path
from pyromind_common.platform.paths import from_storage_api_path

cid = os.environ["PYROMIND_PREPARATION_CONVERSATION_ID"]
receipt = json.loads((Path("/workspace/agent-runs") / cid / "prepare-init.json").read_bytes())
run = Path(from_storage_api_path(receipt["output_dir"]))
with (run / "predictions.jsonl").open("rb") as stream:
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
batch = {"baseline_run_id": receipt["run_id"], "predictions_sha256": digest, "cases": cases}
raw = json.dumps(batch, ensure_ascii=False, allow_nan=False).encode()
with Path(batch_path).open("xb") as stream:
    stream.write(raw)
print({"batch_path": str(batch_path), "batch_sha256": hashlib.sha256(raw).hexdigest()})
```

## 选模后的对照卡

`sdk_query(operation="checkpoint_status")` 或 `eval_inspect` 可定位选定 Run 的 `predictions_path`。入选 checkpoint 的预测按 ID 单列为补充证据，卡片可编辑的分项和总分仍对应原 Init。独立测试集不参与复核。

有登记的选模报告 `comparison` 和完整预测时，可在 `local` 使用[制卡脚本](../scripts/review_cards.py)。Init 的 `report.json` 需含 `run_id` 和 `predictions_sha256`，`run_manifest.json` 需含 `evaluation_config.task_prompt`。将 `SCRIPT` 设为调用脚本路径，运行 `PYTHONPATH=.agents/skills/model-evaluation-preparation/scripts python -B "$SCRIPT"`。下例适用于原验证行与 Init 的 `sample` 一致、训练集有独立 ID、评分器返回 `overall_score` 和 `criteria` 且批量入口支持 `cases` 的情形。

```python
from review_cards import ReviewCards

cards = ReviewCards(init_dir, comparison, predictions_path)
scores = cards.calibrate_pairs(train_path, validation_path, parse_record=parse_record,
                               score_case=score_case, studio_reward=studio_reward)
for key, title in chosen.items():
    initial, selected = scores[key]
    cards.add(key, title=title, prompt=inputs[key], reference=references[key],
              init=initial, selected=selected)
print(cards.save(new_revision))
```

`new_revision` 是新的目录名。图片可用 `image_sheet(panels)` 生成 `image` 参数。双图检测可用 `cards.add_detection(key, title=title, scores=scores, reference_boxes=reference_boxes, predicted_boxes=predicted_boxes)`，两个回调返回 `[(类别, 原图像素 xyxy), ...]`。其他数据布局可直接使用上面的批次格式。

## 提交与反馈

将 `batch_path`、`batch_sha256` 一次传给对应工具。有完整[候选包](reward-freeze.md)时一并传 `candidate_directory`、`judge_kind` 和 `requirements`。只有批次时可以先收集反馈。卡片打不开时修复证据并重发。修订评分器时用原预测生成新批次，保留旧版。认同某条判分、整体修改意见和普通对话确认都不能代替冻结批准。
