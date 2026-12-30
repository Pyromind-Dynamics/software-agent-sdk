# 用冻结 Reward 重评原 Init

适用于已保存 Init 预测的基线重评分。核对原 Run、验证集、预测摘要及批准回执的 `frozen_reward.manifest_sha256`。已有同版成功回执可直接复用。重新推理新基线见[实验阶段基模复评](iteration-baseline.md)，checkpoint 评测使用[托管 Watch](../SKILL.md#echomind-平台评测)。

## 已激活 Project

在 `platform` 终端传本轮批准回执的 `approval_id`。SDK 根据 `PYROMIND_ITERATION_BASELINE` 核验原预测，生成 CPU 工作流并返回提交所需的路径。

```python
from pyromind_common.platform.evaluation import stage_iteration_score

print(stage_iteration_score(approval_id=approval_id))
```

## 首次 Prepare

使用原 Init 的 `run_manifest.json` 和完整预测生成 `schema_version=2` 的 `source_manifest.json`。`datasets.validation` 保留验证文件的 Storage 路径和原始 SHA-256。`evaluations` 只有一项，填 `role="baseline"`、`step=0`、`dataset_role="validation"`、`record_format="inference_prediction"`、原始 `generation`、预测文件的 `path` 和 `sha256`。

`predictions_path` 指向原预测，`manifest_path` 是本会话下的相对路径，`frozen_reward` 来自批准回执。在挂载工作区暂存。

```python
from pathlib import Path
from uuid import uuid4
from pyromind_common.platform.evaluation import stage_evaluation
from pyromind_common.platform.evaluation_core import EvaluationOptions
from pyromind_common.platform.preparation import LocalFiles, StagingDirectory

root = Path.cwd()
run_id = uuid4()
staging = StagingDirectory.mounted(root / "public_data/init/scores" / str(run_id))
options = EvaluationOptions(operation="score", input_path=predictions_path,
                            source_manifest_path=manifest_path)
staged = stage_evaluation(
    options, files=LocalFiles(root), staging=staging, run_id=run_id,
    runtime_dir=root / ".agents/skills/inference-evaluation/scripts",
    frozen_reward=frozen_reward,
)
print(staged.name, staged.workflow_path.relative_to(root), run_id, staging.storage)
print(staged.replay_declaration_path)
```

## 校验、提交和回执

保存本次 `run_id`、`output_dir`（Prepare 用 `staging.storage`）与 `replay_declaration_path`。用 `validate_workflow_dsl(dsl_path=workflow_path, name=name)` 校验暂存结果。`platform` 终端从 `PYROMIND_TASK_CONTEXTS` 取 `out_id`，首次 Prepare 用 `evaluation`，已激活项目用 `baseline_score`。

```python
from pyromind_sdk import PyroMindAPIClient
from pyromind_common.platform.workflows import submit_validated_workflow

with PyroMindAPIClient(max_retries=0) as client:
    task = submit_validated_workflow(
        client, validated_workflow_path, out_id=out_id,
        replay_declaration_path=replay_declaration_path,
    )
print(task.task_id, task.status)
```

回执包含字符串 `run_id`、`task_id`、`output_dir`。首次 Prepare 在原 `prepare-init.json` 保留原字段并登记 `score` 回执。已激活项目保留原 Init，核验成功后将本次回执作为 `set_iteration_plan` 的 `baseline_score` 传入。提交状态不明时按原 `out_id` 和回执核对，避免重投。

## 核验

- `batch_result.json` 的 `run_id` 和 `reward_manifest_sha256` 应匹配本次运行与批准版本。`source_manifest_sha256` 对按键排序的紧凑 JSON（`ensure_ascii=False`）计算，JSONL 摘要按原始文件字节计算。
- 唯一的 `steps[0]` 为 `baseline`、step 0。核对 `metrics.source_sha256`、`completed_scores`、`request_count=0` 和空的 `integrity_issues`。逐 ID 检查 `steps/0/predictions.jsonl` 与原预测、固定验证样本和得分。

若原预测完整成功、`sample` 等于原验证行且 Init 的 `report.json` 含 `run_id` 和 `predictions_sha256`，可在 `local` 将 `SCRIPT` 设为调用脚本路径，用 `PYTHONPATH=.agents/skills/model-evaluation-preparation/scripts python -B "$SCRIPT"` 调用[核验助手](../../model-evaluation-preparation/scripts/review_cards.py)。其他报告格式按上面两项核验。

```python
from review_cards import verify_iteration_score

print(verify_iteration_score(init_dir, score_dir, validation_path, run_id=run_id,
    predictions_sha256=predictions_sha256, reward_manifest_sha256=reward_manifest_sha256))
```
