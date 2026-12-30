# 视觉 Judge 接入

使用平台授权的视觉评分模型时，可将[候选模板](visual_reward.py)复制到[候选目录](../../model-evaluation-preparation/references/reward-freeze.md)作为 `reward.py`。模板依赖 Pillow。

在 `platform` 终端使用 `"$PYROMIND_SDK_PYTHON"` 读取授权配置，将 `judge_config` 放到 `calibration.json` 数组首项，其余项放已确认的示例。

```python
from pyromind_common.platform.credentials import dataflow_environment

judge_config = {"judge_profile": "vision", "judge_model": dataflow_environment("vision")["DF_MODEL_NAME"]}
```

Prepare 按 `vision` 配置获取模型，独立 Studio worker 由平台注入 `DF_*`。终端变量可能为空。仅记录模型标识，勿输出配置、网关或密钥。模板会核对运行模型与冻结标识。

- 单条评分用 `score_case(row, row["prediction"])`，保留原始图片和逐例问题。模板从 `sample` 或顶层的 `prompt`、`user_prompt`、`question`、`messages`、`input` 取问题。只有纯图任务在首项设 `"image_only": true`。
- 批量入口支持 `studio_reward(completions, images=images, prompts=prompts)` 或完整的 `cases`。按题保留图片顺序，图片支持文件路径、data URL 和 `PIL.Image.Image`。用一条真实样本核对图片、问题和返回结构。
- 模板按 `rubric.json` 条目顺序校验 `criterion`、`level`、`reason`。默认 `fail/partial/pass` 对应 0/0.5/1，按权重求均值，硬约束未满分时总分为零。确认模板与实际口径一致。复核卡的 `criteria` 可从 `rubric_results` 和 `details.judgments` 提取，保留条目 ID 和判分依据。
