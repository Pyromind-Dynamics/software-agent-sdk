---
name: dataset-labeling
description: Dataset 数据准备与补标。Prepare 和实验阶段都可对无 GT、弱标签或部分缺标的数据做预打标、Label Studio 人工复核和标注回收。
---

# Dataset 标注

分别判断原始输入是否适合目标任务、标注是否可信。缺少 GT 时说明哪些数据可以先标、哪些还缺原始材料。仅咨询时交付判断和可执行的建议。已有可靠标注可直接复用。

通过 `handoff_to_platform` 交接时，传递已授权的批次、用途、标注口径和已有产物。向用户交付实际导入量、可点击的标注入口、待复核内容和继续方式。收到复核反馈后沿用原项目，报告已核验、未决和排除的样本数。

执行侧复用 `data-processing` 和 `label-studio`。已有预测可直接送审，也可留空给人工标注。仅委托建项目时交付入口即可。需要回收时保留批次证据，复核后导出并按用途生成数据版本。计划任务的回执和恢复见 [Dataset 标注与复核](../model-evaluation-preparation/SKILL.md#dataset-标注与复核)。
