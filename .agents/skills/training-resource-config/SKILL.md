---
name: training-resource-config
description: >-
  根据 Pyromind 训练任务、模型与数据特征、实际 GPU 资源和预算，联合选择批大小、梯度累积、
  训练长度及验证保存计划。用于新建 SFT/DPO/GRPO 工作流或调整训练配置；
  参数确定后衔接已授权的工作流生成与执行，效果分析使用 training-analysis。
---

# 训练配置决策

为当前任务选择有依据、平台可执行的参数，平衡学习效果、显存、耗时与选模需求。
不预设 batch 为 1 或 2，不以增大 batch、保持有效批或减少验证次数作为所有任务的目标。
参数可以增大、减小或沿用，由当前任务的证据决定。

生成或修改训练配置前，读取 [参数决策准则](references/decision-rules.md)。
每个显式参数记录「取值、依据、影响、验证状态」；相关固定字段可以合并说明。
继承已有值也要确认适用性，示例值和平台默认值不能代替选择理由。
区分估算与实测，字段校验通过不等于已验证不 OOM。

## 决策入口

确认计划前，本技能用于提出训练参数与资源建议，交给
[实验准备](../model-evaluation-preparation/SKILL.md) 写入可审阅计划；不创建训练任务，
不沿文档链接读取当前 available_skills 未开放的执行技能。
Project 创建后，再衔接工作流生成与已获授权的执行流程。

- 新建任务：联合选择有效批、训练长度、学习率和验证保存计划，不自动继承其他任务的数值。
- 复现实验或用户固定参数：保留对应约束；资源不满足时指出冲突和可行替代。
- 已有任务调优：先确认是吞吐、显存、收敛还是预算问题，再修改相关参数。
  不把一次小 batch 或生成慢的经验推广到所有任务。

## 需要的依据

复用已有统计和可比运行，只补会影响配置的信息：

- 任务与训练方法、模型规模、全量或 LoRA、精度、优化器和并行方式。
- 数据量、输入与监督答案的 token 长度及长尾；多模态还包括图片数量、分辨率和视频帧数。
- 获配的 GPU 数量、每卡实际额度和共享情况；不把 Agent 沙箱或其他节点的 GPU 当作训练资源。
- 效果目标、时间/费用预算、验证和选模要求，以及用户明确固定的参数。

信息不全时给出带依据的初始候选与待核验项，不强制全量画像，也不伪造峰值显存。
模型、最终训练数据和读取配置确定后，挂载模型的图文训练须在提交前实测展开长度。
纯文本任务可复用同配置的有效证据，用户要求精确测量或存在截断、兼容风险时再实测。
实测可使用 `PYROMIND_TRAIN_PROCESSOR_PYTHON` 或具备所需依赖的沙箱默认 Python，
从挂载的模型目录离线加载 processor，在 CPU 上核验图文长度。训练继续使用平台节点的运行环境。
只有显卡型号时不能默认独占整卡。LoRA 不等于所有显存都按可训练参数量计算。

## 联合选择与检查

先提出与任务匹配的有效批和训练量，再用每卡容量选择微批、累积和支持的执行方式；
若两者不兼容，返回调整候选与取舍，不固定其中一项后强行凑出另一项。
已有明确有效批约束时保持它；没有该约束时允许动态选择新的有效批，并复核学习效果和更新次数。

交付前计算预计更新步数、验证次数、保存次数及 warmup 占比，核对 max_steps 与 epoch 的优先关系。
结合完整验证开销估算总耗时，不能只计算训练步耗时，也不能以少做训练伪装吞吐提升。

普通未打包 SFT 每轮保留尾批时，在已有 sdk_local 检查中用实际值计算更新次数。计划和回复使用同一结果。

```python
from pyromind_common.platform.training_data import estimate_sft_schedule

schedule = estimate_sft_schedule(
    train_rows=rows_after_filtering, batch_size=batch_size, grad_accum=grad_accum,
    data_parallel=replicas, num_epochs=num_epochs, max_steps=max_steps,
    save_steps=save_steps, target_checkpoints=candidate_budget,
)
print(schedule)
```

未指定的可选参数 max_steps、save_steps、target_checkpoints 传 None。正值 max_steps 覆盖轮数。优先保留已指定的 save_steps。没有指定间隔时，可按选模预算 target_checkpoints 估算均匀间隔。不要硬编码候选数量。periodic_saves 只计整间隔，checkpoints_if_final_saved 假设最后一步也保存，实际候选以训练清单为准。打包、丢尾批、采样器改变行数时使用真实读取器规则。

训练微批、验证 loss 批、答案生成批、独立推理并发分别核对。
未暴露或未知的生成批大小如实标明；不承诺改训练 batch 就能加速生成。
训练与验证生成容量分别检查，长度、精度和资源变化都可能使旧容量证据失效。

## 平台执行边界

准备阶段只查 [训练节点契约](../../../knowledge/nodes/TrainingConfigBuilderNode/TrainingConfigBuilderNode.md)，
不读取尚未开放的工作流生成技能。进入 Project 执行阶段并启用该技能后，结合
[节点映射](../generate-workflow-dsl/references/workflow-contracts.md) 和实时校验核对节点字段。
知识库使用逻辑路径 `knowledge/nodes/TrainingConfigBuilderNode/TrainingConfigBuilderNode.md` 读取。
不编造未暴露的验证 batch、精度或 warmup 字段，不通过终端探索平台源码补造契约。

只要求生成/校验工作流时，交付候选配置和依据即可。已有获准试跑时，
在预算内覆盖较长样本、完整优化器更新和验证生成，依据峰值显存、吞吐与效果修正配置。
容量或收益尚不确定时，选择有依据的初始配置并在已授权实验内核验，再依据结果修正。
实际资源不足或无法验证时说明具体缺口；不扩大资源预算或重启仍在运行的任务。
Project 执行阶段且该技能已开放时，交给
[工作流生成](../generate-workflow-dsl/SKILL.md) 写入并校验 DSL；准备阶段只交付参数建议与计划。
