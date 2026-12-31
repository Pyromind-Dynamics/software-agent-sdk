# 工作流阶段与节点契约

本文件覆盖常用训练与评测阶段的拓扑和节点契约。未列出的节点先从 `knowledge/index.md`
定位并读取原文，再以 `validate_workflow_dsl` 的实时结果纠正漂移契约；不要猜字段或连线。

节点契约基准为 2026-11-10 生产环境 us-west-1 的完整节点目录；来源和集群差异见
`knowledge/README.md`。有默认值的必填输入仍需填写或连接，不因存在默认值改为可选。

下文 Benchmark、训后评测及 Metric/Eval 契约仅供检查已有工作流。
新的独立模型效果评测统一交给 inference-evaluation，不按这些旧拓扑生成评测阶段。

章节：阶段目录｜数据与模型入口｜数据与模型配置｜训练配置与阶段｜Reward 与 Metric｜
Merge、推理与评测｜平台边界。

## 阶段目录

| 目标 | 最小拓扑 | 最终产物 |
|---|---|---|
| Benchmark | 数据配置 → 模型入口 → VLLM → Metric → Eval | `benchmark_output_path` |
| SFT | 数据配置 → 模型入口 → SFT | `model_output_path` |
| DPO | 偏好数据配置 → 模型入口 → DPO | `model_output_path` |
| GRPO | 可验证数据配置 → 模型入口 → Reward → GRPO | `model_output_path` |
| LoRA 训后评测 | 训练 → Merge → VLLM → Metric → Eval | `benchmark_output_path` |
| Full 训后评测 | 训练 → VLLM → Metric → Eval | `benchmark_output_path` |

训练阶段按主 Skill 中的数据与训练决策选择；本文件提供对应拓扑。
明确要求 Benchmark 时不添加训练节点。训练前后比较必须复用同一数据切分、字段映射、Metric
和 `max_samples`。

## 数据与模型入口

数据来源选择和 Storage 路径规范化查 `data-routing.md`；本节只定义节点签名。

| NodeType | 必填输入 | 输出 |
|---|---|---|
| PathJoinNode | base_path, subpath | `joined_path` |
| LoadDataset | source_dir | `dataset_path` |
| CloneAndCacheDataset | dataset, target_path（默认 `/workspace/datasets/`） | `dataset_path` |
| DownloadAndCacheDataset | dataset_name, cache_dir, download_source | `dataset_path` |
| CloneAndCacheModel | model, target_path（使用 `/workspace/models/`） | `model_path` |
| DownloadAndCacheModel | modelname, cache_dir, download_source | `model_path` |

`download_source` 只允许 `huggingface`、`modelscope`。
两个 Download 节点均可传可选 `filename`：默认空字符串下载整个仓库，指定时只下载该文件。
Clone 的模型名以当前集群 `CloneAndCacheModel` 节点的 `model` 实时枚举为准，
`target_path="/workspace/models/"`。不在列表中的开源模型默认 Download，
`cache_dir="/workspace/models/<org>/<model>"`、`download_source="huggingface"`，用户指定来源时遵从。
`qwen3.5-2b` 对应 `Qwen/Qwen3.5-2B`，缓存目录为 `/workspace/models/Qwen/Qwen3.5-2B`。
两者都通过输出 `model_path` 连接下游，不重复写死缓存路径。

已确认的文件可用 `PathJoinNode.joined_path` 连接数据配置，并以实时类型校验结果为准；仅需目录检查时使用
`LoadDataset`，其 `source_dir` 接目录，具体文件从 `dataset_path` 拼接。路径示例见 `data-routing.md`。

PathJoin 的 `joined_path` 类型为 `PATH|STRING`，LoadDataset.source_dir 和数据配置的路径输入
接受联合路径类型。平台曾对路径连线返回 TYPE_INCOMPATIBLE；遇到此类错误按实际 source_types、
target_types 核对，不把路径存在或文件后缀正确当作类型已兼容，也不反复插入猜测的转换节点。

## 数据与模型配置

| NodeType | 必填输入 | 常用可选输入 | 输出 |
|---|---|---|---|
| DatasetConfigBuilderTextNode | — | system_prompt_field, user_prompt_field, assistant_response_field, rejected_field | `dataset_kind_config` |
| DatasetConfigBuilderMessageNode | messages_field | rejected_field | `dataset_kind_config` |
| DatasetConfigBuilderVisionNode | image_field | system_prompt_field, user_prompt_field, assistant_response_field, rejected_field | `dataset_kind_config` |
| DatasetExtraConfigBuilderNode | — | train_max_samples, val_max_samples, sft/dpo/grpo_collator_entry, max_seq_length | `dataset_extra_config` |
| DatasetConfigBuilderNode | train_data_path | val_data_path, dataset_kind_config, dataset_extra_config | `dataset_config` |
| ModelConfigBuilderNode | model_path | model_type | `model_config` |

按实际数据选择 Builder，不要求统一转换为 messages：

| 数据形态 | 配置 |
|---|---|
| 文本输入与监督答案分列 | Text，映射实际 system/user/assistant 字段 |
| 已有对话数组 | Message，`messages_field` 指向实际对话列 |
| 图片与文本分列 | Vision，映射图片列和文本列 |
| 偏好对 | 对应 Builder 的 assistant/chosen 与 `rejected_field`；训练阶段为 DPO |
| prompt 加可验证信号 | 对应 Builder 加 Reward，按主 Skill 选择训练阶段 |

Text 的 assistant 默认 `gt`，rejected 默认 `rejected_answer`；Message 的 `messages_field` 必填，
rejected 默认 `rejected_messages`；Vision 的 `image_field` 必填。字段名以真实样本或已有有效映射为准。
已有 messages 保留原格式，媒体内容按实际节点契约配置，不套用平铺字段默认值。

平铺 Vision 示例（默认加载器直接打开图片列中的路径）：

```json
{"images":["/workspace/datasets/my_data/images/a.png"],"system_prompt":"你是图像质检专家。","user_prompt":"判断图中缺陷。","gt":"存在划痕。"}
```

```python
dataset_kind = DatasetConfigBuilderVisionNode(
    id="6",
    image_field="images",
    system_prompt_field="system_prompt",
    user_prompt_field="user_prompt",
    assistant_response_field="gt",
)
```

`model_type` 只用 `auto`、`qwen3vl`、`qwen3.5`。`max_seq_length` 优先遵从用户要求与已有有效配置，
其余结合模型、数据和资源选择。需要评估截断或容量时，多模态长度包括媒体展开和模板 token；
估算应说明依据，不能把字符数当作实测 token 数。生成 DSL 不要求先运行实际 processor/collator。

Model Config 的 model_path 仍必填，平台声明的默认值为空字符串；必须使用真实模型路径或绑定
模型准备节点的输出，不把历史示例模型名当作默认可用模型。

## 训练配置与阶段

| Builder | 常用输入 | 输出 |
|---|---|---|
| LoraConfigBuilderNode | lora_rank, lora_dropout, target_modules, exclude_modules, lora_adapter | `lora_config` |
| TrainingConfigBuilderNode | num_epochs, batch_size, grad_accum, learning_rate, lr_scheduler_type, logging/save/eval steps, save_total_limit, seed, max_grad_norm | `training_config` |
| AccelerateConfigBuilderNode | zero_stage | `accelerate_config` |
| PyroMindWandbConfigBuilderNode | wandb_api_key, wandb_project, wandb_name | `wandb_config` |
| GRPOTrainingExtraConfigBuilderNode | max_steps, num_generations, max_prompt_length, max_completion_length, temperature, enable_chord, enable_hint | `grpo_extra_config` |

短程 SFT 的 TrainingConfigBuilderNode 不提供 `max_steps`。对于未打包、数据充足且允许限样的训练，设置 `num_epochs=1`，把 `DatasetExtraConfigBuilderNode.train_max_samples` 设为目标更新步数乘有效批量，连接到 `DatasetConfigBuilderNode.dataset_extra_config`。0 表示全量。用 `estimate_sft_schedule` 传同一 `train_max_samples` 和 `max_steps=None` 复核，不改验证集。不要假设限样顺序或通过扫描 SDK 源码推断采样策略。需要固定样本时使用审核过的清单。GRPO 单独设置 `GRPOTrainingExtraConfigBuilderNode.max_steps`。

`TrainingConfigBuilderNode.save_total_limit` 显式填写：未指定保留策略时使用 `300`，避免平台默认 `3`
清理训后选模所需的 checkpoint。也可结合训练数据量、epoch、有效 batch 或明确的 `max_steps`
估算总优化步数，按 `ceil(total_steps / save_steps) + 1` 预留保留数量。
计划单独要求训练内验证时才为 Train 设置 `val_data_path`，按训练内验证频率配置
`eval_steps`。当验证集只用于独立平台 Eval 时，Train 省略 `val_data_path`；
候选的产生由 `save_steps` 决定，每个实际保存的 checkpoint 由独立 Eval 使用固定验证集评分。
SDK 提交时会禁用训练器轮转，保留本次训练生成的所有候选。

SFT 的 `wandb_config` 必填，连接 `PyroMindWandbConfigBuilderNode.wandb_config`；DPO/GRPO 的该输入在 DSL 结构上可选。
新建 Studio GRPO 默认连接平台 Builder，避免训练器在第一步尝试交互式登录。保留用户已有有效设置和明确的禁用选择。
`PyroMindWandbConfigBuilderNode.wandb_api_key` 默认显式填写 `"Auto-fill"`，
平台在提交 Argo 前按执行用户填充其账号的 WORB Key，不要求用户提供 Key。
用户明确指定实际 Key 时保留该选择；经项目 SDK 提交也可使用已授权的 `WANDB_API_KEY` 绑定，
SDK 在提交给 Studio 前填入实际 Key。平台节点本身不解析环境变量名。
`wandb_project` 必填，`wandb_name` 可选。`accelerate_config` 同样按必填连接，缺省会被校验拦截。
DSL 静态校验只证明结构与参数类型合法，不代表 W&B 已认证成功；`Auto-fill` 依赖平台账号已有 WORB Key。
当前平台 SFT 节点会初始化 W&B，空 API Key 会导致训练启动失败。计划要求关闭 W&B 时，
先核实当前平台是否有支持显式禁用的 SFT 节点，不能用空值代替开关。

`GRPOTrainingExtraConfigBuilderNode` 平台默认：`max_steps=200`、`num_generations=8`、
`temperature=0.7`、`max_prompt_length`/`max_completion_length=2048`；用户未指定时可不写这些
端口。`max_prompt_length + max_completion_length` 不应超过 `max_seq_length`。

| 训练节点 | 必填输入 | 常用可选输入 | 输出 |
|---|---|---|---|
| ModelTrainSFTNode | output_path, dataset_config, training_config, model_config, accelerate_config, wandb_config, gpu_count, gpu_product | lora_config, thinking_as_input_ratio | `model_output_path` |
| ModelTrainDPONode | output_path, dataset_config, training_config, model_config, accelerate_config, gpu_count, gpu_product | lora_config, wandb_config, thinking_as_input_ratio | `model_output_path` |
| ModelTrainGRPONode | DPO 必填项 + reward_config | grpo_extra_config, lora_config, wandb_config, thinking_as_input_ratio | `model_output_path` |

单卡 LoRA 显式使用 `zero_stage=0`。scheduler 只用 `linear`、`cosine`、
`cosine_with_restarts`、`polynomial`、`constant`、`constant_with_warmup`。

## Reward 与 Metric

| NodeType | 必填输入 | 常用可选输入 | 输出 |
|---|---|---|---|
| MetricsConfigBuilderNode | entry, name | — | `metrics_config` |
| MetricsConfigBuilderCustomNode | entry, name | — | `metrics_config` |
| RewardItemBuilderNode | entry, name | kwargs, weight | `reward_item` |
| RewardItemBuilderCustomNode | entry, name | kwargs, weight | `reward_item` |
| RewardConfigBuilderNode | — | reward_item_1...reward_item_5, normalize | `reward_config` |

内置 Metric 的 `entry` 填平台函数名称：数学答案用
`compute_gsm8k`，精确匹配用 `compute_accuracy`，翻译或受约束生成用
`compute_bleu`，摘要或长文本生成用 `compute_rouge_l`。每个 Metrics Builder 只输出一个
`metrics_config`，Eval 只接一个该端口；未声明的多指标合并方式不得猜测。

内置 Reward 的 `entry` 仅有 `geometry_vqa_thinking_reward`、
`geometry_vqa_answer_reward`。其他业务指标或
Reward 按 `custom-python-assets.md` 生成、上传并回填 Custom 节点。

## Merge、推理与评测

| NodeType | 必填输入 | 常用可选输入 | 输出 |
|---|---|---|---|
| ModelMergeLoraNode | lora_path, output_path, model_path, gpu_count, gpu_product | model_type | `merged_model_path` |
| VLLMInference | model_path, port, gpu_count, gpu_product | environment, max_model_len, startup_probe_max_duration | `endpoint` |
| ModelEvalApiNode | endpoint, endpoint_api_key, endpoint_model, output_path, dataset_config, metrics_config | max_samples, max_tokens, temperature | `benchmark_output_path` |

| 场景 | 必须绑定的模型路径 |
|---|---|
| LoRA Merge | `lora_path=training.model_output_path`，`model_path=base_model.model_path` |
| SFT → Merge → GRPO | 为 `merge.merged_model_path` 新建 Model Config，再传给 GRPO |
| 基模 Benchmark | `VLLMInference.model_path=base_model.model_path` |
| LoRA 训后评测 | `VLLMInference.model_path=merge.merged_model_path` |
| Full 训后评测 | `VLLMInference.model_path=training.model_output_path` |

`ModelEvalApiNode.endpoint` 必须绑定 `vllm.endpoint`；`endpoint_api_key`、`endpoint_model`
必填，默认分别为 `empty`、`default`（对接自建 VLLM 端点时通常保持默认）。VLLM 默认
`port=3000`；Eval 默认 `max_samples=0`（全部）、`max_tokens=256`、`temperature=0.01`，
用户已有有效值时不得覆盖。

Inference 与 VLLMInference 的 startup_probe_max_duration 默认 1200 秒，可取 30–86400；
端口范围为 1–8000。确有启动等待需求时才调整该参数。

## 平台边界

- Studio Messages reader 读取 SFT JSONL 时不允许混用字符串和列表形式的 `messages.content`。
  多模态训练集的纯文本角色也使用 `[{"type":"text","text":"原文"}]`。
- 训练节点（SFT/DPO/GRPO）的 `accelerate_config`、`gpu_count`、`gpu_product` 端口必填。
- Merge LoRA 的 `model_path`、`gpu_count`、`gpu_product` 同为必填；gpu_count 仅允许 1。
- 训练、合并、推理及 GPU 命令节点的 `gpu_product` 以当前集群查询结果及节点校验为准。
- 训练和推理 `gpu_count` 为 1～8（推理节点端口标 `gpu_count`、`gpu_product` 均必填）。
- WORB 默认使用 `Auto-fill`，固化工作流保留该标记，后续执行由平台按账号填充。用户另行授权的真实 Key 仅用于执行配置，回复、日志、报告和固化快照不回显；归档中的 `WANDB_API_KEY` 绑定由 SDK 在提交时恢复。
- DatasetValidator、DatasetToJsonl、DataPreprocess 不是训练生成默认阶段；格式不合规时停止，
  不自动插入清洗节点。
- GPU 枚举随平台迭代漂移；生成后按 `validate_workflow_dsl` 的 `ENUM_VALUE_INVALID` 修正当前 DSL。
