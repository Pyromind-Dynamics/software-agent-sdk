# 分布分析与训练适用性

独立分析源数据中的训练划分或已核验的正式训练导出。流水线小样只验证执行和输出契约。
先按任务目标说明模型应学到的能力，以及可能学到的捷径。分析范围只含训练样本，排除验证集、测试集及评测反馈。
先查清样本边界、稳定 ID、来源、训练字段和划分，现有证据无法确定时再澄清。
需要领域知识时按对应 case 给出的运行时知识库逻辑路径读取。

## 选择维度

按实际决策选取维度。先看整体，再按来源、类别或难度交叉检查，比较处理前后各组保留率和目标覆盖。
对合成文本，去掉必要协议和固定格式，按**覆盖样本数**统计高频开头、短语和近重复，抽查高频组与稀有组。
结合标签关联和有效监督内容判断偏差。单条内部重复度无法衡量跨样本雷同。

- 已有可信标签或可计算特征用 Python 全量统计，模型调用为零。可核对的规则包括长度、格式和重复率。
- 按维度补齐缺失的语义标签。仅有标签定义不算已标注。保留标签来源，已有值不送模型重标。
- 缺少标签定义时根据真实样例建立带稳定 ID、`single|multi` 和判定边界的 `taxonomy.json`。
  从训练数据试标至多 3 条校准判据。仅在业务语义无法确定时请用户澄清。

## 统计与补标

记录输入指纹、维度、口径、预算和抽样依据到 `analysis_spec.json`。精确占比、逐条过滤、重采样或修复需要全量标签。
只估计分布时可按误差要求与预算选择样本量，按固定 seed 和稳定 ID 从各维度的缺失集合抽取。
若全量超预算，说明差距，不自行降级为抽样。输入、划分或标注口径变更时重新分析，复用前核对来源与版本。

本地可处理的 JSONL 可直接用[统计脚本](../../scripts/preparation/distribution_stats.py)。
按真实 schema 在独立目录映射为每条训练样本一行，保留所有 ID。下例中 `text` 为去除协议后的可分析文本，可省略。
标签用字符串 ID 或其数组。缺失或无法判断用 null。不要把审计字段写回训练文件。
大规模或需自定义分词、分组和近重复统计时，沿用相同口径编写流式或分片 Pipeline。

```json
{"id":"s1","split":"train","labels":{"category":"c1","difficulty":null},"text":"..."}
```

```sh
stats=.agents/skills/data-processing/scripts/preparation/distribution_stats.py
python3 "$stats" rows.jsonl --output-dir counts
python3 "$stats" rows.jsonl --infer difficulty --output-dir selected
```

仅对需补标的维度传 `--infer`，可重复。默认全量，估计时加 `--sample-size N --seed S`。
脚本只统计和生成 `label_requests.jsonl`，清单为空时不调用模型。
按清单 ID 关联原样本，仅请求列出的维度。文本沿用 [LLM 流水线](llm-pipeline/playbook.md) 的
`PromptedGenerator` 或 `FormatStrPromptedGenerator`，也可用[文本模板](llm-pipeline/templates/text_pipeline.py)
按 ID 生成 `user_prompt`，将返回的 `gt` 解析为标签对象。图片或混合数据用 managed image runtime。
按 taxonomy 校验严格 JSON、类别与单选或多选。超时、解析失败、未知标签记入 `failures.jsonl`，不当作负例。
从请求清单回填 ID 和指纹，按 ID 合并有效标注到 `labels.jsonl`，每行如
`{"id":"s1","source_fingerprint":"…","labels":{"difficulty":"d2"}}`。
原参数加 `--annotations labels.jsonl` 重算到新目录，核对剩余请求。大规模聚合按相同口径在平台执行，
确定性处理用 `model_profile=none`，补标用 `text` 或 `vision`，沿用现有小样、提交和回执机制。

## 交付与决策

`distribution_report.json` 按维度给出总数、已有和补标数、失败或缺失数、覆盖率与占比。多标签按样本去重，比例之和可超过 100%。
全量 `exact` 表示给定标签的精确计数，不保证模型标注正确。
`sampled_estimate` 分开展示实测数、总体估计和 95% Wilson 区间，仅外推抽取的缺失部分。
仍有未解决的请求时标明 `incomplete`，给出影响和补证办法，不把已标注子集当成总体。

结合分层样例和统计，说明哪些偏差会影响目标能力、涉及多少样本、哪些证据不足，建议试训、修复后复查或补充分析。
不要按统一比例阈值自动放行或拒绝。保留原始统计，在交付副本的 `assessment` 中记录判断、依据、限制和原始数据指纹。
计划声明 `distribution_stats` 时绑定该副本。数据修订后分析实际交给训练器的版本。
需要补数时再生成 `gap_plan.json`，`current_count` 写实测数，`estimated_total_count` 单列估算。
按已授权目标和预算给出补充数量及依据后再标记 `approved`，低频本身不足以决定补数。

平台任务保留 `processed.jsonl`、`progress.json`、`validation.json`、`report.json`、`report.html`。
断点续跑在 spec 中保存原始 `source_fingerprint`，目录按相对路径排序计算内容 SHA-256，另核对映射后输入的指纹。
