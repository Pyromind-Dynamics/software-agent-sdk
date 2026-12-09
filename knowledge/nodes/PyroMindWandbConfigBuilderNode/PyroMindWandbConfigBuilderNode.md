# PyroMindWandbConfigBuilderNode

![alt text](/imgs/WandbConfigBuilderNode/WandbConfigBuilderNode.png)

## 1.1 功能概述

生成训练节点使用的 `wandb_config`。新建工作流的 DSL 构造器和 XYFlow 的 `data.nodeType` 均使用 `PyroMindWandbConfigBuilderNode`。

此节点对应上海 WORB 实例。查询训练 run、loss 曲线和报告时，使用实例地址 [上海 WORB](https://worb-cn-east-1.pyromind-asia.cn/)。

## 1.2 输入类型

| 参数 | 数据类型 | 必填 | 默认值 | 约束 | 描述 |
|---|---|---|---|---|---|
| wandb_api_key | STRING | 是 | `"Auto-fill"` | 可自定义 | 默认使用当前平台账号的 WORB API Key |
| wandb_project | STRING | 是 | `""` | — | W&B 项目名称 |
| wandb_name | STRING | 否 | `""` | — | W&B Run 名称 |

新建工作流显式使用 `wandb_api_key="Auto-fill"`（区分大小写）。平台在提交 Argo 前，
按当前执行用户读取其账号的 WORB Key 并填充，无需用户提供 Key 或配置 `WANDB_API_KEY`。
固化图保留 `Auto-fill`，后续每次执行仍由平台按执行账号填充，不保存解析后的 Key。

```python
tracking = PyroMindWandbConfigBuilderNode(
    wandb_api_key="Auto-fill",
    wandb_project="my-project",
    wandb_name="train",
)
```

将 `tracking.wandb_config` 连接到训练节点的 `wandb_config`。用户明确指定其他 Key 时，
仍可按授权填写实际值；SDK 也支持已授权的 `WANDB_API_KEY` 绑定。
平台节点本身不解析环境变量占位符。回复、日志、报告和固化快照不回显真实 Key。
`Auto-fill` 不会创建账号 Key；若平台账号未配置 WORB Key，需处理该账号配置。

## 1.3 输出类型

| 参数 | 数据类型 | 描述 |
|---|---|---|
| wandb_config | STRING\|WANDB_CONFIG | YAML 文本，含 `WANDB_API_KEY`、`WANDB_PROJECT`、`WANDB_BASE_URL` 和非空的 `WANDB_NAME` |

运行时 YAML 含平台填充的真实 Key，仅在执行或授权查询中使用，不回显或存入固化图。
