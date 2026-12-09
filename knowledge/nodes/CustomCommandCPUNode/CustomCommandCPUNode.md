# Custom Command CPU 节点

![alt text](/imgs/CustomCommandCPUNode/CustomCommandCPUNode.png)

## 1.1 功能概述

使用可配置的 CPU 和内存资源执行自定义 shell 命令（不申请 GPU），并将命令输出作为字符串返回。

## 1.2 输入类型

| 参数 | 数据类型 | 必填 | 默认值 | 约束 | 描述 |
|---|---|---|---|---|---|
| command | STRING | 是 | `"echo \"hello from custom command\"\necho \"param=[$param]\""` | — | 要执行的 shell 命令 |
| cpu | INT | 是 | `2` | 最小 1；最大 64 | CPU 核数限制（1–64） |
| memory | INT | 是 | `8` | 最小 1；最大 256 | 内存限制，单位 GiB（1–256） |
| param | STRING | 否 | `"param-value"` | — | 传递给 shell 命令的可选参数，命令中通过 `$param` 引用 |

## 1.3 输出类型

| 参数 | 数据类型 | 描述 |
|---|---|---|
| result | STRING | 命令捕获到的标准输出和标准错误。 |

## 1.4 接收 LLM 配置

需要访问 LLM 网关时，连接
[LLMConfigBuilderNode](../LLMConfigBuilderNode/LLMConfigBuilderNode.md) 的
`llm_config` 输出先接 `AnythingToString.anything`，再将其 `string` 输出接到
`param`，满足平台严格类型校验。`$param` 仍是 YAML 文本；处理脚本用
`yaml.safe_load(os.environ.pop("param"))` 读取配置，再从 `api_key`、`endpoint`、
`model` 设置子进程环境。默认由 `TokenPlan` + `Auto-fill` 在平台执行时读取 Key，
不在 `command` 中嵌入 Key，不打印 `param`。
