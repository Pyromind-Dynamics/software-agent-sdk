# LLMConfigBuilderNode

## 1.1 功能概述

生成供下游节点使用的 LLM 配置 YAML 文本。DSL 构造器与 XYFlow 的
`data.nodeType` 均为 `LLMConfigBuilderNode`。

Agent 新建需要网关的工作流时，显式设置 `source="TokenPlan"`、
`api_key="Auto-fill"`；`endpoint`、`model` 分别采用当前 DataFlow profile 的
`DF_API_BASE_URL`、`DF_MODEL_NAME` **实际值**。用户在对话中指定来源、端点或模型时，
以用户选择为准。DSL 中不调用 `os.getenv`，也不把环境变量名当作节点自动解析的值。

## 1.2 输入类型

| 参数 | 数据类型 | 必填 | 平台默认值 | 约束与含义 |
|---|---|---|---|---|
| source | STRING | 是 | `"Custom"` | `Custom` 或 `TokenPlan`；Agent 默认显式选择 `TokenPlan` |
| endpoint | STRING | 是 | `""` | OpenAI-compatible API 根地址，采用 `DF_API_BASE_URL` 的实际值 |
| model | STRING | 是 | `""` | 采用 `DF_MODEL_NAME` 的实际值，保留目标端点提供的模型名 |
| api_key | STRING | 是 | `"Auto-fill"` | 仅 `TokenPlan` + `Auto-fill` 会按提交用户自动读取 Token Plan Key |

平台在执行前为 `TokenPlan` + `Auto-fill` 查询当前提交用户的 Key。没有可用 Key 时，
输出会省略 `api_key`；下游应报告缺少配置，不发出空 Key 请求，也不改用其他网关的 Key。
`Custom` 不执行 Token Plan 自动填充；使用用户为该外部端点授权的 Key。

## 1.3 输出类型

| 端口 | 数据类型 | 内容 |
|---|---|---|
| llm_config | STRING\|LLM_CONFIG | YAML 文本，非文件路径，包含非空的 `source`、`model`、`endpoint`、`api_key` |

平台严格 DSL 校验会按 `LLM_CONFIG` 检查 Builder 输出，CPU 的 `param` 接受
`STRING`，因此先用 [AnythingToString](../AnythingToString/AnythingToString.md)
显式转换：`LLMConfigBuilderNode.llm_config` → `AnythingToString.anything`，
再连接 `AnythingToString.string` → `CustomCommandCPUNode.param`。
转换后仍是 YAML 文本，消费端不增加 JSON 包装或文件读取。
命令通过环境变量 `param` 取得 YAML，使用 `yaml.safe_load` 解析后读取 `api_key`，
并将端点、模型和 Key 注入处理子进程。不要用 `json.loads`，不要 `open(param)`，
不要打印 YAML 或把它写进 Storage、执行脚本、报告和固化快照。

## 1.4 最小 DSL 示例

下面的端点和模型仅用于展示声明与连线；生成时替换为当前 profile 或用户指定的实际值。
示例假设 DataFlow 运行时已安装 PyYAML，处理脚本已准备到所示 Storage 路径。
`prepare_pipeline` 会统一准备运行时和节点连线，普通数据处理优先使用该入口。

```python
llm = LLMConfigBuilderNode(
    id="llm_config",
    source="TokenPlan",
    endpoint="https://gateway.example/v1",
    model="approved-model",
    api_key="Auto-fill",
)

llm_text = AnythingToString(id="llm_config_text", anything=llm.llm_config)

processing = CustomCommandCPUNode(
    id="processing",
    param=llm_text.string,
    cpu=2,
    memory=8,
    command="""set -eu
/tmp/df-venv/bin/python - <<'PY'
import os
import yaml

try: config = yaml.safe_load(os.environ.pop("param", ""))
except yaml.YAMLError: raise SystemExit("Invalid LLM Config Builder output") from None
if not isinstance(config, dict): raise ValueError("LLM config must be a YAML mapping")
required = ("endpoint", "model", "api_key")
valid = all(isinstance(config.get(field), str) and config[field].strip() for field in required)
if not valid: raise ValueError("LLM config requires endpoint, model and api_key")
if config["api_key"] in ("Auto-fill", "DF_API_KEY"): raise SystemExit("LLM API key was not resolved")
base_url = config["endpoint"].rstrip("/")
os.environ.update({
    "DF_API_BASE_URL": base_url,
    "DF_API_URL": base_url + "/chat/completions",
    "DF_MODEL_NAME": config["model"],
    "DF_API_KEY": config["api_key"],
})
os.execv("/tmp/df-venv/bin/python", [
    "/tmp/df-venv/bin/python",
    "/target-workspace/public_data/data-preparation/pipeline.py",
])
PY
""",
)
```

`TokenPlan` 图只需保存 `Auto-fill`，后续重放仍由平台按执行用户解析。
实际 Key 会进入平台运行时配置和节点间参数；该节点不代表运行时没有明文，
也不能用于承诺平台日志自动隐藏所有内容。消费脚本不回显配置、不启用 `set -x`。
