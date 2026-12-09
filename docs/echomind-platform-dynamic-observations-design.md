# EchoMind 平台动态看板与数据查询设计方案

日期 2026 年 12 月 2 日。状态为供产品、Agent、平台后端和平台前端对齐的设计草案。

## 1 目标与建议

Agent 根据 Project 的研发计划、实际任务和验证过的产物，生成看板模板与声明式数据绑定。平台保存和校验这些定义，统一提供查询接口及页面渲染。用户可以在平台查看研发阶段和飞轮各轮的状态、训练曲线、产物、模型和评估报告。

建议沿用 JSON 配置。Agent 负责选择组件、业务字段和数据绑定，平台前端控制组件的样式和交互，平台后端通过已注册的数据读取器执行查询。模板与具体执行数据分别版本化，发布时固定关联。

完成后的验收目标包括以下行为。

- 不同 Project 可以展示不同节点、指标、表格、图表和文件。
- Dataset 与 Eval 结果随产物登记出现，Train 在执行中持续显示真实指标。
- 切换历史轮次能够还原当轮模板、输入、模型、报告和节点尝试。
- Agent 服务关闭后，平台仍能读取已登记的模板、结果和仍可访问的平台训练指标。
- Agent 修改研发流程或回退节点后，当前视图采用新版本，旧尝试和旧报告仍能查看。
- 页面查询维持只读，执行、调试、发布和人工部署沿用显式操作入口。

本次优先实现动态看板。可填写表单的数据校验与执行动作采用后续扩展，仍可共用组件目录和版本机制。

## 2 当前能力和需要补齐的部分

以下现状基于本地 Agent、Console、Portal 和 Middleware 仓库源码。后续接口路径、数据结构和模块名称均为拟定协议。

| 能力 | 当前实现 | 目标改造 |
| --- | --- | --- |
| 看板布局 | Agent 后端按节点 kind 在每次读取时生成 detail_forms | Agent 生成草案，平台编译、校验并保存不可变模板版本 |
| Train 配置 | 前端按配置渲染，后端固定 loss、eval_loss、learning_rate、reward | 按真实训练数据源探测结果选择指标、横轴、单位和具体训练节点 |
| 研发结果 | 会话快照、报告版本和 Storage 产物 | 执行结果向平台登记，平台拥有可独立读取的结果索引 |
| 飞轮历史 | Agent 本地 GraphRun、StageRun、Release 和归档记录组合查询 | 保留 Runtime 执行权威，将所需只读投影与发布版本关联同步到平台 |
| 平台原始数据 | 已有任务详情、节点输出、节点日志、Storage 文件元数据及下载接口 | 增加看板数据源适配器、模板与业务执行的关联 |
| 平台页面 | Console 已有 Studio、Storage、资源图表和 Agent API 代理 | 新增 EchoMind 业务 Project 页面及共用看板渲染器 |
| 业务 Project | Agent Project 具有 owner、conversation、cluster，平台现有实例和评估标签无法完整替代 | 明确登记 Agent Project 与平台观测项目的映射 |

当前生产轮虽然使用 release 摘要标识训练配置身份，曲线面板仍根据当前代码常量重新生成。因此需要把编译后的模板版本与 release 一起固定，才能保留发布时的看板配置。

源码定位如下。

- Agent 配置契约在 pyromind-runtime/pyromind_runtime/domain/observations.py，模板生成在 application/observation_forms.py，概览组装在 application/project_observations.py。
- Agent 训练读取器在 pyromind-agent-server/pyromind_agent_server/training_metric_source.py，飞轮详情在 echomind_run_lineage.py。
- Middleware 原始接口在 app/api/v1/studio.py、app/webapp/studio.py、app/webapp/storage.py。EchoMind 实例 metrics 接口提供的是资源指标。
- Portal 的 app/main.py 挂载集群网关。Console 的 src/App.jsx、src/utils/agentChatClient.js、nginx.conf 提供现有页面与 Agent 接入路径。

## 3 服务职责和部署位置

| 参与方 | 负责内容 |
| --- | --- |
| 主 Agent | 确认业务口径，选择展示区块，产出模板草案和标准结果导出脚本，修复校验错误 |
| Agent Product Runtime | 保存执行状态，维护计划与尝试归属，提交可信任务绑定，持久化同步队列，固定 release 的模板引用 |
| Portal 观测模块 | 管理项目映射、模板版本、执行投影、查询入口和平台权限 |
| 集群 Middleware | 根据已验证的集群和资源绑定读取 Studio、WORB、Storage、Tracer 与 Inference 数据 |
| Console | 提供统一渲染器、Project 页面、研发与飞轮切换、版本选择和历史查看 |

```mermaid
flowchart LR
    Agent[主 Agent 生成模板与结果] --> Runtime[Product Runtime 校验归属并持久化同步]
    Runtime --> Portal[Portal 模板版本与执行投影]
    Browser[Console Project 看板] --> Portal
    Portal --> Reader[所属集群 Middleware 读取器]
    Reader --> Studio[Studio 任务与日志]
    Reader --> Metrics[WORB 或 W&B 指标]
    Reader --> Storage[Storage 报告与产物]
    Reader --> Resource[Tracer 与 Inference]
```

建议将业务元数据和统一观测 API 放入已有 Portal 后端，复用现有数据库、鉴权和集群路由。原始任务、日志和文件读取继续由所属集群 Middleware 提供，平台内部聚合调用。此落点是架构建议，需要平台维护者结合部署拓扑确认。

Portal 的集群代理会在路由匹配前转发非白名单路径。实现时需将 /api/v1/observations 及其子路径加入本地处理白名单，再挂载新 router。每次读取按已登记资源选择目标集群，校验当前用户对该集群和资源的权限。

Agent Runtime 继续负责推进 Dataset、Train、Eval。平台保存这些状态的只读投影。平台自身获取的原始任务状态与 Runtime 的节点完成状态分别保留，例如平台任务已经成功，但节点仍在校验产物时，页面显示相应细分进度。

平台查询路径直接访问平台持久化记录和资源读取器。现有 /agent-api 代理可用于迁移期间对照，最终独立读取验收覆盖 Agent 后端不可达的场景。

## 4 数据模型和身份

### 4.1 观测项目映射

平台新增 observation_project_id，并保存 origin_system、origin_project_id、conversation_id、创建者和授权关系。origin_project_id 对应现有 Agent Project ID。

租户和用户身份由平台鉴权上下文写入。相同来源和 Project 的重复登记返回同一个 observation_project_id。用户后续迁移集群时，项目身份保持稳定，每笔资源绑定保留当时的 cluster。

平台已有 EchoMind 实例 job_id、Studio task_id、评估记录 project_id 标签各有职责。接入时逐项登记关系，避免把这些字段直接当业务 Project 的主记录。

### 4.2 模板版本

TemplateVersion 保存 schema_version、capability_version、template_version_id、content_sha256、父版本、来源计划版本、校验结果、编译后的 JSON，以及生成依据的执行和报告引用。

模板一经创建保持不可变。研发 active_template_version_id 是可更新指针，采用条件更新保护并发修订。正式 release 引用一个确定的模板版本和内容摘要。

### 4.3 执行上下文

| 上下文 | 必需身份 |
| --- | --- |
| 研发 | observation_project_id、plan_sequence、node_id、attempt_id、template_version_id、template_digest |
| 研发报告 | 上述身份加 report_version_id 或 artifact_id |
| 发布版本 | release_id、graph_digest、template_version_id、template_digest |
| 飞轮轮次 | observation_project_id、run_id、release_id，来自采集时带 source_batch_id |
| 飞轮节点 | run_id、node_id、stage_run_id |
| 平台任务 | cluster、task_id，关联具体尝试，曲线读取时确定唯一 platform_node_id |

研发和生产使用相同组件协议，查询上下文分别解析。当前视图可以跟随最新已确认尝试，用户选定历史尝试后，查询一直定位该尝试。

研发尝试开始时登记当时的模板版本。Agent 在过程中调整展示时，采用操作为该尝试追加新的展示修订，并保留之前的模板关联。尝试关闭时保存最终采用的关联，历史查询使用这笔记录。旧记录缺少模板时使用固定版本的历史默认模板，并标明来源。

手动启动的生产轮可以没有 source_batch_id。普通文件产物查询也可以只有任务级绑定。读取训练曲线时必须解析出唯一训练节点，无法唯一定位则返回需要补齐绑定。

### 4.4 平台持久化对象

在现有平台数据库内保存五类记录即可。

1. 项目映射及访问控制。
2. 不可变模板版本及研发、发布引用。
3. 执行记录，覆盖研发尝试、release 和飞轮轮次。
4. 已验证的资源绑定与报告、产物索引。
5. 同步事件的去重记录、聚合版本和同步时间。

大型 JSONL、报告 HTML、样本图片和模型文件保留在平台 Storage 或受支持的版本存储，数据库记录稳定引用、契约版本和完整性信息。已核验的归档副本与仅有来源路径的资产分别展示保存状态。

## 5 模板协议

模板按 Project 中实际启用的节点排列。默认预设支持 Baseline、Dataset、Train、Eval、Tracer 和 Inference，新增业务节点也可以使用通用指标、表格和文件组件。节点 ID、展示名称和业务类型分别保存。

V1 提供以下组件。

| 组件 | 数据契约 | 用途 |
| --- | --- | --- |
| metric_cards | metrics.v1 | 样本数、准确率和时延等数值 |
| line_chart | series.v1 | loss、reward 及已探测的训练指标 |
| table | table.v1 | 标签分布、评测维度和检查结果 |
| file_list | artifacts.v1 | 数据、脚本、模型、DSL 和报告 |
| report_viewer | evaluation_report.v1 | 评估概览、分页样本及按需图片 |
| status | execution.v1 | 节点与任务进度 |

模板草案允许 Agent 只提交 preset、标题、指标键和数据源。平台编译器补齐默认配置，返回完整模板供预览。复杂布局按已有行、列、标签页组合，组件字体、颜色、留白、加载和错误反馈由平台主题统一控制。

resource.v1 作为后续资源模块扩展，启用时由能力目录明确公布。

下面的拟定 JSON 展示一个 Train 节点。source 名称和 contract 由平台能力目录提供。

```json
{
  "schema_version": 1,
  "capability_version": "observations-v1",
  "nodes": [
    {
      "node_id": "train",
      "title": "训练",
      "preset": "train",
      "blocks": [
        {
          "id": "training_curves",
          "component": "line_chart",
          "title": "训练过程",
          "data": {
            "source": "training.series",
            "contract": "series.v1",
            "scope": "selected_attempt",
            "metrics": [
              {
                "key": "loss",
                "label": "训练 Loss",
                "unit": "number"
              }
            ],
            "axis": {
              "type": "training_step",
              "key": "step"
            }
          },
          "refresh": {
            "mode": "while_running",
            "requested_interval_ms": 2000
          }
        },
        {
          "id": "trained_model",
          "component": "file_list",
          "title": "模型产物",
          "data": {
            "source": "node.outputs",
            "contract": "artifacts.v1",
            "scope": "selected_attempt",
            "ports": ["trained_model"]
          },
          "refresh": {
            "mode": "on_change"
          }
        }
      ]
    }
  ]
}
```

实际端口 trained_model 必须在本 Project 的执行契约中存在。多训练节点工作流还需要在可信绑定中指定真实训练节点。指标 key 使用数据源中的精确名称，label 单独负责显示。

每个组件和数据源使用封闭的 JSON Schema 校验，验证参数类型、必填字段和组件与契约的兼容性。新增协议版本为旧模板保留对应渲染与读取适配器。JSON Schema 的 properties、required 和 additionalProperties 可用于这些约束。[JSON Schema 对象规范说明](https://json-schema.org/understanding-json-schema/reference/object)

## 6 Agent 声明的数据读取方式

Agent 声明 source、contract、逻辑端口、指标键和需要的执行范围。平台注册的读取器解释这些声明。

| 数据源 | 读取内容 | 绑定依据 |
| --- | --- | --- |
| execution.status | 当前节点及任务进度 | 已登记的研发或轮次投影 |
| node.outputs | 本尝试登记的输出 | 输入输出契约和产物登记 |
| report.metrics | 结构化报告指标 | 精确 report_version_id |
| dataset.summary | 样本数、文件大小和分布 | Dataset 标准报告与已验证文件 |
| training.series | 逐步训练指标 | cluster、task_id、platform_node_id、metric key |
| evaluation.report | 报告正文和分页样本 | 候选模型、Eval 尝试和报告版本 |
| resource.status | 当前 Tracer 或 Inference 状态 | Project 已授权的资源绑定 |

新的业务数据优先通过标准结果契约表达。例如某个 Project 的原始评测结果使用特殊字段，Agent 可以在研发阶段生成规范化导出脚本，将它转成 metrics.v1 或 table.v1。该脚本参与小样验证和执行链路固化，每轮随节点任务执行，输出可查询的标准资产。

页面查询只运行平台注册的读取器。自定义处理脚本通过既有平台任务执行和权限流程运行，成功后登记结果，查询接口读取这些结果。模板中的读取方式受平台能力目录约束，任意 Python、SQL、请求头和外部地址均无法作为有效 source 通过编译。

这样可以覆盖不同输入格式与业务领域，同时维持稳定的组件和查询契约。遇到能力目录尚未支持的新类型时，Agent 得到 unsupported_source 或 incompatible_contract，并保留已可用区块及通用产物列表。

## 7 绑定登记与数据独立读取

### 7.1 绑定由执行证据产生

Agent 的模板草案引用逻辑端口。Runtime 根据已批准的执行计划、实际任务回执、产物校验和报告版本，向平台提交资源绑定。

平台对 task_id 校验所属用户、集群及原始提交关联，对 Storage 引用校验用户目录及文件权限。业务节点和任务之间的绑定来自可信 Runtime 的执行记录。持有一个同用户 task_id 本身无法证明它属于当前节点尝试。

观测 API 的写入调用使用现有用户授权或平台已有可撤销的委托身份。平台验证委托的发布者及 Project 范围，将该范围与资源所有权一起校验。原始 Cookie、Authorization 和 WORB 凭据由既有凭据设施处理。

同步发布者、集群内部读取器和页面查看者分别使用各自身份。后台补发需要平台支持可续期的用户委托，接入阶段核验这一能力及撤销语义。该能力在本次源码核查中尚未确认。短期登录态失效时，同步队列保留待处理项，用户恢复授权后续传。已登记报告的查看使用查看者当前平台身份。

### 7.2 Runtime 向平台同步

Runtime 在现有持久化边界增加观测同步 outbox。它与现有执行事件或归档记录关联，可以使用持久化事件序号补扫待同步项。网络失败后继续重试，进程恢复后续传。

平台按 event_id 去重，按 aggregate_id 和 aggregate_revision 更新投影。一个聚合对应确定的尝试或轮次，同聚合修订携带自包含快照，较旧修订不会覆盖较新快照。不同聚合独立处理，避免新轮的事件阻止旧尝试晚到报告登记。

幂等重复请求返回原确认结果。相同 event_id 的内容摘要不同返回冲突，保留可排查证据。平台仅在事务持久化完成后确认接收。

事件至少携带以下内容。

- 项目来源映射、事件 ID、聚合身份和修订号。
- 原始执行时间、平台接收时间和当前执行状态。
- plan 或 release、run、node、attempt 的明确归属。
- 已验证的任务、资源、报告版本和产物引用。
- 当前模板版本及模板摘要。

平台原始任务回调可以更新 task_status。节点执行状态 execution_status、产物校验和下一节点推进继续以 Runtime 的执行事件为依据。Agent 离线时，平台保留最后同步时间和实际可查询的任务状态。

### 7.3 可直接读取的报告

报告正文、结构化结果和样本索引应具有平台可读的稳定版本。V1 复用已有 Storage 归档，登记后由平台读取并验证契约，保存报告概览和小型指标的查询缓存。模型与大型文件保留版本或归档引用，样本明细采用分页。

业务结果已产生但尚未同步时返回 pending。登记来源失效时返回 source_expired。权限不足时返回 forbidden。真正为空的结果返回 empty，数值 0 仍是有效数据。

## 8 查询接口与响应

以下路径均为平台拟新增接口，统一鉴权和外层响应封装沿用平台约定。

| 方法与路径 | 行为 |
| --- | --- |
| GET /api/v1/observations/capabilities | 返回组件、数据源、契约和版本，供 Agent 生成及平台前端使用 |
| POST /api/v1/observations/projects | 幂等登记来源 Project，返回 observation_project_id |
| POST /api/v1/observations/projects/{id}/templates/validate | 编译草案、检查绑定和可选试读，返回具体问题 |
| POST /api/v1/observations/projects/{id}/templates | 创建不可变模板版本 |
| PUT /api/v1/observations/projects/{id}/active-template | 条件更新研发采用的模板指针 |
| POST /api/v1/observations/projects/{id}/events | 接收可信发布者的执行和结果投影 |
| GET /api/v1/observations/projects/{id}/runs | 分页查询研发与生产记录，支持 mode、release、status 和 cursor |
| GET /api/v1/observations/projects/{id}/view | 按 mode 与执行身份解析模板、节点和默认尝试 |
| POST /api/v1/observations/projects/{id}/probe | 对已登记尝试探测训练节点、指标和报告字段，返回有界样本及可用性 |
| POST /api/v1/observations/projects/{id}/query | 按所选区块读取普通结果或增量曲线，查询本身只读 |
| GET /api/v1/observations/projects/{id}/assets/{asset_id} | 校验归属后提供报告或图片读取，沿用平台媒体授权方式 |

view 接口返回模板版本、摘要、服务端解析过的执行上下文及当前区块状态。它同时给出绑定修订号，避免轮次切换和训练重试之间的读写竞争。

一次 query 可以读取同一节点尝试内的多个区块。不同节点使用各自上下文。前端提交配置引用、区块 ID 和执行上下文，后端加载已保存模板，解析逻辑 source，校验实际资源权限后分发读取。客户端传入的上下文需要与 view 解析出的记录匹配。

binding_revision 仅随任务、报告或数据源绑定变化递增。普通进度更新保留原修订，使正在使用的曲线游标可以继续增量读取。

拟定请求如下。

```json
{
  "template_version_id": "template-v3",
  "context": {
    "mode": "flywheel",
    "run_id": "round-2",
    "node_id": "train",
    "stage_run_id": "train-attempt-1"
  },
  "binding_revision": 4,
  "block_ids": ["training_curves"],
  "cursors": {
    "training_curves": null
  }
}
```

拟定响应如下。示例 ID 仅表示字段含义。

```json
{
  "template_version_id": "template-v3",
  "context": {
    "mode": "flywheel",
    "run_id": "round-2",
    "node_id": "train",
    "stage_run_id": "train-attempt-1"
  },
  "binding_revision": 4,
  "blocks": {
    "training_curves": {
      "contract": "series.v1",
      "status": "ready",
      "data": {
        "series": [
          {
            "key": "loss",
            "unit": "number",
            "source_run_id": "source-1",
            "points": [
              {
                "source_point_id": "source-1-step-1-loss",
                "step": 1,
                "value": 1.42
              }
            ]
          }
        ]
      },
      "next_cursor": "opaque-cursor",
      "has_more": false,
      "gap": false,
      "retry_after_ms": 2000
    }
  }
}
```

每个区块包含 status、contract、data 或 issue。单区块失败仍返回其他区块的结果。issue 使用 code、field、message 和 retryable，Agent 可定位修复模板，页面可显示具体错误。

跨项目和未授权请求返回 403 或按平台资源隐藏约定返回 404。模板或绑定身份冲突返回 409，字段校验失败返回 422。响应使用请求关联 ID 追踪平台内部数据读取，日志仅记录已脱敏的资源身份。

## 9 Train 实时指标

Agent 在训练小样或真实任务产生指标后调用平台 probe 能力，取得实际 metric keys、类型、横轴和训练节点。它据此生成曲线配置，平台校验绑定与契约。任务尚未产生数据时保留默认候选配置，待首批真实数据后完成试读验证。

probe 请求使用与 query 相同的 mode、run 或 plan、node、attempt 身份。平台从已登记绑定解析真实任务，返回 training_nodes、metrics 的 key、value_type、可用 axis 和 availability，以及有界的示例数据。V1 建议单次最多读取 100 个源记录、128 KiB 和 8 秒，响应标记 truncated，供按需继续探测。

复用现有 Agent 训练读取逻辑迁入平台读取器，包括 Studio 节点定位、WORB 或 W&B 数据源解析、Studio 日志兼容、游标、读取预算和来源一致性。能力迁移后的核心实现由平台维护，Agent 通过 SDK 使用同一读取接口。

V1 使用可见时增量轮询，沿用源系统刷新能力，建议运行中默认 2 秒、普通状态 10 秒、终态单次补读。平台可通过 retry_after_ms 调整频率。原始日志或指标暂时无法读取时，页面保留旧点并显示数据更新时间。

has_more 表示当前仍有未读取的历史页，前端在请求预算内继续补读。has_more 为 false 时，next_cursor 仍可用于之后的新点读取，等待 retry_after_ms 后重查。终态补读完成后停止周期查询，用户可显式重新读取来源晚到的数据。

游标绑定用户权限范围、Project、模板版本、集群、run、attempt、平台训练节点、指标集和实际 source_run_id。训练重试、更换任务或数据源切换时，前端重新取得 view 并开启新曲线，保留历史尝试的独立入口。

源记录用稳定 source_point_id 去重。指标 key 与 label 分离，横轴明确使用 step、epoch 或 time。缺失值与数值零分别处理。历史完整点保存在平台指标源或已归档曲线文件，页面只保留有限可见窗口并支持有界读取。

Dataset 和 Eval 的批次报告通常按版本变化读取，Tracer 和当前 Inference 状态按资源更新频率查询。历史轮的评估结果与当前资源状态分别标注。

## 10 研发抽取和飞轮发布

### 10.1 研发阶段

计划确认后，Runtime 登记项目与初始执行投影，平台标准预设立即可用。Agent 结合任务实际结果生成或调整看板草案，提交平台编译和试读。

模板校验包括语法、组件与数据契约、逻辑端口、归属及指标可用性。任务进行中缺少结果可返回 pending，已完成却绑定错误返回可修复问题。Agent 修改出错区块，重复提交按内容摘要复用同一版本。

节点回退后创建新尝试和新的模板候选。默认视图跟随当前已确认计划，历史视图保持原尝试。改变标题和布局只创建模板修订，改变训练、数据或评分规则则沿用现有执行方案修订和调试流程。

用户采用方案时，服务端同时核对所审阅的执行方案摘要、模板摘要和候选修订。采用后的修订有明确记录，其他并发草案通过新候选重新审阅。

### 10.2 从研发成果抽取

抽取结果包含执行链路、输入输出契约、标准结果导出脚本、报告契约、可用模板版本和依赖的能力版本。两批小样除验证 Dataset、Train、Eval 数据衔接，也验证平台数据读取器能够读取真实产物。

抽取后如果指标键、逻辑端口或报告路径发生变化，重新编译受影响区块并验证新绑定。Agent 继续负责业务解释，程序校验负责引用、类型、归属和可读取性。

### 10.3 发布和跨系统确认

研发完成试读验证后，平台保存不可变模板版本及执行资产引用，并返回登记回执。Agent 将这些引用和模板摘要写入 release，同时持久化向平台登记 release_id 和 graph_digest 的待同步记录。

执行发布遵循既有执行契约与资源就绪规则，看板同步单独记录 pending、ready 或 failed。平台幂等确认后将该 release 的平台看板标记为 ready。进程在中途退出时从待同步记录重试，同一发布请求返回原关联。同步尚未完成的轮次可以继续执行，平台显示最后收到的结果和同步状态。

平台确认仅更新对应 release 的观测同步状态。已被撤销或替代候选的迟到确认留在原记录中，active release 的切换由 Runtime 检查当前候选修订后决定。

飞轮每轮继承对应 release 的 template_version_id，并把具体 task、stage_run 和报告版本绑定到本轮。旧轮通过自己的 release 找到原模板。

V1 将生产模板版本固定到 release。后续希望仅修正展示时，可增加显式的查看模板修订，并保留原发布视图入口。

## 11 平台前端交互

Console 新增 EchoMind Project 页面，建议地址为 /echomind/projects/{observation_project_id}。研发与飞轮共用平台组件渲染器。

- 研发展示当前计划，支持节点、执行尝试和报告版本切换。
- 飞轮优先显示活动轮次，支持固定历史轮及返回当前轮。
- URL 保存 mode、run_id、node_id 和已选尝试，刷新后可恢复，前进后退保持选择。
- 模板中的节点顺序来自该 Project，资源状态显示在独立区域或指定区块。
- 详细报告按需打开，样本表分页，图片进入可见范围或用户主动加载后读取。
- 单区块失败显示重试和原因，其他区块继续展示。暂缺数据和字段缺失分别显示。

现有 Agent 工作台可以通过平台页面深链接接入。平台自身负责渲染代码和查询客户端。需要保留聊天旁的右栏时，优先由 Console 同源页面承载聊天和看板。

独立开发域需要嵌入时，再接入平台 embed 页面，复用既有登录及授权交换。Cookie 在不同站点的行为、宿主 origin、消息字段和 frame-ancestors 必须一起验收。W3C 的 frame-ancestors 定义了允许嵌入页面的祖先来源，实际响应头按平台部署策略配置。[W3C CSP 嵌入策略](https://www.w3.org/TR/CSP3/#directive-frame-ancestors)

## 12 性能和一致性

平台 run 列表采用数据库索引及游标分页，按项目和执行模式查询。V1 每页建议 25 轮。研发和轮次详情只读取当前选择需要的投影及产物索引。

普通结果以模板版本、明确执行身份、绑定修订和结果版本作为缓存键。实时曲线额外包含数据源与游标。缓存按权限范围隔离，终态结果长期复用，资源瞬时状态使用短缓存。

每次 query 设置区块数量、指标点数、文件读取字节数和截止时间的有界预算。读取器支持超时、请求合并和退避，避免打开多个相同页面触发重复下载。

研发 active-template 和 release 确认指针采用 ETag 与 If-Match 条件更新，版本冲突返回最新版本供重新合并。HTTP If-Match 支持通过资源版本条件防止并发覆盖。[RFC 9110 条件请求](https://datatracker.ietf.org/doc/html/rfc9110#section-13.1.1)

文件内容摘要、Storage ETag 和模板 JSON 摘要分别记录。对象生命周期和保留策略来自资产登记，文件失效时局部显示原因。

## 13 分阶段开发与验收

| 阶段 | 主要交付 | 验收条件 |
| --- | --- | --- |
| A 协议与固定样例 | 能力目录、模板及区块契约、项目身份映射、Dataset Train Eval 固定样例 | 前后端可用同一 JSON 渲染，非法数据绑定定位到字段，静态样例可重复读取 |
| B 平台查询 | Portal 观测模块、Middleware 读取器、模板版本及结果登记 | 同用户跨项目和跨集群注入被拒绝，报告与曲线可由平台接口独立获取 |
| C 平台页面 | Console 渲染器、历史选择、模板预览、单块重试与报告展示 | 平台页面可使用真实任务，刷新保留历史选择，图表只绑定选中任务 |
| D Agent 接入 | Runtime 端口与同步 outbox、草案生成和校验工具、模板固定到抽取与发布 | 弱模型按标准预设生成，错误可局部修复，断网恢复同步幂等 |
| E 双读迁移 | 真实 Project 对照、新轮默认平台读取、旧历史回看 | 平台与原实现指标一致，Agent 关闭后仍可查看，旧轮模板不随新发布变化 |

阶段 A 和 B 先以一个 Dataset、一个 Train、一个 Eval 闭环。完成后增加 Tracer 当前缓冲、Inference 部署和模型报告对比。

本次设计默认迁移期保留现有 Agent 查询协议。公开 API 的退出遵循现有仓库兼容要求和明确的弃用窗口。旧 Project 未登记平台模板时使用标明版本的旧预设，缺少历史配置的记录展示已有证据；新 release 使用新协议。

## 14 改动落点

| 工程 | 主要改动 |
| --- | --- |
| pyromind-portal | 新增 observations 本地路由白名单与服务、元数据表、执行投影索引、权限校验和跨集群调用 |
| k8s_middleware | 增加标准结果及训练指标读取器，封装现有 Studio、Storage、EchoMind 资源能力 |
| pyromind-console | 新增 Project 页面与受保护路由、模板渲染器、看板客户端和版本选择 |
| pyromind-sdk | 封装 capability、模板校验登记、执行结果登记和查询，供 Agent 与其他客户端共用 |
| Agent pyromind-runtime | 新增观测发布 port、用例编排与 outbox，release 固定模板引用，保持统一 Runtime 和 Harness 边界 |
| Agent pyromind-agent-server | 装配平台 SDK 适配器与配置，现有 HTTP 保持兼容 |
| Agent 业务工具与技能 | 暴露探测、草案、校验和采用操作，围绕真实执行证据生成配置 |
| minimal-chat-frontend | 增加平台跳转或同源集成入口，逐步采用平台提供的渲染能力 |

协议由平台能力目录发布，Agent 业务契约通过 Runtime domain 和 ports 使用，避免在通用 SDK 内硬编码单个 Project 的业务状态。

## 15 验证矩阵

| 场景 | 必须观察到的结果 |
| --- | --- |
| 两个不同领域 Project | 节点、指标和表格不同，平台组件样式一致 |
| Train 自定义可用指标 | probe 发现后可配置，前端得到真实增量数据 |
| 指标缺失与指标为 0 | 缺失显示原因，零值正常绘图和统计 |
| 一个阶段有两个训练任务 | 绑定明确训练节点，切换尝试不混合曲线 |
| Dataset 完成且报告同步延迟 | 执行状态和报告等待状态各自准确，后续登记自动显示 |
| Eval 部分图片失效 | 数字、报告正文及其他样本可读，失效图片有局部提示 |
| 研发回退并修复 | 当前视图采用新尝试，旧报告和旧模板可访问 |
| 发布新版后看旧轮 | 使用旧 release 的模板、模型和报告 |
| 晚到或重复事件 | 更新原尝试且保持幂等，当前新尝试状态不回退 |
| 模板并发修订 | 条件更新冲突可见，两个不可变候选版本均可审阅 |
| Agent 或本地工作区关闭 | 已登记结果及可访问的实时平台数据仍可读取 |
| 关闭原浏览器后重新登录 | 平台页面使用新登录态读取已登记结果，源权限撤销后及时失效 |
| 同步故障和发布中途退出 | outbox 恢复后重试，release 关联一致 |
| Project 切换集群 | 旧轮按旧绑定解析，资源不可用有明确状态 |
| 非授权模板或资产引用 | 平台资源鉴权阻止越权读取 |

验证顺序为契约测试、数据读取器与权限测试、平台页面集成、真实单轮和连续两轮端到端验收。断开 Agent 后端的独立读取是阶段 E 的必要验收。

## 16 方案评估与需对齐事项

相比当前代码，主要投入在平台保存业务上下文、可靠同步和明确的数据源适配。模板渲染已有契约和组件可以复用，Train 原始数据读取也有现成逻辑。平台团队需要接手长期维护的查询和组件能力。

对稳定产出的设计选择如下。

- Agent 使用能力目录和少量标准预设，平台补齐默认值，降低草案复杂度。
- 业务特殊结果通过研发时生成并验证的标准导出脚本表达，平台查询保持可预测。
- 数据绑定来自真实执行证据，试读校验发现错误后由 Agent 修正。
- 模板版本、结果版本和执行身份共同决定展示，历史轮可以持续解释。
- 同步使用持久化 outbox 和可重建投影，网络故障有明确恢复路径。

仍需平台与产品确认三项落地选择。

1. Portal 承载观测元数据及统一查询，Middleware 承载集群读取器的部署分工。
2. Console 原生 Project 页面作为首个入口，聊天旁看板采用同源集成或后续 embed。
3. V1 覆盖 Dataset、Train、Eval 的只读看板，后续再加入资源模块和可提交表单。

以上选择均已给出默认建议，可以据此拆分任务与估算工作量。

## 17 现有实现参考

| 参考位置 | 可复用内容 |
| --- | --- |
| [Agent 看板契约](../pyromind-runtime/pyromind_runtime/domain/observations.py) | 区块判别联合、指标配置、报告和曲线响应 |
| [研发概览组装](../pyromind-runtime/pyromind_runtime/application/project_observations.py) | 计划版本、任务尝试、报告归属与节点状态 |
| [训练源读取](../pyromind-agent-server/pyromind_agent_server/training_metric_source.py) | WORB、W&B、Studio 日志、来源一致性和读取预算 |
| [飞轮轮次投影](../pyromind-agent-server/pyromind_agent_server/echomind_run_lineage.py) | Release、StageRun、产物和候选报告关联 |
| [现有 Storage 与飞轮看板设计](echomind-project-lineage-and-flywheel-workbench-design.md) | 资产保存状态、血缘目录、归档与历史轮次语义 |
