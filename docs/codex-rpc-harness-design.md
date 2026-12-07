# GPT-6.1 Sol 与 Codex RPC Harness 接入方案

2026-12-03 · 实施前设计 · 适用于 software-agent-sdk 与现有测试前端

## 1. 技术决策与交付范围

新会话的目标组合为开源 Codex CLI 的 app-server 和模型 ID `gpt-6.1-sol`。由现有 `ConversationRuntime` 调用新增的 `CodexAdapter`。Adapter 在受信服务侧按活跃 conversation 启动 app-server，通过 stdio 双向 JSON-RPC 驱动；模型可操作的工作区位于外部 sandbox。服务侧保管模型凭据，平台继续负责工作区、Storage 和 Studio 任务。现有工作流文件、计划确认、会话 API、SSE 和前端交互是验收基准。

首轮验证以 EchoMind 的真实执行路径为准。Pi 同期注册，承担旧会话和未切换的 Profile。切换粒度为**新会话**。Pyromind 与 EchoMind 分别灰度。开通下一批的前提是该 Profile 的必需能力全部通过。本文描述拟实现的行为，尚未接入生产模型网关或集群。

## 2. 现有代码决定的边界

| 位置 | 现状与实施影响 |
|---|---|
| `pyromind-agent-server/pyromind_agent_server/bootstrap.py` | 当前限制 backend 为 pi，只注册 PiAdapter，并绑定 version、提交、训练产物回调。改为安装启用的 Adapter 工厂，分别处理“已注册”和“新会话默认”。仅在装配处提供外部依赖。 |
| `pyromind-agent-server/pyromind_agent_server/profiles.py`、`api/router.py` | EchoMind 显式绑定 pi；创建时从 Profile 和请求构造 SessionSpec。只改全局默认不会切到 EchoMind。为 Profile 的新会话指定有效 harness/model，先解析实际模型，再选择产品提示词；Sol 使用现有通用产品提示词。明确模型冲突在创建时反馈，历史会话使用保存的配置。 |
| `pyromind-runtime/pyromind_runtime/ports/harness.py` | 基本协议之外，工作台还会读取工作区、提交回执、Storage 绑定、阶段分析与报告。EchoMind 上线须覆盖其实际使用的可选端口。 |
| `harness-adapter/harness_adapter/pi_adapter/` | 平台工具宿主、SDK 环境、sandbox 生命周期和回执处理中有可复用实现，也耦合了 PiSessionFiles。按调用面抽出公共操作和最小输入，Pi 保留原生事件、检查点和历史兼容；Codex 不导入 Pi 私有模块。 |
| `agent_profiles/echomind_manager.py` | Prepare 与执行期有不同的工具、Skills、指令和确认条件。主 Agent 直接执行已确认任务，平台 SDK 走终端；分析/报告由 Runtime 调度；主会话 delegated_roles 为空。 |
| `echomind_runtime_access.py`、`echomind_runtime_credentials.py`、`echomind_sandbox_storage.py` | 已有 Project owner、cluster 校验及加密 Access Key 存储。继续使用既有授权范围。后台项目凭据只通过获得授权的服务端调用使用。 |

## 3. 进程、代码与数据归属

```text
现有前端 → Profile 路由/鉴权 → ConversationRuntime → HarnessAdapter
                                                     ├─ PiAdapter
                                                     └─ CodexAdapter
                                                         │ stdio / JSONL
                                                         ↕
                                                     app-server → 模型网关
                                                         │
                                                         └→ 经认证的私网通道 → sandbox 内 exec-server
业务工具调用 ← app-server 的 RPC 回调 → Adapter 会话授权 → 已注册的工具/产品用例
Studio / Kafka → External Task Registry → Runtime → 同一 conversation 的下一轮
```

新增 `harness-adapter/harness_adapter/codex_adapter/`，实现 RPC 连接、会话映射、工具回调和事件转换。将可复用的平台执行操作留在 adapter 下的公共模块或现有公共工具包；以回调/端口注入提交、版本、产物记录。产品状态机位于 runtime/application，路由只构造通用 SessionSpec。Runtime 和前端不识别 Codex 方法、threadId、原生工具事件或错误码。两个 Agent 各自使用自己的 Profile；共享层只消费明确传入的 policy、roles 和工具集。

每个活跃会话拥有独立 app-server 子进程、私有状态目录、出站 RPC 连接和 sandbox 绑定。私有 Codex 状态目录在受信侧持久卷上，权限限服务账号，排除工作区挂载。进程由当前会话的唯一 worker 持有；多副本复用已有串行化机制，若当前部署仅进程内互斥，扩容前增加带 fencing 的会话租约。空闲释放子进程；使用现有活跃数、空闲和保留期配置压测成本。

## 4. RPC 和模型契约

发布物使用可追溯的开源 tag/commit、Linux 架构产物与校验和，两端使用同一合格版本。在 CI 从将要部署的二进制执行 `codex app-server generate-json-schema --experimental --out <dir>`，固化协议样本，独立记录稳定字段与启用的实验接口。Python 端用 asyncio 子进程，单读取循环按 id 关联响应、按 method 区分通知和服务端请求；写入串行化，工具异步执行，以便持续响应取消和审批。限制单帧大小、积压和超时，stderr 单独收集脱敏诊断。进程退出时显式结清等待者。

1. 连接后发送 `initialize`（含 clientInfo 和 experimentalApi），收到结果再发 `initialized`。部署探针核对 provider、模型目录、工具模式、远程执行与权限配置。个人桌面配置、登录、全局 MCP、Skills 与插件不会作为服务配置来源。
2. 先绑定可信远端环境，后 `thread/start`，指定 model、modelProvider、远端 cwd、environments、developerInstructions 和授权工具。持久化返回的有效 model/provider 和 threadId。要求有效模型等于 `gpt-6.1-sol`，避免静默回退。有显式覆盖 base 的本地配置须在服务镜像中移除。
3. `turn/start` 发送该轮输入。按统一指令处理新消息、排队和中断；只有产品命令确需修改在途轮次时才用 `turn/steer`。工具回执作为对应 RPC 的响应，用户输入关联原请求。重连后的 RPC 请求 ID 只对旧连接有效。
4. `turn/completed` 触发本轮收尾；按状态区分成功、失败、中断。平台任务的终态只认 Runtime 已验证的任务结果。恢复先用保存的 threadId 调用 `thread/resume`，重建环境绑定、校验策略版本，再允许下一轮。
5. 保留 Codex 的模型模板、Code Mode 工具循环、历史与压缩机制。Profile 指令通过 developerInstructions 注入；将该阶段允许的 Skills、知识库和业务 SDK 部署到可读位置。原生工具描述由 CLI 生成，产品工具 schema 由原注册处生成一次。

**版本证据。** 参考 checkout `8630bb3cae` 的内置目录缺少目标 ID。本机 `codex-cli 0.171.0-alpha.13` 的 bundled catalog 实测包含目标 ID、模型指令、`tool_mode=code_mode_only` 和 `use_responses_lite=true`。该二进制的实验 schema 包含 ThreadStartParams.environments/dynamicTools、EnvironmentAddParams.execServerUrl/authBearerToken。这些是版本选择依据，不能替代对正式构建和网关的验证。用部署凭据跑包含中文流式回复、Code Mode 原生文件操作、一次业务工具回传、第二轮引用工具结果、长上下文压缩的会话。仅完成普通文本 Responses 请求不满足验收。模型配置只持久化白名单内的非敏感字段；API key 由服务端 secret 注入，不允许模型调用指定凭据目的地。

## 5. HarnessAdapter 映射与恢复

| 产品契约 | CodexAdapter 行为 |
|---|---|
| describe / create / attach / subscribe | 声明实测 capabilities；创建或恢复会话并订阅，保存原生 thread/turn 与产品 operation 的关系。读取历史使用 Product Store。 |
| send / permission_response / input_response | 普通输入开始 turn，cancel 关联该 turn 调 interrupt。审批与 ask_user 转为产品请求，校验 owner/profile、请求状态及操作 ID 后仅回送一次。恢复时按 AttachRecovery 处理悬空输入。 |
| 原生文本与工具生命周期 | agentMessage 增量映射 message.started/delta/completed；工具映射 operation.started/progress/completed/failed，按 itemId/callId 配对。分开处理 commentary、final、推理和内部工具输出，EchoMind 保留公开回复标记的现有展示语义，覆盖标记横跨多个 delta 的情况。 |
| execute_stage / finalize_run / notify_external_task | 精确绑定 stage、turn、attempt；收尾读取真实 DSL 与工作区证据生成 WorkflowState。外部回调先按产品关联去重、入队，按既有 trigger_turn、挂起和恢复规则处理。 |
| update_session_policy | 串行等待当前操作到可切换边界，撤销旧范围再安装新工具、Skills、instructions。工具执行时二次检查生效版本。版本的 dynamicTools 按 thread 创建；若不支持原地更新，新建该 conversation 的阶段 thread，写入获准的计划、证据和有限上下文并原子更新绑定，保留原 thread 审计。 |
| read_workspace_text / fork / restore_workflow | 读取权威远端路径。fork 同时克隆指定 checkpoint 的业务文件、创建独立工作区与私有 Codex 状态；验证目标 thread 可在独立状态目录 resume。若原生 fork 不支持该复制边界，使用产品 checkpoint 重建受控上下文，只有满足既有 fork 语义才声明能力。回滚按 checkpoint 恢复 DSL/业务版本并处理后续对话上下文，thread/fork 不能代替文件恢复。 |
| close / purge | 关闭进程、断开通道、释放本会话租约；按现有策略暂停/回收专属资源。保留产品事实及可恢复状态；共享 Actor 只释放本会话资源。 |
| 扩展端口 | 接上 session_model_id、后台身份刷新、活跃工作/活动查询、已登记 Storage/回放、持久工作区文本、初始化文件和提交回执。实现阶段分析和独立报告 agent，沿用既有角色、工具回调和 attempt 约束。历史只读查询不得触发模型轮次或新建付费资源。 |

建议在会话私有 adapter 子目录保存带 schema_version 的映射，内容包括 thread 引用、有效模型、policy 版本、远端工作区引用、当前 turn/operation 和已确认回执引用。持久化用原子写；产品事件序号仍由 Product Store 分配。原生终态按 turn/item 和类型幂等，文本增量按流内顺序处理，恢复后以权威完整 item 对账，不按文本内容去重。重启流程先查原生历史与现有 External Task Registry，再补缺失事件。请求已发、回执未知时保留“结果待核对”，尤其是训练提交；用已有 out_id 查权威记录，确认未创建且平台支持安全重试才重新提交。

## 6. 外部 sandbox 与权威工作区

**首选拓扑**是受信 app-server 加每会话远端 exec-server。Adapter 用平台 SDK 按账户与规范化 cluster 获取或恢复会话专属 sandbox，复用已有镜像选择、配额、公共卷、资源预置、挂载验证、保留期与资源登记。容器内按部署架构安装固定版本的 exec-server，运行在受限用户和会话工作区内。通过经鉴权的内部代理/隧道连接；平台 SDK 返回 internal IP 或 terminal URL 只证明有路由信息，须单独验证网络策略、身份和协议。

注册 `environment/add(environmentId, execServerUrl, …)` 后，以 `environment/info` 实际握手并验证 cwd，再通过 thread/turn 的 environments 显式选择。服务端根据登记资源派生 endpoint，拒绝请求体、模型参数或项目文件提供地址。连接使用受保护的传输与短期会话认证；若合格版本无法携带认证，使用受信侧和 sandbox 侧经过身份认证的隧道。注册成功、端口可连均不足以证明工具实际落点。断开时把操作标成中断/待核对，恢复远端环境后再继续，禁止回落宿主 shell。将 app-server 自身的本地文件/执行权限限制在所需私有状态范围，模型无法读服务卷。

**现有两种部署须分别验收。** 动态 sandbox 是会话资源，可创建、恢复和回收。固定 Actor 是按 account/actor 寻址的共享服务，其现有 ActorTransport 提供 HTTP 执行和文件 API，按 conversation 建工作区；`ate-target-actor` 是路由标识。现有 HTTP/terminal 地址不能直接填入 execServerUrl。固定 Actor 需提供每会话隔离的执行身份、挂载视图和经认证的 exec-server 通道，或由 Adapter 提供协议桥，把受支持的 process/fs 操作映射到已有 Actor 能力。桥必须覆盖进程退出、流、取消、二进制文件、并发、断线恢复，并由执行端约束路径和权限。共享 UID 加不同 cwd 不满足租户隔离。若现场平台不具备条件，该部署继续用 Pi，动态 sandbox 可独立灰度；不默认开发第二套桥。

以远端 workspace 为唯一可写工作区。Codex 文件修改、terminal、DSL 校验、工作台文件读取、工具溢出文件、产物上传与恢复均绑定同一根；只读共享数据/技能通过单独授权的挂载暴露。保留现有相对路径、Storage URI 和报告要求的绝对路径之间的转换。目录穿越、符号链接、宿主路径和同 Actor 下其他会话的访问由执行端拒绝。首次挂载、重建后均做写入→跨工具读取→Storage 验证；已有共享卷和训练数据不随会话 purge 删除。连接失去后，短命 shell 与已提交 Studio 作业分别对账和清理。

## 7. 平台鉴权与终端 SDK

| 身份/秘密 | 来源和使用位置 | 恢复与限制 |
|---|---|---|
| 产品访问身份 | 复用 Server 的 authenticate_request、request_context 和 Product Store 的 owner/profile 授权 | 入口可接受会话 API key；此分支未必设置 current_user，不能由此推导某个 Project owner。Project 敏感操作要求可验证的主体及 cluster。开发身份只用于既有开发路径。 |
| 当前平台请求 | RequestContext 中的 Cookie/Authorization 与集群路由仅在服务内存，按既有 SDK 客户端的规则转给指定平台端点，必要时交换平台 Access Key | 拒绝跨账户/集群；浏览器静态工作区 cookie 只用于其原有路由。无凭据可读的产品历史沿用原授权，受保护平台操作返回现有鉴权错误。 |
| EchoMind 已授权后台凭据 | 现有 RuntimeCredentialStore 在配置 cipher 后按 owner+cluster 加密保存经校验的 Access Key，refresh_runtime_access 验证 Project owner 和真实登录主体 | 后台任务用已绑定 Project、cluster 与任务关联。过期、缺失、轮换冲突或加密不可用时保留任务事实，等待同一 owner 重新授权。严禁将该存储用作两种 Agent 共享的登录缓存。 |
| 模型服务身份 | 部署侧 secret，仅供 app-server 的受信模型客户端请求指定 provider | 与平台 Access Key、终端 SDK 和执行器通道分开。配置、事件、工作区及模型可见环境不含该 secret。 |
| 执行器身份 | 每会话通道凭据绑定受信端、会话与 sandbox 实例 | 短期有效，实例重建后撤销旧通道。数据面只接受该会话工作区与授权执行。 |

**终端 SDK 是迁移的关键依赖。** 当前 Pi 的 sdk_environment 会构造 PYROMIND_API_KEY、集群、base URL，有时还有 LLM 配置。EchoMind 主流程明确允许 Python 从 terminal 调用平台 SDK 的 submit_workflow，使用 Runtime 发出的 PYROMIND_PROJECT_EXECUTIONS 和 out_id。简单删除环境变量会破坏提交；把原环境整体交给 Codex 又会使真实凭据可被 shell 读取、进入 rollout。

拟采用会话级 SDK 代理。保留用户代码正常创建 SDK client 和调用平台方法的方式，将其 base URL 配到受控代理，SDK 需要 key 时传仅在本会话代理有效的短期票据；真实 Access Key、Cookie、模型密钥只在可信进程内。优先复用已有认证交换与平台客户端，验证 SDK 的上传、下载、签名、重定向、Storage 挂载及训练提交能通过代理。代理针对当前业务授权的资源和平台操作校验 owner、cluster、目标、阶段、task/attempt、out_id，限制任意转发和越权；面向通用平台操作定义权限，不按 AVI/模型训练案例罗列脚本。SDK 允许的 host、TLS 与票据签发是新增部署工作。若平台能直接签发等价的限域短期凭据，则直接使用，并保留相同验收条件。数据处理 Skill 自身确需 LLM 时，通过对应业务凭据代理显式授权，与 harness 模型身份分开。

RPC 工具回调以可信连接绑定的会话构造 ToolExecutionContext，忽略模型自报的 owner、cluster、工作目录和凭据。凭据不可出现在会话配置快照、tool schema、命令行、异常、SSE、stderr、trace 和 Codex 私有历史中；对平台回包只投影需要的字段，对预签名 URL 按用途和有效期处理。结束或换阶段后撤销终端票据、清空内存上下文。401 按现有授权流程刷新或等待用户，403 不自动换账户；创建类请求的授权刷新和重发分开处理。

## 8. EchoMind 产品验收路径

1. 从现有 EchoMind 路由建立会话，创建/绑定 owner 的 Project，加载 preparation 的能力集。支持匹配任务中的 Init 基线和用户问答，set_preparation_plan 保存待审计划。按现有 UI 的 review_preparation 确认后切换到 development policy；保存已授权数据、预算和版本。平台 SDK 和动态工具都执行同一权限检查，防止终端或 Code Mode 绕过计划确认。
2. development 阶段读取同一份 public_data/workflowPLAN.json。对 Dataset、Train、Eval 的每次授权尝试沿用 runtime 分配的 out_id 和依赖关系；真实提交取得 task_id 后记录回执并结束当前轮。Studio/Kafka 通知经现有注册表、任务关联、去重和调度处理；未知/冲突回调对账，不按用户提供的 ID 绑定。恢复后重新获取该 attempt 的 SDK 上下文。
3. Runtime 继续负责分析、报告、产物和版本。独立角色使用独立 thread 和最小只读证据/报告写权限；不把主会话凭据和完整轨迹传给角色。EchoMind 公开回复遵循 Profile 标记及既有前端可见性，通用转换器接收展示策略或调用既有投影，避免写死产品名或标记。Pyromind 走其自身 Profile，不能复用 EchoMind 的 thread、Project 上下文或工具授权。
4. 能力白名单须涵盖实际暴露面。将 read/find/grep/write/edit/terminal 的契约映射到实际工具，必要时加兼容工具；若原生 exec 可执行任意读写，不可只隐藏工具名来模拟只读。用文件系统/进程权限实施边界，关闭未授权的发现、MCP、全局 Skills、子 Agent 与插件入口，并验证嵌套 Code Mode 调用。阶段切换、取消和回调并发时重新检查 policy generation。

## 9. 灰度、观测与验收

| 交付阶段 | 可交付成果 | 放行条件 |
|---|---|---|
| A · 兼容性实验 | 选定开源构建，制品摘要、schema、Sol 目录和真实网关结果；测试集群中完整远端读写和 SDK 授权样例 | 精确模型成功完成原生和业务工具调用，业务回调可关联，远端中断不会写宿主；固定 Actor 和动态 sandbox 分列结果。 |
| B · 通用 Adapter | 新建/恢复/取消、流式映射、受控工具、工作区、所有权和错误恢复；双 Adapter 装配 | 相同产品契约测试在两种底座通过，旧客户端消费现有 SSE 与 snapshot，旧 Pi 状态正常恢复。 |
| C · EchoMind | 阶段切换、SDK 代理、external task 回执、报告与 Storage | 受控测试 Project 完成 Prepare→Init→确认→训练→评估→报告。各阶段在重启、凭据刷新后可继续，提交次数与授权 attempt 一致。 |
| D · 放量 | 先为内部新会话绑定 Codex，再按 Profile 与已验收执行环境扩大 | 与 Pi 对照同一业务样例的成功率、工具数、首个文本耗时、turn 延迟、资源/Token 成本和人工纠正。发布前按现网基线设阈值并记录采样量。 |

**自动化测试。** 用可重放的 RPC 假服务覆盖乱序通知、请求/响应交错、流式中文、双向输入、模型报错、过载、超时及进程死亡；用固定 CLI 和本地测试 provider 检查真实 wire schema，再用部署模型跑集成样例。跨用户、跨 Profile、跨 cluster、跨 conversation、伪造 task/out_id、取消后的旧审批、过期通道、重复回调、提交后崩溃但未写回执均为负例。对固定 Actor 做两个并发租户的文件与进程隔离测试；对动态 sandbox 做卷重挂和独占资源清理测试。用标记化假秘密检查持久目录、模型请求、工具输出、HTTP/SSE 和日志，并从 sandbox 尝试读取宿主凭据。验证仍可用正常 SDK 操作跑通实际训练流程。

**仓库合并门槛。** 增加边界测试防止 runtime 导入 Adapter、共享工具含 Profile 条件和新路由直连 Codex。运行 `uv run pytest tests/pyromind_runtime`，并运行现有 server 鉴权、Profile 路由、前端 EchoMind/Pyromind 事件隔离回归。覆盖 fork/回滚的 workspace 与会话历史一致性，旧数据、旧 Agent、Profile 白名单和跨 Profile 拒绝。真实平台测试用专属测试资源并记录资源回收。API 和持久化仅做兼容扩展；任何必须破坏兼容的字段变更单独版本化、写迁移测试。

**运维与回退。** 日志关联 conversation、operation、turn、policy 版本、平台 task/out_id 与 sandbox 实例；监控进程常驻内存、并发、工具失败、401/403、断线重连、回执待核对数和重复提交。发生跨租户可见、重复训练提交或模型静默回退，立即停止新增 Codex 会话。回退开关只影响新会话；存量凭持久化 harness_id 路由，保持对应二进制/适配器可恢复，撤回危险能力时挂起执行并保留只读状态和已提交任务的回调。历史缺省归属沿用原读取逻辑，禁止重标 Pi checkpoint。待保留期、历史读取和在途任务全部处理完毕，再讨论退役 Pi。

## 核查入口

- [产品隔离规范](../rule.md)、[HarnessAdapter 契约](../pyromind-runtime/pyromind_runtime/ports/harness.py)、[Server 装配](../pyromind-agent-server/pyromind_agent_server/bootstrap.py)、[Profile 定义](../pyromind-agent-server/pyromind_agent_server/profiles.py)
- [EchoMind manager 契约](../pyromind-agent-server/pyromind_agent_server/agent_profiles/echomind_manager.py)、[平台身份刷新](../pyromind-agent-server/pyromind_agent_server/echomind_runtime_access.py)、[SDK 凭据环境现状](../harness-adapter/harness_adapter/pi_adapter/business_tool_host.py)
- [动态 sandbox](../harness-adapter/harness_adapter/pi_adapter/sandbox_runtime.py)、[固定 Actor](../harness-adapter/harness_adapter/pi_adapter/fixed_actor.py)、[Actor 传输](../harness-adapter/harness_adapter/pi_adapter/actor_workspace.py)
- [Codex App Server 官方协议](https://learn.chatgpt.com/docs/app-server)、[Codex 配置](https://learn.chatgpt.com/docs/config-file/config-reference)、[对应参考提交的 exec-server 协议](https://github.com/openai/codex/blob/8630bb3cae/codex-rs/exec-server/README.md)
