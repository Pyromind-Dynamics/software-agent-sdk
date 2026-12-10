# GPT-6.1 Sol 与 Codex RPC Harness 接入方案

2026-12-03 设计，2026-12-04 验证更新 · 适用于 software-agent-sdk 与现有测试前端

## 1. 技术决策与交付范围

新会话的目标组合为开源 Codex CLI 的 app-server 和模型 ID `gpt-6.1-sol`。由现有 `ConversationRuntime` 调用新增的 `CodexAdapter`。Adapter 在受信服务侧按活跃 conversation 启动 app-server，通过 stdio 双向 JSON-RPC 驱动；模型可操作的工作区位于外部 sandbox。服务侧保管模型凭据，平台继续负责工作区、Storage 和 Studio 任务。现有工作流文件、计划确认、会话 API、SSE 和前端交互是验收基准。

首轮验证以 EchoMind 的真实执行路径为准。Pi 同期注册，承担旧会话和未切换的 Profile。切换粒度为**新会话**。Pyromind 与 EchoMind 分别灰度。开通下一批的前提是该 Profile 的必需能力全部通过。实现和实际验证范围见文末记录；原生执行探测成功不等于产品全链路通过。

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

1. 从现有 EchoMind 路由建立会话，创建/绑定 owner 的 Project，加载 preparation 的能力集。支持匹配任务中的 Init 基线和用户问答，set_preparation_plan 保存待审计划。按现有 UI 的 create_project（创建并启动）命令确认后切换到 development policy；保存已授权数据、预算和版本。review_preparation 用于重新审阅待更新的计划，不代替启动确认。平台 SDK 和动态工具都执行同一权限检查，防止终端或 Code Mode 绕过计划确认。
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

## 实施验证记录（2026-12-04）

- 新网关已通过 `gpt-6.1-sol` Responses 请求和真实 CLI 会话验证；原生 Code Mode
  执行、中文回复及动态业务工具回传可用。Server 现在同时注册 Pi 和 Codex，
  Profile 只为新建 EchoMind 会话选择后端。公开模型和前端协议未修改。
  真实 Eval 暴露出通用提交守卫只接受旧工具路径的缺口；经说明后，为
  `ConversationRuntime.bind_plan_submission` 增加向后兼容的可选 `workflow` 参数，
  复用已有 SDK 推理图、计划模型/数据及 LoRA 基模校验。旧工具调用仍走原守卫，
  没有 Harness 条件或新的产品协议字段。
- 动态 sandbox 的 authenticated terminal 支持运行 `exec-server --listen stdio`。
  服务端可通过带短期认证的 loopback WebSocket 桥绑定原生远端环境，无需公开容器端口。
  PTY 启动必须先关闭交互提示、bracketed paste 和行规程，再发送长命令和 JSON 帧。
- 固定制品为 `0.171.0-alpha.13`。Linux npm 制品中的可执行路径为
  `package/vendor/<target>/bin/codex`；安装器校验固定 SHA-512 摘要并拒绝越界路径及链接。
  sandbox 默认镜像无需 Node 即可安装此制品。
- 现场 Storage 根挂载为 `root:root 0700`，独立随机 UID 无法进入权威工作区。
  动态 sandbox 继续使用平台镜像的执行身份（当前镜像为 UID 0），启动时清除
  capabilities 并启用 `no_new_privs`。实测执行进程 `CapEff=0`、`NoNewPrivs=1`，
  能在同一远端工作区写入并读回中文 JSON，环境中没有 harness 模型 Key。
- 当前集群不支持再嵌套 bubblewrap namespace，原生 `workspace-write` 执行返回 ENOSPC。
  已验证原生 `externalSandbox` policy 可在平台专属容器边界内执行。
  该 policy 本身不提供只读文件隔离。独立分析/报告线程使用 `environments: []`，
  不连接主会话、宿主或 sandbox 文件系统，不继承 Skills、平台 SDK 和主线程历史。
  真实模型主动调用原生命令读取 `/etc/passwd` 时，被执行端以没有可用环境拒绝。
  分析只接收传入证据；报告仅调用 Runtime 已有的 `list_evidence/read_evidence/submit_report`，
  其路径、attempt 和报告校验仍由 Runtime 执行。固定 Actor 仍沿用 Pi。
- 普通平台 SDK 已通过 terminal 隧道中的 loopback HTTP 代理测试，容器侧只使用
  会话票据。真实 `PlatformExecutionServices` 已通过正常 SDK 查询训练节点元数据，测试容器
  已确认删除。网关已装配 Runtime 的 SDK 上下文、计划 attempt 检查和任务回执注册。
  SDK wrapper 每次执行前刷新当前 out_id，不把旧 shell 的任务身份用于下一次提交。
- 创建接口先持久化会话及初始输入，异步准备远端执行环境；无初始输入的空会话不启动
  容器。真实 EchoMind API 已返回 201（约 47–52 毫秒），原生 SDK 查询与最终回复已持久化。
  初始化总时限由 `PYROMIND_CODEX_STARTUP_TIMEOUT` 控制，超时保留输入并允许重新 attach。
  初始输入在产品 Store 建立后才调度。忙时用户输入持久排队，终态经现有 finalize_run
  后继续。断线 attach 重连原生线程；未知 turn/训练提交不自动重发。策略切换创建新阶段
  线程并撤销旧 SDK/执行通道，保留旧线程引用。模型身份和极少量非敏感 sandbox 配置可落盘。
- 产品接口包括计划、受信的富交互评审、工作区初始化、无新资源的持久文件读取、Storage
  绑定和既有数据处理回执。原生事件投影为既有消息、操作、用量和压缩事件；EchoMind
  公开回复标记在 Adapter 内投影，原生 reasoning item 不向上暴露。
- 真实分析和报告线程先以固定证据通过模型测试，随后对实际训练与独立评测生成报告，
  通过受控回调读取证据并提交 JSON，两个交付报告均已登记为 ready。
  已发现并修复用量字段与 Product
  Store 的契约不匹配；SDK 查询和公开回复已能完整投影。一次空闲会话约四分钟后断线，
  已补充平台应用层 ping/pong 和主动关闭保护，修复后的长时间空闲仍待真实验收。
- 用户确认的数据为 `/datasets/hql_test/pcb_avi_recheck_0823_0828_test5`，已核对原始
  3 条训练与 2 条验证数据；包含全部 5 条的 normalized 文件不作为独立训练集。
  基模为 Storage 中的 Qwen3-VL-4B-Instruct。真实 Init 任务 1747 成功，2 条样本均完成
  推理与评分（分类正确 1/2）；随后 `create_project` 确认返回 202。
- 沙箱普通 SDK 已提交真实 Train 任务 1756。平台分配单张 H20-3e，日志记录显存约
  150 GB；在 `Dataset.from_list` 因 `content` 混合字符串与列表而失败，尚未开始优化器
  更新，无适配器产物。原始数据只读，修正仅在会话副本统一消息结构；独立检查确认
  原始 3/2 条均复现 Arrow 错误，修正副本均可载入，逐条文本与图片引用未变。
  测试控制器检查后批准新 attempt 2，普通 SDK 提交任务 1760；数据及模型加载成功，
  随后因缺少 W&B 配置在训练开始回调中失败，未执行优化器更新。
  经控制器审核最小 W&B 引用修正后，attempt 3 提交任务 1762 并成功完成。
  `trainer_state.json` 确认 global_step=1、epoch=1、max_steps=1，训练 loss=2.5097、
  验证 loss=2.5756；最终 LoRA 适配器约 11.8 MB、288 个张量，已核验可读。
  两条验证预测已保存。独立 Eval 1766 已成功：合并最终 LoRA、推理并评分 2/2 条，
  无请求错误、无复用预测，accuracy=0.5、macro-F1=1/3，与 Init 一致。
  训练交付报告 v6、评测交付报告 v11 均已由独立报告线程生成、校验并登记为 ready；
  实际评分端另输出 evaluation_report.html、metrics.json 及逐条预测。
  三条训练和两条验证只用于接入冒烟，不据此宣称质量提升。
  ready 只代表报告交付成功。独立训练报告的授权证据只包含提交时 Pending 回执及
  final_model，缺少后来宿主核验的成功日志和 checkpoint，因而保留“无法确认成功”的
  结论；评测报告也明确缺少独立可读的 Init 原始证据。最终验收记录另以实际平台终态、
  trainer_state 和原始评分结果核对，不把报告登记等同于完整业务验收。
- 任务回执持久化后，对本会话 app-server 进程组发送 SIGKILL，恢复后原生 threadId
  保持不变。平台完整列表共检查 392 条，同名训练只有任务 1756，本地仅有一个训练提交
  回执；未重做 Init 或重复提交 Train。现有 TaskMonitor 已将真实失败终态送回模型，
  模型读取失败证据并保留任务事实。Kafka 端点的元数据连接实测失败，推送路径未验收。
  1762 回执落盘后再次完整中断测试服务，约 145 秒恢复同一原生线程；平台完整列表
  396 条中，1756、1760、1762 各自唯一。恢复后的真实成功终态触发
  `callback:1762:succeeded` 轮次，模型自动核验产物并继续处理 Eval。
  Eval 1766 的真实成功终态同样触发 `callback:1766:succeeded`，自动核验并生成报告。
- 格式预览阶段再次出现执行连接断开，恢复后完成了后续训练、评测和报告。
  间歇断线根因未确定。首次环境准备约 268 秒，
  开放执行阶段的切换约 423 秒，其中资源同步约 284 秒、SDK 准备约 81 秒；
  后续完整服务恢复约 159 秒。真实终端 130,000 字节中文输入及文件读回的摘要一致，
  尚无证据把断线归因于简单帧长度限制。不据此承诺生产稳定性或低延迟。
- 内部 Project 续跑通知没有显式 cluster；Adapter 改为沿用当前授权租约，仅对显式
  cluster 做一致性检查。conversation、owner、Profile 和 SDK 提交的集群校验不放宽。
  完整服务重启后，持久队列自动派发 attempt 2，没有依赖新用户消息重新触发。
- 节点元数据原先可能含明文凭据默认值；SDK 网关现清除疑似凭据的字符串默认值，
  保留 schema 结构和数值 token 参数。W&B 使用 `WANDB_API_KEY` 引用，服务端按当前
  平台身份读取节点配置并仅在发往平台的创建请求中注入；明文或缺失引用在提交账本
  写入前被拒绝。实际平台元数据已通过引用解析、原始请求不变和公开返回脱敏预检。
  代理错误响应使用 SDK 可解析的结构，避免将授权拒绝误报为 AttributeError。
  未确认的创建阻断其他新提交；已接受但尚未登记的回执须先恢复，历史 attempt
  不允许重新绑定。正常重复请求仍重放原回执。
  本次实际发现 W&B 默认凭据曾进入修复前的测试轨迹；远端缓存已清除，结束测试后
  已脱敏本会话的 9 份本地历史文件（含 SQLite，保留行数并校验完整性）。
  复扫 19,629 份测试观察文件未发现已知模型、平台、Cookie 或 W&B 凭据；远端
  347 份当前会话文件及环境摘要检查亦无匹配。清理不能撤回此前已发送的模型上下文，
  本次未更改或轮换共享平台凭据。
- 原生历史副本恢复后，在真实网关执行 `thread/compact/start`，收到原生
  `contextCompaction` 完成事件；原历史文件摘要保持不变，不替换原生压缩提示词。
- 最新 Runtime 全量回归为 1731 通过、7 跳过（152.33 秒）。包含初始化超时、队列、
  恢复和主动关闭回归；计划、SDK、终端及防重复聚焦测试 88 项通过，
  鉴权、Profile 与 Pyromind 共存聚焦测试 15 项通过。
  87 个实现及验证文件的 pre-commit（含 pyright 和架构依赖检查）通过，后续文档单独检查。
  全部五个 workspace 包的 wheel/sdist 构建通过。
  真实恢复还发现后台终态事件覆盖前台 running 状态的通用竞态，已在快照投影器保留
  活跃前台轮次状态，新增成功/失败终态乱序测试；没有增加 Harness 条件或协议字段。
  Server 全量回归有一个 HEAD 已存在的文本断言失败：
  `test_generate_workflow_skill_uses_progressive_reference_disclosure`，其期望字符串
  与现有 Skill 文本不一致；本接入未修改该 Skill 或放宽断言。
- 最终完整平台列表核查 401 条，1756、1760、1762 和 Eval 1766 各自唯一；
  平台列表不提供 out_id，平台核对以唯一任务名配合本地持久回执完成。
  主测试服务已关闭，当前与遗留测试 sandbox 均已回收；不删除原始数据和模型产物。

## 上游同步（2026-12-10）

已将 `feat/echomind_v0` 的 27 个新提交快进合入当前分支，源提交为 `602fe9f3`。
Pi 模块中的新增平台逻辑同步到共享实现，保留 Pi 兼容导出和 EchoMind 的 Codex 选型。

平台 SDK 随上游升级到 `0.1.19.dev3`。终端连接在打开前按当前集群和 sandbox
换取短期票据，使用 SDK 返回的集群地址，并通过 WebSocket 首帧认证；长期 Key
不再作为终端 URL 参数。服务端转发 SDK 操作前同样先换取 HTTP 票据。
远端 SDK 的 `/auth/token` 只返回本会话原有短期代理票据和固定 loopback 地址，
不会转发平台凭据或开放 WebSocket/其他资源票据；后续操作仍逐次校验授权与有效期。
SDK 换票保留 portal 地址，不使用已经切换到集群直连地址的客户端 base URL。

本轮验证使用本地真实 SDK、PTY 和固定 CLI 的集成测试，未重新提交真实平台训练任务。
上文 12 月 4 日的真实训练与评测证据对应合并前版本，不代表新 SDK 的真实集群复验。
合并后 Runtime 与 Server 回归共 2744 通过、8 跳过；两项 Server 提示词断言与源分支
现有 Skill/指令文本不符，相关文件未由本次合并改动。额外平台及 sandbox 测试
100 项通过，Pi runner 360 项通过；86 个变更文件 pre-commit、Node 构建及类型检查通过。

## 配置、部署与回退

可信服务主机安装固定版本的开源 CLI `0.171.0-alpha.13`，并将可执行路径交给
`PYROMIND_CODEX_BINARY`。远端 executor 由受信安装器按固定版本和 SHA-512 自动安装，
不使用 sandbox 中任意预装的 `codex`。固定版本源码为
[581161ab41e6](https://github.com/openai/codex/tree/581161ab41e643d942e1e1b5f561034060bf18e3)。

```bash
# 原有全局选型保留 Pi；以下开关只影响新建 EchoMind。
export PYROMIND_HARNESS_BACKEND=pi
export PYROMIND_ECHOMIND_HARNESS_BACKEND=codex
export PYROMIND_CODEX_BINARY=/opt/codex/bin/codex
export PYROMIND_CODEX_BASE_URL=https://your-model-gateway.example/v1
export PYROMIND_CODEX_RPC_TIMEOUT=120
export PYROMIND_CODEX_STARTUP_TIMEOUT=600
# PYROMIND_CODEX_API_KEY 从服务端 Secret 注入，不写入镜像或会话文件。
```

未设置专用网关和 Key 时，分别复用现有 `LLM_BASE_URL`、`OPENAI_API_KEY`。
2026-12-10 起，本分支的 `start_inference.sh` 默认设置全局后端为 Pi、新 EchoMind
后端为 Codex，并在启动摘要分别显示两者。已有导出环境变量和 `.env.test.local` 可以覆盖
默认值。请求可使用 `llm: {}`，或明确指定 `gpt-6.1-sol`。
明确指定其他模型或其他网关会被拒绝；不静默改模型或转发请求携带的 Key。
原有 `APP_ENV`、Pi terminal、平台签名 Secret、集群路由及实验数据库迁移仍按现有部署配置。

本地启动 Codex 使用 `./start_inference.sh`，前端仍为 `http://localhost:5173`、
服务为 `http://localhost:8000`。脚本仍安装 Pi runner，以支持已注册的 PiAdapter 和历史
会话；这不代表新 EchoMind 会话使用 Pi。必须新建会话，历史会话按原有 harness 归属恢复。
`start_actor_dev.sh` 准备固定 Actor 转发。设置 `PYROMIND_SANDBOX_ACTOR_URL` 和
`PYROMIND_SANDBOX_ACTOR_TARGET` 后，Codex 的执行服务使用该 Actor；当前开发目标为
`custom-user-1000063388/appv15`。未配置 Actor 时仍使用会话专属动态 sandbox。
已有原生 thread 的动态 sandbox 会话保持原资源归属；尚未启动原生 thread 的排队消息
可在明确切换配置后接入 Actor。Actor 绑定单独持久化，重启不会受旧 sandbox 记录影响。

Actor 使用镜像中的 SDK 依赖与经过版本校验的宿主 SDK/平台 helper 包，不进行在线 pip
安装；资源通过共享缓存按内容摘要同步。原生 exec-server 和 SDK listener 的双向帧
通过每进程私有的临时序号文件及带偏移的 HTTP 输出转发，只有 loopback 认证桥交给
Codex app-server。平台凭据留在可信主机，远端仍只获得本会话的短期代理票据。
Actor 保留现有身份和空补充组，清除 capability 并启用 no-new-privs；不调用其不支持的
setgroups。控制程序使用镜像 PATH 中的 python3。Actor 模式 RPC 默认等待 120 秒，
动态模式保持 30 秒；均可通过 `PYROMIND_CODEX_RPC_TIMEOUT` 覆盖。
冷启动期间先持久化消息、立即返回命令回执，并发布 running 状态；初始化和重连不再阻塞发送。

### appv15 原生连接探针（2026-12-10）

固定版本 `0.171.0-alpha.13` 已在 `custom-user-1000063388/appv15` 安装并真实运行。
本机 Codex app-server 经临时 loopback 认证桥与 Actor 内的原生 exec-server 完成
`environment/add`、`environment/info` 和 ready 握手，模型 `gpt-6.1-sol` 在该环境执行
命令、写入中文文件并读回；另通过 Actor 文件 API 独立读回核对。原生 thread 为
`01a25efe-2897-7d91-92d9-d9dc5eb2fef2`。没有 Pi 调用、平台 SDK 权限或训练提交。

当前已接入的 Actor 协议使用 HTTP `/exec`、`/files`，文件接口拒绝 FIFO（HTTP 400），
没有直接可用的 stdin WebSocket 入口。
最初探针通过临时序号文件输入与带偏移的 Actor 输出观察转发原生 JSON 帧，保留原生工具循环。
探针位于 `.pr/codex_appv15_probe.py`；产品接入实现位于 Codex Adapter 的
`actor_manager.py` 和 `actor_process.py`，复用既有 exec-server 与 SDK 网关。
已确认并终止探针自己的远端执行，Actor 本身及原数据保留。

本 Actor 的 mount/user namespace 探测返回 EPERM，Landlock 系统调用返回 ENOSYS；
原动态 sandbox 的 `setpriv --clear-groups` 启动方式也被 Actor 拒绝。
因此连接成功不能证明共享 Actor 的会话隔离、SDK 票据隔离或完整恢复语义。
当前接入用于显式配置的单账户开发 Actor；不同 cwd 不构成多租户文件系统隔离。
多租户生产支持、独立身份/挂载隔离及长时间断线恢复仍需单独验收。

平台 sandbox 只获得限时的本会话代理票据。代理目前开放节点契约、当前授权任务的查询
和 Studio 创建，创建使用持久提交账本。任意代理 URL、跨集群、其他会话 out_id、凭据端点
和其他写操作会被拒绝。文件通过既有用户 Storage 挂载；上传/签名/下载及需要业务 LLM
凭据的 worker 完整兼容性尚未验收，不应据此宣称支持整个 SDK。
Codex 不注册也不执行 `df_submit_pipeline`、`df_submit_evaluation`：现有 worker 路径会
导出 harness 模型凭据，须先接入独立的业务凭据代理才能开放。Pi 的既有工具保持可用。

原生训练 DSL 的 `PyroMindWandbConfigBuilderNode.wandb_api_key` 必须填写字面引用
`WANDB_API_KEY`，并连接其 `wandb_config` 输出到 SFT 输入。引用来自当前平台账户可见的
节点配置，不使用请求携带的明文或其他账户配置。配置缺失时不发出 Studio 创建请求；
真实值不进入 sandbox、工作流副本或提交账本，平台侧按现有机制执行 W&B 节点。

回退将 `PYROMIND_ECHOMIND_HARNESS_BACKEND` 改为 `pi` 并重启服务。该开关不重标旧会话；
Pi 与 Codex 仍须同时注册，保留各自运行时和持久目录以恢复存量。Pi 数据继续读取原有
`pi/`，共享工具实现通过兼容导出保留旧路径；Codex 状态和业务文件分别使用 `codex/`、
`codex-tools/`。目前 Codex 不声明 fork/workflow rollback，调用方应按 capabilities 展示能力。
真实单会话训练、TaskMonitor 终态恢复与报告已完成；Kafka 推送、生产并发、持续空闲
稳定性与性能尚未验收，扩大灰度前须补齐。

## 核查入口

- [产品隔离规范](../rule.md)、[HarnessAdapter 契约](../pyromind-runtime/pyromind_runtime/ports/harness.py)、[Server 装配](../pyromind-agent-server/pyromind_agent_server/bootstrap.py)、[Profile 定义](../pyromind-agent-server/pyromind_agent_server/profiles.py)
- [EchoMind manager 契约](../pyromind-agent-server/pyromind_agent_server/agent_profiles/echomind_manager.py)、[平台身份刷新](../pyromind-agent-server/pyromind_agent_server/echomind_runtime_access.py)、[SDK 凭据环境现状](../harness-adapter/harness_adapter/pi_adapter/business_tool_host.py)
- [动态 sandbox](../harness-adapter/harness_adapter/pi_adapter/sandbox_runtime.py)、[固定 Actor](../harness-adapter/harness_adapter/pi_adapter/fixed_actor.py)、[Actor 传输](../harness-adapter/harness_adapter/pi_adapter/actor_workspace.py)
- [Codex App Server 官方协议](https://learn.chatgpt.com/docs/app-server)、[Codex 配置](https://learn.chatgpt.com/docs/config-file/config-reference)、[对应参考提交的 exec-server 协议](https://github.com/openai/codex/blob/8630bb3cae/codex-rs/exec-server/README.md)
