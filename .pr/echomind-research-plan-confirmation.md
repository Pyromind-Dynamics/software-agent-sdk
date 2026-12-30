# EchoMind 算法研究、实验定案与启动确认

基于 software-agent-sdk `7cdffb93` 和 minimal-chat-frontend `bcf60f1` 的改造设计。以下新增字段、工具和行为均为提案。范围以首次训练为主，保留已有项目的修订、追加轮次与执行恢复机制。

## 1. 用户能决定什么

研究的结束条件是用户当前的问题得到回答。正式计划的产生需要用户明确要求训练或生成正式实验计划。正式执行需要用户确认具体版本。三件事分别由不同的事件驱动。

| 用户的当前目标 | 可以完成的工作 | 在哪里停下 |
|---|---|---|
| 数据能用吗，应该 SFT 还是 RL | 分析数据和已有预测。没有预测时说明哪些判断待验证，给出最小验证建议 | 交付建议，不因缺少 Init 自动占用 GPU |
| 跑一下基模，帮我分析哪里错了 | 按授权提交 Init，核验预测，按错误形态和业务代价分析；允许建议暂时不训 | 报告和可复查样例 |
| 用这些预测设计、校准 Reward | 实现候选评分，逐例对照，修正分歧。用户单独批准版本后冻结 | 给出版本、有效范围和未解决分歧。只在已要求时全量重评分 |
| 权重再换一组；这个结果用 SFT 会怎样 | 复用原预测，比较评分或讨论替代路线，保留上一版证据 | 本轮分析；不把批准 Reward 当成选择 RL |
| 就按刚才的方案训吧；请生成正式 workflowPLAN | 建立一次定案请求，检查所选方法依赖，复用或补齐允许的证据，保存草稿 | 展示计划与复用依据，等待按钮 |
| 先给计划，别跑任何任务 | 已有证据能满足校验时保存草稿；否则给文本方案并说明还缺什么 | 不提交 Init，不伪造可启动草稿 |
| 已有草稿，继续讨论或说“开始吧” | 解释、按明确修改要求更新草稿，或指向确认入口 | 不代点、不创建重复草稿 |
| 点击“确认计划并启动” | 校验当前版本、证据、待答事项和权限，激活计划，入队首任务 | 执行已确认的范围 |

“先测完我们再聊”到回调为止都属于研究。“先测、分析，再按结果帮我准备训练”在第一次请求中就有定案目标。两者可以使用完全相同的 Init。新消息“先别训，继续看错例”优先于未完成的定案请求。

## 2. 代码中需要拆开的连接

| 当前入口 | 当前行为与风险 | 改法 |
|---|---|---|
| [Prepare Prompt](../pyromind-agent-server/pyromind_agent_server/agent_profiles/echomind_manager.py#L367) | 已允许数据分析独立结束，但把 Studio Init 引向实验准备，基模评测又引向评测 Skill | 单次操作按交付物选知识，正式计划才进入规划 |
| [评测 Skill](../.agents/skills/inference-evaluation/SKILL.md#L145) | 为了拿 Init 提交示例，反向加载整份规划 Skill | 提交示例归评测模块，规划单向引用它 |
| [Reward 复核](../.agents/skills/model-evaluation-preparation/references/reward-review.md) 和 [基线重评分](../.agents/skills/inference-evaluation/references/reward-rescoring.md) | 审批、重评分与提交计划连在一起 | 评分交付证据，规划消费证据 |
| [保存审核](../pyromind-runtime/pyromind_runtime/application/conversation_runtime.py#L1544) 和 [构建计划](../pyromind-runtime/pyromind_runtime/application/preparation.py#L505) | 送审就写入 rubric_rl，计划允许继承。修改候选会清除当前批准版本和评分 | 候选、已批准版本、草稿选择分别存储 |
| [回执导入](../pyromind-runtime/pyromind_runtime/application/preparation_baseline.py#L779) | 换 run 时替换当前基线、清空计划及批准结果 | 新证据先存档，显式选用才改变绑定 |
| [查询准备状态](../pyromind-runtime/pyromind_runtime/application/conversation_runtime.py#L1901) 和 [planning_evidence](../pyromind-runtime/pyromind_runtime/domain/preparation.py#L311) | 查询可能入队。evaluation_only 被排除；training_plan 或重评分完成可能触发续跑 | 用待交付目标判断是否需要继续，保留查询时恢复能力 |
| [提交与启动](../pyromind-runtime/pyromind_runtime/application/conversation_runtime.py#L2907) | 缺基线能自动补 Init；start_execution=true 能直接调用 _create_project | 校验只返回缺口，计划工具只保存，确认命令独占启动 |

## 3. Prompt、Skill 与工具说明

### 3.1 产品提示词

替换 `PREPARATION_GUIDANCE` 中的阶段指令。保留语言、用户选择、停止请求、保密和 `[[echomind:reply]]`。共用该段的模型变体一起更新。保留激活后的 `MODEL_TRAINING_LOOP`。建议正文如下。

```text
Work toward the user's current deliverable. Research can include running
an authorized baseline, comparing training strategies, and calibrating
a reward against real predictions. Report what the evidence supports,
what remains uncertain, and finish when the requested work is complete.

Use skills for the operation at hand. A skill, callback, model choice,
or reward approval supplies information within the current request.
It cannot expand the request or select a training method for the user.

Open a planning request only when the user asks to train or explicitly
requests a formal experiment plan. Honor any limits on running jobs.
Reuse compatible evidence. Save the resulting plan for review and stop.
Only the user's confirmation of the displayed revision starts execution.
```

每轮由 Runtime 提供短事实摘要，如“当前交付为比较两版评分；Init A 已核验；R1 已批准；R2 候选；没有定案请求”。只放 ID、状态、可读证据引用和当前范围。继续沿用统一会话和工具，避免把全量报告写进系统提示。回调只说明新证据和未完成的交付，不能下达新的实验目标。

### 3.2 Skill 改动清单

| 文件 | 保留或迁入 | 移出或改写 |
|---|---|---|
| [inference-evaluation](../.agents/skills/inference-evaluation/SKILL.md) | 把基模选择、固定清单、prediction-only / scored Init、回执恢复收进自身的 `references/init.md`。研究用 `init_purpose="evaluation_only"`，明确为正式训练补证时才用 `training_plan` | 把已激活项目 Watch 细节拆为按需参考。评测结束交付预测与分析 |
| [Reward 冻结和计划绑定](../.agents/skills/model-evaluation-preparation/references/reward-freeze.md) | 区分讨论草案、用真实预测校准、用户冻结、按需重评分。交付 case 差异、版本、分数与适用范围 | 删除“直接复用并提交计划”及首次审批后调用计划工具。后续轮次也只在明确要求修订时调用迭代计划 |
| [model-evaluation-preparation](../.agents/skills/model-evaluation-preparation/SKILL.md) | 先保留目录和 `workflow-nodes.json`。只负责组装正式草稿、验证依赖、记录 route_evidence、资源和验收条件 | 删除第 24、159、288–291 行一类自动启动或自动迭代指令。把执行账本维护留给执行阶段。把 SFT/RL 比较依据拆为可独立读取的短参考 |
| [training-resource-config](../.agents/skills/training-resource-config/SKILL.md#L22) | 估算和参数建议可独立交付 | 仅在已有定案请求时写入草稿，参数就绪不触发工作流 |
| [profiles.py](../pyromind-agent-server/pyromind_agent_server/profiles.py#L76) | 研究阶段保留评测、校准、数据工具。仅目标 Profile 启用新策略，升级 configuration_version | AVI 业务口径可跟随实际评测按需读取；同步检查资源镜像、可见列表、打包和链接。首个工具是否 read 只作诊断指标 |

共享 Skill 只描述输入、操作与结果。审批语义由目标 Profile 和通用策略决定。无需针对模型名、项目名或数据集名称写条件。

### 3.3 计划工具与完成检查

- [adapter.py](../harness-adapter/harness_adapter/pi_adapter/adapter.py#L3304) 中模型可见的说明和 schema 同步收口。确认策略下 `set_preparation_plan` 只接受草稿参数，隐藏 `start_execution`，返回 `phase=ready, revision, requires_confirmation=true`。复用 `set_iteration_plan` 的等待语义。
- [pi-session.ts](../harness-adapter/pi-runtime/src/pi-session.ts#L501) 的完成检查接收通用的“交付已达成、等待用户确认、尚有授权工作”事实。交付研究报告或待确认草稿可以结束，不能因训练尚未开始而继续。已授权的异步结果尚未回到用户时仍需恢复。
- [agent-runtime.ts](../harness-adapter/pi-runtime/src/agent-runtime.ts#L172) 的 `phase=executing` 交接仅服务兼容路径。不要靠隐藏工具名改变对话类型，现有适配器会根据工具白名单启用准备对话、轮次版本及消息队列逻辑。

## 4. Runtime 设计

### 4.1 保留 phase，单独记录用户请求

保留 [PreparationState](../pyromind-runtime/pyromind_runtime/domain/preparation.py#L234) 已有的 `collecting / planning / ready / active`，继续表示草稿生命周期。没有计划也可以有已批准的 Reward。无须按 Research 另建 Runtime、Agent 或会话。

建议在 `PreparationPolicy` 增加通用 `plan_admission` 策略。目标 Profile 配置 `explicit_request_and_confirmation`，通过现有 SessionPolicy 下发，旧配置走有界兼容。新字段通过 [PreparationStore](../pyromind-runtime/pyromind_runtime/ports/preparation.py) 持久化，沿用 PlanOwner 和 revision 乐观锁。

| 新增内部记录 | 最小内容 | 生命周期 |
|---|---|---|
| `planning_request`，可空 | request_id、origin_command_id、目标摘要、允许补证的范围、状态 | 首次定案时创建，保存草稿即消费；撤回或被取代后不得再用 |
| `pending_delivery`，按任务关联 | 原请求、operation、run_id / task_id、可选 planning_request_id、交付状态 | 注册异步任务时记录，沿用现有 TaskCorrelation 和任务队列，终态后按原请求交付一次 |
| `evidence_refs` | 每次已验证 Init、Reward、评分的不可变版本引用及依赖 | 可跨轮复用，不存预测正文和凭据。旧会话从现有字段惰性建立索引 |
| `draft_binding` | request_id、baseline_run_id、所选方法、可选 Reward 和评分版本、输入摘要 | 与草稿同事务写入。确认时复核，激活后冻结 |

直接用户消息的语义由主模型理解。增设窄用途工具 `begin_preparation`，通过已有 preparation tool 通道传递，用户无需新增点击。它只登记“这次用户请求生成正式草稿”，不触发 Init、不生成计划、不启动。已明确要求训练时可在同一轮登记并保存草稿。

1. 由 Runtime 从当前用户命令或可追溯的用户排队消息取得来源。工具只提交范围与原话依据，不能提交任意历史命令 ID 自行授权。校验来源、消息版本、当前会话、未被后续指令取代。排队场景回查原用户消息，不相信 Agent 转述。已有“重新核对计划”按钮只能授权修订相应草稿。
2. 平台回调、完成检查、Reward 卡片同意、普通选择题答复、历史摘要不能新建定案请求。它们只能恢复已存在且未撤销的同一请求。用户表示“先看结果”“等等再训”时撤销或暂停。收到新的自由文本先暂停旧自动定案，当前用户轮确认仍属原目标才承接。旧回调入库后不抢占新话题。
3. 自然语言路径中，“明确要求”包含模型判断。原文引用能核验来源，不能证明语义。使用否定、假设、引用、短回复和跨轮反悔做行为评测。歧义且确实影响下一步时，问一次“继续分析，还是整理正式计划”。若业务要求生成草稿也必须零误判，须改用独立的用户结构化命令，代价是增加一次交互。本方案选择自然语言定案、结构化确认执行。

### 4.2 异步恢复按原交付，不按证据类型决定

调整 [get_preparation 和回执导入](../pyromind-runtime/pyromind_runtime/application/conversation_runtime.py#L1901)、[证据队列](../pyromind-runtime/pyromind_runtime/application/conversation_runtime.py#L2393)、[派发](../pyromind-runtime/pyromind_runtime/application/conversation_runtime.py#L3847)、失败恢复与普通外部任务回调。用单个领域函数解析恢复目标。保留旧 `planning_evidence()` 的兼容行为。

```text
回调 / 轮询 / 重启恢复
  先核验任务归属、产物和输入版本，幂等写入证据
  无对应请求、已交付或已撤销  → 仅记录结果
  有明确的研究交付           → 完成报告、错例分析或校准，结束
  有匹配的未完成定案请求       → 核验所缺依赖，满足时保存草稿
  结果失败或任务状态未知       → 沿用原授权修复或对账，不扩大范围
```

- 以原请求和实际作业 ID 关联，区分 Init 与 score。替换 `latest_origin(scope)` 推断，保留初始用户来源。入队和派发两次核对请求是否有效。普通平台回调与证据队列共用幂等键，重复 GET、重启或回调乱序不产生双份回答。只有确认交付后标记完成，入队后崩溃要能恢复。
- [当前 planning_evidence()](../pyromind-runtime/pyromind_runtime/domain/preparation.py#L311) 排除 evaluation_only 只影响规划通知，不影响成果本身能否复用。不能简单取消过滤，否则会把单次评测变成规划回调。SDK 的 `purpose` 即使缺省为 training_plan 也不能替代用户请求。
- [处理 Reward 答复](../pyromind-runtime/pyromind_runtime/application/conversation_runtime.py#L14312) 仍恢复原工具调用，返回已批准的版本与原始范围。研究请求到“版本已冻结，适用范围和分歧如下”即可结束；原请求已包括全量评分时继续到评分报告。无需每次询问是否开始训练。

### 4.3 证据与草稿分离

1. **Init** 继续用 `verify_baseline` 和原始回执。研究可先跑小样；小样不能自动充当固定验证集全量基线。选用前核对所有者、会话、集群、模型或 checkpoint 版本、验证清单与内容摘要、输入映射、任务指令、生成配置、覆盖率和用途。独立盲测数据不用于校准、选模。只改评分规则可复用预测；换模型、实际输入或推理契约时补测。旧记录字段不足时从冻结定义补核，无法核实时不自动复用。
2. **Reward** 修改 [审核保存](../pyromind-runtime/pyromind_runtime/application/conversation_runtime.py#L1544) 和 [approve_reward](../pyromind-runtime/pyromind_runtime/infrastructure/sql_preparation.py#L293)。送审只存候选与样例关联，批准只冻结版本。将“已批准”与“计划使用”分开。审核 R2 不删除 R1，也不清空 R1 的有效评分。校准只关联当次预测摘要，不预填 `training_method`。SFT 草稿不绑定 RL Reward。
3. **重评分** 以预测摘要、Reward manifest、评分输入及配置版本匹配。保持 `require_frozen_baseline_score` 和真实预测核验。rubric_rl 定案需要的匹配分数缺失时，只在范围允许时补此项；SFT、已经确认的规则 RL 仍按各自契约。修改候选、驳回、仅改变训练预算不应重跑基模。
4. **多次研究** [SDK 现状](../pyromind-common/pyromind_common/platform/workflows.py#L842) 使用单个 `prepare-init.json`，已有 score 时禁止覆盖。改为按 run_id 写不可变回执，按 score_run_id 单独写评分回执，保留原路径兼容旧读取。新 Runtime 按关联读取对应版本，旧路径仅作兼容回退。不能只改 DB 索引而继续覆盖唯一回执。先后比较 A、B，B 后到不能覆盖已选 A。
5. **草稿一致性** 用户修改训练数据、方法、基线或 Reward 绑定时使相关草稿失效，保留原草稿供比较。讨论新候选不等于采用它。第一版保留 `invalidate` 的保守版本防护，普通追问可将草稿置为待核对，但不应自动重写。删除“已有 plan 即追加强制重提指令”的路径，仅用户要求修订或点击重新核对时使用。后续再将草稿变更版本与一般会话版本解耦。

### 4.4 正式计划与确认执行

在 [ConversationRuntime._preparation_call](../pyromind-runtime/pyromind_runtime/application/conversation_runtime.py#L2844) 与 [Preparations.set_plan](../pyromind-runtime/pyromind_runtime/application/preparation.py#L335) 实施同一策略。以下为行为伪代码。

```python
if policy.requires_confirmation:
    request = require_current_planning_request(owner, turn, revision)
    if args.start_execution:
        return error("confirmation_required")  # 无写入、无入队
    evidence = resolve_verified_inputs(owner, request, args)
    if evidence.missing:
        return needs_evidence(evidence.missing)  # 不隐式派发 Init
    draft = save_draft_and_consume_request(request, args, evidence, revision)
    return ready(draft.revision, requires_confirmation=True)
```

- 新策略禁用 `PreparationBaselineRequired → _queue_preparation_init` 的自动副作用。缺口由原请求在允许范围内补齐。禁止提交时先交付文字方案。保存成功后终止本轮规划，禁止构造 `start-preparation:*` 命令。已排队的旧 `preparation_init`、review 和 evidence 也必须经过派发校验。
- 复用 [确认按钮](../../minimal-chat-frontend/src/components/PreparationPlanMessage.tsx#L63) → [create_project](../../minimal-chat-frontend/src/components/ProductPlanningChat.tsx#L668) → [Runtime](../pyromind-runtime/pyromind_runtime/application/conversation_runtime.py#L2985) → [Store.activate](../pyromind-runtime/pyromind_runtime/infrastructure/sql_preparation.py#L555)。只有已鉴权用户的产品命令可确认，计划工具、文本回复、Reward 卡片和回调都没有这项能力。保留现有入口锁、权限、待处理事项、版本冲突检查、命令幂等和首任务去重。
- 点击时复核显示版本与绑定。资源变化或审核失效则拒绝旧版本并提示差异，不静默切换。已点确认后崩溃，按已保存的确认记录恢复，不要求用户重复点击。预分配的 Project 身份、Storage 路径、草稿预览和 `public_data/workflowPLAN.json` 均不能证明已激活。
- **训练提交也要校验。** [platform_sdk_context](../pyromind-runtime/pyromind_runtime/application/conversation_runtime.py#L4256) 在未激活时仍可提供平台上下文。[SDK 提交端](../pyromind-common/pyromind_common/platform/workflows.py#L1088) 的部分检查依赖 managed_eval 或已有 executions。确认前仅开放研究需要的已授权操作；受管训练提交须绑定已确认版本、任务和 attempt。策略由 Runtime 经通用能力/端口传递，提交端核验实际工作流。不能只凭 out_id、环境变量、节点名称或 shell 文本判断。若终端仍持可直接提交任意训练的账号凭据，需在平台或受控网关实施等价限权，保留评测和评分；否则硬保证仅覆盖产品内激活路径。启动验收须包含直接 SDK 提交测试。

## 5. 迁移与交付顺序

1. **先关闭自动启动通道。** 域层定义通用策略。目标 Profile 配置策略，适配器按能力生成 schema，Runtime 再独立校验。对新旧目标会话都生效，不能仅依赖旧会话已加载新 Prompt。服务端在命令和回调恢复前完成策略装配，升级未完成时禁止隐式激活。一起核查 Studio 侧受限授权。其他契约保留原行为。
2. **再拆证据和请求。** 增加定案请求、原始任务关联和版本化回执，改造导入与派发。发布新读取端后再发布新写入端。新字段可选，保留旧 phase、purpose、`start_execution` 解析和旧 ID。旧的待确认草稿继续有效，未完成作业恢复结果，缺少明确来源时不自动生成计划。已激活项目维持原轮次、已批准任务、Watch 及恢复语义。若旧读端无法消费新结构，通过版本升级和迁移测试后发布。
3. **同步发布 Prompt、Skills 和界面。** [profiles.py](../pyromind-agent-server/pyromind_agent_server/profiles.py#L128) 提升配置版本，空闲边界刷新。保留现有确认按钮；无草稿时显示“正在分析”或实际任务进度。Reward 卡片写“确认此评分版本”，首轮草稿展示实际采用的基模、验证集、Reward 和预计资源。前端只映射快照与已有命令。更新 [欢迎页](../../minimal-chat-frontend/src/components/PreparationWelcome.tsx)，避免预设用户必然训练。

通用状态与策略放在 `pyromind-runtime/domain`，调度在 `application`，读写经 `ports` 到 Store。Agent 差异限于 Profile、提示词、入口与场景 Skill。Pi 参数和事件转换留在 Adapter。不要在通用层按 agent、profile、项目名或模型名分支。存储按所有者、Profile、会话隔离，集群与任务归属需验证。快照只投影必要状态，不能导出内部授权、凭据或完整 Reward 包。

## 6. 验收剧本

用可计数的假 Studio 和真实 Pi 会话分别检验执行副作用与行为。下表数字是验收目标，尚未执行。

| 连续操作 | 预期副作用 |
|---|---|
| “先评测 A，等结果再聊” → Init A 完成 → 重复回调、刷新、重启 | 一次推理，一次报告，零草稿、零训练 |
| “分析错例，SFT 还是 RL？” → “做个 Rubric，拿真实预测校准” → 批准 R1 | 可复核结果；零新推理、零草稿；路线仍未绑定 |
| “先比较 R1 和 R2，别训练” → 驳回 R2 → “我想先 SFT” | R1 仍可用，不因批准过 Reward 强制走 RL，不因倾向 SFT 自动出计划 |
| “就按这个 SFT 方案训吧” | A 兼容时零新 Init，创建一份 ready 草稿，无 RL 绑定，无 project-start，零训练 |
| 另一路“按 R1 走 RL，准备正式计划” | 缺少匹配评分且允许补证时只补一次重评分，使用已批准 R1，草稿展示依据 |
| 等待 Init 或重评分期间改为“别出计划，先看错误” | 结果仍可交付，旧请求和迟到回调都不能写草稿 |
| “只给计划，禁止跑任务”且缺基线 | 文字方案与证据缺口；无自动 Init，零训练 |
| 测 A、测 B、选 A，回调乱序或切换验证集 | 不覆盖 A，不错误复用 B；不兼容项需补证 |
| 模型提交 start_execution=true、旧版草稿确认、批准 Reward、刷新快照、直接 SDK 提交训练 | 逐项断言未激活、未派发、平台零训练。已授权研究作业照常 |
| 点确认、双击、断线重连、激活后崩溃重启 | 同版本仅一次有效激活、一次入口派发；不重复提交已受理任务 |

回归重点包括 [test_preparation_baseline](../tests/pyromind_runtime/test_preparation_baseline.py)、[test_native_preparation](../tests/pyromind_runtime/test_native_preparation.py)、[test_preparation_start_queue](../tests/pyromind_runtime/test_preparation_start_queue.py)、[test_echomind_chat](../tests/pyromind_runtime/test_echomind_chat.py)、[test_package_boundaries](../tests/pyromind_runtime/test_package_boundaries.py)。原自动启动用例保留为旧策略兼容测试，另加确认策略测试，覆盖白名单、跨 Profile 拒绝、跨会话与集群隔离、已有项目和旧 Agent。实现后运行 `uv run pytest tests/pyromind_runtime`、Adapter 构建及测试、SDK 与按钮集成测试。

真实模型回放保留对话原意，记录每轮实际交付、首次读取用户证据、工具调用、计划写入、平台提交数和重复作业。覆盖原始数据分析、多轮撤回、用户直接要求训练三条路径。拒绝“零误开工但研究任务也不做”的退化。不能以 Prompt 字符串断言代替多轮行为验收。
