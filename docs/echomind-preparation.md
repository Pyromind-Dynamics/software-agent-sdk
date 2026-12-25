# EchoMind 准备、Project 与原生委派

## 准备阶段

主 Agent 调研数据、分析基模预测和指标，并与用户讨论技术方案。它通过 `platform_agent`
委派平台操作。准备训练计划时，委派中的 `draft` 传递目标范围、方法、分析和证据 ID。
平台 Agent 将这些决策落实为工作流。主 Agent 无需填写工作流结构。

平台 Agent 用 `set_preparation_plan` 一次提交完整的 `plan` 和顶层 `entry_task_id`。
节点类型来自 `workflow-nodes.json`，任务输入引用资源或上游任务的输出，边连接阶段 ID。
Runtime 校验修订号、依赖、基模证据和审批要求。训练方案需要包含有效的 Train 和 Eval 任务，
独立的数据交付可以只包含数据任务。`plan_validate` 仅做静态检查。

校验失败不保存新版本。启用 focused 模式后，部分错误会附带一次性的 `repair_id`，
仅在原会话、原命令或回调及同一修订号内有效。重试可只传修改过的计划部分，
列表整体替换，顶层参数需要重新提供。其余情况重新提交完整计划。

提交成功后进入 `ready` 并发出 `preparation.changed`。只有用户在前端确认后才创建项目。
再次委派编制计划时，平台 Agent 可读取上次保存的计划。Runtime 不再读写旧版
`working_draft` 列，保留历史迁移供现有数据库升级。

### 2026-11-30 · 准备阶段误读执行技能

会话 `dd28134c6deb4bf4a19590cfefee64a3` 在创建项目之前阅读了[通用 SDK 操作指南](../knowledge/sdk/agent-operations.mdx)，随后沿「准备模型评测」的链接读取评测执行技能，被工具拒绝。其他会话也出现过同类错误。准备阶段只开放实验准备和评分规则两项技能，拒绝符合当时的权限配置。[Langfuse 执行轨迹](https://lanfuse-cn-aliyun.pyromind-asia.cn/project/cmw0ftaxy00fie734q269wngc/traces/627dde3fb6b8b23c72836c1fa22c6512)

指南和准备阶段指令已明确只读取当前可用的技能。当前版本支持在准备阶段先跑 Init。准备阶段的基座评测按准备 Skill 的 Init 流程执行，训练在项目启动后执行。

## Project 创建

用户提交 create_project(command_id, expected_preparation_revision)。
SQL Store 在单个事务中保存 Project 和用户接受的准备快照。重复创建返回同一 Project。
事务失败整体回滚，创建后的工具策略在空闲边界激活。
Runtime 通过幂等 Project 通知把接受的计划和入口任务交给 Manager。
已确认业务信息放在计划约束及任务描述中，不复制另一份事实。
Manager 用普通 write 创建 public_data/workflowPLAN.json，再委派入口任务。

Project 创建保存计划，原生插件保存子 Agent 的会话和运行记录。
旧 SQL TaskRun、角色租约、持久执行队列、报告队列和实验协调工具已经移除。

## 执行与交付

Manager 使用原生 subagent 启动角色，并使用 status、steer、resume、stop 跟进。
原生 run ID 和子会话关系由 Adapter 处理。同一子会话的恢复轮次在阶段视图归为一次
执行，各轮消息和工具轨迹完整保留。独立启动的子会话单独显示。

子 Agent 保留各自专业工具与 Skill，完成探查、平台操作和报告。
Manager 先读已有报告，根据证据决定业务完成、补充分析或下一步。
证据不足时继续原子会话，并复用已有平台任务和产物。
workflowPLAN 由 Manager 通过文件工具维护业务判断。
原生轮次结束、报告交付和平台任务终态分别记录，业务完成由 Manager 判断。

Runtime 保留平台授权、确认、提交账本、回调关联、取消和通知恢复。
相同会话中，同一路径和冻结内容的重复工作流提交复用已有回执，涵盖新开子会话。
提交结果不确定时保留回执供核对。子 Agent 的原生停止与远端平台取消分别处理。
子 Agent 通过平台停止工具确认远端取消结果。

Adapter 校验报告归属，使用既有文件写入通道交付报告。
前端消费通用 snapshot 和事件，维持阶段工作台与 Manager 对话的现有展示。

## 隔离与验证

准备记录、会话、文件、事件和平台关联按 user/profile/conversation 隔离。
请求凭据仅在当前授权上下文使用。Harness 专属 RPC、运行记录和恢复关系留在 Adapter。
数据库迁移历史用于已有安装的 schema 升级，当前运行只使用 Project 和准备记录。

运行 uv run pytest tests/pyromind_runtime、Pi Runtime npm test，
以及前端 npm test 和 npm run build。覆盖准备门槛、幂等创建、跨 Profile 拒绝、
原生四角色委派、续跑归并、报告交付、重复提交、回调和重启恢复。
平台替身验证应用链路，真实平台任务另行验收。
