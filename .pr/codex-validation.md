# Codex RPC 接入验收

工作区：`echomind-v0-codex/software-agent-sdk`，分支 `feat/echomind_v0_codex`。
实现方案与部署配置见 `docs/codex-rpc-harness-design.md`。

## 边界与兼容

- 开源 CLI 固定为 `0.171.0-alpha.13`，模型固定为 `gpt-6.1-sol`。
- Harness 差异在 `harness-adapter/codex_adapter/`，注册与选型在 Server/Profile。
- 公开 API 模型和前端协议未变。真实 Eval 发现通用计划提交守卫只接受旧工具路径，
  已先说明缺口，再为 `bind_plan_submission` 增加可选 `workflow` 参数；旧调用不变，
  SDK 调用复用已有推理图及模型/数据/LoRA 基模校验。快照投影器另修复后台终态覆盖
  活跃前台轮次的通用竞态；均不包含 Harness 分支。
- Pi 仍注册并保持默认，历史 `pi/` 状态及私有导入兼容路径可读；新配置只影响新会话。
- 动态 sandbox 独占当前会话，远端 exec-server 通过认证终端桥连接；执行进程清除
  capabilities 并启用 no_new_privs。当前 Storage 权限要求 UID 0，隔离边界是平台容器。
- SDK 只持有短期会话票据，服务端检查 owner/Profile/cluster/task/attempt/out_id。
  未知创建结果不重发；回执持久化后重放返回同一回执。
- W&B 使用 `WANDB_API_KEY` 引用，当前账户的配置值仅在服务端最后的创建请求中注入。
  节点元数据清除凭据默认值，编码 JSON 的节点输出也会递归脱敏。

## 真实证据

当前会话 `7cd39acfb127462693fb9d77fa22ff73`，Project
`86df30c7cfed48409bd9dfeafbca4d16`。本测试的计划及重试批准来自自动化验收控制器，
不代表人工 GT 标注复核。

1. 用户提供 `/datasets/hql_test/pcb_avi_recheck_0823_0828_test5`。独立核对原始
   3 条训练与 2 条验证；包含全部 5 条的 normalized 文件未作为独立训练集。
2. 实际 EchoMind 创建接口返回 201，47–52 毫秒；原生 terminal、业务工具与公开消息
   已经过真实 Product Store 投影。
3. Init 任务 1747 成功，2/2 推理及评分完成，分类正确 1/2；样本规模不足以判断质量。
   `create_project` 确认返回 202，切换到 development policy。
4. 普通 sandbox SDK 提交训练 1756，分配单张 H20-3e；在 Arrow 载入混合消息类型时
   失败，未执行优化器更新。修正只在会话副本进行，文本、图片引用及原始数据保持不变。
5. 审核后的 attempt 2 提交为 1760。数据和模型加载通过，W&B 无配置导致训练初始化
   失败；无优化器更新或有效模型产物。前两次失败均保留。
6. 已审核 attempt 3 的最小修正版，仅增加 W&B 引用节点及连接和独立输出目录。
   授权仍为训练 3 条/验证 2 条、1 GPU、1 epoch、batch 1 × grad_accum 3，预计单步。
   任务 1762 已成功，独立读取的 trainer_state 确认 global_step=1、max_steps=1、epoch=1。
   最终 LoRA 适配器 11,839,096 字节、288 个张量，训练 loss=2.5097、验证 loss=2.5756。
7. 独立 Eval 1766 已提交同一份审核图，合并最终 LoRA 后在原 2 条数据上推理与评分。
   此前的两次尝试在创建前失败或被计划守卫拒绝，完整平台列表和本地账本确认未创建。
   任务已成功：2/2 条推理与评分、0 错误、0 复用预测，accuracy=0.5、macro-F1=1/3，
   与 Init 相同。真实 `callback:1766:succeeded` 自动触发核验及独立报告。
8. 训练交付 v6 和评测交付 v11 均为 ready，已通过现有快照 manifest 摘要校验后复制。
   ready 代表报告交付。训练报告本身只有 Pending 提交回执和 final_model 可读证据，
   缺少宿主随后核验的成功日志与 checkpoint，保留“无法确认成功”的结论；评测报告也
   注明无法独立读取 Init 原件等限制。宿主最终验收使用实际平台终态、trainer_state、
   原始预测与评分另行核对；独立报告证据完整性不作为已解决事项。

## 中断与恢复

- 1756 回执落盘后，强制终止本测试的 app-server 进程组；恢复同一 native threadId。
  完整平台列表共核查 392 条，同名训练仅一个 1756，未重复 Init 或 Train。
  平台列表不返回 out_id，平台侧核对使用唯一名称，本地同时检查持久提交回执。
- 完整服务重启后，持久化 Project 续跑队列自动派发 attempt 2。内部续跑通知无显式
  cluster 时沿用当前授权租约；显式外部 cluster 和 SDK 提交范围校验仍保留。
- 1762 回执后再次完整中断服务，145 秒恢复原生线程；396 条平台记录中，三次训练
  各自只有一个 task_id。真实成功终态触发 `callback:1762:succeeded`，继续产物核验与 Eval。
- 最终完整平台列表核查 401 条，三次训练和 Eval 1766 各自唯一；原生线程仍为
  `01a23f12-45c0-7a13-8e81-b8971da4211b`。最终快照 idle，无在途前台轮次。
- 实际平台终态由已有 TaskMonitor 认证查询后送回 Runtime，模型读取真实错误并继续。
  Kafka 元数据连接失败，尚未验证 Kafka 推送链路。
- 历史副本上的原生 `thread/compact/start` 已通过真实网关，收到
  `contextCompaction` 完成事件，原历史文件摘要不变。
- 130,000 字节中文终端输入及文件读回摘要一致；观察到的间歇执行断线原因尚未确定。
  冷启动约 268 秒、首次阶段切换约 423 秒，恢复观察到约 159–252 秒。

## 自动化与构建

- Runtime 最新全量回归通过 1731 项、跳过 7 项（152.33 秒）。计划、SDK、终端、回执
  和防重复边界聚焦测试 88 项通过。
- 鉴权、Profile 和 Pyromind 共存聚焦测试 15 项通过。
- 87 个变更文件 pre-commit 通过，包含 pyright、Ruff 和架构依赖检查。
- `uv build --all-packages` 为全部 5 个 workspace 包生成 wheel 和 sdist。
- Server 全量回归先前为 360 通过、1 跳过、1 失败；失败项
  `test_generate_workflow_skill_uses_progressive_reference_disclosure` 在 HEAD 即存在，
  期望字符串与现有 Skill 文本不符。本实现未修改该 Skill 或放宽测试。

## 放量限制

- 固定 Actor 仍使用 Pi；Codex 暂不声明 fork 或 workflow rollback。
- Codex 禁用 `df_submit_pipeline`、`df_submit_evaluation`，其既有 worker 会导出
  harness 模型凭据，需独立业务凭据代理。普通 Studio SDK 提交路径已接入。
- 尚未证明生产并发、持续空闲稳定性及整个 SDK 面向 agent 的可用性。
- 旧节点缓存的凭据默认值已清除并读回核验；远端当前会话与私有执行目录 347 个文件
  及环境摘要中未发现已配置的模型、平台或 W&B 长期凭据。本次发现修复前的 W&B
  默认值曾进入测试轨迹，结束后脱敏 9 个文件，SQLite 行数和完整性保留。
  本地复扫 19,629 文件无已知凭据匹配；清理无法撤回此前模型上下文，未轮换共享平台凭据。
- 测试驱动已退出，cleanup_requested=true。主 sandbox `sb-bcf0aefecfb5`、遗留
  `sb-bae8ee171d94` 均经平台读取确认 404，无剩余本次记录；前期 9 个测试容器已回收。
  原始数据、原有服务及训练产物保留。

## 本地证据索引

- [最终回执与报告摘要校验](../.agent_tmp/codex-product-83d8df0cec/final-live-audit.json)
- [实际评分结果](../.agent_tmp/codex-product-83d8df0cec/final-artifacts/report.json)
- [训练报告](../.agent_tmp/codex-product-83d8df0cec/final-artifacts/train-delivery-report.json)、
  [评测报告](../.agent_tmp/codex-product-83d8df0cec/final-artifacts/eval-delivery-report.json)
- [真实训练日志](../.agent_tmp/codex-product-83d8df0cec/training-1762-full-log.json)
- [资源回收](../.agent_tmp/codex-product-83d8df0cec/final-resource-cleanup.json)、
  [凭据复扫](../.agent_tmp/codex-product-83d8df0cec/credential-cleanup-final.json)
- [Runtime 全量结果](../.agent_tmp/codex-runtime-final.log)、
  [实现 pre-commit](../.agent_tmp/codex-final-precommit.log)、
  [构建结果](../.agent_tmp/codex-package-build.log)

上述文件位于本 worktree，`.agent_tmp` 不随代码提交，`.pr` 按仓库政策在 PR 批准后清理。

回退时将 `PYROMIND_ECHOMIND_HARNESS_BACKEND=pi` 并重启，只影响新建会话；保留
两个 Adapter、对应二进制及持久目录，以恢复在途和历史会话。
