# Tool 到 SDK 的 Skill 迁移审查

确实存在过度展开。最突出的问题是：原子操作重复实现 SDK 已有能力；原 Tool 内部的准备和状态管理被拆成模型必须手动执行的步骤；通用 SDK 参考混入了 Project、SFT 和具体场景流程。精简应保持原业务语义，用短 SDK 调用替换入口，把确定性细节留在已有 helper 或 Runtime。

这份审查生成于 2026 年 12 月 2 日，保留当时的结论和提交基线。

## 提交基线

| 版本 | 提交 | 用途 |
| --- | --- | --- |
| Tool 基线 | `2cc27b62870405682836b334726e92c91b7b252d` | 2026 年 11 月 26 日 11:46，主要迁移提交的第一父提交 |
| SDK 迁移 | `996346704f299bb4044c0b8c737d7202acecb887` | 2026 年 11 月 26 日 11:58，Integrate SDK execution, Actor sandboxes and the project flywheel |
| 审查 HEAD | `c218c8fdea621c1d6b1f49d1ea0ecef9391eb73b` | 2026 年 12 月 2 日，当前分支 feat/echomind_v0 |

时间均为 Asia/Shanghai。这里只把 `2cc27b62 → 99634670` 算作主要迁移；`99634670 → HEAD` 另存为后续变化。主要迁移的 skill 范围为 42 个文件、增加 2564 行、删除 381 行，涉及 10 个 skill。当前共有 15 个目录式 SKILL.md 和 4 个顶层 Markdown skill，共 19 个。

这 2564 行不能全算成 SDK 膨胀：其中新增 `pcb_dataset_inputs.py` 552 行、`verify_training_splits.py` 390 行，共 942 行是业务准备能力。另外新增 9 份 SDK 和挂载目录参考，共 786 行。新增行数说明审查规模，不等于多余代码数量。

`99634670` 还改动大量 Runtime、Adapter、Project 与服务端代码，不能为了恢复 skill 用法直接 revert 整个提交。只恢复旧 skill 同样不构成可运行回退，因为当前 SDK 模式会移除对应 Tool；真正切回还涉及部署开关和工具注入，需另行实施。

Git 历史保留原始材料。可按上述提交范围复核对应的 `.agents/skills` 差异。

## 明确可以收敛的内容

### 沙箱命令的手写流式循环

`sandbox/references/sdk-commands.md:14` 开始手工分发 stdout/stderr、转换 bytes、flush、记录 exit 和检查完成，普通命令也默认走这一段。

本地安装的 SDK 0.1.17 在 `client/sandbox.py:450` 已提供 `exec_command()`，内部调用 stream 并聚合 stdout、stderr 和退出码。对于其支持的普通短命令，直接调用即可：

```python
with PyroMindAPIClient(max_retries=0) as client:
    result = client.sandboxes.exec_command(sandbox_id, ["bash", "-lc", command], cwd=cwd, timeout=60)
print(result.model_dump_json())
```

这个示例假定已导入 PyroMindAPIClient 且参数已给定，不是新增 API。需要即时流式输出或超过同步接口 600 秒上限时，再用 stream。OS 模式现有代理限制仍适用，保留 sandbox_terminal 的分支有实际依据，不能直接删掉。

### 写文件后的默认整份读回

`sandbox/references/sdk-file-write.md:15` 写入后，紧接着 `read_file` 下载完整文件并逐字节比较。旧 Tool 的 `write_sandbox_file` 通过终端写入并核对大小，没有额外调用文件读取 API 下载全文。

这是确实新增的远端读操作。一般写入使用 SDK 回执即可，完整性核验由实际任务要求决定：

```python
with PyroMindAPIClient(max_retries=0) as client:
    receipt = client.sandboxes.write_file(sandbox_id, path, content.encode("utf-8"))
print(receipt)
```

SDK 本身已实现分片、完成及失败清理；其 write_file 文档也明确自动创建父目录。skill 无需把这些实现展开给模型，也不应将创建目录当作每次写入的额外步骤。

### 删除沙箱前新增的状态轮询

`sandbox/references/sdk-lifecycle.md:61` 先查询，运行中先 pause，再每秒查询直到 paused/stopped，最多 60 秒，最后 delete。

旧 Tool 是先 delete，仅在平台拒绝删除运行实例时 pause 后再 delete。pause 兼容逻辑原来就有；前置 get、循环 get 和期限管理是迁移新增的。是否需要等待应由平台删除接口语义决定，不宜让每次调用都复制一段状态机。创建时等待 running 则是旧 Tool 原有行为，不能同样算成多余轮询。

### 停止任务示例承担完整解析器

`data-processing/references/sdk-stop-task.md` 共 80 行，正常示例传入 task_id，却同时内联 run_id、output_dir 解析、路径归一化、歧义检查、批量循环和结果裁剪。

run_id/output_dir 查找能力在旧 Tool 中已经存在，保留兼容语义是合理的；不合理的是让模型每次复制这份解析器。已有真实 task_id 时可直接：

```python
with PyroMindAPIClient(max_retries=0) as client:
    result = client.studio.stop(task_id)
print(result.model_dump_json())
```

“受理停止不等于确认停止”保留一句即可；需要按 run 或多片停止时，通过已有确定性关联能力解析，不能删除原有能力后让用户手填所有 ID。

### 通用提交参考混入业务流程

`workflow-execution/references/sdk-execution.md` 从迁移时 352 行增长到 HEAD 的 411 行。当前第 105 行起的 Pipeline 示例包含 SFT 导出与标签来源；第 268 行起包含 Project 状态；第 324 行起包含代码版本登记、配方及业务验收。

这些内容不是 `submit_workflow → SDK create` 的必要替换步骤。通用执行参考应只保留校验图、一次提交、关联回执和回调。SFT、Dataset 固化与特定 Agent 的 Project 规则归场景 skill 和目标 Profile；状态编排与恢复归 Runtime。共享 skill 出现 EchoMind 专属规则，也与仓库的双 Agent 隔离规范不符。

### 同一基础契约在多个 skill 重复

stage_evaluation → validate_workflow_dsl → 读取 validated_workflow_path → submit_workflow 的准备和提交链，在 inference-evaluation 主文档、command-node-pipeline、saved-predictions、review-tasks、frozen-reward-evaluation 和 sdk-execution 中反复解释。认证差异、artifact_unavailable、max_retries=0、不要重投也反复出现。

保留一处共享调用契约，各场景只保留业务入参和真正的差异。重复段落增加上下文和漂移风险，不会增加业务能力。

## 必须保留的原业务语义

“一两行工具调用”不代表原 Tool 内部只有一次 HTTP。旧实现已经承担脚本和运行时冻结、资源校验、测试模式、调试次数、分片、预测复用和任务关联。

| 原语义 | 旧版证据 | 精简后的归属 |
| --- | --- | --- |
| 创建后等 running、默认资源与镜像 | tool-baseline/sandbox/SKILL.md 与旧 SandboxCreateExecutor | SDK 已有 wait 方法及默认上下文；skill 只写调用与超时结果 |
| 二进制编码和大输出截断 | 旧 SandboxReadFileExecutor | 保留输出契约，可用短说明或确定性展示函数 |
| 运行实例 pause 后才能删除 | 旧 SandboxDeleteExecutor | 保留兼容行为；是否等待由底层确定性实现负责 |
| 任务与节点状态、选定节点日志 | 旧 inspect_workflow_task | 保留现有 inspection helper；不能只用 get_task 丢失节点状态 |
| 工作流服务端校验和关联 ID | 旧 submit_workflow_task 的资源校验和 correlation.to_out_id | 校验边界和 Runtime；SDK 提交只传有效图及已有上下文 |
| 固定 test mode、每轮 10 次调试 | 旧 workflow_debug 的 DEFAULT_MAX_ATTEMPTS 与计数 | 现有 debug helper 和 Runtime；避免模型读写锁与计数文件 |
| 评测准备、原预测复用、独立测试约束 | 旧 inference-evaluation 及 CPU 提交实现 | 现有 evaluation helper；不要求模型重新手工拼工作流 |
| EDP 模板预检、runner/profile 冻结、多片与续跑 | 旧 EDP Tool 和 environment-processing playbook | 现有 preparation/environment helper；业务参数保持原状 |
| 稳定报告与人工复核入口 | 旧 inference-evaluation 的报告契约 | 产品登记保持原语义；本地读文件不能代替报告登记 |

尤其是当前含 runtime 环境声明的图，原生 studio.create 不会解析占位符，必须使用已有普通 submit_workflow helper 或等价确定性绑定能力。为追求五行而绕过这些行为会改变业务契约。真正可以做到的是让模型看到几行调用，确定性准备细节继续封装。

## 逐个 Tool 的替换判断

下表区分原生 SDK、已有 Python helper 和直接挂载操作。helper 是普通 Python 函数，不是原生 pyromind-sdk API。

| 旧 Tool | 当前替换路径 | 判断 |
| --- | --- | --- |
| sandbox_create | sandboxes.create + wait_for_sandbox_status | 参数模型及等待是必要语义；避免重复环境说明 |
| sandbox_delete | get_sandbox + pause + 轮询 + delete | 新增前置查询和轮询，可下沉；保留旧 pause 兼容 |
| sandbox_read_file | sandboxes.read_file + 编码和截断 | API 是平替，编码截断原有；40 行说明可压缩 |
| sandbox_write_file | sandboxes.write_file + read_file 全文对比 | 读回是额外操作，默认可移除 |
| sandbox_delete_file | sandboxes.delete_file | 直接平替；27 行说明可压缩 |
| sandbox_terminal | 默认手写 exec_command_stream；OS 保留 Tool | 普通短命令已有 exec_command，手写循环可省 |
| df_stop_task | studio.stop + 内联关联解析 | task_id 路径可三行；兼容解析留在已有确定性能力 |
| inspect_workflow_task | platform.inspection.inspect_workflow_task | 已有短 helper 调用合理；SDK 节点状态模型缺口是真问题 |
| df_check_progress | platform.progress.read_progress | 已有短 helper 合理；挂载读取不是 SDK 请求，报告登记另属产品层 |
| upload_file_to_pyromind | Storage 挂载写入或复制 | 不需要新增 SDK；普遍强制再做 SHA256 属额外文件校验策略 |
| sandbox_upload | 共享挂载；未共享时 SDK 文件读写 | 先按真实挂载选择，避免无谓传输；核对原目录/递归语义，单文件示例不能证明完全等价 |
| sandbox_download | 共享挂载；未共享时 SDK 文件读写 | 同上，不能把相同路径字符串当成同一个文件 |
| submit_workflow | validate Tool → 实际图 → platform.workflows.submit_workflow | 最终创建本身短；模型手动 staging、业务登记不应伴随每次提交 |
| workflow_debug | validate(test_mode=True) → DebugBudget → submit_debug_workflow | 测试模式和预算原有；预算文件生命周期宜封装 |
| df_submit_pipeline | prepare_pipeline → 图转 DSL → validate → submit_workflow | 原有准备拆给模型；额外 SFT/Project 规则应分离 |
| df_submit_evaluation | stage_evaluation → validate → submit_workflow | 原有评测准备需保留；重复抄写与手工选择证据可收敛 |
| run_dataset_cleaning | prepare_cleaning → 图转 DSL → validate → submit_workflow | 原冻结能力需保留；不应把目录和回执管理散在 prompt |
| edp_render | prepare_edp_render → validate → submit_workflow | source_schema 预检原有，由 helper 自动取得更合适 |
| edp_submit | select_edp_manifests → prepare_edp_shard → validate → batch submit | 多片、恢复、部分成功原有；模型层不应反复手写底层编排 |
| edp_aggregate | prepare_edp_aggregate → validate → submit_workflow | 聚合语义原有，保留业务参数即可 |

## 后续提交单独归因

| 提交 | 与本次审查相关的变化 | 性质 |
| --- | --- | --- |
| 83c8820c，11 月 26 日 | 通用 Pipeline 示例加入 prepare-script、sft-export、fixed-validation、batch-label-source 与回放参数 | Dataset 业务扩展，不是原子 SDK 平替 |
| 832fb6c8，11 月 30 日 | Prepare 新增 Init；model-evaluation-preparation 和 rubric-elicitation 开始引用 SDK 评测和回执 | 新业务流程，不是这两个 skill 在 99634670 中发生迁移 |
| 18e75b20，12 月 1 日 | 冻结 Reward 对同批预测重新评分的准备要求 | 业务校准流程 |
| 203eaada，12 月 1 日 | SDK 参考补 Project 状态、前置依赖与 waiting_for 规则 | 任务编排，不属于 SDK API 用法 |
| 7e81760c，12 月 1 日 | SFT 导出小样、提交缺文件检查、回放和归档说明 | 业务修复与提交前检查混合，不能全算迁移冗余 |
| f8e04d1d，12 月 2 日 | 新 training-resource-config；澄清关联值是完整 out_id | 训练配置新增；关联说明必要但可以集中 |
| e01190d3，12 月 2 日 | Dataset 研发统一图、本地回放、归档和提交后结束纪律 | 业务编排进一步扩展 |
| c218c8fd，12 月 2 日 | Project 标识及 rubric 复核和冻结规则 | 业务更新，应与 SDK 精简分开 |

完整后续差异是 31 个文件、增加 1256 行、删除 266 行。不能把它们和主要迁移相加后都叫作 SDK 调用增长。

## 收敛顺序

1. 先精简 sandbox 原子操作：同步 exec_command、移除默认全文读回、将删除兼容逻辑下沉、删除文件保留直接调用。
2. 把 sdk-stop-task 的单 task_id 示例缩短，旧 run/output_dir 兼容逻辑通过已有确定性能力复用。
3. 将 sdk-execution 中的 SFT、Dataset、Project 状态和归档规则移到对应场景入口，通用参考只留执行契约。
4. 各评测 skill 统一引用一处已有准备与提交契约，保留各自 operation、模型和评分入参。
5. 以 Tool 基线逐项验证回执、回调、恢复和报告语义；独立审阅两个新业务脚本，不因 SDK 精简一并删除。

这些是审查建议，本次没有应用到运行代码。静态核对覆盖 Git 原始 diff、旧 Tool 实现和当前安装 SDK 0.1.17；未发起平台任务或远程 API 调用。
