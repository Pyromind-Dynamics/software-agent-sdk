# 实验数据库（MariaDB / SQLite）

Project 和创建前的准备记录共用 SQLAlchemy 2 Store 与 Alembic 迁移。
数据库差异只在基础设施层处理，不改变 Runtime 用例、API、Profile 权限或 Pi 插件。
聊天历史、Pi 持久化和独立的产品版本账本保持原存储方式。

## 启动配置

在仓库根目录的 `.env.database.local` 配置连接串，或直接导出
`DATABASE_URL`。环境变量优先，文件路径可通过
`DATABASE_ENV_FILE` 覆盖。文件按 dotenv 字面值读取，不执行 Shell 命令。
支持 `mysql+pymysql` 和 `mariadb+pymysql`，URL 必须带库名。

```dotenv
DATABASE_URL='mysql+pymysql://user:password@host:3306/echomind_experiments?charset=utf8mb4'
```

用 `./start_inference.sh` 启动服务，在另一个终端执行
`curl -fsS http://127.0.0.1:8000/ready` 检查就绪状态。

`start_inference.sh` 默认使用 MariaDB，先读取 `.env.test.local`，已导出的变量优先。
如果该文件之前写了 `DATABASE_BACKEND=sqlite`，改为 `mariadb`。
使用 `start.sh` 或直接启动 Python 服务时，仍需按 [开发说明](../README.md#development)
设置 `APP_ENV`、`PYROMIND_PI_TERMINAL_BACKEND` 等运行环境。
`start.sh` 在有连接配置时启用实验库。直接启动 Python 服务时可指定
`DATABASE_BACKEND=mariadb` 读取配置文件，或直接传入数据库 URL。
直接启动且未设置后端和 URL 时，沿用关闭实验存储的行为。

`./start_inference.sh` 会在启动 HTTP 服务前运行仓库内的
`pyromind_agent_server.plan_migrations`，成功时打印 `Experiment database ready`。
服务直接启动时也会检查并应用待执行的迁移，无需手动执行 SQL 或 Python 脚本。

初始化时先连接目标库。只有 MariaDB 报库不存在（1049）时才连接实例，
按 URL 的库名建库，使用 `utf8mb4` 和 `utf8mb4_bin`。首次建库需要目标库的
`CREATE` 权限。已有库无需再次建库。启动时执行 Alembic 迁移至最新版本，
账号需具备迁移所需的建表、修改、索引、删除和读写权限。同库多进程使用会话锁
串行迁移。连接、权限或迁移失败会阻止服务就绪，不会回退到 SQLite。

可单独迁移，也可临时切换回本地文件。

```bash
DATABASE_BACKEND=mariadb uv run python -m pyromind_agent_server.plan_migrations
DATABASE_BACKEND=sqlite ./start_inference.sh
```

SQLite 默认使用仓库下的 `workspace/experiments/experiments.sqlite3`，可用
`DATABASE_SQLITE_PATH` 覆盖。SQLite 模式不读取 MariaDB 配置文件。
切换数据库不会复制或同步历史数据。

迁移前备份并停止使用该数据库的服务。SQLite 使用本地文件、WAL、外键检查和
5 秒忙等待；短写事务先执行 `BEGIN IMMEDIATE`。MariaDB 使用事务和行锁。

## 业务表与派生索引

| 表 | 数据 |
|---|---|
| experiment_projects | 项目归属、cluster、创建命令 ID、workflow_plan_path |
| experiment_preparations | 准备计划、入口任务、审阅状态、revision、Project 关联 |

启用 `PYROMIND_RUN_ARCHIVES_ENABLED=1` 后，Runtime 在实验清单归档成功后写入
`experiment_version_index` 和 `experiment_metric_index`。两张表由迁移 `0009` 创建，
同一实验的清单和指标在一个事务内更新。SQL 写入失败时，后续归档对账会重试。
在线实验 API 仍使用现有账本，历史归档不会在启动时自动全量导入。

另外保留 `experiment_plan_schema_version` 迁移版本表。
`workflow_plan_path` 相对于所属会话工作区，新项目写入
`public_data/workflowPLAN.json`。文件创建、原生子 Agent、平台任务账本保持原有流程。
现有 Project 返回结构中的接受计划与版本复用 preparation，不再在 Project 表复制。

`0008_retire_experiment_state` 提取原 creation_metadata.command_id，
删除 Project 的 current_revision、context、context_sequence、creation_metadata，
并删除六张旧表：experiment_plan_documents、experiment_task_runs、
agent_role_sessions、runtime_work_items、external_task_submissions、runtime_messages。
Project 和 preparation 行保留；被删的旧执行数据不再恢复，必须事先备份。
MariaDB DDL 可独立提交，`0008` 支持中断后重试。历史迁移不改写，
新库和旧库使用同一条迁移链。

## 验证

```bash
uv run pytest tests/pyromind_runtime/test_experiment_storage_migration.py
uv run pytest tests/pyromind_runtime
```

迁移测试覆盖 SQLite 与可选 MariaDB。`DATABASE_MIGRATION_TEST_URL`
必须指向独立测试库，可以是尚未创建的库或空库。测试会清空表，禁止使用应用库。
未配置时跳过 MariaDB 测试。
测试覆盖新库、旧结构升级、重复迁移、保留计划与归属、并发创建及事务回滚。
