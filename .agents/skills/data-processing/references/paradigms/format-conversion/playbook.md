# 格式转换（format-conversion）

- **基底**：会话沙箱（Storage 已挂载为 `/workspace`）。需要平台侧冻结脚本和审计报告
  时改用 清洗任务的 Pod 路径
- **适用**：数据集转平台训练格式（messages/DPO）、字段映射、对话结构解析、
  格式校验、SHA-256 去重；mapper 可写简单内容过滤（regex/关键词/长度）；
  断点续跑、错误隔离、report 统计
- **不适用**：复杂内容清洗（近似去重/PII/语言/毒性/评分/生成）→ llm-pipeline；
  需在特定环境执行复杂流程的编排式处理（验证/筛选/执行判定）→ environment-processing

选择执行面：用户 Storage 已挂载为 `/workspace`，可直接查看源数据、执行清洗和
查看产物。确定性格式转换默认在会话沙箱内完成，不需要下载数据到沙箱之外。
只有用户明确要求平台执行，或确实需要平台 run 目录、`report.json` 和冻结运行时
时，才走下面的平台路径。

默认 Vision collator 直接读取的最终清单按下文「平铺 Vision 训练清单」写入训练挂载路径。
其他输出媒体引用使用数据集相对路径或 Storage 根路径（如 `/datasets/...`），不得
保存 `/workspace/...`、`/target-workspace/...`。使用 `cleaning_utils.write_jsonl`
或 `run_cleaning` 时会自动处理已知媒体字段；自行序列化前须调用
`normalize_media_references`。自定义字段先明确哪些值确实是文件引用，再对这些值
调用 `normalize_storage_reference`，不要全文替换。读取时使用
`resolve_storage_reference` 明确传入当前挂载目录与相对路径基准；输出文件搬到
其他目录时须重新计算相对引用，不能直接沿用旧基准。

## 沙箱路径（默认）

1. 查看用户给出的 Storage 路径：直接读 `/workspace/<path>`。目录包含多个候选文件时，
   结合现有计划、schema 和样本定位输入，沿用已明确的字段语义、分组和转换要求。
   仅对无法从证据确定且影响结果的业务含义或有损取舍向用户澄清。
2. 做标准格式转换时使用 [target-formats.md](target-formats.md)：完整的
   prompt/chosen/rejected 自动按 DPO 清洗，不丢弃任一分支；其他数据输出 messages。
   筛选已有平铺 Vision 数据供对应 Builder 使用时，保留原图片列和监督列。
3. 用 `write` 写转换脚本，用 `terminal` 执行；路径统一相对工作区根目录，输入用
   `/workspace/<path>`，输出写到目标 Storage 目录。脚本只依赖标准库，保持确定性，
   不引入平台专用 import。
4. 先跑小样或全量并打印保留/丢弃计数，再按交付格式
   校验输出：顶层字段、messages 角色与 content、DPO 三分支都要检查。校验失败
   修改脚本重跑，不要把未校验的产物交给用户。
5. 校验通过后记录最多三条结果，在用户已授权的范围内继续全量处理；未通过的试跑迭代不向用户展示。
6. 全量产物落在 `/workspace` 下，核验后报告路径与统计，并继续原任务的后续步骤。

### 平铺 Vision 训练清单

默认 Vision collator 直接打开图片列中的路径。生成数据准备脚本时，在序列化每条样本前将相对引用按**源图片目录**解析为训练挂载绝对路径。两个 split 共用同一个写入函数。示例中的 `image_root` 是源数据声明的 `/workspace/...` 目录；多个来源混合时使用每条样本对应的根。

```python
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(".agents/skills/data-processing/scripts/preparation").resolve()))
from training_image_paths import training_image_record

def write_split(output, rows, image_root):
    with output.open("w", encoding="utf-8") as stream:
        for row in rows:
            record = training_image_record(row, "images", source_root=image_root)
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

write_split(output_dir / "train.jsonl", train_rows, train_image_root)
write_split(output_dir / "val.jsonl", val_rows, val_image_root)
```

`training_image_record` 检查写入的路径可读，保留原有绝对引用、多图顺序及其他字段。已有清单可用同一脚本的 CLI 只读核对：`python3 .agents/skills/data-processing/scripts/preparation/training_image_paths.py <清单> --image-field images`。自定义 collator 与 messages 格式遵循各自的媒体解析契约。

## 平台路径

需要平台 run 目录、`report.json` 或冻结运行时时才走这里：

用 `pyromind_common.platform.preparation.prepare_cleaning` 冻结脚本和工作流，
调用 `validate_workflow_dsl` 校验，再由 `pyromind_common.platform.workflows.submit_validated_workflow` 提交。

1. [cleaning-utils-api.md](cleaning-utils-api.md) 是正常清洗任务中唯一的
   Utils 契约。读取它和 [example_clean_script.py](example_clean_script.py)
   后编写字段映射；不要查看、搜索或反复读取 `cleaning_utils.py` 实现。只有用户明确
   要求维护 Skill/运行时，或平台行为与 API 契约矛盾时，才检查实现。
2. 把脚本写到 `/workspace/<dir>/<name>`，准备 `script_path`、`input_path` 和
   `limit=3`。保存 `run_id` 及 `pyromind_common.platform.preparation.StagingDirectory`；
   `staging.storage` 是冻结文件与产物的 Storage 目录，须与本地或挂载目录准确对应。
   直接使用 `/workspace/<dir>/<name>`，由准备函数转换平台内部路径，不手工删除挂载前缀。
   保存提交回执，Runtime 在终态回调后自动接续结果核验与后续工作。
3. 收到通用 callback 后，读取提交时保存的 `run_id` 和 `staging.storage`。
   按该 Storage 目录（如 `/workspace/runs/xxx`）直读 `report.json` 和 `output.jsonl`。
   `report.json` 包含格式校验、统计、错误样本和 checkpoint。格式失败或存在系统性
   清洗错误时修改脚本并创建新的试跑，不恢复错误 run。失败且没有报告时按启动失败
   处理，不要解码 callback 的不透明 `error_log`。
4. 格式和语义检查通过后，记录最多三条结果，在用户已授权的范围内继续全量处理；未通过的试跑迭代
   不向用户展示。验证通过后优先用
   `<sample_output_dir>/clean_script.py` 创建一个不传 `limit` 的新全量 run。
5. 只有平台或进程中断且脚本逻辑正确时，才传原 `input_path` 和
   `resume_run_id` 恢复；恢复时不传新脚本。Pending/Running 时等待 callback，
   不重复提交。
6. 提交返回不透明 400 时，核对 DSL、输入、冻结资产及平台错误，修复后重试。
   平台确实不可用且原任务允许本地交付时，按默认沙箱路径完成转换并说明限制；
   原目标需要 Studio 回执时保留真实阻塞，不以本地成功代替平台完成。

## 平台脚本契约

```text
python3 clean_script.py \
  --input <input_file_or_directory> \
  --output <run_dir>/output.jsonl \
  --state-dir <run_dir> \
  [--resume] \
  [--limit N]
```

`--limit` 限制解包后考虑的源记录数，不是最终保留数。平台会在创建 run 前静态
检查脚本语法和 Utils import；这不读取或执行数据。平台自动把冻结的
`clean_script.py`、`cleaning_utils.py` 和 `validate_format.py` 放在同一 run 目录，
cleaner 完成后在同一 Pod 校验并合并更新 `report.json`。

每个 run 只生成两个数据产物：纯训练数据 `output.jsonl`，以及包含统计、错误、
checkpoint 和格式校验的 `report.json`。
