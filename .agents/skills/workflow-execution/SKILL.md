---
name: workflow-execution
description: Formally run an existing Pyromind Storage workflow and follow its task result when requested.
---

# Workflow execution

Use `public_data/workflow_canvas/workflow.py` for the generated canvas, or the
actual `/workspace/.../workflow.py` Storage path.

Resume from verified receipts and the latest decision. Within scope and budget,
adapt the method, settings and optional checks to the evidence. Preserve explicit
requirements and reviewed bindings.

For Project work, reuse verified results from `get_project_assets` when available.
Before submission, register or resume `in_progress` with `record_plan_task`.
Repairs before job creation keep the same `plan_sequence`, `task_id` and `attempt`.
Include material changes in `decision` and `evidence_paths` with the next update.

For managed Eval or checkpoint selection,
use `sdk_query(operation="checkpoint_status")` alone. A selection plan node
does not have a separate Studio task. Never query that node via
`studio_task_status`. For a submitted training execution, use
`studio_task_status(plan_task_id="train")` with the actual bound execution
task ID, or pass one bound `studio_task_id`. In older catalogs use `sdk_query` with
`operation="get_task"` and a bound Studio ID. Never resubmit on lookup failure.

1. For managed LoRA, verify the approved base weights in Storage first.
   When reusing Init, take its mounted path from `sdk_query(context).baseline_model_path`
   if present. Use [the model inspection helper](references/submission-context.md)
   in `sdk_local` to check identity and weights. Never require a specific template
   filename. Before sizing new SFT or GRPO workflows, follow
   [training length planning](../training-resource-config/SKILL.md) on the actual
   splits. For the same model and fields, measure train and validation together
   in one `plan_token_budget` call with `datasets={train_path: train_limit, val_path: val_limit}`.
   Each split keeps its own limit (0 for all rows) and contributes its own peak.
   Use the estimate if the offline processor is unavailable. For Studio GRPO check
   the tracking configuration in [the training DSL](../generate-workflow-dsl/SKILL.md)
   before validation and address any GRPO_TRACKING_UNBOUND warning.
   Set ModelConfigBuilderNode.model_path directly to that /workspace/ directory.
   A registry ID or download edge cannot serve as the fixed base for merging.
   Call `validate_workflow_dsl` on the intended DSL. Keep the same `dsl_path`
   and pass the returned `validated_workflow_path` unchanged as a receipt.
   Leave the receipt unopened. If it is missing or `artifact_unavailable` is
   returned, fix the issue and revalidate before submission. Revalidate edits.
2. For each EchoMind Train attempt, reuse or register the [checkpoint Watch](../inference-evaluation/SKILL.md#echomind-平台评测)
   before submission and confirm `managed=true`. When `run_checkpoint_eval` is
   already available, call it directly with `operation="watch"`. It is a primary
   tool, so searching the optional catalog repeatedly will not load it.
   If unavailable, check the active stage and stop before submitting unmonitored
   training. Fix any rejected binding first.
   This includes Frozen Reward. Use the same validation dataset as Prepare Init.
   Check sdk_query(context).executions[].checkpoint_watch. Reuse a registered
   directory. For a new Watch, prefer suggested_directory unless the output
   path was specified. Keep Train output_path identical to the accepted
   checkpoint_directory. Never reuse a model discovered during input search.
   For explicit mode
   use training_run, directory, recipe, rubric, gpu_product and the approved
   verification data. Standard GT selection uses its verified labels and metric.
   Managed standard GT Watch generates and probes its scoring adapter. Describe
   the existing verified rule in the rubric, including label keys, parsing,
   invalid predictions, matching, ties and aggregation. Do not create or test
   a duplicate adapter for Watch. A replacement scoring_script_path belongs
   only to an authorized retry after a confirmed scoring failure. Keep the
   required baseline and training reward checks.
   If input prompts were adapted, distinguish the frozen Init instructions
   from the original annotation text in the rubric. Bind labels by the
   approved keys and ordered media. Preserve any required text equality.
   Only a scored Init with frozen Reward supports the short form.
   Before large writes check free space on the output mount. If insufficient,
   report the path and available space. Never delete existing artifacts.
   Only previously approved Frozen Reward plans with a Studio selection task
   retain their [original protocol](../frozen-reward-evaluation/SKILL.md).
   A rejected Watch does not authorize a switch to Studio.
3. In the current terminal, call
   `pyromind_common.platform.workflows.submit_validated_workflow`
   with `PyroMindAPIClient(max_retries=0)` and the current task's supplied out_id.
   Print the returned task ID and status in the same call. Track Prepare Init
   through `prepare-init.json`. Update Project status separately from submission.
   Runtime resumes execution on the terminal callback.
   For Train and Eval omit `verified_outputs`, including `final_model`. Put
   evidence in `evidence_paths` and let Runtime register models and reports.
   Runtime archives the accepted Studio workflow, which can differ from the
   draft (e.g. checkpoint retention). Do not bind the draft after submission.
   Runtime binds task IDs from receipts. Only legacy sessions without
   `record_plan_task` need edits to `public_data/workflowPLAN.json`.
   If recording fails, retry the ledger update without resubmitting the job.
   Reconcile a rejected attempt against current receipts. Submit only after
   registration succeeds.
   Report any remaining blocker without inferring a workbench reauthorization step.
   On `WorkflowSubmissionUncertain`, use `client.studio.list_tasks_by_out_id(out_id)`
   and callbacks to reconcile the exact task. Multiple tasks can share an out_id.
   Never pick the first result or repeat an unconfirmed submission.

For training, compare a record from each bound split with the selected loader’s
configured fields, including any reference field it reads. For flat Vision
training, verify images in the final bound train/validation
manifests using the training mount before submission.
For reviewed data, the SDK already revalidates the files and media named by
`sdk_rechecks` against the active plan. Reuse that check. Never copy hashes from
tool output into generated code. Read `baseline_manifest_path` if an additional
check needs Init's `dataset_sha256` or `evaluation_config.task_prompt`.
Compare mapped system and user messages by role, preserving exact text. A
fallback instruction need not be the two messages joined together.

## Submit the validated workflow

For a frozen model-based Reward, `submit_validated_workflow` automatically binds the
reviewed Judge through Custom Reward factory kwargs. Existing workflows may
keep the frozen `studio_reward` entry. The terminal's configured model profiles
supply the Judge values. Studio currently persists the resolved API key as
plaintext. See [Reward assets](../generate-workflow-dsl/references/custom-python-assets.md).

Before submission, follow [submission context and waiting](references/submission-context.md).
For a Project, use its task and attempt's out_id for callback attribution.
Scheduler fields are advisory; submit a prepared workflow within the authorized
scope when its actual inputs are ready. Use the validated DSL path (default
`public_data/workflow_canvas/workflow.py`). For a standalone workflow, select
`workflow_run` from `PYROMIND_TASK_CONTEXTS`.

For Train, take the matching execution from `sdk_query(context)`. Use
`project_task_out_id(**execution["project_task_out_id_args"])` when supplied.
The example spells out those same arguments. The local value `plan_task_id`
is `execution["task_id"]`. The keyword is `task_id`, and Train uses
`workflow_run` even though the plan kind is `train_run`.

```python
import json

from pyromind_sdk import PyroMindAPIClient
from pyromind_common.platform.workflows import project_task_out_id, submit_validated_workflow

out_id = project_task_out_id(
    project_id=project_id, task_id=plan_task_id, attempt=attempt, task_kind="workflow_run"
)
with PyroMindAPIClient(max_retries=0) as client:
    task = submit_validated_workflow(
        client, validated_workflow_path, dsl_path=dsl_path, out_id=out_id,
    )
print(json.dumps({"task_id": task.task_id, "status": task.status}))
```

## Follow the callback

When an SDK task requires `bind_execution_metadata` after a trusted callback,
pass its task ID and the same `validated_workflow_path` to `product_versions`.
Keep credentials out of metadata. Retry only a transient binding failure.
On a frozen metadata conflict preserve the archived facts and continue tracking
the accepted task. Never resubmit the workflow to repair metadata.

On the terminal callback, use the submitted task ID:

- Failed: use the diagnosis attached to the callback. If none is attached and
  the `workflow_failure_diagnosis` role is available, call it via `subagent` with
  `async=false`, the task ID and the available error evidence. Other profiles can use
  `pyromind_common.platform.inspection.inspect_workflow_task(client, task_id)`
  and request a failed node's log with `node_id` and `include_log=True` if
  the structured errors are insufficient. Missing node states remain unknown.
  Compare the evidence with the submitted DSL and bound data. The approved
  task covers corrective attempts within its scope and budget. For a confirmed
  failed job, preserve its receipt and register the next attempt before submitting
  the validated fix. If progress requires a platform change or a user decision,
  explain the blocker and the evidence in your reply.
- Succeeded: verify the requested outputs. For authorized training follow-up,
  use [training-analysis](../training-analysis/SKILL.md) for artifacts and metrics,
  and [inference-evaluation](../inference-evaluation/SKILL.md) for evaluation.
  For an EchoMind Watch, verify platform Eval results for every saved checkpoint
  before selection. Keep independent test data out of selection. Identify the
  run analyzed when there are several training stages.
- Stopped or terminated: honor a confirmed user cancellation. Otherwise, use the
  same diagnosis path as for a failure, then repair and retry within the task's
  scope and budget. Explain a genuine external blocker with the evidence.
